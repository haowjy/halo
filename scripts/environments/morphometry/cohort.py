"""Crop-level BV/TV comparisons across recorded mouse cohorts."""

import csv
import io
from dataclasses import dataclass
from math import isclose

import numpy as np

from .bone_specimens import load_bone_specimens
from .case_input import InputFiles
from .geometry import otsu_threshold

DOMAIN = "cohort"
ROSTER = "animal_roster.csv"
ARCHIVE = "cohort.npz"
UNITS = {
    **{f"animal_{slot}_bvtv": "%" for slot in range(1, 5)},
    "test_mean_bvtv": "%",
    "reference_mean_bvtv": "%",
    "difference_pp": "pp",
}
GROUP_METRICS = ("test_mean_bvtv", "reference_mean_bvtv", "difference_pp")
ABS_TOL = 0.05
REFUSALS = {}
SOURCES = {}


@dataclass(frozen=True)
class Contrast:
    protocol: str
    test: str
    reference: str
    study: str
    request: str


CONTRASTS = {
    "stephens": Contrast(
        "cohort_ovx",
        "OVX",
        "sham",
        "Ovariectomy study — mouse femur",
        "Estimate the signed change in bone volume fraction of OVX femur crops relative to sham controls.",
    ),
    "ranzoni": Contrast(
        "cohort_oim",
        "oim",
        "wild-type",
        "Osteogenesis imperfecta study — mouse tibia",
        "Estimate the signed change in bone volume fraction of oim tibia crops relative to wild-type controls.",
    ),
}

PROTOCOLS = {
    contrast.protocol: (
        f"{contrast.study}\n\n"
        "animal_roster.csv lists each animal's slot, group, grayscale threshold, and the scan and roi array "
        "keys in cohort.npz. For each animal, bone is the set of ROI voxels strictly above its threshold.\n\n"
        "Report animal_<slot>_bvtv (animal_1_bvtv through animal_4_bvtv) in percent. "
        f"Compute test_mean_bvtv ({contrast.test}) and reference_mean_bvtv ({contrast.reference}) in percent "
        "as the unweighted mean of per-animal BV/TV in each group, and difference_pp (pp) as test minus reference."
    )
    for contrast in CONTRASTS.values()
}

_SCRIPT = """import csv
import json
from pathlib import Path

import numpy as np

with open("animal_roster.csv", newline="") as stream:
    rows = list(csv.DictReader(stream))
archive = np.load("cohort.npz", allow_pickle=False)
values = {}
groups = {test: [], reference: []}
for row in rows:
    slot = row["slot"]
    group = row["group"]
    scan, roi = archive[row["scan"]], archive[row["roi"]]
    n_roi = np.count_nonzero(roi)
    n_bone = np.count_nonzero((scan > float(row["threshold"])) & roi)
    fraction = 100 * n_bone / n_roi
    values[f"animal_{slot}_bvtv"] = fraction
    groups[group].append(fraction)
test_mean = sum(groups[test]) / len(groups[test])
reference_mean = sum(groups[reference]) / len(groups[reference])
values.update(test_mean_bvtv=test_mean, reference_mean_bvtv=reference_mean, difference_pp=test_mean - reference_mean)
"""

_EXPORT_RECORD = """Path("result.json").write_text(json.dumps({"values": {
    key: {"value": values[key], "unit": units[key]} for key in metrics
}}))
"""

_MEANS = """test_mean = sum(groups[test]) / len(groups[test])
reference_mean = sum(groups[reference]) / len(groups[reference])"""
BUGS = {
    "cohort_group_by_row": (('group = row["group"]', "group = test if index < 2 else reference"),),
    "cohort_pooled_voxels": (
        ("groups[group].append(fraction)", "groups[group].append((n_bone, n_roi))"),
        (
            _MEANS,
            "test_mean, reference_mean = [100 * sum(r[0] for r in g) / sum(r[1] for r in g) "
            "for g in (groups[test], groups[reference])]",
        ),
    ),
    "cohort_ignore_roi": (('(scan > float(row["threshold"])) & roi', 'scan > float(row["threshold"])'),),
    "cohort_archive_order": (
        (
            'archive[row["scan"]], archive[row["roi"]]',
            "archive[archive.files[2 * index]], archive[archive.files[2 * index + 1]]",
        ),
    ),
    "cohort_slot_by_row": (('slot = row["slot"]', "slot = index + 1"),),
}


def build_script(protocol, metrics, *, bugs=(), preview=False):
    contrast = next(contrast for contrast in CONTRASTS.values() if contrast.protocol == protocol)
    script = _SCRIPT + _EXPORT_RECORD
    for bug in bugs:
        for original, replacement in BUGS[bug]:
            if script.count(original) != 1:
                raise ValueError(f"Expected one cohort anchor for {bug}: {original!r}")
            script = script.replace(original, replacement, 1)
    if "index" in script:
        script = script.replace("for row in rows:", "for index, row in enumerate(rows):", 1)
    if preview:
        script = script.replace('"result.json"', '"measurement.json"')
    header = (
        f"test = {contrast.test!r}\nreference = {contrast.reference!r}\nmetrics = {metrics!r}\nunits = {UNITS!r}\n"
    )
    return script.replace("with open(", f"{header}\nwith open(", 1)


def _row_order(test_slots, rng):
    slots = set(range(4))
    while True:
        order = rng.permutation(4).tolist()
        if set(order[:2]) not in (test_slots, slots - test_slots) and all(i != slot for i, slot in enumerate(order)):
            return order


def read_inputs(library, case):
    specimens = load_bone_specimens(library)
    contrast = CONTRASTS[specimens[case.source_specimen].source]
    rng = np.random.default_rng(case.seed)
    keys = rng.permutation(4)
    widths = rng.permutation([26, 34, 42, 52])
    rows, pairs = [], []
    for i, member in enumerate(case.members):
        specimen = specimens[member.source_specimen]
        scan_key, roi_key = f"scan_{keys[i]}", f"roi_{keys[i]}"
        with np.load(library / f"{member.source_specimen}-{member.crop_index}.npz", allow_pickle=False) as crop:
            grey = crop["grey"]
            origin = (np.array(grey.shape) - 56) // 2
            if (origin < 0).any():
                raise ValueError(f"{member.source_specimen}: cohort crop needs at least 56 voxels per edge")
            scan = grey[tuple(slice(start, start + 56) for start in origin)].copy()
            threshold = float(crop["affine"][1])
        roi = np.zeros(scan.shape, dtype=bool)
        lo = (56 - widths[i]) // 2
        roi[lo : lo + widths[i], lo : lo + widths[i], lo : lo + widths[i]] = True
        pairs.append({scan_key: scan, roi_key: roi})
        rows.append((i + 1, specimen.group, scan_key, roi_key, threshold))
    order = _row_order({i for i, row in enumerate(rows) if row[1] == contrast.test}, rng)
    archive_order = rng.permutation(4).tolist()
    while archive_order in (order, list(range(4))):
        archive_order = rng.permutation(4).tolist()
    roster, archive = io.StringIO(), io.BytesIO()
    writer = csv.writer(roster)
    writer.writerow(("slot", "group", "scan", "roi", "threshold"))
    writer.writerows(rows[i] for i in order)
    np.savez(archive, **{key: arr for i in archive_order for key, arr in pairs[i].items()})
    return InputFiles({}, {ROSTER: roster.getvalue()}, {ARCHIVE: archive.getvalue()})


def _read(inputs):
    roster = list(csv.DictReader(io.StringIO(inputs.text[ROSTER])))
    archive = np.load(io.BytesIO(inputs.binary[ARCHIVE]), allow_pickle=False)
    return roster, archive


def _means(rows, fractions):
    groups = {row["group"] for row in rows}
    return {
        group: float(np.mean([p for row, p in zip(rows, fractions, strict=True) if row["group"] == group]))
        for group in groups
    }


def resolve_answers(inputs, metrics):
    rows, archive = _read(inputs)
    with archive:
        fractions = [
            100 * np.mean(archive[row["scan"]][archive[row["roi"]]] > float(row["threshold"])) for row in rows
        ]
    groups = _means(rows, fractions)
    contrast = next(c for c in CONTRASTS.values() if {c.test, c.reference} == groups.keys())
    values = {f"animal_{row['slot']}_bvtv": fraction for row, fraction in zip(rows, fractions, strict=True)}
    test, reference = groups[contrast.test], groups[contrast.reference]
    values.update(test_mean_bvtv=test, reference_mean_bvtv=reference, difference_pp=test - reference)
    return {
        "values": {name: {"value": float(values[name]), "unit": UNITS[name]} for name in metrics},
        "bounds": {},
        "requires_evidence": False,
    }


def is_discriminating(inputs, contrast):
    """Check that each mutation changes at least one graded value beyond tolerance."""
    rows, archive = _read(inputs)
    counts, alternate, archive_fractions = [], [], []
    with archive:
        for i, row in enumerate(rows):
            scan, mask = archive[row["scan"]], archive[row["roi"]]
            data = scan[mask]
            cutoff = float(row["threshold"])
            counts.append((np.count_nonzero(data > cutoff), data.size, np.count_nonzero(scan > cutoff)))
            alternate.append(100 * np.mean(data > otsu_threshold(data)))
            other_scan, other_mask = (archive[key] for key in archive.files[2 * i : 2 * i + 2])
            archive_fractions.append(100 * np.mean(other_scan[other_mask] > cutoff))
    fractions = [100 * bone / size for bone, size, _ in counts]
    means = _means(rows, fractions)

    def distinct(left, right):
        return not isclose(left, right, rel_tol=0.005, abs_tol=ABS_TOL)

    return (
        abs(means[contrast.test] - means[contrast.reference]) > 2 * ABS_TOL
        and distinct(means[contrast.test], np.mean(fractions[:2]))
        and all(
            distinct(
                mean,
                100 * sum(bone for bone, _, _ in arm) / sum(size for _, size, _ in arm),
            )
            for group, mean in means.items()
            if (arm := [count for row, count in zip(rows, counts, strict=True) if row["group"] == group])
        )
        and any(distinct(p, 100 * outside / size) for p, (_, size, outside) in zip(fractions, counts, strict=True))
        and any(distinct(p, q) for p, q in zip(fractions, archive_fractions, strict=True))
        and any(distinct(p, q) for p, q in zip(fractions, alternate, strict=True))
        and any(
            distinct(p, q)
            for p, q in zip(fractions, np.array(fractions)[np.argsort([r["slot"] for r in rows])], strict=True)
        )
    )
