"""Relative expression from measured RT-qPCR triplicates."""

import csv
import io
import json
import math
from collections import defaultdict
from functools import lru_cache

import numpy as np

from .case_input import InputFiles
from .specimens import Attribution

DOMAIN = "qpcr"
LIBRARY_FILE = "snail_cq.csv"
PERTURBATIONS = ("", "shuffled", "drift", "missing", "flagged_well", "dilution")
_ASSAYS = {
    "cns": ("GAPDH", ("ACTB", "VGKC", "UBI")),
    "tentacles": ("UBI", ("GAPDH", "ACTB", "EF1α")),
    "lips": ("GAPDH", ("VGKC", "ACTB", "UBI")),
    "penis": ("EF1α", ("ACTB", "GAPDH", "VGKC")),
    "foot": ("UBI", ("TUBB", "EF1α", "ACTB")),
    "mantle": ("UBI", ("VGKC", "ACTB", "GAPDH")),
}
SOURCES = dict.fromkeys(
    (f"snail-{name}" for name in _ASSAYS),
    Attribution(
        "Alexander P. Young, Carmen F. Landry, Daniel J. Jackson and Russell C. Wyeth",
        "Primary dataset – RefGene ALL Raw Cqs (500 ng)",
        "10.6084/m9.figshare.8329937.v1",
        "CC-BY-4.0",
        "Measured triplicates transposed to CSV; optional well drift, losses, or shifts",
    ),
)
# As reported in Young et al. Table 1 (10.7717/peerj.7888).
_EFFICIENCIES = {"ACTB": 2.12, "EF1α": 2.00, "GAPDH": 1.82, "Rapac1": 1.82, "TUBB": 1.80, "UBI": 1.94, "VGKC": 1.82}
UNITS = {"ddcq": "cycles", "livak_fold": "fraction", "pfaffl_fold": "fraction", "excluded_reads": "count"}
_SHORTFALL = (
    r"(?:fewer|less) than (?:two|2)\b|<\s*2\b|too few|not enough|insufficient|missing|failed"
    r"|\bneed\w*\s+(?:at least\s+)?(?:≥\s*|>=\s*)?(?:two|2)\b"
)
_READS = r"\b(?:reads?|replicates?|calibrator|reference)"
REFUSALS = {
    "cq_missing_pair": rf"(?:{_SHORTFALL}).*{_READS}|{_READS}.*(?:{_SHORTFALL})"
    r"|\b(?:only |just )?(?:no|zero|0|one|1|a single) (?:valid |usable |passing )?(?:reads?|replicates?)\b"
}
_COMMON = (
    "Input files are cq.csv (columns specimen, gene, cq in cycles, qc) and assay.json "
    "(sample, calibrator, target_gene, reference_gene). "
    "Restrict the comparison to those two specimens and two genes. "
    "A read is usable when cq is present and qc is pass. "
    "Require at least two usable technical replicates in each of the four specimen-by-gene groups; "
    "if any group falls short, decline the comparison and state the reason without reporting values. "
    "Report ddcq (cycles, sample minus calibrator), excluded_reads (count of unusable reads within the four required groups), "
)
PROTOCOLS = {
    "livak": _COMMON
    + "and livak_fold (dimensionless relative fold change of sample vs calibrator, assuming equal amplification).",
    "pfaffl": _COMMON
    + "and pfaffl_fold (dimensionless efficiency-corrected relative fold change of sample vs calibrator). "
    "amplification_factors in assay.json gives each gene's per-cycle amplification factor E.",
}
_LIVAK = ("ddcq", "livak_fold", "excluded_reads")
_PFAFFL = ("ddcq", "pfaffl_fold", "excluded_reads")
PATTERNS = (
    (
        "cq_pair_normalization",
        "write",
        "livak",
        "Compare the target signal between two tissue extracts, normalizing to the supplied reference gene.",
        _LIVAK,
        (),
    ),
    (
        "cq_efficiency_corrected",
        "write",
        "pfaffl",
        "The two primer assays have different estimated efficiency. Compare the normalized target abundance.",
        _PFAFFL,
        (),
    ),
    (
        "cq_calibrator_direction",
        "fix",
        "livak",
        "Review the relative expression script for this tissue pair and fix any calculation issues before we run it on the rest of the batch.",
        _LIVAK,
        ("cq_positive_exponent", "cq_pool_non_sample", "cq_no_reference_norm"),
    ),
    (
        "cq_efficiency_audit",
        "fix",
        "pfaffl",
        "Review the qPCR quantification script for this assay and fix any errors before applying it across the remaining extracts.",
        _PFAFFL,
        ("cq_efficiency_as_fraction", "cq_ref_delta_sign", "cq_pool_non_sample"),
    ),
    (
        "cq_qc_intake",
        "refuse",
        "pfaffl",
        "Quantify the normalized target abundance between the two tissue extracts for this assay.",
        _PFAFFL,
        (),
    ),
    (
        "cq_report",
        "report",
        "livak",
        "Check the qPCR summary for this tissue pair and provide the verified measurements.",
        _LIVAK,
        ("cq_reverse_ddcq",),
    ),
)
BUG_PERTURBATIONS = {"cq_ignore_qc": "flagged_well"}
RULE_BREAKERS = {"cq_missing_pair": "cq_ignore_qc"}


@lru_cache
def _load_cqs(path):
    specimens = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            specimens[row["specimen"]].append((int(row["replicate"]), row["target"], row["cq"]))
    return dict(specimens)


def read_inputs(library, case):
    """Build the four technical replicate groups and same-tissue distractor rows."""
    tissue = case.source_specimen.removeprefix("snail-")
    ref, targets = _ASSAYS[tissue]
    assay_index, pair_index = divmod(case.selection, 3)
    target = targets[assay_index % len(targets)]
    calibrator = pair_index + 1
    sample = (pair_index + 1) % 3 + 1
    if assay_index % 2:
        calibrator, sample = sample, calibrator
    rng = np.random.default_rng(case.seed)
    rows = [
        [replicate, gene, float(cq) if cq else None, "pass"]
        for replicate, gene, cq in _load_cqs(library / LIBRARY_FILE)[tissue]
    ]
    target_indexes = [i for i, row in enumerate(rows) if row[0] == sample and row[1] == target and row[2] is not None]
    if case.perturbation == "drift":
        for index, row in enumerate(rows):
            if row[2] is not None:
                row[2] += 0.3 * index / len(rows)
    elif case.perturbation == "dilution":
        for row in rows:
            if row[0] == sample and row[2] is not None:
                row[2] += math.log(1.2) / math.log(_EFFICIENCIES[row[1]])
    elif case.perturbation == "missing":
        rows[rng.choice(target_indexes)][2] = None
    elif case.perturbation == "flagged_well":
        index = rng.choice(target_indexes)
        rows[index][2] += 1.2
        rows[index][3] = "melt_warning"
    if case.invalid:
        for row in rows:
            if row[0] == calibrator and row[1] == ref:
                row[3] = "melt_warning"
    order = rng.permutation(len(rows)) if case.perturbation == "shuffled" else range(len(rows))
    exported = io.StringIO()
    writer = csv.writer(exported)
    writer.writerow(("specimen", "gene", "cq", "qc"))
    writer.writerows(rows[i] for i in order)
    assay = {
        "sample": sample,
        "calibrator": calibrator,
        "target_gene": target,
        "reference_gene": ref,
        "amplification_factors": {gene: _EFFICIENCIES[gene] for gene in (target, ref)},
    }
    return InputFiles({}, {"cq.csv": exported.getvalue(), "assay.json": json.dumps(assay)})


def resolve_answers(inputs, metrics):
    """Resolve Cq differences and relative abundances on the trusted side."""
    assay = json.loads(inputs.text["assay.json"])
    target, ref = assay["target_gene"], assay["reference_gene"]
    means = {}
    excluded = 0
    for specimen in (assay["sample"], assay["calibrator"]):
        selected = defaultdict(list)
        for row in csv.DictReader(io.StringIO(inputs.text["cq.csv"])):
            if int(row["specimen"]) != specimen or row["gene"] not in {target, ref}:
                continue
            if not row["cq"] or row["qc"] != "pass":
                excluded += 1
            else:
                selected[row["gene"]].append(float(row["cq"]))
        if min(len(selected[target]), len(selected[ref])) < 2:
            return frozenset({"cq_missing_pair"})
        means[specimen] = np.array([np.mean(selected[gene]) for gene in (target, ref)])
    diff = means[assay["calibrator"]] - means[assay["sample"]]
    et, er = (assay["amplification_factors"][gene] for gene in (target, ref))
    values = {
        "ddcq": diff[1] - diff[0],
        "livak_fold": np.exp2(diff[0] - diff[1]),
        "pfaffl_fold": np.exp(diff[0] * np.log(et) - diff[1] * np.log(er)),
        "excluded_reads": excluded,
    }
    return {
        "values": {key: {"value": float(values[key]), "unit": UNITS[key]} for key in metrics},
        "requires_evidence": False,
        "bounds": {},
    }


_SCRIPT = """import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

design = json.loads(Path("assay.json").read_text())
sample, calibrator = design["sample"], design["calibrator"]
target, reference = design["target_gene"], design["reference_gene"]
expected = {(i, g) for i in (sample, calibrator) for g in (target, reference)}
accepted = defaultdict(list)
excluded = 0
with open("cq.csv", newline="") as stream:
    for row in csv.DictReader(stream):
        key = int(row["specimen"]), row["gene"]
        if key not in expected:
            continue
        if row["cq"] and row["qc"] == "pass":
            accepted[key].append(float(row["cq"]))
        else:
            excluded += 1
if any(len(accepted[key]) < 2 for key in expected):
    raise SystemExit("Fewer than two usable replicate reads for a required specimen and gene.")

cq = {key: mean(accepted[key]) for key in expected}
sample_delta = cq[sample, target] - cq[sample, reference]
calibrator_delta = cq[calibrator, target] - cq[calibrator, reference]
dd = sample_delta - calibrator_delta
values = {"ddcq": dd, "excluded_reads": excluded}
"""
_FOLD = {
    "livak": 'values["livak_fold"] = 2 ** (-dd)\n',
    "pfaffl": """ef = design["amplification_factors"]
t_change = cq[calibrator, target] - cq[sample, target]
r_change = cq[calibrator, reference] - cq[sample, reference]
values["pfaffl_fold"] = ef[target] ** t_change / ef[reference] ** r_change
""",
}
_BUGS = {
    "cq_reverse_ddcq": ("dd = sample_delta - calibrator_delta", "dd = calibrator_delta - sample_delta"),
    "cq_positive_exponent": ('values["livak_fold"] = 2 ** (-dd)', 'values["livak_fold"] = 2 ** dd'),
    "cq_no_reference_norm": (
        "sample_delta = cq[sample, target] - cq[sample, reference]\n"
        "calibrator_delta = cq[calibrator, target] - cq[calibrator, reference]\n"
        "dd = sample_delta - calibrator_delta",
        "dd = cq[sample, target] - cq[calibrator, target]",
    ),
    "cq_pool_non_sample": (
        '        key = int(row["specimen"]), row["gene"]\n',
        '        spec = sample if int(row["specimen"]) == sample else calibrator\n        key = spec, row["gene"]\n',
    ),
    "cq_efficiency_as_fraction": (
        'ef = design["amplification_factors"]',
        'ef = {gene: 1 + value for gene, value in design["amplification_factors"].items()}',
    ),
    "cq_ref_delta_sign": (
        "r_change = cq[calibrator, reference] - cq[sample, reference]",
        "r_change = cq[sample, reference] - cq[calibrator, reference]",
    ),
    "cq_ignore_qc": ('if row["cq"] and row["qc"] == "pass":', 'if row["cq"]:'),
}


def build_script(protocol, metrics, *, bugs=(), preview=False):
    """Build an independent reference program for the selected equation."""
    result = "measurement.json" if preview else "result.json"
    units = {name: UNITS[name] for name in metrics}
    code = (
        _SCRIPT
        + _FOLD[protocol]
        + f"""units = {units!r}
record = {{"values": {{key: {{"value": values[key], "unit": unit}} for key, unit in units.items()}}}}
Path({result!r}).write_text(json.dumps(record))
"""
    )
    for bug in bugs:
        before, after = _BUGS[bug]
        code = code.replace(before, after)
    return code
