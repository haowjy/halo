"""Load microscopy stacks and plate runs without exposing trusted computations."""

import csv
import io
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import curve_fit, least_squares
from scipy.special import expit
from scipy.stats import ttest_1samp

from .case_input import CohortCase, DatasetCase, InputFiles
from .protocol import UNITS
from .source_plugins import PLUGINS
from .specimens import PLATE_SPECIMENS


def _record(values, metrics):
    return {
        "values": {name: {"value": float(values[name]), "unit": UNITS[name]} for name in metrics},
        "requires_evidence": False,
        "bounds": {},
    }


def _read_microscopy(library, case):
    path = library / f"{case.source_specimen}-{case.selection}.npz"
    with np.load(path, allow_pickle=False) as data:
        labels = data["labels"]
        scan = data["grey"]
        spacing = data["spacing_zyx_um"]
    if case.invalid:
        if case.perturbation == "single_nucleus":
            label = labels[labels > 0].min()
            labels = np.where(labels == label, labels, 0)
        else:
            labels = np.zeros_like(labels)
    elif case.perturbation == "photobleaching":
        scan = scan * np.linspace(1, 0.81, scan.shape[0], dtype=np.float32)[:, None, None]
    elif case.perturbation == "defocus":
        # Keep reviewed labels; drift affects the signal, not the supplied annotation.
        scan = scan.astype(np.float32)
        start = scan.shape[0] // 3
        scan[start : start + 2] = gaussian_filter(scan[start : start + 2], (0, 1.15, 1.15))
    if case.seed % 2:
        labels, scan = labels[:, ::-1], scan[:, ::-1]
    return InputFiles(
        {"labels.npy": labels, "fluorescence.npy": scan},
        {"scan.json": json.dumps({"spacing_zyx_um": spacing.tolist()})},
    )


def _score_microscopy(inputs, metrics):
    stamps = inputs.arrays["labels.npy"]
    positive = stamps > 0
    if not positive.any():
        return frozenset({"no_nuclei"})
    labels, inverse, counts = np.unique(stamps[positive], return_inverse=True, return_counts=True)
    if labels.size < 2 and "nuclear_volume_cv" in metrics:
        return frozenset({"insufficient_nuclei"})
    spacing = json.loads(inputs.text["scan.json"])["spacing_zyx_um"]
    intensity = inputs.arrays["fluorescence.npy"][positive]
    nuclear_volumes = counts * np.prod(spacing)
    return _record(
        {
            "n_nuclei": labels.size,
            "mean_nuclear_volume": nuclear_volumes.mean(),
            "nuclear_volume_cv": nuclear_volumes.std(ddof=1) / nuclear_volumes.mean() if labels.size > 1 else 0,
            "mean_nuclear_intensity": np.mean(np.bincount(inverse, weights=intensity) / counts),
        },
        metrics,
    )


def _csv(header, rows):
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(header)
    writer.writerows(rows)
    return out.getvalue()


def _read_plate(library, case):
    archive = library / "raw_OD600_kinetics_57_plate_runs.zip"
    plate = case.source_specimen.removeprefix("yeast-")
    rng = np.random.default_rng(case.seed)
    with ZipFile(archive) as source:
        names = sorted(name for name in source.namelist() if name.startswith(f"raw_OD600/plate_{plate}_rep_"))
        if case.perturbation:
            specimens = next(group for group in PLATE_SPECIMENS.values() if case.source_specimen in group)
            alternatives = tuple(value for value in specimens if value != case.source_specimen)
            other = alternatives[int(rng.integers(len(alternatives)))].removeprefix("yeast-")
            extra = sorted(name for name in source.namelist() if name.startswith(f"raw_OD600/plate_{other}_rep_"))
            names.extend(extra[: case.selection // 8 % 4])
        tables = [list(csv.reader(io.StringIO(source.read(name).decode("utf-8")))) for name in names]
    wells = [f"{row}{col}" for row in "ABCDEFGH" for col in range(1, 13)]
    row = case.selection % 8
    selected = {row, (row + 1) % 8}
    groups = {
        well: ("control" if i % 12 in (0, 11) else "sample" if i // 12 in selected else "omit")
        for i, well in enumerate(wells)
    }
    order = rng.permutation(len(wells))
    valid_wells = [well for well in wells if groups[well] == "sample"]
    flawed_well = valid_wells[int(rng.integers(len(valid_wells)))]
    swap = dict(zip(valid_wells[:2] + ["A1"], ["A1", valid_wells[1], valid_wells[0]], strict=True))
    correction = swap if case.perturbation == "swapped_wells" else {}
    layout = [(correction.get(wells[i], wells[i]), groups[wells[i]]) for i in order if groups[wells[i]] != "omit"]
    data = []
    for index, table in enumerate(tables):
        columns = [wells[int(key.rsplit(".", 1)[1]) - 1] for key in table[0][1:]]
        for row in table[1:]:
            hour = float(row[0])
            for well, value in zip(columns, row[1:], strict=True):
                group = groups[well]
                failure = case.perturbation if case.invalid else ""
                if group == "omit" or (
                    case.invalid
                    and index == 0
                    and (
                        group == "control"
                        and failure in {"", "missing_controls"}
                        or group == "sample"
                        and failure == "missing_samples"
                    )
                ):
                    continue
                if (
                    case.perturbation in {"edge_well", "reader_drift", "outlier_well", "missing_reading"}
                    and not failure
                ):
                    reading = float(value)
                    if case.perturbation == "edge_well" and (well[0] in "AH" or well[1:] in {"1", "12"}):
                        reading *= 1.045
                    elif case.perturbation == "reader_drift":
                        reading += 0.00032 * hour
                    elif case.perturbation == "outlier_well" and index == 0 and well == flawed_well:
                        reading += 0.3 * min(hour / 12, 1)
                    value = (
                        "NaN"
                        if (
                            case.perturbation == "missing_reading"
                            and index == 0
                            and well == flawed_well
                            and 10 < hour < 11
                        )
                        else f"{reading:.9g}"
                    )
                if index == 0 and group == "control" and failure == "zero_control":
                    value = "0.08"
                data.append((index + 1, row[0], correction.get(well, well), value))
    if case.perturbation:
        rng.shuffle(data)
    kinetics = _csv(("run", "time_h", "well", "od600"), data)
    files = {"kinetics.csv": kinetics, "plate_layout.csv": _csv(("well", "role"), layout)}
    if case.perturbation == "outlier_well":
        files["well_qc.csv"] = _csv(("run", "well"), [(1, flawed_well)])
    if case.perturbation == "instrument_preamble":
        files["kinetics.csv"] = "# Reader export: OD600\n# Time in hours\n" + kinetics
    if case.perturbation == "audit":
        _, ratios, _ = _plate_areas(files)
        incorrect = rng.choice(tuple(ratios), size=1 + case.seed % 2, replace=False)
        files["draft.csv"] = _csv(
            ("run", "relative_auc"),
            ((run, value * (1.08 if run in incorrect else 1)) for run, value in ratios.items()),
        )
    return InputFiles({}, files)


def _fit_growth(t, y):
    def logistic(t, plateau, rate, half_time):
        return plateau * expit(rate * (t - half_time))

    initial = (y.max(), 0.4, float(t[np.argmin(abs(y - y.max() / 2))]))
    bounds = ([0, 0, 0], [5, 5, 60])
    fit, _ = curve_fit(logistic, t, y, p0=initial, bounds=bounds, method="trf", ftol=1e-10)
    alternate = least_squares(
        lambda params: logistic(t, *params) - y, initial, bounds=bounds, method="dogbox", ftol=1e-10
    ).x
    if np.any(np.abs(fit - alternate) > np.maximum(np.abs(fit) * 0.01, 1e-7)):
        raise ValueError("Correct least-squares solvers disagree on the growth parameters")
    return fit, alternate


def _plate_areas(files):
    layout = {row["well"]: row["role"] for row in csv.DictReader(io.StringIO(files["plate_layout.csv"]))}
    rejected = {(row["run"], row["well"]) for row in csv.DictReader(io.StringIO(files.get("well_qc.csv", "")))}
    samples = defaultdict(list)
    lines = (line for line in files["kinetics.csv"].splitlines() if not line.startswith("#"))
    for row in csv.DictReader(lines):
        sample_time = float(row["time_h"])
        if sample_time <= 60 and (row["run"], row["well"]) not in rejected:
            samples[(row["run"], row["well"])].append((sample_time, float(row["od600"])))
    areas = defaultdict(lambda: defaultdict(list))
    traces = defaultdict(list)
    for (run, well), rows in samples.items():
        time, readings = np.asarray(sorted(rows)).T
        if not np.isfinite(readings).all():
            continue
        corrected = np.maximum(readings - readings[0], 0)
        auc = np.trapezoid(corrected, x=time)
        role = layout[well]
        areas[run][role].append(auc)
        if role == "control":
            traces[run].append((time, corrected))
    reasons = set()
    controls = {}
    for run, groups in areas.items():
        if not groups["sample"]:
            reasons.add("missing_samples")
        if not groups["control"]:
            reasons.add("missing_controls")
        elif (control := float(np.median(groups["control"]))) <= 0:
            reasons.add("zero_control")
        else:
            controls[run] = control
    if reasons:
        return frozenset(reasons), {}, traces
    return controls, {run: np.mean(areas[run]["sample"]) / median for run, median in controls.items()}, traces


def _score_plate(inputs, metrics):
    controls, ratios, traces = _plate_areas(inputs.text)
    if isinstance(controls, frozenset):
        return controls
    relative = list(ratios.values())
    values = {
        "mean_relative_auc": np.mean(relative),
        "sd_relative_auc": np.std(relative, ddof=1),
        "mean_control_auc": np.mean(list(controls.values())),
        "paired_p": ttest_1samp(relative, 1).pvalue,
    }
    if "audit_disagreements" in metrics:
        draft = {
            row["run"]: float(row["relative_auc"]) for row in csv.DictReader(io.StringIO(inputs.text["draft.csv"]))
        }
        values["audit_disagreements"] = sum(
            not np.isclose(draft[run], ratio, rtol=0.01) for run, ratio in ratios.items()
        )
        values["n_runs"] = len(ratios)
        values.update({f"run{run}_ratio": ratio for run, ratio in ratios.items()})
    fit_metrics = ("growth_plateau", "growth_rate", "growth_half_time")
    spread = {}
    if set(fit_metrics).intersection(metrics):
        estimates = []
        for curves in traces.values():
            time = curves[0][0]
            if any(not np.array_equal(t, time) for t, _ in curves):
                raise ValueError("Controls in a run must share timestamps")
            estimates.append(_fit_growth(time, np.median([y for _, y in curves], axis=0)))
        means = np.mean(estimates, axis=0)
        values.update(zip(fit_metrics, means[0], strict=True))
        spread = {
            name: (float(lo), float(hi))
            for name, lo, hi in zip(fit_metrics, means.min(axis=0), means.max(axis=0), strict=True)
        }
    return {**_record(values, metrics), "bounds": spread}


_DATASETS = {
    "microscopy": (_read_microscopy, _score_microscopy),
    "plate": (_read_plate, _score_plate),
    **{name: (plugin.read_inputs, plugin.resolve_answers) for name, plugin in PLUGINS.items()},
}


def read_dataset(library: Path, case: DatasetCase | CohortCase) -> InputFiles:
    """Read artifacts for a non-CT case from the same release library."""
    return _DATASETS[case.domain][0](library, case)


def resolve_dataset(inputs: InputFiles, case: DatasetCase | CohortCase, metrics: tuple[str, ...]):
    """Compute phase-independent measurements on the trusted side."""
    return _DATASETS[case.domain][1](inputs, metrics)
