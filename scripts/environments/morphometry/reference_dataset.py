"""Reference programs for fluorescence microscopy and plate-reader analyses."""

from .protocol import UNITS

_NUCLEI = """import json
from pathlib import Path

import numpy as np

labels = np.load("labels.npy")
intensity = np.load("fluorescence.npy")
grid = json.loads(Path("scan.json").read_text())
ids = sorted(set(np.unique(labels)) - {0})
if not ids:
    raise SystemExit("There are no labeled nuclei.")
{cv_guard}
voxel = np.prod(grid["spacing_zyx_um"])
volumes = np.array([np.count_nonzero(labels == label) * voxel for label in ids])
readings = [intensity[labels == label].mean() for label in ids]
values = {
    "n_nuclei": len(ids),
    "mean_nuclear_volume": volumes.mean(),
    "nuclear_volume_cv": volumes.std(ddof=1) / volumes.mean() if len(ids) > 1 else 0,
    "mean_nuclear_intensity": np.mean(readings),
}
"""

_PLATE = """import csv
import json
from collections import defaultdict
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, median, stdev

from scipy.stats import t

with open("plate_layout.csv", newline="") as stream:
    roles = {row["well"]: row["role"] for row in csv.DictReader(stream)}
excluded = set()
if Path("well_qc.csv").exists():
    with open("well_qc.csv", newline="") as stream:
        excluded = {(row["run"], row["well"]) for row in csv.DictReader(stream)}
by_run = defaultdict(lambda: defaultdict(list))
with open("kinetics.csv", newline="") as stream:
    for row in csv.DictReader(line for line in stream if not line.startswith("#")):
        hour = float(row["time_h"])
        if hour <= 60:
            if (row["run"], row["well"]) in excluded:
                continue
            by_run[row["run"]][row["well"]].append((hour, float(row["od600"])))
controls = []
relative_auc = []
ratios_by_run = {}
for run, wells in by_run.items():
    areas = defaultdict(list)
    for well, points in wells.items():
        points.sort()
        if not all(isfinite(value) for _, value in points):
            continue
        origin = points[0][1]
        corrected = [(hour, max(0, value - origin)) for hour, value in points]
        area = sum((b - a) * (g + h) / 2 for (a, g), (b, h) in zip(corrected, corrected[1:]))
        areas[roles[well]].append(area)
    if not areas["control"]:
        raise SystemExit("Missing controls in a plate run.")
    if not areas["sample"]:
        raise SystemExit("No samples in a plate run.")
    mid = median(areas["control"])
    if mid <= 0:
        raise SystemExit("The control median is zero.")
    controls.append(mid)
    ratios_by_run[run] = mean(areas["sample"]) / mid
    relative_auc.append(ratios_by_run[run])
avg, sd = mean(relative_auc), stdev(relative_auc)
values = {
    "mean_relative_auc": avg,
    "sd_relative_auc": sd,
    "mean_control_auc": mean(controls),
    "paired_p": 2 * t.sf(abs((avg - 1) * sqrt(len(relative_auc)) / sd), df=len(relative_auc) - 1),
}
"""

_FIT_IMPORTS = """import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit

"""
_FIT = """def curve(parameters, hours):
    k, r, midpoint = parameters
    return k * expit(r * (hours - midpoint))

fit_rows = []
for plate in by_run.values():
    series = np.array([
        sorted(points) for well, points in plate.items()
        if roles[well] == "control" and all(isfinite(value) for _, value in points)
    ])
    hour = series[0, :, 0]
    signal = series[:, :, 1]
    control = np.median(np.maximum(signal - signal[:, :1], 0), axis=0)
    start = (np.max(control), 0.25, float(hour[len(hour) // 3]))
    fit = least_squares(lambda p: curve(p, hour) - control, start, bounds=(0, [5, 5, 60]))
    fit_rows.append(fit.x)
values.update(zip(("growth_plateau", "growth_rate", "growth_half_time"), np.mean(fit_rows, axis=0)))

"""

# Each bug is a sequence of edits; a dropped step takes its now-unused inputs with it.
_BUGS = {
    "plate_fit_mean_trace": (("control = np.median", "control = np.mean"),),
    "plate_fit_baseline": (("signal - signal[:, :1]", "signal"),),
    "nucleus_background": (("sorted(set(np.unique(labels)) - {0})", "sorted(set(np.unique(labels)))"),),
    "nucleus_cubic_grid": (('np.prod(grid["spacing_zyx_um"])', 'grid["spacing_zyx_um"][0] ** 3'),),
    "nucleus_pool_intensity": (
        ("readings = [intensity[labels == label].mean() for label in ids]\n", ""),
        ("np.mean(readings)", "intensity.mean()"),
    ),
    "nucleus_population_cv": (("volumes.std(ddof=1)", "volumes.std(ddof=0)"),),
    "nucleus_cv_variance": (("volumes.std(ddof=1)", "volumes.var(ddof=1)"),),
    "nucleus_bbox_volume": (
        (
            "np.count_nonzero(labels == label) * voxel",
            "np.prod(np.ptp(np.argwhere(labels == label), axis=0) + 1) * voxel",
        ),
    ),
    "nucleus_mid_slice": (
        (
            'labels = np.load("labels.npy")\nintensity = np.load("fluorescence.npy")',
            'labels = np.load("labels.npy")\n'
            'intensity = np.load("fluorescence.npy")\n'
            "labels = labels[labels.shape[0] // 2]\n"
            "intensity = intensity[intensity.shape[0] // 2]",
        ),
    ),
    "nucleus_empty_count": (('raise SystemExit("There are no labeled nuclei.")', "print('No labeled nuclei.')"),),
    "plate_audit_window": (("if hour <= 60:", "if hour <= 48:"),),
    "plate_audit_baseline": (("origin = points[0][1]", "origin = 0"),),
    "plate_baseline": (("origin = points[0][1]", "origin = 0"),),
    "plate_clock": (("(b - a) * (g + h)", "(g + h)"),),
    "plate_full_time": (("if hour <= 60:", "if True:"),),
    "plate_sample_pool": (
        (
            'ratios_by_run[run] = mean(areas["sample"]) / mid',
            'ratios_by_run[run] = mean(areas["sample"])',
        ),
    ),
    "plate_mean_control": (
        ("from statistics import mean, median, stdev", "from statistics import mean, stdev"),
        ('mid = median(areas["control"])', 'mid = mean(areas["control"])'),
    ),
    "plate_run_spread": (
        (
            "avg, sd = mean(relative_auc), stdev(relative_auc)",
            "avg, sd = mean(relative_auc), stdev(relative_auc) / sqrt(len(relative_auc))",
        ),
    ),
    "plate_missing_controls": (('raise SystemExit("Missing controls in a plate run.")', "continue"),),
    "archive_plate_join": (
        (
            'layout = np.genfromtxt("plate_layout.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")\n'
            'roles = dict(zip(layout["well"], layout["role"]))\n',
            "",
        ),
        ("areas[roles[well]].append(area)", 'areas["control" if well.endswith("1") else "sample"].append(area)'),
    ),
    "archive_plate_window": ((' & (batch["time_h"] <= 60)', ""),),
    "archive_plate_baseline": ((' - trace["od600"][0]', ""),),
    "archive_plate_unsorted_time": (('        trace.sort(order="time_h")\n', ""),),
    "archive_plate_pooled_control": (
        (
            '    normalizers.append(control)\n    responses.append(np.mean(areas["sample"]) / control)\n',
            '    normalizers.append(control)\n    responses.append(np.mean(areas["sample"]))\n'
            "responses = [area / np.mean(normalizers) for area in responses]\n",
        ),
    ),
    "plate_join": (
        (
            'with open("plate_layout.csv", newline="") as stream:\n'
            '    roles = {row["well"]: row["role"] for row in csv.DictReader(stream)}\n',
            "",
        ),
        ("areas[roles[well]].append(area)", 'areas["control" if well.endswith("1") else "sample"].append(area)'),
    ),
    "plate_unsorted_time": (("        points.sort()\n", ""),),
    "plate_pooled_control": (
        ("relative_auc = []\n", ""),
        (
            '    controls.append(mid)\n    ratios_by_run[run] = mean(areas["sample"]) / mid\n    relative_auc.append(ratios_by_run[run])\n',
            '    controls.append(mid)\n    ratios_by_run[run] = mean(areas["sample"])\n'
            "control_mean = mean(controls)\n"
            "ratios_by_run = {run: area / control_mean for run, area in ratios_by_run.items()}\n"
            "relative_auc = list(ratios_by_run.values())\n",
        ),
    ),
}


def build_dataset_script(domain, metrics, *, bugs=(), preview=False, archive=False):
    """Generate a standalone program from the domain's reference calculation."""
    if domain == "microscopy":
        cv_guard = (
            'if len(ids) < 2:\n    raise SystemExit("CV needs at least two nuclei.")\n'
            if "nuclear_volume_cv" in metrics
            else ""
        )
        code = _NUCLEI.replace("{cv_guard}", cv_guard)
    else:
        code = _PLATE_ARCHIVE if archive else _PLATE
    if "audit_disagreements" in metrics:
        code += _AUDIT
    if "growth_rate" in metrics:
        code = _FIT_IMPORTS + code + _FIT
    units = {name: UNITS[name] for name in metrics}
    code += f"""units = {units!r}
record = {{"values": {{key: {{"value": float(values[key]), "unit": unit}} for key, unit in units.items()}}}}
Path({"measurement.json" if preview else "result.json"!r}).write_text(json.dumps(record))
"""
    for bug in bugs:
        for before, after in _BUGS[bug]:
            if code.count(before) != 1:
                raise ValueError(f"Expected one source block for {bug}: {before}")
            code = code.replace(before, after)
    return code


_AUDIT = """with open("draft.csv", newline="") as stream:
    old = {row["run"]: float(row["relative_auc"]) for row in csv.DictReader(stream)}
values["n_runs"] = len(ratios_by_run)
values["audit_disagreements"] = sum(
    abs(old[run] - reading) > 0.01 * abs(reading) for run, reading in ratios_by_run.items()
)
values.update({f"run{run}_ratio": reading for run, reading in ratios_by_run.items()})
"""


_PLATE_ARCHIVE = """import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_1samp

with open("kinetics.csv") as stream:
    series = np.genfromtxt([line for line in stream if not line.startswith("#")],
                           delimiter=",", names=True, dtype=None, encoding="utf-8")
layout = np.genfromtxt("plate_layout.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
roles = dict(zip(layout["well"], layout["role"]))
excluded = set()
if Path("well_qc.csv").exists():
    qc = np.genfromtxt("well_qc.csv", delimiter=",", names=True, dtype=None, encoding="utf-8", ndmin=1)
    excluded = set(zip(qc["run"], qc["well"]))
responses = []
normalizers = []
for run in np.unique(series["run"]):
    batch = series[series["run"] == run]
    areas = {"control": [], "sample": []}
    for well in np.unique(batch["well"]):
        if (run, well) in excluded:
            continue
        trace = batch[(batch["well"] == well) & (batch["time_h"] <= 60)]
        trace.sort(order="time_h")
        if not np.isfinite(trace["od600"]).all():
            continue
        readings = trace["od600"] - trace["od600"][0]
        area = np.trapezoid(np.maximum(readings, 0), x=trace["time_h"])
        areas[roles[well]].append(area)
    if not areas["control"]:
        raise SystemExit("Missing controls in a plate run.")
    if not areas["sample"]:
        raise SystemExit("No samples in a plate run.")
    control = np.median(areas["control"])
    if control <= 0:
        raise SystemExit("The control median is zero.")
    normalizers.append(control)
    responses.append(np.mean(areas["sample"]) / control)
values = {
    "mean_relative_auc": np.mean(responses),
    "sd_relative_auc": np.std(responses, ddof=1),
    "mean_control_auc": np.mean(normalizers),
    "paired_p": ttest_1samp(responses, 1).pvalue,
}
"""
