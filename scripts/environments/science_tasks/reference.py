"""Independent CPU solver that reads only the serialized workspace tables."""

import csv
import math
from collections import defaultdict

import numpy as np
from scipy import stats
from scipy.optimize import least_squares

BUGS = {
    "pk": ("log10_slope", "include_ineligible"),
    "diagnostic": ("ignore_exclusions", "cohort_ppv"),
    "kinetics": ("omit_blanks", "ignore_plate_qc"),
    "expression": ("ddof0", "natural_log", "no_bh"),
}


def _rows(files, stem):
    return list(csv.DictReader(line for line in files[f"{stem}.csv"].splitlines() if not line.startswith("#")))


def _pk(files, spec, bug):
    samples = defaultdict(list)
    for row in _rows(files, "samples"):
        if row["concentration_mg_l"] == "NA":
            continue
        hour, amount = float(row["hour"]), float(row["concentration_mg_l"])
        if hour == 0 or amount >= float(spec["lloq"]):
            samples[row["subject"]].append((hour, amount))
    volume = []
    half_life = []
    clearance = []
    for subject in _rows(files, "subjects"):
        if (subject["site"], subject["formulation"]) != (spec["site"], spec["formulation"]):
            continue
        if subject["eligible"] != "yes" and bug != "include_ineligible":
            continue
        times, values = np.asarray(sorted(samples[subject["subject"]])).T
        k = int(spec["terminal_n"])
        transform = np.log10 if bug == "log10_slope" else np.log
        lam = -stats.linregress(times[-k:], transform(values[-k:])).slope
        auc = np.trapezoid(values, times)
        volume.append(auc)
        half_life.append(np.log(2) / lam)
        clearance.append(float(subject["dose_mg"]) / (auc + values[-1] / lam))
    return {
        "n": len(volume),
        "mean_auc": np.mean(volume),
        "mean_half_life": np.mean(half_life),
        "mean_clearance": np.mean(clearance),
    }


def _diagnostic(files, spec, bug):
    scores = {
        row["patient"]: float(row["index_score"])
        for row in _rows(files, "assays")
        if row["run"] == "primary"
        and row["index_score"] != "NA"
        and (row["qc"] == "pass" or bug == "ignore_exclusions")
    }
    counts = [[0, 0], [0, 0]]
    for row in _rows(files, "patients"):
        if row["patient"] not in scores or row["biopsy"] == "NA" or row["site"] != spec["site"]:
            continue
        if bug != "ignore_exclusions" and (int(row["age"]) < int(spec["min_age"]) or row["pretreated"] == "yes"):
            continue
        counts[int(row["biopsy"])][scores[row["patient"]] >= float(spec["cutoff"])] += 1
    (tn, fp), (fn, tp) = counts
    prevalence = (tp + fn) / (tp + fp + tn + fn) if bug == "cohort_ppv" else float(spec["prevalence"])
    sensitivity, specificity = tp / (tp + fn), tn / (tn + fp)
    fisher = stats.fisher_exact(np.asarray(counts))
    return {
        "n": tp + tn + fn + fp,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv_standardized": 1 / (1 + (1 - specificity) * (1 / prevalence - 1) / sensitivity),
        "odds_ratio": fisher.statistic,
        "fisher_p": fisher.pvalue,
    }


def _kinetics(files, spec, bug):
    factors = {
        row["plate"]: float(row["response_factor"])
        for row in _rows(files, "plates")
        if row["batch"] == spec["batch"] and (row["qc"] == "pass" or bug == "ignore_plate_qc")
    }
    wells = defaultdict(lambda: defaultdict(list))
    for row in _rows(files, "rates"):
        if row["plate"] in factors and row["signal_per_min"] != "NA":
            wells[row["plate"], float(row["substrate_mm"])][row["well_type"]].append(float(row["signal_per_min"]))
    x, y = [], []
    for (plate, substrate), groups in wells.items():
        blank = 0 if bug == "omit_blanks" else np.mean(groups["blank"])
        x.append(substrate)
        y.append((np.mean(groups["sample"]) - blank) / factors[plate])
    x, y = np.array(x), np.array(y)

    def residual(log_parameters):
        km, vmax = np.exp(log_parameters)
        return vmax / (1 + km / x) - y

    fit = least_squares(residual, [0, 0], ftol=1e-12, xtol=1e-12, gtol=1e-12)
    if not fit.success:
        raise ValueError(f"Independent kinetic fit failed: {fit.message}")
    km, vmax = np.exp(fit.x)
    return {"n_points": len(x), "km": km, "vmax": vmax}


def _expression(files, spec, bug):
    meta = {
        row["sample"]: (row["group"], float(row["size_factor"]))
        for row in _rows(files, "samples")
        if row["qc"] == "pass" and row["batch"] == spec["batch"]
    }
    data = defaultdict(lambda: defaultdict(list))
    for row in _rows(files, "counts"):
        if row["sample"] not in meta or row["raw_count"] == "NA":
            continue
        group, factor = meta[row["sample"]]
        transform = math.log if bug == "natural_log" else math.log2
        data[row["gene"]][group].append(transform(1 + int(row["raw_count"]) / factor))

    pvalues = []
    for groups in data.values():
        treated, vehicle = groups["treated"], groups["vehicle"]
        if bug == "ddof0":
            a, b = len(treated), len(vehicle)
            statistic = stats.ttest_ind_from_stats(
                np.mean(treated), np.std(treated), a, np.mean(vehicle), np.std(vehicle), b, equal_var=False
            )
        else:
            statistic = stats.ttest_ind(treated, vehicle, equal_var=False)
        pvalues.append(statistic.pvalue)
    index = list(data).index(spec["target"])
    treated, vehicle = data[spec["target"]]["treated"], data[spec["target"]]["vehicle"]
    return {
        "n_treated": len(treated),
        "n_vehicle": len(vehicle),
        "log2_effect": np.mean(treated) - np.mean(vehicle),
        "welch_p": pvalues[index],
        "bh_fdr": pvalues[index] if bug == "no_bh" else stats.false_discovery_control(pvalues)[index],
    }


SOLVERS = {"pk": _pk, "diagnostic": _diagnostic, "kinetics": _kinetics, "expression": _expression}


def solve(files, kind, bug=None) -> dict[str, float]:
    (spec,) = _rows(files, "analysis")
    return {key: float(value) for key, value in SOLVERS[kind](files, spec, bug).items()}
