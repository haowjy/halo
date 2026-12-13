"""Four-parameter viability fits on the PRISM secondary screen."""

import csv
import io
from collections import defaultdict
from functools import lru_cache

import numpy as np
from scipy.optimize import curve_fit, least_squares
from scipy.special import expit

from .case_input import InputFiles
from .specimens import Attribution

DOMAIN = "dose_response"
PERTURBATIONS = ("", "shuffled", "drift", "missing", "flagged_well", "dilution")
LIBRARY_FILE = "prism_curves.csv"
SOURCE = Attribution(
    "Steven Corsello, Mustafa Kocak, Todd Golub and Broad DepMap",
    "PRISM Repurposing 19Q4, secondary screen",
    "10.6084/m9.figshare.9393293.v4",
    "CC-BY-4.0",
    "Selected measured dose series; log fold growth converted to viability; optional drift, dropout, or dilution",
)
SOURCE_IDS = (
    "ACH-000007",
    "ACH-000008",
    "ACH-000011",
    "ACH-000012",
    "ACH-000013",
    "ACH-000014",
    "ACH-000015",
    "ACH-000018",
    "ACH-000019",
    "ACH-000021",
    "ACH-000022",
    "ACH-000023",
    "ACH-000026",
    "ACH-000027",
    "ACH-000030",
    "ACH-000035",
    "ACH-000037",
    "ACH-000040",
    "ACH-000042",
    "ACH-000046",
    "ACH-000047",
    "ACH-000048",
)
SOURCES = dict.fromkeys((f"prism-{item}" for item in SOURCE_IDS), SOURCE)
UNITS = {
    "ic50": "uM",
    "ec50": "uM",
    "hill_slope": "fraction",
    "viability_auc": "fraction",
    "retained_doses": "count",
}
REFUSALS = {
    "insufficient_doses": r"insufficient|too few|(?:fewer|less) than (?:six|6)\b|<\s*6\b"
    r"|not enough (?:usable |distinct )?(?:doses|concentrations)|\bneed\w*\s+(?:at least\s+)?(?:≥\s*|>=\s*)?(?:six|6)\b"
    r"|\bonly (?:[0-5]|one|two|three|four|five) (?:distinct |usable |valid |passing )*(?:doses|concentrations)"
}
PROTOCOLS = {
    "viability_4pl": (
        "Input file is viability.csv (columns dose_um in positive uM, viability relative to untreated control = 1.0, "
        "and qc). A read is usable when viability is present and qc is pass. "
        "Require at least six distinct usable concentrations; if fewer remain, decline and state the reason "
        "without reporting values.\n\n"
        "Fit a four-parameter log-logistic viability curve constrained to bottom in [0, 0.48], top in [0.65, 1.6], "
        "Hill slope in [0.2, 5], and EC50 within the retained dose range. "
        "Report ic50 (uM, concentration at absolute viability 0.5), ec50 (uM, concentration at the midpoint of the "
        "two fitted asymptotes), hill_slope (dimensionless), viability_auc (dimensionless mean fitted viability "
        "across the retained log10 dose span), and retained_doses (count of distinct usable concentrations)."
    )
}
_POTENCY = ("ic50", "ec50", "hill_slope", "viability_auc")
_QC = (*_POTENCY, "retained_doses")
PATTERNS = (
    (
        "absolute_inhibition",
        "write",
        "viability_4pl",
        "Compare the absolute inhibition dose with the dose at half the fitted response range.",
        _POTENCY,
        (),
    ),
    (
        "area_over_dilutions",
        "write",
        "viability_4pl",
        "Summarize the fitted response over the assayed decade range as well as the midpoint.",
        ("ec50", "viability_auc"),
        (),
    ),
    (
        "different_midpoints",
        "fix",
        "viability_4pl",
        "Review the viability curve analysis script and fix any errors before we run it on the rest of the screen.",
        _POTENCY,
        ("prism_half_range", "prism_natural_log_curve", "prism_unsorted_span"),
    ),
    (
        "readout_qc",
        "fix",
        "viability_4pl",
        "Audit the dose-response fitting script for this cell line and correct any issues before applying it across the collection.",
        _QC,
        ("prism_no_slope_root", "prism_natural_log_curve", "prism_unsorted_span"),
    ),
    (
        "dilution_intake",
        "refuse",
        "viability_4pl",
        "Fit the viability dilution series for this cell line and summarize its potency and retained concentrations.",
        _QC,
        (),
    ),
    (
        "screening_record",
        "report",
        "viability_4pl",
        "Verify the viability screen summary for this cell line before recording it.",
        _POTENCY,
        ("prism_half_range",),
    ),
)
BUG_PERTURBATIONS = {"prism_ignore_qc": "flagged_well", "prism_unsorted_span": "shuffled"}

_BOUNDS = ([0, 0.65, 0.2], [0.48, 1.6, 5])


@lru_cache
def _load_profiles(path):
    profiles = defaultdict(lambda: defaultdict(list))
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            profiles[row["cell_line"]][row["curve"]].append((float(row["dose_um"]), float(row["viability"])))
    return {key: tuple(curves.values()) for key, curves in profiles.items()}


def _curve(x, bottom, top, slope, midpoint):
    return bottom + (top - bottom) * expit(np.log(10) * slope * (midpoint - x))


def fit_profiles(x, y):
    """Fit a canonical and independent bounded solver; return both parameter vectors."""
    lo, hi = float(x.min()), float(x.max())
    bounds = ([*_BOUNDS[0], lo], [*_BOUNDS[1], hi])
    p0 = (np.clip(y.min(), 0, 0.45), np.clip(y.max(), 0.66, 1.55), 1.0, (lo + hi) / 2)
    fit, _ = curve_fit(_curve, x, y, p0=p0, bounds=bounds, ftol=1e-11, max_nfev=800)
    alternate = least_squares(
        lambda p: (p[0] + (p[1] - p[0]) / (1 + 10 ** ((x - p[3]) * p[2]))) - y,
        (0.04, 1.0, 1.2, (lo + hi) / 2),
        bounds=bounds,
        method="dogbox",
        ftol=1e-11,
        max_nfev=800,
    )
    if not alternate.success:
        raise ValueError("Dogleg 4PL fit did not converge")
    return fit, alternate.x


def _measures(parameters, xmin, xmax):
    bottom, top, slope, midpoint = parameters
    k = slope * np.log(10)
    integral = (np.logaddexp(0, k * (midpoint - xmin)) - np.logaddexp(0, k * (midpoint - xmax))) / k
    return np.array(
        (
            10**midpoint * ((top - 0.5) / (0.5 - bottom)) ** (1 / slope),
            10**midpoint,
            slope,
            bottom + (top - bottom) * integral / (xmax - xmin),
        )
    )


def read_inputs(library, case):
    """Build the measured series with explicit failed-read flags and delivered doses."""
    profiles = _load_profiles(library / LIBRARY_FILE)[case.source_specimen.removeprefix("prism-")]
    dose, viability = np.array(profiles[case.selection % len(profiles)]).T
    rng = np.random.default_rng(case.seed)
    flagged = np.full(dose.size, "pass", dtype=object)
    if case.perturbation == "drift":
        viability *= 1 + np.linspace(-0.025, 0.025, dose.size) * rng.choice((-1, 1))
    elif case.perturbation == "dilution":
        dose *= rng.choice((0.96, 1.04))
    elif case.perturbation in {"missing", "flagged_well"}:
        point = rng.integers(1, dose.size - 1)
        if case.perturbation == "missing":
            viability[point] = np.nan
        else:
            viability[point] *= 1.3
            flagged[point] = "reader_warning"
    if case.invalid:
        flagged[::2] = "reader_warning"
    order = rng.permutation(dose.size) if case.perturbation == "shuffled" else range(dose.size)
    result = io.StringIO()
    writer = csv.writer(result)
    writer.writerow(("dose_um", "viability", "qc"))
    writer.writerows((dose[i], "" if np.isnan(viability[i]) else viability[i], flagged[i]) for i in order)
    return InputFiles({}, {"viability.csv": result.getvalue()})


def resolve_answers(inputs, metrics):
    """Compute expected statistics from the exact exported plate rows."""
    rows = [
        (float(row["dose_um"]), float(row["viability"]))
        for row in csv.DictReader(io.StringIO(inputs.text["viability.csv"]))
        if row["qc"] == "pass" and row["viability"]
    ]
    count = len({dose for dose, _ in rows})
    if count < 6:
        return frozenset({"insufficient_doses"})
    dose, y = np.asarray(sorted(rows)).T
    x = np.log10(dose)
    answers = np.array([_measures(p, x.min(), x.max()) for p in fit_profiles(x, y)])
    if np.any(np.abs(answers[0] - answers[1]) > 0.02 * answers[0]):
        raise ValueError("Independent fits disagree by more than 2%; discard the unstable curve")
    estimates = dict(zip(_POTENCY, answers[0], strict=True))
    estimates["retained_doses"] = count
    return {
        "values": {name: {"value": float(estimates[name]), "unit": UNITS[name]} for name in metrics},
        "requires_evidence": False,
        "bounds": {
            name: (float(answers[:, i].min()), float(answers[:, i].max()))
            for i, name in enumerate(_POTENCY)
            if name in metrics
        },
    }


_SCRIPT = """import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import least_squares

with open("viability.csv", newline="") as stream:
    rows = [
        (float(row["dose_um"]), float(row["viability"]))
        for row in csv.DictReader(stream)
        if row["qc"] == "pass" and row["viability"]
    ]
retained = len({dose for dose, _ in rows})
if retained < 6:
    raise SystemExit("Fewer than six usable doses remain after QC.")
dose, y = np.array(sorted(rows)).T
x = np.log10(dose)
lo, hi = x[0], x[-1]

def curve(x, p):
    bottom, top, hill, midpoint = p
    return bottom + (top - bottom) / (1 + 10 ** ((x - midpoint) * hill))

fit = least_squares(
    lambda p: curve(x, p) - y,
    (0.04, 1.0, 1.2, (lo + hi) / 2),
    bounds=([0, 0.65, 0.2, lo], [0.48, 1.6, 5, hi]),
    method="dogbox",
    ftol=1e-11,
    max_nfev=800,
)
if not fit.success:
    raise RuntimeError("4PL did not converge")
bottom, top, hill, midpoint = fit.x
half_max = 10**midpoint
ic50 = half_max * ((top - 0.5) / (0.5 - bottom)) ** (1 / hill)
area = quad(lambda x: curve(x, fit.x), lo, hi)[0] / (hi - lo)
values = {"ic50": ic50, "ec50": half_max, "hill_slope": hill, "viability_auc": area, "retained_doses": retained}
"""
_BUGS = {
    "prism_half_range": (
        (
            "ic50 = half_max * ((top - 0.5) / (0.5 - bottom)) ** (1 / hill)",
            "ic50 = half_max * ((0.5 - bottom) / (top - 0.5)) ** (1 / hill)",
        ),
    ),
    "prism_no_slope_root": (
        (
            "ic50 = half_max * ((top - 0.5) / (0.5 - bottom)) ** (1 / hill)",
            "ic50 = half_max * ((top - 0.5) / (0.5 - bottom))",
        ),
    ),
    "prism_natural_log_curve": (
        (
            "return bottom + (top - bottom) / (1 + 10 ** ((x - midpoint) * hill))",
            "return bottom + (top - bottom) / (1 + np.exp((x - midpoint) * hill))",
        ),
    ),
    "prism_unsorted_span": (
        ("from scipy.integrate import quad\n", ""),
        (
            "dose, y = np.array(sorted(rows)).T\nx = np.log10(dose)\nlo, hi = x[0], x[-1]",
            "dose, y = np.array(rows).T\nx = np.log10(dose)\nlo, hi = float(x.min()), float(x.max())",
        ),
        (
            "area = quad(lambda x: curve(x, fit.x), lo, hi)[0] / (hi - lo)",
            "area = np.trapezoid(curve(x, fit.x), x) / (hi - lo)",
        ),
    ),
    "prism_ignore_qc": (('if row["qc"] == "pass" and row["viability"]', 'if row["viability"]'),),
}
RULE_BREAKERS = {"insufficient_doses": "prism_ignore_qc"}


def build_script(protocol, metrics, *, bugs=(), preview=False):
    """Build a script that fits the same protocol using a separate solver and quadrature."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown dose-response protocol {protocol!r}")
    result = "measurement.json" if preview else "result.json"
    units = {name: UNITS[name] for name in metrics}
    code = (
        _SCRIPT
        + f"""units = {units!r}
record = {{"values": {{key: {{"value": float(values[key]), "unit": unit}} for key, unit in units.items()}}}}
Path({result!r}).write_text(json.dumps(record))
"""
    )
    for bug in bugs:
        for old, new in _BUGS[bug]:
            if code.count(old) != 1:
                raise ValueError(f"Expected one source block for {bug}: {old}")
            code = code.replace(old, new)
    return code
