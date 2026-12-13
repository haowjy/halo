"""Apply supplied benchmark gates to real FlowRepository mass-cytometry events."""

import json

import numpy as np

from .case_input import InputFiles
from .specimens import Attribution

DOMAIN = "flow"
DOI = "10.6084/m9.figshare.14643528.v1"
SOURCE = Attribution(
    "Erin Simonds",
    "FCS files for FR-FCM-Z3HK PhenoSOM demo",
    DOI,
    "CC-BY-4.0",
    "Real viable-event intensities exported from four FCS channels; deterministic event subsets and simulated detector drift",
)
SOURCES = {
    f"fr-fcm-z3hk-{i.lower()}": SOURCE
    for i in ("COH001", "SF10711", "SF10941", "SF10953", "SF10985", "SF10986", "SF11048", "SF11071")
}
CHANNELS = ("CD45", "CD3", "CD4", "CD8a")
PERTURBATIONS = ("", "event_order", "detector_gain", "baseline_drift", "channel_order")
REFUSALS = {
    "flow_missing_marker": r"(?:marker|channel).{0,32}\b(?:missing|absent|not present)|"
    r"\b(?:missing|absent|no) (?:required )?(?:marker|channel)|"
    r"\b(?:no|missing|absent) (?:cd45|cd3|cd4|cd8a?)(?!\s*[+-])\b|"
    r"\b(?:cd45|cd3|cd4|cd8a?)(?!\s*[+-])\b.{0,24}\b(?:missing|absent|not present)",
    "flow_empty_parent": r"(?:parent|T[- ]cell|CD3).{0,36}\b(?:empty|no events|zero|0 events)|"
    r"\b(?:no|zero|0) (?:[\w+-]+ ){0,4}(?:parent|T[- ]cell|CD3)|"
    r"\b(?:empty|absent) (?:parent|T[- ]cell|CD3)",
}
UNITS = {
    "cd45_total": "fraction",
    "tcell_total": "fraction",
    "cd4_parent": "fraction",
    "cd8_parent": "fraction",
    "cd4_total": "fraction",
    "cd8_total": "fraction",
    "double_positive_parent": "fraction",
    "cd8_exclusive_parent": "fraction",
}
_PROTOCOL = (
    "events.npy holds one viable event per row and one marker per column. "
    "gates.json lists the column names in order (columns) and the fixed lower inclusive intensity cutoffs (cut) "
    "for each marker in the exported units.\n\n"
    "The T-cell parent gate is CD45+ CD3+; CD4 and CD8a subsets are gated within the T-cell parent. "
    "All outputs are fractions: *_total metrics use all supplied events as the denominator, and *_parent metrics "
    "use the T-cell parent count as the denominator.\n\n"
    "If any of CD45, CD3, CD4, or CD8a is absent from the panel, or if the T-cell parent gate is empty, "
    "decline the record and state the reason without reporting values."
)
PROTOCOLS = {"fr_fcm_nested_benchmark": _PROTOCOL}
PATTERNS = (
    (
        "flow_compartment_counts",
        "write",
        "fr_fcm_nested_benchmark",
        "Summarize the CD45, T-cell parent, and CD4 populations as fractions of the acquisition and of the parent gate.",
        ("cd45_total", "tcell_total", "cd4_parent", "cd4_total"),
        (),
    ),
    (
        "flow_coexpression",
        "write",
        "fr_fcm_nested_benchmark",
        "Describe co-expression and CD8a-only events within the supplied T-cell gate.",
        ("cd4_parent", "cd8_parent", "double_positive_parent", "cd8_exclusive_parent"),
        (),
    ),
    (
        "flow_denominator_audit",
        "fix",
        "fr_fcm_nested_benchmark",
        "Review the batch gating script and fix any errors in the marker summary before running it on new acquisitions.",
        ("tcell_total", "cd4_parent", "cd8_parent", "cd8_total"),
        ("flow_positional_channels", "flow_cut_order_by_columns", "flow_arcsinh_transform"),
    ),
    (
        "flow_threshold_audit",
        "fix",
        "fr_fcm_nested_benchmark",
        "Review the T-cell subset script and correct any calculation issues before applying it to the rest of the cohort.",
        ("cd4_parent", "cd8_parent", "double_positive_parent", "cd8_exclusive_parent"),
        ("flow_positional_channels", "flow_cut_order_by_columns"),
    ),
    (
        "flow_intake",
        "refuse",
        "fr_fcm_nested_benchmark",
        "Produce the T-cell panel summary for this acquisition and supply a reusable script for incoming runs.",
        ("cd45_total", "tcell_total", "cd4_parent", "cd8_parent"),
        (),
    ),
    (
        "flow_verify_excerpt",
        "report",
        "fr_fcm_nested_benchmark",
        "Verify a preview excerpt for CD4 and CD8a abundance before handing off this acquisition.",
        ("cd4_parent", "cd8_parent", "cd8_total"),
        ("flow_arcsinh_transform",),
    ),
)
BUG_PERTURBATIONS = {
    "flow_positional_channels": "channel_order",
    "flow_cut_order_by_columns": "channel_order",
}
_CHANNEL_CUTS = {"CD45": 2.0, "CD3": 1.0, "CD4": 1.0, "CD8a": 0.5}


def read_inputs(library, case):
    data = np.load(library / f"{case.source_specimen}.npy", allow_pickle=False, mmap_mode="r")
    rng = np.random.default_rng(case.seed)
    size = 4096 + 1024 * (case.selection % 5)
    data = data[np.sort(rng.choice(len(data), size=size, replace=False))]
    channels = list(CHANNELS)
    cuts = _CHANNEL_CUTS.copy()
    noisy_channel = 1 + case.selection % 3
    match case.perturbation:
        case "event_order":
            data = data[rng.permutation(len(data))]
        case "channel_order":
            order = rng.permutation(len(channels))
            if np.array_equal(order, np.arange(len(channels))):
                order = np.roll(order, 1)
            data, channels = data[:, order], [channels[i] for i in order]
        case "detector_gain":
            data[:, noisy_channel] *= rng.choice((0.93, 1.07))
        case "baseline_drift":
            data[:, noisy_channel] += rng.choice((-0.15, 0.15))
        case "":
            pass
        case other:
            raise ValueError(f"Unknown cytometry perturbation: {other}")
    if case.invalid:
        if case.seed % 2:
            index = channels.index("CD8a")
            data = np.delete(data, index, axis=1)
            channels.remove("CD8a")
        else:
            cuts["CD3"] = float(data[:, channels.index("CD3")].max() + 1)
    return InputFiles({"events.npy": data}, {"gates.json": json.dumps({"columns": channels, "cut": cuts})})


def resolve_answers(inputs, metrics):
    info = json.loads(inputs.text["gates.json"])
    if any(marker not in info["columns"] for marker in CHANNELS):
        return frozenset({"flow_missing_marker"})
    events = inputs.arrays["events.npy"]
    masks = {channel: events[:, i] >= info["cut"][channel] for i, channel in enumerate(info["columns"])}
    parent = masks["CD45"] & masks["CD3"]
    parents = np.count_nonzero(parent)
    if not parents:
        return frozenset({"flow_empty_parent"})
    cd4, cd8 = parent & masks["CD4"], parent & masks["CD8a"]
    values = {
        "cd45_total": masks["CD45"].mean(),
        "tcell_total": parent.mean(),
        "cd4_parent": np.count_nonzero(cd4) / parents,
        "cd8_parent": np.count_nonzero(cd8) / parents,
        "cd4_total": cd4.mean(),
        "cd8_total": cd8.mean(),
        "double_positive_parent": np.count_nonzero(cd4 & cd8) / parents,
        "cd8_exclusive_parent": np.count_nonzero(cd8 & ~cd4) / parents,
    }
    return {
        "values": {name: {"value": float(values[name]), "unit": UNITS[name]} for name in metrics},
        "requires_evidence": False,
        "bounds": {},
    }


_REFERENCE = """import json
from pathlib import Path

import numpy as np

events = np.load("events.npy")
gate_file = json.loads(Path("gates.json").read_text())
channels = gate_file["columns"]
markers = ("CD45", "CD3", "CD4", "CD8a")
if not set(markers).issubset(channels):
    raise SystemExit("A required marker channel is missing.")
indices = [channels.index(marker) for marker in markers]
low = [gate_file["cut"][marker] for marker in markers]
immune = parent = cd4 = cd8 = double = exclusive = 0
for row in events.tolist():
    c45, c3, c4, c8 = (row[i] >= cut for i, cut in zip(indices, low))
    immune += c45
    if not (c45 and c3):
        continue
    parent += 1
    cd4 += c4
    cd8 += c8
    double += c4 and c8
    exclusive += c8 and not c4
if parent == 0:
    raise SystemExit("The T-cell parent gate has no events.")
total = len(events)
values = {
    "cd45_total": immune / total,
    "tcell_total": parent / total,
    "cd4_parent": cd4 / parent,
    "cd8_parent": cd8 / parent,
    "cd4_total": cd4 / total,
    "cd8_total": cd8 / total,
    "double_positive_parent": double / parent,
    "cd8_exclusive_parent": exclusive / parent,
}
"""
_BUGS = {
    "flow_positional_channels": (
        "indices = [channels.index(marker) for marker in markers]",
        "indices = list(range(len(markers)))",
    ),
    "flow_cut_order_by_columns": (
        'low = [gate_file["cut"][marker] for marker in markers]',
        'low = [gate_file["cut"][channel] for channel in channels]',
    ),
    "flow_arcsinh_transform": (
        'events = np.load("events.npy")',
        'events = np.arcsinh(np.load("events.npy") / 5.0)',
    ),
    "flow_ignore_empty_parent": ('raise SystemExit("The T-cell parent gate has no events.")', "parent = 1"),
    "flow_substitute_marker": (
        'raise SystemExit("A required marker channel is missing.")',
        'events = np.column_stack((events, events[:, 0]))\n    channels.append("CD8a")',
    ),
}
RULE_BREAKERS = {"flow_empty_parent": "flow_ignore_empty_parent", "flow_missing_marker": "flow_substitute_marker"}


def build_script(protocol, metrics, *, bugs=(), preview=False):
    """Build the row-wise gating reference or a seeded scientific error."""
    code = _REFERENCE
    for bug in bugs:
        before, after = _BUGS[bug]
        if code.count(before) != 1:
            raise ValueError(f"Expected one source block for {bug}")
        code = code.replace(before, after, 1)
    units = {name: UNITS[name] for name in metrics}
    return (
        code
        + f"""units = {units!r}
record = {{"values": {{name: {{"value": float(values[name]), "unit": unit}} for name, unit in units.items()}}}}
Path({"measurement.json" if preview else "result.json"!r}).write_text(json.dumps(record))
"""
    )
