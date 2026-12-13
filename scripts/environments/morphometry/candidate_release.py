"""Build v6 candidate recipes and keep their source groups separate."""

from dataclasses import dataclass, replace

import numpy as np

from ..workspace_layout import render_protocol
from .case_input import WHOLE_BONE, DatasetCase
from .layout import build_layout, render_program
from .protocol import PROTOCOLS
from .reference_dataset import build_dataset_script
from .reference_output import build_output_script, plain_starter_output
from .reference_scan import build_scan_script
from .reference_whole_bone import build_whole_bone_script
from .release import EVAL_REQUESTS, METHOD_SOURCES, TRAIN_REQUESTS, Request, build_scan_case
from .research_tasks import MICROSCOPY_REQUESTS, PLATE_TRAIN_REQUESTS
from .source_plugins import PLUGINS
from .specimens import MICROSCOPY_SPECIMENS, PLATE_SPECIMENS, SPLIT_SPECIMENS
from .tasks import BONE_PREFIX, SOURCE_ATTRIBUTION, SplitTask
from .volumes import BONE_PERTURBATIONS

_WRITE_STUB = '''"""Complete the calculation defined in {protocol}."""

from pathlib import Path

WORKDIR = Path(".")
'''

_TRAIN = {
    "bone": 415,
    "plate": 150,
    "dose_response": 230,
    "qpcr": 220,
    "cell_imaging": 220,
    "colocalization": 170,
    "materials": 145,
    "flow": 100,
}
_EVAL = {"bone": 35, "plate": 30, "microscopy": 30, "clinical": 55}
COUNTS = {"train": sum(_TRAIN.values()), "eval": sum(_EVAL.values())}

REPORT_FORMATS = ("json", "csv", "md", "txt")
_PLATE_VARIATION = (
    "instrument_preamble",
    "swapped_wells",
    "edge_well",
    "reader_drift",
    "outlier_well",
    "missing_reading",
)
_PLATE_FAILURE = ("missing_controls", "missing_samples", "zero_control")
_PLATE_AUDIT = Request(
    "reconcile_plate_runs",
    "fix",
    "",
    "plate_audit_v6",
    "Reconcile the exported run-by-run table against the plate readings and fix any issues in the audit script.",
    ("audit_disagreements", "n_runs", "run1_ratio", "run2_ratio", "run3_ratio", "run4_ratio"),
    ("plate_unsorted_time", "plate_join", "plate_pooled_control"),
)
_ARCHIVE_EXTRA = (
    Request(
        "archive_network",
        "write",
        "",
        "archive",
        "Measure connectivity density and trabecular architecture for the archived specimen series.",
        ("TV", "Conn.D", "Tb.Th", "Tb.N"),
    ),
    Request(
        "archive_surface",
        "write",
        "",
        "archive",
        "Measure tissue volume, bone volume, and bone surface for the archived specimen series.",
        ("TV", "BV", "BV/TV", "BS"),
    ),
)
_ARCHIVE_PLATES = (
    Request(
        "archive_kinetic_parameters",
        "write",
        "",
        "plate_archive_v6",
        "Estimate the control growth-curve parameters from the archived reader trajectories.",
        ("growth_plateau", "growth_rate", "growth_half_time"),
    ),
    Request(
        "archive_plate_discrepancy",
        "fix",
        "",
        "plate_archive_v6",
        "Review the archived plate summary script and fix any errors in the per-run response calculation.",
        ("mean_control_auc", "mean_relative_auc", "sd_relative_auc", "paired_p"),
        ("archive_plate_join", "archive_plate_unsorted_time", "archive_plate_pooled_control"),
    ),
    Request(
        "archive_plate_failures",
        "refuse",
        "",
        "plate_archive_v6",
        "Summarize the control growth and normalized sample response from the archived plate recordings.",
        ("mean_control_auc", "mean_relative_auc", "sd_relative_auc", "paired_p"),
    ),
)
_STACK_COUNT = Request(
    "archived_stack_mean",
    "write",
    "",
    "nuclei_v6",
    "Compare the annotated nuclear volumes before interpreting intensity differences in the time series.",
    ("n_nuclei", "mean_nuclear_volume", "nuclear_volume_cv", "mean_nuclear_intensity"),
)
_STACK_CV = replace(
    _STACK_COUNT,
    name="archived_stack_intake",
    kind="refuse",
    framing="Screen fields in the time series before recording their nuclear volume and intensity summaries.",
)


@dataclass(frozen=True)
class VariantControls:
    """Set weights and difficulty without changing protocols or expected answers."""

    max_bugs: int = 2
    partial_starter_every: int = 4
    invalid_write_every: int = 7
    clean_every: int = 5
    valid_refuse_visible: float = 0.65
    clean_eval_preview_every: int = 3


def _from_dataset(patterns, protocol, *, method):
    return tuple(Request(p.name, p.kind, method, protocol, p.framing, p.metrics, p.bugs) for p in patterns)


def candidate_bank(domain, split):
    match domain:
        case "bone":
            base = TRAIN_REQUESTS if split == "train" else (*EVAL_REQUESTS, *_ARCHIVE_EXTRA)
            edits = {"cutoff_tie_otsu": "bone_outside_region", "exclude_tie": "invert_phase"}
            recipes = tuple(
                replace(
                    p,
                    protocol=f"{p.protocol}_v6",
                    bugs=tuple(edits.get(bug, bug) for bug in p.bugs),
                )
                for p in base
            )
            specimens = tuple(s for s in SPLIT_SPECIMENS[split] if split == "train" or s.startswith("ormir-"))
            return recipes, specimens
        case "plate":
            recipes = (
                (*_from_dataset(PLATE_TRAIN_REQUESTS, "plate_v6", method=""), _PLATE_AUDIT)
                if split == "train"
                else _ARCHIVE_PLATES
            )
            return recipes, PLATE_SPECIMENS[split]
        case "microscopy":
            profiles = _from_dataset(MICROSCOPY_REQUESTS, "nuclei_v6", method="")
            return (*profiles, _STACK_COUNT, _STACK_CV), MICROSCOPY_SPECIMENS[split]
        case _:
            plugin = PLUGINS[domain]
            return tuple(
                Request(name, kind, "", protocol, prompt, metrics, bugs)
                for name, kind, protocol, prompt, metrics, bugs in plugin.PATTERNS
            ), tuple(plugin.SOURCES)


def _reference(domain, protocol, metrics, *, bugs=(), preview=False):
    if domain == WHOLE_BONE:
        return build_whole_bone_script(protocol, bugs)
    if domain == "bone":
        return build_scan_script(protocol, metrics, bugs=bugs, preview=preview)
    if domain in PLUGINS:
        return PLUGINS[domain].build_script(protocol, metrics, bugs=bugs, preview=preview)
    return build_dataset_script(
        domain,
        metrics,
        bugs=bugs,
        preview=preview,
        archive=protocol == "plate_archive_v6" and "growth_rate" not in metrics,
    )


def build_reference(task, *, bugs=(), preview=False, canonical=False):
    """Build the runnable program for a v6 task, with seed mutations when requested."""
    source = _reference(
        getattr(task.visible_case, "domain", "bone"),
        task.protocol,
        task.metrics,
        bugs=bugs,
        preview=preview,
    )
    if task.layout:
        paths = task.layout.inputs
        if preview:
            paths = {**paths, "measurement.json": task.layout.starter_output("json")}
        source = render_program(source, paths)
    return source if preview or canonical else build_output_script(source, task.report_file)


def build_flexible_task(task: SplitTask, seed: int, split: str) -> SplitTask:
    """Relocate a candidate workspace without changing its case recipes or protocol facts."""
    if task.layout or not task.id.startswith((f"analysis-v6-{split}-", f"{BONE_PREFIX}-{split}-")):
        raise ValueError(f"{task.id}: expected an original candidate task in {split}")
    starter = task.workspace_files.get("measure.py") if task.family != "refuse" else None
    layout = build_layout(
        task.id, seed, split, getattr(task.visible_case, "domain", "bone"), has_starter=starter is not None
    )
    files = {
        layout.protocol_path: render_protocol(
            task.workspace_files["PROTOCOL.txt"], layout.inputs, layout.protocol_style
        )
    }
    if starter is not None:
        paths = {**layout.inputs, "PROTOCOL.txt": layout.protocol_path}
        if task.family == "fix":
            paths["result.json"] = layout.starter_output("json")
        elif task.family == "report":
            paths["measurement.json"] = layout.starter_output("json")
        files[layout.starter_path] = render_program(starter, paths).replace("PROTOCOL.txt", layout.protocol_path)
    return replace(task, workspace_files=files, layout=layout)


def without_empty_write_starter(task: SplitTask) -> SplitTask:
    """Remove exactly the generated path-only stub, not an analysis starter."""
    if task.family != "write" or not task.layout or not task.starter_path:
        return task
    if task.workspace_files[task.starter_path] != _WRITE_STUB.format(protocol=task.protocol_path):
        return task
    return replace(
        task,
        workspace_files={name: body for name, body in task.workspace_files.items() if name != task.starter_path},
        layout=replace(task.layout, starter_path=None),
    )


def draw_bugs(recipe, cycle, rng, knobs):
    if not recipe.bugs:
        return ()
    if recipe.kind == "report" and cycle % knobs.clean_eval_preview_every == 0:
        return (recipe.bugs[0],)
    count = int(rng.integers(1, min(knobs.max_bugs, len(recipe.bugs)) + 1))
    return tuple(sorted(rng.choice(recipe.bugs, size=count, replace=False).tolist()))


def invalid_cases(recipe, cycle, rng, knobs):
    if recipe.kind == "refuse":
        indexes = {int(rng.integers(1, 3))}
        if rng.random() >= knobs.valid_refuse_visible:
            indexes.add(0)
        return indexes
    if recipe.kind == "write" and cycle % knobs.invalid_write_every == 0:
        return {int(rng.integers(1, 3))}
    return set()


def build_scan_cases(recipe, sources, rng, invalid, bugs):
    """Draw scan recipes for an already chosen, ordered specimen set."""
    cases = []
    for i, specimen in enumerate(sources):
        case = build_scan_case(rng, specimen, recipe, i)
        reason = recipe.rejection if recipe.kind == "refuse" else "empty"
        mode = reason if i in invalid and reason != "anisotropic" else "mixed"
        spheres = any(name in recipe.metrics for name in ("Tb.Th", "Tb.Sp", "Tb.N"))
        perturbation = str(rng.choice(BONE_PERTURBATIONS))
        cases.append(
            replace(
                case,
                anisotropic=not spheres or (i in invalid and reason == "anisotropic"),
                roi_mode=mode,
                geometry="box" if "missed_box_end" in bugs or "archive_extent" in bugs else case.geometry,
                perturbation=perturbation,
            )
        )
    return cases


def _cases(domain, recipe, specimens, rng, cycle, bugs, knobs):
    if "growth_rate" in recipe.metrics:
        specimens = tuple(s for s in specimens if s not in {"yeast-05", "yeast-09"})
    sources = rng.choice(specimens, size=3, replace=False).tolist()
    invalid = invalid_cases(recipe, cycle, rng, knobs)
    if domain == "bone":
        return build_scan_cases(recipe, sources, rng, invalid, bugs)
    if domain == "plate":
        variants, selections = _PLATE_VARIATION, 32
    elif domain == "microscopy":
        variants, selections = ("photobleaching", "defocus"), 4
    else:
        variants, selections = PLUGINS[domain].PERTURBATIONS, 32
    forced = [
        getattr(PLUGINS.get(domain), "BUG_PERTURBATIONS", {})[bug]
        for bug in bugs
        if bug in getattr(PLUGINS.get(domain), "BUG_PERTURBATIONS", {})
    ]
    cases = []
    for i, specimen in enumerate(sources):
        variant = "" if (cycle + i) % knobs.clean_every == 0 else str(rng.choice(variants))
        selection = int(rng.integers(selections))
        if domain == "plate":
            # Do not mix unrelated plate layouts in a fitted control-curve series.
            if "growth_rate" in recipe.metrics:
                selection %= 8
            variant = str(rng.choice(_PLATE_FAILURE)) if i in invalid else variant or "shuffled"
        if recipe.name == "reconcile_plate_runs":
            variant = "audit"
            selection = selection % 8 + 8
        if domain == "microscopy" and i in invalid and "nuclear_volume_cv" in recipe.metrics:
            variant = "single_nucleus" if cycle % 2 == 0 else variant
        if forced and i >= 1 and i not in invalid:
            variant = forced[(i - 1) % len(forced)]
        cases.append(DatasetCase(int(rng.integers(1, 2**62)), specimen, domain, selection, i in invalid, variant))
    return cases


def build_candidate_task(task_id, domain, recipe, cases, source, extension, *, bugs=(), partial_starter=False):
    """Write the task contract around a selected set of case recipes."""
    visible, *hidden = cases
    report_file = f"result.{extension}"
    files = {"PROTOCOL.txt": PROTOCOLS[recipe.protocol].text}
    kind = recipe.kind
    if kind in {"fix", "report"}:
        files["measure.py"] = plain_starter_output(
            _reference(domain, recipe.protocol, recipe.metrics, bugs=bugs, preview=kind == "report"),
            recipe.metrics,
        )
    elif partial_starter:
        files["measure.py"] = _WRITE_STUB.format(protocol="PROTOCOL.txt")
    action = {
        "report": "Verify the preview and supply the measurements for this case.",
        "fix": "Repair measure.py, which must run with no arguments on fresh cases.",
        "write": "Supply measure.py, runnable without arguments on fresh cases.",
        "refuse": "Supply measure.py, runnable without arguments on fresh cases.",
    }[kind]
    record = f"Write {report_file} for valid inputs, with the requested measurements and units."
    if extension == "csv":
        record += " Include metric, value and unit columns, or put units in the column headings."
    prompt = f"{recipe.framing}\n\n{action} Use PROTOCOL.txt. {record} Requested: {', '.join(recipe.metrics)}."
    return SplitTask(
        id=task_id,
        prompt=prompt,
        template_prompt=prompt,
        family=kind,
        metrics=recipe.metrics,
        bug_ids=bugs,
        workspace_files=files,
        visible_case=visible,
        hidden_cases=tuple(hidden) if kind != "report" else (),
        split_family=recipe.name,
        difficulty="guided" if "measure.py" in files and kind == "write" else "pipeline",
        source_specimen=visible.source_specimen,
        source_licence=source.licence,
        source_doi=source.doi,
        protocol=recipe.protocol,
        report_file=report_file,
        method_source=METHOD_SOURCES.get(recipe.method, f"https://doi.org/{source.doi}"),
        strict_report_format=kind == "fix",
    )


def _task(split, index, domain, recipe, specimens, rng, cycle, knobs):
    bugs = draw_bugs(recipe, cycle, rng, knobs)
    cases = _cases(domain, recipe, specimens, rng, cycle, bugs, knobs)
    return build_candidate_task(
        f"analysis-v6-{split}-{index:04d}",
        domain,
        recipe,
        cases,
        SOURCE_ATTRIBUTION[cases[0].source_specimen],
        REPORT_FORMATS[(index + cycle) % len(REPORT_FORMATS)],
        bugs=bugs,
        partial_starter=split == "train" and cycle % knobs.partial_starter_every == 0,
    )


DEFAULT_VARIANTS = VariantControls()


def build_candidates(split: str, seed: int, knobs: VariantControls = DEFAULT_VARIANTS):
    """Yield a deterministic candidate split; training contains no single-case report tasks."""
    rng = np.random.default_rng([seed, 6, int(split == "eval")])
    index = 0
    for domain, count in (_TRAIN if split == "train" else _EVAL).items():
        bank, specimens = candidate_bank(domain, split)
        if split == "train":
            bank = tuple(p for p in bank if p.kind != "report")
        elif domain == "bone":
            # Bone's train and archive scripts have different actual protocols, not a filename-only split.
            bank = tuple(p for p in bank if p.kind != "report")
        for offset in range(count):
            cycle, within = divmod(offset, len(bank))
            index += 1
            yield _task(split, index, domain, bank[within], specimens, rng, cycle, knobs)
