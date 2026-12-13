"""Request patterns for assay and microscopy datasets."""

from dataclasses import dataclass

from .case_input import DatasetCase
from .protocol import PROTOCOLS
from .reference_dataset import build_dataset_script
from .specimens import ATTRIBUTION, MICROSCOPY_SPECIMENS, PLATE_SPECIMENS
from .tasks import SplitTask


@dataclass(frozen=True)
class Pattern:
    name: str
    kind: str
    framing: str
    metrics: tuple[str, ...]
    bugs: tuple[str, ...] = ()


_MORPH = ("n_nuclei", "mean_nuclear_volume", "nuclear_volume_cv")
_INTENSITY = ("n_nuclei", "mean_nuclear_intensity")
_AUC = ("mean_control_auc", "mean_relative_auc", "sd_relative_auc")
_TEST = (*_AUC, "paired_p")
_FIT = ("growth_plateau", "growth_rate", "growth_half_time")

MICROSCOPY_REQUESTS = (
    Pattern(
        "shape_summary",
        "write",
        "Review the annotated fluorescence stack as a check on the nuclear-size summary.",
        _MORPH,
    ),
    Pattern(
        "instance_reconciliation",
        "fix",
        "The annotated volumes and number of nuclei need a second pass before they go into the stage comparison.",
        _MORPH,
        ("nucleus_background", "nucleus_bbox_volume", "nucleus_cv_variance"),
    ),
    Pattern(
        "missing_annotations",
        "refuse",
        "Screen the annotated fluorescence stacks before adding their nuclear intensity readings to the batch summary.",
        _INTENSITY,
    ),
    Pattern(
        "fluorescence_record",
        "report",
        "For the image analysis handoff, verify the per-nucleus signal summary against the reviewed annotation.",
        _INTENSITY,
        ("nucleus_mid_slice", "nucleus_background", "nucleus_pool_intensity"),
    ),
)

PLATE_TRAIN_REQUESTS = (
    Pattern(
        "baseline_audit",
        "fix",
        "The plate screen's area summaries were redone after the reader export changed. Review the analysis script and fix any calculation issues before running it on the rest of the screen.",
        _AUC,
        ("plate_unsorted_time", "plate_join", "plate_pooled_control"),
    ),
    Pattern(
        "plate_control_summary",
        "write",
        "The screen's run-to-run comparison needs a measure of control growth and the relative growth of the chosen samples.",
        _AUC,
    ),
    Pattern(
        "control_intake",
        "refuse",
        "Summarize the control growth and relative sample response across runs for this plate batch.",
        _TEST,
    ),
    Pattern(
        "paired_screen",
        "write",
        "Before making a statement about the batch, check whether the paired comparison to the controls changes across runs.",
        _TEST,
    ),
    Pattern(
        "control_normalisation",
        "fix",
        "Review the plate summary script and fix any errors before we use it for the methods appendix.",
        _TEST,
        ("plate_pooled_control", "plate_mean_control", "plate_unsorted_time"),
    ),
    Pattern(
        "fit_plate_controls",
        "write",
        "The growth-curve methods comparison uses a sigmoid fitted to the control trajectories of each run. "
        "Estimate the fitted plateau, growth rate and half-time from these readings.",
        _FIT,
    ),
    Pattern(
        "plate_record",
        "report",
        "Please reconcile this layout's kinetic summary with its measurements before we put it in the screen's QC table.",
        _AUC,
        ("plate_full_time",),
    ),
)

_PLATE_EVAL = (
    Pattern(
        "verify_table_intake",
        "write",
        "Derive the control integrals and sample-to-control comparison from the independent plate recordings, then check the paired contrast.",
        _TEST,
    ),
    Pattern(
        "layout_key_review",
        "fix",
        "Audit how this analysis joins the layout to the trajectories and how much of each trajectory contributes to the integrated response.",
        _TEST,
        ("archive_plate_join", "archive_plate_window"),
    ),
    Pattern(
        "quality_stop",
        "refuse",
        "For this set of compound plates, an incomplete control run is a failed QC rather than a smaller denominator. Handle the incomplete and complete exports.",
        _AUC,
    ),
    Pattern(
        "integral_recheck",
        "report",
        "Before archiving this set of runs, confirm the baseline-corrected area summaries and their control scaling.",
        _AUC,
        ("archive_plate_baseline",),
    ),
)
_FORMATS = {
    "result.json": "a JSON record in result.json",
    "result.csv": "one CSV row in result.csv",
    "result.md": "a Markdown table in result.md",
    "result.txt": "a short written report in result.txt",
}


def build_dataset_tasks(split, start, count, domain, rng):
    """Yield a specimen-held-out bank from the selected dataset adapter."""
    if domain == "microscopy":
        patterns, specimens = MICROSCOPY_REQUESTS, MICROSCOPY_SPECIMENS[split]
        protocol, method = "nuclei", "https://doi.org/10.1038/s41540-020-00152-8"
    else:
        patterns, specimens = (PLATE_TRAIN_REQUESTS if split == "train" else _PLATE_EVAL), PLATE_SPECIMENS[split]
        protocol, method = "plate", "https://doi.org/10.5281/zenodo.20702473"
    for offset in range(count):
        cycle, within = divmod(offset, len(patterns))
        recipe = patterns[within]
        candidates = specimens
        if "growth_rate" in recipe.metrics:
            # The independently solved fits for these two layouts do not agree to 1%.
            candidates = tuple(s for s in specimens if s not in {"yeast-05", "yeast-09"})
        specimen = candidates[(offset + cycle) % len(candidates)]
        others = rng.choice([s for s in candidates if s != specimen], size=2, replace=False)
        seeds = rng.integers(1, 2**62, size=3)
        cases = [
            DatasetCase(
                int(seed),
                str(source),
                domain,
                int(rng.integers(4 if domain == "microscopy" else 8)),
                invalid=recipe.kind == "refuse" and index != 2,
            )
            for index, (source, seed) in enumerate(zip((specimen, *others), seeds, strict=True))
        ]
        bugs = () if recipe.kind == "report" and cycle % 2 else recipe.bugs
        files = {"PROTOCOL.txt": PROTOCOLS[protocol].text}
        if recipe.kind in {"fix", "report"}:
            files["measure.py"] = build_dataset_script(
                domain, recipe.metrics, bugs=bugs, preview=recipe.kind == "report", archive=split == "eval"
            )
        report_file = tuple(_FORMATS)[(cycle + within) % len(_FORMATS)]
        action = {
            "report": "Verify the supplied measure.py preview and file the result for these inputs only.",
            "write": "Write measure.py to run without arguments from the working directory.",
            "fix": "Repair measure.py. It must run without arguments on fresh inputs.",
            "refuse": "Write a no-argument measure.py that checks inputs before reporting results.",
        }[recipe.kind]
        prompt = (
            f"{recipe.framing}\n\nRequested: {', '.join(recipe.metrics)}.\n"
            f"{action} Follow PROTOCOL.txt. Deliver {_FORMATS[report_file]} with names, numbers and units."
        )
        yield SplitTask(
            id=f"analysis-v5-{split}-{start + offset + 1:03d}",
            prompt=prompt,
            template_prompt=prompt,
            family=recipe.kind,
            metrics=recipe.metrics,
            bug_ids=bugs,
            workspace_files=files,
            visible_case=cases[0],
            hidden_cases=tuple(cases[1:]) if recipe.kind != "report" else (),
            split_family=recipe.name,
            difficulty="pipeline",
            source_specimen=specimen,
            source_licence=ATTRIBUTION[specimen].licence,
            source_doi=ATTRIBUTION[specimen].doi,
            protocol=protocol,
            report_file=report_file,
            method_source=method,
        )
