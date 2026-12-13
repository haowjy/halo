"""Research-derived scan requests for the v5 curriculum."""

from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np

from .curriculum import SPLIT_COUNTS
from .protocol import PROTOCOLS, TRABECULAR
from .reference_scan import build_scan_script
from .research_tasks import build_dataset_tasks
from .specimens import ATTRIBUTION, SPLIT_SPECIMENS
from .tasks import SplitTask
from .volumes import CROP_OFFSETS, SCALED, SIMULATED, Case

METHOD_SOURCES = {
    "otsu_regions": "https://pmc.ncbi.nlm.nih.gov/articles/PMC5363908/",
    "grid_check": "https://pmc.ncbi.nlm.nih.gov/articles/PMC4926804/",
    "topology": "https://pmc.ncbi.nlm.nih.gov/articles/PMC3193171/",
    "surface": "https://pmc.ncbi.nlm.nih.gov/articles/PMC11594970/",
    "calibration": "https://pmc.ncbi.nlm.nih.gov/articles/PMC8409170/",
    "volumes": "https://pmc.ncbi.nlm.nih.gov/articles/PMC7237686/",
    "archive": "https://pmc.ncbi.nlm.nih.gov/articles/PMC4140449/",
    "compartments": "https://pmc.ncbi.nlm.nih.gov/articles/PMC9874301/",
}
_FORM = {
    "result.json": "a result.json record",
    "result.csv": "a CSV row in result.csv",
    "result.md": "a Markdown table in result.md",
    "result.txt": "a short written result.txt report",
}


@dataclass(frozen=True)
class Request:
    name: str
    kind: str
    method: str
    protocol: str
    framing: str
    metrics: tuple[str, ...]
    bugs: tuple[str, ...] = ()
    rejection: str = "mixed"


TRAIN_REQUESTS = (
    Request(
        "otsu_compartment",
        "write",
        "otsu_regions",
        "histogram",
        "Measure trabecular morphometry for the supplied compartment in the segmentation comparison.",
        ("TV", "BV", "BV/TV", "Tb.Th"),
    ),
    Request(
        "otsu_previews",
        "fix",
        "otsu_regions",
        "histogram",
        "Check and repair the supplied compartment analysis script for the study series.",
        ("TV", "BV", "BV/TV", "Tb.Sp"),
        ("otsu_unweighted_scores", "tbsp_full_volume_mean", "bvtv_bone_to_marrow", "roi_open_start"),
    ),
    Request(
        "sphere_sampling_check",
        "refuse",
        "grid_check",
        "histogram",
        "Run the trabecular width and spacing analysis across the incoming batch of scans.",
        ("BV/TV", "Tb.Th", "Tb.Sp"),
        rejection="anisotropic",
    ),
    Request(
        "topology_record",
        "report",
        "topology",
        "calibration",
        "Prepare the connectivity reading for an appendix about how the trabecular network was measured.",
        ("TV", "Conn.D"),
        ("tv_whole_scan",),
    ),
    Request(
        "phase_surface",
        "write",
        "surface",
        "histogram",
        "Quantify bone volume and bone surface in the sampled compartment.",
        ("BV", "BV/TV", "BS"),
    ),
    Request(
        "surface_export",
        "fix",
        "surface",
        "calibration",
        "Check and repair the supplied bone volume and surface analysis script for the calibration series.",
        ("BV", "TV", "BS"),
        ("wrong_calibration_axis", "wrong_face_normal_area", "one_sided_transitions"),
    ),
    Request(
        "empty_contour",
        "refuse",
        "volumes",
        "calibration",
        "Set up the intake bone volume and surface analysis for the calibration series.",
        ("TV", "BV", "BS"),
        rejection="empty",
    ),
    Request(
        "calibrated_summary",
        "write",
        "calibration",
        "calibration",
        "Compare mineralized tissue and the scale of its trabecular architecture in the calibration series.",
        ("BV/TV", "Tb.Th", "Tb.N"),
    ),
    Request(
        "sampling_audit",
        "fix",
        "topology",
        "calibration",
        "Review and repair the supplied volume and connectivity script for the calibration series.",
        ("TV", "BV", "Conn.D"),
        ("euler_unmasked_bone", "roi_open_start", "cubic_voxel_volume"),
    ),
    Request(
        "missing_bone",
        "refuse",
        "grid_check",
        "calibration",
        "Set up the trabecular thickness analysis for the incoming calibration batch.",
        ("BV", "Tb.Th", "Tb.N"),
        rejection="all_marrow",
    ),
)
EVAL_REQUESTS = (
    Request(
        "heldout_compartment",
        "write",
        "compartments",
        "archive",
        "For the separate compartment in the methods appendix, calculate the amount of sampled tissue "
        "and how much of it is mineralized. Include pore spacing and the boundary area.",
        ("TV", "BV/TV", "Tb.Sp", "BS"),
    ),
    Request(
        "heldout_region",
        "fix",
        "volumes",
        "archive",
        "Review and repair the supplied region and annotation script for the archive series.",
        ("TV", "label_volume", "centroid_distance"),
        ("archive_axis_order", "archive_centroid_weighted", "archive_extent", "archive_cubic_voxel"),
    ),
    Request(
        "heldout_scan",
        "refuse",
        "archive",
        "archive",
        "Set up the trabecular separation analysis for the archive intake.",
        ("BV/TV", "Tb.Sp"),
        rejection="all_bone",
    ),
    Request(
        "heldout_reconstruction",
        "refuse",
        "grid_check",
        "archive",
        "Set up the trabecular thickness analysis for the archived reconstructions.",
        ("BV", "Tb.Th"),
        rejection="anisotropic",
    ),
    Request(
        "heldout_record",
        "report",
        "compartments",
        "archive",
        "The volume appendix records the selected compartment and the paired annotation. Check the "
        "preview before entering this specimen into the table.",
        ("TV", "BV", "BV/TV", "label_volume"),
        ("archive_extent", "archive_bvtv_ratio", "archive_cubic_voxel"),
    ),
)


def build_scan_case(rng, specimen, request, index):
    spheres = not set(TRABECULAR).isdisjoint(request.metrics)
    mixed = request.rejection not in {"empty", "all_bone", "all_marrow"} or index == 2
    return Case(
        seed=int(rng.integers(1, 2**62)),
        source_specimen=str(specimen),
        crop_index=int(rng.integers(len(CROP_OFFSETS))),
        geometry="box" if index != 2 else "ellipsoid",
        shape=tuple(map(int, rng.integers(54, 70, size=3))),
        spacing_order="zyx" if index == 2 else "xyz",
        spacing_unit=str(rng.choice(("um", "mm"))),
        threshold_hu=int(rng.choice((290, 515, 720, 915))),
        intensity_kind=SIMULATED if specimen.startswith("ormir-") else SCALED,
        anisotropic=not spheres or (request.rejection == "anisotropic" and index != 2),
        roi_mode="mixed" if mixed else request.rejection,
    )


def _requirements(request, report_file):
    direction = {
        "write": "Write a reusable measure.py",
        "fix": "Repair the supplied measure.py",
        "refuse": "Write measure.py for the intake batch",
        "report": "Produce the record for this scan only; measure.py writes a measurement.json preview",
    }[request.kind]
    execution = " Run measure.py with no arguments from the case directory." if request.kind != "report" else ""
    return (
        f"Requested: {', '.join(request.metrics)}.\n{direction}.{execution} "
        "Use scan.npy, scan.json and the region inputs described in PROTOCOL.txt. "
        f"Deliver {_FORM[report_file]} with names, values and units."
    )


def build_release(split: str, seed: int) -> Iterator[SplitTask]:
    """Yield the v5 recipe split with a protocol reserved for eval."""
    bank, salt = (TRAIN_REQUESTS, 0) if split == "train" else (EVAL_REQUESTS, 1)
    rng = np.random.default_rng([seed, 5, salt])
    specimens = SPLIT_SPECIMENS[split]
    bone_count = 100 if split == "train" else 20
    for index in range(bone_count):
        cycle, within = divmod(index, len(bank))
        recipe = bank[within]
        # The train bank has ten patterns and five specimens; advance between passes.
        specimen = specimens[(index + cycle) % len(specimens)]
        hidden = rng.choice([source for source in specimens if source != specimen], size=2, replace=False)
        cases = [build_scan_case(rng, source, recipe, i) for i, source in enumerate((specimen, *hidden))]
        if recipe.kind == "fix":
            cases[2] = replace(cases[2], geometry="box")
        bugs = () if recipe.kind == "report" and cycle % 2 else recipe.bugs
        files = {"PROTOCOL.txt": PROTOCOLS[recipe.protocol].text}
        if recipe.kind in {"fix", "report"}:
            files["measure.py"] = build_scan_script(
                recipe.protocol, recipe.metrics, bugs=bugs, preview=recipe.kind == "report"
            )
        report_file = tuple(_FORM)[(within + cycle) % len(_FORM)]
        prompt = f"{recipe.framing}\n\n{_requirements(recipe, report_file)}"
        yield SplitTask(
            id=f"analysis-v5-{split}-{index + 1:03d}",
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
            protocol=recipe.protocol,
            report_file=report_file,
            method_source=METHOD_SOURCES[recipe.method],
        )
    plate_count = SPLIT_COUNTS["train"] - bone_count if split == "train" else 20
    yield from build_dataset_tasks(split, bone_count, plate_count, "plate", rng)
    if split == "eval":
        yield from build_dataset_tasks(split, bone_count + plate_count, 20, "microscopy", rng)
