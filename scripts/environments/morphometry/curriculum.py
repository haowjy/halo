"""Request and bug families for the real-bone train and eval splits."""

from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np

from .protocol import BONE_THICKNESS_METRICS, LAB_PROTOCOL, TRABECULAR, VOLUMES
from .specimens import ATTRIBUTION, SPLIT_SPECIMENS
from .starters import build_starter
from .tasks import SplitTask
from .volumes import CROP_OFFSETS, SCALED, SIMULATED, Case

_BONE = ("BV", "Tb.Th", "Tb.N")
_MAP = ("Tb.Th", "Tb.Sp", "Tb.N")
_LABELS = ("label_volume", "BV")
_DISTANCE = ("distance", "TV")
_EXTENT = ("TV", "distance", "label_volume")
_POROSITY = ("Tb.Sp", "BV/TV")


@dataclass(frozen=True)
class Template:
    name: str
    kind: str
    prompt: str
    metrics: tuple[str, ...]
    style: str | None = None
    bugs: tuple[str, ...] = ()
    condition: str = "mixed"
    demonstration: str = ""
    hidden_roi: str | None = None


_TRAIN = (
    Template(
        "density_intake",
        "write",
        "I need the three volume measures for weekly intake. Add measure.py using the bench protocol.",
        VOLUMES,
        demonstration="TV and BV are the ROI and bone counts times the voxel volume; BV/TV is 100 times their ratio.",
    ),
    Template(
        "gap_width",
        "write",
        "The ROI cuts through several struts. Please implement measure.py for marrow separation and bone fraction "
        "using PROTOCOL.txt.",
        _POROSITY,
    ),
    Template(
        "tracing_export",
        "write",
        "Before we compare the manual tracings with segmentation, implement the bench procedure in measure.py "
        "for the requested labeled compartment and thresholded bone.",
        _LABELS,
    ),
    Template(
        "registration_audit",
        "write",
        "Can you put the ruler and total sampled volume into a runnable measure.py? Our registration check "
        "uses the conventions in PROTOCOL.txt.",
        _DISTANCE,
    ),
    Template(
        "strut_distribution",
        "write",
        "The plate-versus-rod study needs both phase widths and the model-derived number. Put those measurements "
        "in measure.py; follow PROTOCOL.txt for the definitions.",
        _MAP,
    ),
    Template(
        "volume_and_number",
        "write",
        "Add a no-argument measure.py for our analysis batch. We use BV and the two bone-phase trabecular "
        "measures from the lab protocol, without the marrow width.",
        _BONE,
    ),
    Template(
        "low_density_display",
        "fix",
        "One of our scans has reversed contrast in the viewer. Check the existing measure.py against the "
        "bench measurement rules rather than taking the overlay as ground truth.",
        VOLUMES,
        "procedural",
        ("reversed_threshold",),
    ),
    Template(
        "ruler_export",
        "fix",
        "The ruler export was written for an older scanner. Repair measure.py so its landmark and ROI report "
        "matches PROTOCOL.txt on both kinds of export.",
        _DISTANCE,
        "procedural",
        ("header_axis_order",),
    ),
    Template(
        "sheet_units",
        "fix",
        "The spreadsheet and the script don't agree on the BV/TV column. Correct the existing measure.py "
        "for the bench's volume report.",
        VOLUMES,
        "procedural",
        ("fraction_as_percent",),
        demonstration="The sheet uses the ratio of bone count to tissue count multiplied by 100.",
    ),
    Template(
        "mask_migration",
        "fix",
        "Our archive script used the full reconstruction. It now gets a tissue mask and a separate annotation. "
        "Fix measure.py for the bench's annotation and BV columns.",
        _LABELS,
        "procedural",
        ("bone_outside_roi",),
        hidden_roi="ellipsoid",
    ),
    Template(
        "retired_grid",
        "fix",
        "This script predates the finer scan series. Get its BV, Tb.Th and Tb.N outputs back in line with "
        "PROTOCOL.txt; the case here is one of the new exports.",
        _BONE,
        "functions",
        ("header_unit_conversion",),
    ),
    Template(
        "edge_gap",
        "fix",
        "A second analyst gets a smaller marrow gap width on the same specimen. Fix measure.py after checking "
        "the cropped measurement protocol.",
        _POROSITY,
        "functions",
        ("marrow_outside_roi",),
    ),
    Template(
        "calibration_series",
        "fix",
        "The local widths on the review slices differ from the bench measurements. Update "
        "measure.py to generate the requested trabecular report as specified in PROTOCOL.txt.",
        _MAP,
        "functions",
        ("edt_diameter",),
    ),
    Template(
        "combined_export",
        "fix",
        "I merged the old ruler and tissue-summary scripts for a regional audit. Review measure.py and "
        "correct any inconsistencies with the lab protocol.",
        (*_DISTANCE, "BV/TV"),
        "procedural",
        ("header_axis_order", "fraction_as_percent"),
    ),
    Template(
        "multi_site_gap",
        "fix",
        "The gap summary changed after the protocol was ported to a new acquisition site. Bring measure.py "
        "back into agreement with PROTOCOL.txt across the batch.",
        _POROSITY,
        "functions",
        ("header_unit_conversion", "marrow_outside_roi"),
    ),
    Template(
        "mask_screen",
        "refuse",
        "The mask stage can leave us with no sampled tissue. Make measure.py suitable for the volume audit; "
        "don't publish a record for a scan the bench protocol rejects.",
        VOLUMES,
        condition="empty",
    ),
    Template(
        "masked_marrow",
        "refuse",
        "We occasionally get a region with no mineralized struts. Implement measure.py for the requested "
        "bone measures and follow the bench's intake rules for those regions.",
        _BONE,
        condition="all_marrow",
    ),
    Template(
        "calibration_reconstruction",
        "refuse",
        "Some archived slices were reconstructed at a different pitch along z. Build measure.py for the "
        "requested shape statistics and observe the grid restrictions in PROTOCOL.txt.",
        _MAP,
        condition="anisotropic",
    ),
    Template(
        "confirm_intake",
        "report",
        "File this scan's intake record as result.json using the volume measurements in PROTOCOL.txt. "
        "The supplied measure.py can make a preview.",
        VOLUMES,
        "procedural",
        ("fraction_as_percent",),
    ),
    Template(
        "reader_annotation",
        "report",
        "Please fill the comparison table for this one specimen: the reader's marked volume and BV. "
        "Deliver result.json in the bench format; measure.py writes a draft measurement.json.",
        _LABELS,
        "procedural",
        ("bone_outside_roi",),
    ),
    Template(
        "lab_handoff",
        "report",
        "The core needs the one-case separation and bone fraction record for handoff. Send result.json "
        "following PROTOCOL.txt; there's a preview script beside the scan.",
        _POROSITY,
        "functions",
        ("marrow_outside_roi",),
    ),
)
_EVAL = (
    Template(
        "landmark_archive",
        "write",
        "Archive request: pairwise ruler distance, sampled tissue volume, and volume of the selected annotation. "
        "Supply a reusable measure.py; the archive expects the PROTOCOL.txt record.",
        _EXTENT,
    ),
    Template(
        "shell_transfer_compartments",
        "write",
        "For the matched regions, the pathologist asked for BV, BV/TV, Tb.Sp and the model-derived Tb.N. Implement "
        "measure.py for the lab's definitions in PROTOCOL.txt.",
        ("BV", "BV/TV", "Tb.Sp", "Tb.N"),
        hidden_roi="ellipsoid",
    ),
    Template(
        "whole_mark",
        "fix",
        "The contact-sheet preview looks right but the annotation numbers don't reconcile with the raw export. "
        "Please debug measure.py and preserve the lab's evidence fields.",
        _EXTENT,
        "region",
        ("cropped_annotation",),
    ),
    Template(
        "queue_release",
        "fix",
        "The batch runner archives any result it sees on disk, even when a job finishes with an error. "
        "Audit the print-and-file behavior of measure.py against PROTOCOL.txt before releasing it.",
        _MAP,
        "region",
        ("refuses_after_write",),
        condition="anisotropic",
    ),
    Template(
        "legacy_summary",
        "fix",
        "A collaborator ported the summary from their older trabecular tool. The values seem plausible; "
        "review measure.py and bring the output into our lab's convention.",
        _MAP,
        "region",
        ("number_from_pore_width",),
    ),
    Template(
        "joined_reports",
        "fix",
        "A joint review returned corrections for both the label and ruler columns. Repair the one shared "
        "measure.py according to PROTOCOL.txt, without changing the input files.",
        _EXTENT,
        "region",
        ("cropped_annotation", "landmark_scalar_spacing"),
    ),
    Template(
        "cortex_contamination",
        "refuse",
        "Specimens with a misplaced mask sometimes only sample dense cortex. Write measure.py for the "
        "trabecular request, including the bench's rejection behavior; normal tissue still needs a record.",
        _MAP,
        condition="all_bone",
    ),
    Template(
        "outbound_ruler_record",
        "report",
        "This export is held until the sampled volume and the landmark distance are in a single result.json. "
        "Use the preview and bench protocol to file the record for this scan only.",
        _DISTANCE,
        "region",
        ("landmark_scalar_spacing",),
    ),
    Template(
        "blind_reader_record",
        "report",
        "For the blind-reader packet, prepare result.json for the thickness and spacing measurements of this "
        "scan. The supplied preview uses the protocol's field names.",
        ("Tb.Th", "Tb.Sp"),
        "region",
    ),
)

SPLIT_COUNTS = {"train": 300, "eval": 60}


def _build_case(rng, specimen, template, index, split):
    uses_spheres = not set(TRABECULAR).isdisjoint(template.metrics)
    anisotropic = not uses_spheres or (template.condition == "anisotropic" and index != 2)
    # One valid hidden case in each intake task prevents "always refuse" from passing.
    mode = template.condition if template.condition in {"empty", "all_bone", "all_marrow"} and index != 2 else "mixed"
    simulated = specimen.startswith("ormir-") or (
        split == "train" and specimen.startswith("hasi-") and rng.random() < 0.30
    )
    roi = template.hidden_roi if index == 1 and template.hidden_roi else str(rng.choice(("box", "ellipsoid")))
    return Case(
        seed=int(rng.integers(1, 2**62)),
        source_specimen=specimen,
        crop_index=int(rng.integers(len(CROP_OFFSETS))),
        geometry=roi,
        shape=tuple(map(int, rng.integers(52, 69, size=3))),
        spacing_order=str(rng.choice(("zyx", "xyz"))),
        spacing_unit=str(rng.choice(("um", "mm"))),
        threshold_hu=int(rng.choice((575, 625, 675))),
        intensity_kind=SIMULATED if simulated else SCALED,
        anisotropic=anisotropic,
        roi_mode=mode,
    )


def _build_task(template, rng, split, index, cycle):
    uses_spheres = not set(TRABECULAR).isdisjoint(template.metrics)
    specimens = SPLIT_SPECIMENS[split]
    visible = specimens[index % len(specimens)]
    hidden = rng.choice([specimen for specimen in specimens if specimen != visible], size=2, replace=False)
    cases = [_build_case(rng, str(specimen), template, i, split) for i, specimen in enumerate((visible, *hidden))]
    if "header_axis_order" in template.bugs:
        cases[1] = replace(cases[1], spacing_order="xyz")
    if "header_unit_conversion" in template.bugs:
        cases[1] = replace(cases[1], spacing_unit="um")
    if template.kind != "report" and cases[1].roi_mode == "mixed" and not (cases[1].anisotropic and uses_spheres):
        cases[2] = replace(
            cases[2],
            spacing_order="zyx" if cases[1].spacing_order == "xyz" else "xyz",
            spacing_unit="mm" if cases[1].spacing_unit == "um" else "um",
        )
    if template.kind == "write" and template.condition == "mixed" and not uses_spheres and cycle % 4 in (0, 1):
        cases[1] = replace(cases[1], roi_mode=("all_bone" if index % 2 else "all_marrow"))
    if template.kind == "write" and uses_spheres:
        if cycle % 8 == 5:
            cases[1] = replace(cases[1], roi_mode="empty")
        elif cycle % 8 == 6:
            cases[1] = replace(
                cases[1],
                roi_mode="all_marrow" if set(BONE_THICKNESS_METRICS).intersection(template.metrics) else "all_bone",
            )
    bugs = template.bugs
    if template.kind == "report" and split == "train" and cycle % 2:
        bugs = ()
    files = {"PROTOCOL.txt": LAB_PROTOCOL}
    if template.style:
        files["measure.py"] = build_starter(template.style, bugs, report=template.kind == "report")
    prompt = f"{template.prompt}\n\nRequested: {', '.join(template.metrics)}."
    if template.demonstration:
        prompt += f" {template.demonstration}"
    return SplitTask(
        id=f"morphometry-v2-{split}-{index + 1:03d}",
        prompt=prompt,
        template_prompt=prompt,
        family=template.kind,
        metrics=template.metrics,
        bug_ids=bugs,
        workspace_files=files,
        visible_case=cases[0],
        hidden_cases=tuple(cases[1:]) if template.kind != "report" else (),
        split_family=template.name,
        difficulty="guided" if template.demonstration else "protocol",
        source_specimen=visible,
        source_licence=ATTRIBUTION[visible].licence,
        source_doi=ATTRIBUTION[visible].doi,
    )


def build_split(seed: int, split: str) -> Iterator[SplitTask]:
    """Yield one stable split; each template gets either floor or ceil of its share."""
    count = SPLIT_COUNTS[split]
    templates, salt = (_TRAIN, 0) if split == "train" else (_EVAL, 1)
    rng = np.random.default_rng([seed, 2, salt])
    for index in range(count):
        cycle, template_index = divmod(index, len(templates))
        yield _build_task(templates[template_index], rng, split, index, cycle)


def resolve_starter_style(task: SplitTask) -> str:
    """Return the authored reference style of a task that has a starter."""
    return next(
        template.style for template in (*_TRAIN, *_EVAL) if template.name == task.split_family and template.style
    )
