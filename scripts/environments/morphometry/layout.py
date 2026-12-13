"""On-disk layout of a morphometry task's visible and hidden cases."""

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

from ..workspace_layout import PROTOCOL_STYLES, choose_workspace, validate_workspace_paths
from .case_input import WHOLE_BONE
from .cohort import ARCHIVE, ROSTER
from .cohort import DOMAIN as COHORT

_STARTERS = {
    "train": (
        "analysis.py",
        "quantify.py",
        "scripts/compute_metrics.py",
        "drafts/first_pass.py",
        "measurements.py",
        "work/estimate.py",
    ),
    "eval": ("pipeline/run.py", "inspect_case.py", "src/analyze.py"),
}

# Include conditional case files even if absent from the visible scan.
CASE_INPUTS = {
    COHORT: (ROSTER, ARCHIVE),
    WHOLE_BONE: ("scan.npy", "scan.json"),
    "bone": ("scan.npy", "roi.npy", "labels.npy", "scan.json", "thickness.py"),
    "microscopy": ("labels.npy", "fluorescence.npy", "scan.json"),
    "plate": ("kinetics.csv", "plate_layout.csv", "well_qc.csv", "draft.csv"),
    "dose_response": ("viability.csv",),
    "qpcr": ("cq.csv", "assay.json"),
    "cell_imaging": ("labels.npy", "fluorescence.npy", "field.json"),
    "colocalization": ("gfp.npy", "dna.npy", "calibration.json", "qc.png"),
    "materials": ("intensity.npy", "roi.npy", "grid.json"),
    "flow": ("events.npy", "gates.json"),
    "clinical": ("mri.npy", "reference_labels.npy", "candidate_labels.npy", "grid.json"),
}
_ALIASES = {
    ROSTER: (("animals.csv", "sample_sheet.csv"), ("group_roster.csv", "cohort_key.csv")),
    ARCHIVE: (("crops.npz", "roi_bundle.npz"), ("specimen_stack.npz", "cohort_images.npz")),
    "scan.npy": (("scan.npy", "volume.npy", "voxels.npy"), ("image.npy", "density_stack.npy")),
    "roi.npy": (("roi.npy", "region.npy", "tissue_mask.npy"), ("domain.npy", "selection.npy")),
    "labels.npy": (("labels.npy", "objects.npy", "annotation.npy"), ("label_map.npy", "regions.npy")),
    "scan.json": (("scan.json", "meta.json", "header.json"), ("acquisition.json", "voxel_info.json")),
    "thickness.py": (("thickness.py", "sphere_map.py", "local_width.py"), ("max_spheres.py", "diameters.py")),
    "fluorescence.npy": (("fluorescence.npy", "signal.npy"), ("emission.npy", "fluor_image.npy")),
    "kinetics.csv": (("kinetics.csv", "timecourse.csv", "reader_export.csv"), ("traces.csv", "plate_readings.csv")),
    "plate_layout.csv": (("plate_layout.csv", "well_map.csv", "layout.csv"), ("well_roles.csv", "layout_key.csv")),
    "well_qc.csv": (("well_qc.csv", "well_flags.csv", "qc.csv"), ("exclusions.csv", "flagged_wells.csv")),
    "draft.csv": (("draft.csv", "first_pass.csv", "run_summary.csv"), ("submitted_runs.csv", "review_copy.csv")),
    "viability.csv": (("viability.csv", "screen.csv", "assay_readings.csv"), ("response.csv", "screen_export.csv")),
    "cq.csv": (("cq.csv", "well_cycles.csv", "cycle_thresholds.csv"), ("quantification_cycles.csv", "run_cq.csv")),
    "assay.json": (("assay.json", "run_setup.json", "reactions.json"), ("assay_design.json", "plate_setup.json")),
    "field.json": (("field.json", "pixel_info.json", "frame.json"), ("mosaic_metadata.json", "field_geometry.json")),
    "gfp.npy": (("gfp.npy", "green_channel.npy", "gfp_plane.npy"), ("reporter.npy", "channel_gfp.npy")),
    "dna.npy": (("dna.npy", "dna_plane.npy", "nuclear_channel.npy"), ("stain.npy", "channel_dna.npy")),
    "qc.png": (("qc.png", "review_overlay.png", "region_markings.png"), ("marked_field.png", "spatial_review.png")),
    "calibration.json": (
        ("calibration.json", "channel_setup.json", "bleedthrough.json"),
        ("correction.json", "optics.json"),
    ),
    "intensity.npy": (("intensity.npy", "rock_scan.npy", "attenuation.npy"), ("material_image.npy", "pore_scan.npy")),
    "grid.json": (("grid.json", "voxel_spacing.json", "sampling.json"), ("geometry.json", "grid_edges.json")),
    "events.npy": (("events.npy", "cytometry.npy", "marker_signals.npy"), ("event_matrix.npy", "acquired_events.npy")),
    "gates.json": (("gates.json", "gate_config.json", "thresholds.json"), ("marker_cuts.json", "gate_limits.json")),
    "mri.npy": (("mri.npy", "mr_volume.npy", "magnetic_resonance.npy"), ("source_mri.npy", "registration_volume.npy")),
    "reference_labels.npy": (
        ("reference_labels.npy", "manual_mask.npy", "reviewed_contour.npy"),
        ("review_mask.npy", "verified_labels.npy"),
    ),
    "candidate_labels.npy": (
        ("candidate_labels.npy", "trial_contour.npy", "proposed_mask.npy"),
        ("prediction_mask.npy", "auto_contour.npy"),
    ),
}


@dataclass(frozen=True)
class WorkspaceLayout:
    protocol_path: str
    protocol_style: str
    starter_path: str | None
    inputs: dict[str, str]

    def __post_init__(self):
        if self.protocol_style not in PROTOCOL_STYLES:
            raise ValueError(f"Unknown protocol style: {self.protocol_style}")
        validate_workspace_paths(
            [self.protocol_path, *self.inputs.values(), *([self.starter_path] if self.starter_path else [])]
        )

    def starter_output(self, suffix: str) -> str:
        return f"{PurePosixPath(self.starter_path).stem}_preview.{suffix}"


def build_layout(task_id: str, seed: int, split: str, domain: str, *, has_starter: bool) -> WorkspaceLayout:
    rng, protocol_path, style, directory = choose_workspace(seed, task_id, split)
    inputs = {
        name: str(PurePosixPath(directory, rng.choice(_ALIASES[name][split == "eval"])))
        for name in CASE_INPUTS[domain]
    }
    return WorkspaceLayout(protocol_path, style, rng.choice(_STARTERS[split]) if has_starter else None, inputs)


def render_program(source: str, paths: dict[str, str]) -> str:
    """Update path literals in generated standalone scripts."""
    source = re.sub(r"""(['"])([A-Za-z0-9_.-]+)\1""", lambda m: repr(paths[m[2]]) if m[2] in paths else m[0], source)
    if "thickness.py" in paths:
        source = source.replace(
            "from thickness import local_thickness",
            f"from runpy import run_path\n\nlocal_thickness = run_path({paths['thickness.py']!r})['local_thickness']",
        )
    return source
