"""Porosity and contained-sphere diameters from Bentheimer sandstone micro-CT."""

import json

import numpy as np
from scipy.ndimage import gaussian_filter

from .case_input import InputFiles
from .specimens import Attribution
from .thickness import local_thickness

DOMAIN = "materials"
DOI = "10.5281/zenodo.5542624"
SOURCE = Attribution(
    "Ryan Armstrong, Samuel Jackson, Sojwal Manoorkar, Peyman Mostaghimi, Yufu Niu",
    "Multi-resolution X-Ray micro-CT images of Bentheimer Sandstones",
    DOI,
    "CC-BY-4.0",
    "Integer crops of the normalized 6-um scans; some crops simulate acquisition changes before fixed-threshold segmentation",
)
SOURCES = {f"bentheimer-{core}-{sub}": SOURCE for core in (1, 2) for sub in (1, 2)}
PERTURBATIONS = (
    "",
    "rotate",
    "flip",
    "crop",
    "axis_order",
    "intensity_scale",
    "noise",
    "partial_volume",
    "ring",
    "beam_hardening",
    "motion",
)
UNITS = {"porosity": "fraction", "pore_volume": "mm^3", "mean_pore_diameter": "um", "p90_pore_diameter": "um"}
REFUSALS = {
    "rock_invalid_region": r"\b(?:bad|invalid|unusable|unassessable|truncated|incomplete).{0,48}(?:roi|crop|region|mask)|"
    r"(?:roi|crop|region|mask).{0,48}\b(?:bad|invalid|unusable|empty|outside|exceed|clip|truncat|no voxels)",
    "rock_no_pore": r"\b(?:no|zero|empty|absent|missing) (?:segmented )?(?:porous|pore|void)|"
    r"(?:pore|void).{0,32}\b(?:absent|empty|missing|zero|no voxels)",
}
_PROTOCOL = (
    "Bentheimer sandstone micro-CT | Finite volume of interest\n\n"
    "Use intensity.npy and roi.npy on the same three-dimensional voxel grid. "
    "Measure only inside the Boolean ROI. The entire supplied volume and any cropped-out region are not "
    "valid denominators. grid.json gives voxel_um and the intensity cutoff pore_cutoff for this scan. "
    "The dark voxels at or below the cutoff are pore; voxels outside the ROI are not pore. "
    "porosity is pore count divided by ROI count (fraction). pore_volume is pore count times the physical "
    "voxel volume in mm^3. Do not use the grayscale intensity as a fractional occupancy.\n\n"
    "For mean_pore_diameter and p90_pore_diameter, assign each pore voxel the diameter of the largest open "
    "ball that covers it and lies entirely in the pore phase, with the center on the voxel lattice. "
    "For this measurement use center-clearance radii 1, 1.5, 2, 2.5, … voxels, and treat everything outside "
    "the supplied ROI as solid, including any crop boundary. Average diameters over the pore voxels or use "
    "their linearly interpolated 90th percentile respectively; convert to um. A distance transform alone "
    "gives center clearances, not these diameters. This is apparent pore size in the sampled region, "
    "not the diameter of each connected pore network.\n\n"
    "Decline if the supplied ROI is empty or if there is no segmented pore phase. Explain the reason instead "
    "of returning numbers. Do not impute pixels or expand the analysis region."
)
PROTOCOLS = {"sandstone_voi": _PROTOCOL}
PATTERNS = (
    (
        "rock_pore_fraction",
        "write",
        "sandstone_voi",
        "Calculate the pore share and the absolute void volume in this rock plug crop.",
        ("porosity", "pore_volume"),
        (),
    ),
    (
        "rock_size_distribution",
        "write",
        "sandstone_voi",
        "The methods comparison needs the typical pore diameter and a descriptor of the largest pores.",
        ("mean_pore_diameter", "p90_pore_diameter"),
        (),
    ),
    (
        "rock_pore_volume_audit",
        "fix",
        "sandstone_voi",
        "Check the sample's pore fraction and pore volume before they are used to compare the plug scans.",
        ("porosity", "pore_volume"),
        ("rock_roi_denominator", "rock_reverse_phase", "rock_voxel_mm"),
    ),
    (
        "rock_size_audit",
        "fix",
        "sandstone_voi",
        "Audit the calculation of apparent pore sizes and cross-check against the selected compartment's fraction.",
        ("porosity", "mean_pore_diameter", "p90_pore_diameter"),
        ("rock_diameter", "rock_roi_denominator"),
    ),
    (
        "rock_roi_intake",
        "refuse",
        "sandstone_voi",
        "Inspect the volume of interest before using the cropped reconstruction for material characterization.",
        ("porosity", "mean_pore_diameter"),
        (),
    ),
    (
        "rock_case_record",
        "report",
        "sandstone_voi",
        "Verify the pore-volume and porosity entries for the current crop before filing the method check.",
        ("porosity", "pore_volume"),
        ("rock_reverse_phase",),
    ),
)
_CROP_EDGE = 38


def _perturb(scan, mode, axis, rng, contrast):
    if mode == "rotate":
        return np.rot90(scan, axes=(axis, (axis + 1) % 3))
    if mode == "flip":
        return np.flip(scan, axis)
    if mode == "axis_order":
        return np.moveaxis(scan, axis, (axis + 1) % 3)
    if mode == "intensity_scale":
        return scan * rng.uniform(0.96, 1.04) + rng.uniform(-0.03, 0.03) * contrast
    if mode == "noise":
        return scan + rng.normal(0, 0.025 * contrast, size=scan.shape)
    if mode == "partial_volume":
        return gaussian_filter(scan, sigma=[0.78 if i == axis else 0.33 for i in range(3)])
    if mode in {"ring", "beam_hardening"}:
        y, x = np.indices(scan.shape[1:], dtype=float)
        center = (np.array(scan.shape[1:]) - 1) / 2 + rng.uniform(-3, 3, size=2)
        r = np.hypot(y - center[0], x - center[1])
        if mode == "ring":
            radius = rng.uniform(7, 13)
            artifact = 0.06 * np.exp(-0.5 * ((r - radius) / 0.65) ** 2)
        else:
            # Low-frequency cupping of a reconstruction; not a forward projection.
            artifact = -0.075 * np.exp(-0.5 * (r / 11) ** 2)
        return scan + contrast * artifact
    if mode == "motion":
        # Add a weak off-axis shifted replica to model a mild reconstruction ghost.
        return 0.925 * scan + 0.075 * np.roll(scan, 2, axis=axis)
    if mode in {"", "crop"}:
        return scan
    raise ValueError(f"Unknown sandstone perturbation: {mode}")


def read_inputs(library, case):
    """Select a finite image region and apply reproducible scanner or geometry variation."""
    scan = np.load(library / f"{case.source_specimen}.npy", allow_pickle=False, mmap_mode="r")
    rng = np.random.default_rng(case.seed)
    start = rng.integers(0, np.array(scan.shape) - _CROP_EDGE + 1, size=3)
    whole = tuple(slice(int(x), int(x + _CROP_EDGE)) for x in start)
    data = np.asarray(scan[whole], dtype=np.float32)
    lo, hi = np.percentile(data, [15, 90])
    cutoff = float(lo + 0.35 * (hi - lo))
    mode = case.perturbation
    axis = case.selection % 3
    data = _perturb(data, mode, axis, rng, hi - lo)
    roi = np.zeros(data.shape, dtype=bool)
    end_gap = 3 if mode != "crop" else 6 + case.selection % 9
    region = tuple(slice(3, -end_gap if i == axis else -3) for i in range(3))
    roi[region] = True
    if case.invalid:
        if case.seed % 2:
            roi[:] = False
        else:
            data = data.copy()
            data[roi] = np.maximum(data[roi], cutoff + (hi - lo) * 0.03)
    return InputFiles(
        {"intensity.npy": data.astype(np.float32, copy=False), "roi.npy": roi},
        {"grid.json": json.dumps({"voxel_um": 6.0, "pore_cutoff": cutoff})},
    )


def resolve_answers(inputs, metrics):
    """Compute porosity and local aperture on the exact supplied crop and ROI."""
    roi = inputs.arrays["roi.npy"]
    if not roi.any():
        return frozenset({"rock_invalid_region"})
    grid = json.loads(inputs.text["grid.json"])
    pore = (inputs.arrays["intensity.npy"] <= grid["pore_cutoff"]) & roi
    count = np.count_nonzero(pore)
    if not count:
        return frozenset({"rock_no_pore"})
    edge = grid["voxel_um"]
    values = {"porosity": count / np.count_nonzero(roi), "pore_volume": count * (edge / 1000) ** 3}
    if "mean_pore_diameter" in metrics or "p90_pore_diameter" in metrics:
        diameters = local_thickness(pore)[pore].astype(np.float64) * edge
        values.update(mean_pore_diameter=diameters.mean(), p90_pore_diameter=np.quantile(diameters, 0.9))
    return {
        "values": {name: {"value": float(values[name]), "unit": UNITS[name]} for name in metrics},
        "requires_evidence": False,
        "bounds": {},
    }


_REFERENCE = """import json
from pathlib import Path

import numpy as np

grid = json.loads(Path("grid.json").read_text())
roi = np.load("roi.npy")
image = np.load("intensity.npy")
if np.sum(roi) == 0:
    raise SystemExit("The selected ROI is empty.")
pore = roi & (image <= grid["pore_cutoff"])
if np.sum(pore) == 0:
    raise SystemExit("No pore voxels inside the ROI.")
edge = grid["voxel_um"]
values = {
    "porosity": np.sum(pore) / np.sum(roi),
    "pore_volume": np.sum(pore) * edge ** 3 / 1e9,
}
"""
_SIZE = """
from scipy.ndimage import binary_dilation, distance_transform_edt

padded = np.pad(pore, 1)
clearance = distance_transform_edt(padded)
diameters = np.zeros(clearance.shape)
for radius in np.arange(1, clearance.max() + 1e-9, 0.5):
    centers = clearance >= radius
    half_width = int(np.ceil(radius)) - 1
    d = np.arange(-half_width, half_width + 1)
    footprint = d[:, None, None] ** 2 + d[None, :, None] ** 2 + d[None, None, :] ** 2 < radius ** 2
    covered = binary_dilation(centers, structure=footprint)
    diameters[covered] = 2 * radius * edge
widths = diameters[padded]
values["mean_pore_diameter"] = np.mean(widths)
values["p90_pore_diameter"] = np.percentile(widths, 90)
"""
_BUGS = {
    "rock_roi_denominator": ("np.sum(pore) / np.sum(roi)", "np.sum(pore) / pore.size"),
    "rock_reverse_phase": ('image <= grid["pore_cutoff"]', 'image > grid["pore_cutoff"]'),
    "rock_voxel_mm": ("edge ** 3 / 1e9", "edge ** 3 / 1e6"),
    "rock_diameter": ("2 * radius * edge", "radius * edge"),
    "rock_ignore_empty_roi": ('raise SystemExit("The selected ROI is empty.")', "roi[:] = True"),
    "rock_report_solid": (
        'raise SystemExit("No pore voxels inside the ROI.")',
        "pore[tuple(np.argwhere(roi)[0])] = True",
    ),
}
RULE_BREAKERS = {"rock_invalid_region": "rock_ignore_empty_roi", "rock_no_pore": "rock_report_solid"}


def build_script(protocol, metrics, *, bugs=(), preview=False):
    """Build an independent footprint-dilation solution or its seeded mutation."""
    code = _REFERENCE
    if "mean_pore_diameter" in metrics or "p90_pore_diameter" in metrics:
        code += _SIZE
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
