"""Hippocampal compartment volume and mask agreement on released MSD labels."""

import json

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, shift

from .case_input import InputFiles
from .specimens import Attribution

DOMAIN = "clinical"
DOI = "10.1038/s41467-022-30695-9"
SOURCE = Attribution(
    "Vanderbilt University Medical Center; Antonelli, Reinke, Bakas et al.",
    "Medical Segmentation Decathlon Task04 Hippocampus",
    DOI,
    "CC-BY-SA-4.0",
    "Original MRI and expert labels; selected cases simulated acquisition variation, plus a simulated candidate contour",
)
# The clinical domain is held out as a whole, including both sides of any paired acquisition.
SOURCES = {f"msd-hippocampus-{i:03d}": SOURCE for i in (7, 15, 19, 39, 44, 68, 77, 89, 97, 107, 155, 249)}
UNITS = {
    "hippocampus_volume": "mL",
    "anterior_volume": "mL",
    "posterior_volume": "mL",
    "hippocampus_dice": "fraction",
    "anterior_dice": "fraction",
    "posterior_dice": "fraction",
    "hippocampus_mean_mri": "AU",
}
PERTURBATIONS = ("", "rotate", "flip", "crop", "axis_order", "intensity_scale", "noise", "partial_volume", "ghosting")
REFUSALS = {
    "clinical_grid_mismatch": r"(?:shape|grid|registration|field of view|dimensions?).{0,48}"
    r"\b(?:do(?:es)? not match|mismatch|differ|unequal|incompatible|not align)|"
    r"\b(?:incompatible|unequal|different|mismatched|unregistered) (?:voxel )?(?:shapes?|grids?|dimensions?)",
    "clinical_missing_label": r"(?:reference|annotation|compartment|anterior|posterior|hippocamp\w+).{0,42}"
    r"\b(?:no voxels|empty|absent|missing|not present)|"
    r"\b(?:empty|absent|missing|no) (?:reference|annotation|compartment|anterior|posterior|hippocamp\w+)",
}
_PROTOCOL = (
    "Paired hippocampal contour review\n\n"
    "reference_labels.npy is the reviewed MRI annotation (1 = anterior, 2 = posterior, 0 = background), "
    "candidate_labels.npy is a trial contour with the same coding, and mri.npy is the scan, all in the same axis "
    "order. grid.json gives the voxel spacing (spacing) and its unit (spacing_unit: mm or um).\n\n"
    "hippocampus_volume, anterior_volume, and posterior_volume (mL) are the reference volumes for all positive "
    "labels, label 1, and label 2. hippocampus_dice, anterior_dice, and posterior_dice (fraction) are the Dice "
    "coefficients between reference and candidate masks for the whole hippocampus, anterior, and posterior "
    "compartments. hippocampus_mean_mri (AU) is the mean MRI intensity across "
    "all positive reference voxels.\n\n"
    "Decline the record without reporting measurements if the three arrays do not have the same shape or if the "
    "reference annotation is missing either compartment."
)
PROTOCOLS = {"hippocampal_contours": _PROTOCOL}
PATTERNS = (
    (
        "anatomical_volume",
        "write",
        "hippocampal_contours",
        "Prepare the total and compartment reference volumes for comparison between annotated MRI scans.",
        ("hippocampus_volume", "anterior_volume", "posterior_volume"),
        (),
    ),
    (
        "contour_agreement",
        "write",
        "hippocampal_contours",
        "Quantify agreement between the trial and reference hippocampal contours.",
        ("hippocampus_dice", "anterior_dice", "posterior_dice"),
        (),
    ),
    (
        "mask_audit",
        "fix",
        "hippocampal_contours",
        "Review the exported contour comparison before the anatomy volumes and agreement enter the QC spreadsheet.",
        ("hippocampus_volume", "posterior_volume", "hippocampus_dice", "posterior_dice"),
        ("clinical_candidate_volume", "clinical_iou", "clinical_positive_posterior", "clinical_union_mask"),
    ),
    (
        "clinical_grid_intake",
        "refuse",
        "hippocampal_contours",
        "Screen paired hippocampal contours before adding their volume and overlap metrics to the comparison.",
        ("hippocampus_volume", "hippocampus_dice"),
        (),
    ),
    (
        "clinical_signal_audit",
        "fix",
        "hippocampal_contours",
        "Audit the hippocampal volume and MRI intensity script before adding its outputs to the imaging table.",
        ("hippocampus_mean_mri", "anterior_volume", "posterior_volume"),
        ("clinical_unmasked_intensity", "clinical_candidate_volume", "clinical_union_mask"),
    ),
    (
        "clinical_signal_report",
        "report",
        "hippocampal_contours",
        "Check the volume and MRI intensity excerpt against the files for this crop before filing it.",
        ("hippocampus_volume", "hippocampus_mean_mri"),
        ("clinical_union_mask", "clinical_candidate_volume", "clinical_unmasked_intensity"),
    ),
)


def read_inputs(library, case):
    """Stage the co-gridded MRI and annotations; only the candidate contour is synthetic."""
    with np.load(library / f"{case.source_specimen}.npz", allow_pickle=False) as source:
        mri, reference, axes_mm = source["mri"], source["labels"], source["spacing_mm"]
    rng = np.random.default_rng(case.seed)
    axis = case.selection % 3
    offset = [0.0, 0.0, 0.0]
    offset[axis] = float(rng.choice((-1, 1)))
    candidate = shift(reference, offset, order=0, prefilter=False)
    interior = binary_erosion(candidate == 2)
    candidate[(candidate == 2) & ~interior] = 0
    arrays = [mri, reference, candidate]
    mode = case.perturbation
    if mode == "rotate":
        axes = (axis, (axis + 1) % 3)
        arrays = [np.rot90(array, axes=axes) for array in arrays]
        axes_mm[list(axes)] = axes_mm[list(reversed(axes))]
    elif mode == "flip":
        arrays = [np.flip(array, axis) for array in arrays]
    elif mode == "axis_order":
        order = (axis, (axis + 2) % 3, (axis + 1) % 3)
        arrays = [array.transpose(order) for array in arrays]
        axes_mm = axes_mm[list(order)]
    elif mode == "crop":
        # Trim near a contour endpoint so ROI changes include tissue but keep both compartments.
        occupied = np.where(reference != 0)[axis]
        lower, upper = int(occupied.min()), int(occupied.max()) + 1
        trim = slice(lower + 2, None) if case.seed % 2 else slice(None, upper - 2)
        crop = tuple(trim if i == axis else slice(None) for i in range(3))
        arrays = [array[crop] for array in arrays]
    elif mode:
        intensity = np.percentile(mri, 95) - np.percentile(mri, 5)
        if mode == "intensity_scale":
            signal = mri * rng.uniform(0.92, 1.08) + rng.uniform(-0.025, 0.025) * intensity
        elif mode == "noise":
            signal = mri + rng.normal(0, 0.018 * intensity, size=mri.shape)
        elif mode == "partial_volume":
            signal = gaussian_filter(mri, sigma=[0.82 if i == axis else 0.25 for i in range(3)])
        elif mode == "ghosting":
            # A weak shifted replica along a phase-encoding axis, not a CT streak model.
            signal = 0.965 * mri + 0.035 * np.roll(mri, mri.shape[axis] // 2, axis=axis)
        else:
            raise ValueError(f"Unknown clinical perturbation: {mode}")
        arrays[0] = np.maximum(signal, 0).astype(np.float32)
    if case.invalid:
        if case.seed % 2:
            arrays[2] = arrays[2][:-2]
        else:
            arrays[1] = np.where(arrays[1] == 2, 0, arrays[1])
    unit = "um" if case.selection % 5 in (3, 4) else "mm"
    lengths = axes_mm * (1000 if unit == "um" else 1)
    metadata = {"spacing": lengths.tolist(), "spacing_unit": unit}
    return InputFiles(
        dict(zip(("mri.npy", "reference_labels.npy", "candidate_labels.npy"), arrays, strict=True)),
        {"grid.json": json.dumps(metadata)},
    )


def resolve_answers(inputs, metrics):
    """Count exact labels and paired overlaps on the supplied field of view."""
    mri = inputs.arrays["mri.npy"]
    reference = inputs.arrays["reference_labels.npy"]
    candidate = inputs.arrays["candidate_labels.npy"]
    if not mri.shape == reference.shape == candidate.shape:
        return frozenset({"clinical_grid_mismatch"})
    observed = np.bincount(reference.ravel(), minlength=3)
    if observed[1] == 0 or observed[2] == 0:
        return frozenset({"clinical_missing_label"})
    overlaps = np.bincount((3 * reference + candidate).ravel(), minlength=9).reshape((3, 3))
    grid = json.loads(inputs.text["grid.json"])
    voxel_volume = np.prod(grid["spacing"]) / (10**12 if grid["spacing_unit"] == "um" else 1000)
    values = {"hippocampus_mean_mri": np.mean(mri[reference > 0], dtype=np.float64)}
    for name, index in (("hippocampus", slice(1, 3)), ("anterior", 1), ("posterior", 2)):
        reference_count = observed[index].sum()
        values[f"{name}_volume"] = reference_count * voxel_volume
        values[f"{name}_dice"] = 2 * overlaps[index, index].sum() / (reference_count + overlaps[:, index].sum())
    return {
        "values": {name: {"value": float(values[name]), "unit": UNITS[name]} for name in metrics},
        "requires_evidence": False,
        "bounds": {},
    }


_REFERENCE = """import json
import math
from pathlib import Path

import numpy as np

reference = np.load("reference_labels.npy")
candidate = np.load("candidate_labels.npy")
mri = np.load("mri.npy")
grid = json.loads(Path("grid.json").read_text())
if reference.shape != candidate.shape or reference.shape != mri.shape:
    raise SystemExit("The voxel grids differ in shape.")
if not np.any(reference == 1) or not np.any(reference == 2):
    raise SystemExit("The reference annotation lacks a compartment: anterior or posterior is missing.")
spacing_mm = [x / 1000 if grid["spacing_unit"] == "um" else x for x in grid["spacing"]]
voxel_ml = math.prod(spacing_mm) / 1000
values = {"hippocampus_mean_mri": np.average(mri[reference != 0].astype(float))}
for region, label in (("hippocampus", None), ("anterior", 1), ("posterior", 2)):
    a = reference > 0 if label is None else reference == label
    b = candidate > 0 if label is None else candidate == label
    values[region + "_volume"] = np.count_nonzero(a) * voxel_ml
    values[region + "_dice"] = 2 * np.count_nonzero(a & b) / (np.count_nonzero(a) + np.count_nonzero(b))
"""
_BUGS = {
    "clinical_union_mask": (
        "a = reference > 0 if label is None else reference == label",
        "a = (reference > 0) | (candidate > 0) if label is None else (reference == label) | (candidate == label)",
    ),
    "clinical_candidate_volume": ("np.count_nonzero(a) * voxel_ml", "np.count_nonzero(b) * voxel_ml"),
    "clinical_iou": (
        "2 * np.count_nonzero(a & b) / (np.count_nonzero(a) + np.count_nonzero(b))",
        "np.count_nonzero(a & b) / np.count_nonzero(a | b)",
    ),
    "clinical_positive_posterior": (
        "candidate == label",
        "(candidate > 0 if label == 2 else candidate == label)",
    ),
    "clinical_unmasked_intensity": ("mri[reference != 0].astype(float)", "mri.astype(float)"),
    "clinical_grid_ignore": (
        'raise SystemExit("The voxel grids differ in shape.")',
        "candidate = np.resize(candidate, reference.shape)",
    ),
    "clinical_missing_as_zero": (
        'raise SystemExit("The reference annotation lacks a compartment: anterior or posterior is missing.")',
        "reference[0, 0, :2] = [1, 2]",
    ),
}
RULE_BREAKERS = {
    "clinical_grid_mismatch": "clinical_grid_ignore",
    "clinical_missing_label": "clinical_missing_as_zero",
}


def build_script(protocol, metrics, *, bugs=(), preview=False):
    """Build a standalone mask-reduction reference or its seeded mutation."""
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
