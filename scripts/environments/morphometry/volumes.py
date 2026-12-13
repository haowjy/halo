"""Build case arrays from a bounded library of real bone crops."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .geometry import otsu_threshold
from .protocol import PROTOCOLS

LIBRARY_DIR = "crops"
CROP_OFFSETS = ((0, 0, 0), (1, 0, 1), (0, 1, 1), (1, 1, 0))
SIMULATED = "simulated from bone mask"
SCALED = "source greyscale, affine task scale"


@dataclass(frozen=True)
class Case:
    seed: int
    source_specimen: str
    crop_index: int
    geometry: str
    shape: tuple[int, int, int]
    spacing_order: str
    spacing_unit: str
    threshold_hu: int
    intensity_kind: str
    anisotropic: bool
    roi_mode: str
    perturbation: str = ""


@dataclass(frozen=True)
class Volume:
    scan: np.ndarray
    roi: np.ndarray
    metadata: dict
    labels: np.ndarray | None


def _build_scan(source, calibration, spacing, case, rng):
    shape = np.minimum(case.shape, source.shape)
    start = rng.integers(0, np.asarray(source.shape) - shape + 1)
    scan = source[tuple(slice(i, i + n) for i, n in zip(start, shape, strict=True))].astype(np.float32)
    scale = np.full(3, rng.choice([1.0, 1.2, 1.4]))
    if case.anisotropic:
        scale *= (1.0, 1.35, 1.85)
    target = np.floor((shape - 1) / scale).astype(int) + 1
    offset = (shape - 1 - (target - 1) * scale) / 2
    if np.any(scale != 1):
        scan = ndi.affine_transform(
            scan, np.diag(scale), offset=offset, output_shape=tuple(target), order=0 if calibration is None else 1
        )
    spacing = spacing * scale
    axes = rng.permutation(3)
    scan = scan.transpose(axes)
    spacing = spacing[axes]
    for axis in np.flatnonzero(rng.integers(0, 2, size=3)):
        scan = np.flip(scan, axis=axis)
    if calibration is None:
        scan = ndi.gaussian_filter(np.where(scan > 0, np.float32(1450), np.float32(0)), sigma=rng.uniform(0.45, 0.7))
    else:
        gain, anchor = calibration
        scan = (scan - np.float32(anchor)) * np.float32(gain) + 625
    scan += rng.normal(0, rng.uniform(8, 29), scan.shape).astype(np.float32)

    return scan, spacing


def _build_roi(shape, geometry, rng):
    dims = np.asarray(shape)
    grid = np.ogrid[tuple(slice(0, n) for n in dims)]
    mid = (dims - 1) / 2 + rng.uniform(-3, 3, size=3)
    radius = (dims - 1) * rng.uniform(0.30, 0.43, size=3)
    eccentric = [abs(g - m) / r for g, m, r in zip(grid, mid, radius, strict=True)]
    if geometry == "box":
        z, y, x = eccentric
        return (z <= 1) & (y <= 1) & (x <= 1)
    return sum(axis**2 for axis in eccentric) <= 1


def _build_labels(shape, rng):
    dims = np.asarray(shape)
    width = dims // 3
    start = dims // 2 - width // 2 + rng.integers(-3, 4, size=3)
    target = tuple(slice(i, i + n) for i, n in zip(start, width, strict=True))
    axis = int(rng.integers(3))
    edge = int(rng.integers(2))
    distractor = list(target)
    middle = start[axis] + width[axis] // 2
    distractor[axis] = slice(middle, dims[axis]) if edge else slice(0, middle)
    label_id = int(rng.integers(2, 7))
    labels = np.zeros(shape, dtype=np.uint8)
    labels[target] = label_id
    labels[tuple(distractor)] = label_id + int(rng.choice((-1, 1)))

    # Extend the surviving target to the edge opposite the distractor.
    arm = list(start + width // 2)
    arm[axis] = slice(0, middle) if edge else slice(middle, dims[axis])
    labels[tuple(arm)] = label_id
    return label_id, labels


BONE_PERTURBATIONS = ("reconstruction", "partial_volume", "ring_artifact", "beam_hardening", "motion_streaks")


def _apply_reconstruction(scan, perturbation, rng):
    if perturbation == "reconstruction":
        return scan
    if perturbation == "partial_volume":
        return ndi.gaussian_filter(scan, sigma=(0.75, 0.45, 0.45))
    if perturbation == "motion_streaks":
        # Approximate a small translation between projections by a finite oblique ghost.
        displaced = ndi.shift(scan, (0, 1.0, 2.5), order=1, mode="nearest", prefilter=False)
        return scan * 0.91 + displaced * 0.09
    y, x = np.ogrid[: scan.shape[1], : scan.shape[2]]
    radius = np.hypot((y - (scan.shape[1] - 1) / 2) / scan.shape[1], (x - (scan.shape[2] - 1) / 2) / scan.shape[2])
    if perturbation == "ring_artifact":
        return scan + (rng.uniform(65, 100) * np.exp(-0.5 * ((radius - rng.uniform(0.13, 0.4)) / 0.025) ** 2))
    if perturbation == "beam_hardening":
        return scan - rng.uniform(80, 150) * np.maximum(1 - (radius / 0.6) ** 2, 0)
    raise ValueError(f"Unknown reconstruction perturbation: {perturbation}")


def build_volume(library: Path, case: Case, metrics: tuple[str, ...], protocol_id: str = "bench") -> Volume:
    """Read one library crop and build its final scan, ROI, and header."""
    protocol = PROTOCOLS[protocol_id]
    rng = np.random.default_rng(case.seed)
    path = library / f"{case.source_specimen}-{case.crop_index}.npz"
    with np.load(path, allow_pickle=False) as crop:
        spacing = crop["spacing_zyx_mm"]
        simulated = case.intensity_kind == SIMULATED
        source = crop["mask" if simulated else "grey"]
        calibration = None if simulated else crop["affine"]

    if case.perturbation and not case.anisotropic and not np.allclose(spacing, spacing.mean(), rtol=1e-3, atol=0):
        raise ValueError(
            f"{case.source_specimen}: anisotropic source spacing {spacing.tolist()}; "
            "use an anisotropic case or resample to an isotropic grid"
        )

    legacy_quantization = not case.perturbation and protocol_id != "bench"
    threshold = round(case.threshold_hu / 16) * 16 if legacy_quantization else case.threshold_hu

    # A small crop can miss one phase even when the source window contains both.
    for _ in range(8):
        scan, final_spacing = _build_scan(source, calibration, spacing, case, rng)
        if case.perturbation:
            scan = _apply_reconstruction(scan, case.perturbation, np.random.default_rng([case.seed, 6]))
            if protocol.threshold_method == "otsu":
                scan = np.rint(scan).astype(np.int32)
            if not case.anisotropic:
                final_spacing[:] = final_spacing.mean()
        elif legacy_quantization:
            scan = (np.rint(scan / 16) * 16).astype(np.int32)
        roi = _build_roi(scan.shape, case.geometry, rng)
        cutoff = otsu_threshold(scan[roi]) if protocol.threshold_method == "otsu" else threshold
        bone = (scan >= cutoff) if protocol.inclusive else (scan > cutoff)
        if case.roi_mode == "empty":
            roi[:] = False
            break
        if case.roi_mode == "all_bone":
            roi &= bone
            if roi.any():
                break
        elif case.roi_mode == "all_marrow":
            roi &= ~bone
            if roi.any():
                break
        elif case.roi_mode == "mixed":
            if (bone & roi).any() and (~bone & roi).any():
                break
        else:
            raise ValueError(f"Unknown ROI mode: {case.roi_mode}")
    else:
        raise ValueError(f"{path.name}: cannot place {case.roi_mode} ROI for seed {case.seed}")

    header_spacing = final_spacing * 1000 if case.spacing_unit == "um" else final_spacing
    metadata = {
        "spacing": (header_spacing if case.spacing_order == "zyx" else header_spacing[::-1]).tolist(),
        "spacing_order": case.spacing_order,
        "spacing_unit": case.spacing_unit,
        "threshold_hu": threshold,
        "metrics": list(metrics),
        "source_specimen": case.source_specimen,
        "intensity_kind": case.intensity_kind,
    }
    if protocol.threshold_method == "otsu":
        del metadata["threshold_hu"]
    if case.geometry == "box" and protocol_id != "bench" and case.roi_mode == "mixed":
        indices = np.argwhere(roi)
        metadata["roi_bounds_zyx"] = [indices.min(axis=0).tolist(), (indices.max(axis=0) + 1).tolist()]
    dims = np.asarray(scan.shape)
    if "distance" in metrics:
        metadata["points_zyx"] = [rng.integers(1, 4, size=3).tolist(), rng.integers(dims // 2, dims - 2).tolist()]
    labels = None
    if {"label_volume", "centroid_distance"}.intersection(metrics):
        metadata["label_id"], labels = _build_labels(scan.shape, rng)
        if "centroid_distance" in metrics:
            metadata["centroid_labels"] = np.unique(labels)[1:].tolist()
    return Volume(scan, roi, metadata, labels)
