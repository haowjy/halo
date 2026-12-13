"""Compute expected records from the generated scan and its physical grid."""

import numpy as np

from .geometry import euler_26, exposed_face_area, otsu_threshold
from .protocol import BONE_THICKNESS_METRICS, PROTOCOLS, TRABECULAR, UNITS
from .reports import in_unit
from .thickness import local_thickness
from .volumes import Volume


def _thickness_estimates(phase, edge):
    # Bracket voxel-lattice discretizations from integer radii to all center clearances.
    return tuple(float(local_thickness(phase, step=step)[phase].mean(dtype=float) * edge) for step in (1.0, 0.5, None))


def resolve_expected(volume: Volume, protocol_id: str = "bench") -> dict | frozenset[str]:
    """Return measurements and evidence, or all applicable reasons to decline."""
    protocol = PROTOCOLS[protocol_id]
    header = volume.metadata
    by_axis = dict(zip(header["spacing_order"], header["spacing"], strict=True))
    spacing = np.array([by_axis[axis] for axis in "zyx"], dtype=float)
    if header["spacing_unit"] == "um":
        spacing /= 1000
    roi = volume.roi
    metrics = header["metrics"]
    n_roi = int(roi.sum())
    if not n_roi:
        return frozenset({"empty_roi"})
    cutoff = otsu_threshold(volume.scan[roi]) if protocol.threshold_method == "otsu" else header["threshold_hu"]
    compare = np.greater_equal if protocol.inclusive else np.greater
    bone = compare(volume.scan, cutoff) & roi
    n_bone = int(bone.sum())
    bone_thickness = not set(BONE_THICKNESS_METRICS).isdisjoint(metrics)
    reasons = set()
    if not set(TRABECULAR).isdisjoint(metrics) and not np.allclose(spacing, spacing[0], rtol=1e-3, atol=0):
        reasons.add("anisotropic")
    if n_roi and bone_thickness and not n_bone:
        reasons.add("all_marrow")
    if n_roi and "Tb.Sp" in metrics and n_bone == n_roi:
        reasons.add("all_bone")
    if reasons:
        return frozenset(reasons)

    voxel_mm3 = float(spacing.prod())
    fraction = n_bone / n_roi
    values = {"TV": n_roi * voxel_mm3, "BV": n_bone * voxel_mm3, "BV/TV": 100 * fraction}
    bounds = {}
    if bone_thickness:
        widths = _thickness_estimates(bone, spacing[0])
        numbers = tuple(fraction / width for width in widths)
        values.update({"Tb.Th": widths[1], "Tb.N": numbers[1]})
        bounds.update({"Tb.Th": (min(widths), max(widths)), "Tb.N": (min(numbers), max(numbers))})
    if "Tb.Sp" in metrics:
        gaps = _thickness_estimates(roi & ~bone, spacing[0])
        values["Tb.Sp"] = gaps[1]
        bounds["Tb.Sp"] = min(gaps), max(gaps)
    if "label_volume" in metrics:
        values["label_volume"] = int(np.count_nonzero(volume.labels == header["label_id"])) * voxel_mm3
    if "distance" in metrics:
        a, b = np.asarray(header["points_zyx"], dtype=float)
        values["distance"] = float(np.linalg.norm((b - a) * spacing))

    if "centroid_distance" in metrics:
        centres = [np.argwhere(volume.labels == label).mean(axis=0) for label in header["centroid_labels"]]
        values["centroid_distance"] = float(np.linalg.norm((centres[1] - centres[0]) * spacing))
    if "BS" in metrics:
        values["BS"] = exposed_face_area(bone, spacing)
    if "Conn.D" in metrics:
        values["Conn.D"] = (1 - euler_26(bone)) / (n_roi * voxel_mm3)

    return {
        "values": {
            name: {"value": in_unit(values[name], UNITS[name], protocol.unit(name)), "unit": protocol.unit(name)}
            for name in metrics
        },
        "requires_evidence": protocol.requires_evidence,
        "evidence": {"spacing_zyx_mm": spacing.tolist(), "roi_voxels": n_roi, "bone_voxels": n_bone},
        "bounds": {
            name: tuple(in_unit(v, UNITS[name], protocol.unit(name)) for v in interval)
            for name, interval in bounds.items()
        },
    }
