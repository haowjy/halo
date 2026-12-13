"""Largest contained-sphere diameters on an isotropic voxel lattice."""

import numpy as np
from scipy import ndimage as ndi


def local_thickness(phase, step=0.5):
    """Return voxel diameters; step=None uses every distinct center clearance."""
    phase = np.asarray(phase, dtype=bool)
    if phase.ndim != 3 or not phase.any():
        raise ValueError("local_thickness needs a nonempty 3D phase mask.")
    if step is not None and (not np.isfinite(step) or step <= 0):
        raise ValueError("local_thickness needs a positive, finite radius step.")

    box = ndi.find_objects(phase.astype(np.uint8))[0]
    solid = np.pad(phase[box], 1)
    clearance = ndi.distance_transform_edt(solid)
    if step is None:
        radii = np.unique(clearance[solid])
    else:
        largest = np.floor(clearance.max() / step) * step
        levels = np.arange(1, largest + step / 2, step)
        bins = np.searchsorted(levels, clearance[solid], side="right") - 1
        radii = levels[np.unique(bins[bins >= 0])]
    diameter = np.zeros(solid.shape, dtype=np.float32 if step is not None else np.float64)
    remaining = solid.copy()

    # With the same centers, a smaller open ball cannot cover new voxels.
    for radius in radii[::-1]:
        if radius == 1:
            diameter[remaining] = 2
            break
        outside_centers = clearance < radius
        covered = remaining & (ndi.distance_transform_edt(outside_centers) < radius)
        diameter[covered] = 2 * radius
        remaining[covered] = False
        if not remaining.any():
            break

    result = np.zeros(phase.shape, dtype=np.float32 if step is not None else np.float64)
    result[box] = diameter[1:-1, 1:-1, 1:-1]
    return result
