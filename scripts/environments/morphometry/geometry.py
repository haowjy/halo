"""Threshold and physical-grid measurements for digitized 3-D regions."""

from itertools import product

import numpy as np


def otsu_threshold(samples):
    """Return the last occupied level in the lower class of the best two-class split."""
    levels, counts = np.unique(samples, return_counts=True)
    if levels.size < 2:
        return levels[0]
    low = counts.cumsum()[:-1]
    high = samples.size - low
    sums = (levels.astype(np.float64) * counts).cumsum()
    difference = sums[:-1] / low - (sums[-1] - sums[:-1]) / high
    return levels[np.argmax(low.astype(float) * high * difference**2)]


def exposed_face_area(mask, spacing):
    """Area of the boundary of the voxel union, including the crop edge."""
    area = 0.0
    for axis in range(3):
        plane = np.moveaxis(mask, axis, 0)
        transitions = np.count_nonzero(plane[1:] != plane[:-1])
        faces = int(plane[0].sum() + plane[-1].sum()) + transitions
        area += faces * np.prod(np.delete(spacing, axis))
    return float(area)


def euler_26(mask):
    """Euler characteristic of the closed cubical complex on foreground voxels."""
    total = 0
    for axes in product((0, 1), repeat=3):
        # A spanning axis contributes an interval; otherwise count its boundary vertices.
        cells = mask
        for axis, spans in enumerate(axes):
            if not spans:
                order = np.moveaxis(cells, axis, 0)
                expanded = np.zeros((order.shape[0] + 1, *order.shape[1:]), dtype=bool)
                expanded[:-1] |= order
                expanded[1:] |= order
                cells = np.moveaxis(expanded, 0, axis)
        total += (-1) ** sum(axes) * int(cells.sum())
    return total
