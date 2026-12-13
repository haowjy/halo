"""Locate the trabecular compartment on a bone-aligned micro-CT grid."""

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks, peak_widths

PLATE_CLEARANCE_MM = 0.10
REGION_LENGTH_MM = 1.0
_OPEN_GAP_DEPTH_MM = (0.70, 1.35)
_COMPACT_BAND_DEPTH_MM = (0.85, 2.30)


def _component_axis(mask):
    indices = np.argwhere(mask)
    if len(indices) < 1_200:
        raise ValueError("The scan does not contain a substantial bone component.")
    centered = indices - indices.mean(axis=0)
    _, axes = np.linalg.eigh(centered.T @ centered)
    return np.abs(axes[:, -1])


def _mineral_components(bone, anatomy):
    labels, _ = ndi.label(bone)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    ids = np.argsort(sizes)[-4:][::-1]
    main = ids[0]
    if anatomy == "knee":
        candidates = []
        for label in ids[sizes[ids] > sizes[main] / 4]:
            mask = labels == label
            alignment = _component_axis(mask).max()
            candidates.append((alignment, sizes[label], label))
        # The public grid is aligned to the target femur, not to the flexed tibia.
        main = max(candidates)[-1] if candidates else main
    mask = labels == main
    axis = int(np.argmax(_component_axis(mask)))
    return labels, sizes, main, mask, axis


def segment_target_bone(bone, anatomy):
    """Isolate the mineralized target, including a disconnected epiphysis."""
    labels, sizes, main, shaft, axis = _mineral_components(bone, anatomy)
    if anatomy != "tibia":
        return shaft, axis
    along = np.moveaxis(shaft, axis, 0)
    profile = np.count_nonzero(along, axis=(1, 2))
    start, stop = np.flatnonzero(profile > profile.max() / 20)[[0, -1]]
    # Adjacent epiphyseal mineral is often a separate component. Identify it by
    # contact with a small dilation of the metaphyseal end, never by rank alone.
    candidates = set()
    for i, endpoint in enumerate((start, stop)):
        lower = max(0, endpoint - 14)
        upper = min(len(profile), endpoint + 15)
        nearby = np.moveaxis(labels, axis, 0)[lower:upper]
        touches = ndi.binary_dilation(nearby == main, iterations=9)
        values, counts = np.unique(nearby[touches], return_counts=True)
        for label, contact in zip(values, counts, strict=True):
            if label == 0 or label == main or sizes[label] < sizes[main] * 0.15:
                continue
            span = np.flatnonzero(np.any(nearby == label, axis=(1, 2))) + lower
            outside = (span < start).sum() if i == 0 else (span > stop).sum()
            if outside >= 2 and contact >= 10:
                candidates.add(label)
    if candidates:
        shaft |= np.isin(labels, tuple(candidates))
    return shaft, axis


def _cross_sections(bone, edge_mm, clearance_mm):
    compartment = np.zeros_like(bone)
    fill = np.zeros(len(bone))
    mineral = np.zeros(len(bone))
    radius = int(np.ceil(0.075 / edge_mm))
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    disk = x**2 + y**2 <= radius**2
    rows, columns = np.nonzero(np.any(bone, axis=0))
    if not len(rows):
        raise ValueError("The scan does not contain a mineralized shaft.")
    crop = (
        slice(max(0, rows.min() - radius), rows.max() + radius + 1),
        slice(max(0, columns.min() - radius), columns.max() + radius + 1),
    )
    for i, plane in enumerate(bone):
        tile = plane[crop]
        if not tile.any():
            continue
        closed = ndi.binary_closing(tile, structure=disk) | tile
        # Opposed intersections in both transverse directions bound the
        # contour without bridging diagonal recesses with a convex hull.
        x_bound = np.maximum.accumulate(closed, 1) & np.maximum.accumulate(closed[:, ::-1], 1)[:, ::-1]
        y_bound = np.maximum.accumulate(closed, 0) & np.maximum.accumulate(closed[::-1, :], 0)[::-1, :]
        envelope = x_bound & y_bound
        fill[i] = envelope.sum()
        distance = ndi.distance_transform_edt(envelope) * edge_mm
        inner = distance >= clearance_mm
        compartment[i][crop] = inner
        core = distance >= max(clearance_mm, distance.max() * 0.6)
        if core.any():
            mineral[i] = (tile & core).sum() / core.sum()
    return compartment, fill, mineral


def _open_plate(fill, mineral, edge_mm, end, direction):
    smooth = ndi.gaussian_filter1d(mineral, 0.04 / edge_mm)
    peaks, properties = find_peaks(-smooth, prominence=0.04)
    near, far = (round(depth / edge_mm) for depth in _OPEN_GAP_DEPTH_MM)
    candidates = [
        (prominence, int(plate))
        for plate, prominence in zip(peaks, properties["prominences"], strict=True)
        if near <= direction * (plate - end) <= far and fill[plate] >= fill.max() * 0.22
    ]
    if not candidates:
        raise ValueError("No visible growth plate supports the complete trabecular region.")
    return max(candidates, key=lambda candidate: (candidate[0], -direction * candidate[1]))[1]


def _compact_band(fill, mineral, edge_mm, end, direction):
    # Neighboring epiphyseal and shaft slices must both be less mineralized
    # than the physeal band. Use its shaft-facing margin, not the first dip.
    smooth = ndi.gaussian_filter1d(mineral, 0.05 / edge_mm)
    peaks, properties = find_peaks(smooth, prominence=0.07)
    shoulders = np.arange(1, max(1, round(0.32 / edge_mm)) + 1) * direction
    minimum, maximum = _COMPACT_BAND_DEPTH_MM
    candidates = []
    for peak, prominence in zip(peaks, properties["prominences"], strict=True):
        depth = (peak - end) * direction * edge_mm
        if not minimum <= depth <= maximum or fill[peak] <= fill.max() * 0.25:
            continue
        epiphyseal, shaft = (
            np.median(smooth[np.clip(indices, 0, len(smooth) - 1)]) for indices in (peak - shoulders, peak + shoulders)
        )
        contrast = smooth[peak] - max(epiphyseal, shaft)
        if contrast >= 0.04:
            candidates.append((contrast, prominence, -depth, int(peak)))
    if not candidates:
        raise ValueError("No compact growth-plate band is separable from both adjacent compartments.")
    peak = max(candidates)[-1]
    _, _, left, right = peak_widths(smooth, [peak], rel_height=0.5)
    boundary = int(np.ceil(right[0])) if direction == 1 else int(np.floor(left[0]))
    if abs(boundary - peak) * edge_mm > 0.24:
        raise ValueError("The growth-plate band has no sharp shaft-facing margin.")
    return boundary


def _growth_plate(fill, mineral, edge_mm, min_flare_ratio, open_plate, require_complete_end):
    present = np.flatnonzero(fill >= fill.max() * 0.04)
    if len(present) < 1.7 / edge_mm:
        raise ValueError("The scan is truncated or the growth plate is not visible.")
    low, high = map(int, present[[0, -1]])
    third = (high - low) // 3
    middle = np.median(fill[low + third : high - third])
    end_depth = min(high - low, round(2.25 / edge_mm))
    low_width = np.quantile(fill[low : low + end_depth], 0.80)
    high_width = np.quantile(fill[high - end_depth + 1 : high + 1], 0.80)
    direction = 1 if low_width > high_width else -1
    end = low if direction == 1 else high
    if max(low_width, high_width) < min_flare_ratio * middle or middle < 5:
        raise ValueError("The scan is truncated or the growth plate is not visible.")
    if require_complete_end and max(fill[0], fill[-1]) > 0.1 * fill.max():
        raise ValueError("The femur is truncated before an anatomical end.")
    find_landmark = _open_plate if open_plate else _compact_band
    landmark = find_landmark(fill, mineral, edge_mm, end, direction)
    if (high - landmark if direction == 1 else landmark - low) * edge_mm <= PLATE_CLEARANCE_MM + REGION_LENGTH_MM:
        raise ValueError("No visible growth plate supports the complete trabecular region.")
    return landmark, direction


def resolve_region(bone, axis, spacing, *, clearance_mm, min_flare_ratio, open_plate, require_complete_end):
    """Return the slab, interior compartment, plate plane, and shaft direction."""
    edge_mm = float(spacing[axis])
    ordered = np.moveaxis(bone, axis, 0)
    compartment, fill, mineral = _cross_sections(ordered, edge_mm, clearance_mm)
    landmark, direction = _growth_plate(fill, mineral, edge_mm, min_flare_ratio, open_plate, require_complete_end)
    distances = (np.arange(len(ordered)) - landmark) * direction * edge_mm
    planes = (distances >= PLATE_CLEARANCE_MM) & (distances < PLATE_CLEARANCE_MM + REGION_LENGTH_MM)
    selected = compartment[planes].any(axis=(1, 2))
    if not selected.size or not np.all(selected):
        raise ValueError("The trabecular region leaves the scan or the endosteal surface.")
    labels, count = ndi.label(compartment[planes])
    if count > 1:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        compartment[planes] = labels == sizes.argmax()
        if not compartment[planes].any(axis=(1, 2)).all():
            raise ValueError("The trabecular compartment is interrupted within the measurement slab.")
    roi = compartment & planes[:, None, None]
    return np.moveaxis(roi, 0, axis), np.moveaxis(compartment, 0, axis), landmark, direction


def place_region(scan, spacing, threshold, *, anatomy, **region_options):
    """Return a Boolean region on the scan grid, the long axis, and shaft direction."""
    bone, axis = segment_target_bone(scan > threshold, anatomy)
    roi, _, _, direction = resolve_region(bone, axis, spacing, **region_options)
    return roi, axis, direction
