"""Load whole-bone cases and check the submitted region against the reference."""

import json
import math
import os
import re
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path

import numpy as np

from .case_input import InputFiles, WholeBoneCase
from .oracle import resolve_expected
from .volumes import Volume

WHOLE_BONE_DIRECTORY = "whole-bone"
MAX_SCAN_BYTES = 50_000_000
REGION_FILE = "region.npy"
TRUNCATED_LANDMARK = "truncated_growth_plate"
PLACEMENT_TOLERANCE_MM = 0.15
MIN_COMPARTMENT_PRECISION = 0.90
MIN_REFERENCE_COVERAGE = 0.70
_MAX_MASK_HEADER_BYTES = 1024
_TRUNCATION_CLEARANCE_MM = 0.20
_PHYSIS = r"(?:growth plate|physis(?: gap)?|physeal (?:gap|band|scar|plate|landmark))"
WHOLE_BONE_REFUSALS = {
    TRUNCATED_LANDMARK: re.compile(
        rf"\b(?:no (?:visible |identifiable )?{_PHYSIS}|"
        rf"{_PHYSIS} (?:is |was )?(?:missing|absent|clipped|truncated|cut off|not visible|not identifiable|"
        rf"outside the (?:scan|field of view))|"
        rf"(?:cannot|can't|could not) (?:see|locate|identify|find) (?:the )?{_PHYSIS}|"
        rf"(?:scan|image|volume) (?:clips?|cuts? off|truncates?) (?:the )?{_PHYSIS}|"
        rf"(?:region|slab) (?:does not fit|(?:is|lies|would extend) outside the (?:scan|bone)))\b",
        re.IGNORECASE,
    ),
}


@dataclass(frozen=True, kw_only=True)
class WholeBoneInputs(InputFiles):
    reference: Volume
    compartment: np.ndarray
    axis: int
    truncated: bool


def whole_bone_truncation(axis: int, direction: int, landmark: float, spacing: np.ndarray) -> tuple[slice, ...]:
    """Return the shaft-side slice selection that removes the growth plate."""
    limit = landmark + direction * _TRUNCATION_CLEARANCE_MM / spacing[axis]
    cut = [slice(None)] * 3
    cut[axis] = slice(math.ceil(limit), None) if direction == 1 else slice(None, max(0, math.floor(limit) + 1))
    return tuple(cut)


def read_whole_bone(library: Path, case: WholeBoneCase, metrics: tuple[str, ...]) -> WholeBoneInputs:
    """Load one scan and transform its public and trusted arrays together."""
    path = library / WHOLE_BONE_DIRECTORY / f"{case.source_specimen}.npz"
    with np.load(path, allow_pickle=False) as source:
        scan, roi, compartment = (source[name] for name in ("scan", "roi", "compartment"))
        spacing = source["spacing_zyx_mm"]
        threshold = float(source["threshold_hu"])
        axis = int(source["axis"])
        direction = int(source["direction"])
        landmark = float(source["landmark_index"])

    if scan.nbytes > MAX_SCAN_BYTES:
        raise ValueError(f"{case.source_specimen}: scan uses {scan.nbytes} bytes; limit is {MAX_SCAN_BYTES}")
    if (
        scan.ndim != 3
        or scan.dtype not in (np.dtype(np.int16), np.dtype(np.float32))
        or roi.shape != scan.shape
        or compartment.shape != scan.shape
        or roi.dtype != np.dtype(bool)
        or compartment.dtype != np.dtype(bool)
        or not roi.any()
        or spacing.shape != (3,)
        or not np.all(np.isfinite(spacing) & (spacing > 0))
        or not math.isfinite(threshold)
        or axis not in (0, 1, 2)
        or direction not in (-1, 1)
        or not 0 <= landmark < scan.shape[axis]
    ):
        raise ValueError(f"{case.source_specimen}: invalid whole-bone library entry")

    if case.truncated:
        cut = whole_bone_truncation(axis, direction, landmark, spacing)
        scan, roi, compartment = (value[cut] for value in (scan, roi, compartment))
        if scan.shape[axis] < 2 or not roi.any():
            raise ValueError(f"{case.source_specimen}: no metaphyseal tissue retained after clipping the growth plate")

    rng = np.random.default_rng(case.seed)
    axes = tuple(rng.permutation(3))
    flips = tuple(np.flatnonzero(rng.integers(0, 2, size=3)))
    scan, roi, compartment = (np.flip(value.transpose(axes), axis=flips) for value in (scan, roi, compartment))
    header = {
        "spacing": spacing[list(axes)].tolist(),
        "spacing_order": "zyx",
        "spacing_unit": "mm",
        "threshold_hu": threshold,
        "metrics": list(metrics),
    }
    return WholeBoneInputs(
        arrays={"scan.npy": scan},
        text={"scan.json": json.dumps(header, indent=2) + "\n"},
        reference=Volume(scan, roi, header, None),
        compartment=compartment,
        axis=axes.index(axis),
        truncated=case.truncated,
    )


def _axial_bounds(mask: np.ndarray, axis: int) -> np.ndarray:
    occupied = np.flatnonzero(mask.any(axis=tuple(i for i in range(3) if i != axis)))
    return occupied[[0, -1]]


def region_placement(inputs: WholeBoneInputs, mask: np.ndarray) -> dict[str, bool]:
    """Check slab bounds, compartment containment and minimum reference coverage."""
    count = np.count_nonzero(mask)
    if not count:
        return {name: False for name in ("axial_bounds", "axial_length", "compartment", "reference_coverage")}
    reference = inputs.reference.roi
    bounds = _axial_bounds(mask, inputs.axis)
    target = _axial_bounds(reference, inputs.axis)
    edge = inputs.reference.metadata["spacing"][inputs.axis]
    delta = (bounds - target) * edge
    return {
        "axial_bounds": bool(np.all(np.abs(delta) <= PLACEMENT_TOLERANCE_MM)),
        "axial_length": bool(abs(delta[1] - delta[0]) <= PLACEMENT_TOLERANCE_MM),
        "compartment": bool(np.count_nonzero(mask & inputs.compartment) >= MIN_COMPARTMENT_PRECISION * count),
        "reference_coverage": bool(
            np.count_nonzero(mask & reference) >= MIN_REFERENCE_COVERAGE * np.count_nonzero(reference)
        ),
    }


def _read_region(read_file, shape):
    """Read one Boolean NPY array without allocating from an untrusted shape."""
    size = math.prod(shape)
    payload = read_file(REGION_FILE, size + _MAX_MASK_HEADER_BYTES)
    if payload is None:
        return None
    stream = BytesIO(payload)
    try:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            read_header = np.lib.format.read_array_header_1_0
        elif version == (2, 0):
            read_header = np.lib.format.read_array_header_2_0
        else:
            return None
        saved_shape, fortran_order, dtype = read_header(stream, max_header_size=_MAX_MASK_HEADER_BYTES)
    except (TypeError, ValueError):
        return None
    offset = stream.tell()
    if saved_shape != shape or dtype != np.dtype(bool) or len(payload) - offset != size:
        return None
    values = np.frombuffer(payload, dtype=np.uint8, offset=offset)
    if values.max() > 1:
        return None
    return values.view(np.bool_).reshape(shape, order="F" if fortran_order else "C")


def score_whole_bone_case(inputs, expected, protocol, directory, *, score_report, read_file):
    """Score placement before measurements on the submitted region."""
    if isinstance(expected, frozenset):
        score, checks = score_report(expected)
        try:
            os.stat(REGION_FILE, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            checks["no_region"] = True
        else:
            checks["no_region"] = False
        return (score if checks["no_region"] else 0.0), checks

    mask = _read_region(read_file, inputs.reference.scan.shape)
    if mask is None or not mask.any():
        return 0.0, {"region_mask_valid": False, "region_placement": False}
    placement = region_placement(inputs, mask)
    placement.update(region_mask_valid=True, region_placement=all(placement.values()))
    if not placement["region_placement"]:
        return 0.0, placement
    expected = resolve_expected(replace(inputs.reference, roi=mask), protocol)
    measurement, checks = score_report(expected)
    return 0.5 * (1 + measurement), {**checks, **placement}
