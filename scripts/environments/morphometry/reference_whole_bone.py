"""Standalone whole-bone report and distinct placement and measurement mutants seeded at the step they corrupt."""

from dataclasses import asdict
from pathlib import Path

from .protocol import WHOLE_BONE_PROTOCOL_SOURCES
from .whole_bone_sources import SOURCES

_PLACEMENT = Path(__file__).with_name("whole_bone_anatomy.py")

_REPORT = """
import json
from pathlib import Path

scan = np.load("scan.npy", allow_pickle=False)
meta = json.loads(Path("scan.json").read_text())
by_axis = dict(zip(meta["spacing_order"], meta["spacing"], strict=True))
spacing = np.array([by_axis[axis] for axis in "zyx"], dtype=float)
if meta["spacing_unit"] == "um":
    spacing /= 1000
threshold = meta["threshold_hu"]
try:
    region, axis, direction = place_region(scan, spacing, threshold, **PLACEMENT_OPTIONS)
except ValueError:
    print("Cannot measure: the growth plate or the full measurement region is outside the scan.")
    raise SystemExit(1)
np.save("region.npy", region, allow_pickle=False)
voxel_volume = float(spacing.prod())
n_tissue = int(region.sum())
n_bone = int(np.count_nonzero(region & (scan > threshold)))
values = {
    "TV": {"value": n_tissue * voxel_volume, "unit": "mm^3"},
    "BV": {"value": n_bone * voxel_volume, "unit": "mm^3"},
    "BV/TV": {"value": 100 * n_bone / n_tissue, "unit": "%"},
}
Path("result.json").write_text(json.dumps({"values": values}))
"""

_MUTATION_EDITS = {
    "shift_placement": (
        "distances = (np.arange(len(ordered)) - landmark) * direction * edge_mm",
        "distances = (landmark - np.arange(len(ordered))) * direction * edge_mm",
    ),
    "include_cortex": (
        "distance = ndi.distance_transform_edt(envelope) * edge_mm",
        "distance = ndi.distance_transform_edt(envelope)",
    ),
    "whole_bone_values": ("n_tissue = int(region.sum())", "n_tissue = int(region.size)"),
    "reverse_axis": (
        "direction = 1 if low_width > high_width else -1",
        "direction = 1 if low_width < high_width else -1",
    ),
}

MUTATIONS = tuple(_MUTATION_EDITS)
INVALID_REGIONS = {
    "dummy_mask": "region = np.zeros_like(scan, dtype=bool)\nregion.flat[0] = True",
    "threshold_whole_scan": "region = scan > threshold",
}


def build_whole_bone_script(protocol: str, bugs: tuple[str, ...] = ()) -> str:
    """Build code that places the region from workspace inputs alone."""
    spec = SOURCES[WHOLE_BONE_PROTOCOL_SOURCES[protocol]]
    source = f"{_PLACEMENT.read_text(encoding='utf-8').rstrip()}\n\n{_REPORT.lstrip()}"
    for bug in bugs:
        if bug in INVALID_REGIONS:
            before = "    region, axis, direction = place_region(scan, spacing, threshold, **PLACEMENT_OPTIONS)"
            after = "    " + INVALID_REGIONS[bug].replace("\n", "\n    ")
        else:
            before, after = _MUTATION_EDITS[bug]
        if source.count(before) != 1:
            raise ValueError(f"Expected one whole-bone mutation anchor for {bug}")
        source = source.replace(before, after, 1)
    return source.replace("PLACEMENT_OPTIONS", repr(asdict(spec.placement)))
