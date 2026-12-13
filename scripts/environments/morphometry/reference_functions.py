"""Measure one scan using independent functions for the grid, phases and report."""

import json
import math
from pathlib import Path

import numpy as np
from thickness import local_thickness


def axis_scales(meta):
    by_axis = dict(zip(meta["spacing_order"], meta["spacing"], strict=True))
    to_mm = {"mm": 1.0, "um": 0.001}[meta["spacing_unit"]]
    return tuple(by_axis[axis] * to_mm for axis in "zyx")


def check_phases(roi_size, bone_size, scales, names):
    if roi_size == 0:
        print("The ROI is empty.")
        raise SystemExit(1)
    if not {"Tb.Th", "Tb.Sp", "Tb.N"}.intersection(names):
        return
    if any(abs(d - scales[0]) > 1e-8 + 0.001 * scales[0] for d in scales):
        print("Sphere thickness requires isotropic spacing.")
        raise SystemExit(1)
    if bone_size == 0 and {"Tb.Th", "Tb.N"}.intersection(names):
        print("No bone in the ROI for a bone thickness measurement.")
        raise SystemExit(1)
    if bone_size == roi_size and "Tb.Sp" in names:
        print("No marrow in the ROI for a separation measurement.")
        raise SystemExit(1)


def mean_diameter(phase, scale):
    return local_thickness(phase).sum(dtype=np.float64) * float(scale) / int(phase.sum())


def collect(meta, roi, scan, scales):
    names = meta["metrics"]
    cutoff = meta["threshold_hu"]
    bone = np.logical_and(roi, scan > cutoff)
    n_roi, n_bone = int(roi.sum()), int(bone.sum())
    check_phases(n_roi, n_bone, scales, names)

    voxel = math.prod(scales)
    share = n_bone / n_roi
    measures = {"TV": (voxel * n_roi, "mm^3"), "BV": (voxel * n_bone, "mm^3"), "BV/TV": (share * 100, "%")}
    if "Tb.Th" in names or "Tb.N" in names:
        diameter = mean_diameter(bone, scales[0])
        measures.update({"Tb.Th": (diameter, "mm"), "Tb.N": (share / diameter, "1/mm")})
    if "Tb.Sp" in names:
        pore = np.logical_and(roi, ~bone)
        measures["Tb.Sp"] = (mean_diameter(pore, scales[0]), "mm")
    if "label_volume" in names:
        label = np.load("labels.npy") == meta["label_id"]
        measures["label_volume"] = (int(label.sum()) * voxel, "mm^3")
    if "distance" in names:
        points = [[i * d for i, d in zip(point, scales, strict=True)] for point in meta["points_zyx"]]
        measures["distance"] = (math.dist(*points), "mm")
    return {
        "values": {key: dict(zip(("value", "unit"), measures[key], strict=True)) for key in names},
        "evidence": {
            "spacing_zyx_mm": scales,
            "roi_voxels": n_roi,
            "bone_voxels": n_bone,
        },
    }


if __name__ == "__main__":
    metadata = json.loads(Path("scan.json").read_bytes())
    report = collect(metadata, np.load("roi.npy"), np.load("scan.npy"), axis_scales(metadata))
    Path("result.json").write_text(json.dumps(report))
