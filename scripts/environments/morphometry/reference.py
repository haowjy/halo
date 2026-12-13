"""Reference measure.py, runnable in a prepared case directory."""

import json
from pathlib import Path

import numpy as np
from thickness import local_thickness

UNITS = {
    "TV": "mm^3",
    "BV": "mm^3",
    "BV/TV": "%",
    "Tb.Th": "mm",
    "Tb.Sp": "mm",
    "Tb.N": "1/mm",
    "label_volume": "mm^3",
    "distance": "mm",
}


def refuse(message):
    print(message)
    raise SystemExit(1)


def main():
    header = json.loads(Path("scan.json").read_text())
    hu = np.load("scan.npy", allow_pickle=False)
    roi = np.load("roi.npy", allow_pickle=False)
    spacing = np.array(header["spacing"], dtype=float)
    if header["spacing_order"] == "xyz":
        spacing = spacing[::-1]
    if header["spacing_unit"] == "um":
        spacing = spacing / 1000
    threshold = header["threshold_hu"]
    metrics = header["metrics"]

    if not roi.any():
        refuse("The ROI is empty.")
    bone = roi & (hu > threshold)
    marrow = roi & ~bone
    if {"Tb.Th", "Tb.Sp", "Tb.N"}.intersection(metrics):
        if not np.allclose(spacing, spacing[0], rtol=1e-3):
            refuse("Sphere thickness requires isotropic spacing.")
        if "Tb.Sp" in metrics and not marrow.any():
            refuse("The ROI contains only bone at this threshold.")
        if {"Tb.Th", "Tb.N"}.intersection(metrics) and not bone.any():
            refuse("The ROI contains only marrow at this threshold.")

    voxel_volume = float(np.prod(spacing))
    roi_count = int(np.count_nonzero(roi))
    bone_count = int(np.count_nonzero(bone))
    fraction = bone_count / roi_count
    values = {"TV": roi_count * voxel_volume, "BV": bone_count * voxel_volume, "BV/TV": 100 * fraction}
    if "Tb.Th" in metrics or "Tb.N" in metrics:
        values["Tb.Th"] = float(local_thickness(bone)[bone].mean()) * spacing[0]
    if "Tb.Sp" in metrics:
        values["Tb.Sp"] = float(local_thickness(marrow)[marrow].mean()) * spacing[0]
    if "Tb.N" in metrics:
        values["Tb.N"] = fraction / values["Tb.Th"]
    if "label_volume" in metrics:
        labels = np.load("labels.npy", allow_pickle=False)
        values["label_volume"] = int((labels == header["label_id"]).sum()) * voxel_volume
    if "distance" in metrics:
        start, end = np.array(header["points_zyx"], dtype=float)
        values["distance"] = float(np.linalg.norm((end - start) * spacing))

    evidence = {
        "spacing_zyx_mm": spacing.tolist(),
        "roi_voxels": roi_count,
        "bone_voxels": bone_count,
    }
    result = {
        "values": {name: {"value": values[name], "unit": UNITS[name]} for name in metrics},
        "evidence": evidence,
    }
    Path("result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
