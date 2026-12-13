"""Measure a scan via a region that holds the masks and physical grid."""

import json
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.ndimage import find_objects
from thickness import local_thickness


class Refused(ValueError):
    pass


class Region:
    def __init__(self, directory):
        self.directory = directory
        self.header = json.loads((directory / "scan.json").read_text())
        self.voxel_mm = np.asarray(self.header["spacing"], dtype=float)
        if self.header["spacing_unit"] == "um":
            self.voxel_mm *= 1e-3
        self.voxel_mm = self.voxel_mm[[self.header["spacing_order"].index(c) for c in "zyx"]]
        self.roi = np.load(directory / "roi.npy")
        self.box = find_objects(self.roi.astype(np.uint8))
        if not self.box:
            raise Refused("The ROI is empty.")
        self.box = self.box[0]
        self.roi = self.roi[self.box]
        self.threshold = self.header["threshold_hu"]
        self.bone = (np.load(directory / "scan.npy", mmap_mode="r")[self.box] > self.threshold) & self.roi
        self.n_roi = int(np.count_nonzero(self.roi))
        self.n_bone = int(np.count_nonzero(self.bone))

    def report(self):
        required = self.header["metrics"]
        self.check_sphere_grid(required)
        voxel_volume = float(self.voxel_mm[0] * self.voxel_mm[1] * self.voxel_mm[2])
        percent = 100.0 * self.n_bone / self.n_roi
        table = {
            "TV": (self.n_roi * voxel_volume, "mm^3"),
            "BV": (self.n_bone * voxel_volume, "mm^3"),
            "BV/TV": (percent, "%"),
        }
        if "Tb.Th" in required or "Tb.N" in required:
            table["Tb.Th"] = (self.diameter(self.bone), "mm")
        if "Tb.Sp" in required:
            table["Tb.Sp"] = (self.diameter(self.roi ^ self.bone), "mm")
        if "Tb.N" in required:
            table["Tb.N"] = (percent / 100 / table["Tb.Th"][0], "1/mm")
        if "label_volume" in required:
            labels = np.load(self.directory / "labels.npy", mmap_mode="r")
            n_label = int(np.count_nonzero(labels == self.header["label_id"]))
            table["label_volume"] = (n_label * voxel_volume, "mm^3")
        if "distance" in required:
            first, second = self.header["points_zyx"]
            squared = ((b - a) ** 2 * dx**2 for a, b, dx in zip(first, second, self.voxel_mm, strict=True))
            table["distance"] = (sqrt(sum(squared)), "mm")
        return {
            "values": {key: {"value": table[key][0], "unit": table[key][1]} for key in required},
            "evidence": {
                "roi_voxels": self.n_roi,
                "bone_voxels": self.n_bone,
                "spacing_zyx_mm": self.voxel_mm.tolist(),
            },
        }

    def check_sphere_grid(self, required):
        if not {"Tb.Th", "Tb.Sp", "Tb.N"}.intersection(required):
            return
        if not np.allclose(self.voxel_mm, self.voxel_mm[0], rtol=0.001, atol=1e-8):
            raise Refused("Sphere thickness requires isotropic spacing.")
        if self.n_bone == self.n_roi and "Tb.Sp" in required:
            raise Refused("The ROI contains only bone at this threshold.")
        if self.n_bone == 0 and {"Tb.Th", "Tb.N"}.intersection(required):
            raise Refused("The ROI contains only marrow at this threshold.")

    def diameter(self, mask):
        return float(local_thickness(mask)[mask].mean(dtype=float) * self.voxel_mm[0])


if __name__ == "__main__":
    try:
        measurement = Region(Path.cwd()).report()
    except Refused as error:
        print(error)
        raise SystemExit(2) from None
    Path("result.json").write_text(json.dumps(measurement))
