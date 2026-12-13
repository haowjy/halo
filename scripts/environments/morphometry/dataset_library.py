"""Prepare the v5 experiment library from the source archives."""

import argparse
import hashlib
import json
import shutil
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .specimens import ATTRIBUTION, MICROSCOPY_SPECIMENS
from .volumes import LIBRARY_DIR

_PLATE_FILE = "raw_OD600_kinetics_57_plate_runs.zip"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, help="Directory containing bbbc050 and yeast archives")
    parser.add_argument("release", type=Path, help="Release directory containing the existing bone crops")
    args = parser.parse_args()
    if args.release.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        parser.error("release must be outside the checkout")

    # TIFF decoding is needed only when preparing the offline source library.
    from tifffile import imread  # noqa: PLC0415

    library = args.release / LIBRARY_DIR
    library.mkdir(parents=True, exist_ok=True)
    root = args.sources / "bbbc050"
    manifest = []
    with ZipFile(root / "GroundTruth.zip") as masks, ZipFile(root / "Images.zip") as scans:
        for specimen in MICROSCOPY_SPECIMENS["eval"]:
            embryo = specimen.rsplit("-", 1)[1]
            names = sorted(
                name
                for name in masks.namelist()
                if name.startswith(f"GroundTruth/test/GroundTruth_QCANet/{embryo}_") and name.endswith(".tif")
            )[-4:]
            if len(names) != 4:
                raise ValueError(f"{specimen}: expected four annotated time points")
            for i, name in enumerate(names):
                labels = imread(BytesIO(masks.read(name)))
                image = imread(BytesIO(scans.read(f"Images/test/Images/{Path(name).name}")))
                if labels.shape != image.shape or np.unique(labels).size < 3:
                    raise ValueError(f"{name}: mismatched grid or insufficient labeled nuclei")
                occupied = np.argwhere(labels > 0)
                lo = np.maximum(0, occupied.min(axis=0) - 3)
                hi = np.minimum(labels.shape, occupied.max(axis=0) + 4)
                crop = tuple(slice(start, stop) for start, stop in zip(lo, hi, strict=True))
                path = library / f"{specimen}-{i}.npz"
                np.savez_compressed(path, grey=image[crop], labels=labels[crop], spacing_zyx_um=[2.0, 0.8, 0.8])
                source = ATTRIBUTION[specimen]
                manifest.append(
                    {
                        "file": path.name,
                        "source_file": name,
                        "source_specimen": specimen,
                        "source_doi": source.doi,
                        "licence": source.licence,
                        "origin_zyx": lo.tolist(),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                )
    plate = library / _PLATE_FILE
    shutil.copyfile(args.sources / "yeast" / _PLATE_FILE, plate)
    source = ATTRIBUTION["yeast-02"]
    manifest.append(
        {
            "file": plate.name,
            "source_doi": source.doi,
            "licence": source.licence,
            "sha256": hashlib.sha256(plate.read_bytes()).hexdigest(),
        }
    )
    (library / "experiment-sources.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in manifest), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
