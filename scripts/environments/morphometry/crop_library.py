"""Extract a release's small crop library from the converted public specimens."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .specimens import ATTRIBUTION, SPLIT_SPECIMENS
from .volumes import CROP_OFFSETS, LIBRARY_DIR

_SIDE = 96
# Upper-left corners of 128-voxel regions where Day 1 found distributed trabeculae.
_ANCHORS = {
    "hasi-F9-3wk-01-L": (360, 392, 248),
    "hasi-F9-3wk-02-R": (336, 328, 144),
    "hasi-F9-8wk-01-R": (360, 608, 200),
    "hasi-F9-8wk-02-L": (344, 472, 176),
    "zenzes-P0105": (488, 104, 264),
    "zenzes-P1402": (632, 224, 424),
}
_ZENZES_8BIT_THRESHOLDS = {"zenzes-P0105": 77, "zenzes-P1402": 86}


def _read_windows(archive, name, windows, scratch):
    # NPZ members cannot be mmapped inside the ZIP. Stream one member to disk.
    with ZipFile(archive) as compressed, compressed.open(f"{name}.npy") as src, scratch.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
    data = np.load(scratch, mmap_mode="r", allow_pickle=False)
    return [np.array(data[window]) for window in windows]


def build_specimen_crops(source_dir, library, row, scratch, attribution):
    """Extract bounded crop arrays from a converted scan and return their provenance."""
    specimen = row.get("scan_id", f"{row['source']}-{row['id']}")
    filename = Path(row["npz"])
    if filename.name != row["npz"] or filename.suffix != ".npz":
        raise ValueError(f"Invalid converted scan basename: {row['npz']!r}")
    archive = source_dir / filename
    dims = np.asarray(row["shape"])
    anchor = np.asarray(row.get("crop_anchor_zyx") or _ANCHORS.get(specimen, np.maximum(0, (dims - 128) // 2)))
    if anchor.shape != (3,) or not np.issubdtype(anchor.dtype, np.integer):
        raise ValueError(f"{specimen}: crop anchor must be three integer voxel indices")
    width = np.minimum(_SIDE, dims)
    if (anchor < 0).any() or (anchor + width > dims).any():
        raise ValueError(f"{specimen}: crop anchor falls outside its scan")
    displacement = np.minimum(32, dims - anchor - width)
    origins = anchor + np.asarray(CROP_OFFSETS) * displacement
    windows = [tuple(slice(i, i + n) for i, n in zip(start, width, strict=True)) for start in origins]
    mask_crops = _read_windows(archive, "mask", windows, scratch)
    if row["real_intensity"]:
        grey_crops = _read_windows(archive, "intensity", windows, scratch)
    else:
        grey_crops = [None] * len(windows)
    for index, (origin, mask, grey) in enumerate(zip(origins, mask_crops, grey_crops, strict=True)):
        path = library / f"{specimen}-{index}.npz"
        if not 0.02 < mask.mean() < 0.98:
            raise ValueError(f"{path.name}: crop must include both phases")
        arrays = {"mask": mask.astype(bool), "spacing_zyx_mm": np.asarray(row["spacing_zyx_mm"])}
        calibration = None
        if grey is not None:
            if specimen in _ZENZES_8BIT_THRESHOLDS:
                calibration = (20.0, _ZENZES_8BIT_THRESHOLDS[specimen])
            else:
                low, high = np.median(grey[~arrays["mask"]]), np.median(grey[arrays["mask"]])
                if high <= low:
                    raise ValueError(f"{path.name}: HASI bone label is not brighter than its complement")
                calibration = (1250.0 / (high - low), (high + low) / 2)
            arrays.update(grey=grey, affine=np.asarray(calibration))
        np.savez_compressed(path, **arrays)
        yield {
            "file": path.name,
            "source_specimen": specimen,
            "origin_zyx": origin.tolist(),
            "shape": width.tolist(),
            "spacing_zyx_mm": row["spacing_zyx_mm"],
            "affine_gain_and_anchor": calibration,
            "source_doi": attribution.doi,
            "licence": attribution.licence,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }


def build_library(source_dir: Path, release: Path) -> None:
    """Write the small NPZ crops and their provenance beside the task JSONL."""
    library = release / LIBRARY_DIR
    library.mkdir(parents=True, exist_ok=True)
    source_rows = {
        f"{row['source']}-{row['id']}": row
        for row in map(json.loads, (source_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines())
    }
    with tempfile.TemporaryDirectory(dir=release) as tmp:
        scratch = Path(tmp) / "member.npy"
        rows = [
            crop
            for specimens in SPLIT_SPECIMENS.values()
            for specimen in specimens
            for crop in build_specimen_crops(
                source_dir, library, source_rows[specimen], scratch, ATTRIBUTION[specimen]
            )
        ]
    (library / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    lines = [
        "# Source attribution",
        "",
        "The crop files preserve source voxel spacing. Tasks crop again and may resample, rotate or reflect the arrays. "
        "Annotations and ROIs are added for the task.",
        "",
        "| Creator | Title | DOI | License | Changes in tasks |",
        "|---|---|---|---|---|",
    ]
    for source in dict.fromkeys(ATTRIBUTION[specimen] for group in SPLIT_SPECIMENS.values() for specimen in group):
        lines.append(
            f"| {source.creator} | {source.title} | [{source.doi}](https://doi.org/{source.doi}) | "
            f"[{source.licence}]({source.licence_url}) | Crop, resample, rotate or reflect; {source.intensity_changes} |"
        )
    (release / "ATTRIBUTION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path, help="Day 1 converted volumes directory")
    parser.add_argument("release", type=Path, help="Directory where tasks and crops will live")
    args = parser.parse_args()
    if args.release.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        parser.error("release must be outside the Halo checkout")
    build_library(args.source_dir, args.release)
