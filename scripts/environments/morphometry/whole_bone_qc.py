"""Write the explorer's atlas of reviewed and excluded whole-bone scans."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import wrap

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from .bone_specimens import load_bone_specimens
from .tasks import load_tasks, task_animals
from .volumes import LIBRARY_DIR
from .whole_bone_prepare import read_source_scan
from .whole_bone_sources import SOURCES

_INDEX = "index.jsonl"


def _read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _split_animals(release):
    assigned = {}
    for split in ("train", "eval"):
        for task in load_tasks(release / f"{split}.jsonl"):
            for case in task_animals(task):
                if assigned.setdefault(case.animal_id, split) != split:
                    raise ValueError(f"{case.animal_id}: animal belongs to both splits")
    return assigned


def _long_axis_slice(scan, mask, spacing):
    stride = 2
    points = np.argwhere(mask[::stride, ::stride, ::stride]) * (stride * spacing)
    if len(points) < 3:
        axis = int(np.argmin(np.asarray(scan.shape) * spacing))
        return np.take(scan, scan.shape[axis] // 2, axis=axis)
    center = points.mean(axis=0)
    centered = points - center
    _, basis = np.linalg.eigh(centered.T @ centered)
    plane = basis[:, [-1, -2]]
    along = centered @ plane
    starts, stops = along.min(axis=0) - 0.3, along.max(axis=0) + 0.3
    step = max(
        spacing.min(), *[(high - low) / size for low, high, size in zip(starts, stops, (740, 500), strict=True)]
    )
    length, width = (np.arange(low, high, step) for low, high in zip(starts, stops, strict=True))
    coordinates = (
        center[:, None, None]
        + plane[:, 0, None, None] * length[None, :, None]
        + plane[:, 1, None, None] * width[None, None, :]
    ) / spacing[:, None, None]
    return ndi.map_coordinates(scan, coordinates, order=1, mode="constant", cval=float(scan.min()))


def _render_exclusion(volume, row, spacing, output):
    scan, labels, _ = read_source_scan(volume, row["source"])
    bone = labels == 1 if SOURCES[row["source"]].align_femur else labels > 0
    if not bone.any():
        bone = labels > 0
    raw = _long_axis_slice(scan, bone, spacing)
    low, high = np.quantile(raw, (0.10, 0.99))
    display = np.uint8(255 * np.clip((raw.astype(float) - low) / max(high - low, 1), 0, 1))
    section = Image.fromarray(display)
    lines = [f"{row['specimen']} | excluded", "Long-axis view; no reviewed physis or region is drawn."]
    lines.extend(wrap(row["reason"], width=92))
    title_height = 9 + 15 * len(lines)
    sheet = Image.new("RGB", (max(580, section.width + 16), section.height + title_height + 8), "#151515")
    ImageDraw.Draw(sheet).multiline_text((8, 5), "\n".join(lines), fill="white", spacing=3)
    sheet.paste(section, ((sheet.width - section.width) // 2, title_height))
    sheet.save(output)


def write_atlas(release: Path, volumes: Path, output: Path, renders: tuple[Path, ...]) -> int:
    """Refresh views by specimen and replace the index after all images exist."""
    rows = _read_rows(release / "placements.jsonl")
    specimens = load_bone_specimens(release / LIBRARY_DIR)
    assignments = _split_animals(release)
    volume_rows = {
        Path(row["npz"]).stem: row for row in _read_rows(volumes / "manifest.jsonl") if row["source"] in SOURCES
    }
    indexed = {row["specimen"] for row in rows}
    if indexed != volume_rows.keys() or len(rows) != len(indexed):
        raise ValueError("The placement ledger must contain exactly one row for each whole-bone source scan")
    index = output / _INDEX
    old = {row["specimen"]: row for row in _read_rows(index)} if index.is_file() else {}
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".atlas-") as staging:
        staged = Path(staging)
        entries = []
        for row in rows:
            specimen = row["specimen"]
            source = row["source"]
            excluded = "excluded" in row
            entry = {
                "specimen": specimen,
                "source": source,
                "split": assignments[specimens[specimen].animal_id],
                "status": "excluded" if excluded else "kept",
                "reason": row["excluded"] if excluded else "Reviewed reference placement.",
                "png": f"{specimen}.png",
            }
            target = staged / entry["png"]
            if excluded:
                if old.get(specimen) != entry or not (output / entry["png"]).is_file():
                    original = volume_rows[specimen]
                    spacing = np.asarray(original["spacing_zyx_mm"]) * SOURCES[source].stride
                    _render_exclusion(volumes / original["npz"], entry, spacing, target)
            else:
                matches = [directory / entry["png"] for directory in renders if (directory / entry["png"]).is_file()]
                if len(matches) != 1:
                    raise ValueError(f"{specimen}: expected one reviewed reference overlay; found {len(matches)}")
                shutil.copyfile(matches[0], target)
            entries.append(entry)
            print(json.dumps(entry), flush=True)
        (staged / _INDEX).write_text("".join(json.dumps(row) + "\n" for row in entries), encoding="utf-8")
        for image in staged.glob("*.png"):
            image.replace(output / image.name)
        (staged / _INDEX).replace(index)
    return len(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("volumes", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--render-dir",
        type=Path,
        action="append",
        required=True,
        help="Reviewed overlay directory; repeat for new scans",
    )
    args = parser.parse_args()
    write_atlas(args.release, args.volumes, args.output, tuple(args.render_dir))


if __name__ == "__main__":
    main()
