"""Convert archived bone scans to the real-bone volume manifest."""

import fcntl
import json
import re
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import uniform_filter

from .geometry import otsu_threshold
from .scan_stacks import read_dicom_stack, read_hasi_labels, read_raster_stack, read_tiff_stack
from .volumes import CROP_OFFSETS

_SCAN_METADATA = (
    "animal_id",
    "species",
    "strain",
    "anatomy",
    "side",
    "sex",
    "age",
    "disease_model",
    "group",
    "time_point",
    "license",
    "doi",
    "source_animal_id",
    "source_title",
    "source_creator",
)


def _raw_path(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Source file must stay below the raw source folder: {name}")
    return path


def _mask_circle(shape, fraction):
    if not 0 < fraction <= 0.5:
        raise ValueError("mask_xy_radius_fraction must be in (0, 0.5]")
    return (np.asarray(shape[1:]) - 1) / 2, fraction * min(shape[1:])


def _threshold_mask(intensity, scratch, *, xy_radius_fraction=None):
    sample = intensity[::8, ::8, ::8]
    sampling = "every eighth voxel in each axis"
    region = None
    if xy_radius_fraction is not None:
        (cy, cx), radius = _mask_circle(intensity.shape, xy_radius_fraction)
        height, width = intensity.shape[1:]
        y, x = np.ogrid[:height, :width]
        region = (y - cy) ** 2 + (x - cx) ** 2 <= radius**2
        sample = sample[:, region[::8, ::8]]
        sampling += f" inside a central cylinder of radius {xy_radius_fraction:g} × the smaller slice dimension"
    if intensity.dtype.kind == "u":
        sample = sample[sample > 0]
        sampling += ", skipping zeros"
    if not sample.size or sample.min() == sample.max():
        raise ValueError("No intensity contrast in the sampled voxels")
    threshold = int(otsu_threshold(sample))
    mask = np.lib.format.open_memmap(scratch / "mask.npy", mode="w+", shape=intensity.shape, dtype=bool)
    for start in range(0, intensity.shape[0], 16):
        slab = slice(start, start + 16)
        np.greater(intensity[slab], threshold, out=mask[slab])
        if region is not None:
            mask[slab] &= region
    return mask, f"Exploratory >{threshold} Otsu threshold on {sampling}", threshold


def _crop_anchor(mask, intensity, *, xy_radius_fraction=None):
    stride = 8
    dims = np.asarray(mask.shape)
    edge = np.minimum(dims, 128)
    crop = np.minimum(dims, 96)
    extent = (edge + stride - 1) // stride
    small = mask[::stride, ::stride, ::stride].astype(np.float32)
    fraction = uniform_filter(small, extent)
    distributed = uniform_filter(
        (uniform_filter(small, np.maximum(1, extent // 3)) > 0.018).astype(np.float32), extent
    )
    score = distributed - 0.65 * np.abs(fraction - 0.23)
    center = extent // 2
    stop = (dims - edge) // stride + center + 1
    valid = tuple(slice(a, b) for a, b in zip(center, stop, strict=True))
    ranked = score[valid].copy()
    if xy_radius_fraction is not None:
        center, radius = _mask_circle(mask.shape, xy_radius_fraction)
        y, x = np.ogrid[: ranked.shape[1], : ranked.shape[2]]
        yy = np.maximum(abs(y * stride - center[0]), abs(y * stride + edge[1] - 1 - center[0]))
        xx = np.maximum(abs(x * stride - center[1]), abs(x * stride + edge[2] - 1 - center[1]))
        ranked[:, yy**2 + xx**2 > radius**2] = -np.inf
    for _ in range(min(64, ranked.size)):
        idx = np.unravel_index(ranked.argmax(), ranked.shape)
        if not np.isfinite(ranked[idx]):
            break
        ranked[idx] = -np.inf
        anchor = np.asarray(idx) * stride
        for offset in CROP_OFFSETS:
            origin = anchor + (edge - crop) * np.asarray(offset)
            window = tuple(slice(i, i + n) for i, n in zip(origin, crop, strict=True))
            labels = mask[window]
            if not 0.02 < labels.mean() < 0.98:
                break
            grey = intensity[window]
            if np.median(grey[labels]) <= np.median(grey[~labels]):
                break
        else:
            return anchor.tolist()
    raise ValueError("No crop anchor has four mixed windows with brighter bone")


def _preview(intensity, mask, path, *, xy_radius_fraction=None):
    panels = []
    for axis, size in enumerate(intensity.shape):
        grey = np.take(intensity, size // 2, axis=axis)
        section = np.take(mask, size // 2, axis=axis)
        lo, hi = np.percentile(grey, (1, 99.9))
        if hi <= lo:
            lo, hi = int(grey.min()), int(grey.max())
        image = Image.fromarray(np.uint8(255 * np.clip((grey.astype(float) - lo) / max(1, hi - lo), 0, 1)))
        panel = Image.new("RGB", (image.width * 2, image.height))
        panel.paste(image)
        panel.paste(Image.fromarray(section), (image.width, 0))
        if xy_radius_fraction is not None:
            (cy, cx), radius = _mask_circle(intensity.shape, xy_radius_fraction)
            draw = ImageDraw.Draw(panel)
            color, line_width = "#61d5ed", max(1, image.width // 150)
            if axis == 0:
                draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), outline=color, width=line_width)
            else:
                center = cx if axis == 1 else cy
                for x in (center - radius, center + radius):
                    draw.line((x, 0, x, image.height - 1), fill=color, width=line_width)
        panel.thumbnail((1000, 500))
        panels.append(panel)
    image = Image.new("RGB", (max(p.width for p in panels), sum(p.height for p in panels)))
    top = 0
    for panel in panels:
        image.paste(panel, (0, top))
        top += panel.height
    image.save(path, format="PNG")


def _read_scan(raw, job, scratch):
    archive = _raw_path(raw, job["archive"])
    radius_fraction = job.get("mask_xy_radius_fraction")
    if job["format"] == "dicom":
        intensity, spacing, origin, scale = read_dicom_stack(archive, scratch)
        if not np.allclose(spacing * 1000, job["spacing_um"], atol=0.04, rtol=0):
            raise ValueError("DICOM spacing differs from the source record")
        labels = job.get("labels")
        if labels:
            whole, bones = read_hasi_labels(
                *[_raw_path(raw, name) for name in labels], intensity.shape, spacing, origin
            )
            method = "Source automatic bone-only NRRD labels > 0 on the DICOM grid"
            mask = bones > 0
        else:
            mask, method, threshold = _threshold_mask(intensity, scratch, xy_radius_fraction=radius_fraction)
        slope, intercept, unit = scale
        details = {"origin_xyz_mm": origin}
        if slope is not None:
            details["dicom_rescale_slope"] = float(slope)
        if intercept is not None:
            details["dicom_rescale_intercept"] = float(intercept)
        if labels:
            details.update(labels=whole, bones_labels=bones)
        else:
            details["threshold_greyscale_gt"] = threshold
        return intensity, mask, spacing, method, details, f"DICOM stored counts; RescaleType: {unit or 'unspecified'}"
    if job["format"] == "raster":
        intensity, spacing, indices = read_raster_stack(archive, job, scratch)
        if label_pattern := job.get("label_slice_pattern"):
            label_scratch = scratch / "reference"
            label_scratch.mkdir()
            labels, label_spacing, label_indices = read_raster_stack(
                archive, dict(job, slice_pattern=label_pattern), label_scratch, categorical=True
            )
            if label_indices != indices:
                raise ValueError("Reference raster labels have different slice indices from the grayscale stack")
            if labels.shape != intensity.shape or not np.array_equal(label_spacing, spacing):
                raise ValueError("Reference raster labels do not match the grayscale grid")
            classes = job["bone_label_ids"]
            if not classes or any(type(value) is not int or value <= 0 for value in classes):
                raise ValueError("bone_label_ids must contain positive integer label values")
            mask = np.lib.format.open_memmap(scratch / "mask.npy", mode="w+", shape=labels.shape, dtype=bool)
            for start in range(0, labels.shape[0], 16):
                slab = slice(start, start + 16)
                mask[slab] = np.isin(labels[slab], classes)
            method = f"Source reference TIFF labels, bone IDs {classes}"
            return intensity, mask, spacing, method, {"labels": labels}, "Source grayscale"
    elif job["format"] == "tiff_stack":
        intensity, spacing = read_tiff_stack(archive, job, scratch)
    else:
        raise ValueError(f"Unknown stack format: {job['format']}")
    mask, method, threshold = _threshold_mask(
        intensity, scratch, xy_radius_fraction=job.get("mask_xy_radius_fraction")
    )
    if limitation := job.get("mask_limitation"):
        method = f"{method}. {limitation}"
    return intensity, mask, spacing, method, {"threshold_greyscale_gt": threshold}, "Source grayscale"


def _manifest_row(row, job):
    spacing = np.asarray(row["spacing_zyx_mm"]) * 1000
    row.update({key: job.get(key) for key in _SCAN_METADATA})
    row["scan_id"] = f"{job['source']}-{job['id']}"
    row["voxel_size_um"] = float(spacing.max())
    return row


def _publish_row(manifest, rows, row):
    rows[row["source"], row["id"]] = row
    tmp = manifest.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(rows[key]) + "\n" for key in sorted(rows)), encoding="utf-8")
    tmp.replace(manifest)


def _build_scan(raw, volumes, previews, job, row, scratch):
    key = f"{job['source']}-{job['id']}"
    preview = previews / f"{key}.png"
    tmp_preview = scratch / "preview.png"
    existing = row is not None
    if existing:
        with ZipFile(volumes / row["npz"]) as archive:
            for name in ("intensity", "mask"):
                with archive.open(f"{name}.npy") as src, (scratch / f"{name}.npy").open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024**2)
        intensity, mask = (np.load(scratch / f"{name}.npy", mmap_mode="r") for name in ("intensity", "mask"))
        row = dict(row, mask_method=job["legacy_mask_method"])
    else:
        intensity, mask, spacing, method, extras, kind = _read_scan(raw, job, scratch)
        row = {
            "source": job["source"],
            "id": job["id"],
            "npz": f"{key}.npz",
            "shape": list(intensity.shape),
            "spacing_zyx_mm": spacing.tolist(),
            "intensity_kind": kind,
            "intensity_dtype": str(intensity.dtype),
            "labels_present": ["mask", *[name for name in ("labels", "bones_labels") if name in extras]],
            "licence": job["license"],
            "real_intensity": True,
            "note": method,
            "mask_method": method,
        }
    radius_fraction = job.get("mask_xy_radius_fraction")
    row["crop_anchor_zyx"] = _crop_anchor(mask, intensity, xy_radius_fraction=radius_fraction)
    _preview(intensity, mask, tmp_preview, xy_radius_fraction=radius_fraction)
    if radius_fraction is not None:
        row["mask_xy_radius_fraction"] = radius_fraction
    if not existing:
        archive = scratch / "scan.npz"
        np.savez_compressed(archive, intensity=intensity, mask=mask, spacing_zyx_mm=spacing, **extras)
        archive.replace(volumes / row["npz"])
    tmp_preview.replace(preview)
    return _manifest_row(row, job)


def build_bone_volumes(root: Path, jobs_path: Path, *, min_free_bytes: int = 0) -> None:
    """Merge complete verified scans into the existing JSONL; skip finished inputs."""
    jobs = [json.loads(line) for line in jobs_path.read_text(encoding="utf-8").splitlines()]
    volumes = root / "volumes"
    previews = root / "processing" / "previews"
    volumes.mkdir(parents=True, exist_ok=True)
    previews.mkdir(parents=True, exist_ok=True)
    manifest = volumes / "manifest.jsonl"
    with (volumes / ".conversion.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = (
            {(row["source"], row["id"]): row for row in map(json.loads, manifest.read_text().splitlines())}
            if manifest.exists()
            else {}
        )
        for job in jobs:
            source, id_ = job["source"], job["id"]
            if not all(re.fullmatch(r"[\w+.-]+", part) and part not in {".", ".."} for part in (source, id_)):
                raise ValueError(f"Invalid scan key: {source!r}, {id_!r}")
            animal_id = job.get("animal_id")
            if not isinstance(animal_id, str) or not animal_id.strip():
                raise ValueError(f"{source}-{id_}: animal_id must be a non-empty string")
            row = rows.get((source, id_))
            if row and row.get("scan_id"):
                continue
            raw = root / "raw" / source
            if row is None and not all(
                _raw_path(raw, name).exists() for name in (job["archive"], *job.get("labels", ()))
            ):
                continue
            if min_free_bytes and shutil.disk_usage(root).free < min_free_bytes:
                raise RuntimeError(f"Less than {min_free_bytes / 1024**3:g} GiB free before scan conversion")
            with tempfile.TemporaryDirectory(prefix=".scan-", dir=volumes) as tmp:
                result = _build_scan(raw, volumes, previews, job, row, Path(tmp))
                _publish_row(manifest, rows, result)
            print(f"{result['scan_id']}: {result['shape']}, {result['voxel_size_um']} µm", flush=True)
