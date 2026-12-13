"""Prepare bounded whole-bone CT, trusted regions, and placement QC."""

import argparse
import json
from dataclasses import asdict
from functools import partial
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from .volumes import LIBRARY_DIR, Volume
from .whole_bone_anatomy import place_region, resolve_region, segment_target_bone
from .whole_bone_case import MAX_SCAN_BYTES, WholeBoneInputs, region_placement, whole_bone_truncation
from .whole_bone_sources import SOURCES


def _sample_member(archive, name, stride, *, trim_holder):
    # Stream inflated slabs: ndarray reads from NPZ cannot be memory-mapped.
    with archive.open(f"{name}.npy") as member:
        version = np.lib.format.read_magic(member)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(member)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(member)
        else:
            raise ValueError(f"Unexpected source NPY header {version}.")
        if fortran or len(shape) != 3:
            raise ValueError("Expected a C-contiguous 3-D converted volume.")
        if trim_holder:
            # Source masks use a centered cylinder of radius 0.3 × the slice width.
            margin_y, margin_x = (int(n * 0.18) for n in shape[1:])
        else:
            margin_y = margin_x = 0
        y = slice(margin_y, shape[1] - margin_y, stride)
        x = slice(margin_x, shape[2] - margin_x, stride)
        planes = range(stride // 2, shape[0], stride)
        downsampled = np.empty(
            (len(planes), len(range(*y.indices(shape[1]))), len(range(*x.indices(shape[2])))), dtype
        )
        plane_bytes = shape[1] * shape[2] * dtype.itemsize
        for j in range(len(planes)):
            n_slices = stride // 2 + 1 if j == 0 else stride
            slab = np.frombuffer(member.read(n_slices * plane_bytes), dtype=dtype).reshape(n_slices, *shape[1:])
            downsampled[j] = slab[-1, y, x]
    return downsampled


def read_source_scan(path, source):
    """Read bounded gray and mask samples and the converted source cutoff."""
    spec = SOURCES[source]
    with ZipFile(path) as archive:
        mask = _sample_member(archive, spec.labels, spec.stride, trim_holder=spec.trim_holder)
        scan = _sample_member(archive, "intensity", spec.stride, trim_holder=spec.trim_holder)
        cutoff = None
        if not spec.align_femur:
            with archive.open("threshold_greyscale_gt.npy") as member:
                cutoff = np.load(member, allow_pickle=False).item()
    if scan.shape != mask.shape:
        raise ValueError("Source scan and reference labels have different grids.")
    return scan, mask, cutoff


def _align_knee(scan, labels, spacing):
    femur_points = np.argwhere(labels[::2, ::2, ::2] == 1) * 2
    if len(femur_points) < 1000:
        raise ValueError("The annotated femur is incomplete.")
    values, basis = np.linalg.eigh(np.cov(femur_points.T))
    if values[-1] < 2 * values[-2]:
        raise ValueError("The annotated femur has no clear long axis.")
    basis = basis[:, ::-1]
    bones = (labels[::2, ::2, ::2] > 0) & (labels[::2, ::2, ::2] <= 4)
    boundaries = (np.argwhere(bones) * 2) @ basis
    low = np.floor(boundaries.min(axis=0)) - 7
    high = np.ceil(boundaries.max(axis=0)) + 8
    step = 1
    extent = high - low
    shape = tuple(extent.astype(int))
    while np.prod(shape) * 2 > MAX_SCAN_BYTES:
        step += 0.05
        shape = tuple(np.ceil(extent / step).astype(int))
    offset = basis @ low
    transform = basis * step
    scan = ndi.affine_transform(scan, transform, offset=offset, output_shape=shape, order=0, cval=int(scan.min()))
    labels = ndi.affine_transform(labels, transform, offset=offset, output_shape=shape, order=0)
    return scan, labels == 1, spacing * step


def _trim_holder(scan, mask):
    # The converter excludes the holder from the reference mask. Preserve
    # the scanned length and any in-plane data near the femur.
    support = np.count_nonzero(mask, axis=0) > 4
    ys, xs = np.where(support)
    if not len(ys):
        raise ValueError("No femur in the source compartment.")
    slices = (
        slice(None),
        slice(max(0, ys.min() - 7), ys.max() + 8),
        slice(max(0, xs.min() - 7), xs.max() + 8),
    )
    return scan[slices], mask[slices]


def _scale_intensity(scan, raw_cutoff, gain, anchor):
    if not np.isfinite([raw_cutoff, gain, anchor]).all() or gain <= 0:
        raise ValueError("The release intensity calibration needs a finite cutoff and a positive gain.")
    threshold = round((raw_cutoff - anchor) * gain + 625)
    limits = np.iinfo(np.int16)
    if not limits.min <= threshold < limits.max:
        raise ValueError("The release intensity cutoff does not fit the task intensity scale.")
    # Ceil relative to the threshold, not zero: strict > must classify the
    # same retained voxels on both scales, including exact-cutoff voxels.
    scaled = np.ceil((scan.astype(np.float32) - raw_cutoff) * gain) + threshold
    return np.clip(scaled, limits.min, limits.max, out=scaled).astype(np.int16), threshold


def _render_qc(path, name, scan, roi, axis, landmark, grey):
    scan = np.moveaxis(scan, axis, 0)
    roi = np.moveaxis(roi, axis, 0)
    grey = np.moveaxis(grey, axis, 0)
    chosen = np.argwhere(roi)
    center = np.rint(np.median(chosen, axis=0)).astype(int)
    panels = []
    for plane, loc in ((1, center[1]), (2, center[2]), (0, center[0])):
        raw = np.take(scan, loc, axis=plane)
        region = np.take(roi, loc, axis=plane)
        g = np.take(grey, loc, axis=plane)
        low, high = np.quantile(raw, (0.15, 0.985))
        display = np.uint8(np.clip((raw - low) / max(1, high - low), 0, 1) * 255)
        panel = np.repeat(display[..., None], 3, axis=-1)
        outline = region & ~ndi.binary_erosion(region)
        panel[region, 1] = 255 - ((255 - panel[region, 1].astype(np.uint16)) * 3 // 4)
        panel[outline, 1] = 255
        panel[outline & (region != g), 0] = 255
        if plane != 0:
            panel[landmark, :, 2] = 255
        panels.append(Image.fromarray(panel).resize((panel.shape[1] * 2, panel.shape[0] * 2)))
    sheet = Image.new("RGB", (sum(item.width for item in panels), max(item.height for item in panels) + 24))
    ImageDraw.Draw(sheet).text((4, 4), f"{name} | growth plate (blue), region (green), scan-only difference (red)")
    x = 0
    for panel in panels:
        sheet.paste(panel, (x, 24))
        x += panel.width
    sheet.save(path)


def _check_agreement(scan, gray, reference, compartment, axis, spacing):
    inputs = WholeBoneInputs(
        arrays={},
        text={},
        reference=Volume(scan, reference, {"spacing": spacing}, None),
        compartment=compartment,
        axis=axis,
        truncated=False,
    )
    checks = region_placement(inputs, gray)
    if not all(checks.values()):
        raise ValueError(
            "Scan-only placement disagrees with the mask: " + ", ".join(k for k, v in checks.items() if not v)
        )
    actual = np.flatnonzero(np.moveaxis(gray, axis, 0).any(axis=(1, 2)))[[0, -1]]
    expected = np.flatnonzero(np.moveaxis(reference, axis, 0).any(axis=(1, 2)))[[0, -1]]
    return {
        "gray_shift_mm": float(max(np.abs(actual - expected)) * spacing[axis]),
        "compartment_fraction": np.count_nonzero(gray & compartment) / np.count_nonzero(gray),
        "reference_coverage": np.count_nonzero(gray & reference) / np.count_nonzero(reference),
    }


def _supports_truncation(scan, roi, spacing, axis, direction, landmark, threshold, place):
    crop = whole_bone_truncation(axis, direction, landmark, spacing)
    if scan[crop].shape[axis] < 2 or not roi[crop].any():
        return False
    try:
        place(scan[crop], spacing, threshold)
    except ValueError:
        return True
    return False


def prepare_one(source, scan, mask, spacing, calibration, cutoff, destination, qc):
    """Write one positive case only if its scan-only placement agrees with source labels."""
    spec = SOURCES[source]
    spacing = np.asarray(spacing) * spec.stride
    options = asdict(spec.placement)
    anatomy = options.pop("anatomy")
    if not np.all(np.isfinite(spacing) & (spacing > 0)) or not np.allclose(spacing, spacing[0], rtol=1e-3, atol=0):
        raise ValueError("The whole-bone reference requires isotropic voxel spacing.")
    gain, anchor = calibration
    cutoff = anchor if cutoff is None else cutoff
    if spec.align_femur:
        scan, bone, spacing = _align_knee(scan, mask, spacing)
        axis = 0
    else:
        if spec.trim_holder:
            scan, mask = _trim_holder(scan, mask)
        bone, axis = segment_target_bone(mask.astype(bool, copy=False), anatomy)
    if scan.size * 2 > MAX_SCAN_BYTES:
        raise ValueError("The downsampled whole scan exceeds the case size limit.")
    scan, threshold = _scale_intensity(scan, cutoff, gain, anchor)
    roi, compartment, landmark, direction = resolve_region(bone, axis, spacing, **options)
    place = partial(place_region, anatomy=anatomy, **options)
    gray, gray_axis, gray_direction = place(scan, spacing, threshold)
    if (gray_axis, gray_direction) != (axis, direction):
        raise ValueError("Scan-only placement disagrees with the annotated bone axis or end.")
    agreement = _check_agreement(scan, gray, roi, compartment, axis, spacing)
    supports_truncation = _supports_truncation(scan, roi, spacing, axis, direction, landmark, threshold, place)

    np.savez_compressed(
        destination,
        scan=scan,
        roi=roi,
        compartment=compartment,
        spacing_zyx_mm=spacing,
        threshold_hu=threshold,
        axis=axis,
        direction=direction,
        landmark_index=landmark,
    )
    _render_qc(qc, destination.stem, scan, roi, axis, landmark, gray)
    return {
        "scan_bytes": scan.nbytes,
        "spacing_mm": spacing.tolist(),
        **agreement,
        "supports_truncation": supports_truncation,
        "axis": axis,
        "direction": direction,
        "landmark_index": landmark,
    }


def prepare_sources(volumes, release, out, qc, specimens):
    """Stream selected source volumes into a fresh case library and QC output."""
    calibration = {
        row["source_specimen"]: row["affine_gain_and_anchor"]
        for row in map(json.loads, (release / LIBRARY_DIR / "manifest.jsonl").read_text().splitlines())
        if row["file"].endswith("-0.npz")
    }
    rows = [
        row
        for row in map(json.loads, (volumes / "manifest.jsonl").read_text().splitlines())
        if row["source"] in SOURCES and (not specimens or Path(row["npz"]).stem in specimens)
    ]
    out.mkdir(parents=True)
    qc.mkdir(parents=True)
    with (out / "placements.jsonl").open("w", encoding="utf-8") as manifest:
        for row in rows:
            source = row["source"]
            filename = Path(row["npz"])
            if filename.name != row["npz"] or filename.suffix != ".npz":
                raise ValueError(f"Invalid source volume filename: {filename}")
            entry = {"specimen": filename.stem, "source": source}
            affine = calibration[filename.stem]
            scan, mask, cutoff = read_source_scan(volumes / filename, source)
            try:
                entry.update(
                    prepare_one(
                        source,
                        scan,
                        mask,
                        row["spacing_zyx_mm"],
                        affine,
                        cutoff,
                        out / filename,
                        qc / filename.with_suffix(".png"),
                    )
                )
            except ValueError as exc:
                entry["excluded"] = str(exc)
            print(json.dumps(entry), file=manifest, flush=True)
            print(json.dumps(entry), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("volumes", type=Path)
    parser.add_argument("release", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("qc", type=Path)
    parser.add_argument("--specimen", action="append")
    args = parser.parse_args()
    prepare_sources(args.volumes, args.release, args.output, args.qc, args.specimen)


if __name__ == "__main__":
    main()
