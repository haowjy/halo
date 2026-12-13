"""Decode reconstructed slices in voxel order without resampling or scaling."""

import bz2
import configparser
import io
import re
import shutil
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image


def _stored_pixels(image, *, categorical=False):
    if image.format == "TIFF":
        if image.tag_v2.get(262) == 0:
            raise ValueError("Unsupported WhiteIsZero intensity polarity in TIFF slice")
        if image.tag_v2.get(274) not in (None, 1):
            raise ValueError("Unsupported TIFF slice orientation")
    if image.mode == "P" and not categorical:
        palette = np.asarray(image.getpalette()).reshape(-1, 3)
        # SkyScan stores counts as palette indices and may shift the display LUT by one.
        if not np.all(palette == palette[:, :1]) or np.any(np.diff(palette[:, 0]) < 0):
            raise ValueError("Indexed slice does not have a monotonic grayscale palette")
    values = np.array(image)
    if values.ndim != 2 or values.dtype.kind not in "ui":
        raise ValueError("Expected a single-channel integer slice")
    return values.astype(values.dtype.newbyteorder("="), copy=False)


def _raster_stack(names, open_member, job, scratch, *, categorical):
    names = [name for name in names if "__MACOSX" not in PurePosixPath(name).parts]
    pattern = re.compile(job["slice_pattern"], re.IGNORECASE)
    members = sorted((int(match[1]), name) for name in names if (match := pattern.fullmatch(name)))
    if not members:
        raise ValueError("No reconstructed slice members match slice_pattern")
    count = job.get("sections")
    expected = job.get("spacing_um")
    spacing = None if expected is None else np.broadcast_to(np.asarray(expected, dtype=float), (3,))
    step = 1
    log_pattern = job.get("reconstruction_log_pattern")
    if log_pattern:
        logs = [name for name in names if re.fullmatch(log_pattern, name, re.IGNORECASE)]
        if len(logs) != 1:
            raise ValueError("reconstruction_log_pattern must match exactly one archive member")
    else:
        prefix = PurePosixPath(members[0][1]).parent
        logs = [name for name in names if name.lower().endswith("_rec.log") and PurePosixPath(name).parent == prefix]
    if logs:
        (log,) = logs
        config = configparser.ConfigParser(interpolation=None, strict=False)
        with open_member(log) as src:
            config.read_string(src.read().decode("latin1"))
        rec = config["Reconstruction"]
        step = rec.getint("Section to Section Step")
        pixel = rec.getfloat("Pixel Size (um)")
        measured = np.array([step * pixel, pixel, pixel])
        if spacing is not None and not np.allclose(spacing, measured, atol=0.04, rtol=0):
            raise ValueError(f"Reconstruction log spacing differs from the source record: {log}")
        spacing = measured
        log_count = rec.getint("Sections Count")
        if count is not None and count != log_count:
            raise ValueError(f"Section count differs from the source record: {log}")
        count = log_count
    if spacing is None or not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError(
            "Raster stack requires positive, finite spacing from a reconstruction log or the source record"
        )
    indices = [index for index, _ in members]
    if indices[0] != job.get("first_index", indices[0]):
        raise ValueError("First reconstructed slice index does not match the source")
    if np.any(np.diff(indices) != step):
        raise ValueError("Reconstruction is missing slices or has duplicate or irregular slice indices")
    scouts = set(job.get("scout_indices", ()))
    if not scouts.issubset(indices):
        raise ValueError("A declared scout index is missing from the raster archive")
    reconstructed = [(index, name) for index, name in members if index not in scouts]
    indices = tuple(index for index, _ in reconstructed)
    if np.any(np.diff(indices) != step):
        raise ValueError("Skipping a scout leaves noncontiguous reconstructed slices")
    if not indices or len(indices) != count:
        raise ValueError("Reconstruction slice count does not match the source")
    with open_member(reconstructed[0][1]) as stream, Image.open(stream) as image:
        first = _stored_pixels(image, categorical=categorical)
        first_size = image.size
    for index, name in members:
        if index in scouts:
            with open_member(name) as stream, Image.open(stream) as image:
                if image.size == first_size:
                    raise ValueError(f"Declared scout has the same dimensions as a reconstructed slice: {name}")
    array = np.lib.format.open_memmap(
        scratch / "intensity.npy", mode="w+", dtype=first.dtype, shape=(len(indices), *first.shape)
    )
    array[0] = first
    for i, (_, name) in enumerate(reconstructed[1:], start=1):
        with open_member(name) as stream, Image.open(stream) as image:
            pixels = _stored_pixels(image, categorical=categorical)
        if pixels.shape != first.shape or pixels.dtype != first.dtype:
            raise ValueError(f"Slice grid or dtype differs from first slice: {name}")
        array[i] = pixels
    return array, spacing / 1000, indices


def read_raster_stack(path, job, scratch, *, categorical=False):
    """Read stored samples, spacing and ordered slice indices from a raster stack."""
    if path.is_dir():
        names = [p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()]
        return _raster_stack(names, lambda name: (path / name).open("rb"), job, scratch, categorical=categorical)
    if path.suffix.lower() == ".rar":
        import libarchive  # noqa: PLC0415

        pattern = re.compile(job["slice_pattern"], re.IGNORECASE)
        log = re.compile(job.get("reconstruction_log_pattern", r".*_rec\.log"), re.IGNORECASE)
        with libarchive.file_reader(str(path)) as archive:
            for entry in archive:
                name = PurePosixPath(entry.pathname.replace("\\", "/"))
                if not entry.isfile or not (pattern.fullmatch(name.as_posix()) or log.fullmatch(name.as_posix())):
                    continue
                if name.is_absolute() or ".." in name.parts:
                    raise ValueError(f"Unsafe archive member path: {name}")
                target = scratch / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as out:
                    for block in entry.get_blocks():
                        out.write(block)
        return read_raster_stack(scratch, job, scratch, categorical=categorical)
    with ZipFile(path) as archive:
        names = [member.filename for member in archive.infolist() if not member.is_dir()]
        return _raster_stack(names, archive.open, job, scratch, categorical=categorical)


def _tiff_spacing(image, expected_um):
    # ImageJ adds the Z pitch to ImageDescription; the TIFF resolutions are pixels per unit.
    tags = image.tag_v2
    desc = tags.get(270, "")
    meta = dict(line.split("=", 1) for line in desc.splitlines() if "=" in line)
    unit = meta.get("unit", "").strip().lower().replace(r"\u00b5", "µ")
    unit_um = {
        "um": 1,
        "µm": 1,
        "μm": 1,
        "micron": 1,
        "microns": 1,
        "micrometer": 1,
        "micrometers": 1,
        "mm": 1000,
        "cm": 10000,
    }
    xy_unit_um = {2: 25400, 3: 10000}.get(tags.get(296), unit_um.get(unit))
    expected = None if expected_um is None else np.broadcast_to(np.asarray(expected_um, dtype=float), (3,))
    if xy_unit_um is not None and 282 in tags and 283 in tags:
        xy = np.array([xy_unit_um / float(tags[283]), xy_unit_um / float(tags[282])])
    else:
        xy = None if expected is None else expected[1:]
    if "spacing" in meta and unit in unit_um:
        depth = float(meta["spacing"]) * unit_um[unit]
    else:
        depth = None if expected is None else expected[0]
    if depth is None or xy is None:
        raise ValueError("TIFF stack has no complete voxel calibration and no source spacing was supplied")
    spacing = np.array([depth, *xy])
    if not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError("TIFF stack voxel calibration must be finite and positive")
    if expected is not None and not np.allclose(spacing, expected, atol=0.04, rtol=0):
        raise ValueError("TIFF calibration differs from expected spacing")
    return spacing


def read_tiff_stack(path, job, scratch):
    """Read a multipage grayscale TIFF, retaining its stored counts and calibrated grid."""
    if path.suffix.lower() == ".bz2":
        target = scratch / "volume.tif"
        with bz2.open(path, "rb") as source, target.open("wb") as out:
            shutil.copyfileobj(source, out, length=1024**2)
        path = target
    with Image.open(path) as image:
        if image.format != "TIFF" or image.n_frames < 2:
            raise ValueError("Expected a multi-frame TIFF stack")
        spacing = _tiff_spacing(image, job.get("spacing_um"))
        if (limit := job.get("max_spacing_um")) is not None and np.max(spacing) > limit + 1e-6:
            raise ValueError(f"TIFF voxel spacing {spacing.tolist()} exceeds {limit} µm")
        first = _stored_pixels(image)
        stack = np.lib.format.open_memmap(
            scratch / "intensity.npy", mode="w+", dtype=first.dtype, shape=(image.n_frames, *first.shape)
        )
        stack[0] = first
        for index in range(1, image.n_frames):
            image.seek(index)
            pixels = _stored_pixels(image)
            if pixels.shape != first.shape or pixels.dtype != first.dtype:
                raise ValueError(f"TIFF slice grid or dtype changes at frame {index}")
            stack[index] = pixels
    return stack, spacing / 1000


def read_dicom_stack(path, scratch):
    """Return stored counts, spacing, origin and rescale metadata on an axial grid."""
    import pydicom  # noqa: PLC0415

    with ZipFile(path) as archive:
        members = []
        for name in archive.namelist():
            if name.lower().endswith(".dcm") and "__MACOSX" not in PurePosixPath(name).parts:
                with archive.open(name) as stream:
                    meta = pydicom.dcmread(stream, stop_before_pixels=True)
                members.append((tuple(map(float, meta.ImagePositionPatient)), name, meta))
        if len(members) < 2:
            raise ValueError(f"Need at least two DICOM slices: {path.name}")
        members.sort(key=lambda member: member[0][2])
        positions = np.array([xyz for xyz, _, _ in members])
        increments = np.diff(positions, axis=0)
        depth = np.median(increments[:, 2])
        if depth <= 0 or not np.allclose(increments, (0, 0, depth), atol=1e-5, rtol=0):
            raise ValueError(f"Nonuniform DICOM slice positions: {path.name}")
        first = members[0][2]
        spacing = np.array([depth, *first.PixelSpacing], dtype=float)
        scale = tuple(first.get(tag) for tag in ("RescaleSlope", "RescaleIntercept", "RescaleType"))
        for _, name, meta in members:
            slope = meta.get("RescaleSlope", 1)
            if meta.PhotometricInterpretation != "MONOCHROME2" or not np.isfinite(slope) or slope <= 0:
                raise ValueError(f"Unsupported DICOM intensity polarity: {name}")
            if (
                meta.SeriesInstanceUID != first.SeriesInstanceUID
                or not np.allclose(meta.ImageOrientationPatient, (1, 0, 0, 0, 1, 0))
                or not np.allclose(meta.PixelSpacing, spacing[1:])
                or tuple(meta.get(tag) for tag in ("RescaleSlope", "RescaleIntercept", "RescaleType")) != scale
            ):
                raise ValueError(f"Mixed or nonaxial DICOM lattice: {name}")
        volume = None
        for i, (_, name, _) in enumerate(members):
            values = pydicom.dcmread(io.BytesIO(archive.read(name))).pixel_array
            if volume is None:
                volume = np.lib.format.open_memmap(
                    scratch / "intensity.npy", mode="w+", dtype=values.dtype, shape=(len(members), *values.shape)
                )
            if values.shape != volume.shape[1:] or values.dtype != volume.dtype:
                raise ValueError(f"DICOM slice shape or dtype changed: {name}")
            volume[i] = values
    return volume, spacing, positions[0], scale


def read_hasi_labels(label_path, bones_path, shape, spacing, origin):
    """Align both supplied NRRD label arrays to the original CT grid."""
    import nrrd  # noqa: PLC0415

    def aligned(path):
        labels, header = nrrd.read(str(path), index_order="C")
        if header.get("space") not in (None, "left-posterior-superior"):
            raise ValueError(f"NRRD space does not match the DICOM coordinate system: {path.name}")
        directions = header["space directions"]
        if not np.allclose(directions, np.diag(spacing[::-1]), atol=1e-6, rtol=0):
            raise ValueError(f"NRRD directions do not match the CT grid: {path.name}")
        offset = ((origin - header["space origin"]) / spacing[::-1])[::-1]
        start = np.rint(offset).astype(int)
        stop = start + shape
        if not np.allclose(start, offset, atol=1e-4, rtol=0) or np.any(start < 0) or np.any(stop > labels.shape):
            raise ValueError(f"CT grid does not fit within labels: {path.name}")
        return labels[tuple(slice(a, b) for a, b in zip(start, stop, strict=True))]

    return aligned(Path(label_path)), aligned(Path(bones_path))
