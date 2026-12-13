#!/usr/bin/env python
"""Check stored gray levels and the physical grid of reconstructed slice stacks."""

import bz2
import io
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image, TiffImagePlugin

from scripts.environments.morphometry.scan_stacks import (
    read_dicom_stack,
    read_hasi_labels,
    read_raster_stack,
    read_tiff_stack,
)


def test_raster_stack_preserves_counts_and_uses_numeric_slice_order(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    archive = tmp_path / "scan.zip"
    # SkyScan LUTs may shift displayed gray by one. The stored counts must not move.
    palette = np.repeat(np.maximum(np.arange(256) - 1, 0), 3).tolist()
    with ZipFile(archive, "w") as output:
        for index, gray in ((10, 255), (9, 2)):
            image = Image.frombytes("P", (2, 2), bytes([gray]) * 4)
            image.putpalette(palette)
            with output.open(f"scan_rec{index}.bmp", "w") as member:
                image.save(member, format="BMP")
    job = {"slice_pattern": r".*_rec(\d+)\.bmp", "sections": 2, "spacing_um": 5.06}
    intensity, spacing, indices = read_raster_stack(archive, job, scratch)
    assert indices == (9, 10)
    np.testing.assert_array_equal(intensity[:, 0, 0], [2, 255])
    np.testing.assert_allclose(spacing, [0.00506] * 3)

    with ZipFile(archive, "a") as output:
        output.writestr("scan_rec12.bmp", b"")
    with pytest.raises(ValueError, match="missing slices or has duplicate or irregular"):
        read_raster_stack(archive, {**job, "sections": 3}, scratch)


@pytest.mark.parametrize(
    ("scout", "scout_size", "error"),
    [(2, (3, 5), None), (3, (3, 5), "noncontiguous"), (2, (2, 2), "same dimensions")],
)
def test_raster_stack_only_skips_boundary_localizers(tmp_path, scout, scout_size, error):
    archive = tmp_path / "scan.zip"
    with ZipFile(archive, "w") as output:
        for index in (2, 3, 4):
            with output.open(f"scan ({index}).bmp", "w") as member:
                Image.new("L", scout_size if index == scout else (2, 2), index).save(member, format="BMP")
    job = {"slice_pattern": r"scan \((\d+)\)\.bmp", "sections": 2, "spacing_um": 11, "scout_indices": [scout]}
    if error:
        with pytest.raises(ValueError, match=error):
            read_raster_stack(archive, job, tmp_path)
    else:
        intensity, _, indices = read_raster_stack(archive, job, tmp_path)
        assert indices == (3, 4)
        np.testing.assert_array_equal(intensity[:, 0, 0], [3, 4])


@pytest.mark.parametrize("log", ["scan_rec.log", "Acquisition/scan.log"])
def test_raster_stack_uses_section_increment_and_spacing_from_log(tmp_path, log):
    archive = tmp_path / "scan.zip"
    with ZipFile(archive, "w") as output:
        for index in (1, 3, 5):
            with output.open(f"scan_rec{index}.png", "w") as member:
                Image.new("L", (2, 2), index).save(member, format="PNG")
        output.writestr(
            log,
            "[Reconstruction]\nSection to Section Step=2\nPixel Size (um)=2.51087\nSections Count=3\n",
        )
    job = {"slice_pattern": r".*_rec(\d+)\.png"}
    if log.startswith("Acquisition"):
        job["reconstruction_log_pattern"] = r"Acquisition/.*\.log"
    intensity, spacing, indices = read_raster_stack(archive, job, tmp_path)
    assert indices == (1, 3, 5)
    np.testing.assert_array_equal(intensity[:, 0, 0], [1, 3, 5])
    np.testing.assert_allclose(spacing, [0.00502174, 0.00251087, 0.00251087])
    with pytest.raises(ValueError, match="log spacing differs"):
        read_raster_stack(archive, {**job, "spacing_um": 2.5}, tmp_path)


def _tiff_bytes(*, dtype, description, photometric=1, orientation=1):
    info = TiffImagePlugin.ImageFileDirectory_v2()
    info[270] = description
    info[282] = TiffImagePlugin.IFDRational(1, 5)
    info[283] = TiffImagePlugin.IFDRational(1, 8)
    info[296] = 1
    info[262] = photometric
    info[274] = orientation
    first, second = (Image.fromarray(np.full((3, 5), value, dtype=dtype)) for value in (1000, 50000))
    payload = io.BytesIO()
    first.save(payload, format="TIFF", save_all=True, append_images=[second], tiffinfo=info)
    return payload.getvalue()


@pytest.mark.parametrize(
    ("dtype", "unit", "order"),
    [("<u2", "micron", b"II"), (">u2", "micron", b"MM"), (">u2", "micrometers", b"MM"), (">u2", r"\u00b5m", b"MM")],
)
def test_multipage_tiff_preserves_uint16_levels_and_calibration(tmp_path, dtype, unit, order):
    filename = tmp_path / "scan.tif.bz2"
    payload = _tiff_bytes(dtype=dtype, description=f"ImageJ=1.54f\nimages=2\nunit={unit}\nspacing=12\n")
    assert payload[:2] == order
    filename.write_bytes(bz2.compress(payload))

    intensity, spacing = read_tiff_stack(filename, {"max_spacing_um": 15}, tmp_path)

    assert intensity.dtype == np.uint16
    np.testing.assert_array_equal(intensity[:, 0, 0], [1000, 50000])
    np.testing.assert_allclose(spacing, [0.012, 0.008, 0.005])
    with pytest.raises(ValueError, match="exceeds 10"):
        read_tiff_stack(filename, {"max_spacing_um": 10}, tmp_path)


def test_multipage_tiff_requires_z_pitch_when_only_xy_is_calibrated(tmp_path):
    path = tmp_path / "scan.tif"
    path.write_bytes(_tiff_bytes(dtype="<u2", description="ImageJ=1.54f\nimages=2\nunit=micron\n"))
    with pytest.raises(ValueError, match="no complete voxel calibration"):
        read_tiff_stack(path, {}, tmp_path)


def test_multipage_tiff_rejects_white_is_zero(tmp_path):
    path = tmp_path / "scan.tif"
    path.write_bytes(
        _tiff_bytes(dtype="<u2", description="ImageJ=1.54f\nimages=2\nunit=micron\nspacing=12\n", photometric=0)
    )
    with Image.open(path) as first:
        assert first.tag_v2[262] == 0
    with pytest.raises(ValueError, match="WhiteIsZero"):
        read_tiff_stack(path, {}, tmp_path)


def test_multipage_tiff_rejects_unhandled_orientation(tmp_path):
    path = tmp_path / "scan.tif"
    path.write_bytes(_tiff_bytes(dtype="<u2", description="ImageJ=1.54f\nunit=micron\nspacing=12\n", orientation=4))
    with pytest.raises(ValueError, match="orientation"):
        read_tiff_stack(path, {}, tmp_path)


def _write_dicom_series(pydicom, path, photometric, slope):
    with ZipFile(path, "w") as archive:
        for name, z, count in (("a.dcm", 1.1, -2), ("z.dcm", 1.0, -5)):
            meta = pydicom.dataset.FileMetaDataset()
            meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
            ds = pydicom.dataset.FileDataset(name, {}, file_meta=meta, preamble=b"\0" * 128)
            ds.SeriesInstanceUID = "1.2.3"
            ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
            ds.ImagePositionPatient = [0.0, 0.0, z]
            ds.PixelSpacing = [0.2, 0.3]
            ds.RescaleSlope, ds.RescaleIntercept = slope, -1000.0
            ds.BitsAllocated = ds.BitsStored = 16
            ds.HighBit, ds.PixelRepresentation, ds.SamplesPerPixel = 15, 1, 1
            ds.Rows = ds.Columns = 2
            ds.PhotometricInterpretation = photometric
            ds.PixelData = np.full((2, 2), count, dtype="<i2").tobytes()
            stream = io.BytesIO()
            ds.save_as(stream)
            archive.writestr(name, stream.getvalue())


@pytest.mark.parametrize(("photometric", "slope"), [("MONOCHROME1", 0.25), ("MONOCHROME2", -0.25)])
def test_dicom_stack_rejects_inverted_intensity(tmp_path, photometric, slope):
    pydicom = pytest.importorskip("pydicom")
    archive = tmp_path / "scan.zip"
    _write_dicom_series(pydicom, archive, photometric, slope)
    with pytest.raises(ValueError, match="intensity polarity"):
        read_dicom_stack(archive, tmp_path)


def test_dicom_stack_uses_patient_coordinates_and_preserves_stored_counts(tmp_path):
    pydicom = pytest.importorskip("pydicom")
    archive = tmp_path / "scan.zip"
    _write_dicom_series(pydicom, archive, "MONOCHROME2", 0.25)
    intensity, spacing, origin, scale = read_dicom_stack(archive, tmp_path)
    np.testing.assert_array_equal(intensity[:, 0, 0], [-5, -2])
    np.testing.assert_allclose(spacing, [0.1, 0.2, 0.3])
    np.testing.assert_allclose(origin, [0.0, 0.0, 1.0])
    assert scale[:2] == (0.25, -1000)


def test_hasi_labels_align_padded_bones_and_reject_ras_space(tmp_path):
    nrrd = pytest.importorskip("nrrd")
    whole, bones = tmp_path / "whole.nrrd", tmp_path / "bones.nrrd"
    source = np.arange(64, dtype=np.uint8).reshape(4, 4, 4)
    directions = np.diag([0.3, 0.2, 0.1])
    header = {"space": "left-posterior-superior", "space directions": directions, "space origin": [0, 0, 0]}
    nrrd.write(str(bones), source, header=header, index_order="C")
    shape, spacing, origin = (2, 2, 2), np.array([0.1, 0.2, 0.3]), np.array([0.3, 0.2, 0.1])
    detected = source[1:3, 1:3, 1:3]
    nrrd.write(str(whole), detected, header={**header, "space origin": origin}, index_order="C")
    for label in read_hasi_labels(whole, bones, shape, spacing, origin):
        np.testing.assert_array_equal(label, detected)
    nrrd.write(str(bones), source, header={**header, "space": "right-anterior-superior"}, index_order="C")
    with pytest.raises(ValueError, match="NRRD space"):
        read_hasi_labels(whole, bones, shape, spacing, origin)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
