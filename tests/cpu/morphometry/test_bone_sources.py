#!/usr/bin/env python
"""Check manifest updates and crop usability without rewriting old scans."""

import io
import json
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from scripts.environments.morphometry.bone_sources import _crop_anchor, _threshold_mask, build_bone_volumes
from scripts.environments.morphometry.volumes import CROP_OFFSETS


def _sample_bone(shape):
    mask = np.broadcast_to((np.arange(shape[2]) % 32) < 8, shape).copy()
    return mask, np.where(mask, 95, 10).astype(np.uint8)


def test_crop_anchor_selects_four_mixed_windows():
    mask, intensity = _sample_bone((136, 136, 136))
    anchor = np.asarray(_crop_anchor(mask, intensity))
    assert np.all((anchor >= 0) & (anchor + 128 <= mask.shape))
    for offset in CROP_OFFSETS:
        region = tuple(slice(i, i + 96) for i in anchor + 32 * np.asarray(offset))
        assert 0.02 < mask[region].mean() < 0.98


def test_crop_anchor_uses_short_axes_without_padding_the_volume():
    mask, intensity = _sample_bone((35, 140, 62))
    z, y, x = _crop_anchor(mask, intensity)
    assert z == x == 0
    assert 0 <= y <= 12


def test_crop_anchor_keeps_all_corners_inside_the_cylinder():
    mask, intensity = _sample_bone((136, 200, 200))
    anchor = _crop_anchor(mask, intensity, xy_radius_fraction=0.49)
    for y in (anchor[1], anchor[1] + 127):
        for x in (anchor[2], anchor[2] + 127):
            assert np.hypot(y - 99.5, x - 99.5) <= 98


def test_signed_mask_threshold_includes_negative_background(tmp_path):
    intensity = np.full((16, 16, 16), -50, dtype=np.int16)
    intensity[8:, :, :] = 100
    mask, _, _ = _threshold_mask(intensity, tmp_path)
    np.testing.assert_array_equal(mask, intensity > 0)


def test_cylinder_mask_excludes_bright_sample_holder(tmp_path):
    y, x = np.ogrid[:128, :128]
    distance = np.hypot(y - 63.5, x - 63.5)
    bone = distance < 15
    holder = (distance > 50) & (distance < 60)
    intensity = np.broadcast_to(np.select([bone, holder], [120, 250], default=10).astype(np.uint8), (24, 128, 128))

    mask, _, _ = _threshold_mask(intensity, tmp_path, xy_radius_fraction=0.30)

    np.testing.assert_array_equal(mask, np.broadcast_to(bone, intensity.shape))


def test_build_bone_volumes_preserves_existing_archive_and_ignores_incomplete_input(tmp_path):
    volumes = tmp_path / "volumes"
    volumes.mkdir()
    path = volumes / "hasi-01.npz"
    mask, intensity = _sample_bone((128, 128, 128))
    np.savez_compressed(path, intensity=intensity, mask=mask)
    original = path.read_bytes()
    manifest = volumes / "manifest.jsonl"
    old = {
        "source": "hasi",
        "id": "01",
        "npz": path.name,
        "shape": list(mask.shape),
        "spacing_zyx_mm": [0.01, 0.02, 0.03],
        "licence": "CC BY 4.0",
    }
    manifest.write_text(json.dumps(old) + "\n")
    jobs = tmp_path / "jobs.jsonl"
    legacy = {"source": "hasi", "id": "01", "animal_id": "hasi:01", "legacy_mask_method": "Published mask"}
    raw = tmp_path / "raw" / "hasi"
    raw.mkdir(parents=True)
    (raw / "unreadable.zip").touch()
    incomplete = {
        "source": "hasi",
        "id": "02",
        "animal_id": "hasi:02",
        "archive": "unreadable.zip",
        "format": "dicom",
        "labels": ["not-downloaded.nrrd"],
    }
    jobs.write_text(json.dumps(legacy) + "\n" + json.dumps(incomplete) + "\n")
    build_bone_volumes(tmp_path, jobs)
    row = json.loads(manifest.read_text())
    assert all(row[key] == value for key, value in old.items())
    assert row["animal_id"] == "hasi:01"
    assert row["scan_id"] == "hasi-01"
    assert row["voxel_size_um"] == 30
    assert row["mask_method"] == "Published mask"
    assert row["age"] is None
    assert path.read_bytes() == original
    assert (tmp_path / "processing" / "previews" / "hasi-01.png").is_file()


def test_build_bone_volumes_requires_an_animal_id(tmp_path):
    jobs = tmp_path / "jobs.jsonl"
    jobs.write_text(json.dumps({"source": "hasi", "id": "01", "animal_id": ""}))
    with pytest.raises(ValueError, match="animal_id must be a non-empty string"):
        build_bone_volumes(tmp_path, jobs)


@pytest.mark.parametrize(
    ("shift", "classes", "error"),
    [(0, [1, 2], None), (1, [1, 2], "slice indices"), (0, [0], "positive integer")],
)
def test_raster_labels_are_preserved_and_exclude_pores(tmp_path, shift, classes, error):
    raw = tmp_path / "raw" / "reference"
    raw.mkdir(parents=True)
    labels = np.array([[[0, 1, 2], [1, 3, 0]], [[3, 0, 1], [0, 2, 0]]], dtype=np.uint8)
    gray = np.array([[[46, 1800, 1700], [1600, 410, 51]], [[340, 61, 1500], [12, 3500, 66]]], dtype=np.uint16)
    archive = raw / "slices.zip"
    with ZipFile(archive, "w") as z:
        for index in (1, 0):
            for folder, pixels in (("gray", gray[index]), ("labels", labels[index])):
                buf = io.BytesIO()
                image = Image.fromarray(pixels)
                if folder == "labels":
                    image.putpalette([0, 0, 0, 255, 90, 70, 88, 196, 255, 254, 208, 80])
                image.save(buf, format="TIFF")
                z.writestr(f"{folder}/{index + (shift if folder == 'labels' else 0)}.tif", buf.getvalue())
    job = {
        "id": "01",
        "source": "reference",
        "animal_id": "reference:01",
        "archive": archive.name,
        "format": "raster",
        "slice_pattern": r"gray/(\d+)\.tif",
        "label_slice_pattern": r"labels/(\d+)\.tif",
        "bone_label_ids": classes,
        "sections": 2,
        "spacing_um": 10.25,
        "license": "CC0 1.0",
    }
    jobs = tmp_path / "jobs.jsonl"
    jobs.write_text(json.dumps(job) + "\n")
    if error:
        with pytest.raises(ValueError, match=error):
            build_bone_volumes(tmp_path, jobs)
        assert not (tmp_path / "volumes" / "manifest.jsonl").exists()
    else:
        build_bone_volumes(tmp_path, jobs)
        with np.load(tmp_path / "volumes" / "reference-01.npz") as volume:
            np.testing.assert_array_equal(volume["intensity"], gray)
            np.testing.assert_array_equal(volume["labels"], labels)
            np.testing.assert_array_equal(volume["mask"], np.isin(labels, [1, 2]))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
