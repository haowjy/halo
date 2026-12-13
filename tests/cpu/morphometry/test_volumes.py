#!/usr/bin/env python
"""Protect the physical grid when a crop is resampled and reoriented."""

import numpy as np
import pytest

from scripts.environments.morphometry.oracle import resolve_expected
from scripts.environments.morphometry.volumes import SCALED, Case, build_volume


def test_rotated_and_resampled_case_preserves_spacing(tmp_path):
    case = Case(
        seed=12,
        source_specimen="hasi-F9-3wk-01-L",
        crop_index=0,
        geometry="box",
        shape=(27, 29, 31),
        spacing_order="xyz",
        spacing_unit="um",
        threshold_hu=625,
        intensity_kind=SCALED,
        anisotropic=True,
        roi_mode="mixed",
    )
    z, y, x = np.ogrid[:27, :29, :31]
    grey = 10_000 * (z - 13) + 1_000 * (y - 14) + 100 * (x - 15)
    np.savez_compressed(
        tmp_path / "hasi-F9-3wk-01-L-0.npz",
        grey=grey,
        affine=[1, 0],
        spacing_zyx_mm=[0.01, 0.02, 0.04],
    )
    volume = build_volume(tmp_path, case, ("TV", "distance"))
    # The linear ramps reveal the input axis and resampling stride independently of scan.json.
    gradients = np.array([abs(np.diff(volume.scan, axis=axis).mean()) for axis in range(3)])
    input_slopes = np.array([100, 1000, 10000])
    source_axes = (np.log10(gradients).round().astype(int) - 2).clip(0, 2)
    stride = gradients / input_slopes[source_axes]
    physical_spacing = stride * np.array([0.04, 0.02, 0.01])[source_axes]
    assert len(set(source_axes)) == 3
    assert tuple(source_axes) != (2, 1, 0)
    assert np.any(stride > 1.3)
    # The added noise does not alter the ramp; its mean gradient is a close estimate.
    np.testing.assert_allclose(np.asarray(volume.metadata["spacing"])[::-1] / 1000, physical_spacing, rtol=0.003)

    expected = resolve_expected(volume)
    p0, p1 = np.array(volume.metadata["points_zyx"])
    np.testing.assert_allclose(
        expected["values"]["distance"]["value"], np.linalg.norm((p1 - p0) * physical_spacing), rtol=0.003
    )
    np.testing.assert_allclose(
        expected["values"]["TV"]["value"], volume.roi.sum() * physical_spacing.prod(), rtol=0.003
    )


@pytest.mark.parametrize("spacing, matches", [([0.025, 0.010, 0.015], False), ([0.01, 0.01000004, 0.01], True)])
def test_reconstructed_isotropic_grid_rejects_anisotropic_source(tmp_path, spacing, matches):
    case = Case(0, "fixture", 0, "box", (24, 24, 24), "zyx", "mm", 625, SCALED, False, "mixed", "reconstruction")
    grey = np.where(np.indices(case.shape)[0] < 12, 1000, 0)
    np.savez(tmp_path / "fixture-0.npz", grey=grey, affine=[1, 625], spacing_zyx_mm=spacing)
    if not matches:
        with pytest.raises(ValueError, match="fixture.*anisotropic"):
            build_volume(tmp_path, case, ("Tb.Th",))
    else:
        volume = build_volume(tmp_path, case, ("Tb.Th",))
        assert len(set(volume.metadata["spacing"])) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
