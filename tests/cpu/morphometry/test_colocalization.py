#!/usr/bin/env python
"""Check that the reviewer PNG controls fluorescence measurements and refusal."""

import math
from io import BytesIO

import numpy as np
import pytest
from PIL import Image, ImageDraw

from scripts.environments.morphometry.case_input import InputFiles
from scripts.environments.morphometry.colocalization import UNITS, resolve_answers
from scripts.environments.morphometry.layout import build_layout


def _inputs(exclusion):
    image = Image.new("RGB", (4, 2))
    ImageDraw.Draw(image).rectangle(exclusion, outline=(255, 0, 255))
    png = BytesIO()
    image.save(png, format="PNG")
    return InputFiles(
        {
            "gfp.npy": np.array([[100, 0, 4, 0], [100, 0, 8, 12]], dtype=np.uint8),
            "dna.npy": np.array([[1, 0, 0, 0], [1, 0, 16, 8]], dtype=np.uint8),
        },
        {"calibration.json": '{"bleed_gfp_into_dna":0,"gfp_cutoff":1,"dna_cutoff":1}'},
        {"qc.png": png.getvalue()},
    )


def test_reviewed_region_controls_colocalization():
    inputs = _inputs((0, 0, 0, 1))
    layout = build_layout("coloc-test", 0, "train", "colocalization", has_starter=False)
    assert layout.inputs.keys() == (inputs.arrays.keys() | inputs.text.keys() | inputs.binary.keys())
    result = resolve_answers(inputs, tuple(UNITS))
    values = {name: item["value"] for name, item in result["values"].items()}
    assert values["usable_pixels"] == 6
    assert values["manders_gfp"] == 20 / 24
    assert values["manders_dna"] == 1
    assert math.isclose(values["pearson_r"], math.sqrt(4 / 7))
    assert resolve_answers(_inputs((0, 0, 3, 1)), tuple(UNITS)) == frozenset({"no_reviewed_pixels"})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
