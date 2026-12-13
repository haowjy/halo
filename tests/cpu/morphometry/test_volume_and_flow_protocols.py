#!/usr/bin/env python
"""Closed-form checks for the clinical, sandstone, and nested gating protocols."""

import json

import numpy as np
import pytest

from scripts.environments.morphometry import clinical_volume, flow_cytometry, porous_media
from scripts.environments.morphometry.case_input import InputFiles


def test_hippocampus_ml_and_dice_use_separate_compartment_labels():
    reference = np.array([[[1, 1, 2, 2, 0]]], dtype=np.uint8)
    candidate = np.array([[[1, 2, 2, 0, 2]]], dtype=np.uint8)
    inputs = InputFiles(
        {"mri.npy": reference.astype(float), "reference_labels.npy": reference, "candidate_labels.npy": candidate},
        {"grid.json": json.dumps({"spacing": [500, 500, 2000], "spacing_unit": "um"})},
    )
    metrics = ("hippocampus_volume", "hippocampus_dice", "posterior_dice")
    values = clinical_volume.resolve_answers(inputs, metrics)["values"]
    assert values["hippocampus_volume"] == {"value": 0.002, "unit": "mL"}
    assert values["hippocampus_dice"]["value"] == 0.75
    assert values["posterior_dice"]["value"] == 0.4


def test_sandstone_denominator_and_local_pore_size():
    roi = np.pad(np.ones((5, 5, 5), dtype=bool), 1)
    scan = np.full(roi.shape, 10, dtype=np.int16)
    scan[2:-2, 2:-2, 2:-2] = 2
    inputs = InputFiles(
        {"intensity.npy": scan, "roi.npy": roi},
        {"grid.json": json.dumps({"voxel_um": 10.0, "pore_cutoff": 5})},
    )
    metrics = ("porosity", "pore_volume", "mean_pore_diameter")
    values = porous_media.resolve_answers(inputs, metrics)["values"]
    assert values["porosity"]["value"] == pytest.approx(27 / 125)
    assert values["pore_volume"]["value"] == pytest.approx(27e-6)
    assert values["mean_pore_diameter"]["value"] == 40


def test_flow_uses_nested_parents_on_reordered_channels():
    # Column order: CD4, CD8a, CD3, CD45, not the order of the gates.
    events = np.array([[4, 6, 8, 2], [1, 9, 8, 5], [9, 8, 8, 1], [9, 6, 1, 5], [9, 1, 4, 3]])
    gates = {"columns": ["CD4", "CD8a", "CD3", "CD45"], "cut": {"CD45": 2, "CD3": 7, "CD4": 3, "CD8a": 3}}
    inputs = InputFiles({"events.npy": events}, {"gates.json": json.dumps(gates)})
    metrics = ("tcell_total", "cd4_parent", "cd8_total", "double_positive_parent", "cd8_exclusive_parent")
    values = flow_cytometry.resolve_answers(inputs, metrics)["values"]
    assert {metric: entry["value"] for metric, entry in values.items()} == dict(
        zip(metrics, (0.4, 0.5, 0.4, 0.5, 0.5), strict=True)
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
