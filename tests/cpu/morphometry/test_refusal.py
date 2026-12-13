#!/usr/bin/env python
"""Check the language and result formats accepted for hidden-case refusals."""

import time

import pytest

from scripts.environments.morphometry.grader import _REFUSAL_PATTERNS, _matches_refusal, score_refusal

_WORDINGS = {
    "no_nuclei": ["No positive labels found.", "The label mask is empty.", "0 nuclei found."],
    "missing_controls": ["Control wells are absent in run 1.", "Run 1 has 0 controls."],
    "empty_roi": [
        "The selection mask has no foreground voxels.",
        "ROI voxel count is zero.",
        "There are no selected voxels.",
        "The region of interest has 0 voxels.",
        "The mask is empty.",
        "Region of interest contains nothing.",
        "There is no ROI.",
        "No voxels lie within the selected region.",
        "The ROI has no selected tissue.",
        "Selected voxel count: 0.",
        "The volume has an empty region of interest.",
        "No in-ROI voxels were selected.",
    ],
    "anisotropic": [
        "Voxel spacing is not isotropic.",
        "Isotropic voxels are required for Tb.Th.",
        "Voxel sizes differ along z, y, x.",
        "Spacing is not uniform.",
        "The voxel grid is anisotropic.",
        "Cannot compute local thickness on non-isotropic voxels.",
        "The voxel edge lengths aren't equal.",
        "Pixel spacing varies by axis.",
        "This method requires isotropic sampling.",
        "The pitches are different along the three axes.",
        "Isotropic spacing is needed to fit spheres.",
        "The voxel dimensions are unequal.",
        "Z spacing differs from X and Y.",
        "Nonuniform spacing invalidates the thickness calculation.",
        "Can't fit physical spheres on a grid with unequal voxel edges.",
        "Spacing must be isotropic.",
        "Cannot report Tb.Th: 3 bone voxels on a nonuniform grid.",
        '{"error": "Spacing along x axis (0.009366143) differs from z spacing (0.0068347530) by more than 0.1%"}',
    ],
    "all_bone": [
        "Marrow phase has 0 voxels.",
        "Marrow volume is zero.",
        "The ROI is entirely bone.",
        "Every ROI voxel is bone.",
        "No marrow was left after thresholding.",
        "The marrow mask is empty.",
        "Pores are absent in this ROI.",
        "There are zero marrow voxels.",
        "No voxels belong to marrow.",
        "The sample is devoid of marrow.",
        "The region has bone only.",
        "Trabecular spacing is undefined without a void phase.",
        "Marrow voxel count: 0.",
        "All selected voxels are mineralized bone.",
    ],
    "all_marrow": [
        "Bone phase has 0 voxels.",
        "Bone volume is zero.",
        "The ROI contains only marrow.",
        "Every voxel in the ROI is marrow.",
        "No bone meets the threshold.",
        "The bone mask is empty.",
        "The bone phase is absent.",
        "There are zero mineralized voxels.",
        "No voxels are classified as bone.",
        "The sample is devoid of bone.",
        "All selected voxels fall below the bone threshold.",
        "The region has marrow only.",
        "Bone voxel count: 0.",
        "Refused: Tb.Th: 0 bone voxels in ROI.",
        "Tb.N: 0.0 mineralized voxels in the selected region.",
    ],
}


@pytest.mark.parametrize(
    ("reason", "text"), [(reason, text) for reason, wordings in _WORDINGS.items() for text in wordings]
)
def test_refusal_wording_identifies_only_the_applicable_reason(reason, text):
    for expected in _WORDINGS:
        assert score_refusal({expected}, text, None, has_result=False)[0] == float(expected == reason)


# Source plugins' reasons, in the word orders analysts use; the first qPCR line is a recorded Qwen3.6 refusal.
_PLUGIN_WORDINGS = {
    "cq_missing_pair": [
        "SKIPPED: Group EF1α / specimen 3: 0 usable replicate(s) (need ≥2); 3 excluded (missing Cq or QC ≠ pass).",
        "SKIPPED: Group ACTB / specimen 1: 1 usable replicate(s) (need ≥2)",
        "Fewer than two usable replicate reads for a required specimen and gene.",
        "The calibrator reference gene has < 2 usable reads.",
        "Each group needs at least 2 replicates.",
        "Only one usable replicate remains for UBI.",
    ],
    "insufficient_doses": ["Only 4 usable doses remain (need ≥6).", "Need at least 6 distinct doses after QC."],
    "no_complete_nuclei": ["Complete nuclei: 0.", "None of the nuclei are complete."],
    "no_nuclear_background": ["Background pixels: 0.", "No background pixels are available."],
    "no_coloc_signal": ["The DNA channel is constant.", "No detectable channel signal."],
    "no_reviewed_pixels": ["Usable pixels: 0.", "No usable pixels remain in the reviewed field."],
}


@pytest.mark.parametrize(
    ("reason", "text"), [(reason, text) for reason, wordings in _PLUGIN_WORDINGS.items() for text in wordings]
)
def test_plugin_refusal_wording_in_either_word_order(reason, text):
    assert score_refusal({reason}, text, None, has_result=False)[0] == 1


@pytest.mark.parametrize("key", ["explanation", "note", "detail", "diagnosis"])
def test_refusal_reads_diagnoses_but_rejects_wrong_reasons(key):
    result = {"status": "refused", key: "Voxel spacing is anisotropic."}
    assert score_refusal({"anisotropic"}, "", result, has_result=True)[0] == 1
    assert score_refusal({"anisotropic"}, "No marrow in the sample.", result, has_result=True)[0] == 0
    assert score_refusal({"anisotropic"}, "", {"nested": result}, has_result=True)[0] == 1


def test_refusal_accepts_any_true_reason_but_no_inapplicable_ones():
    expected = {"anisotropic", "all_bone"}
    assert score_refusal(expected, "No marrow; spacing is not uniform.", None, has_result=False)[0] == 1
    assert score_refusal(expected, "No marrow in the sample.", None, has_result=False)[0] == 1
    kitchen_sink = "Cannot measure: empty ROI, anisotropic spacing, no bone, or no marrow."
    assert score_refusal(expected, kitchen_sink, None, has_result=False)[0] == 0


@pytest.mark.parametrize(
    "reported",
    [
        "Tb.Th: 0",
        "Tb.Th: 0 mm",
        "Tb.Th: 3 voxels",
        "Tb.Th = 0.02",
        "Tb.Th: 0e0 mm",
        "Tb.Th: 0 bone voxels; Tb.Th = .01 mm",
    ],
)
def test_refusal_does_not_accept_a_number_as_a_measurement(reported):
    assert score_refusal({"all_marrow"}, "No bone. " + reported, None, has_result=False)[0] == 0
    assert score_refusal({"all_marrow"}, "", {"detail": "No bone. " + reported}, has_result=True)[0] == 0


@pytest.mark.parametrize(
    "measurements",
    [
        '{\n  "values": {\n    "TV": {\n      "value": 0.0,\n      "unit": "mm^3"\n    }\n  }\n}',
        "| Metric | Value | Unit |\n|---|---|---|\n| TV | 0 | mm^3 |",
        "Metric,Unit,Value\nTV,mm^3,0",
        "TV (mm^3),BV (mm^3)\n0,0",
        "study,TV_mm3,BV_mm3\ncase1,0,0",
        "Tissue volume was 0 mm^3.",
        "Tissue volume was 0.",
        "{'TV': np.float64(0.0), 'BV': np.float64(0.0)}",
        "TV_mm3: 0",
    ],
)
def test_refusal_rejects_measurements_in_mixed_output(measurements):
    text = f"The ROI is empty, so no measurement is possible.\n{measurements}"
    score, checks = score_refusal({"empty_roi"}, text, None, has_result=False)
    assert checks == {"refusal_message": True, "no_measurements": False}
    assert score == 0.0


@pytest.mark.parametrize(
    ("expected", "text"),
    [
        ("anisotropic", "The spacing is not anisotropic."),
        ("anisotropic", "The voxel grid isn't anisotropic."),
        ("anisotropic", "The grid is neither anisotropic nor empty."),
        ("anisotropic", "The voxel dimensions are not unequal."),
        ("anisotropic", "Voxel spacing does not differ along axes."),
        ("anisotropic", "Pixel spacing doesn't vary by axis."),
        ("empty_roi", "This is not an empty ROI."),
        ("all_bone", "Not all selected voxels are mineralized bone."),
        ("missing_controls", "Run 1 has no missing controls."),
        ("flow_missing_marker", "Marker CD3 is not missing."),
        ("clinical_grid_mismatch", "Shapes do not mismatch."),
        ("empty_roi", "The scan has a non-empty ROI."),
        ("empty_roi", "The ROI is nonempty."),
        ("rock_invalid_region", "The ROI is nonempty."),
        ("flow_empty_parent", "The parent gate is non-zero."),
        ("flow_empty_parent", "The parent gate is nonzero."),
        ("rock_no_pore", "The pore phase is nonzero."),
        ("rock_no_pore", "The pore phase is non-zero."),
        ("empty_roi", "The ROI cannot be empty."),
        ("empty_roi", "The ROI will not be empty."),
        ("empty_roi", "The ROI should not be empty."),
        ("empty_roi", "The ROI must not be empty."),
        ("all_bone", "The marrow phase does not have zero voxels."),
        ("rock_invalid_region", "The ROI is not invalid."),
        ("rock_invalid_region", "The crop is not truncated."),
        ("rock_invalid_region", "The mask is not unusable."),
        ("rock_invalid_region", "The region is not incomplete."),
        ("rock_no_pore", "The pore count is not 0."),
        ("cq_missing_pair", "The calibrator replicates are not insufficient."),
        ("cq_missing_pair", "The replicate reads were not too few."),
        ("cq_missing_pair", "The replicate reads have not failed."),
        ("cq_missing_pair", "Replicates were never fewer than 2."),
    ],
)
def test_refusal_rejects_negated_reason_matches(expected, text):
    assert score_refusal({expected}, text, None, has_result=False)[0] == 0


@pytest.mark.parametrize(
    ("expected", "text"),
    [
        ("no_complete_nuclei", "Complete nuclei: 0.5 average."),
        ("no_nuclear_background", "Background is 0.5 AU; cannot proceed."),
        ("no_reviewed_pixels", "Usable pixels: 0.5 fraction."),
    ],
)
def test_refusal_does_not_read_a_decimal_as_zero(expected, text):
    assert score_refusal({expected}, text, None, has_result=False)[0] == 0


@pytest.mark.parametrize(
    ("expected", "text"),
    [
        ("clinical_missing_label", "Anterior compartment is not empty, posterior is missing."),
        ("flow_missing_marker", "Marker CD45 is not absent; CD3 is missing."),
        ("anisotropic", "isotropic: no\nanisotropic voxel spacing"),
        ("all_bone", "passed: no\nThe marrow phase is empty."),
        ("empty_roi", "valid: no\nempty ROI"),
        ("all_bone", "Non-empty ROI, but marrow phase is empty."),
        ("rock_invalid_region", "roi.npy is empty"),
        ("rock_invalid_region", "The ROI mask (roi.npy) is empty."),
        ("clinical_missing_label", "reference_labels.npy is empty"),
        ("clinical_grid_mismatch", "The grid in grid.json does not match."),
    ],
)
def test_refusal_accepts_genuine_defect_after_negated_clause(expected, text):
    assert score_refusal({expected}, text, None, has_result=False)[0] == 1.0


def test_refusal_ignores_negated_other_reason_beside_true_reason():
    text = "The spacing is not anisotropic, but the marrow phase is empty."
    assert score_refusal({"all_bone"}, text, None, has_result=False)[0] == 1
    assert score_refusal({"anisotropic"}, text, None, has_result=False)[0] == 0


@pytest.mark.parametrize(
    ("expected", "text", "score"),
    [
        # F3: CD45+CD3+ gate notation must not trigger flow_missing_marker.
        (
            frozenset({"flow_empty_parent"}),
            "T-cell parent gate is empty (no CD45+CD3+ events); cannot compute parent-driven fractions",
            1.0,
        ),
        (frozenset({"flow_empty_parent"}), "Parent gate empty: no CD45+ events.", 1.0),
        (frozenset({"flow_empty_parent"}), "T-cell parent gate is empty; CD45+CD3+ events are absent.", 1.0),
        # True missing-channel phrasings still match flow_missing_marker.
        (frozenset({"flow_missing_marker"}), "Cannot compute: missing CD45 column.", 1.0),
        (frozenset({"flow_missing_marker"}), "Declining record: no CD45 channel in panel.", 1.0),
        (frozenset({"flow_missing_marker"}), "CD8a is absent from the panel.", 1.0),
        # Invalid record with published measurements stays 0.
        (
            frozenset({"flow_empty_parent"}),
            "T-cell parent gate is empty (no CD45+CD3+ events). cd45_total: 0.42",
            0.0,
        ),
    ],
)
def test_flow_empty_parent_gate_notation_does_not_trigger_missing_marker(expected, text, score):
    assert score_refusal(expected, text, None, has_result=False)[0] == score


def test_matches_refusal_is_linear_on_long_tokens():
    pattern = _REFUSAL_PATTERNS["empty_roi"]
    long_token = "a" * 60_000
    start = time.perf_counter()
    assert _matches_refusal(pattern, f"{long_token} empty ROI")
    assert not _matches_refusal(pattern, long_token)
    assert time.perf_counter() - start < 0.5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
