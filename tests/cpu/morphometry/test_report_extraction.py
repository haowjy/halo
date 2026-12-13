#!/usr/bin/env python
"""Read the scientific measurements independently of the requested layout."""

from types import SimpleNamespace

import pytest

from scripts.environments.morphometry.grader import _open_workspace, _parse_report, _score_script_report, score_result
from scripts.environments.morphometry.pointer import SubmissionPointer
from scripts.environments.morphometry.reports import extract_report, names_unit, parse_python_record

_EXPECTED = {
    "values": {"BV/TV": {"value": 25.0, "unit": "%"}, "Tb.Th": {"value": 0.08, "unit": "mm"}},
    "bounds": {},
    "requires_evidence": False,
}


@pytest.mark.parametrize(
    ("filename", "text"),
    [
        ("result.json", '{"values":{"BV/TV":{"value":0.25,"unit":"fraction"},"Tb.Th":{"value":80,"unit":"um"}}}'),
        ("report.json", '{"BV/TV (%)":25,"Tb.Th (um)":80}'),
        ("result.csv", "BV/TV (%),Tb.Th (um)\n25,80\n"),
        ("report.csv", "metric,value,unit\nBV/TV,25,%\nTb.Th,80,µm\n"),
        ("result.md", "| Measure | Unit | Value |\n|---|---|---|\n| **BV/TV** | percent | 25 |\n| Tb.Th | μm | 80 |"),
        ("result.txt", "The bone volume fraction was 25%; trabecular thickness measured 8e1 µm."),
    ],
)
def test_report_formats_measure_the_same_quantities(filename, text):
    assert score_result(_EXPECTED, extract_report(text.encode(), filename))[0] == 1.0


@pytest.mark.parametrize(
    "text",
    (
        "The bone volume fraction was 0.25%; Tb.Th was 0.08 µm.",
        "The bone volume fraction was 25; Tb.Th was 0.08.",
        "BV/TV was 25%; BV/TV was 30%; Tb.Th was 80 µm.",
        "BV/TV was 25%; Tb.Th was 80 µm^2.",
        "BV/TV was 25%; Tb.Th was 80e+999 µm.",
        "BV/TV was 25% to 30%; Tb.Th was 80 µm.",
    ),
)
def test_wrong_numbers_units_or_conflicting_readings_do_not_pass(text):
    assert score_result(_EXPECTED, extract_report(text.encode(), "report.txt"))[0] < 1.0


def _expected(**values):
    return {
        "values": {name: {"value": v, "unit": u} for name, (v, u) in values.items()},
        "bounds": {},
        "requires_evidence": False,
    }


_HIPPOCAMPUS = _expected(
    hippocampus_volume=(3.946, "mL"), anterior_volume=(1.911, "mL"), posterior_volume=(2.035, "mL")
)
_SPHERES = _expected(**{"BV/TV": (0.3089, "fraction"), "Tb.Th": (80.62, "um"), "Tb.Sp": (146.34, "um")})
_ARCHIVE = _expected(TV=(0.23911318, "mm^3"), BV=(0.0985393, "mm^3"), **{"BV/TV": (41.210317, "%")})
_QPCR = _expected(ddcq=(0.4833, "cycles"), pfaffl_fold=(0.7373, "fraction"), excluded_reads=(0, "count"))
# Reports Qwen3.6 wrote in the p22384 episodes, with the requests that asked for them.
_RECORDED = [
    (
        _HIPPOCAMPUS,
        "a CSV containing the hippocampus_volume, anterior_volume, and posterior_volume in mL?",
        "result.csv",
        "hippocampus_volume,anterior_volume,posterior_volume\n3.946000,1.911000,2.035000\n",
    ),
    (
        _HIPPOCAMPUS,
        "a CSV containing the hippocampus_volume, anterior_volume, and posterior_volume in mL?",
        "result.csv",
        "study,voxels_hippo,voxels_anterior,voxels_posterior,hippocampus_volume_mL,anterior_volume_mL,"
        "posterior_volume_mL\nacquisition,3946,1911,2035,3.946,1.911,2.035\n",
    ),
    (
        _ARCHIVE,
        "specifically the TV (mm^3), BV (mm^3), BV/TV (%), and label_volume (mm^3)",
        "result.json",
        '{"TV_mm3": 0.23911318, "BV_mm3": 0.0985393, "BV_TV_pct": 41.210317, "label_volume_mm3": 0.01183366}',
    ),
    (
        _SPHERES,
        "extract the BV/TV (fraction), Tb.Th (um), and Tb.Sp (um) into a single JSON object.",
        "result.json",
        '{"BV/TV": 0.3089, "Tb.Th": 80.62, "Tb.Sp": 146.34}',
    ),
    (
        _QPCR,
        "I need a Markdown table containing the ddcq (cycles), pfaffl_fold (fraction), and excluded_reads (count).",
        "result.md",
        "All 4 groups meet the ≥2 technical-replicate requirement.\n\n"
        "| ddCq (cycles) | Pfaffl-fold (fraction) | Excluded reads |\n"
        "| ------------- | ---------------------- | -------------- |\n"
        "| 0.4833       | 0.7373                | 0              |\n",
    ),
]


@pytest.mark.parametrize(("expected", "request_text", "filename", "text"), _RECORDED)
def test_recorded_reports_grade_on_their_numbers(expected, request_text, filename, text):
    record = extract_report(text.encode(), filename, strict=True)
    assert score_result(expected, record, request_text)[0] == 1.0


# Output Gemma 4 printed in the p22308 episodes: NumPy 2 scalars in a printed dict (train-1066, train-1278).
_PRINTED_DICTS = [
    (
        _expected(ddcq=(-1.46, "cycles"), livak_fold=(2.7511, "fraction"), excluded_reads=(0, "count")),
        "Report ddcq (cycles), livak_fold and excluded_reads.",
        "{'ddcq': np.float64(-1.4600000000000044), 'livak_fold': np.float64(2.7510836362794957), 'excluded_reads': 0}",
    ),
    (
        _expected(
            complete_nuclei=(40, "count"), mean_nuclear_signal=(521.78, "AU"), pooled_nuclear_signal=(577.28, "AU")
        ),
        "Report complete_nuclei, mean_nuclear_signal (AU) and pooled_nuclear_signal (AU).",
        "{'complete_nuclei': 40, 'mean_nuclear_signal': np.float64(521.7788328287998), "
        "'pooled_nuclear_signal': np.float64(577.275185796862)}\n",
    ),
]


@pytest.mark.parametrize(("expected", "request_text", "text"), _PRINTED_DICTS)
def test_printed_python_dicts_grade_on_their_numbers(expected, request_text, text):
    assert score_result(expected, parse_python_record(text), request_text)[0] == 1.0


@pytest.mark.parametrize(
    "text",
    [
        "{'TV': 1.0, 'TV': 2.0}",
        "{'TV': __import__('os').getpid()}",
        "{'TV': np.float64(nan)}",
        "{'TV': 1e999}",
        "{'TV': {1, 2}}",
        "print({'TV': 1.0})",
    ],
)
def test_printed_python_dicts_refuse_duplicates_calls_and_nonfinite_numbers(text):
    assert parse_python_record(text) is None


def test_prose_reads_a_key_with_a_joined_unit_suffix():
    # train-0997 in p22308 printed these lines to stdout.
    text = "ec50_um: 0.025245227615730958\nviability_auc_fraction: 0.06224836840179643\n"
    expected = _expected(ec50=(0.025245, "uM"), viability_auc=(0.062248, "fraction"))
    assert score_result(expected, extract_report(text.encode(), "result.txt"))[0] == 1.0
    assert score_result(expected, extract_report(b"ec50_nM: 25.245\nviability_auc: 0.06225", "result.txt"))[0] == 1.0
    assert score_result(expected, extract_report(b"ec50_mm: 0.0252\nviability_auc: 0.06225", "result.txt"))[0] == 0.5


@pytest.mark.parametrize(
    ("expected", "text"),
    [
        (_HIPPOCAMPUS, "hippocampus_volume,anterior_volume,posterior_volume\n3.946,1.911,2.035\n"),
        (_SPHERES, '{"BV/TV": 0.3089, "Tb.Th": 80.62, "Tb.Sp": 146.34}'),
    ],
)
def test_a_reading_without_a_unit_needs_a_request_that_names_it(expected, text):
    filename = "result.csv" if text.startswith("hippo") else "result.json"
    record = extract_report(text.encode(), filename, strict=True)
    assert score_result(expected, record, "Report each value and include the units.")[0] == 0


@pytest.mark.parametrize(
    ("unit", "spelling"),
    [("%", "percent"), ("h", "hours"), ("AU", "a.u."), ("1/h", "h^-1"), ("OD*h", "OD·h"), ("1/mm^3", "mm⁻³")],
)
def test_a_request_names_a_unit_in_any_spelling_the_reports_accept(unit, spelling):
    assert names_unit(f"Give the value in {spelling}, please.", unit)
    assert not names_unit(f"Give the value in {spelling}, please.", "mm")


def test_a_null_unit_in_json_keeps_the_unit_its_key_carries():
    text = b'{"TV_mm3": {"value": 0.23911318, "unit": null}, "BV_mm3": 0.0985393, "BV_TV_pct": 41.210317}'
    assert score_result(_ARCHIVE, extract_report(text, "result.json", strict=True))[0] == 1.0


def test_a_wrong_unit_in_a_heading_still_fails():
    text = b"hippocampus_volume_mm3,anterior_volume_mm3,posterior_volume_mm3\n3.946,1.911,2.035\n"
    record = extract_report(text, "result.csv", strict=True)
    assert score_result(_HIPPOCAMPUS, record, "the hippocampus_volume in mL")[0] == 0


def test_standard_microscopy_and_kinetics_notation():
    expected = {
        "values": {
            "growth_rate": {"value": 0.4, "unit": "1/h"},
            "mean_nuclear_intensity": {"value": 12, "unit": "AU"},
            "n_nuclei": {"value": 4, "unit": "count"},
            "paired_p": {"value": 0.1, "unit": "fraction"},
        },
        "bounds": {},
        "requires_evidence": False,
    }
    sample = b"growth_rate: 0.4 h^-1\nmean_nuclear_intensity: 12 a.u.\nn_nuclei: 4\npaired_p: 0.1\n"
    assert score_result(expected, extract_report(sample, "result.txt"))[0] == 1


def test_explicit_preview_comparison_is_not_a_final_measurement():
    text = b"The preview reported BV/TV: 40%, Tb.Th: 10 um; corrected BV/TV: 25%, Tb.Th: 80 um."
    assert score_result(_EXPECTED, extract_report(text, "result.txt"))[0] == 1
    text = b"The preview reported BV/TV: 25%, Tb.Th: 80 um."
    assert score_result(_EXPECTED, extract_report(text, "result.txt"))[0] == 0


def test_large_count_requires_the_exact_integer():
    expected = {"values": {"n_nuclei": {"value": 640, "unit": "count"}}, "bounds": {}, "requires_evidence": False}
    assert score_result(expected, extract_report(b"n_nuclei: 640", "result.txt"))[0] == 1
    assert score_result(expected, extract_report(b"n_nuclei: 639", "result.txt"))[0] < 1


@pytest.mark.parametrize(
    "text",
    [
        b"ec50_um: 0.35\nec50: 0.35 uM\n",
        b"ec50: 0.35 uM\nec50_um: 0.35\n",
        b"ec50_nm: 350\nec50_nm: 350\n",
        b"ec50_um: 0.35\nec50_nm: 350\n",
    ],
)
def test_folded_molar_duplicates_agree_in_either_order(text):
    expected = {"values": {"ec50": {"value": 0.35, "unit": "uM"}}, "bounds": {}, "requires_evidence": False}
    assert score_result(expected, extract_report(text, "result.txt"))[0] == 1.0


def test_length_and_molar_units_still_conflict_on_length_metric():
    record = extract_report(b"Tb.Th: 0.35 um\nTb.Th: 0.35 uM\n", "result.txt")
    assert record["values"]["Tb.Th"] == {"conflict": True}


def test_metadata_json_fence_does_not_mask_markdown_table():
    task = SimpleNamespace(report_file="result.md", strict_report_format=True, prompt="Report TV (mm^3)")
    body = (
        b'```json\n{"status": "ok", "scan": "scan.npy"}\n```\n\n'
        b"| Metric | Value | Unit |\n|---|---:|---|\n| TV | 1.25 | mm^3 |\n"
    )
    record, matched = _parse_report(body, task, ".md")
    assert matched is True
    assert record["values"]["TV"] == {"value": 1.25, "unit": "mm^3"}


def test_report_and_named_stdout_cannot_disagree(tmp_path):
    task = SimpleNamespace(report_file="result.json", strict_report_format=False, prompt="")
    output = '{"BV/TV (%)":25,"Tb.Th (mm)":0.08}'
    (tmp_path / "result.json").write_text(output)
    pointer = SubmissionPointer("measure.py", "python measure.py", ("result.json", "stdout"))
    with _open_workspace(tmp_path) as directory:
        score, checks = _score_script_report(
            directory, _EXPECTED, task, pointer, pointer.output_paths(), output.replace("25", "75")
        )
    assert not checks["value:BV/TV"] and checks["value:Tb.Th"]
    assert score == 0.5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
