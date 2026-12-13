#!/usr/bin/env python
"""Check distinct 50% dose definitions and Cq quality filtering."""

import json

import pytest

from scripts.environments.morphometry import dose_response, qpcr
from scripts.environments.morphometry.case_input import InputFiles


def test_dose_fit_distinguishes_absolute_inhibition_from_curve_midpoint():
    doses = (0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30)
    table = "dose_um,viability,qc\n" + "".join(f"{dose},{0.2 + 0.9 / (1 + dose / 0.3)},pass\n" for dose in doses)
    inputs = InputFiles({}, {"viability.csv": table})
    values = dose_response.resolve_answers(inputs, ("ic50", "ec50", "retained_doses"))["values"]
    assert values["ec50"]["value"] == pytest.approx(0.3, rel=1e-5)
    assert values["ic50"]["value"] == pytest.approx(0.6, rel=1e-5)
    assert values["retained_doses"]["value"] == 8
    inputs = InputFiles({}, {"viability.csv": table.replace("pass", "reader_warning", 3)})
    assert dose_response.resolve_answers(inputs, ("ic50",)) == {"insufficient_doses"}


def test_relative_expression_uses_the_required_valid_reads_and_protocol():
    assay = {
        "sample": 1,
        "calibrator": 2,
        "target_gene": "gene",
        "reference_gene": "reference",
        "amplification_factors": {"gene": 1.8, "reference": 2.0},
    }
    table = (
        "specimen,gene,cq,qc\n"
        "1,gene,19,pass\n1,gene,20,pass\n1,gene,40,melt_warning\n"
        "1,reference,18,pass\n1,reference,18,pass\n1,reference,18,pass\n"
        "2,gene,21,pass\n2,gene,21,pass\n"
        "2,reference,19,pass\n2,reference,19,pass\n"
    )
    inputs = InputFiles({}, {"assay.json": json.dumps(assay), "cq.csv": table})
    metrics = ("ddcq", "livak_fold", "pfaffl_fold", "excluded_reads")
    result = qpcr.resolve_answers(inputs, metrics)
    assert {name: row["value"] for name, row in result["values"].items()} == pytest.approx(
        {"ddcq": -0.5, "livak_fold": 2**0.5, "pfaffl_fold": 1.8**1.5 / 2, "excluded_reads": 1}
    )
    inputs = InputFiles(
        {}, {"assay.json": json.dumps(assay), "cq.csv": table.replace("1,gene,19,pass", "1,gene,,pass")}
    )
    assert qpcr.resolve_answers(inputs, metrics) == {"cq_missing_pair"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
