#!/usr/bin/env python
"""Group graded case scores into unaltered and perturbed cases."""

import pytest

from scripts.environments.morphometry.perturbation_scores import (
    CaseScores,
    summarize_by_perturbation,
    summarize_unaltered_vs_perturbed,
)

_GRADES = [
    {"perturbation": "none", "score": 1.0},
    {"perturbation": "reconstruction", "score": 0.5},
    {"perturbation": "ring_artifact", "score": 0.25},
    {"perturbation": "swapped_wells", "score": 0.0},
    {"perturbation": "ring_artifact", "score": 0.75},
]


def test_unaltered_cases_are_none_and_reconstruction():
    grouped = summarize_unaltered_vs_perturbed(_GRADES)
    assert list(grouped) == ["unaltered", "perturbed"]
    assert grouped == {
        "unaltered": CaseScores(2, 0.75),
        "perturbed": CaseScores(3, 1.0 / 3),
    }
    assert summarize_unaltered_vs_perturbed(_GRADES[:2]) == {"unaltered": CaseScores(2, 0.75)}
    assert summarize_unaltered_vs_perturbed([]) == {}


def test_scores_by_perturbation_name():
    assert summarize_by_perturbation(_GRADES) == {
        "none": CaseScores(1, 1.0),
        "reconstruction": CaseScores(1, 0.5),
        "ring_artifact": CaseScores(2, 0.5),
        "swapped_wells": CaseScores(1, 0.0),
    }


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
