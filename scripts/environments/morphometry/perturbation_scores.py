"""Graded case scores grouped by the perturbation each case carried."""

import statistics
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from typing import NamedTuple

# The `reconstruction` perturbation leaves the scan as reconstructed, with no added artifact.
UNALTERED_PERTURBATIONS = frozenset({"none", "reconstruction"})


class CaseScores(NamedTuple):
    cases: int
    mean_score: float


def _summarize(case_grades: Iterable[Mapping], group_of: Callable[[str], str]) -> dict[str, CaseScores]:
    scores = defaultdict(list)
    for grade in case_grades:
        scores[group_of(grade["perturbation"])].append(grade["score"])
    return {group: CaseScores(len(values), statistics.fmean(values)) for group, values in sorted(scores.items())}


def summarize_unaltered_vs_perturbed(case_grades: Iterable[Mapping]) -> dict[str, CaseScores]:
    """Scores under ``unaltered`` and ``perturbed``; a group with no case is absent."""
    grouped = _summarize(
        case_grades, lambda perturbation: "unaltered" if perturbation in UNALTERED_PERTURBATIONS else "perturbed"
    )
    return {group: grouped[group] for group in ("unaltered", "perturbed") if group in grouped}


def summarize_by_perturbation(case_grades: Iterable[Mapping]) -> dict[str, CaseScores]:
    """Scores under each perturbation name, ``none`` included."""
    return _summarize(case_grades, lambda perturbation: perturbation)
