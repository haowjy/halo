"""Assign reviewed requests under split-wide wording and cross-split overlap limits."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from math import ceil, floor, inf
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from .morphometry.overlap import framing_ngrams, has_framing_overlap

if TYPE_CHECKING:
    from .flexible_requests import Request

Pool = tuple[str, str, str]
DRAFT_USE_CAP = 4
MEASUREMENT_SPLIT_CAP_FRACTION = 0.10
_SOLVE_SECONDS = 90


@dataclass(frozen=True)
class ScaffoldingBaseline:
    """What a release's kept rows fix for new drafts: each split's phrase cap and counts, and the kept prompts, which a
    draft for another split may not closely repeat."""

    limits: dict[str, int]
    counts: dict[str, Counter[str]]
    prompts: dict[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class Assignment:
    prompts: dict[str, str]
    scaffolding: dict
    shortfalls: dict[Pool, int]
    draft_gaps: dict[Pool, int]


class _AssignmentProblem:
    def __init__(self):
        self.cost = []
        self.upper = []
        self.lower_limits = []
        self.upper_limits = []
        self.rows = []
        self.columns = []
        self.coefficients = []

    def variable(self, upper, *, cost=0):
        column = len(self.cost)
        self.cost.append(cost)
        self.upper.append(upper)
        return column

    def constrain(self, columns, *, lower=0, upper=inf):
        row = len(self.lower_limits)
        self.lower_limits.append(lower)
        self.upper_limits.append(upper)
        for column, coefficient in columns:
            self.rows.append(row)
            self.columns.append(column)
            self.coefficients.append(coefficient)

    def solve(self):
        matrix = coo_array(
            (self.coefficients, (self.rows, self.columns)),
            shape=(len(self.lower_limits), len(self.cost)),
            dtype=np.float64,
        ).tocsc()
        solution = milp(
            self.cost,
            integrality=np.ones(len(self.cost)),
            bounds=Bounds(0, self.upper),
            constraints=LinearConstraint(matrix, self.lower_limits, self.upper_limits),
            options={"mip_rel_gap": 0, "time_limit": _SOLVE_SECONDS},
        )
        values = np.rint(solution.x).astype(int) if solution.x is not None else None
        return values, None if solution.success else solution.message


def frequent_scaffolding(counts):
    return [list(pair) for pair in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:10]]


def _constrain_overlap(problem, draft_columns, sizes, complete_grams, first_paragraph_grams):
    active = {}
    drafts = sorted(draft_columns)
    for i, left in enumerate(drafts):
        for right in drafts[i + 1 :]:
            if left[0] == right[0] or not (
                has_framing_overlap(complete_grams[left], complete_grams[right])
                or (
                    left in first_paragraph_grams
                    and right in first_paragraph_grams
                    and has_framing_overlap(first_paragraph_grams[left], first_paragraph_grams[right])
                )
            ):
                continue
            for draft in (left, right):
                if draft not in active:
                    active[draft] = problem.variable(1)
                    problem.constrain(
                        [*((column, 1) for column in draft_columns[draft]), (active[draft], -sizes[draft[0]])],
                        lower=-inf,
                        upper=0,
                    )
            problem.constrain(((active[left], 1), (active[right], 1)), upper=1)


def assign_requests(
    requests: list[Request],
    pools: dict[Pool, list[str]],
    seed: int,
    *,
    max_uses: int = DRAFT_USE_CAP,
    measurement_split_cap_fraction: float = MEASUREMENT_SPLIT_CAP_FRACTION,
    science_split_cap_fraction: float = 0.25,
    science_pool_cap_fraction: float = 0.5,
    scaffolding_baseline: ScaffoldingBaseline | None = None,
) -> Assignment:
    """Maximize covered tasks without exceeding wording limits; report pools that need more drafts."""
    if max_uses < 1:
        raise ValueError("max_uses must be positive")
    if not 0 < measurement_split_cap_fraction <= 1:
        raise ValueError("measurement_split_cap_fraction must be in (0, 1]")
    if not 0 < science_split_cap_fraction <= 1:
        raise ValueError("science_split_cap_fraction must be in (0, 1]")
    if not 0 < science_pool_cap_fraction <= 1:
        raise ValueError("science_pool_cap_fraction must be in (0, 1]")
    if not requests:
        return Assignment({}, {}, {}, {})
    sizes = Counter(request.split for request in requests)
    pool_sizes = Counter(request.key for request in requests)
    science_splits = {request.split for request in requests if request.family == "research_compute"}
    limits = {
        split: max(
            floor(size * (science_split_cap_fraction if split in science_splits else measurement_split_cap_fraction)),
            8,
        )
        for split, size in sizes.items()
    }
    counts = defaultdict(Counter)
    if scaffolding_baseline is not None:
        limits = scaffolding_baseline.limits
        counts.update({split: grams.copy() for split, grams in scaffolding_baseline.counts.items()})
        for split, limit in limits.items():
            if over := Counter({gram: count for gram, count in counts[split].items() if count > limit}):
                raise ValueError(
                    f"Inherited request scaffolding exceeds the {split} cap of {limit}: {frequent_scaffolding(over)}"
                )
    pool_limits = {
        pool: max(ceil(science_pool_cap_fraction * size), 8)
        for pool, size in pool_sizes.items()
        if pool[0] in science_splits
    }
    cohorts = defaultdict(list)
    for request in sorted(requests, key=lambda item: item.id):
        cohorts[replace(request, id="")].append(request.id)
    kept = (
        {
            split: [framing_ngrams(prompt) for prompt in prompts]
            for split, prompts in scaffolding_baseline.prompts.items()
        }
        if scaffolding_baseline is not None
        else {}
    )
    # The release check refuses a draft this close to a kept prompt of the other split, so it is never eligible.
    eligible = {
        pool: sorted(
            draft
            for draft in set(pools.get(pool, ()))
            if not any(
                has_framing_overlap(framing_ngrams(draft), grams)
                for split, prompts in kept.items()
                if split != pool[0]
                for grams in prompts
            )
        )
        for pool in sorted(pool_sizes)
    }
    for pool, drafts in eligible.items():
        random.Random(f"{seed}:{pool}:prompt").shuffle(drafts)
    draft_gaps = {
        pool: (size + max_uses - 1) // max_uses - len(eligible[pool])
        for pool, size in pool_sizes.items()
        if size > max_uses * len(eligible[pool])
    }

    problem = _AssignmentProblem()
    tiebreak_rng = random.Random(f"{seed}:tiebreak")
    tiebreak_scale = 0.25 / len(requests)
    gram_columns, pool_gram_columns = defaultdict(list), defaultdict(list)
    gram_templates = defaultdict(set)
    use_columns, draft_columns = defaultdict(list), defaultdict(list)
    complete_grams, first_paragraph_grams = {}, {}
    choices = {}
    for request, ids in cohorts.items():
        candidates = {}
        for draft in eligible[request.key]:
            column = problem.variable(len(ids), cost=tiebreak_rng.random() * tiebreak_scale)
            candidates[column] = draft
            for gram in sorted(request.scaffolding(draft)):
                gram_columns[request.split, gram].append(column)
                gram_templates[request.split, gram].add(request.template)
                if request.split in science_splits:
                    pool_gram_columns[request.key, gram].append(column)
            use_columns[request.key, draft].append(column)
            scoped_draft = request.split, draft
            draft_columns[scoped_draft].append(column)
            if scoped_draft not in complete_grams:
                complete_grams[scoped_draft] = framing_ngrams(draft)
                if request.family != "research_compute":
                    first_paragraph_grams[scoped_draft] = framing_ngrams(draft.partition("\n\n")[0])
        missing = problem.variable(len(ids), cost=1)
        problem.constrain(((column, 1) for column in (*candidates, missing)), lower=len(ids), upper=len(ids))
        choices[request] = candidates, missing
    for (split, gram), columns in gram_columns.items():
        if split not in science_splits or len(gram_templates[split, gram]) >= 2:
            problem.constrain(((column, 1) for column in columns), upper=limits[split] - counts[split][gram])
    for (pool, _), columns in pool_gram_columns.items():
        problem.constrain(((column, 1) for column in columns), upper=pool_limits[pool])
    for (pool, _), columns in use_columns.items():
        if pool not in draft_gaps:
            problem.constrain(((column, 1) for column in columns), upper=max_uses)
    _constrain_overlap(problem, draft_columns, sizes, complete_grams, first_paragraph_grams)
    result, failure = problem.solve()
    if failure:
        incumbent = Counter()
        if result is not None:
            for request, (_, missing) in choices.items():
                incumbent[request.key] += int(result[missing])
        raise ValueError(
            f"Request assignment not proven: {failure}. "
            f"Unproven shortfalls in current solution: {sorted((+incumbent).items()) if result is not None else 'unknown'}. "
            f"Pools below {max_uses}-use supply: {sorted(draft_gaps.items())}."
        )

    selected, pool_counts, shortfalls = {}, defaultdict(Counter), Counter()
    for request, ids in cohorts.items():
        candidates, missing = choices[request]
        drafts = [draft for column, draft in candidates.items() for _ in range(result[column])]
        random.Random(f"{seed}:{request.key}:assignment").shuffle(drafts)
        selected.update(zip(ids, drafts, strict=False))
        shortfalls[request.key] += int(result[missing])
        for draft, frequency in Counter(drafts).items():
            for gram in request.scaffolding(draft):
                if request.split not in science_splits or len(gram_templates[request.split, gram]) >= 2:
                    counts[request.split][gram] += frequency
                if request.split in science_splits:
                    pool_counts[request.key][gram] += frequency
    summary = {}
    for split, limit in limits.items():
        entry = {
            "cap": limit,
            "top_10": frequent_scaffolding(counts[split]),
            "over_cap": sum(count > limit for count in counts[split].values()),
        }
        if split in science_splits:
            entry["pools"] = {
                ":".join(pool): {
                    "cap": pool_limit,
                    "top_10": frequent_scaffolding(pool_counts[pool]),
                    "over_cap": sum(count > pool_limit for count in pool_counts[pool].values()),
                }
                for pool, pool_limit in sorted(pool_limits.items())
                if pool[0] == split
            }
        summary[split] = entry
    return Assignment(selected, summary, dict(+shortfalls), draft_gaps)
