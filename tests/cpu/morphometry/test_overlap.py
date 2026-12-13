#!/usr/bin/env python
"""Keep the split checks sensitive to edited copies and reused specimens or seeds."""

import keyword
import re
from dataclasses import replace

import pytest

from scripts.environments.morphometry.candidate_release import build_candidates, build_flexible_task
from scripts.environments.morphometry.curriculum import build_split
from scripts.environments.morphometry.overlap import verify_overlap
from scripts.environments.morphometry.specimens import SPLIT_SPECIMENS


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("edited prompt", "near-duplicate prompts"),
        ("edited starter", "near-duplicate starters"),
        ("renamed starter", "near-duplicate starter shapes"),
        ("hidden seed", "Shared case seeds"),
        ("hidden specimen", "Shared source specimens"),
    ],
)
def test_split_rejects_leakage(problem, message):
    train, evaluation = [
        next(task for task in build_split(0, split) if task.family == "fix") for split in ("train", "eval")
    ]
    if problem == "edited prompt":
        train = replace(train, prompt=train.prompt + "\nRevision 12.")
        evaluation = replace(evaluation, prompt=train.prompt.replace("12", "43").replace("One", "Each"))
    elif problem == "edited starter":
        source = train.workspace_files["measure.py"].replace("print(message)", "print(message, flush=True)")
        evaluation = replace(evaluation, workspace_files={"measure.py": source})
    elif problem == "renamed starter":
        source = re.sub(
            r"\b[A-Za-z_][A-Za-z_0-9]*\b",
            lambda word: word[0] if keyword.iskeyword(word[0]) else f"copy_{word[0]}",
            train.workspace_files["measure.py"],
        )
        evaluation = replace(evaluation, workspace_files={"measure.py": source})
    else:
        attr = "seed" if problem == "hidden seed" else "source_specimen"
        shared = getattr(train.hidden_cases[0], attr)
        hidden = replace(evaluation.hidden_cases[0], **{attr: shared})
        evaluation = replace(evaluation, hidden_cases=(hidden, *evaluation.hidden_cases[1:]))
    with pytest.raises(ValueError, match=message):
        verify_overlap([train], [evaluation])


def test_specimen_holdout_covers_each_source():
    splits = {split: list(build_split(0, split)) for split in SPLIT_SPECIMENS}
    for split, tasks in splits.items():
        assert {task.visible_case.source_specimen for task in tasks} == set(SPLIT_SPECIMENS[split])
    verify_overlap(splits["train"], splits["eval"])


def test_flexible_overlap_checks_full_prompt_and_input_basenames():
    train = build_flexible_task(next(t for t in build_candidates("train", 0) if t.family == "fix"), 0, "train")
    evaluation = build_flexible_task(
        next(
            t
            for t in build_candidates("eval", 0)
            if t.family == "fix" and getattr(t.visible_case, "domain", "bone") != "bone"
        ),
        0,
        "eval",
    )
    shared_body = (
        "Measure the compartment volume fraction and trabecular thickness across the dataset "
        "and save a CSV with units for every metric."
    )
    with pytest.raises(ValueError, match="near-duplicate prompts"):
        verify_overlap(
            [replace(train, prompt=f"Hi team,\n\n{shared_body}")],
            [replace(evaluation, prompt=f"Quick request:\n\n{shared_body}")],
        )
    shared_basename = next(iter(train.layout.inputs.values())).rpartition("/")[2]
    eval_inputs = dict(evaluation.layout.inputs)
    first_key = next(iter(eval_inputs))
    eval_inputs[first_key] = f"case/{shared_basename}"
    with pytest.raises(ValueError, match="Shared input basenames"):
        verify_overlap([train], [replace(evaluation, layout=replace(evaluation.layout, inputs=eval_inputs))])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
