#!/usr/bin/env python
"""Exercise the model-facing workspace and observation boundary."""

import json
import shlex
from dataclasses import asdict

import numpy as np
import pytest

from halo.environments.registry import build_environment
from scripts.environments.measure_mix.environment import register_measure_mix
from scripts.environments.morphometry.curriculum import build_split
from scripts.environments.morphometry.environment import (
    CANONICAL_SYSTEM_PROMPT,
    SYSTEM_PROMPT_VARIANTS,
    MorphometryEnvironment,
    select_system_prompt,
)
from scripts.environments.morphometry.volumes import LIBRARY_DIR
from tests.common.bubblewrap import has_bubblewrap_namespaces

pytestmark = pytest.mark.skipif(not has_bubblewrap_namespaces(), reason="test host cannot create a Bubblewrap jail")


@pytest.fixture
def morphometry_task(tmp_path):
    task = next(build_split(0, "train"))
    case = task.visible_case
    library = tmp_path / LIBRARY_DIR
    library.mkdir()
    mask = np.indices((24, 26, 28))[2] % 5 >= 2
    np.savez_compressed(
        library / f"{case.source_specimen}-{case.crop_index}.npz",
        mask=mask,
        grey=1500 * mask,
        affine=np.array([1, 625]),
        spacing_zyx_mm=np.array([0.01] * 3),
    )
    tasks_path = tmp_path / "tasks.jsonl"
    row = asdict(task)
    tasks_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return task, tasks_path


def test_model_sees_only_visible_case(morphometry_task):
    task, tasks_path = morphometry_task
    env = MorphometryEnvironment(str(tasks_path))
    try:
        env.verify_backend()
        assert env.registry.names() == ["read", "bash", "bash_manage", "edit", "write", "grep", "find", "ls"]
        ids, initial = env.reset(
            ["unused"], [{"id": task.id, "hidden_cases": [asdict(case) for case in task.hidden_cases]}]
        )
        system, user = initial[0].observation
        assert system["role"] == "system" and "<cwd>\n/sandbox\n</cwd>" in system["content"]
        assert "grep" in system["content"] and "coding assistant" not in system["content"].casefold()
        assert user == {"role": "user", "content": task.prompt}
        result = env.step(
            ids,
            [""],
            [
                {
                    "tool_calls": [
                        {
                            "id": "1",
                            "function": {"name": "ls", "arguments": json.dumps({"path": "."})},
                        },
                        {
                            "id": "2",
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps(
                                    {"command": f"test ! -e {shlex.quote(str(tasks_path))} && echo 'not mounted'"}
                                ),
                            },
                        },
                    ]
                }
            ],
        )[0]
        seen = json.dumps(result.observation)
        assert all(str(case.seed) not in seen for case in task.hidden_cases)
        assert "hidden_cases" not in seen
        listing = result.observation[-2]["content"]
        assert set(listing.splitlines()) == {
            "roi.npy",
            "scan.json",
            "scan.npy",
            "thickness.py",
            *task.workspace_files,
        }
        assert result.observation[-1]["content"] == "command: exited (exit code 0)\nnot mounted\n"

        def bash_step(command, **opts):
            call = {"id": command, "function": {"name": "bash", "arguments": json.dumps({"command": command, **opts})}}
            return env.step(ids, [""], [{"tool_calls": [call]}])[0].observation[-1]["content"]

        started = bash_step("while [ ! -f ready ]; do sleep .02; done", background=True)
        bash_id = started.split(":")[0]
        completed = bash_step("touch ready; sleep .1")
        assert f"Background bash {bash_id} exited" in completed
        assert f"Background bash {bash_id}" not in bash_step("true")
    finally:
        env.close()


def test_measure_mix_routes_both_task_families(morphometry_task, tmp_path):
    morphometry, morphometry_path = morphometry_task
    science_path = tmp_path / "science.jsonl"
    science = {
        "id": "compute",
        "family": "research_compute",
        "split": "train",
        "prompt": "Compute the mean from the values file.",
        "files": {"values.csv": "value\n4\n6\n"},
        "answer": {"mean": "5"},
        "tolerance": {"mean": "0.001"},
        "sources": {"values": {"source": "Fixture", "license": "CC0-1.0", "url": "https://example.org"}},
    }
    science_path.write_text(json.dumps(science) + "\n")
    register_measure_mix()
    env = build_environment(
        "measure_mix",
        {
            "morphometry_tasks_path": str(morphometry_path),
            "science_tasks_path": str(science_path),
            "carry_reasoning": True,
            "reasoning_effort": "low",
            "reasoning_effort_profiles": {"low": {"reasoning_budget": 200}},
        },
    )
    try:
        env.verify_backend()
        with pytest.raises(ValueError, match="Unknown task ID"):
            env.reset(["unknown"], [{"id": "unknown"}])
        ids, initial = env.reset(["unused", "unused"], [{"id": morphometry.id}, {"id": science["id"]}])
        assert ids[0] != ids[1]
        assert [step.observation[-1]["content"] for step in initial] == [morphometry.prompt, science["prompt"]]
        assert env.carry_reasoning and env.reasoning_terms_for_effort("low") == (200, 0.0)

        call = {"id": "list", "function": {"name": "ls", "arguments": '{"path":"."}'}, "type": "function"}
        result = env.step(ids, ["", ""], [{"tool_calls": [call], "reasoning": "Inspect."}] * 2)
        assert "scan.npy" in result[0].observation[-1]["content"]
        assert result[1].observation[-1]["content"].strip() == "values.csv"
        assert [step.observation[-2]["thinking"] for step in result] == ["Inspect.", "Inspect."]
        result = env.step(ids, ["No submission.", '{"mean": 5}'])
        assert all(step.done for step in result)
        assert [step.trajectory.total_reward for step in result] == [0.0, 1.0]
        morphometry_metrics, science_metrics = (env.rollout_metrics(step.trajectory) for step in result)
        assert morphometry_metrics["morphometry/unaltered_case_score"] == 0.0
        assert not any(key.startswith("morphometry/") for key in science_metrics)
        env.cleanup(ids)
        assert env.get_trajectories(ids) == [None, None]
    finally:
        env.close()


def test_factual_system_prompt_canonical_and_varied_modes(morphometry_task):
    task, tasks_path = morphometry_task
    assert len(SYSTEM_PROMPT_VARIANTS) == 4
    for variant in SYSTEM_PROMPT_VARIANTS:
        lower = variant.casefold()
        assert "coding assistant" not in lower
        assert "computational scientist" in lower
        assert "numpy" in lower and "scipy" in lower and "pandas" in lower and "pil" in lower
        assert "network" in lower
        assert "png" in lower and "jpeg" in lower and "read" in lower
        assert "unseen cases" in lower
        assert "<cwd>\n/sandbox\n</cwd>" in variant

    # Canonical mode always returns the exact same fixed prompt across tasks (for base-vs-trained evals).
    assert {select_system_prompt(f"task-{i}", mode="canonical") for i in range(20)} == {CANONICAL_SYSTEM_PROMPT}

    # Varied mode deterministically covers all 4 variants across task IDs and stays stable per task.
    varied = {select_system_prompt(f"task-{i}", mode="varied", seed=0) for i in range(40)}
    assert varied == set(SYSTEM_PROMPT_VARIANTS)
    assert select_system_prompt(task.id, mode="varied", seed=7) == select_system_prompt(task.id, mode="varied", seed=7)

    env = MorphometryEnvironment(str(tasks_path), system_prompt_mode="varied", system_prompt_seed=7)
    try:
        _, initial_a = env.reset(["unused"], [{"id": task.id}])
        _, initial_b = env.reset(["unused"], [{"id": task.id}])
        expected = select_system_prompt(task.id, mode="varied", seed=7)
        assert initial_a[0].observation[0] == {"role": "system", "content": expected}
        assert initial_b[0].observation[0] == {"role": "system", "content": expected}
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
