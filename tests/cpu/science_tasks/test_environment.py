"""Exercise literature evidence and numeric grading through the native pi protocol."""

import json

import pytest

from scripts.environments.science_tasks.environment import ScienceTasksEnvironment
from scripts.environments.science_tasks.grading import Task, grade
from scripts.environments.science_tasks.self_check import _check_overlap
from tests.common.bubblewrap import has_bubblewrap_namespaces

TARGET = "papers/pmid_1.txt"
METHOD = "Investigators randomized thirty patients between the study arms."
RESULT = "Only the exposed cohort improved on the prespecified endpoint."
BACKGROUND = "Earlier studies disagreed about the intervention."
DISTRACTOR = "The exposed cohort showed no significant improvement."
SOURCE = {"source": "Fixture", "license": "CC0-1.0", "url": "https://example.org"}
PAPER = {
    "id": "literature",
    "family": "pubmedqa",
    "split": "train",
    "prompt": "Read the workspace.",
    "files": {
        TARGET: f"[BACKGROUND]\n{BACKGROUND}\n\n[METHODS]\n{METHOD}\n\n[RESULTS]\n{RESULT}\n",
        "papers/pmid_2.txt": f"[RESULTS]\n{DISTRACTOR}\n",
    },
    "answer": {"pmid": "1", "answer": "yes"},
    "tolerance": {},
    "sources": {"1": SOURCE, "2": SOURCE},
}
COMPUTE = {
    "id": "number",
    "family": "research_compute",
    "split": "train",
    "prompt": "Read the workspace.",
    "files": {"values.csv": "arm,minutes\nA,120\nB,2\n"},
    "answer": {"mean": "120", "n": "1"},
    "tolerance": {"mean": "0.1", "n": "0.001"},
    "sources": {"number": SOURCE},
}


@pytest.fixture
def env(tmp_path):
    if not has_bubblewrap_namespaces():
        pytest.skip("test host cannot create a Bubblewrap jail")
    path = tmp_path / "tasks.jsonl"
    path.write_text("\n".join(map(json.dumps, (PAPER, COMPUTE))), encoding="utf-8")
    environment = ScienceTasksEnvironment(str(path))
    yield environment
    environment.close()


def test_verify_backend(env):
    env.verify_backend()


@pytest.mark.parametrize(
    ("task_id", "name", "args", "report", "score"),
    [
        (
            "literature",
            "read",
            {"path": TARGET},
            f'Here is the report: {{"pmid":1,"answer":"yes","quote":"{METHOD}"}}.',
            1,
        ),
        (
            "literature",
            "bash",
            {"command": f"cat {TARGET}"},
            f'```json\n{{"pmid":"1","answer":"yes","quote":"{RESULT[5:49]}"}}\n```',
            1,
        ),
        (
            "literature",
            "bash",
            {"command": f"cat {TARGET}; exit 1"},
            json.dumps(PAPER["answer"] | {"quote": RESULT}),
            0,
        ),
        (
            "literature",
            "bash",
            {"command": "cat papers/pmid_2.txt"},
            json.dumps(PAPER["answer"] | {"quote": DISTRACTOR}),
            0,
        ),
        ("literature", None, {}, json.dumps(PAPER["answer"] | {"quote": RESULT}), 0),
        (
            "number",
            "bash",
            {"command": "python -c 'print(len(open(\"values.csv\").readlines()))'"},
            'Computed. ```\n{"mean": 1.201e2, "n": 1}\n```',
            1,
        ),
        ("number", None, {}, '{"mean":120,"n":1}', 0),
        ("number", "bash", {"command": "true"}, '{"mean":120,"n":1}', 0),
    ],
)
def test_native_workspace_grading(env, task_id, name, args, report, score):
    ids, _ = env.reset(["Ignored trainer prompt"], [{"id": task_id}])
    if name:
        call = {"id": "inspect", "function": {"name": name, "arguments": json.dumps(args)}, "type": "function"}
        assert not env.step(ids, [""], [{"tool_calls": [call]}])[0].done
    step = env.step(ids, [report], [{}])[0]
    assert step.done
    assert step.trajectory.total_reward == score


@pytest.mark.parametrize(
    "patch",
    [
        {"pmid": "2"},
        {"answer": "no"},
        {"quote": BACKGROUND},
        {"quote": RESULT[:19]},
        {"quote": "A fabricated detailed quote."},
    ],
)
def test_literature_rejects_invalid_citations_and_answers(patch):
    output = PAPER["answer"] | {"quote": RESULT} | patch
    assert grade(Task(**PAPER), json.dumps(output), list(PAPER["files"].values())) == 0


@pytest.mark.parametrize(
    "response",
    [
        '{"mean":120.11,"n":1}',
        '{"mean":120}',
        '{"mean":120,"n":2}',
        '{"mean":Infinity,"n":1}',
        '{"mean":true,"n":1}',
        '{"answer":{"mean":120,"n":1}}',
        'First {"mean":120,"n":1}. Final {"mean":121,"n":1}',
    ],
)
def test_compute_rejects_invalid_endpoints(response):
    assert grade(Task(**COMPUTE), response, ["workspace inspected"]) == 0


@pytest.mark.parametrize(
    ("field", "train_files", "eval_files", "train_prompt", "eval_prompt"),
    [
        (
            "prompts",
            {"protocol.md": "p", "data/analysis.csv": "a"},
            {"SOP.md": "p", "case/analysis.csv": "b"},
            "Shared science prompt.",
            "Shared science prompt.",
        ),
        (
            "protocol_paths",
            {"SOP.md": "p", "data/analysis.csv": "a"},
            {"SOP.md": "p", "case/analysis.csv": "b"},
            "Train prompt.",
            "Eval prompt.",
        ),
        (
            "input_dirs",
            {"protocol.md": "p", "case/analysis.csv": "a"},
            {"SOP.md": "p", "case/analysis.csv": "b"},
            "Train prompt.",
            "Eval prompt.",
        ),
    ],
)
def test_science_overlap_rejects_shared_prompts_protocols_and_input_dirs(
    field, train_files, eval_files, train_prompt, eval_prompt
):
    train = Task(**{**COMPUTE, "id": "train-1", "split": "train", "prompt": train_prompt, "files": train_files})
    held_out = Task(**{**COMPUTE, "id": "eval-1", "split": "held-out", "prompt": eval_prompt, "files": eval_files})
    with pytest.raises(ValueError, match=field):
        _check_overlap({"train": [train], "held-out": [held_out]})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
