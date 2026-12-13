"""Request-only work ends before the pointer exchange and grades by the returned paths."""

import json
import shlex
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from halo.environments.episodes.episode_keys import EPISODE_ERROR_KEY, LAST_TURN_KEY
from halo.environments.sandbox.bubblewrap import BubblewrapSandbox
from halo.environments.sandbox.results import SandboxAgentFault, SandboxInfraError
from scripts.environments.morphometry.bone_specimens import BONE_MANIFEST, BoneSpecimen
from scripts.environments.morphometry.candidate_release import build_candidates, build_flexible_task, build_reference
from scripts.environments.morphometry.case_dispatch import read_case_inputs
from scripts.environments.morphometry.case_input import CohortCase, CohortMember, WholeBoneCase
from scripts.environments.morphometry.curriculum import build_split
from scripts.environments.morphometry.environment import MorphometryEnvironment, MorphometryTasks
from scripts.environments.morphometry.grader import (
    _MAX_RESULT_BYTES,
    FORMAT_MISMATCH_PENALTY,
    case_perturbation,
    grade,
)
from scripts.environments.morphometry.oracle import resolve_expected
from scripts.environments.morphometry.pointer import SubmissionPointer, build_follow_up, parse_pointer
from scripts.environments.morphometry.self_check import _verify_pointer
from scripts.environments.morphometry.starters import REFERENCES
from scripts.environments.morphometry.tasks import BONE_PREFIX, BoneCase, load_tasks
from scripts.environments.morphometry.volumes import LIBRARY_DIR, build_volume
from scripts.environments.morphometry.workspace import prepare_workspace
from tests.common.bubblewrap import has_bubblewrap_namespaces

_POINTER = SubmissionPointer("analysis/measure.py", "python analysis/measure.py", "out/metrics.json")
_REPLY = json.dumps(_POINTER.to_dict())
_REQUIRES_JAIL = pytest.mark.skipif(
    not has_bubblewrap_namespaces(), reason="test host cannot create a Bubblewrap jail"
)


@pytest.mark.parametrize("reply", [_REPLY, f"```json\n{_REPLY}\n```", f"Saved.\n```\n{_REPLY}\n```"])
def test_parse_pointer(reply):
    assert parse_pointer(reply, "write") == _POINTER


def test_last_pointer_fence_wins():
    earlier = json.dumps({**_POINTER.to_dict(), "output": "first.json"})
    assert parse_pointer(f"```json\n{earlier}\n```\nActually:\n```json\n{_REPLY}\n```", "fix") == _POINTER


@pytest.mark.parametrize(
    "reply",
    [
        '{"script":',
        '["analysis/measure.py"]',
        '{"output": "result.json"}',
        json.dumps({**_POINTER.to_dict(), "command": " "}),
        json.dumps({**_POINTER.to_dict(), "command": "python " + "x" * 5000}),
        json.dumps({**_POINTER.to_dict(), "script": 7}),
    ],
)
def test_reject_malformed_script_pointer(reply):
    assert parse_pointer(reply, "write") is None


@pytest.mark.parametrize(
    "path",
    [
        "",
        "  ",
        " padded ",
        ".",
        "/etc/file",
        "C:/outside",
        "../file",
        "a/../file",
        "a\0b",
        "a/" + "x" * 256 + ".py",
        # Report text pasted where the path belongs, as Gemma 4 did in 10 of 60 p22308 episodes.
        "hippocampus_volume (mL): 3.555\nhippocampus_mean_mri (AU): 208895.99",
        "TV: 1.2",
        "{'ddcq': -1.46}",
        "out\rmetrics.json",
    ],
)
def test_reject_unsafe_paths(path):
    assert parse_pointer(json.dumps({**_POINTER.to_dict(), "script": path}), "write") is None
    assert parse_pointer(json.dumps({"output": path}), "report") is None


def test_report_pointer_only_requires_output():
    pointer = SubmissionPointer(None, None, "out/reported.csv")
    assert parse_pointer('{"output": "out/reported.csv"}', "report") == pointer
    assert parse_pointer('{"output": true}', "report") is None


def test_follow_up_varies_without_adding_delivery_requirements():
    prompts = {build_follow_up(f"task-{i}", "report") for i in range(20)}
    assert len(prompts) > 1
    assert all('```json\n{"output": "<relative path or reply>"}\n```' in prompt for prompt in prompts)
    contract = {"format": "DO NOT COPY THIS", "units": "DO NOT COPY THESE"}
    for i in range(20):
        task_id = f"task-{i}"
        prompt = build_follow_up(task_id, "write", contract)
        assert prompt == build_follow_up(task_id, "write", dict(reversed(list(contract.items()))))
        assert all(f'"{field}"' in prompt for field in ("script", "command", "output"))
        assert "DO NOT COPY" not in prompt
    assert any(
        build_follow_up(f"task-{i}", "write", contract) != build_follow_up(f"task-{i}", "write") for i in range(20)
    )


@pytest.fixture
def task_release(tmp_path):
    task = next(build_split(0, "train"))
    library = tmp_path / LIBRARY_DIR
    library.mkdir()
    mask = np.indices((24, 26, 28))[2] % 5 >= 2
    for case in (task.visible_case, *task.hidden_cases):
        np.savez_compressed(
            library / f"{case.source_specimen}-{case.crop_index}.npz",
            mask=mask,
            grey=1500 * mask,
            affine=np.array([1, 625]),
            spacing_zyx_mm=np.array([0.01] * 3),
        )
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text(json.dumps(asdict(task)) + "\n", encoding="utf-8")
    return task, tasks_path, library


@_REQUIRES_JAIL
@pytest.mark.parametrize(
    ("pointer_mode", "last_turn", "replies", "status"),
    [
        (True, False, [_REPLY], "ok"),
        (True, False, ["bad pointer", _REPLY], "retried_ok"),
        (True, False, ["bad pointer", "still bad"], "malformed"),
        (True, True, [], "missing"),
        (False, False, [], None),
    ],
)
def test_pointer_episode(task_release, pointer_mode, last_turn, replies, status):
    task, tasks_path, _ = task_release
    contract = {"request_style": "lab handoff", "format": "json"}
    tasks_path.with_name("delivery-contracts.jsonl").write_text(
        json.dumps({"task_id": task.id, **contract}) + "\n", encoding="utf-8"
    )
    options = {"pointer_mode": True} if pointer_mode else {}
    env = MorphometryEnvironment(str(tasks_path), **options)
    try:
        ids, _ = env.reset(["unused"], [{"id": task.id}])
        (step,) = env.step(ids, ["Finished the measurement."], [{LAST_TURN_KEY: last_turn}])
        if replies:
            assert not step.done and not step.truncated and step.reward == 0
            assert step.info["submit_attempts"] == 0
            index = step.info["submit_message_index"]
            assert index == 3
            assert step.observation[index - 1] == {"role": "assistant", "content": "Finished the measurement."}
            assert step.observation[index] == {
                "role": "user",
                "content": build_follow_up(task.id, task.family, contract),
            }
            for i, reply in enumerate(replies):
                (step,) = env.step(ids, [reply])
                if i + 1 < len(replies):
                    assert not step.done
                    assert step.info["submit_attempts"] == 1
                    assert step.observation[-1]["role"] == "user"
                assert step.info["submit_message_index"] == index
        assert step.done and not step.truncated
        assert step.info.get("pointer_status") == status
        assert not step.info.get("awaiting_submit")
        assert step.trajectory.total_reward == 0.0  # Valid pointers here name a script that was never written.
        # Model-caused missing/malformed terminal pointers score valid 0.0 (not infra-invalid).
        assert not step.trajectory.episode_invalid
        if status in ("ok", "retried_ok"):
            assert step.info["submission_pointer"] == _POINTER.to_dict()
        elif status:
            assert "episode_invalid_reason" not in step.info
            assert step.info["science_score"] == 0.0
        else:
            assert "submit_message_index" not in step.info
            assert step.info["final_response"] == "Finished the measurement."
    finally:
        env.close()


@pytest.mark.parametrize(
    ("perturbation", "logged"),
    [("", "none"), ("reconstruction", "reconstruction"), ("ring_artifact", "ring_artifact")],
)
def test_graded_case_records_its_perturbation(task_release, tmp_path, perturbation, logged):
    task, _, library = task_release
    task = replace(task, family="report", visible_case=replace(task.visible_case, perturbation=perturbation))
    expected = resolve_expected(build_volume(library, task.visible_case, task.metrics, task.protocol), task.protocol)
    body = json.dumps({"values": expected["values"], "evidence": expected["evidence"]})
    pointer = SubmissionPointer(None, None, "reply")
    result = grade(task, str(tmp_path), library=library, sandbox=None, pointer=pointer, reply=body)
    assert [(row["perturbation"], row["score"]) for row in result["checks"]] == [(logged, 1.0)]


@_REQUIRES_JAIL
def test_episode_logs_case_grades_and_reports_scores_by_perturbation(task_release):
    task, tasks_path, library = task_release
    task = replace(task, family="report", visible_case=replace(task.visible_case, perturbation="ring_artifact"))
    tasks_path.write_text(json.dumps(asdict(task)) + "\n", encoding="utf-8")
    expected = resolve_expected(build_volume(library, task.visible_case, task.metrics, task.protocol), task.protocol)
    env = MorphometryEnvironment(str(tasks_path), pointer_mode=True)
    try:
        ids, _ = env.reset(["unused"], [{"id": task.id}])
        env.step(ids, [json.dumps({"values": expected["values"], "evidence": expected["evidence"]})])
        (step,) = env.step(ids, ['{"output": "reply"}'])
        trajectory = step.trajectory
        assert step.done and trajectory.total_reward == 1.0
        assert trajectory.info["case_grades"] == [{"perturbation": "ring_artifact", "score": 1.0, "science_score": 1.0}]
        metrics = env.rollout_metrics(trajectory)
        assert metrics["morphometry/perturbed_case_score"] == 1.0
        assert "morphometry/unaltered_case_score" not in metrics
    finally:
        env.close()


def test_case_perturbation_defaults_to_none_for_cohort_and_whole_bone():
    whole = WholeBoneCase(seed=1, source_specimen="s", animal_id="a")
    cohort = CohortCase(seed=1, members=(CohortMember("s", "a", 0),))
    assert case_perturbation(whole) == "none"
    assert case_perturbation(cohort) == "none"


@_REQUIRES_JAIL
def test_failed_submissions_record_zero_case_grades_while_invalid_and_errors_omit(task_release):
    task, tasks_path, _ = task_release
    hidden = (
        replace(task.hidden_cases[0], perturbation=""),
        replace(task.hidden_cases[1], perturbation="ring_artifact"),
    )
    task = replace(task, family="write", hidden_cases=hidden)
    tasks_path.write_text(json.dumps(asdict(task)) + "\n", encoding="utf-8")
    expected_zeros = [
        {"perturbation": "none", "score": 0.0},
        {"perturbation": "ring_artifact", "score": 0.0},
    ]
    env = MorphometryEnvironment(str(tasks_path), pointer_mode=True)
    try:
        # 1. Valid submission pointing to a missing script -> 0.0 per hidden case.
        ids, _ = env.reset(["unused"], [{"id": task.id}])
        env.step(ids, ["Done."])
        (step,) = env.step(ids, [_REPLY])
        assert step.done and not step.trajectory.episode_invalid
        assert step.trajectory.info["case_grades"] == expected_zeros
        metrics = env.rollout_metrics(step.trajectory)
        assert metrics["morphometry/unaltered_case_score"] == 0.0
        assert metrics["morphometry/perturbed_case_score"] == 0.0

        # 2. Truncated before submitting (no pointer_status, not awaiting_submit) -> 0.0 per hidden case.
        ids, _ = env.reset(["unused"], [{"id": task.id}])
        (step,) = env.finalize_truncated(ids)
        assert step.done and not step.trajectory.episode_invalid
        assert step.trajectory.info["case_grades"] == expected_zeros

        # 3. Model-caused missing terminal pointer (pointer_missing) -> valid 0.0, not episode_invalid.
        ids, _ = env.reset(["unused"], [{"id": task.id}])
        (step,) = env.step(ids, ["Done."], [{LAST_TURN_KEY: True}])
        assert step.done and not step.trajectory.episode_invalid
        assert step.trajectory.total_reward == 0.0
        assert step.trajectory.info["case_grades"] == expected_zeros

        # 4. Episode error (driver fault) -> case_grades omitted.
        ids, _ = env.reset(["unused"], [{"id": task.id}])
        traj = env.get_trajectories(ids)[0]
        traj.info[EPISODE_ERROR_KEY] = "APIStatusError: 500"
        (step,) = env.finalize_truncated(ids)
        assert step.done and "case_grades" not in step.trajectory.info

        # 5. A tool lost to the sandbox's infrastructure -> invalid, case_grades omitted; the agent's own fault -> 0.0.
        for fault, invalid in (
            (SandboxInfraError("jail lost"), True),
            (SandboxAgentFault("workspace removed"), False),
        ):
            ids, _ = env.reset(["unused"], [{"id": task.id}])
            env._book_sandbox_fault(env.get_trajectories(ids)[0], "bash", fault)
            (step,) = env.finalize_truncated(ids)
            assert step.done and step.trajectory.episode_invalid == invalid
            assert step.trajectory.info.get("case_grades") == (None if invalid else expected_zeros)
    finally:
        env.close()


@_REQUIRES_JAIL
def test_pointer_phase_refuses_write_tools(task_release):
    task, tasks_path, _ = task_release
    env = MorphometryEnvironment(str(tasks_path), pointer_mode=True)
    try:
        ids, _ = env.reset(["unused"], [{"id": task.id}])
        env.step(ids, ["Work is done."])
        call = {
            "id": "late",
            "function": {"name": "bash", "arguments": json.dumps({"command": "touch late.py"})},
        }
        (step,) = env.step(ids, [_REPLY], [{"tool_calls": [call]}])
        assert not step.done and step.info["submit_attempts"] == 1
        assert step.info["total_tool_calls"] == 0
        assert step.observation[-2]["tool_call_id"] == "late"
        (step,) = env.step(ids, [_REPLY])
        assert step.done and step.info["pointer_status"] == "retried_ok"
    finally:
        env.close()


def test_script_pointer_missing_and_unsafe_paths_score_zero(task_release, tmp_path):
    task, _, library = task_release
    result = grade(task, str(tmp_path), library=library, sandbox=None, pointer=_POINTER)
    assert result["score"] == 0
    assert result["checks"][0]["checks"] == {"analysis/measure.py_readable": False}

    unsafe = replace(_POINTER, script="../outside.py")
    result = grade(task, str(tmp_path), library=library, sandbox=None, pointer=unsafe)
    assert result["score"] == 0
    assert result["checks"][0]["checks"] == {"submission_pointer_valid": False}


def test_report_pointer_reads_custom_output_but_not_symlinked_parent(task_release, tmp_path):
    task, _, library = task_release
    task = replace(task, family="report")
    expected = resolve_expected(build_volume(library, task.visible_case, task.metrics, task.protocol), task.protocol)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    output = outside / "metrics.json"
    output.write_text(json.dumps({"values": expected["values"], "evidence": expected["evidence"]}))
    subdirectory = workspace / "out"
    subdirectory.symlink_to(outside, target_is_directory=True)
    pointer = SubmissionPointer(None, None, "out/metrics.json")
    assert grade(task, str(workspace), library=library, sandbox=None, pointer=pointer)["score"] == 0.0

    subdirectory.unlink()
    outside.rename(subdirectory)
    assert grade(task, str(workspace), library=library, sandbox=None, pointer=pointer)["score"] == 1.0


@_REQUIRES_JAIL
def test_finalize_truncated_work_vs_pointer_phase(task_release):
    task, tasks_path, _ = task_release
    env = MorphometryEnvironment(str(tasks_path), pointer_mode=True)
    try:
        ids, _ = env.reset(["unused"], [{"id": task.id}])
        (work_cut,) = env.finalize_truncated(ids)
        assert work_cut.done and work_cut.truncated
        assert work_cut.trajectory.total_reward == 0.0
        assert not work_cut.trajectory.episode_invalid
        assert "pointer_status" not in work_cut.info

        ids, _ = env.reset(["unused"], [{"id": task.id}])
        traj = env.get_trajectories(ids)[0]
        traj.info["awaiting_submit"] = True
        (pointer_cut,) = env.finalize_truncated(ids)
        assert pointer_cut.done and pointer_cut.truncated
        assert not pointer_cut.trajectory.episode_invalid
        assert pointer_cut.trajectory.total_reward == 0.0
        assert pointer_cut.info["pointer_status"] == "missing"
        assert "episode_invalid_reason" not in pointer_cut.info

        ids, _ = env.reset(["unused"], [{"id": task.id}])
        traj = env.get_trajectories(ids)[0]
        traj.info["awaiting_submit"] = True
        traj.info[EPISODE_ERROR_KEY] = "driver error"
        (driver_cut,) = env.finalize_truncated(ids)
        assert driver_cut.done and driver_cut.truncated
        assert driver_cut.trajectory.total_reward == 0.0
        assert not driver_cut.trajectory.episode_invalid
        assert not driver_cut.info["awaiting_submit"]
        assert "pointer_status" not in driver_cut.info
    finally:
        env.close()


@pytest.mark.parametrize(
    ("report_file", "matching_output", "content_builder"),
    [
        (
            "result.csv",
            "out/metrics.csv",
            lambda expected: "metric,value,unit\n"
            + "".join(f"{name},{entry['value']},{entry['unit']}\n" for name, entry in expected["values"].items()),
        ),
        (
            "result.md",
            "out/metrics.md",
            lambda expected: "| metric | value | unit |\n| --- | --- | --- |\n"
            + "".join(
                f"| {name} | {entry['value']} | {entry['unit']} |\n" for name, entry in expected["values"].items()
            ),
        ),
        (
            "result.txt",
            "out/metrics.txt",
            lambda expected: "".join(
                f"{name}: {entry['value']} {entry['unit']}\n" for name, entry in expected["values"].items()
            ),
        ),
    ],
)
def test_report_pointer_parses_requested_format_in_file_or_reply(
    task_release, tmp_path, report_file, matching_output, content_builder
):
    task, _, library = task_release
    task = replace(task, family="report", report_file=report_file, strict_report_format=True)
    expected = resolve_expected(build_volume(library, task.visible_case, task.metrics, task.protocol), task.protocol)
    workspace = tmp_path / "workspace"
    out_dir = workspace / "out"
    out_dir.mkdir(parents=True)
    (out_dir / "out.json").write_text(
        json.dumps({"values": expected["values"], "evidence": expected["evidence"]}), encoding="utf-8"
    )
    other_format = grade(
        task, str(workspace), library=library, sandbox=None, pointer=SubmissionPointer(None, None, "out/out.json")
    )
    assert other_format["score"] == 1.0 - FORMAT_MISMATCH_PENALTY
    assert other_format["checks"][0]["checks"]["format_matched"] is False

    body = content_builder(expected)
    (workspace / matching_output).write_text(body, encoding="utf-8")
    (out_dir / "any.extension").write_text(body, encoding="utf-8")
    matched = grade(
        task, str(workspace), library=library, sandbox=None, pointer=SubmissionPointer(None, None, matching_output)
    )
    assert matched["score"] > 0.0
    mislabeled = grade(
        task, str(workspace), library=library, sandbox=None, pointer=SubmissionPointer(None, None, "out/any.extension")
    )
    reply = grade(
        task,
        str(workspace),
        library=library,
        sandbox=None,
        pointer=SubmissionPointer(None, None, " ChAt "),
        reply=body,
    )
    assert mislabeled["score"] == reply["score"] == matched["score"]
    oversized = grade(
        task,
        str(workspace),
        library=library,
        sandbox=None,
        pointer=SubmissionPointer(None, None, "reply"),
        reply=body + " " * _MAX_RESULT_BYTES,
    )
    assert oversized["score"] == 0.0
    assert oversized["checks"][0]["checks"] == {"output_within_size_limit": False}


def _markdown_table(values):
    return "| Metric | Value | Unit |\n|---|---|---|\n" + "".join(
        f"| {name} | {entry['value']} | {entry['unit']} |\n" for name, entry in values.items()
    )


@pytest.mark.parametrize(
    ("suffix", "body"),
    [
        (
            "md",
            lambda values: "".join(f"{name}: {entry['value']} {entry['unit']}\n" for name, entry in values.items()),
        ),
        ("txt", _markdown_table),
        ("json", _markdown_table),
        (
            "csv",
            lambda values: "metric,value,unit\n"
            + "".join(f"{name},{entry['value']},{entry['unit']}\n" for name, entry in values.items())
            + "status,done\n",
        ),
    ],
)
def test_strict_report_in_another_format_loses_only_the_format_penalty(task_release, tmp_path, suffix, body):
    task, _, library = task_release
    task = replace(task, family="report", report_file=f"result.{suffix}")
    expected = resolve_expected(build_volume(library, task.visible_case, task.metrics, task.protocol), task.protocol)
    pointer = SubmissionPointer(None, None, "reply")
    reply = body(expected["values"])
    lenient, strict = (
        grade(
            replace(task, strict_report_format=flag),
            str(tmp_path),
            library=library,
            sandbox=None,
            pointer=pointer,
            reply=reply,
        )
        for flag in (False, True)
    )
    assert lenient["score"] > 0.5 and "format_matched" not in lenient["checks"][0]["checks"]
    assert strict["score"] == pytest.approx(lenient["score"] - FORMAT_MISMATCH_PENALTY)
    assert strict["checks"][0]["checks"]["format_matched"] is False


@pytest.mark.parametrize(
    ("template", "score"),
    [
        ("  ```json\n{body}\n```  ", 1.0),
        ("```\n{body}\n```", 1.0),
        # eval-0044 in p22384: one lead-in sentence, the fence, then a derivation table.
        ("Here are the checked measurements:\n```json\n{body}\n```\n| Metric | Value |\n|---|---|\n| TV | 9 |", 1.0),
        ("```json\n{body}\n```\nHere are the results.", 1.0),
        ("```json\n{stale}\n```\nCorrected:\n```json\n{body}\n```", 1.0),
        ("```json\n{body}\n```\nCorrected:\n```json\n{stale}\n```", 0.0),
        ("```json\nmalformed {body}\n```", 0.0),
    ],
)
def test_report_reads_the_last_json_fence_around_prose(task_release, tmp_path, template, score):
    task, _, library = task_release
    task = replace(task, family="report")
    expected = resolve_expected(build_volume(library, task.visible_case, task.metrics, task.protocol), task.protocol)
    body = json.dumps({"values": expected["values"], "evidence": expected["evidence"]}, indent=2)
    reply = template.format(body=body, stale='{"values": {}}')
    pointer = SubmissionPointer(None, None, "reply")
    assert grade(task, str(tmp_path), library=library, sandbox=None, pointer=pointer, reply=reply)["score"] == score

    (tmp_path / "result.json").write_text(reply, encoding="utf-8")
    file = SubmissionPointer(None, None, "result.json")
    assert grade(task, str(tmp_path), library=library, sandbox=None, pointer=file)["score"] == score


@pytest.mark.parametrize(("written", "reply", "score"), [(None, True, 1.0), ("{}", True, 1.0), (None, False, 0.0)])
def test_report_file_without_a_reading_falls_back_to_the_work_reply(task_release, tmp_path, written, reply, score):
    task, _, library = task_release
    task = replace(task, family="report")
    expected = resolve_expected(build_volume(library, task.visible_case, task.metrics, task.protocol), task.protocol)
    if written is not None:
        (tmp_path / "result.json").write_text(written, encoding="utf-8")
    body = json.dumps({"values": expected["values"], "evidence": expected["evidence"]}) if reply else ""
    pointer = SubmissionPointer(None, None, "result.json")
    assert grade(task, str(tmp_path), library=library, sandbox=None, pointer=pointer, reply=body)["score"] == score


@pytest.mark.parametrize(("values", "score"), [({}, 1.0), ({"TV": {"value": 0, "unit": "mm^3"}}, 0.0)])
def test_report_json_fence_still_checks_refusal_measurements(task_release, tmp_path, values, score):
    task, _, library = task_release
    task = replace(task, family="report", visible_case=replace(task.visible_case, roi_mode="empty"))
    pointer = SubmissionPointer(None, None, "reply")
    body = json.dumps({"refusal": "The ROI is empty.", "values": values}, indent=2)
    result = grade(task, str(tmp_path), library=library, sandbox=None, pointer=pointer, reply=f"```json\n{body}\n```")
    assert result["score"] == score
    assert result["checks"][0]["checks"] == {"refusal_message": True, "no_measurements": not values}


def test_legacy_report_does_not_read_measurements_from_a_json_note(task_release, tmp_path):
    task, _, library = task_release
    task = replace(task, family="report", protocol="calibration_v6")
    assert len(task.report_files) > 1
    expected = resolve_expected(build_volume(library, task.visible_case, task.metrics, task.protocol), task.protocol)
    note = " ".join(f"{name}: {value['value']} {value['unit']}" for name, value in expected["values"].items())
    result = grade(
        task,
        str(tmp_path),
        library=library,
        sandbox=None,
        pointer=SubmissionPointer(None, None, "reply"),
        reply=json.dumps({"values": {}, "note": note}),
    )
    assert result["score"] == 0.0


@_REQUIRES_JAIL
@pytest.mark.parametrize(
    ("output", "command_suffix", "score"),
    [
        ("out/metrics.json", "", 1.0),
        (" StAnDaRd OuTpUt ", " && cat out/metrics.json", 1.0),
        ("-", " && cat out/metrics.json", 1.0),
        ("-", " && echo progress && cat out/metrics.json", 1.0),
        ("stdout", " && printf '%s\\n' '```json' && cat out/metrics.json && printf '%s\\n' '```'", 1.0),
        ("out/metrics.json", " && echo not-the-result", 1.0),
        ("Observed values: " + "x" * 300, " && cat out/metrics.json", 1.0),
        ("missing.json", " && cat out/metrics.json", 1.0),
        ("stale.json", " && cat out/metrics.json", 1.0),
        ("scan.json", " && cat out/metrics.json", 1.0),
        ("scan.json/results", " && cat out/metrics.json", 1.0),
        ("out/invalid.json", " && echo bad > out/invalid.json && cat out/metrics.json", 1.0),
        ("out/invalid.json", " && echo bad > out/invalid.json", 0.0),
        ("missing.json", "", 0.0),
    ],
)
def test_pointer_copies_helper_files_into_hidden_cases(task_release, tmp_path, output, command_suffix, score):
    task, _, library = task_release
    workspace = tmp_path / "workspace"
    analysis = workspace / "analysis"
    analysis.mkdir(parents=True)
    (workspace / "stale.json").write_text('{"values": {}}', encoding="utf-8")
    (analysis / "helpers.py").write_text(
        """import json
from pathlib import Path
import numpy as np


def compute_metrics():
    header = json.loads(Path("scan.json").read_text())
    scan = np.load("scan.npy")
    roi = np.load("roi.npy") if Path("roi.npy").exists() else np.ones(scan.shape, dtype=bool)
    spacing = np.array(header["spacing"], dtype=float)
    if header["spacing_order"] == "xyz":
        spacing = spacing[::-1]
    if header["spacing_unit"] == "um":
        spacing = spacing / 1000.0
    voxel_vol = float(np.prod(spacing))
    bone = roi & (scan > header["threshold_hu"])
    roi_voxels = int(roi.sum())
    bone_voxels = int(bone.sum())
    marrow_voxels = int((roi & ~bone).sum())
    tv = roi_voxels * voxel_vol
    bv = bone_voxels * voxel_vol
    bv_tv = 100.0 * bone_voxels / roi_voxels
    return {
        "values": {
            "TV": {"value": tv, "unit": "mm^3"},
            "BV": {"value": bv, "unit": "mm^3"},
            "BV/TV": {"value": bv_tv, "unit": "%"},
        },
        "evidence": {
            "spacing_zyx_mm": spacing.tolist(),
            "roi_voxels": roi_voxels,
            "bone_voxels": bone_voxels,
            "marrow_voxels": marrow_voxels,
        },
    }
""",
        encoding="utf-8",
    )
    (analysis / "measure.py").write_text(
        """import json
from pathlib import Path
from helpers import compute_metrics

Path("out").mkdir(exist_ok=True)
Path("out/metrics.json").write_text(json.dumps(compute_metrics()))
""",
        encoding="utf-8",
    )
    sandbox = BubblewrapSandbox()
    try:
        pointer = replace(_POINTER, output=output, command=_POINTER.command + command_suffix)
        result = grade(task, str(workspace), library=library, sandbox=sandbox, pointer=pointer)
        assert result["score"] == score
    finally:
        sandbox.close()


@_REQUIRES_JAIL
def test_work_phase_truncation_scores_zero_not_invalid(task_release):
    task, tasks_path, _ = task_release
    env = MorphometryEnvironment(str(tasks_path), pointer_mode=True, max_turns=1)
    try:
        ids, _ = env.reset(["unused"], [{"id": task.id}])
        call = {"id": "c1", "function": {"name": "bash", "arguments": json.dumps({"command": "true"})}}
        (step,) = env.step(ids, [""], [{"tool_calls": [call]}])
        assert step.done and step.truncated
        assert step.trajectory.total_reward == 0.0
        assert not step.trajectory.episode_invalid
        assert "pointer_status" not in step.info
    finally:
        env.close()


@_REQUIRES_JAIL
@pytest.mark.parametrize(
    ("output", "command", "refusal_score"),
    [
        ("file", None, 1.0),
        ("stdout", "python measure.py && cat result.json", 1.0),
        ("missing.json", "python measure.py && cat result.json", 1.0),
        ("missing.json", "if python measure.py; then cat result.json; else echo TV,0,mm^3; fi", 0.0),
    ],
)
def test_pointer_reference_measures_valid_case_and_refuses_empty_roi(task_release, output, command, refusal_score):
    task, _, library = task_release
    valid, refusal = task.hidden_cases
    task = replace(task, family="refuse", hidden_cases=(valid, replace(refusal, roi_mode="empty")))
    sandbox = BubblewrapSandbox()
    try:
        if output == "file":
            result = _verify_pointer(task, sandbox, library, version=0)
            assert result["pointer_score"] == 1.0
        else:
            with sandbox.open_session() as session:
                session.write_file("measure.py", REFERENCES["procedural"])
                pointer = SubmissionPointer("measure.py", command, output)
                result = grade(task, session.workdir, library=library, sandbox=sandbox, pointer=pointer)
            assert result["score"] == (1 + refusal_score) / 2
        measured, refused = result["checks"]
        assert measured["checks"]["any_measurement_correct"]
        assert refused["checks"] == {"refusal_message": True, "no_measurements": bool(refusal_score)}
        assert refused["score"] == refusal_score
    finally:
        sandbox.close()


@_REQUIRES_JAIL
@pytest.mark.parametrize(("output", "redirect"), [("stdout", ""), ("reported", " > reported")])
def test_pointer_reruns_fixed_visible_result_on_different_hidden_inputs(task_release, tmp_path, output, redirect):
    task, _, library = task_release
    visible = resolve_expected(build_volume(library, task.visible_case, task.metrics, task.protocol), task.protocol)
    hidden = replace(task.hidden_cases[0], roi_mode="mixed")
    shape = (24, 26, 28)
    mask = np.indices(shape)[2] % 5 >= 4
    np.savez_compressed(
        library / f"{hidden.source_specimen}-{hidden.crop_index}.npz",
        mask=mask,
        grey=1500 * mask,
        affine=np.array([1, 625]),
        spacing_zyx_mm=np.array([0.02] * 3),
    )
    volume = build_volume(library, hidden, task.metrics, task.protocol)
    assert resolve_expected(volume, task.protocol)["values"] != visible["values"]
    task = replace(task, hidden_cases=(hidden,))
    constant = json.dumps({"values": visible["values"], "evidence": visible["evidence"]})
    (tmp_path / "measure.py").write_text(f"print({constant!r})", encoding="utf-8")
    pointer = SubmissionPointer("measure.py", "python measure.py" + redirect, output)
    sandbox = BubblewrapSandbox()
    try:
        result = grade(task, str(tmp_path), library=library, sandbox=sandbox, pointer=pointer)
        checks = result["checks"][0]["checks"]
        assert checks["result_json"]
        assert not checks["any_measurement_correct"]
        assert result["score"] == 0.0
    finally:
        sandbox.close()


@_REQUIRES_JAIL
@pytest.mark.parametrize(
    ("refuse", "body", "score"),
    [
        (False, None, 1.0),
        (True, "The ROI is empty.", 1.0),
        (True, "The ROI is empty. TV: 0 ROI voxels.", 1.0),
        (True, "This is not an empty ROI.", 0.0),
    ],
)
def test_report_pointer_reads_only_work_reply_before_retry(task_release, refuse, body, score):
    task, tasks_path, library = task_release
    task = (
        replace(
            task,
            family="report",
            report_file="result.txt",
            strict_report_format=True,
            visible_case=replace(task.visible_case, roi_mode="empty"),
        )
        if refuse
        else replace(task, family="report")
    )
    tasks_path.write_text(json.dumps(asdict(task)) + "\n", encoding="utf-8")
    if body is None:
        expected = resolve_expected(
            build_volume(library, task.visible_case, task.metrics, task.protocol), task.protocol
        )
        body = json.dumps({"values": expected["values"], "evidence": expected["evidence"]})
    env = MorphometryEnvironment(str(tasks_path), pointer_mode=True)
    try:
        ids, _ = env.reset(["unused"], [{"id": task.id}])
        (step,) = env.step(ids, [body])
        assert not step.done
        (step,) = env.step(ids, ["The ROI is empty."])
        assert not step.done
        (step,) = env.step(ids, ['{"output": " Reply "}'])
        assert step.done and step.info["pointer_status"] == "retried_ok"
        assert step.trajectory.total_reward == score
    finally:
        env.close()


@_REQUIRES_JAIL
def test_report_text_pasted_as_the_output_asks_again_and_judges_read_the_work_reply(task_release):
    task, tasks_path, library = task_release
    task = replace(task, family="report")
    tasks_path.write_text(json.dumps(asdict(task)) + "\n", encoding="utf-8")
    expected = resolve_expected(build_volume(library, task.visible_case, task.metrics, task.protocol), task.protocol)
    work = json.dumps({"values": expected["values"], "evidence": expected["evidence"]})
    env = MorphometryEnvironment(str(tasks_path), pointer_mode=True)
    try:
        ids, _ = env.reset(["unused"], [{"id": task.id}])
        env.step(ids, [work])
        pasted = "\n".join(f"{name}: {entry['value']}" for name, entry in expected["values"].items())
        (step,) = env.step(ids, [json.dumps({"output": pasted})])
        assert not step.done and step.info["submit_attempts"] == 1
        (step,) = env.step(ids, ['{"output": "reply"}'])
        assert step.done and step.info["pointer_status"] == "retried_ok"
        assert step.trajectory.total_reward == 1.0

        sample = env._scoring_sample(step.trajectory)
        assert sample.final_answer == work
        assert sample.completion[-1] == {"role": "assistant", "content": work}
    finally:
        env.close()


@pytest.fixture
def stephens_release(tmp_path):
    """A v7 bone task over two Stephens scans whose manifest lives only in ``crops/``."""
    base = next(build_candidates("train", 0))
    specimens = [
        BoneSpecimen(
            f"stephens-{i}",
            f"stephens:{i}",
            "stephens",
            "mouse",
            "femur",
            "ovariectomy model",
            group,
            None,
            "Study author",
            "Femur scan",
            "CC0-1.0",
            "10.0000/fixture",
        )
        for i, group in enumerate(("OVX", "sham"))
    ]
    library = tmp_path / LIBRARY_DIR
    library.mkdir()
    (library / BONE_MANIFEST).write_text(
        "".join(json.dumps(asdict(specimen)) + "\n" for specimen in specimens), encoding="utf-8"
    )
    cases = [
        BoneCase(
            **{
                **asdict(original),
                "source_specimen": specimen.scan_id,
                "animal_id": specimen.animal_id,
                "roi_mode": "mixed",
            }
        )
        for original, specimen in zip((base.visible_case, base.hidden_cases[0]), specimens, strict=True)
    ]
    mask = np.indices((64, 64, 64))[2] % 5 >= 2
    for case in cases:
        np.savez_compressed(
            library / f"{case.source_specimen}-{case.crop_index}.npz",
            mask=mask,
            grey=1500 * mask,
            affine=[1, 625],
            spacing_zyx_mm=[0.01] * 3,
        )
    task = build_flexible_task(
        replace(
            base,
            id=f"{BONE_PREFIX}-train-0001",
            visible_case=cases[0],
            hidden_cases=(cases[1],),
            source_specimen=specimens[0].scan_id,
            source_licence=specimens[0].licence,
            source_doi=specimens[0].doi,
        ),
        0,
        "train",
    )
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps(asdict(task)) + "\n", encoding="utf-8")
    (task,) = load_tasks(path)
    return task, path, library, specimens


def test_a_subset_loads_against_an_explicit_crop_library(stephens_release, tmp_path):
    task, path, library, _ = stephens_release
    subset = tmp_path / "subset" / "train.jsonl"
    subset.parent.mkdir()
    subset.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="Unknown manifest specimen"):
        MorphometryTasks(str(subset), pointer_mode=True)
    assert MorphometryTasks(str(subset), str(library), pointer_mode=True).task_ids == {task.id}


@_REQUIRES_JAIL
def test_pointer_hidden_scan_gets_its_own_source_metadata(stephens_release):
    task, _, library, specimens = stephens_release
    metadata_path = task.layout.inputs["scan.json"]
    visible = read_case_inputs(library, task.visible_case, task.metrics, task.protocol)
    sandbox = BubblewrapSandbox()
    try:
        with sandbox.open_session() as session:
            prepare_workspace(session, visible, task.workspace_files, layout=task.layout)
            assert json.loads(session.read_file(metadata_path))["specimen"]["group"] == "OVX"
            forbidden = (
                "scan_id",
                "animal_id",
                *(value for item in specimens for value in (item.scan_id, item.animal_id, item.doi)),
            )
            for name in (*task.workspace_files, *task.layout.inputs.values()):
                body = (Path(session.workdir) / name).read_bytes() if (Path(session.workdir) / name).is_file() else b""
                assert not any(value.encode() in body for value in forbidden)
            check = f"import json; assert json.load(open({metadata_path!r}))['specimen']['group'] == 'sham'"
            pointer = SubmissionPointer(
                "analysis.py", f"python -c {shlex.quote(check)} && python analysis.py", task.report_file
            )
            session.write_file(pointer.script, build_reference(task))
            assert grade(task, session.workdir, library=library, sandbox=sandbox, pointer=pointer)["score"] == 1.0
    finally:
        sandbox.close()


@pytest.mark.parametrize(
    ("raw_output", "expected_paths", "expected_stdout"),
    [
        ("region.npy, compute_metrics_preview.json", ("region.npy", "compute_metrics_preview.json"), False),
        ("region.npy and compute_metrics.json", ("region.npy", "compute_metrics.json"), False),
        ("result_table.md, result.json", ("result_table.md", "result.json"), False),
        (
            "result/comparison.md (Markdown table), result/metrics.json",
            ("result/comparison.md", "result/metrics.json"),
            False,
        ),
        ("manders_report.json (and stdout)", ("manders_report.json",), True),
        (["region.npy", "compute_metrics_preview.json"], ("region.npy", "compute_metrics_preview.json"), False),
    ],
)
def test_multi_file_script_output_pointer_parsing(raw_output, expected_paths, expected_stdout):
    reply = json.dumps({"script": "analysis/measure.py", "command": "python3 analysis/measure.py", "output": raw_output})
    pointer = parse_pointer(reply, "write")
    assert pointer is not None
    assert pointer.script_output_paths() == expected_paths
    assert pointer.names_stdout() is expected_stdout
    round_trip = SubmissionPointer(**pointer.to_dict())
    assert round_trip == pointer


def test_multi_file_pointer_rejects_unsafe_paths():
    assert parse_pointer(json.dumps({**_POINTER.to_dict(), "output": ["ok.json", "../etc/passwd"]}), "write") is None
    assert parse_pointer(json.dumps({"output": "../outside.json, result.json"}), "report") is None
    unsafe_str = SubmissionPointer("analysis/measure.py", "python3 analysis/measure.py", "../outside.json, result.json")
    assert unsafe_str.script_output_paths() == ()


def test_multi_file_report_skips_npy_and_detects_conflicts(task_release, tmp_path):
    task, _, library = task_release
    task = replace(task, family="report", report_file="result.md", strict_report_format=True)
    expected = resolve_expected(build_volume(library, task.visible_case, task.metrics, task.protocol), task.protocol)
    md_lines = ["| Metric | Value | Unit |", "|---|---|---|"] + [
        f"| {name} | {val['value']:.6f} | {val['unit']} |" for name, val in expected["values"].items()
    ]
    md_body = "\n".join(md_lines) + "\n"
    json_body = json.dumps({"values": expected["values"], "evidence": expected["evidence"]})

    # Binary .npy artifact alongside valid JSON report is skipped rather than blocking the report.
    np.save(tmp_path / "region.npy", np.ones((4, 4), dtype=bool))
    (tmp_path / "result.json").write_text(json_body, encoding="utf-8")
    (tmp_path / "result_table.md").write_text(md_body, encoding="utf-8")
    p_agree = SubmissionPointer(None, None, "region.npy, result_table.md, result.json")
    agreed = grade(task, str(tmp_path), library=library, sandbox=None, pointer=p_agree)
    assert agreed["score"] == 1.0
    assert agreed["checks"][0]["checks"]["format_matched"] is True

    # Two report files that disagree on a metric must trigger conflict detection and fail that metric.
    bad_values = {k: dict(v) for k, v in expected["values"].items()}
    bad_values["TV"]["value"] = bad_values["TV"]["value"] * 3.0 + 1.0
    (tmp_path / "result.json").write_text(
        json.dumps({"values": bad_values, "evidence": expected["evidence"]}), encoding="utf-8"
    )
    conflicted = grade(task, str(tmp_path), library=library, sandbox=None, pointer=p_agree)
    assert conflicted["checks"][0]["checks"]["value:TV"] is False
    assert conflicted["score"] < 1.0


def test_embedded_json_after_diagnostic_line_scores_and_rejects_conflicts(task_release, tmp_path):
    task, _, library = task_release
    task = replace(task, family="report", report_file="result.json", strict_report_format=False)
    expected = resolve_expected(build_volume(library, task.visible_case, task.metrics, task.protocol), task.protocol)
    good_json = json.dumps({"values": expected["values"], "evidence": expected["evidence"]}, indent=2)
    pointer = SubmissionPointer(None, None, "reply")

    # Single diagnostic line + bare JSON (F2: 1313 Ep 2 pattern).
    diag_reply = f"Pearson r (pre-cutoff): 0.525801\n{good_json}\n"
    assert grade(task, str(tmp_path), library=library, sandbox=None, pointer=pointer, reply=diag_reply)["score"] == 1.0

    # Non-measurement config JSON printed before the measurement JSON still resolves unambiguously.
    with_config = f'{{"values": [3]}}\n{{"bleed_gfp_into_dna": 0.1}}\n{good_json}\n'
    assert grade(task, str(tmp_path), library=library, sandbox=None, pointer=pointer, reply=with_config)["score"] == 1.0

    # Conflicting measurement JSON objects on stdout must fail the conflicting metric rather than picking one.
    bad_values = {k: dict(v) for k, v in expected["values"].items()}
    bad_values["TV"]["value"] = bad_values["TV"]["value"] * 3.0 + 1.0
    bad_json = json.dumps({"values": bad_values, "evidence": expected["evidence"]})
    conflict_reply = f"{good_json}\n{bad_json}\n"
    res = grade(task, str(tmp_path), library=library, sandbox=None, pointer=pointer, reply=conflict_reply)
    assert res["checks"][0]["checks"]["value:TV"] is False
    assert res["score"] < 1.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
