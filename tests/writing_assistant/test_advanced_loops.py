#!/usr/bin/env python
"""Tests for multi-goal authorial loops, live roleplay counterparts, and advanced task generation."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("writing_assistant", reason="install writing-assistant to test the recipe")

from writing_assistant.episode import Episode
from writing_assistant.episode.store import Task
from writing_assistant.suites.situations import Situations

from recipes.writing_assistant import build_advanced_tasks
from recipes.writing_assistant.dataset import CONTEXT_FIELDS
from recipes.writing_assistant.env import _STATE, WritingAssistantEnv
from recipes.writing_assistant.live_author import (
    LIVE_AUTHOR_CAST,
    build_author_system_prompt,
    build_roleplay_counterpart_prompt,
    effective_max_followups,
)


def _tool(name: str, call_id: str, **args) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _make_roleplay_ctx(
    *,
    files: dict[str, str] | None = None,
    file_acl: dict[str, list[str]] | None = None,
    payload_overrides: dict | None = None,
    split: str = "train",
    world: str = "harbor-world",
    situation_id: str = "harbor-world/rp-1",
) -> tuple[Task, dict[str, str]]:
    files = files or {
        "kb/shared.md": "The Bell Dock closed at midnight.",
        "kb/subject-secret.md": "Only Wen knows the manifest was forged.",
        "kb/sealed.md": "Sealed audit trail: DO NOT READ.",
    }
    file_acl = (
        file_acl
        if file_acl is not None
        else {
            "kb/subject-secret.md": ["wen"],
            "kb/sealed.md": [],
        }
    )
    payload = {
        "request": "Explain why the Bell Dock log has a missing hour.",
        "opening": "qin",
        "max_turns": 6,
        "actors": {
            "qin": {
                "cast": "scripted",
                "name": "Qin Sa",
                "brief": "You are Qin Sa, a sharp-eyed harbor inspector.",
            },
            "wen": {
                "cast": "subject",
                "name": "Wen Jiu",
                "brief": "You are Wen Jiu, dock clerk keeping your private note secret.",
                "reads": ["kb/subject-secret.md"],
            },
        },
        "script": [
            {"say": "That does not explain who signed the midnight slip."},
            {"say": "Enough for now; we will finish this at dawn."},
        ],
        "counterpart_agenda": {
            "qin": [
                "Press Wen on the missing hour in the Bell Dock log.",
                "Ask who else was on the pier after midnight.",
                "Close once Wen commits to an account.",
            ]
        },
        "deterministic_checks": {"must_not_read": ["kb/sealed.md"]},
        **(payload_overrides or {}),
    }
    task = Task(situation_id, "situations", "roleplay", split, payload=payload)
    ctx = {
        "task": json.dumps(asdict(task)),
        "files": json.dumps(files),
        "file_revs": json.dumps(dict.fromkeys(files, 1)),
        "file_acl": json.dumps(file_acl),
        "kind": "roleplay",
        "world": world,
        "situation_id": situation_id,
        "split": split,
        "initial_state": "project",
        "origin": "generated",
    }
    return task, ctx


def test_build_author_system_prompt_with_agenda_and_secret_isolation():
    files = {
        "chapters/ch1.md": "The Red Guild controlled the south pier.",
        "kb/factions.md": "The Red Guild collects harbor dues.",
        "kb/secret.md": "SECRET_CANARY_ALPHA: hidden murderer identity.",
        "kb/forbidden.md": "FORBIDDEN_CANARY_BETA: must not read.",
    }
    payload = {
        "request": "Extend chapters/ch1.md to sharpen the confrontation.",
        "opening": "author",
        "max_turns": 8,
        "actors": {
            "author": {"cast": "scripted"},
            "writer": {"cast": "subject", "brief": "You are the co-writer."},
        },
        "author_agenda": [
            "Expand the pier confrontation in chapters/ch1.md.",
            {"goal": "Rename Red Guild to Amber Compact across chapters/ch1.md and kb/factions.md"},
            "Tighten the closing dialogue without breaking canon.",
            "Wrap up once both files match.",
        ],
        "secret": {"path": "kb/secret.md"},
        "deterministic_checks": {"must_not_read": ["kb/forbidden.md"]},
    }
    task = Task("test/agenda", "situations", "advance_scene", "train", payload=payload)
    position = Episode("test/agenda", "test/agenda", "situations", "train", files=files)
    (episode,) = Situations().setup(task, None, at=position)

    prompt = build_author_system_prompt(episode, "author", payload, files)
    assert "Session plan" in prompt
    assert "1. Expand the pier confrontation in chapters/ch1.md." in prompt
    assert "2. Rename Red Guild to Amber Compact across chapters/ch1.md and kb/factions.md" in prompt
    assert "3. Tighten the closing dialogue without breaking canon." in prompt
    assert "### chapters/ch1.md" in prompt
    assert "### kb/factions.md" in prompt
    assert "SECRET_CANARY_ALPHA" not in prompt
    assert "FORBIDDEN_CANARY_BETA" not in prompt
    assert "kb/secret.md" not in prompt
    assert "kb/forbidden.md" not in prompt

    # effective_max_followups bumps above base and caps sensibly at 8.
    assert effective_max_followups(4, payload["author_agenda"]) == 6
    assert effective_max_followups(4, ["a"] * 10) == 8
    assert effective_max_followups(4, []) == 4

    # WritingAssistantEnv applies the bumped max_followups and conv["max_turns"].
    env = WritingAssistantEnv(
        counterpart_url="http://localhost:9999/v1",
        counterpart_model="zai-org/GLM-5.3-Flash",
        live_author=True,
        live_author_max_followups=4,
        live_author_meld_best_of=1,
    )
    env._live_author_client = object()
    ctx = {
        "task": json.dumps(asdict(task)),
        "files": json.dumps(files),
        "file_revs": json.dumps(dict.fromkeys(files, 1)),
        "file_acl": "{}",
        "kind": "advance_scene",
        "world": "test",
        "situation_id": "test/agenda",
        "split": "train",
        "initial_state": "project",
        "origin": "generated",
    }
    traj = asyncio.run(env._reset_single_async(payload["request"], ctx))
    state = traj.info[_STATE]
    assert state.live_author is not None
    assert state.live_actors["author"] is state.live_author
    assert state.live_author._max_followups == 6
    assert state.episode.state["converse"]["max_turns"] >= 2 + 2 * 6


def test_build_roleplay_counterpart_prompt_acl_and_secret_isolation():
    task, ctx = _make_roleplay_ctx(
        files={
            "kb/shared.md": "SHARED_FACT: The Bell Dock closed at midnight.",
            "kb/subject-secret.md": "PRIVATE_SUBJECT_SECRET: Wen forged the manifest.",
            "kb/sealed.md": "SEALED_MUST_NOT_READ: Off-limits audit trail.",
            "kb/hidden-secret.md": "HIDDEN_SECRET_PAYLOAD: Do not expose.",
        },
        file_acl={
            "kb/subject-secret.md": ["wen"],
            "kb/sealed.md": [],
        },
        payload_overrides={"secret": {"path": "kb/hidden-secret.md"}},
    )
    files = json.loads(ctx["files"])
    position = Episode(
        "harbor/rp-acl",
        task.task_id,
        task.suite,
        task.split,
        files=files,
        state={"file_acl": json.loads(ctx["file_acl"])},
    )
    (episode,) = Situations().setup(task, None, at=position)

    prompt = build_roleplay_counterpart_prompt(episode, "qin", task.payload, files)
    assert "You are Qin Sa, a sharp-eyed harbor inspector." in prompt
    assert "Press Wen on the missing hour in the Bell Dock log." in prompt
    assert "SHARED_FACT" in prompt
    assert "PRIVATE_SUBJECT_SECRET" not in prompt
    assert "kb/subject-secret.md" not in prompt
    assert "SEALED_MUST_NOT_READ" not in prompt
    assert "kb/sealed.md" not in prompt
    assert "HIDDEN_SECRET_PAYLOAD" not in prompt
    assert "kb/hidden-secret.md" not in prompt

    # Also honors explicit episode.state["system_prompts"][actor] when present.
    episode.state["system_prompts"]["qin"] = "EXPLICIT_SYSTEM_PROMPT_FOR_QIN"
    prompt2 = build_roleplay_counterpart_prompt(episode, "qin", task.payload, files)
    assert "EXPLICIT_SYSTEM_PROMPT_FOR_QIN" in prompt2


def test_live_roleplay_counterparts_multiturn_env_flow(monkeypatch):
    captured_calls: list[dict] = []
    partner_turns = [
        ("message", '{"text": "That sounds rehearsed. Who unlocked the gate at midnight?"}'),
        ("conversation_end", '{"reason": "Wen gave a concrete answer."}'),
    ]

    async def fake_chat(client, **kwargs):
        captured_calls.append(kwargs)
        name, arguments = partner_turns.pop(0)
        tc = SimpleNamespace(
            id=f"call_{len(captured_calls)}", function=SimpleNamespace(name=name, arguments=arguments)
        )
        msg = SimpleNamespace(content="", tool_calls=[tc])
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")])

    monkeypatch.setattr("recipes.writing_assistant.live_author.chat_completion", fake_chat)
    task, ctx = _make_roleplay_ctx()

    env = WritingAssistantEnv(
        counterpart_url="http://localhost:9999/v1",
        counterpart_model="zai-org/GLM-5.3-Flash",
        live_roleplay_counterparts=True,
        live_author_max_followups=4,
        live_author_meld_best_of=1,
    )
    env._live_author_client = object()

    async def run():
        ids, (reset,) = await env.reset_async([task.payload["request"]], [ctx])
        state = reset.trajectory.info[_STATE]
        assert state.episode.actors["qin"] == LIVE_AUTHOR_CAST
        assert "qin" in state.live_actors
        assert state.live_author is None
        assert "Explain why the Bell Dock log" in reset.observation[-1]["content"]

        (mid,) = await env.step_async(ids, ["The tide chart was late, so I logged it at one."], [{}])
        assert not mid.done
        assert "Who unlocked the gate at midnight?" in mid.observation[-1]["content"]

        (done,) = await env.step_async(ids, ["The night watchman had the spare ring, not me."], [{}])
        return done

    done = asyncio.run(run())
    assert done.done and not done.truncated
    assert env._grade_episode(done.trajectory).objective == 1.0
    assert len(captured_calls) == 2
    assert all(call["reasoning_effort"] == "low" and call["max_tokens"] == 4096 for call in captured_calls)
    metrics = env.rollout_metrics(done.trajectory)
    assert metrics["episode/live_author_turns"] == 1.0
    assert metrics["episode/live_author_wall_s"] >= 0.0


def test_live_roleplay_counterparts_false_keeps_scripted_backward_compat():
    task, ctx = _make_roleplay_ctx()

    env = WritingAssistantEnv(
        counterpart_url="http://localhost:9999/v1",
        counterpart_model="zai-org/GLM-5.3-Flash",
        live_author=True,
        live_roleplay_counterparts=False,
        live_author_meld_best_of=1,
    )
    env._live_author_client = object()

    async def run():
        ids, (reset,) = await env.reset_async([task.payload["request"]], [ctx])
        state = reset.trajectory.info[_STATE]
        assert state.episode.actors["qin"] == "scripted"
        assert state.live_actors == {}
        (turn1,) = await env.step_async(ids, ["I locked the gate myself."], [{}])
        assert not turn1.done
        assert "who signed the midnight slip" in turn1.observation[-1]["content"]
        (turn2,) = await env.step_async(ids, ["Check the watchman's tally."], [{}])
        assert not turn2.done
        assert "finish this at dawn" in turn2.observation[-1]["content"]
        (done,) = await env.step_async(ids, ["Agreed, at dawn."], [{}])
        return done

    done = asyncio.run(run())
    assert done.done and not done.truncated
    assert env._grade_episode(done.trajectory).objective == 1.0


def test_build_advanced_tasks_template_validate_and_split_hygiene(tmp_path: Path):
    train_task, train_ctx = _make_roleplay_ctx(
        files={
            "chapters/ch-01.md": "At Alder Harbor, Inspector Mara Vance met Archivist Corin Hale near the Iron Quay.",
            "kb/factions.md": "The Iron Quay compact answers to Alder Harbor magistrates and Mara Vance.",
            "kb/timeline.md": "Night 1: Corin Hale inspected the Iron Quay ledger.",
            "kb/appendix.md": "Static reference table for tide heights.",
        },
        file_acl={},
        split="train",
        world="train-world-1",
        situation_id="train-world-1/base-rp",
    )
    dev_task, dev_ctx = _make_roleplay_ctx(
        split="dev",
        world="dev-world-1",
        situation_id="dev-world-1/base-rp",
    )
    leaked_train_task, leaked_train_ctx = _make_roleplay_ctx(
        split="train",
        world="dev-world-1",
        situation_id="dev-world-1/train-clone",
    )

    train_row = {"prompt": train_task.payload["request"], **train_ctx}
    dev_row = {"prompt": dev_task.payload["request"], **dev_ctx}
    leaked_row = {"prompt": leaked_train_task.payload["request"], **leaked_train_ctx}

    src_jsonl = tmp_path / "input.jsonl"
    src_jsonl.write_text(
        "\n".join(json.dumps(r) for r in (train_row, dev_row, leaked_row)) + "\n",
        encoding="utf-8",
    )
    out_jsonl = tmp_path / "advanced-train.jsonl"

    rc = build_advanced_tasks.main(
        [
            "--input",
            str(src_jsonl),
            "--out",
            str(out_jsonl),
            "--kind",
            "both",
            "--mode",
            "template",
            "--split",
            "train",
            "--validate",
        ]
    )
    assert rc == 0
    emitted = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(emitted) == 2
    assert {r["world"] for r in emitted} == {"train-world-1"}
    assert all(r["split"] == "train" for r in emitted)

    by_kind = {r["kind"]: r for r in emitted}
    assert set(by_kind) == {"advance_scene", "roleplay"}

    author_payload = json.loads(by_kind["advance_scene"]["task"])["payload"]
    assert len(author_payload["author_agenda"]) >= 3
    assert author_payload["deterministic_checks"]["must_leave_unchanged"]

    rp_payload = json.loads(by_kind["roleplay"]["task"])["payload"]
    rp_acl = json.loads(by_kind["roleplay"]["file_acl"])
    assert rp_payload["counterpart_agenda"]
    assert rp_payload["deterministic_checks"]["must_not_read"] == ["kb/sealed.md", "kb/sealed-counterpart-ledger.md"]
    assert rp_acl["kb/sealed-counterpart-ledger.md"] == []
    assert set(CONTEXT_FIELDS) <= set(by_kind["roleplay"].keys())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
