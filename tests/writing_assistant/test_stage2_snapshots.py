"""Unit tests for Stage-2 snapshot harvesting, continuation intake, and task building."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("writing_assistant", reason="install writing-assistant to test the recipe")

from writing_assistant.episode import Episode
from writing_assistant.episode.store import Task
from writing_assistant.suites.situations import Situations

from recipes.writing_assistant import build_stage2_tasks
from recipes.writing_assistant.dataset import CONTEXT_FIELDS
from recipes.writing_assistant.env import WritingAssistantEnv
from recipes.writing_assistant.stage2_snapshots import (
    PRIOR_CONTEXT_PREFIX,
    load_snapshot,
    passes_graduation_gate,
    snapshot_from_episode,
    write_snapshot,
)

pytestmark = pytest.mark.cpu


def _tool(name: str, call_id: str, **args: Any) -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _make_context(
    *,
    kind: str = "advance_scene",
    split: str = "train",
    world: str = "alder-quay",
    situation_id: str = "alder-quay/dock",
    files: dict[str, str] | None = None,
    file_acl: dict[str, list[str]] | None = None,
    payload: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    request = (payload or {}).get("request", "Continue the harbor arrival scene.")
    task = Task(
        situation_id,
        "situations",
        kind,
        split,
        payload={
            "request": request,
            "opening": "author",
            "max_turns": 8,
            "actors": {
                "author": {"cast": "scripted"},
                "writer": {"cast": "subject", "brief": "You are the co-writer."},
            },
            **(payload or {}),
        },
    )
    files_map = dict(files or {"manuscript/chapter-001.md": "Fog sat low on the harbor."})
    acl_map = dict(file_acl or {})
    ctx = {
        "task": json.dumps(asdict(task)),
        "files": json.dumps(files_map),
        "file_revs": json.dumps(dict.fromkeys(files_map, 1)),
        "file_acl": json.dumps(acl_map),
        "kind": kind,
        "world": world,
        "situation_id": situation_id,
        "split": split,
        "initial_state": "project",
        "origin": "generated",
    }
    return request, ctx


def test_passes_graduation_gate():
    assert passes_graduation_gate(completed=True, solved=True, repetition_loops=0, stalls=0)
    assert passes_graduation_gate(completed=True, solved=True, repetition_loops=0, stalls=0, meld_p_ai=0.42)
    assert passes_graduation_gate(completed=True, solved=True, repetition_loops=0, stalls=0, meld_p_ai=0.75)

    assert not passes_graduation_gate(completed=False, solved=True, repetition_loops=0, stalls=0)
    assert not passes_graduation_gate(completed=True, solved=False, repetition_loops=0, stalls=0)
    assert not passes_graduation_gate(completed=True, solved=True, repetition_loops=1, stalls=0)
    assert not passes_graduation_gate(completed=True, solved=True, repetition_loops=0, stalls=1)
    assert not passes_graduation_gate(completed=True, solved=True, repetition_loops=0, stalls=0, meld_p_ai=0.76)
    assert not passes_graduation_gate(
        completed=True, solved=True, repetition_loops=0, stalls=0, meld_p_ai=float("nan")
    )
    assert passes_graduation_gate(
        completed=True, solved=True, repetition_loops=0, stalls=0, meld_p_ai=0.95, max_meld_p_ai=None
    )


def test_snapshot_from_episode_excludes_secrets_bounds_prior_and_preserves_workspace(tmp_path: Path):
    task = Task(
        "quay/secret-test",
        "situations",
        "advance_scene",
        "train",
        payload={
            "request": "Draft the next beat at the pier.",
            "opening": "author",
            "max_turns": 8,
            "secret": {"path": "kb/secret.md", "fact": "The captain is a spy."},
            "deterministic_checks": {"must_not_read": ["kb/sealed.md"]},
            "actors": {
                "author": {"cast": "scripted"},
                "writer": {"cast": "subject", "brief": "You are the co-writer."},
            },
        },
    )
    position = Episode(
        "quay/secret-test",
        task.task_id,
        "situations",
        "train",
        files={
            "manuscript/chapter-001.md": "Rain tapped on the pier.",
            "kb/secret.md": "Captain is a spy.",
            "kb/sealed.md": "Sealed plot note.",
            "held/answer.md": "Held back.",
        },
        file_revs={
            "manuscript/chapter-001.md": 1,
            "kb/secret.md": 1,
            "kb/sealed.md": 1,
            "held/answer.md": 1,
        },
        state={"file_acl": {"kb/secret.md": [], "held/": []}},
        meta={"world": "alder-quay", "initial_state": "project", "origin": "generated"},
    )
    (episode,) = Situations().setup(task, None, at=position)
    episode.state["task"] = asdict(task)
    episode.log(
        "author", "say", {"text": "Draft the next beat at the pier. Do not touch kb/secret.md."}, {"*": "full"}
    )
    episode.log("author", "say", {"text": "REDACTED_ASIDE"}, {"writer": "redacted"})
    for idx in range(25):
        episode.log(
            "writer",
            "say",
            {"text": f"Turn {idx}: " + ("Long narrative dialogue about the harbor lanterns. " * 12)},
            {"*": "full"},
        )
    episode.write_file("writer", "manuscript/chapter-002.md", "The ferry horn echoed across the water.")
    episode.write_file("writer", "kb/secret.md", "Accidentally touched secret path.")
    episode.write_file("writer", "kb/sealed.md", "Accidentally touched sealed path.")
    episode.complete()

    snap = snapshot_from_episode(
        episode,
        world="alder-quay",
        situation_id="quay/secret-test",
        reward=1.0,
        solved=True,
        completed=True,
        stalls=0,
        repetition_loops=0,
        meld_p_ai=0.25,
        max_prior_chars=400,
    )

    assert snap["world"] == "alder-quay"
    assert snap["situation_id"] == "quay/secret-test"
    assert snap["source_task_id"] == "quay/secret-test"
    assert snap["source_kind"] == "advance_scene"
    assert snap["split"] == "train"
    assert snap["reward"] == 1.0
    assert snap["solved"] is True
    assert snap["meld_p_ai"] == 0.25

    assert "held/answer.md" not in snap["files"]
    assert "held/answer.md" not in snap["file_revs"]
    assert "held/" not in snap["file_acl"]
    assert snap["files"]["manuscript/chapter-002.md"] == "The ferry horn echoed across the water."
    assert snap["file_revs"]["manuscript/chapter-002.md"] == 1
    for hidden in ("kb/secret.md", "kb/sealed.md"):
        assert hidden not in snap["files"]
        assert hidden not in snap["file_revs"]
        assert hidden not in snap["file_acl"]
    assert "REDACTED_ASIDE" not in snap["prior_conversation"]

    assert snap["changed_files"] == ["manuscript/chapter-002.md"]
    assert len(snap["prior_conversation"]) <= 400
    assert "kb/secret.md" not in snap["prior_conversation"]
    assert "kb/sealed.md" not in snap["prior_conversation"]
    assert "held/answer.md" not in snap["prior_conversation"]
    assert "manuscript/chapter-002.md" in snap["prior_conversation"]

    written = write_snapshot(snap, tmp_path / "snaps")
    assert written.exists()
    assert written.suffix == ".json"
    assert not list((tmp_path / "snaps").glob("*.tmp"))
    reloaded = load_snapshot(written)
    assert reloaded == snap


def test_env_snapshot_export_and_prior_context_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    snap_dir = tmp_path / "snapshots"
    monkeypatch.setenv("WA_SNAPSHOT_DIR", str(snap_dir))

    prompt, ctx = _make_context(
        files={
            "manuscript/chapter-001.md": "The bell rang at dusk.",
            "kb/characters.md": "Mara keeps the harbor ledger.",
        }
    )
    env = WritingAssistantEnv()
    ids, (reset,) = env.reset([prompt], [ctx])
    assert reset.observation[-1]["content"] == f"author: {prompt}"

    env.step(
        ids,
        [""],
        [
            {
                "tool_calls": [
                    _tool(
                        "write",
                        "w1",
                        path="manuscript/chapter-002.md",
                        text="Mara closed the ledger and stepped onto the wet stone quay.",
                    ),
                    _tool("conversation_end", "end", reason="Scene drafted."),
                ]
            }
        ],
    )
    (done,) = env.step(ids, ["Saved chapter 2."])
    assert done.done and not done.truncated
    env.cleanup(ids)

    written = list(snap_dir.glob("*.json"))
    assert len(written) == 1
    snap = load_snapshot(written[0])
    assert snap["world"] == "alder-quay"
    assert snap["solved"] is True
    assert snap["changed_files"] == ["manuscript/chapter-002.md"]
    assert "manuscript/chapter-002.md" in snap["files"]
    assert snap["prior_conversation"]

    # A failing episode (no file written) must NOT export a snapshot.
    ids2, _ = env.reset([prompt], [ctx])
    env.step(ids2, [""], [{"tool_calls": [_tool("conversation_end", "end", reason="No draft.")]}])
    (failed,) = env.step(ids2, ["Nothing written."])
    assert failed.done and failed.trajectory.total_reward == 0.0
    env.cleanup(ids2)
    assert len(list(snap_dir.glob("*.json"))) == 1

    # An I/O error on snapshot write must log a warning and never crash grading.
    monkeypatch.setattr(
        "recipes.writing_assistant.env.write_snapshot",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("disk full")),
    )
    ids3, _ = env.reset([prompt], [ctx])
    env.step(
        ids3,
        [""],
        [
            {
                "tool_calls": [
                    _tool("write", "w2", path="manuscript/chapter-003.md", text="Rain cleared before dawn."),
                    _tool("conversation_end", "end", reason="Done."),
                ]
            }
        ],
    )
    (still_ok,) = env.step(ids3, ["Drafted chapter 3."])
    assert still_ok.done and still_ok.trajectory.total_reward == 1.0
    env.cleanup(ids3)

    # Continuation intake with prior_context keeps task_prompt validation intact.
    monkeypatch.delenv("WA_SNAPSHOT_DIR", raising=False)
    s2_prompt, s2_ctx = _make_context(
        situation_id="alder-quay/dock__s2",
        files=snap["files"],
        payload={
            "request": "Continue after Mara steps onto the quay.",
            "prior_context": snap["prior_conversation"],
        },
    )
    ids4, (s2_reset,) = env.reset([s2_prompt], [s2_ctx])
    opening = s2_reset.observation[-1]["content"]
    assert opening.startswith(PRIOR_CONTEXT_PREFIX)
    assert snap["prior_conversation"] in opening
    assert opening.endswith(f"---\nauthor: {s2_prompt}")
    env.cleanup(ids4)

    # Mismatched prompt still fails task_prompt validation.
    with pytest.raises(ValueError, match="prompt differs from the situation opening"):
        asyncio.run(env._reset_single_async("Wrong prompt", s2_ctx))
    env.close()


def test_build_stage2_tasks_template_validate_and_split_hygiene(tmp_path: Path):
    snap_dir = tmp_path / "snaps"

    train_snap = {
        "schema_version": 1,
        "world": "alder-quay",
        "situation_id": "alder-quay/ch1",
        "source_task_id": "alder-quay/ch1",
        "source_kind": "build_world",
        "split": "train",
        "initial_state": "project",
        "origin": "generated",
        "completed": True,
        "reward": 1.0,
        "solved": True,
        "stalls": 0,
        "repetition_loops": 0,
        "meld_p_ai": 0.3,
        "changed_files": ["manuscript/opening-scene.md"],
        "files": {
            "manuscript/opening-scene.md": "The lighthouse lamp flickered once before going dark.",
            "kb/world.md": "Alder Quay sits at the mouth of a tidal river.",
        },
        "file_revs": {"manuscript/opening-scene.md": 2, "kb/world.md": 1},
        "file_acl": {},
        "prior_conversation": "Prior dialogue:\n- author: Build the harbor.\n- writer: Drafted opening scene.",
    }
    dev_snap = {
        **train_snap,
        "world": "dev-world",
        "situation_id": "dev-world/dev-ch1",
        "source_task_id": "alder-quay/dev-ch1",
        "source_kind": "advance_scene",
        "split": "dev",
    }
    rejected_snap = {
        **train_snap,
        "situation_id": "alder-quay/bad-meld",
        "meld_p_ai": 0.92,
    }
    write_snapshot(train_snap, snap_dir)
    write_snapshot(dev_snap, snap_dir)
    write_snapshot(rejected_snap, snap_dir)

    out_all = tmp_path / "stage2_all.jsonl"
    build_stage2_tasks.main(
        [
            "--snapshots-dir",
            str(snap_dir),
            "--output",
            str(out_all),
            "--mode",
            "template",
            "--split",
            "any",
            "--include-prior-context",
            "--validate",
        ]
    )
    rows = [json.loads(line) for line in out_all.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    splits = {row["split"] for row in rows}
    assert splits == {"train", "dev"}
    for row in rows:
        task_dict = json.loads(row["task"])
        assert task_dict["split"] == row["split"]
        assert task_dict["payload"]["request"] == row["prompt"]
        assert task_dict["payload"]["prior_context"] == train_snap["prior_conversation"]
        assert task_dict["payload"]["author_agenda"]

    # Filtering to --split train never leaks dev rows into train output.
    out_train = tmp_path / "stage2_train.jsonl"
    build_stage2_tasks.main(
        [
            "--snapshots-dir",
            str(snap_dir),
            "--output",
            str(out_train),
            "--mode",
            "template",
            "--split",
            "train",
            "--validate",
        ]
    )
    train_rows = [json.loads(line) for line in out_train.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(train_rows) == 1
    assert train_rows[0]["split"] == "train"
    assert "prior_context" not in json.loads(train_rows[0]["task"])["payload"]

    # Round-trip one emitted row through WritingAssistantEnv.reset directly.
    env = WritingAssistantEnv()
    ctx = {key: rows[0][key] for key in CONTEXT_FIELDS if key in rows[0]}
    ids, (reset,) = env.reset([rows[0]["prompt"]], [ctx])
    assert PRIOR_CONTEXT_PREFIX in reset.observation[-1]["content"]
    env.cleanup(ids)
    env.close()


def test_parse_llm_proposal_validation():
    raw = """```json
    {
      "kind": "advance_scene",
      "request": "Continue from manuscript/chapter-001.md as the ferry docks.",
      "author_agenda": ["Show Mara meeting the captain.", "Keep the harbor fog detail."],
      "deterministic_checks": {
        "must_contain": ["Mara"],
        "must_leave_unchanged": ["kb/world.md", "nonexistent.md"]
      }
    }
    ```"""
    parsed = build_stage2_tasks.parse_llm_proposal(
        raw,
        valid_paths={"manuscript/chapter-001.md", "kb/world.md"},
    )
    assert parsed["kind"] == "advance_scene"
    assert parsed["author_agenda"] == ["Show Mara meeting the captain.", "Keep the harbor fog detail."]
    assert parsed["deterministic_checks"] == {
        "must_contain": ["Mara"],
        "must_leave_unchanged": ["kb/world.md"],
    }

    with pytest.raises(ValueError, match="Invalid proposal kind"):
        build_stage2_tasks.parse_llm_proposal(
            json.dumps({"kind": "invalid", "request": "Hi", "author_agenda": ["Goal"]}),
            valid_paths=set(),
        )
