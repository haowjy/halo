#!/usr/bin/env python
"""Writing Assistant's exported starts play through Halo without a model server."""

import asyncio
import json
from dataclasses import asdict
from pathlib import Path

import pytest

pytest.importorskip("writing_assistant", reason="install writing-assistant to test the recipe")

from writing_assistant.episode import Episode
from writing_assistant.episode.library import Library
from writing_assistant.episode.store import Task
from writing_assistant.suites.situations import Situations

from halo.environments.registry import build_environment
from halo.rewards.samples import CUT_TOOL_CALLS_KEY
from recipes.writing_assistant.dataset import CONTEXT_FIELDS, export_world
from recipes.writing_assistant.env import register_writing_assistant


def _tool(name, call_id, **args):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


@pytest.fixture
def world(tmp_path: Path) -> Library:
    library = Library(tmp_path)
    root = Episode("quay", "quay", "library", "train")
    root.write_file("world", "scene.md", "A boat came in.")
    root.write_file("world", "kb/private.md", "The boat was empty.")
    root.state["file_acl"] = {"kb/private.md": []}
    library.create(root)
    # What `wa-bench situate` stores, built from the core install alone.
    task = Task(
        "quay/arrival",
        "situations",
        "advance_scene",
        "train",
        payload={
            "request": "Draft the arrival.",
            "opening": "author",
            "max_turns": 8,
            "actors": {
                "author": {"cast": "scripted"},
                "writer": {"cast": "subject", "brief": "Writer brief", "heard_by": ["editor"]},
                "editor": {
                    "cast": "subject",
                    "brief": "Editor brief",
                    "reads": ["kb/private.md"],
                    "tools": ["read", "edit", "say_to"],
                },
            },
            "script": [{"say": "That is enough; finish.", "to": ["writer"]}],
        },
    )
    with library.writing("quay") as store:
        (start,) = Situations().setup(task, None, at=store.load("quay"))
        start.state["task"] = asdict(task)
        store.add_starts(start)
    return library


def test_world_to_native_episode(world, tmp_path, isolated_registry):
    export = tmp_path / "rows.jsonl"
    assert export_world(world, "quay", export) == 1
    row = json.loads(export.read_text())
    ctx = {key: row[key] for key in CONTEXT_FIELDS}
    assert ctx["split"] == "train"
    register_writing_assistant()
    env = build_environment("writing_assistant", {})
    episode_ids, (reset,) = env.reset([row["prompt"]], [ctx])
    assert reset.observation[-1]["content"] == "author: Draft the arrival."
    assert {tool["function"]["name"] for tool in asyncio.run(env.discover_tools_schema())} == {
        "list_files",
        "read",
        "grep",
        "write",
        "edit",
        "say_to",
        "conversation_end",
    }

    def step(action="", **kwargs):
        (result,) = env.step(episode_ids, [action], [kwargs])
        return result

    cutoff = step(
        finish_reason="length",
        token_ids=[11],
        prompt_token_ids=[1],
        **{CUT_TOOL_CALLS_KEY: [_tool("write", "cut", path="cut.md", text="must not run")]},
    )
    assert not cutoff.done and cutoff.info["length_cutoff_in_call_turns"] == 1
    assert "did not run" in cutoff.observation[-1]["content"]
    assert cutoff.trajectory.last_assistant_message().token_ids == [11]
    assert "No reply" in step().observation[-1]["content"]

    result = step(
        tool_calls=[
            _tool("list_files", "list"),
            _tool("read", "hide", path="kb/private.md"),
            _tool("read", "read", path="scene.md"),
            _tool("say_to", "say", actors=["editor"], text="First note, just for you."),
        ]
    )
    replies = [m for m in result.observation if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in replies] == ["list", "hide", "read", "say"]
    assert json.loads(replies[0]["content"])["files"] == [{"path": "scene.md", "chars": 15}]
    assert json.loads(replies[1]["content"])["error"] == "no such file: kb/private.md"
    assert json.loads(replies[2]["content"])["text"] == "A boat came in."

    editor = step("Please edit the opening.")
    assert editor.observation[0]["content"] == "Editor brief"
    assert "First note, just for you." in editor.observation[-1]["content"]
    assert not any(m["role"] in ("assistant", "tool") for m in editor.observation)
    assert {tool["function"]["name"] for tool in env.observation_tools(editor.trajectory)} == {
        "read",
        "edit",
        "say_to",
    }
    edited = step(
        tool_calls=[
            _tool("read", "editor-read", path="scene.md"),
            _tool("edit", "edit", path="scene.md", old="boat", new="ferry"),
        ]
    )
    assert json.loads(edited.observation[-1]["content"])["ok"]
    writer = step("Opening edited.")
    assert writer.observation[0]["content"] == "Writer brief"
    assert not any(m.get("tool_call_id") == "edit" for m in writer.observation)

    result = step(
        tool_calls=[
            _tool("write", "stale", path="scene.md", text="Old revision."),
            _tool("read", "reread", path="scene.md"),
            _tool("write", "new", path="scene.md", text="The ferry carried a letter."),
            _tool("conversation_end", "end", reason="The draft is ready."),
        ]
    )
    assert not result.done
    replies = [m for m in result.observation if m["role"] == "tool"][-4:]
    assert "changed since you last read" in replies[0]["content"]
    assert "A ferry came in." in replies[1]["content"]
    done = step("The draft is saved.")
    assert done.done and not done.truncated
    assert env._grade_episode(done.trajectory).objective == 1.0
    assert env._episode_facts(done.trajectory) == {"clean_completion", "subject_output", "required_artefact"}
    assert "The draft is saved." in env._final_answer(done.trajectory)
    assert "visible to: writer, editor" in env._final_answer(done.trajectory)
    diffs = env._scoring_reference(done.trajectory)["file_diffs"]
    assert [(event["before"], event["after"]) for event in diffs] == [
        ("A boat came in.", "A ferry came in."),
        ("A ferry came in.", "The ferry carried a letter."),
    ]
    assert env.rollout_metrics(done.trajectory)["episode/tool_calls"] == 10
    env.cleanup(episode_ids)
    assert env.get_trajectories(episode_ids) == [None]
    with pytest.raises(KeyError):
        env._scoring_reference(done.trajectory)


def test_only_complete_writing_episodes_with_an_artefact_solve(world, tmp_path, isolated_registry):
    export = tmp_path / "rows.jsonl"
    export_world(world, "quay", export)
    row = json.loads(export.read_text())
    ctx = {k: row[k] for k in CONTEXT_FIELDS}
    register_writing_assistant()

    env = build_environment("writing_assistant", {"max_turns": 1})
    ids, _ = env.reset([row["prompt"]], [ctx])
    (empty,) = env.step(ids, [""])
    assert empty.done and empty.truncated and empty.trajectory.total_reward == 0.0
    env.cleanup(ids)

    env = build_environment("writing_assistant", {})
    ids, _ = env.reset([row["prompt"]], [ctx])
    env.step(ids, [""], [{"tool_calls": [_tool("conversation_end", "end", reason="Nothing to save.")]}])
    (no_draft,) = env.step(ids, ["The conversation is finished."])
    assert no_draft.done and not no_draft.truncated and no_draft.trajectory.total_reward == 0.0
    assert env._episode_facts(no_draft.trajectory) == {"clean_completion", "subject_output"}
    env.cleanup(ids)


def test_private_world_paths_are_not_exported(tmp_path):
    library = Library(tmp_path)
    root = Episode("quay", "quay", "library", "train")
    root.write_file("world", "local_dev/manuscript.md", "not for Halo")
    library.create(root)
    out = tmp_path / "rows.jsonl"
    with pytest.raises(ValueError, match="local_dev"):
        export_world(library, "quay", out)
    assert not out.exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
