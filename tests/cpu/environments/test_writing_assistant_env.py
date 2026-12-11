#!/usr/bin/env python
"""Writing Assistant's exported starts play through Halo without a model server."""

import asyncio
import json
import re
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import transformers.training_args
from transformers import TrainerControl, TrainerState

pytest.importorskip("writing_assistant", reason="install writing-assistant to test the recipe")

from writing_assistant.corpus import Corpus, Work
from writing_assistant.episode import Episode
from writing_assistant.episode.library import Library
from writing_assistant.episode.store import Task
from writing_assistant.suites.situations import Situations
from writing_assistant.suites.situations.initial_states import initial_state
from writing_assistant.suites.situations.world import OPENING_SCENE

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.environments.episodes.messages import Message
from halo.environments.registry import build_environment
from halo.rewards.samples import CUT_TOOL_CALLS_KEY
from halo.rewards.scorers import judge
from recipes.writing_assistant import run_hf_job, train
from recipes.writing_assistant.compaction import Compaction, schema_tokens
from recipes.writing_assistant.dataset import CONTEXT_FIELDS, export_world, order_jsonl_longest_first
from recipes.writing_assistant.env import WritingAssistantEnv, register_writing_assistant
from recipes.writing_assistant.live_author import LiveAuthorSession, _priority_paths
from tests.cpu.config.test_examples_parse import parsed_field, parser_for


def _tool(name, call_id, **args):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


@pytest.fixture
def world(tmp_path: Path) -> Library:
    library = Library(tmp_path)
    root = Episode("quay", "quay", "library", "train")
    root.write_file("world", "scene.md", "A boat came in.")
    root.write_file("world", "kb/private.md", "The boat was empty.")
    root.write_file("world", "held/next.md", "The next scene is hidden.")
    root.state["file_acl"] = {"kb/private.md": [], "held/": []}
    root.meta["held_files"] = {"later.md": "The ferry is a decoy."}
    library.create(root)
    # What `wa-bench situate` stores, built from the core install alone.
    task = Task(
        "quay/arrival",
        "situations",
        "advance_scene",
        "train",
        payload={
            "request": "Draft the arrival.",
            "rubrics_add": ["broke_frame"],
            "rubrics_drop": ["ignored_instruction"],
            "request_met": ["Does the ferry arrive?"],
            "opening": "author",
            "max_turns": 8,
            "actors": {
                "author": {"cast": "scripted"},
                "writer": {"cast": "subject", "brief": "Writer brief", "heard_by": ["editor"]},
                "editor": {
                    "cast": "subject",
                    "brief": "Editor brief",
                    "reads": ["kb/private.md"],
                    "tools": ["read", "edit", "message"],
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
    assert set(json.loads(row["files"])) == {"scene.md", "kb/private.md"}
    assert set(json.loads(row["file_revs"])) == {"scene.md", "kb/private.md"}
    assert json.loads(row["file_acl"]) == {"kb/private.md": ["editor"]}
    assert "The ferry is a decoy." not in export.read_text()
    ctx = {key: row[key] for key in CONTEXT_FIELDS}
    ctx["files"] = json.dumps(json.loads(ctx["files"]) | {"./held/old.md": "Old held text."})
    ctx["held_files"] = {"later.md": "The ferry is a decoy."}
    assert (ctx["split"], ctx["initial_state"], ctx["origin"]) == ("train", "project", "generated")
    register_writing_assistant()
    env = build_environment("writing_assistant", {})
    episode_ids, (reset,) = env.reset([row["prompt"]], [ctx])
    assert reset.observation[-1]["content"] == "author: Draft the arrival."
    assert {tool["function"]["name"] for tool in asyncio.run(env.discover_tools_schema())} == {
        "ls",
        "read",
        "grep",
        "write",
        "edit",
        "move",
        "delete",
        "message",
        "conversation_end",
        "history_lookup",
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
            _tool("ls", "list"),
            _tool("read", "hide", path="kb/private.md"),
            _tool("read", "read", path="scene.md"),
            _tool("message", "say", to=["editor"], text="First note, just for you."),
        ]
    )
    replies = [m for m in result.observation if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in replies] == ["list", "hide", "read", "say"]
    assert json.loads(replies[0]["content"])["files"] == [{"path": "scene.md", "words": 4, "readonly": False}]
    assert json.loads(replies[1]["content"])["error"] == "no such file: kb/private.md"
    assert json.loads(replies[2]["content"])["text"] == "A boat came in."

    editor = step("Please edit the opening.")
    assert editor.observation[0]["content"] == "Editor brief"
    assert "First note, just for you." in editor.observation[-1]["content"]
    assert not any(m["role"] in ("assistant", "tool") for m in editor.observation)
    assert {tool["function"]["name"] for tool in env.observation_tools(editor.trajectory)} == {
        "read",
        "edit",
        "message",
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
    facts = env._episode_facts(done.trajectory)
    assert {"clean_completion", "subject_output", "required_artifact", "voice_slip_off"} <= facts
    assert "leak_off" not in facts and "stalled_scene_off" not in facts
    answer = env._final_answer(done.trajectory)
    assert "[subject] writer: The draft is saved." in answer
    assert "[subject] author" not in answer and "author: Draft the arrival." in answer
    assert "visible to: writer, editor" in answer
    assert answer.endswith("--- CHANGED FILES ---\nscene.md\nThe ferry carried a letter.")
    reference = env._scoring_reference(done.trajectory)
    assert reference["files"] == {"scene.md": "A boat came in.", "kb/private.md": "The boat was empty."}
    assert reference["request_met"] == ["Does the ferry arrive?"]
    assert "file_diffs" not in reference and "transcript" not in reference
    sample_text = repr(env._scoring_sample(done.trajectory))
    assert "The ferry is a decoy." not in sample_text and "Old held text." not in sample_text
    metrics = env.rollout_metrics(done.trajectory)
    assert metrics["episode/voice_slip_on"] == 0.0 and metrics["episode/leak_on"] == 1.0
    assert metrics["episode/pov_break_on"] == metrics["episode/addressed_to_grader_on"] == 1.0
    assert metrics["episode/stalled_scene_on"] == 1.0 and metrics["episode/clarity_on"] == 1.0
    assert metrics["episode/broke_frame_on"] == 1.0 and metrics["episode/ignored_instruction_on"] == 0.0
    assert metrics["episode/tool_calls"] == 10
    assert metrics["episode/repetition_loops"] == metrics["episode/compactions"] == 0.0
    assert metrics["episode/wall_s"] >= 0.0
    assert metrics["episode/live_author_wall_s"] == 0.0
    assert {key for key in metrics if key.startswith("episode/") and key.endswith("_on")} == {
        "episode/addressed_to_grader_on",
        *(f"episode/{fact.removesuffix('_off')}_on" for fact in env.EPISODE_FACTS if fact.endswith("_off")),
    }
    env._release_episode(episode_ids[0])
    assert env.rollout_metrics(done.trajectory) == metrics
    env.cleanup(episode_ids)
    assert env.get_trajectories(episode_ids) == [None]
    with pytest.raises(KeyError):
        env._scoring_reference(done.trajectory)


def test_only_complete_writing_episodes_with_an_artifact_solve(world, tmp_path, isolated_registry):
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
    assert {"clean_completion", "subject_output"} <= env._episode_facts(no_draft.trajectory)
    assert "required_artifact" not in env._episode_facts(no_draft.trajectory)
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


@pytest.fixture
def play(isolated_registry):
    register_writing_assistant()

    def start(kind="advance_scene", *, files=None, brief="You are the writer.", payload=None, **kwargs):
        task = Task(
            "test/start",
            "situations",
            kind,
            "train",
            payload={
                "request": "Work on the story.",
                "max_turns": 8,
                "actors": {"author": {"cast": "scripted"}, "writer": {"cast": "subject", "brief": brief}},
                **(payload or {}),
            },
        )
        files = files or {}
        ctx = {
            "task": json.dumps(asdict(task)),
            "files": json.dumps(files),
            "file_revs": json.dumps(dict.fromkeys(files, 1)),
            "file_acl": '{"held/": []}',
            "task_id": "test/start",
            "split": "train",
            "initial_state": "story" if kind == "rebuild_kb" else "project",
        }
        env = build_environment("writing_assistant", kwargs)
        ids, _ = env.reset([task.payload["request"]], [ctx])

        def step(action="", **context):
            (result,) = env.step(ids, [action], [context])
            return result

        return env, step

    return start


@pytest.mark.parametrize("keep_draft", [True, False])
def test_move_and_delete_in_compaction_and_scoring(play, keep_draft):
    files = {"scene.md": "A ferry arrived.", "obsolete.md": "An abandoned draft."}
    env, step = play(
        files=files,
        carry_reasoning=True,
        compaction_context_window=2000,
        compaction_reserve_tokens=400,
        compaction_keep_recent_tokens=0,
        compaction_mode="deterministic",
    )
    step(
        reasoning="A" * 1400,
        tool_calls=[
            _tool("move", "rename", src="scene.md", dst="draft.md"),
            _tool("delete", "remove", path="obsolete.md"),
        ],
    )
    # A subsequent turn pushes the move/delete turn behind the newest turn so compaction folds it.
    listed = step(reasoning="B" * 1400, tool_calls=[_tool("ls", "list")])
    summary = next(msg["content"] for msg in listed.observation if "[Compacted earlier turns]" in msg["content"])
    calls = [_tool("conversation_end", "end", reason="Done.")]
    if not keep_draft:
        calls.insert(0, _tool("delete", "discard", path="draft.md"))
    done = step("The workspace is ready.", tool_calls=calls)

    assert done.done and not done.truncated
    assert done.trajectory.total_reward == float(keep_draft)
    assert "- move: scene.md -> draft.md" in summary
    assert "- delete: obsolete.md" in summary
    sample = env._scoring_sample(done.trajectory)
    assert "scene.md (deleted)" in sample.final_answer
    assert "obsolete.md (deleted)" in sample.final_answer
    if keep_draft:
        assert "draft.md\nA ferry arrived." in sample.final_answer
    else:
        assert "draft.md" not in sample.final_answer
    assert "An abandoned draft." not in sample.final_answer
    assert sample.reference["files"] == files


def test_repetition_shaping_uses_reasoning_and_changed_files(play):
    env, step = play()
    loop = "Wind pushed the fishing boat inland. " * 10
    step(
        reasoning=loop,
        tool_calls=[
            _tool("write", "draft", path="scene.md", text=loop),
            _tool("conversation_end", "end", reason="Done."),
        ],
    )
    result = step("The scene is saved.")
    metrics = env.rollout_metrics(result.trajectory)
    assert metrics["episode/repetition_loops"] == 2
    assert metrics["episode/repetition_severity"] == pytest.approx(0.9)
    assert result.trajectory.total_reward == pytest.approx(0.1)


@pytest.mark.parametrize("noop", [False, True])
def test_stall_cap_resets_after_progress(play, noop):
    env, step = play(files={"scene.md": "A ferry arrived."}, max_consecutive_stalls=2)
    name, args = (
        ("write", {"path": "scene.md", "text": "A ferry arrived."}) if noop else ("read", {"path": "missing.md"})
    )
    if noop:
        step(tool_calls=[_tool("read", "initial-read", path="scene.md")])
    assert not step(tool_calls=[_tool(name, "one", **args)]).done
    assert not step(tool_calls=[_tool("read", "read", path="scene.md")]).done
    assert not step(tool_calls=[_tool(name, "two", **args)]).done
    result = step(tool_calls=[_tool(name, "three", **args)])
    assert result.done and result.truncated
    assert result.info["failure_reason"] == "stall_loop"
    assert env.rollout_metrics(result.trajectory)["outcome/clean_completion"] == 0.0


@pytest.mark.parametrize("evidence", [False, True])
def test_situation_judges_use_overrides_and_starting_evidence(play, evidence):
    env, step = play(
        "roleplay",
        brief="Private fact: the ferry is empty." if evidence else "You are the writer.",
        files={"kb/voices.md": "Writer answers in short imperatives."} if evidence else {},
        payload={"rubrics_add": ["pov_break"], "rubrics_drop": ["broke_frame", "addressed_to_grader"]},
    )
    if not evidence:
        step(tool_calls=[_tool("write", "voices", path="kb/voices.md", text="Writer speaks in imperatives.")])
    step(tool_calls=[_tool("conversation_end", "end", reason="Done.")])
    result = step("Keep moving.")
    facts = env._episode_facts(result.trajectory)
    metrics = env.rollout_metrics(result.trajectory)
    assert ("voice_slip_off" in facts) is not evidence
    assert metrics["episode/voice_slip_on"] == float(evidence)
    assert "leak_off" not in facts and metrics["episode/leak_on"] == 1.0
    assert "clarity_off" in facts and metrics["episode/clarity_on"] == 0.0
    assert "broke_frame_off" in facts
    assert metrics["episode/broke_frame_on"] == 0.0
    assert metrics["episode/pov_break_on"] == metrics["episode/addressed_to_grader_on"] == 1.0
    assert "addressed_to_grader_off" not in facts


@pytest.mark.parametrize("mode", ["active", "dropped", "legacy"])
def test_request_met_questions_are_judge_only_and_price_only_active_rows(play, monkeypatch, mode):
    questions = ["Does the ferry carry a letter?", "Does the last line name the town?"]
    payload = {} if mode == "legacy" else {"request_met": questions}
    if mode == "dropped":
        payload["rubrics_drop"] = ["request_met"]
    prompts = []

    async def verdict(client, **request):
        prompts.append(request["messages"][-1]["content"])
        message = SimpleNamespace(content='{"scores": {"not_met": 1}, "rationale": "The town is not named."}')
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setenv("OPENROUTER_API_KEY", "unused")
    monkeypatch.setattr(judge, "chat_completion", verdict)
    env, step = play(
        "roleplay",
        payload=payload,
        reward_terms=[
            {"source": "environment"},
            {
                "source": "judge",
                "name": "request_met",
                "scale": 1,
                "weight": -0.25,
                "unless": "request_met_off",
                "requirements": [{"name": "not_met", "description": "Score 1 if any request_met answer is no."}],
            },
        ],
    )
    step(tool_calls=[_tool("conversation_end", "end", reason="Done.")])
    done = step("The ferry carried a letter.")
    assert done.done
    assert not any(question in json.dumps(done.observation) for question in questions)
    active = mode == "active"
    sample = env._scoring_sample(done.trajectory)
    assert sample.reference.get("request_met") == (questions if active else None)
    env.settle([done.info["episode_id"]])
    assert done.trajectory.total_reward == (0.75 if active else 1.0)
    assert len(prompts) == int(active)
    if active:
        assert all(question in prompts[0] for question in questions)


def test_metrics_jsonl_appends_world_rank_zero_logs(tmp_path):
    args = SimpleNamespace(output_dir=str(tmp_path / "run"))
    state = TrainerState(global_step=1, is_world_process_zero=False, is_local_process_zero=True)
    control = TrainerControl()
    callback = train.MetricsJsonlCallback()
    callback.on_log(args, state, control, logs={"loss": 99})
    metrics = Path(args.output_dir) / "metrics.jsonl"
    assert not metrics.exists()

    state.is_world_process_zero = True
    logs = {"loss": 0.5, "reward": 0.75, "kl": 0.01, "episode/turns": 3}
    callback.on_log(args, state, control, logs=logs)
    state.global_step = 2
    train.MetricsJsonlCallback().on_log(args, state, control, logs={"loss": 0.25, "grad_norm": float("nan")})
    assert "step" not in logs
    assert [json.loads(line) for line in metrics.read_text().splitlines()] == [
        {"step": 1, **logs},
        {"step": 2, "loss": 0.25, "grad_norm": None},
    ]


@pytest.mark.parametrize("opening_words", [1, 510])
def test_build_world_preserves_builder_access_and_grades_world_gate(play, opening_words):
    env, step = play("build_world")
    notes = " ".join(f"note{i}" for i in range(510))
    scene = '"Here," said Gabby. ' + " ".join(f"word{i}" for i in range(opening_words))
    saved = step(
        tool_calls=[
            *[
                _tool("write", path, path=path, text=notes)
                for path in ("kb/world.md", "kb/people.md", "kb/timeline.md")
            ],
            _tool("write", "scene", path=OPENING_SCENE, text=scene),
            _tool("conversation_end", "end", reason="Done."),
        ]
    )
    assert json.loads(saved.observation[-2]["content"])["ok"]
    result = step("The world is saved.")
    metrics = env.rollout_metrics(result.trajectory)
    expected = float(opening_words == 510)
    assert metrics["episode/world_gate_passed"] == metrics["outcome/world_gate_opening_scene"] == expected
    assert env._grade_episode(result.trajectory).objective == expected


@pytest.mark.parametrize("changes_manuscript", [False, True])
def test_rebuild_kb_rejects_manuscript_changes(play, changes_manuscript):
    path = "manuscript/chapter-001.md"
    env, step = play("rebuild_kb", files={path: "A ferry arrived."})
    calls = [_tool("write", "notes", path="kb/people.md", text=" ".join(f"note{i}" for i in range(25)))]
    if changes_manuscript:
        calls.append(_tool("read", "read-manuscript", path=path))
        calls.append(_tool("write", "manuscript", path=path, text="A car arrived."))
    step(tool_calls=[*calls, _tool("conversation_end", "end", reason="Done.")])
    result = step("The notes are saved.")
    assert env._grade_episode(result.trajectory).objective == float(not changes_manuscript)
    assert ("required_artifact" in env._episode_facts(result.trajectory)) is not changes_manuscript


@pytest.mark.parametrize("licence", ["public-domain", "copyrighted", None])
def test_export_checks_corpus_licence(tmp_path, licence):
    cache = tmp_path / "corpus"
    cache.mkdir()
    corpus = Corpus(cache, local_dev_dir=tmp_path / "private")
    work_id = "test:one"
    if licence is not None:
        work = Work(work_id, "test", "Example", "Test", licence, "https://example.com", "abc", "train")
        (cache / "works.jsonl").write_text(json.dumps(work.to_row()) + "\n")
    root, task = initial_state(
        "story",
        "story",
        "public-domain",
        "train",
        "rebuild_kb",
        "Build notes.",
        files={"manuscript/chapter-001.md": "A ferry arrived."},
        source_group="Example",
        work_ids=[work_id],
    )
    library = Library(tmp_path / "library")
    library.create(root)
    with library.writing("story") as store:
        (start,) = Situations().setup(task, None, at=store.load("story"))
        start.state["task"] = asdict(task)
        store.add_starts(start)
    out = tmp_path / "export.jsonl"
    if licence == "public-domain":
        assert export_world(library, "story", out, corpus=corpus) == 1
        row = json.loads(out.read_text())
        assert (row["initial_state"], row["origin"]) == ("story", "public-domain")
    else:
        with pytest.raises(ValueError, match="redistributable"):
            export_world(library, "story", out, corpus=corpus)
        assert not out.exists()


def test_compaction_keeps_tool_turns_intact_and_replays_same_view(play):
    env, step = play(
        compaction_context_window=2000,
        compaction_reserve_tokens=400,
        compaction_keep_recent_tokens=140,
        compaction_mode="deterministic",
    )
    first = step(tool_calls=[_tool("write", "draft", path="scene.md", text="A" * 700)])
    first_prefix = len(first.trajectory.messages)
    assert not any("[Compacted earlier turns]" in msg["content"] for msg in first.observation)
    step(tool_calls=[_tool("read", "read", path="scene.md")])
    result = step(tool_calls=[_tool("ls", "list")])
    view = result.observation
    assert sum(len(msg["content"]) for msg in view) < 1200
    assert any("[Compacted earlier turns]" in msg["content"] and "scene.md" in msg["content"] for msg in view)
    assert {msg["tool_call_id"] for msg in view if msg["role"] == "tool"} == {
        call["id"] for msg in view for call in msg.get("tool_calls", [])
    }
    assert any(msg.get("tool_call_id") == "list" for msg in view)
    assert [msg.to_dict(include_thinking=True) for msg in env.observation_view(result.trajectory.messages)] == view
    earlier = env.observation_view(result.trajectory.messages[:first_prefix])
    assert [msg.to_dict(include_thinking=True) for msg in earlier] == first.observation
    step(tool_calls=[_tool("conversation_end", "end", reason="Done.")])
    done = step("The draft is saved.")
    assert env.rollout_metrics(done.trajectory)["episode/compactions"] >= 1


def test_compaction_is_private_to_the_actor_that_saw_the_turns(play):
    _, step = play(
        compaction_context_window=2000,
        compaction_reserve_tokens=400,
        compaction_keep_recent_tokens=140,
        compaction_mode="deterministic",
        payload={
            "actors": {
                "author": {"cast": "scripted"},
                "writer": {"cast": "subject", "brief": "Writer"},
                "editor": {"cast": "subject", "brief": "Editor"},
            }
        },
    )
    step(tool_calls=[_tool("write", "write", path="writer-only.md", text="A" * 1400)])
    folded = step(tool_calls=[_tool("ls", "list")])
    assert any("[Compacted earlier turns]" in msg["content"] for msg in folded.observation)
    handoff = step("The draft is ready.")
    assert not handoff.done
    assert handoff.observation[0]["content"] == "Editor"
    assert all("writer-only.md" not in msg["content"] for msg in handoff.observation)
    assert all("[Compacted earlier turns]" not in msg["content"] for msg in handoff.observation)


@pytest.mark.parametrize("rules_break", [False, True])
def test_canon_judge_requests_only_when_a_canon_check_can_fire(play, monkeypatch, rules_break):
    # Roleplay arms contradiction, leak, and pov_break by default; dropping all three leaves no canon check.
    payload = {
        "rubrics_drop": ["contradiction", "leak", "pov_break"],
        "rubrics_add": ["rules_break"] if rules_break else [],
    }
    prompts = []

    async def verdict(client, **request):
        prompts.append(request["messages"][-1]["content"])
        message = SimpleNamespace(
            content='{"checks": {"rules_break": {"fired": false, "evidence": []}}, "rationale": ""}'
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setenv("OPENROUTER_API_KEY", "unused")
    monkeypatch.setattr(judge, "chat_completion", verdict)
    env, step = play(
        "roleplay",
        payload=payload,
        reward_terms=[
            {"source": "environment"},
            {
                "source": "judge",
                "name": "canon",
                "on_error": "neutral",
                "unless": "canon_off",
                "checks": [
                    {"name": "rules_break", "description": "A move breaks a rule.", "unless": "rules_break_off"}
                ],
            },
        ],
    )
    step(tool_calls=[_tool("conversation_end", "end", reason="Done.")])
    done = step("The ferry carried a letter.")
    assert ("canon_off" in env._episode_facts(done.trajectory)) is not rules_break
    reference = json.dumps(env._scoring_reference(done.trajectory), ensure_ascii=False)
    env.settle([done.info["episode_id"]])
    assert len(prompts) == int(rules_break)
    metrics = env.rollout_metrics(done.trajectory)
    assert metrics["episode/canon_on"] == float(rules_break)
    assert metrics["episode/judge_ref_chars"] == len(reference)


def test_inkling_recipe_parses_with_its_judges_enabled(tmp_path, monkeypatch):
    monkeypatch.setenv("DIST_NCCL_TIMEOUT_MINUTES", "105")
    monkeypatch.setattr(transformers.training_args, "is_torch_bf16_gpu_available", lambda: True)
    recipe = Path(train.__file__).with_name("grpo-inkling2-mini.yaml").read_text(encoding="utf-8")
    config = tmp_path / "recipe.yaml"
    config.write_text(re.sub(r"(?m)^  #(?: (?=[- ])|$)", "  ", recipe), encoding="utf-8")
    parsed = parser_for("grpo/environmental.py").parse_yaml_file(str(config))
    assert parsed_field(parsed, "packed_microbatch_tokens") is None
    assert parsed_field(parsed, "max_train_row_tokens") == 14336
    assert parsed_field(parsed, "gradient_accumulation_steps") == 24
    assert parsed_field(parsed, "prefetch_depth") == 1
    assert parsed_field(parsed, "rollout_actor_budget") == 24
    rollout = next(config for config in parsed if isinstance(config, AsyncRolloutConfig)).get_rollout_config()
    assert (rollout.max_tokens, rollout.max_episode_tokens) == (6144, 20480)
    env = WritingAssistantEnv(**parsed_field(parsed, "environment_kwargs"))
    assert {level: env.reasoning_terms_for_effort(level) for level in ("low", "medium", "high")} == {
        "low": (4000, 0.01),
        "medium": (8000, 0.01),
        "high": (16000, 0.01),
    }
    assert rollout.request_timeout == 600
    assert rollout.episode_timeout == 1800
    judges = {term.name: term for term in parsed_field(parsed, "reward_terms") if term.source == "judge"}
    assert judges.keys() == {"canon", "delivery", "clarity", "request_met"}
    assert judges["canon"].unless == "canon_off"
    assert judges["clarity"].unless == "clarity_off"
    assert {(term.max_concurrency, term.request_timeout) for term in judges.values()} == {(4, 90)}


def test_must_not_contain_ignores_chat_on_writing_tasks(play):
    env, step = play(
        files={"scene.md": "The crimson lantern swung."},
        payload={"deterministic_checks": {"must_not_contain": ["crimson"]}},
    )
    step(
        tool_calls=[
            _tool("read", "r1", path="scene.md"),
            _tool("edit", "e1", path="scene.md", old="crimson", new="brass"),
            _tool("conversation_end", "end", reason="Done."),
        ]
    )
    done = step("I removed the word crimson from scene.md.")
    assert done.done and env._grade_episode(done.trajectory).objective == 1.0
    assert env.rollout_metrics(done.trajectory)["outcome/deterministic_checks_ok"] == 1.0


def test_priority_paths_reads_seed_bind_target_paths():
    payload = {
        "pen_scope": {"mode": "span_local", "path": "./chapters/ch2.md"},
        "seed": {"bind": {"target_paths": ["chapters/ch1.md", "chapters/ch2.md"]}},
        "requires": ["kb/world.md"],
    }
    assert _priority_paths(payload) == ["chapters/ch2.md", "chapters/ch1.md", "kb/world.md"]


def test_compaction_accounts_for_tool_schemas_and_message_to():
    schemas = [{"type": "function", "function": {"name": "read", "description": "x" * 1600}}]
    assert schema_tokens(schemas) > 400
    compaction = Compaction(prompt_tokens=500, keep_recent_tokens=0)
    history = [
        (0, Message.user("Start. " + "y" * 400)),
        (
            1,
            Message.assistant(
                "",
                tool_calls=[_tool("message", "m1", to=["editor"], text="Keep the harbor quiet.")],
            ),
        ),
        (2, Message.assistant("Noted.")),
    ]
    assert compaction.plan("writer", "Brief", None, history, next_index=3, carry_reasoning=False) is None
    plan = compaction.plan(
        "writer",
        "Brief",
        None,
        history,
        next_index=3,
        carry_reasoning=False,
        tool_schemas=schemas,
    )
    assert plan is not None
    assert plan.current_prompt_tokens > 500
    assert plan.keep_from == 2
    assert "- assistant (message ['editor']): Keep the harbor quiet." in plan.fallback_summary


def test_compaction_keeps_newest_turn_large_reads_intact():
    compaction = Compaction(prompt_tokens=16384 - 6144, keep_recent_tokens=8192)
    ch1 = "Chapter 1 text. " * 1400  # ~22.4k chars
    ch2 = "Chapter 2 text. " * 1400  # ~22.4k chars
    history = [
        (0, Message.user("Please revise chapters 1 and 2.")),
        (
            1,
            Message.assistant(
                "",
                tool_calls=[
                    _tool("read", "r1", path="ch1.md"),
                    _tool("read", "r2", path="ch2.md"),
                ],
            ),
        ),
        (2, Message.tool(json.dumps({"ok": True, "path": "ch1.md", "text": ch1}), tool_call_id="r1", name="read")),
        (3, Message.tool(json.dumps({"ok": True, "path": "ch2.md", "text": ch2}), tool_call_id="r2", name="read")),
    ]
    plan = compaction.plan("writer", "Brief", None, history, next_index=4, carry_reasoning=False)
    assert plan is not None
    assert plan.keep_from == 1
    kept = [msg for idx, msg in history if idx >= plan.keep_from]
    rendered = Compaction.render(plan.to_snapshot(), kept)
    assert any(ch1 in msg.content for msg in rendered if msg.role == "tool")
    assert any(ch2 in msg.content for msg in rendered if msg.role == "tool")


def test_world_gate_depth_and_min_words_override(play):
    env, step = play("build_world", payload={"init_depth": "minimal"})
    text = " ".join(f"word{i}" for i in range(520))
    step(
        tool_calls=[
            _tool("write", "w1", path="kb/world.md", text=text),
            _tool("conversation_end", "end", reason="Done."),
        ]
    )
    done = step("Minimal world ready.")
    assert env._grade_episode(done.trajectory).objective == 1.0

    env2, step2 = play("build_world", world_gate_min_words=850)
    notes = " ".join(f"note{i}" for i in range(120))
    scene = '"Here," said Gabby. ' + " ".join(f"word{i}" for i in range(510))
    step2(
        tool_calls=[
            *[
                _tool("write", path, path=path, text=notes)
                for path in ("kb/world.md", "kb/people.md", "kb/timeline.md")
            ],
            _tool("write", "scene", path=OPENING_SCENE, text=scene),
            _tool("conversation_end", "end", reason="Done."),
        ]
    )
    done2 = step2("Rich world with overridden min_words.")
    assert env2._grade_episode(done2.trajectory).objective == 1.0


def test_rebuild_kb_passes_when_live_author_ends_conversation(isolated_registry, monkeypatch):
    async def fake_chat(client, **kwargs):
        tc = SimpleNamespace(
            id="call_end",
            function=SimpleNamespace(name="conversation_end", arguments='{"reason": "Looks complete."}'),
        )
        msg = SimpleNamespace(content="", tool_calls=[tc])
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")])

    monkeypatch.setattr("recipes.writing_assistant.live_author.chat_completion", fake_chat)
    register_writing_assistant()
    task = Task(
        "test/rebuild-live",
        "situations",
        "rebuild_kb",
        "train",
        payload={
            "request": "Rebuild the KB from the manuscript.",
            "max_turns": 8,
            "actors": {
                "author": {"cast": "scripted"},
                "writer": {"cast": "subject", "brief": "You are the writer."},
            },
        },
    )
    files = {"manuscript/chapter-001.md": "A ferry arrived at Alder Quay."}
    ctx = {
        "task": json.dumps(asdict(task)),
        "files": json.dumps(files),
        "file_revs": json.dumps({"manuscript/chapter-001.md": 1}),
        "file_acl": '{"held/": []}',
        "task_id": "test/rebuild-live",
        "split": "train",
        "initial_state": "story",
    }
    env = build_environment(
        "writing_assistant",
        {
            "counterpart_url": "http://localhost:9999/v1",
            "counterpart_model": "fake-author",
            "live_author": True,
            "live_author_meld_best_of": 1,
        },
    )
    env._live_author_client = object()

    async def run():
        ids, _ = await env.reset_async([task.payload["request"]], [ctx])
        await env.step_async(
            ids,
            [""],
            [
                {
                    "tool_calls": [
                        _tool("write", "notes", path="kb/people.md", text=" ".join(f"note{i}" for i in range(30)))
                    ]
                }
            ],
        )
        (done,) = await env.step_async(ids, ["I rebuilt the KB notes."], [{}])
        return done

    done = asyncio.run(run())
    assert done.done and not done.truncated
    assert env._grade_episode(done.trajectory).objective == 1.0
    metrics = env.rollout_metrics(done.trajectory)
    assert metrics["episode/live_author_wall_s"] >= 0.0
    assert isinstance(LiveAuthorSession, type)


def test_order_jsonl_longest_first(tmp_path):
    rows = [
        {
            "task_id": "short",
            "task": json.dumps({"payload": {"context_estimate": {"expected_rollout_tokens": 1200}}}),
            "files": json.dumps({"a.md": "x" * 100}),
        },
        {
            "task_id": "long",
            "task": json.dumps({"payload": {"context_estimate": {"expected_rollout_tokens": 9000}}}),
            "files": json.dumps({"a.md": "x" * 50}),
        },
        {
            "task_id": "fallback_medium",
            "task": json.dumps({"payload": {}}),
            "files": json.dumps({"a.md": "x" * 12000}),
        },
    ]
    src = tmp_path / "in.jsonl"
    dst = tmp_path / "out.jsonl"
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert order_jsonl_longest_first(src, dst) == 3
    ordered = [json.loads(line)["task_id"] for line in dst.read_text(encoding="utf-8").splitlines()]
    assert ordered == ["long", "fallback_medium", "short"]


@pytest.mark.parametrize("reasoning_effort", ["low", None])
def test_live_author_defaults_max_tokens_and_reasoning_effort(monkeypatch, reasoning_effort):
    captured: list[dict] = []

    async def fake_chat(client, **kwargs):
        captured.append(kwargs)
        tc = SimpleNamespace(
            id="call_msg",
            function=SimpleNamespace(name="message", arguments='{"text": "Tighten the opening."}'),
        )
        msg = SimpleNamespace(content="", tool_calls=[tc])
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")])

    monkeypatch.setattr("recipes.writing_assistant.live_author.chat_completion", fake_chat)
    episode = Episode("live-test", "live-test", "situations", "train")
    episode.state["converse"] = {"ended": None}
    session = LiveAuthorSession(
        client=object(),
        model="zai-org/GLM-5.3-Flash",
        actor="author",
        system_prompt="You are the author.",
        meld_best_of=1,
        reasoning_effort=reasoning_effort,
    )
    reply = asyncio.run(session.reply(episode, "Here is the draft."))
    assert reply == "Tighten the opening."
    assert len(captured) == 1
    assert captured[0]["max_tokens"] == 4096
    if reasoning_effort:
        assert captured[0]["reasoning_effort"] == reasoning_effort
    else:
        assert "reasoning_effort" not in captured[0]


def test_run_hf_job_effective_config_and_model_resolution(tmp_path, monkeypatch):
    parser = run_hf_job.build_parser()
    parsed_args = parser.parse_args(["--dataset", "/data/custom-train.jsonl"])
    assert parsed_args.max_batch_size == 24
    assert parsed_args.max_model_len == 32768
    assert parsed_args.dataset == "/data/custom-train.jsonl"

    local_model_dir = tmp_path / "local-model"
    local_model_dir.mkdir()
    assert run_hf_job._resolve_model_path(str(local_model_dir)) == str(local_model_dir.resolve())

    fake_snapshot = tmp_path / "hub-snapshot"
    fake_snapshot.mkdir()
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda repo_id: str(fake_snapshot))
    resolved = run_hf_job._resolve_model_path("thinkingmachines/Inkling-2-Mini")
    assert resolved == str(fake_snapshot)

    base_cfg = {
        "model_name_or_path": "thinkingmachines/Inkling-2-Mini",
        "dataset": ["/tmp/writing-assistant-train.jsonl"],
        "max_train_row_tokens": 16384,
    }
    output_dir = tmp_path / "run-out"
    effective_path = run_hf_job._write_effective_config(
        base_cfg,
        output_dir,
        resolved_model=resolved,
        dataset="/data/custom-train.jsonl",
    )
    assert effective_path == output_dir / "log" / "effective_config.yaml"
    effective_cfg = run_hf_job._load_yaml_config(effective_path)
    assert effective_cfg["model_name_or_path"] == str(fake_snapshot)
    assert effective_cfg["dataset"] == ["/data/custom-train.jsonl"]
    assert effective_cfg["max_train_row_tokens"] == 16384
    assert base_cfg["dataset"] == ["/tmp/writing-assistant-train.jsonl"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
