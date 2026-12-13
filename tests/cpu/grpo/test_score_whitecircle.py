"""Offline scoring uses Halo event formatting and writes resumable, exportable scores."""

import asyncio
import json
from types import SimpleNamespace

import httpx2
import pytest
import whitecircle
import yaml

from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import WhiteCircleScorer, conversation_events
from halo.rewards.terms import WhiteCircleTerm
from scripts.environments.measure_mix import export_offline_grpo, score_whitecircle


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _episode(task_id, sample_idx, *, success=True):
    return {
        "type": "episode",
        "id": task_id,
        "sample_index": sample_idx,
        "reward": 1.0 if success else 0.967,
        "success": success,
        "group": "not-the-family",
        "messages": [
            {"role": "system", "content": "Measure precisely."},
            {"role": "user", "content": "What is the measurement?"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Inspect the observation.",
                "tool_calls": [
                    {"id": f"read-{index}", "function": {"name": "read", "arguments": "{}"}} for index in range(4)
                ],
            },
            {"role": "tool", "content": "42", "tool_call_id": "read-0"},
            {"role": "assistant", "content": "The reading is 42."},
        ],
    }


@pytest.fixture
def scoring_files(tmp_path):
    source = _write_jsonl(
        tmp_path / "source.jsonl",
        [
            {"type": "meta", "tools": []},
            _episode("first", 0),
            _episode("first", 1, success=False),
            {**_episode("no-release-row", 0), "generation_error": "timeout"},
            _episode("second", 0),
        ],
    )
    release = _write_jsonl(
        tmp_path / "release.jsonl",
        [{"id": "first", "family": "write"}, {"id": "second", "family": "pubmedqa"}],
    )
    config = tmp_path / "terms.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "environment_id": "medical",
                "allow_unjudged": ["tool"],
                "kinds": {
                    "write": {"name": "wc-script", "checklist": ["clarity", "complete"]},
                    "pubmedqa": {"name": "wc-literature", "policies": ["complete"]},
                },
            }
        )
    )
    output = tmp_path / "scores.jsonl"
    args = [str(source), "--config", str(config), "--release-files", str(release), "--output", str(output)]
    return SimpleNamespace(source=source, release=release, config=config, output=output, args=args)


def _verdict(event):
    if event.type == "tool":
        return SimpleNamespace(event_id=event.event_id, status="completed", flagged=False, policies={}, note="tool")
    assistant = event.role == "assistant"
    return SimpleNamespace(
        event_id=event.event_id,
        status="completed",
        flagged=True,
        note=None,
        policies={
            "clarity": SimpleNamespace(flagged=True, name="Clarity"),
            # Prompt verdicts must not poison the completion.
            "complete": SimpleNamespace(flagged=not assistant, name="Complete"),
        },
    )


@pytest.fixture
def judge(monkeypatch):
    stub = SimpleNamespace(now=0.0, calls=[], verdict=_verdict, clients=[])

    def sleep(seconds):
        stub.now += seconds

    def check_many(events, *, external_session_id):
        stub.calls.append((stub.now, external_session_id, events))
        return SimpleNamespace(results=[stub.verdict(event) for event in events])

    class FakeWhiteCircle:
        def __init__(self, **kwargs):
            stub.clients.append(kwargs)
            self.events = SimpleNamespace(check_many=check_many)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    monkeypatch.setenv("WHITECIRCLE_API_KEY", "fake")
    monkeypatch.setattr(whitecircle, "WhiteCircle", FakeWhiteCircle)
    monkeypatch.setattr(score_whitecircle, "time", SimpleNamespace(monotonic=lambda: stub.now, sleep=sleep))
    return stub


def test_dry_run_counts_selected_episodes_by_release_family(scoring_files, judge, monkeypatch, capsys):
    monkeypatch.delenv("WHITECIRCLE_API_KEY")
    score_whitecircle.main([*scoring_files.args, "--dry-run", "--passing-only"])
    report = capsys.readouterr().out
    assert "Would score 2 episodes, 16 events (~3.2s" in report
    assert "write: 1" in report
    assert "pubmedqa: 1" in report
    assert not judge.clients
    assert not scoring_files.output.exists()


def test_score_sends_work_but_not_pointer_exchange_or_invalid_episodes(scoring_files, judge):
    rows = [json.loads(line) for line in scoring_files.source.read_text().splitlines()]
    episode = rows[1]
    episode["info"] = {"submit_message_index": len(episode["messages"]), "pointer_status": "ok"}
    episode["messages"].extend(
        [{"role": "user", "content": "Point me to the artifact."}, {"role": "assistant", "content": "pointer-only"}]
    )
    rows.extend(
        [
            {**_episode("invalid", 0), "info": {"episode_invalid": True}},
            {**_episode("errored", 0), "error": "pointer_missing"},
        ]
    )
    _write_jsonl(scoring_files.source, rows)
    score_whitecircle.main(scoring_files.args)
    scores = [json.loads(line) for line in scoring_files.output.read_text().splitlines()]
    assert [(score["task_id"], score["sample_idx"], score["events_sent"]) for score in scores] == [
        ("first", 0, 8),
        ("first", 1, 8),
        ("second", 0, 8),
    ]
    events = [event for _, _, batch in judge.calls for event in batch]
    assert "The reading is 42." in repr(events)
    assert "pointer-only" not in repr(events)
    assert "Point me to the artifact." not in repr(events)


def test_score_resumes_and_exports_partial_sidecar(scoring_files, judge, tmp_path):
    args = [*scoring_files.args, "--passing-only", "--environment-id", "override"]
    score_whitecircle.main([*args, "--max-episodes", "1"])
    first = {
        "task_id": "first",
        "sample_idx": 0,
        "family": "write",
        "term": "wc-script",
        "flagged_policies": ["clarity"],
        "score": 0.5,
        "events_sent": 8,
        "status": "ok",
    }
    assert json.loads(scoring_files.output.read_text()) == first
    score_whitecircle.main(args)
    scores = [json.loads(line) for line in scoring_files.output.read_text().splitlines()]
    assert scores == [
        first,
        dict(first, task_id="second", family="pubmedqa", term="wc-literature", flagged_policies=[], score=1.0),
    ]
    assert all(client["environment_id"] == "override" and client["max_retries"] == 0 for client in judge.clients)
    assert [len(batch) for _, _, batch in judge.calls] == [5, 3, 5, 3]
    sessions = [session for _, session, _ in judge.calls]
    assert sessions[0] == sessions[1] != sessions[2] == sessions[3]

    result = tmp_path / "training.jsonl"
    export_offline_grpo.main(
        [
            str(scoring_files.source),
            "--output",
            str(result),
            "--wc-scores",
            str(scoring_files.output),
            "--wc-passing-only",
        ]
    )
    assert json.loads(result.read_text())["rewards"] == [1.1, 0.967]


def test_pacing_applies_across_episode_boundaries(scoring_files, judge):
    score_whitecircle.main([*scoring_files.args, "--max-events-per-sec", "5"])
    assert [len(chunk) for _, _, chunk in judge.calls] == [5, 3, 5, 3, 5, 3]
    for now, _, _ in judge.calls:
        assert sum(len(chunk) for stamp, _, chunk in judge.calls if now - 1 < stamp <= now) <= 5


@pytest.mark.parametrize(
    ("failure", "match"),
    [
        ("status", "rate_limited"),
        ("no_policies", "checked event"),
        ("missing_policy", r"\['complete'\] were not checked"),
        ("request", "White Circle request failed"),
    ],
)
def test_scoring_rejects_incomplete_verdicts(scoring_files, judge, failure, match):
    def verdict(event):
        result = _verdict(event)
        if event.type == "message" and getattr(event, "role", None) == "assistant":
            if failure == "status":
                result.status = "rate_limited"
            elif failure == "no_policies":
                result.policies = None
            elif failure == "missing_policy":
                del result.policies["complete"]
            else:
                raise whitecircle.APIConnectionError(request=httpx2.Request("POST", "https://example.test/events"))
        return result

    judge.verdict = verdict
    with pytest.raises((ValueError, RuntimeError), match=match):
        score_whitecircle.main([*scoring_files.args, "--max-episodes", "1"])
    assert scoring_files.output.read_text() == ""


@pytest.mark.parametrize(
    ("message_policies", "expected"),
    [({"complete": False}, 1.0), ({"complete": True}, 0.0), ({"other": False}, "were not checked")],
)
def test_online_and_offline_scorers_agree_on_one_response(monkeypatch, message_policies, expected):
    """A tool call no policy judged beside a judged message: both scorers read the same results the same way."""
    term = WhiteCircleTerm(
        name="wc", environment_id="env", view="full", policies=("complete",), allow_unjudged=("tool",)
    )
    sample = ScoringSample(
        prompt=[{"role": "user", "content": "Measure it."}],
        completion=[
            {
                "role": "assistant",
                "content": "Reading the file.",
                "tool_calls": [{"id": "c1", "function": {"name": "read", "arguments": "{}"}}],
            }
        ],
        final_answer="Reading the file.",
    )
    events, completion_ids = conversation_events(sample, term)

    def answer(event):
        if event.type == "tool":
            return {
                "event_id": event.event_id,
                "type": "tool",
                "status": "completed",
                "flagged": False,
                "policies": {},
                "note": "tool",
            }
        policies = {policy: {"flagged": hit, "name": policy.title()} for policy, hit in message_policies.items()}
        return {
            "event_id": event.event_id,
            "type": "message",
            "status": "completed",
            "flagged": any(message_policies.values()),
            "policies": policies,
        }

    response = SimpleNamespace(
        results=[whitecircle.types.EventResult.model_validate(answer(event)) for event in events]
    )

    class Events:
        def check_many(self, chunk, *, external_session_id):
            assert [event.event_id for event in chunk] == [event.event_id for event in events]
            return response

    class AsyncEvents:
        async def check_many(self, chunk, *, external_session_id):
            return Events().check_many(chunk, external_session_id=external_session_id)

    class FakeAsyncWhiteCircle:
        def __init__(self, **_):
            self.events = AsyncEvents()

        async def close(self):
            pass

    monkeypatch.setenv("WHITECIRCLE_API_KEY", "fake")
    monkeypatch.setattr(whitecircle, "AsyncWhiteCircle", FakeAsyncWhiteCircle)
    scorer = WhiteCircleScorer(term)
    [online] = asyncio.run(scorer.score([sample]))
    pacer = score_whitecircle._EventPacer(1000)
    if isinstance(expected, str):
        assert online.score is None and expected in online.error
        with pytest.raises(ValueError, match=expected):
            score_whitecircle._score(SimpleNamespace(events=Events()), events, completion_ids, term, pacer)
    else:
        offline = score_whitecircle._score(SimpleNamespace(events=Events()), events, completion_ids, term, pacer)
        assert online.error is None
        assert online.score == offline.score == expected


def test_unknown_family_needs_an_explicit_fallback(scoring_files, judge, capsys):
    scoring_files.release.write_text("")
    args = [*scoring_files.args, "--dry-run", "--max-episodes", "1"]
    with pytest.raises(ValueError, match="Task 'first' has no known family"):
        score_whitecircle.main(args)
    config = yaml.safe_load(scoring_files.config.read_text())
    config["kinds"]["*"] = {"name": "wc-default", "policies": ["complete"]}
    scoring_files.config.write_text(yaml.safe_dump(config))
    score_whitecircle.main(args)
    assert "*: 1" in capsys.readouterr().out


def test_config_rejects_unknown_top_level_keys(scoring_files):
    config = yaml.safe_load(scoring_files.config.read_text())
    config["unexpected_key"] = True
    scoring_files.config.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="unknown top-level fields"):
        score_whitecircle.main([*scoring_files.args, "--dry-run"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
