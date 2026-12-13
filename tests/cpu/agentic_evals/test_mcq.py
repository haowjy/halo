"""Regression checks for exact-choice grading and evaluation records."""

import io
import json
import sys
from threading import Barrier

import pytest

from scripts.environments.evals import mcq, runtime, suite


def test_scoring_filters_out_of_scope_items_and_counts_invalid_answers(tmp_path, monkeypatch):
    rows = [
        {"id": "good", "question": "What is the midpoint?", "ideal": "Five", "distractors": ["One", "Two"]},
        {"id": "bad-format", "question": "Which is even?", "ideal": "Two", "distractors": ["Three", "Five"]},
        {"id": "out-of-scope", "question": "Viral vector", "ideal": "Yes", "distractors": ["No"]},
    ]
    monkeypatch.setattr(mcq, "_read_rows", lambda *_: rows)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "suite",
            "--bench",
            mcq.BIX,
            "--output-root",
            str(tmp_path),
            "--endpoint",
            "http://localhost/v1",
            "--model",
            "fixture",
            "--run-name",
            "regression",
            "--max-workers",
            "2",
        ],
    )
    overlap = Barrier(2, timeout=5)

    def reply(request, *, timeout):
        prompt = json.loads(request.data)["messages"][0]["content"]
        overlap.wait()
        if "midpoint" in prompt:
            letter = next(line[1] for line in prompt.splitlines() if line.endswith(" Five"))
            answer = f"<answer>{letter}</answer>"
        else:
            answer = "The answer is probably two."
        result = {"choices": [{"message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}]}
        return io.BytesIO(json.dumps(result).encode())

    monkeypatch.setattr(runtime, "urlopen", reply)
    assert suite.main() == 0
    out = tmp_path / mcq.BIX / "regression"
    summary = json.loads((out / "summary.json").read_text())
    responses = [json.loads(line) for line in (out / "responses.jsonl").read_text().splitlines()]
    assert sorted(row["request"] for row in responses) == [1, 2]
    assert summary["requests_observed"] == 2
    assert summary["request_errors_observed"] == 0
    assert (summary["episodes"], summary["passed"], summary["accuracy"]) == (2, 1, 0.5)
    assert summary["benchmark_details"]["excluded_ids"] == ["out-of-scope"]
    assert summary["agent_health"]["unparsed_answers"] == 1
    scored = [json.loads(line) for line in (out / "episodes.jsonl").read_text().splitlines()]
    assert [row["passed"] for row in scored] == [True, False]
    assert scored[0]["messages"][0]["content"].startswith(rows[0]["question"])
    assert scored[1]["messages"][-1] == {"role": "assistant", "content": "The answer is probably two."}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
