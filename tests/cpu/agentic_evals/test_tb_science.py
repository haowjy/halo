#!/usr/bin/env python
"""Offline checks for Harbor task selection, episodes, and grading."""

import io
import json
import subprocess
import sys
from pathlib import Path

import huggingface_hub
import pytest

from scripts.environments.evals import runtime, suite, tb_science


@pytest.fixture
def tasks(tmp_path, monkeypatch):
    paths = (
        "tasks/life-sciences/medicine/zeta",
        "tasks/earth-sciences/geosciences/alpha",
        "tasks/life-sciences/biology/beta",
    )
    monkeypatch.setattr(tb_science, "TASK_PATHS", paths)
    for path in (*paths, "tasks/life-sciences/biology/unreviewed"):
        task = tmp_path / path
        for context in ("environment", "tests"):
            (task / context).mkdir(parents=True)
            (task / context / "Dockerfile").write_text("fixture")
        (task / "tests" / "test.sh").write_text("fixture")
        (task / "instruction.md").write_text(f"Create /app/result.csv for {task.name}.")
        (task / "task.toml").write_text(
            'schema_version = "1.0"\nartifacts = ["/app/result.csv"]\n'
            "[environment]\ncpus = 2\nmemory_mb = 4096\ngpus = 0\nbuild_timeout_sec = 30\n"
            '[verifier]\nenvironment_mode = "separate"\ntimeout_sec = 40\n'
        )
    return tmp_path


def test_selects_only_screened_paths_before_limit(tasks):
    assert [path.name for path in tb_science.select_paths(None, None)] == ["alpha", "beta", "zeta"]
    assert [path.name for path in tb_science.select_paths("life-sciences", 1)] == ["beta"]
    with pytest.raises(ValueError, match="domain"):
        tb_science.select_paths("unknown", None)
    task = tb_science.read_task(tasks, tb_science.select_paths(None, 1)[0])
    assert task.path == tasks / "tasks" / "earth-sciences" / "geosciences" / "alpha"
    assert task.artifacts == ("/app/result.csv",)
    assert task.instruction == "Create /app/result.csv for alpha."


@pytest.mark.parametrize(("reward", "test_exit", "passed"), [(b"1.0", 0, True), (b"0.0", 1, False), (b"", 2, None)])
def test_suite_records_mock_episode(tasks, monkeypatch, reward, test_exit, passed):
    def download(repo_id, *, repo_type, revision, token, local_dir, allow_patterns):
        assert repo_id == "harborframework/terminal-bench-science"
        assert repo_type == "dataset" and token is False
        assert revision == "3fa37d3e709a156f5e61e0c6f03d110362172a12"
        assert local_dir == tasks / "cache" / "tb-science" / revision
        assert allow_patterns == [
            f"tasks/life-sciences/biology/beta/{name}"
            for name in ("task.toml", "instruction.md", "environment/*", "tests/*")
        ]
        return str(tasks)

    def endpoint(request, *, timeout):
        assert request.full_url == "http://localhost/v1/chat/completions"
        payload = json.loads(request.data)
        assert payload["model"] == "fixture"
        assert payload["tools"][0]["function"]["name"] == "bash"
        if payload["messages"][-1]["role"] == "user":
            assert payload["messages"][-1]["content"] == "Create /app/result.csv for beta."
            message = {
                "role": "assistant",
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "call_write",
                        "function": {"name": "bash", "arguments": '{"command":"printf x > /app/result.csv"}'},
                    }
                ],
            }
            finish = "tool_calls"
        else:
            assert payload["messages"][-1] == {
                "role": "tool",
                "tool_call_id": "call_write",
                "content": "Exit code: 0\nwrote result",
            }
            message = {"role": "assistant", "content": "Done."}
            finish = "stop"
        return io.BytesIO(
            json.dumps(
                {
                    "choices": [{"message": message, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 14, "completion_tokens": 3, "total_tokens": 17},
                }
            ).encode()
        )

    containers = {}

    def docker(args, *, timeout, check=True, input=None):
        stdout, status = "", 0
        operation = args[0]
        if operation == "build":
            stdout = "sha256:" + Path(args[-1]).name
        elif operation == "run":
            assert "--network=none" in args and "--pull=never" in args
            assert not any(arg.startswith(("-v", "--mount", "--gpus")) for arg in args)
            stdout = args[args.index("--name") + 1]
            containers[stdout] = next(arg for arg in args if arg.startswith("sha256:"))
        elif operation == "exec":
            container = args[2] if "-i" in args else args[1]
            if args[-1] == "printf x > /app/result.csv":
                assert containers[container] == "sha256:environment"
                stdout = "wrote result"
            elif args[-1] == "/logs/verifier/reward.txt":
                assert containers[container] == "sha256:tests"
                stdout = reward.decode()
                status = int(not reward)
            elif args[-1] == "/tests/test.sh":
                assert containers[container] == "sha256:tests"
                status = test_exit
            elif args[-1] == "/app/result.csv":
                if "-i" in args:
                    assert containers[container] == "sha256:tests"
                    assert input == b"x"
                else:
                    assert containers[container] == "sha256:environment"
                    stdout = "x"
            else:
                pytest.fail(f"unexpected container exec: {args}")
        else:
            assert operation == "rm"
            del containers[args[-1]]
        return subprocess.CompletedProcess(args, status, stdout.encode(), b"")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    monkeypatch.setattr(tb_science, "_docker", docker)
    monkeypatch.setattr(runtime, "urlopen", endpoint)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "suite",
            "--bench",
            "terminal-bench-science",
            "--tb-science-domain",
            "life-sciences",
            "--limit",
            "1",
            "--endpoint",
            "http://localhost/v1",
            "--model",
            "fixture",
            "--run-name",
            "test",
            "--output-root",
            str(tasks),
        ],
    )

    assert suite.main() == int(passed is None)
    assert not containers
    output = tasks / "terminal-bench-science" / "test"
    summary = json.loads((output / "summary.json").read_text())
    if passed is None:
        assert summary["status"] == "incomplete"
        assert "verifier did not produce a binary reward" in summary["error"]
        assert summary["episodes"] == 0
        assert not (output / "episodes.jsonl").exists()
        return
    episode = json.loads((output / "episodes.jsonl").read_text())
    assert summary["benchmark_version"].endswith("3fa37d3e709a156f5e61e0c6f03d110362172a12")
    assert summary["episodes"] == 1
    assert episode["passed"] is passed
    assert episode["domain"] == "life-sciences"
    assert episode["health"]["turns"] == 2
    assert episode["health"]["tool_calls"] == 1
    assert episode["wall_seconds"] >= 0
    assert episode["messages"][3]["content"].endswith("wrote result")
    assert episode["messages"][4]["content"] == "Done."


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
