#!/usr/bin/env python
"""A pi image stays attached to its native tool reply through the next request and record."""

import base64
import io
import json
from dataclasses import asdict

import pytest
from PIL import Image

from halo.environments.episodes.messages import Message
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.engine_wire import build_payload
from halo.environments.rollouts.eval_runner import serialize_trajectory
from halo.environments.sandbox.local import LocalSession, LocalSubprocessSandbox
from halo.environments.sandbox.workspace import Workspace
from halo.environments.tools.pi import build_pi_tools
from scripts.environments import workspace_tasks
from scripts.environments.morphometry import environment as morphometry
from scripts.environments.morphometry.curriculum import build_split


@pytest.mark.parametrize(("suffix", "image_format"), [(".png", "PNG"), (".jpg", "JPEG")])
def test_pi_read_image_survives_native_tool_reply(tmp_path, suffix, image_format):
    path = tmp_path / f"swatch{suffix}"
    Image.new("RGB", (128, 64), color="red").save(path, format=image_format)
    session = LocalSession(Workspace(str(tmp_path)), LocalSubprocessSandbox())
    registry = build_pi_tools(lambda: session, image_max_edge=64)
    env = NativeToolUseEnvironment(tool_registry=registry, max_observation_chars=8)
    episodes, _ = env.reset(["Read the swatch."])
    (step,) = env.step(
        episodes,
        [""],
        [
            {
                "tool_calls": [
                    {
                        "id": "read-1",
                        "type": "function",
                        "function": {"name": "read", "arguments": {"path": path.name}},
                    }
                ]
            }
        ],
    )
    request = build_payload(step.observation, RolloutConfig(), tools=env.get_tools_schema())
    record = json.loads(json.dumps(serialize_trajectory(step.trajectory)))
    tool = request["messages"][-1]
    assert tool == Message.from_dict(record["messages"][-1]).to_dict()
    assert tool["role"] == "tool" and tool["tool_call_id"] == "read-1"
    text, image = tool["content"]
    assert text["text"].startswith("Read ima\n…[truncated")
    url = image["image_url"]["url"]
    with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1], validate=True))) as decoded:
        assert decoded.size == (64, 32)
        assert decoded.format == image_format
    assert request["tools"] and request["messages"][0]["content"] == "Read the swatch."


def test_pi_image_reply_keeps_pending_bash_notice(tmp_path, monkeypatch):
    Image.new("RGB", (8, 8), color="red").save(tmp_path / "swatch.png")
    task = next(build_split(0, "train"))
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text(json.dumps(asdict(task)) + "\n", encoding="utf-8")
    monkeypatch.setattr(workspace_tasks, "BubblewrapSandbox", LocalSubprocessSandbox)
    env = morphometry.MorphometryEnvironment(str(tasks_path))
    try:
        (episode_id,), _ = env.reset(["Read the swatch."], [{"id": task.id}])
        session = LocalSession(Workspace(str(tmp_path)), env.sandbox)
        monkeypatch.setattr(
            session,
            "shell_notices",
            lambda: [
                {
                    "bash_id": "b-01234567",
                    "status": "exited",
                    "returncode": 0,
                    "duration": 1,
                    "cpu_limit_message": "",
                }
            ],
            raising=False,
        )
        env._sessions[episode_id] = session
        call = {"id": "read-1", "function": {"name": "read", "arguments": {"path": "swatch.png"}}}
        (step,) = env.step([episode_id], [""], [{"tool_calls": [call]}])
        reply = step.observation[-1]
        assert reply["role"] == "tool" and reply["tool_call_id"] == "read-1"
        text, image, notice = reply["content"]
        assert text["type"] == "text"
        assert image["image_url"]["url"].startswith("data:image/png;base64,")
        assert notice["type"] == "text" and "Background bash b-01234567 exited" in notice["text"]
    finally:
        env.close()


def test_local_and_byte_image_parts_snapshot_and_remote_is_refused(tmp_path):
    path = tmp_path / "swatch.png"
    Image.new("RGB", (16, 16)).save(path)
    image_bytes = path.read_bytes()
    path_message = Message.user([{"type": "image", "path": str(path)}])
    path.unlink()
    inline_message = Message.user([{"type": "image", "image": image_bytes}])
    assert path_message.to_dict() == inline_message.to_dict()
    assert Message.from_dict({"role": "tool", "content": "old result"}).content == "old result"
    with pytest.raises(ValueError, match="local file"):
        Message.user([{"type": "image_url", "image_url": {"url": "https://example.com/swatch.png"}}])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
