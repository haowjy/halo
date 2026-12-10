"""Tests for colocated single-GPU /sleep + /wake rollout server lifecycle and run_hf_job wiring."""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import requests
import torch
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from recipes.writing_assistant import run_hf_job

pytestmark = pytest.mark.cpu


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextmanager
def _live_power_server(*, fail_sleep: bool = False):
    """Run a local FastAPI/Uvicorn rollout-server stub that records power, adapter, and chat events."""
    events: list[str] = []
    state = {"asleep": False, "adapters": []}
    app = FastAPI()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/wake")
    def wake() -> dict[str, str]:
        events.append("wake")
        state["asleep"] = False
        return {"status": "ok"}

    @app.post("/sleep")
    def sleep(body: dict[str, Any] | None = None) -> dict[str, str]:
        if fail_sleep:
            raise HTTPException(500, "simulated sleep OOM")
        assert body is None or body.get("level") == 1
        events.append("sleep")
        state["asleep"] = True
        return {"status": "ok"}

    @app.post("/v1/load_lora_adapter")
    def load_adapter(body: dict[str, Any]) -> dict[str, str]:
        if state["asleep"]:
            raise HTTPException(503, "server is sleeping")
        events.append("load_adapter")
        state["adapters"].append(body["lora_name"])
        return {"status": "ok"}

    @app.post("/v1/unload_lora_adapter")
    def unload_adapter(body: dict[str, Any]) -> dict[str, str]:
        events.append("unload_adapter")
        return {"status": "ok"}

    @app.post("/v1/chat/completions")
    def chat(body: dict[str, Any]) -> dict[str, Any]:
        if state["asleep"]:
            raise HTTPException(503, "Rollout server is sleeping; call POST /wake before retrying.")
        events.append("chat")
        return {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "model": body.get("model", "stub"),
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "ok"},
                }
            ],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
        }

    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 10.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.01)
    assert server.started, "Local uvicorn stub failed to start"
    try:
        yield url, events, state
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


class _TinyProjModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def _make_minimal_trainer(
    server_url: str,
    *,
    colocated_rollout_sleep: bool,
    events: list[str],
) -> DistributedAsyncEnvironmentalGRPOTrainer:
    trainer = DistributedAsyncEnvironmentalGRPOTrainer.__new__(DistributedAsyncEnvironmentalGRPOTrainer)
    trainer.async_config = AsyncRolloutConfig(
        rollout_backend="transformers",
        rollout_server_url=server_url,
        rollout_adapter_sync=True,
        rollout_adapter_dir="/tmp/test-colocated-adapters",
        enable_prefetch=False,
        colocated_rollout_sleep=colocated_rollout_sleep,
        rollout_connection_timeout=15.0,
    )
    trainer._init_async_state()
    trainer.accelerator = SimpleNamespace(device=torch.device("cpu"), is_main_process=True)
    trainer.state = SimpleNamespace(global_step=0)
    trainer.args = SimpleNamespace(report_to=[])
    trainer._weight_sync_group_formed = True
    trainer._phase_timers = SimpleNamespace(span=lambda *_args, **_kwargs: _noop_ctx())
    trainer._routing_injector = None
    trainer._tool_call_watch = None
    trainer._group_random_effort = False
    trainer._rollout_backend = "transformers"
    trainer._rollout_weight_precision = "bf16"

    base = _TinyProjModel()
    peft_cfg = LoraConfig(r=4, lora_alpha=4, target_modules=["proj"], bias="none")
    model = get_peft_model(base, peft_cfg)
    orig_to = model.to

    def tracked_to(*args: Any, **kwargs: Any):
        target = str(args[0]) if args else str(kwargs.get("device", ""))
        if not trainer._trainer_model_offloaded and target == "cpu":
            events.append("trainer_offload")
        elif trainer._trainer_model_offloaded:
            events.append("trainer_reload")
        return orig_to(*args, **kwargs)

    model.to = tracked_to  # type: ignore[method-assign]
    trainer.model = model
    trainer.ref_model = None

    class _StubAdapterSync:
        def sync(self, _trainer: Any, _pool: Any) -> None:
            resp = requests.post(
                f"{server_url}/v1/load_lora_adapter",
                json={"lora_name": f"step-{_trainer.state.global_step}", "lora_path": "/tmp/fake"},
                timeout=10.0,
            )
            resp.raise_for_status()

        def recover(self, _pool: Any) -> None:
            return None

    class _StubRolloutManager:
        def begin_engine_pause(self) -> None:
            return None

        def end_engine_pause(self, _paused: float) -> None:
            return None

        async def collect_rollouts(self, prompts: list[str], contexts: list[Any]) -> list[Any]:
            events.append("collect_rollouts")
            resp = requests.post(
                f"{server_url}/v1/chat/completions",
                json={"model": "stub", "messages": [{"role": "user", "content": prompts[0]}]},
                timeout=10.0,
            )
            resp.raise_for_status()
            return [SimpleNamespace(trajectory=None)]

    trainer._adapter_sync = _StubAdapterSync()  # type: ignore[assignment]
    trainer._rollout_manager = _StubRolloutManager()  # type: ignore[assignment]
    trainer._loop = asyncio.new_event_loop()
    trainer._is_tp_follower = lambda: False  # type: ignore[method-assign]
    trainer.eval_split_rows = lambda n: n  # type: ignore[method-assign]
    trainer._batch_errors = SimpleNamespace(reject=lambda: None, record=lambda _msg: None)  # type: ignore[assignment]
    trainer._broadcast_object_from_tp_leader = lambda obj: obj  # type: ignore[method-assign]
    trainer._tokenizer = None  # type: ignore[assignment]
    trainer._log_rollout_metrics = lambda *_args, **_kwargs: None  # type: ignore[method-assign]

    def fake_build_tensors(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        assert not trainer._trainer_model_offloaded, "Trainer model must be reloaded before _build_training_tensors"
        return {"dummy": torch.zeros(1)}

    trainer._build_training_tensors = fake_build_tensors  # type: ignore[method-assign]
    return trainer


@contextmanager
def _noop_ctx():
    yield


def test_config_validation_rejects_colocated_sleep_with_prefetch() -> None:
    default_cfg = AsyncRolloutConfig()
    assert default_cfg.colocated_rollout_sleep is False

    with pytest.raises(ValueError, match="rollout_backend='transformers'"):
        AsyncRolloutConfig(colocated_rollout_sleep=True, enable_prefetch=False)

    base_tf = {
        "rollout_backend": "transformers",
        "rollout_adapter_sync": True,
        "rollout_adapter_dir": "/tmp/adapters",
    }

    with pytest.raises(ValueError, match="colocated_rollout_sleep"):
        AsyncRolloutConfig(colocated_rollout_sleep=True, enable_prefetch=True, **base_tf)

    # Implicit prefetch from 2+ rollout servers with enable_prefetch unset is also rejected.
    with pytest.raises(ValueError, match="colocated_rollout_sleep"):
        AsyncRolloutConfig(
            colocated_rollout_sleep=True,
            rollout_server_configs=[{"url": "http://127.0.0.1:8000"}, {"url": "http://127.0.0.1:8001"}],
            **base_tf,
        )

    with pytest.raises(ValueError, match="isr_engine_reference"):
        AsyncRolloutConfig(colocated_rollout_sleep=True, enable_prefetch=False, isr_engine_reference=True, **base_tf)

    valid_cfg = AsyncRolloutConfig(
        rollout_backend="transformers",
        rollout_adapter_sync=True,
        rollout_adapter_dir="/tmp/adapters",
        enable_prefetch=False,
        colocated_rollout_sleep=True,
    )
    assert valid_cfg.colocated_rollout_sleep is True
    assert valid_cfg.prefetch_active() is False


def test_trainer_colocated_sleep_wake_lifecycle_order() -> None:
    with _live_power_server() as (url, events, state):
        trainer = _make_minimal_trainer(url, colocated_rollout_sleep=True, events=events)
        try:
            # Step 0: on_train_begin sync -> collect_rollouts -> sleep -> trainer step
            trainer._sync_weights_to_engine_fenced(force=True)
            trainer._collect_and_score_rollouts([{"prompt": "hello"}])
            assert state["asleep"] is True
            assert trainer._trainer_model_offloaded is False
            events.append("trainer_step")

            # Step 1: training_step sync -> collect_rollouts -> sleep -> trainer step
            trainer.state.global_step = 1
            trainer._sync_weights_to_engine_fenced()
            trainer._collect_and_score_rollouts([{"prompt": "world"}])
            assert state["asleep"] is True
            assert trainer._trainer_model_offloaded is False
            events.append("trainer_step")
        finally:
            trainer._loop.close()

    assert events == [
        "trainer_offload",
        "wake",
        "load_adapter",
        "collect_rollouts",
        "chat",
        "sleep",
        "trainer_reload",
        "trainer_step",
        "trainer_offload",
        "wake",
        "load_adapter",
        "collect_rollouts",
        "chat",
        "sleep",
        "trainer_reload",
        "trainer_step",
    ]


def test_trainer_disabled_colocated_sleep_is_noop() -> None:
    with _live_power_server() as (url, events, state):
        trainer = _make_minimal_trainer(url, colocated_rollout_sleep=False, events=events)
        try:
            trainer._sync_weights_to_engine_fenced(force=True)
            trainer._collect_and_score_rollouts([{"prompt": "hello"}])
            assert state["asleep"] is False
            assert trainer._trainer_model_offloaded is False
        finally:
            trainer._loop.close()

    assert "wake" not in events
    assert "sleep" not in events
    assert "trainer_offload" not in events
    assert "trainer_reload" not in events
    assert events == ["load_adapter", "collect_rollouts", "chat"]


def test_trainer_colocated_sleep_error_reports_status() -> None:
    with _live_power_server(fail_sleep=True) as (url, events, _state):
        trainer = _make_minimal_trainer(url, colocated_rollout_sleep=True, events=events)
        try:
            trainer._sync_weights_to_engine_fenced(force=True)
            with pytest.raises(RuntimeError, match="HTTP 500"):
                trainer._collect_and_score_rollouts([{"prompt": "hello"}])
        finally:
            trainer._loop.close()


def test_offload_reload_preserves_peft_and_adamw_bf16_state() -> None:
    torch.manual_seed(0)
    base = _TinyProjModel()
    peft_cfg = LoraConfig(r=4, lora_alpha=4, target_modules=["proj"], bias="none")
    model = get_peft_model(base, peft_cfg)

    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    assert trainable, "Expected trainable LoRA parameters"
    optimizer = AdamWBF16(
        [{"params": [p for _, p in trainable], "param_names": [n for n, _ in trainable]}],
        lr=1e-2,
        use_triton=False,
    )

    trainer = DistributedAsyncEnvironmentalGRPOTrainer.__new__(DistributedAsyncEnvironmentalGRPOTrainer)
    trainer.async_config = AsyncRolloutConfig(
        rollout_backend="transformers",
        rollout_adapter_sync=True,
        rollout_adapter_dir="/tmp/adapters",
        enable_prefetch=False,
        colocated_rollout_sleep=True,
    )
    trainer._init_async_state()
    trainer.accelerator = SimpleNamespace(device=torch.device("cpu"))
    trainer.model = model
    trainer.ref_model = None

    base_weight_before = model.base_model.model.proj.base_layer.weight.detach().clone()
    x = torch.randn(2, 8, dtype=torch.bfloat16)

    # Step 1 before offload
    loss1 = model(x).pow(2).mean()
    loss1.backward()
    optimizer.step()
    optimizer.zero_grad()

    param_ids_before = [id(p) for _, p in trainable]
    step_before = [optimizer.state[p]["step"] for _, p in trainable]
    exp_avg_before = [optimizer.state[p]["exp_avg"].detach().clone() for _, p in trainable]
    weights_after_step1 = [p.detach().clone() for _, p in trainable]
    assert step_before == [1] * len(trainable)

    # Simulate colocated offload -> reload cycle
    trainer._offload_trainer_model()
    assert trainer._trainer_model_offloaded is True
    trainer._reload_trainer_model()
    assert trainer._trainer_model_offloaded is False

    # Parameter identities and optimizer state must be intact
    assert [id(p) for _, p in trainable] == param_ids_before
    for (_, p), prev_exp_avg in zip(trainable, exp_avg_before, strict=True):
        assert p in optimizer.state
        assert optimizer.state[p]["step"] == 1
        assert torch.equal(optimizer.state[p]["exp_avg"], prev_exp_avg)

    # Step 2 after reload must advance optimizer state and update LoRA weights
    loss2 = model(x).pow(2).mean()
    loss2.backward()
    optimizer.step()
    optimizer.zero_grad()

    assert [optimizer.state[p]["step"] for _, p in trainable] == [2] * len(trainable)
    assert any(
        not torch.equal(p.detach(), prev)
        for (_, p), prev in zip(trainable, weights_after_step1, strict=True)
    )
    assert torch.equal(model.base_model.model.proj.base_layer.weight.detach(), base_weight_before)


def test_run_hf_job_colocated_single_gpu_effective_config_and_verify(tmp_path: Path) -> None:
    parser = run_hf_job.build_parser()
    default_args = parser.parse_args([])
    assert default_args.colocated_single_gpu is False
    assert default_args.trainer_gpu == "0"
    assert default_args.rollout_gpu == "1"

    colocated_args = parser.parse_args(
        ["--colocated-single-gpu", "--compile-decode", "--compile-decode-buckets", "1", "8", "24", "--max-model-len", "16384"]
    )
    assert colocated_args.colocated_single_gpu is True
    assert colocated_args.compile_decode is True
    assert colocated_args.compile_decode_buckets == [1, 8, 24]
    assert colocated_args.max_model_len == 16384

    base_cfg = {
        "model_name_or_path": "thinkingmachines/Inkling-2-Mini",
        "enable_prefetch": True,
        "prefetch_depth": 2,
        "rollout_backend": "transformers",
    }

    # Default 2-GPU path leaves enable_prefetch untouched and does not inject colocated_rollout_sleep.
    cfg_2gpu_path = run_hf_job._write_effective_config(
        base_cfg, tmp_path / "two_gpu", resolved_model="/models/inkling2", colocated_single_gpu=False
    )
    cfg_2gpu = yaml.safe_load(cfg_2gpu_path.read_text(encoding="utf-8"))
    assert cfg_2gpu["enable_prefetch"] is True
    assert cfg_2gpu["prefetch_depth"] == 2
    assert "colocated_rollout_sleep" not in cfg_2gpu

    # Colocated 1-GPU path forces enable_prefetch=False, colocated_rollout_sleep=True, prefetch_depth=1.
    cfg_1gpu_path = run_hf_job._write_effective_config(
        base_cfg, tmp_path / "one_gpu", resolved_model="/models/inkling2", colocated_single_gpu=True
    )
    cfg_1gpu = yaml.safe_load(cfg_1gpu_path.read_text(encoding="utf-8"))
    assert cfg_1gpu["enable_prefetch"] is False
    assert cfg_1gpu["colocated_rollout_sleep"] is True
    assert cfg_1gpu["prefetch_depth"] == 1

    # Verify --verify-adapter wakes a sleeping server when wake_first=True.
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    save_file({"base_model.model.proj.lora_B.weight": torch.ones((4, 4))}, str(adapter_dir / "adapter_model.safetensors"))

    with _live_power_server() as (url, events, state):
        # Put server to sleep first (simulating end of colocated training run).
        requests.post(f"{url}/sleep", json={"level": 1}, timeout=5.0).raise_for_status()
        assert state["asleep"] is True
        events.clear()

        summary = run_hf_job.verify_adapter_via_server(url, adapter_dir, wake_first=True)
        assert summary["nonzero_lora_b_tensors"] == 1
        assert state["asleep"] is False
        assert events == ["wake", "load_adapter", "chat", "unload_adapter"]

        # Without wake_first, /wake is not sent (preserving 2-GPU behavior).
        events.clear()
        run_hf_job.verify_adapter_via_server(url, adapter_dir, wake_first=False)
        assert events == ["load_adapter", "chat", "unload_adapter"]
