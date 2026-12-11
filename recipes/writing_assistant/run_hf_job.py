"""Self-contained HF Jobs wrapper for 2xH200 Inkling-2-Mini GRPO runs.

Starts the Transformers rollout server on GPU 1, logs 5-second nvidia-smi telemetry to
`<output_dir>/log/gpu_telemetry.csv`, runs a zero-GPU-utilization hang watchdog, launches
`recipes.writing_assistant.train` on GPU 0 with `DIST_NCCL_TIMEOUT_MINUTES=105` and
`HALO_DATASET_NUM_PROC=1`, tears everything down cleanly in `finally`, and optionally
verifies the saved PEFT adapter loads through the rollout server with non-zero LoRA weights and
finite logits.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import psutil
import yaml

DEFAULT_CONFIG = Path("recipes/writing_assistant/grpo-inkling2-mini.yaml")
DEFAULT_TELEMETRY_INTERVAL_S = 5.0
DEFAULT_ZERO_GPU_KILL_SECONDS = 360
DEFAULT_STARTUP_GRACE_S = 1800
DEFAULT_HEALTH_TIMEOUT_S = 900.0
LOW_UTIL_THRESHOLD_PCT = 2.0
NVIDIA_SMI_QUERY = "index,utilization.gpu,memory.used,memory.total,power.draw"


def _load_yaml_config(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return data


def _resolve_model_path(model: str) -> str:
    """Resolve a Hub repo ID to a local snapshot directory so server and trainer share one exact path."""
    candidate = Path(model)
    if candidate.is_dir():
        return str(candidate.resolve())
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - lazy runtime import

    resolved = snapshot_download(model)
    print(f"[run_hf_job] Resolved model {model!r} -> {resolved}", flush=True)  # noqa: T201
    return resolved


def _write_effective_config(
    cfg: dict[str, Any],
    output_dir: Path,
    *,
    resolved_model: str,
    dataset: str | None = None,
    colocated_single_gpu: bool = False,
    trainer_nproc: int = 1,
    rollout_server_urls: list[str] | None = None,
) -> Path:
    """Write a job-scoped YAML config with resolved model_name_or_path and optional overrides."""
    effective = dict(cfg)
    effective["model_name_or_path"] = resolved_model
    if dataset is not None:
        effective["dataset"] = [dataset]
    if rollout_server_urls and len(rollout_server_urls) > 1:
        effective.pop("rollout_server_url", None)
        effective["rollout_server_configs"] = [{"url": url} for url in rollout_server_urls]
    if colocated_single_gpu:
        effective["enable_prefetch"] = False
        effective["colocated_rollout_sleep"] = True
        if int(effective.get("prefetch_depth", 1)) > 1:
            effective["prefetch_depth"] = 1
    elif trainer_nproc > 1:
        effective["enable_prefetch"] = False
        effective["colocated_rollout_sleep"] = True
        effective["colocated_offload_trainer"] = False
        if int(effective.get("prefetch_depth", 1)) > 1:
            effective["prefetch_depth"] = 1
    config_path = output_dir / "log" / "effective_config.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(effective, sort_keys=False), encoding="utf-8")
    return config_path


def _parse_server_host_port(url: str) -> tuple[str, int]:
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 8000)
    return host, port


def _terminate_process(proc: subprocess.Popen[Any] | None, name: str, timeout_s: float = 15.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    print(f"[run_hf_job] Stopping {name} (pid={proc.pid})", flush=True)  # noqa: T201
    proc.terminate()
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        print(f"[run_hf_job] Force-killing {name} (pid={proc.pid})", flush=True)  # noqa: T201
        proc.kill()
        proc.wait(timeout=5.0)


def _tail_file(path: Path, lines: int = 80) -> str:
    if not path.exists():
        return f"(log file missing: {path})"
    content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-lines:])


def _wait_for_health(
    health_url: str,
    server_proc: subprocess.Popen[Any],
    server_log: Path,
    *,
    timeout_s: float = DEFAULT_HEALTH_TIMEOUT_S,
    poll_s: float = 2.0,
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if server_proc.poll() is not None:
            tail = _tail_file(server_log)
            raise RuntimeError(
                f"Rollout server exited before /health became ready (rc={server_proc.returncode}).\n"
                f"--- rollout server log tail ---\n{tail}"
            )
        try:
            with urllib.request.urlopen(health_url, timeout=5.0) as resp:  # noqa: S310 - local server URL
                if resp.status == 200:
                    print(f"[run_hf_job] Rollout server ready at {health_url}", flush=True)  # noqa: T201
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(poll_s)
    tail = _tail_file(server_log)
    raise TimeoutError(f"Rollout server did not pass /health within {timeout_s:.0f}s.\n--- log tail ---\n{tail}")


def _query_nvidia_smi() -> list[tuple[str, float, str, str, str]]:
    """Return [(gpu_index, util_pct, mem_used_mib, mem_total_mib, power_w), ...] or [] on error."""
    try:
        proc = subprocess.run(  # noqa: S603 - fixed command
            [
                "nvidia-smi",
                f"--query-gpu={NVIDIA_SMI_QUERY}",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10.0,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    rows: list[tuple[str, float, str, str, str]] = []
    for raw in proc.stdout.splitlines():
        if not raw.strip():
            continue
        parts = [part.strip() for part in raw.split(",")]
        if len(parts) != 5:
            return []
        try:
            util = float(parts[1])
        except ValueError:
            return []
        rows.append((parts[0], util, parts[2], parts[3], parts[4]))
    return rows


def _query_host_metrics() -> tuple[float, float, float]:
    """Return (load1, cpu_pct, ram_used_gib)."""
    try:
        load1 = float(os.getloadavg()[0])
    except (AttributeError, OSError):
        load1 = 0.0
    return load1, float(psutil.cpu_percent(interval=None)), float(psutil.virtual_memory().used) / (1024**3)


class _LogStreamer:
    """Daemon tail thread that mirrors a growing log file to stdout so `hf jobs logs` stays live."""

    def __init__(self, path: Path, *, poll_s: float = 0.25, start_offset: int = 0) -> None:
        self._path = path
        self._poll_s = poll_s
        self._start_offset = start_offset
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"log-stream-{path.name}", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        # run_job's finally stops the streamer even when the rollout server failed before the trainer started.
        if self._thread.ident is not None:
            self._thread.join(timeout=5.0)

    def _run(self) -> None:
        while not self._path.exists():
            if self._stop.is_set():
                return
            self._stop.wait(self._poll_s)
        with self._path.open("rb") as handle:
            if self._start_offset > 0:
                handle.seek(self._start_offset)
            while True:
                chunk = handle.read(65536)
                if chunk:
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.buffer.flush()
                    continue
                if self._stop.is_set():
                    break
                self._stop.wait(self._poll_s)


def _log_output_dir_summary(output_dir: Path) -> None:
    """Print a concise directory listing of output_dir to stdout so artifact survival is visible in job logs."""
    print(f"[run_hf_job] Artifacts in {output_dir}:", flush=True)  # noqa: T201
    if not output_dir.exists():
        print("  (directory missing)", flush=True)  # noqa: T201
        return
    entries = sorted(output_dir.iterdir(), key=lambda p: p.name)
    if not entries:
        print("  (empty)", flush=True)  # noqa: T201
        return
    for entry in entries:
        try:
            if entry.is_dir():
                children = list(entry.iterdir())
                total_bytes = sum(child.stat().st_size for child in children if child.is_file())
                has_adapter = (entry / "adapter_config.json").exists()
                tag = ", adapter_config.json" if has_adapter else ""
                print(  # noqa: T201
                    f"  {entry.name}/ ({len(children)} entries, {total_bytes:,} B{tag})",
                    flush=True,
                )
            else:
                size = entry.stat().st_size
                print(f"  {entry.name} ({size:,} B)", flush=True)  # noqa: T201
        except OSError as exc:
            print(f"  {entry.name} (stat error: {exc})", flush=True)  # noqa: T201


class _GpuTelemetryAndWatchdog:
    """5-second nvidia-smi CSV logger + zero-GPU-utilization hang watchdog."""

    def __init__(
        self,
        csv_path: Path,
        *,
        interval_s: float = DEFAULT_TELEMETRY_INTERVAL_S,
        zero_gpu_kill_seconds: float = DEFAULT_ZERO_GPU_KILL_SECONDS,
        startup_grace_s: float = DEFAULT_STARTUP_GRACE_S,
        low_util_threshold_pct: float = LOW_UTIL_THRESHOLD_PCT,
    ) -> None:
        self._csv_path = csv_path
        self._interval_s = interval_s
        self._zero_gpu_kill_seconds = zero_gpu_kill_seconds
        self._startup_grace_s = startup_grace_s
        self._low_util_threshold_pct = low_util_threshold_pct
        self._stop = threading.Event()
        self.watchdog_armed = threading.Event()
        self.watchdog_triggered = threading.Event()
        self._thread = threading.Thread(target=self._run, name="gpu-telemetry-watchdog", daemon=True)

    def start(self) -> None:
        self._csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10.0)

    def _run(self) -> None:
        write_header = not self._csv_path.exists() or self._csv_path.stat().st_size == 0
        idle_since: float | None = None
        # Model loading and dataset mapping run no kernels, so the short limit applies only once a GPU has worked.
        seen_busy = False
        psutil.cpu_percent(interval=None)
        with self._csv_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            if write_header:
                writer.writerow(
                    [
                        "timestamp",
                        "gpu_index",
                        "utilization_gpu_pct",
                        "memory_used_mib",
                        "memory_total_mib",
                        "power_draw_w",
                        "load1",
                        "cpu_pct",
                        "ram_used_gib",
                    ]
                )
                handle.flush()
            while not self._stop.is_set():
                rows = _query_nvidia_smi()
                load1, cpu_pct, ram_used_gib = _query_host_metrics()
                now_mono = time.monotonic()
                now_iso = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
                for idx, util, mem_used, mem_total, power in rows:
                    writer.writerow(
                        [
                            now_iso,
                            idx,
                            f"{util:.1f}",
                            mem_used,
                            mem_total,
                            power,
                            f"{load1:.2f}",
                            f"{cpu_pct:.1f}",
                            f"{ram_used_gib:.2f}",
                        ]
                    )
                if rows:
                    handle.flush()
                if self._zero_gpu_kill_seconds > 0 and self.watchdog_armed.is_set() and rows:
                    if all(util < self._low_util_threshold_pct for _, util, _, _, _ in rows):
                        limit = (
                            self._zero_gpu_kill_seconds
                            if seen_busy
                            else max(self._zero_gpu_kill_seconds, self._startup_grace_s)
                        )
                        if idle_since is None:
                            idle_since = now_mono
                        elif now_mono - idle_since >= limit:
                            print(  # noqa: T201
                                f"[run_hf_job] WATCHDOG: all {len(rows)} GPUs stayed < {self._low_util_threshold_pct}%"
                                f" utilization for {now_mono - idle_since:.0f}s (limit {limit:.0f}s).",
                                flush=True,
                            )
                            self.watchdog_triggered.set()
                            return
                    else:
                        seen_busy = True
                        idle_since = None
                self._stop.wait(self._interval_s)


def find_latest_adapter_dir(output_dir: Path) -> Path:
    """Return `output_dir` if it holds `adapter_config.json`, else the latest `checkpoint-*` with one."""
    if (output_dir / "adapter_config.json").exists():
        return output_dir
    checkpoints: list[tuple[int, Path]] = []
    if output_dir.exists():
        for child in output_dir.iterdir():
            if child.is_dir() and child.name.startswith("checkpoint-") and (child / "adapter_config.json").exists():
                suffix = child.name.removeprefix("checkpoint-")
                step = int(suffix) if suffix.isdigit() else -1
                checkpoints.append((step, child))
    if not checkpoints:
        raise FileNotFoundError(f"No PEFT adapter_config.json found in {output_dir} or its checkpoint-* subdirs")
    checkpoints.sort(key=lambda item: item[0])
    return checkpoints[-1][1]


def _check_adapter_lora_b_on_disk(adapter_dir: Path) -> tuple[int, int, float]:
    """Check saved adapter safetensors on disk for non-zero lora_B weights."""
    from safetensors.torch import load_file  # noqa: PLC0415 - heavy runtime import

    weights_path = adapter_dir / "adapter_model.safetensors"
    if not weights_path.exists():
        raise FileNotFoundError(f"Adapter weights missing: {weights_path}")
    state = load_file(str(weights_path), device="cpu")
    lora_b_count = 0
    nonzero_lora_b = 0
    max_lora_b_norm = 0.0
    for name, tensor in state.items():
        if "lora_B" in name:
            lora_b_count += 1
            norm = float(tensor.detach().float().norm().item())
            if norm > 0.0:
                nonzero_lora_b += 1
                max_lora_b_norm = max(max_lora_b_norm, norm)
    if lora_b_count == 0:
        raise RuntimeError(f"No lora_B parameters found in adapter {adapter_dir}")
    if nonzero_lora_b == 0:
        raise RuntimeError(f"All {lora_b_count} lora_B parameters in {adapter_dir} are zero (untrained checkpoint)")
    return lora_b_count, nonzero_lora_b, max_lora_b_norm


def _post_json(url: str, payload: dict[str, Any], *, timeout_s: float = 120.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 - local rollout server URL
        return json.loads(resp.read().decode("utf-8"))


def verify_adapter_via_server(
    base_url: str,
    adapter_dir: Path,
    *,
    timeout_s: float = 180.0,
    wake_first: bool = False,
) -> dict[str, Any]:
    """Verify the saved PEFT adapter using the still-running rollout server instead of reloading the base model."""
    print(f"[run_hf_job] Verifying adapter {adapter_dir} via live rollout server {base_url}", flush=True)  # noqa: T201
    lora_b_count, nonzero_lora_b, max_lora_b_norm = _check_adapter_lora_b_on_disk(adapter_dir)
    adapter_name = f"verify_{int(time.time())}"
    base = base_url.rstrip("/")
    if wake_first:
        _post_json(f"{base}/wake", {}, timeout_s=timeout_s)
    _post_json(
        f"{base}/v1/load_lora_adapter",
        {"lora_name": adapter_name, "lora_path": str(adapter_dir)},
        timeout_s=timeout_s,
    )
    try:
        response = _post_json(
            f"{base}/v1/chat/completions",
            {
                "model": adapter_name,
                "messages": [{"role": "user", "content": "The ferry arrived at dawn."}],
                "max_tokens": 8,
                "temperature": 0.0,
            },
            timeout_s=timeout_s,
        )
    finally:
        with contextlib.suppress(urllib.error.URLError, TimeoutError, OSError):
            _post_json(f"{base}/v1/unload_lora_adapter", {"lora_name": adapter_name}, timeout_s=30.0)
    choices = response.get("choices") or []
    if not choices:
        raise RuntimeError(f"Live server chat verification returned no choices for {adapter_dir}: {response}")
    usage = response.get("usage") or {}
    summary = {
        "adapter_dir": str(adapter_dir),
        "via_server": base,
        "lora_b_tensors": lora_b_count,
        "nonzero_lora_b_tensors": nonzero_lora_b,
        "max_lora_b_norm": max_lora_b_norm,
        "finish_reason": choices[0].get("finish_reason"),
        "completion_tokens": usage.get("completion_tokens"),
    }
    print(f"[run_hf_job] Adapter verification (live server) PASSED: {summary}", flush=True)  # noqa: T201
    return summary


def verify_adapter(base_model: str, adapter_dir: Path, *, device: str = "auto") -> dict[str, Any]:
    """Load the saved adapter the way the rollout server does, check non-zero LoRA weights and finite logits."""
    import torch  # noqa: PLC0415 - heavy runtime import

    from scripts.inference.transformers_rollout_server import (  # noqa: PLC0415
        LoadAdapterRequest,
        ServerSettings,
        load_server,
    )

    print(f"[run_hf_job] Verifying adapter {adapter_dir} on {base_model} ({device})", flush=True)  # noqa: T201
    lora_b_count, nonzero_lora_b, max_lora_b_norm = _check_adapter_lora_b_on_disk(adapter_dir)
    # Inkling-2-Mini is an image-text-to-text model with Halo patches: the server picks the loader and resolves
    # the adapter layout, so this checks the same path rollouts and evals load the adapter through.
    server = load_server(ServerSettings(model=base_model, device=device))
    server.load_adapter(LoadAdapterRequest(lora_name="verify", lora_path=str(adapter_dir)))
    model = server.base

    inputs = server.tokenizer("The ferry arrived at dawn.", return_tensors="pt").to(model.device)
    with torch.no_grad():
        logits = model(**inputs).logits
    if not bool(torch.isfinite(logits).all().item()):
        raise RuntimeError(f"Forward pass with adapter {adapter_dir} produced non-finite logits")
    summary = {
        "adapter_dir": str(adapter_dir),
        "device": str(model.device),
        "lora_b_tensors": lora_b_count,
        "nonzero_lora_b_tensors": nonzero_lora_b,
        "max_lora_b_norm": max_lora_b_norm,
        "logits_shape": list(logits.shape),
    }
    print(f"[run_hf_job] Adapter verification PASSED: {summary}", flush=True)  # noqa: T201
    return summary


def run_job(args: argparse.Namespace) -> int:
    cfg = _load_yaml_config(args.config)
    raw_model = args.model or cfg.get("model_name_or_path")
    if not raw_model:
        raise ValueError("model_name_or_path missing from config and --model not provided")
    model = _resolve_model_path(str(raw_model))
    output_dir = Path(args.output_dir or cfg.get("output_dir") or "/tmp/writing-assistant-inkling2-mini-grpo")
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.verify_only:
        adapter_dir = args.adapter_dir or find_latest_adapter_dir(output_dir)
        verify_adapter(model, adapter_dir, device=args.verify_device)
        return 0

    if args.trainer_nproc < 1:
        raise ValueError(f"--trainer-nproc must be >= 1 (got {args.trainer_nproc})")
    if args.colocated_single_gpu and args.trainer_nproc > 1:
        raise ValueError("--colocated-single-gpu cannot be combined with --trainer-nproc > 1")

    colocated_sleep = args.colocated_single_gpu or args.trainer_nproc > 1
    if args.colocated_single_gpu:
        trainer_gpu = "0"
        rollout_gpus = ["0"]
    elif args.trainer_nproc > 1:
        trainer_gpu = ",".join(str(i) for i in range(args.trainer_nproc))
        if args.rollout_gpus:
            rollout_gpus = [g.strip() for g in args.rollout_gpus.split(",") if g.strip()]
        else:
            rollout_gpus = [str(args.trainer_nproc - 1)]
    else:
        trainer_gpu = str(args.trainer_gpu)
        if args.rollout_gpus:
            rollout_gpus = [g.strip() for g in args.rollout_gpus.split(",") if g.strip()]
        else:
            rollout_gpus = [str(args.rollout_gpu)]

    pad_token = args.pad_token if args.pad_token is not None else cfg.get("pad_token")
    rollout_url = args.rollout_server_url or cfg.get("rollout_server_url") or "http://127.0.0.1:8000"
    host, base_port = _parse_server_host_port(rollout_url)

    log_dir = output_dir / "log"
    log_dir.mkdir(parents=True, exist_ok=True)
    server_specs: list[tuple[str, int, str, Path]] = []
    for idx, gpu_id in enumerate(rollout_gpus):
        s_port = base_port + idx
        s_url = f"http://{host}:{s_port}"
        s_log = log_dir / ("rollout_server.log" if len(rollout_gpus) == 1 else f"rollout_server_gpu{gpu_id}.log")
        server_specs.append((gpu_id, s_port, s_url, s_log))

    effective_config_path = _write_effective_config(
        cfg,
        output_dir,
        resolved_model=model,
        dataset=args.dataset,
        colocated_single_gpu=args.colocated_single_gpu,
        trainer_nproc=args.trainer_nproc,
        rollout_server_urls=[url for _, _, url, _ in server_specs] if len(server_specs) > 1 else None,
    )
    trainer_log_path = log_dir / "trainer.log"
    telemetry_csv_path = log_dir / "gpu_telemetry.csv"

    telemetry = _GpuTelemetryAndWatchdog(
        telemetry_csv_path,
        interval_s=args.telemetry_interval_s,
        zero_gpu_kill_seconds=args.zero_gpu_kill_seconds,
        startup_grace_s=args.startup_grace_s,
    )
    server_procs: list[tuple[str, str, Path, subprocess.Popen[Any]]] = []
    trainer_proc: subprocess.Popen[Any] | None = None

    def _handle_signal(signum: int, _frame: Any) -> None:
        print(f"[run_hf_job] Received signal {signum}; shutting down.", flush=True)  # noqa: T201
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    def _build_server_cmd(s_port: int) -> list[str]:
        cmd = [
            sys.executable,
            "-m",
            "scripts.inference.transformers_rollout_server",
            "--model",
            str(model),
            "--host",
            host,
            "--port",
            str(s_port),
            "--max-batch-size",
            str(args.max_batch_size),
            "--batch-wait-ms",
            str(args.batch_wait_ms),
            "--experts-implementation",
            str(args.experts_implementation),
        ]
        if pad_token:
            cmd.extend(["--pad-token", str(pad_token)])
        if args.compile_decode:
            cmd.append("--compile-decode")
            if colocated_sleep:
                cmd.append("--require-compile-decode")
        if args.compile_decode_buckets:
            cmd.extend(["--compile-decode-buckets", *(str(b) for b in args.compile_decode_buckets)])
        if args.max_model_len is not None:
            cmd.extend(["--max-model-len", str(args.max_model_len)])
        return cmd

    has_output_dir = any(arg == "--output_dir" or arg.startswith("--output_dir=") for arg in args.train_args)
    train_args = list(args.train_args)
    if not has_output_dir:
        train_args.append(f"--output_dir={output_dir}")
    has_resume = any(
        arg == "--resume_from_checkpoint" or arg.startswith("--resume_from_checkpoint=") for arg in train_args
    )
    has_checkpoint = any(child.is_dir() and child.name.startswith("checkpoint-") for child in output_dir.iterdir())
    if has_checkpoint and not has_resume:
        print(  # noqa: T201
            f"[run_hf_job] Existing checkpoint-* found in {output_dir}; appending --resume_from_checkpoint=True",
            flush=True,
        )
        train_args.append("--resume_from_checkpoint=True")

    if args.trainer_nproc > 1:
        torchrun_bin = Path(sys.executable).with_name("torchrun")
        trainer_cmd = [
            str(torchrun_bin) if torchrun_bin.exists() else "torchrun",
            f"--nproc_per_node={args.trainer_nproc}",
            "--standalone",
            "-m",
            "recipes.writing_assistant.train",
            str(effective_config_path),
            *train_args,
        ]
    else:
        trainer_cmd = [
            sys.executable,
            "-m",
            "recipes.writing_assistant.train",
            str(effective_config_path),
            *train_args,
        ]

    trainer_env = os.environ.copy()
    trainer_env["CUDA_VISIBLE_DEVICES"] = trainer_gpu
    if colocated_sleep:
        # Allow cuMemUnmap to release 50 GB weight segments on /sleep and trainer offload even if a small tensor remains.
        trainer_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    trainer_env.setdefault("DIST_NCCL_TIMEOUT_MINUTES", str(args.nccl_timeout_minutes))
    trainer_env.setdefault("HALO_DATASET_NUM_PROC", "1")
    trainer_env.setdefault("WA_EPISODE_LOG", str(log_dir / "episodes.jsonl"))
    if args.snapshot_dir is not None:
        trainer_env["WA_SNAPSHOT_DIR"] = str(args.snapshot_dir)

    rc = 1
    trainer_log_offset = trainer_log_path.stat().st_size if trainer_log_path.exists() else 0
    log_streamer = _LogStreamer(trainer_log_path, start_offset=trainer_log_offset)
    log_handles: list[Any] = []
    try:
        telemetry.start()
        for gpu_id, s_port, s_url, s_log in server_specs:
            s_cmd = _build_server_cmd(s_port)
            s_env = os.environ.copy()
            s_env["CUDA_VISIBLE_DEVICES"] = gpu_id
            if colocated_sleep:
                s_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            print(f"[run_hf_job] Starting rollout server on GPU {gpu_id} ({s_url}): {' '.join(s_cmd)}", flush=True)  # noqa: T201
            fh = s_log.open("ab")
            log_handles.append(fh)
            proc = subprocess.Popen(  # noqa: S603 - controlled argv
                s_cmd,
                env=s_env,
                stdout=fh,
                stderr=subprocess.STDOUT,
            )
            server_procs.append((gpu_id, s_url, s_log, proc))

        for gpu_id, s_url, s_log, proc in server_procs:
            _wait_for_health(f"{s_url}/health", proc, s_log, timeout_s=args.health_timeout_s)
        if colocated_sleep:
            from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

            def _sleep_one(entry: tuple[str, str, Path, subprocess.Popen[Any]]) -> None:
                gpu_id, s_url, _s_log, _proc = entry
                print(  # noqa: T201
                    f"[run_hf_job] Sleeping colocated rollout server on GPU {gpu_id} before starting trainer ({s_url}/sleep)",
                    flush=True,
                )
                _post_json(f"{s_url}/sleep", {"level": 1}, timeout_s=120.0)

            with ThreadPoolExecutor(max_workers=max(1, len(server_procs))) as pool:
                for fut in [pool.submit(_sleep_one, sp) for sp in server_procs]:
                    fut.result()

        print(f"[run_hf_job] Starting trainer on GPU {trainer_gpu}: {' '.join(trainer_cmd)}", flush=True)  # noqa: T201
        with trainer_log_path.open("ab") as trainer_log_handle:
            trainer_proc = subprocess.Popen(  # noqa: S603 - controlled argv
                trainer_cmd,
                env=trainer_env,
                stdout=trainer_log_handle,
                stderr=subprocess.STDOUT,
            )
            log_streamer.start()
            telemetry.watchdog_armed.set()
            while True:
                rc_poll = trainer_proc.poll()
                if rc_poll is not None:
                    rc = rc_poll
                    break
                dead_server = next(
                    ((g, u, lp, p) for g, u, lp, p in server_procs if p.poll() is not None),
                    None,
                )
                if dead_server is not None:
                    d_gpu, d_url, d_log, d_proc = dead_server
                    print(  # noqa: T201
                        f"[run_hf_job] Rollout server on GPU {d_gpu} ({d_url}) exited unexpectedly (rc={d_proc.returncode}).\n"
                        f"--- rollout server log tail ---\n{_tail_file(d_log)}\n"
                        f"--- trainer log tail ---\n{_tail_file(trainer_log_path)}",
                        flush=True,
                    )
                    _terminate_process(trainer_proc, "trainer")
                    rc = 1
                    break
                if telemetry.watchdog_triggered.is_set():
                    srv_tails = "\n".join(
                        f"--- rollout server GPU {g} log tail ---\n{_tail_file(lp)}"
                        for g, _u, lp, _p in server_procs
                    )
                    print(  # noqa: T201
                        "[run_hf_job] Hang watchdog firing — dumping log tails before termination.\n"
                        f"--- trainer log tail ---\n{_tail_file(trainer_log_path)}\n{srv_tails}",
                        flush=True,
                    )
                    _terminate_process(trainer_proc, "trainer")
                    rc = 124
                    break
                time.sleep(2.0)
        log_streamer.stop()
        telemetry.watchdog_armed.clear()
        _log_output_dir_summary(output_dir)
        if rc == 0 and args.verify_adapter:
            adapter_dir = args.adapter_dir or find_latest_adapter_dir(output_dir)
            live_srv = next(((u, p) for _, u, _, p in server_procs if p.poll() is None), None)
            if live_srv is not None:
                verify_adapter_via_server(
                    live_srv[0],
                    adapter_dir,
                    wake_first=colocated_sleep,
                )
            else:
                verify_adapter(model, adapter_dir, device=args.verify_device)
    finally:
        log_streamer.stop()
        _terminate_process(trainer_proc, "trainer")
        for gpu_id, _s_url, _s_log, proc in server_procs:
            _terminate_process(proc, f"rollout_server_gpu{gpu_id}")
        for fh in log_handles:
            try:
                fh.close()
            except OSError:
                pass
        telemetry.stop()

    if rc != 0:
        print(  # noqa: T201
            f"[run_hf_job] Training exited with rc={rc}.\n--- trainer log tail ---\n{_tail_file(trainer_log_path)}",
            flush=True,
        )
        return rc

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="GRPO YAML config path.")
    parser.add_argument("--model", help="Override model_name_or_path from config.")
    parser.add_argument("--dataset", help="Override dataset path in the generated effective YAML config.")
    parser.add_argument("--pad-token", help="Override pad_token from config.")
    parser.add_argument("--output-dir", type=Path, help="Override output_dir from config.")
    parser.add_argument("--rollout-server-url", help="Override rollout_server_url from config.")
    parser.add_argument("--trainer-gpu", default="0", help="CUDA_VISIBLE_DEVICES for the trainer (default: 0).")
    parser.add_argument("--rollout-gpu", default="1", help="CUDA_VISIBLE_DEVICES for a single rollout server (default: 1).")
    parser.add_argument(
        "--rollout-gpus",
        default=None,
        help="Optional comma-separated GPU IDs to launch one colocated rollout server per GPU (e.g. '0,1' on ports base, base+1).",
    )
    parser.add_argument(
        "--trainer-nproc",
        type=int,
        default=1,
        help=(
            "Number of trainer GPUs/processes (default: 1). When > 1, launches the trainer via "
            "`torchrun --nproc_per_node=N --standalone -m recipes.writing_assistant.train` on GPUs 0..N-1 "
            "with the rollout server colocated on GPU N-1 (with /sleep before torchrun and /wake before --verify-adapter)."
        ),
    )
    parser.add_argument(
        "--colocated-single-gpu",
        action="store_true",
        help=(
            "Run rollout server and trainer on GPU 0 with colocated /sleep + /wake "
            "(forces enable_prefetch=false, colocated_rollout_sleep=true, and wakes the server before --verify-adapter)."
        ),
    )
    parser.add_argument("--max-batch-size", type=int, default=24)
    parser.add_argument("--batch-wait-ms", type=float, default=75.0)
    parser.add_argument(
        "--experts-implementation",
        default="batched_mm",
        choices=("auto", "batched_mm"),
        help="Rollout server MoE backend for small cached decode batches (default: batched_mm).",
    )
    parser.add_argument(
        "--compile-decode",
        action="store_true",
        help="Enable bucketed CUDA Graph decode capture on the transformers rollout server.",
    )
    parser.add_argument(
        "--compile-decode-buckets",
        type=int,
        nargs="+",
        help="Optional explicit decode batch buckets forwarded to --compile-decode-buckets.",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=32768,
        help="Static KV cache / max sequence length forwarded to the rollout server (default: 32768).",
    )
    parser.add_argument("--nccl-timeout-minutes", type=int, default=105)
    parser.add_argument("--health-timeout-s", type=float, default=DEFAULT_HEALTH_TIMEOUT_S)
    parser.add_argument("--telemetry-interval-s", type=float, default=DEFAULT_TELEMETRY_INTERVAL_S)
    parser.add_argument(
        "--zero-gpu-kill-seconds",
        type=float,
        default=float(os.environ.get("ZERO_GPU_KILL_SECONDS", DEFAULT_ZERO_GPU_KILL_SECONDS)),
        help="Kill job if all GPUs stay < 2%% util for this many seconds once training has used a GPU (0 disables).",
    )
    parser.add_argument(
        "--startup-grace-s",
        type=float,
        default=DEFAULT_STARTUP_GRACE_S,
        help="Idle limit after the trainer starts and before any GPU has worked (model load, dataset mapping).",
    )
    parser.add_argument(
        "--verify-adapter",
        action="store_true",
        help="After training exits cleanly, load the saved PEFT adapter and verify non-zero LoRA weights + forward pass.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip training and only run PEFT adapter verification.",
    )
    parser.add_argument("--adapter-dir", type=Path, help="Explicit adapter directory for verification.")
    parser.add_argument("--verify-device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        help="Optional directory for harvesting Stage-2 snapshots (sets WA_SNAPSHOT_DIR for trainer).",
    )
    parser.add_argument("train_args", nargs=argparse.REMAINDER, help="Extra arguments forwarded to train.py.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.train_args and args.train_args[0] == "--":
        args.train_args = args.train_args[1:]
    raise SystemExit(run_job(args))


if __name__ == "__main__":
    main()
