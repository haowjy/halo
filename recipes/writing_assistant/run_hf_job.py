"""Self-contained HF Jobs wrapper for 2xH200 Inkling-2-Mini GRPO runs.

Starts the Transformers rollout server on GPU 1, logs 5-second nvidia-smi telemetry to
`<output_dir>/gpu_telemetry.csv`, runs a zero-GPU-utilization hang watchdog, launches
`recipes.writing_assistant.train` on GPU 0 with `DIST_NCCL_TIMEOUT_MINUTES=105` and
`HALO_DATASET_NUM_PROC=1`, tears everything down cleanly in `finally`, and optionally
verifies the saved PEFT adapter loads through the rollout server with non-zero LoRA weights and
finite logits.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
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
                    ]
                )
                handle.flush()
            while not self._stop.is_set():
                rows = _query_nvidia_smi()
                now_mono = time.monotonic()
                now_iso = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
                for idx, util, mem_used, mem_total, power in rows:
                    writer.writerow([now_iso, idx, f"{util:.1f}", mem_used, mem_total, power])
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


def verify_adapter(base_model: str, adapter_dir: Path, *, device: str = "auto") -> dict[str, Any]:
    """Load the saved adapter the way the rollout server does, check non-zero LoRA weights and finite logits."""
    import torch  # noqa: PLC0415 - heavy runtime import

    from scripts.inference.transformers_rollout_server import (  # noqa: PLC0415
        LoadAdapterRequest,
        ServerSettings,
        load_server,
    )

    print(f"[run_hf_job] Verifying adapter {adapter_dir} on {base_model} ({device})", flush=True)  # noqa: T201
    # Inkling-2-Mini is an image-text-to-text model with Halo patches: the server picks the loader and resolves
    # the adapter layout, so this checks the same path rollouts and evals load the adapter through.
    server = load_server(ServerSettings(model=base_model, device=device))
    server.load_adapter(LoadAdapterRequest(lora_name="verify", lora_path=str(adapter_dir)))
    model = server.base

    lora_b_count = 0
    nonzero_lora_b = 0
    max_lora_b_norm = 0.0
    for name, param in model.named_parameters():
        if "lora_B" in name:
            lora_b_count += 1
            norm = float(param.detach().float().norm().item())
            if norm > 0.0:
                nonzero_lora_b += 1
                max_lora_b_norm = max(max_lora_b_norm, norm)
    if lora_b_count == 0:
        raise RuntimeError(f"No lora_B parameters found in adapter {adapter_dir}")
    if nonzero_lora_b == 0:
        raise RuntimeError(f"All {lora_b_count} lora_B parameters in {adapter_dir} are zero (untrained checkpoint)")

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
    model = args.model or cfg.get("model_name_or_path")
    if not model:
        raise ValueError("model_name_or_path missing from config and --model not provided")
    output_dir = Path(args.output_dir or cfg.get("output_dir") or "/tmp/writing-assistant-inkling2-mini-grpo")
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.verify_only:
        adapter_dir = args.adapter_dir or find_latest_adapter_dir(output_dir)
        verify_adapter(model, adapter_dir, device=args.verify_device)
        return 0

    pad_token = args.pad_token if args.pad_token is not None else cfg.get("pad_token")
    rollout_url = args.rollout_server_url or cfg.get("rollout_server_url") or "http://127.0.0.1:8000"
    host, port = _parse_server_host_port(rollout_url)
    health_url = f"http://{host}:{port}/health"

    server_log_path = output_dir / "rollout_server.log"
    trainer_log_path = output_dir / "trainer.log"
    telemetry_csv_path = output_dir / "gpu_telemetry.csv"

    telemetry = _GpuTelemetryAndWatchdog(
        telemetry_csv_path,
        interval_s=args.telemetry_interval_s,
        zero_gpu_kill_seconds=args.zero_gpu_kill_seconds,
        startup_grace_s=args.startup_grace_s,
    )
    server_proc: subprocess.Popen[Any] | None = None
    trainer_proc: subprocess.Popen[Any] | None = None

    def _handle_signal(signum: int, _frame: Any) -> None:
        print(f"[run_hf_job] Received signal {signum}; shutting down.", flush=True)  # noqa: T201
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    server_cmd = [
        sys.executable,
        "-m",
        "scripts.inference.transformers_rollout_server",
        "--model",
        str(model),
        "--host",
        host,
        "--port",
        str(port),
        "--max-batch-size",
        str(args.max_batch_size),
        "--batch-wait-ms",
        str(args.batch_wait_ms),
    ]
    if pad_token:
        server_cmd.extend(["--pad-token", str(pad_token)])

    trainer_cmd = [
        sys.executable,
        "-m",
        "recipes.writing_assistant.train",
        str(args.config),
        *args.train_args,
    ]

    server_env = os.environ.copy()
    server_env["CUDA_VISIBLE_DEVICES"] = str(args.rollout_gpu)
    trainer_env = os.environ.copy()
    trainer_env["CUDA_VISIBLE_DEVICES"] = str(args.trainer_gpu)
    trainer_env.setdefault("DIST_NCCL_TIMEOUT_MINUTES", str(args.nccl_timeout_minutes))
    trainer_env.setdefault("HALO_DATASET_NUM_PROC", "1")

    rc = 1
    try:
        telemetry.start()
        print(f"[run_hf_job] Starting rollout server on GPU {args.rollout_gpu}: {' '.join(server_cmd)}", flush=True)  # noqa: T201
        with server_log_path.open("wb") as server_log_handle:
            server_proc = subprocess.Popen(  # noqa: S603 - controlled argv
                server_cmd,
                env=server_env,
                stdout=server_log_handle,
                stderr=subprocess.STDOUT,
            )
            _wait_for_health(health_url, server_proc, server_log_path, timeout_s=args.health_timeout_s)

            print(f"[run_hf_job] Starting trainer on GPU {args.trainer_gpu}: {' '.join(trainer_cmd)}", flush=True)  # noqa: T201
            with trainer_log_path.open("wb") as trainer_log_handle:
                trainer_proc = subprocess.Popen(  # noqa: S603 - controlled argv
                    trainer_cmd,
                    env=trainer_env,
                    stdout=trainer_log_handle,
                    stderr=subprocess.STDOUT,
                )
                telemetry.watchdog_armed.set()
                while True:
                    rc_poll = trainer_proc.poll()
                    if rc_poll is not None:
                        rc = rc_poll
                        break
                    if server_proc.poll() is not None:
                        print(  # noqa: T201
                            f"[run_hf_job] Rollout server exited unexpectedly (rc={server_proc.returncode}).\n"
                            f"--- rollout server log tail ---\n{_tail_file(server_log_path)}\n"
                            f"--- trainer log tail ---\n{_tail_file(trainer_log_path)}",
                            flush=True,
                        )
                        _terminate_process(trainer_proc, "trainer")
                        rc = 1
                        break
                    if telemetry.watchdog_triggered.is_set():
                        print(  # noqa: T201
                            "[run_hf_job] Hang watchdog firing — dumping log tails before termination.\n"
                            f"--- trainer log tail ---\n{_tail_file(trainer_log_path)}\n"
                            f"--- rollout server log tail ---\n{_tail_file(server_log_path)}",
                            flush=True,
                        )
                        _terminate_process(trainer_proc, "trainer")
                        rc = 124
                        break
                    time.sleep(2.0)
    finally:
        _terminate_process(trainer_proc, "trainer")
        _terminate_process(server_proc, "rollout_server")
        telemetry.stop()

    if rc != 0:
        print(  # noqa: T201
            f"[run_hf_job] Training exited with rc={rc}.\n--- trainer log tail ---\n{_tail_file(trainer_log_path)}",
            flush=True,
        )
        return rc

    if args.verify_adapter:
        adapter_dir = args.adapter_dir or find_latest_adapter_dir(output_dir)
        verify_adapter(model, adapter_dir, device=args.verify_device)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="GRPO YAML config path.")
    parser.add_argument("--model", help="Override model_name_or_path from config.")
    parser.add_argument("--pad-token", help="Override pad_token from config.")
    parser.add_argument("--output-dir", type=Path, help="Override output_dir from config.")
    parser.add_argument("--rollout-server-url", help="Override rollout_server_url from config.")
    parser.add_argument("--trainer-gpu", default="0", help="CUDA_VISIBLE_DEVICES for the trainer (default: 0).")
    parser.add_argument("--rollout-gpu", default="1", help="CUDA_VISIBLE_DEVICES for the rollout server (default: 1).")
    parser.add_argument("--max-batch-size", type=int, default=16)
    parser.add_argument("--batch-wait-ms", type=float, default=75.0)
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
