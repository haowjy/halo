#!/usr/bin/env python3
"""Daytona CPU sandbox snapshot builder, crops volume syncer, and sharded morphometry rollout runner.

Runs `scripts/environments/morphometry/eval.py` inside 1..N parallel Daytona Sysbox CPU sandboxes
(max 4 CPU / 8 GB RAM / 10 GB disk per sandbox) with `HALO_BWRAP_SYSBOX=1` against a remote vLLM server.

Usage:
  uv run --with pyyaml --with 'daytona[v0-sdk]' python3 daytona_rollout.py build-snapshot
  uv run --with pyyaml --with 'daytona[v0-sdk]' python3 daytona_rollout.py sync-crops
  uv run --with pyyaml --with 'daytona[v0-sdk]' python3 daytona_rollout.py run \
      --server-url https://... --model Qwen/Qwen4-35B-A3B \
      --tasks-path <release>/eval.jsonl \
      --contract-path <release>/eval_contract.yaml \
      --traj-path /tmp/out/trajectories.jsonl --out-json-path /tmp/out/eval_results.json \
      --num-samples 1 --max-workers 48 --num-shards 6
  uv run --with pyyaml --with 'daytona[v0-sdk]' python3 daytona_rollout.py cleanup SANDBOX_ID
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import shlex
import subprocess
import tarfile
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import yaml

DEFAULT_SNAPSHOT_NAME = "halo-morphometry-cpu-v1"
DEFAULT_VOLUME_NAME = "halo-c15b3-crops"
DEFAULT_CROPS_LOCAL = "candidate15b3/crops"
DEFAULT_WORKTREE = "."
CROPS_MOUNT_PATH = "/mnt/crops"

# Daytona per-sandbox ceiling (verified empirically): 4 CPU, 8 GB RAM, 10 GB disk.
SANDBOX_CPU = 4
SANDBOX_MEMORY_GB = 8
SANDBOX_DISK_GB = 10


def _load_api_key() -> str:
    key = os.environ.get("DAYTONA_API_KEY", "").strip()
    if key:
        return key
    raise RuntimeError("DAYTONA_API_KEY is not set; export it before running this command")


def _client():
    from daytona import Daytona, DaytonaConfig  # noqa: PLC0415

    return Daytona(DaytonaConfig(api_key=_load_api_key())).v0


def build_snapshot(snapshot_name: str = DEFAULT_SNAPSHOT_NAME, *, force: bool = False) -> None:
    from daytona.v0 import CreateSnapshotParams, Image, Resources  # noqa: PLC0415

    d = _client()
    existing = {s.name: s for s in d.snapshot.list().items}
    if snapshot_name in existing:
        if not force:
            snap = existing[snapshot_name]
            print(
                f"[daytona] Snapshot {snapshot_name!r} already exists (state={snap.state}, cpu={snap.cpu}, mem={snap.mem}, disk={snap.disk}). Use --force to rebuild."
            )
            return
        print(f"[daytona] Deleting existing snapshot {snapshot_name!r}...", flush=True)
        d.snapshot.delete(existing[snapshot_name])
        for _ in range(30):
            names = {s.name for s in d.snapshot.list().items}
            if snapshot_name not in names:
                break
            time.sleep(2)

    # Slim CPU-only image: Python 3.12 + bubblewrap + util-linux + CPU PyTorch + Halo eval & morphometry deps.
    # Exact versions aligned with Halo 1.3.1 (CPU torch wheel avoids ~4 GB CUDA bloat).
    halo_pkgs = [
        "numpy==2.4.6",
        "scipy==1.17.1",
        "pandas==2.3.3",
        "pillow==13.0.0",
        "scikit-learn==1.9.0",
        "transformers==5.26.0",
        "tokenizers>=0.23.1,<0.24.0",
        "huggingface-hub>=2.5.0,<3.0.0",
        "datasets==5.2.0",
        "pyarrow>=24.0.0,<25.0.0",
        "openai==1.109.1",
        "accelerate==1.11.0",
        "peft==0.22.0",
        "trl==1.14.2",
        "kernels==0.19.1",
        "pydantic==2.12.3",
        "pydantic-settings",
        "ruamel.yaml==0.19.1",
        "pyyaml",
        "mcp==1.30.0",
        "backoff>=2.2.1,<3.0.0",
        "rich",
        "httpx",
        "anyio>=4.13,<5.0",
        "psutil",
        "tabulate>=0.9.0,<0.10.0",
        "typer>=0.25.1,<0.26.0",
        "click>=8.1.0,<9.0.0",
        "boto3>=1.35.0,<2.0.0",
        "s3fs>=2024.6.0",
        "ddgs>=9.10.0,<10.0.0",
        "ray[default]==2.58.0",
        "multiprocess>=0.70.19,<0.71.0",
        "einops",
        "safetensors",
        "sentencepiece",
        "protobuf",
        "triton",
        "flash-linear-attention==0.6.0",
        "fla-core==0.6.0",
        "pytest>=9.0.1,<10.0.0",
        "pytest-xdist>=3.8,<4",
    ]
    pkg_str = " ".join(shlex.quote(p) for p in halo_pkgs)

    image = (
        Image.debian_slim("3.12")
        .run_commands(
            "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "
            "bubblewrap util-linux git curl ca-certificates procps ripgrep fd-find gcc g++ libgomp1 libglib2.0-0 "
            "&& rm -rf /var/lib/apt/lists/*",
            "pip install --no-cache-dir uv",
            "uv pip install --system --no-cache --index-url https://download.pytorch.org/whl/cpu torch torchvision",
            f"uv pip install --system --no-cache {pkg_str}",
        )
        .env(
            {
                "HALO_BWRAP_SYSBOX": "1",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "PYTHONUNBUFFERED": "1",
            }
        )
    )

    print(
        f"[daytona] Building snapshot {snapshot_name!r} ({SANDBOX_CPU} CPU, {SANDBOX_MEMORY_GB} GB RAM, {SANDBOX_DISK_GB} GB disk)...",
        flush=True,
    )
    t0 = time.time()
    snap = d.snapshot.create(
        CreateSnapshotParams(
            name=snapshot_name,
            image=image,
            resources=Resources(cpu=SANDBOX_CPU, memory=SANDBOX_MEMORY_GB, disk=SANDBOX_DISK_GB),
        ),
        on_logs=lambda line: print(f"  [build] {line}", end="" if line.endswith("\n") else "\n", flush=True),
    )
    print(
        f"[daytona] Snapshot {snap.name!r} ready in {time.time() - t0:.1f}s (state={snap.state}, size={getattr(snap, 'size', '?')})",
        flush=True,
    )


def _get_or_create_volume(d, volume_name: str):
    for v in d.volume.list():
        if v.name == volume_name:
            return v
    print(f"[daytona] Creating volume {volume_name!r}...", flush=True)
    vol = d.volume.create(volume_name)
    # Wait for volume to become ready
    for _ in range(60):
        vol = d.volume.get(volume_name)
        state = str(getattr(vol, "state", "")).lower()
        if "ready" in state:
            return vol
        time.sleep(2)
    raise TimeoutError(f"Volume {volume_name!r} did not become ready")


def sync_crops(
    local_crops_dir: str = DEFAULT_CROPS_LOCAL,
    volume_name: str = DEFAULT_VOLUME_NAME,
    snapshot_name: str = DEFAULT_SNAPSHOT_NAME,
    *,
    force: bool = False,
) -> None:
    """Upload candidate15b3 crops tarball once into a reusable Daytona Volume."""
    from daytona.v0 import CreateSandboxFromSnapshotParams, VolumeMount  # noqa: PLC0415

    local_dir = Path(local_crops_dir).resolve()
    if not local_dir.is_dir():
        raise FileNotFoundError(f"Crops directory not found: {local_dir}")

    d = _client()
    vol = _get_or_create_volume(d, volume_name)
    print(f"[daytona] Using volume {vol.name!r} (id={vol.id}, state={vol.state})", flush=True)

    sb = d.create(
        CreateSandboxFromSnapshotParams(
            snapshot=snapshot_name,
            name=f"halo-sync-crops-{int(time.time())}",
            auto_stop_interval=300,
            volumes=[VolumeMount(volume_id=vol.id, mount_path=CROPS_MOUNT_PATH)],
        ),
        timeout=300,
    )
    try:
        marker = f"{CROPS_MOUNT_PATH}/.sync_complete"
        if not force:
            chk = sb.process.exec(f"test -f {marker} && cat {marker}", timeout=30)
            if chk.exit_code == 0 and chk.result.strip():
                print(f"[daytona] Volume {volume_name!r} already synced: {chk.result.strip()}", flush=True)
                return

        print(f"[daytona] Packing {local_dir} into tar.gz...", flush=True)
        t0 = time.time()
        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
            tar_path = Path(tf.name)
        try:
            with tarfile.open(tar_path, "w:gz", compresslevel=1) as tar:
                for entry in sorted(local_dir.iterdir()):
                    tar.add(entry, arcname=entry.name)
            size_mb = tar_path.stat().st_size / (1024 * 1024)
            print(f"[daytona] Packed {size_mb:.1f} MB in {time.time() - t0:.1f}s; uploading to sandbox...", flush=True)
            t1 = time.time()
            sb.fs.upload_file(str(tar_path), "/tmp/crops.tar.gz")
            print(f"[daytona] Uploaded in {time.time() - t1:.1f}s; extracting into {CROPS_MOUNT_PATH}...", flush=True)
        finally:
            tar_path.unlink(missing_ok=True)

        t2 = time.time()
        # Store as a single archive on the S3/FUSE volume (fast single write; extracted to local NVMe /tmp/crops per sandbox).
        res = sb.process.exec(
            f"rm -f {marker} && "
            f"cp /tmp/crops.tar.gz {CROPS_MOUNT_PATH}/crops.tar.gz && "
            f"rm -f /tmp/crops.tar.gz && "
            f"echo 'synced_at={int(time.time())} bytes='$(stat -c%s {CROPS_MOUNT_PATH}/crops.tar.gz) > {marker} && "
            f"cat {marker} && ls -lh {CROPS_MOUNT_PATH}/crops.tar.gz",
            timeout=300,
        )
        if res.exit_code != 0:
            raise RuntimeError(f"Failed to store crops archive in volume: {res.result}")
        print(f"[daytona] Crops archive synced in {time.time() - t2:.1f}s:\n{res.result.strip()}", flush=True)
    finally:
        sb.delete()
        print(f"[daytona] Deleted sync sandbox {sb.id}", flush=True)


def make_repo_tarball(worktree: Path) -> bytes:
    """Ship only committed files; ignored credentials and worktree metadata never enter the upload."""
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=worktree, check=True)
    return subprocess.check_output(["git", "archive", "--format=tar.gz", "HEAD"], cwd=worktree)


def _rewrite_contract_yaml(contract_text: str, remote_tasks_path: str, remote_crop_library: str) -> str:
    contract = yaml.safe_load(contract_text)
    contract.setdefault("environment_kwargs", {}).update(
        tasks_path=remote_tasks_path, crop_library=remote_crop_library
    )
    return yaml.safe_dump(contract, sort_keys=False)


def _shard_jsonl_round_robin(tasks_path: Path, num_shards: int) -> list[tuple[list[int], list[str]]]:
    """Split JSONL lines round-robin across shards so LPT-sorted tasks stay balanced."""
    lines = [ln for ln in tasks_path.read_text().splitlines() if ln.strip()]
    shards: list[tuple[list[int], list[str]]] = [([], []) for _ in range(num_shards)]
    for idx, line in enumerate(lines):
        s_idx = idx % num_shards
        shards[s_idx][0].append(idx)
        shards[s_idx][1].append(line)
    return [s for s in shards if s[1]]


def _merge_outputs(
    shard_outputs: list[dict[str, Any]],
    *,
    orig_tasks_path: str,
    num_samples: int,
    contract_path: str,
    traj_out_path: Path,
    eval_out_path: Path,
) -> tuple[int, int]:
    """Merge per-shard eval_results.json and trajectories.jsonl in original task order."""
    tasks = [json.loads(line)["id"] for line in Path(orig_tasks_path).read_text().splitlines() if line.strip()]
    merged_results: list[tuple[int, dict[str, Any]]] = []
    meta_obj = None
    merged_episodes = []
    seeds = []
    for shard in shard_outputs:
        indices = shard["orig_indices"]
        results = json.loads(shard["local_eval_json"].read_text())
        if len(results) != len(indices):
            raise ValueError("incomplete shard eval results")
        for idx, result in zip(indices, results, strict=True):
            if result["id"] != tasks[idx] or len(result["samples"]) != num_samples:
                raise ValueError(f"wrong task or sample count for row {idx}")
            merged_results.append((idx, result))
        with shard["local_traj_jsonl"].open() as stream:
            meta = json.loads(next(stream))
            if meta["type"] != "meta" or meta["num_samples"] != num_samples:
                raise ValueError("invalid trajectory metadata")
            seeds.append({"seed": meta["seed"], "indices": indices})
            if meta_obj is None:
                meta_obj = {**meta, "dataset": orig_tasks_path}
            seen = set()
            for line in stream:
                obj = json.loads(line)
                row, sample = obj["index"], obj["sample_index"]
                if (
                    obj["type"] != "episode"
                    or not 0 <= row < len(indices)
                    or not 0 <= sample < num_samples
                    or (row, sample) in seen
                ):
                    raise ValueError("invalid or duplicate shard episode")
                seen.add((row, sample))
                idx = indices[row]
                if tasks[idx] != obj["id"]:
                    raise ValueError(f"wrong trajectory for row {idx}")
                obj["index"] = idx
                merged_episodes.append((idx, sample, obj))
            if len(seen) != len(indices) * num_samples:
                raise ValueError("missing shard episodes")
    if sorted(i for i, _ in merged_results) != list(range(len(tasks))) or meta_obj is None:
        raise ValueError("incomplete shard set")
    meta_obj.update(dataset=orig_tasks_path, training_config=contract_path, shard_seeds=seeds)
    meta_obj.pop("seed", None)
    if "env_kwargs" in meta_obj:
        meta_obj["env_kwargs"]["tasks_path"] = orig_tasks_path
        meta_obj["env_kwargs"]["crop_library"] = str(Path(orig_tasks_path).resolve().parent / "crops")

    merged_results.sort(key=lambda pair: pair[0])
    eval_out_path.parent.mkdir(parents=True, exist_ok=True)
    eval_out_path.write_text(json.dumps([r for _, r in merged_results], indent=2, default=str))

    merged_episodes.sort(key=lambda tup: (tup[0], tup[1]))
    traj_out_path.parent.mkdir(parents=True, exist_ok=True)
    with traj_out_path.open("w") as fh:
        if meta_obj is not None:
            fh.write(json.dumps(meta_obj, default=str) + "\n")
        for _, _, ep in merged_episodes:
            fh.write(json.dumps(ep, default=str) + "\n")

    return len(merged_results), len(merged_episodes)


def run_sharded_eval(
    *,
    server_url: str,
    model_name: str,
    tasks_path: str,
    contract_path: str,
    traj_path: str,
    out_json_path: str,
    num_samples: int,
    max_workers: int,
    num_shards: int = 0,
    sandbox_concurrency: int = SANDBOX_CPU,
    seed: int = 42,
    timeout_s: int = 13500,
    snapshot_name: str = DEFAULT_SNAPSHOT_NAME,
    volume_name: str = DEFAULT_VOLUME_NAME,
    worktree: str = DEFAULT_WORKTREE,
    keep_sandboxes_on_error: bool = False,
    api_key_env: str = "",
    extra_body: str = "",
) -> int:
    """Launch 1..N parallel Daytona sandboxes, run eval.py detached in each, monitor, merge, and delete."""
    from daytona.v0 import CreateSandboxFromSnapshotParams, VolumeMount  # noqa: PLC0415

    t_start = time.time()
    tasks_file = Path(tasks_path).resolve()
    contract_file = Path(contract_path).resolve()
    traj_out = Path(traj_path).resolve()
    eval_out = Path(out_json_path).resolve()
    if min(num_samples, max_workers, sandbox_concurrency) < 1:
        raise ValueError("num_samples, max_workers and sandbox_concurrency must be positive")
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    if traj_out.exists() or eval_out.exists():
        raise FileExistsError("use fresh output paths; existing rollout artifacts will not be overwritten")
    shard_dir = Path(tempfile.mkdtemp(prefix="daytona_shards_", dir=eval_out.parent))

    # Auto-size shards: ~8 async workers per 4-CPU sandbox (4 concurrent bwrap slots each -> 12 shards for 48 workers,
    # or 6 shards for 48 workers at 8 workers/shard since episodes spend ~85% of wall time waiting on vLLM HTTP).
    if num_shards <= 0:
        num_shards = max(1, math.ceil(max_workers / 8))

    shards = _shard_jsonl_round_robin(tasks_file, num_shards)
    actual_shards = len(shards)
    if not actual_shards or actual_shards > max_workers:
        raise ValueError("nonempty shard count must be between one and max_workers")
    workers_per_shard = math.ceil(max_workers / actual_shards)
    print(
        f"[daytona] Launching {actual_shards} shard(s) x {workers_per_shard} workers "
        f"(HALO_SANDBOX_MAX_CONCURRENCY={sandbox_concurrency} per 4-CPU sandbox) "
        f"for {sum(len(s[1]) for s in shards)} tasks x {num_samples} samples",
        flush=True,
    )

    d = _client()
    vol = d.volume.get(volume_name)
    repo_tar = make_repo_tarball(Path(worktree).resolve())
    print(f"[daytona] Packed repo checkout: {len(repo_tar) / (1024 * 1024):.1f} MB", flush=True)
    contract_text = contract_file.read_text()

    run_tag = f"halo-rollout-{uuid.uuid4().hex[:12]}"
    sandboxes: list[tuple[int, Any]] = []
    shard_meta: list[dict[str, Any]] = []
    any_error = False

    def _start_shard(shard_idx: int, orig_indices: list[int], lines: list[str]) -> tuple[int, Any, dict[str, Any]]:
        sb_name = f"{run_tag}-s{shard_idx}"
        sb_env: dict[str, str] = {
            "HALO_BWRAP_SYSBOX": "1",
            "HALO_SANDBOX_MAX_CONCURRENCY": str(sandbox_concurrency),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONPATH": "/workspace",
        }
        if extra_body:
            sb_env.update(HALO_EVAL_EXTRA_BODY=extra_body)
        if api_key_env:
            key_val = os.environ.get(api_key_env, "").strip()
            if not key_val:
                raise RuntimeError(f"API key env var {api_key_env} is not set; export it before running")
            sb_env["OPENAI_API_KEY"] = key_val
        sb = d.create(
            CreateSandboxFromSnapshotParams(
                snapshot=snapshot_name,
                name=sb_name,
                auto_stop_interval=300,
                volumes=[VolumeMount(volume_id=vol.id, mount_path=CROPS_MOUNT_PATH)],
                env_vars=sb_env,
            ),
            timeout=300,
        )
        sandboxes.append((shard_idx, sb))
        print(f"[daytona] Created shard {shard_idx}: {sb.id}", flush=True)
        workers = max_workers // actual_shards + (shard_idx < max_workers % actual_shards)
        remote_tasks = "/tmp/shard_tasks.jsonl"
        remote_contract = "/tmp/shard_contract.yaml"
        remote_traj = "/tmp/shard_trajectories.jsonl"
        remote_eval = "/tmp/shard_eval_results.json"
        local_crops_dir = "/tmp/crops"

        sb.fs.upload_file(repo_tar, "/tmp/repo.tar.gz")
        sb.fs.upload_file(("\n".join(lines) + "\n").encode("utf-8"), remote_tasks)
        rewritten = _rewrite_contract_yaml(contract_text, remote_tasks, local_crops_dir)
        sb.fs.upload_file(rewritten.encode("utf-8"), remote_contract)

        unpack = sb.process.exec(
            f"mkdir -p /workspace {local_crops_dir} && "
            f"tar -xzf /tmp/repo.tar.gz -C /workspace && rm -f /tmp/repo.tar.gz && "
            f"tar -xzf {CROPS_MOUNT_PATH}/crops.tar.gz -C {local_crops_dir}",
            timeout=180,
        )
        if unpack.exit_code != 0:
            raise RuntimeError(f"Shard {shard_idx} unpack failed: {unpack.result}")

        eval_cmd = (
            f"cd /workspace && "
            f"HALO_BWRAP_SYSBOX=1 "
            f"HALO_SANDBOX_MAX_CONCURRENCY={sandbox_concurrency} "
            f"OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
            f"PYTHONPATH=/workspace "
            f"python3 -m scripts.environments.morphometry.eval "
            f"--dataset {shlex.quote(remote_tasks)} "
            f"--training_config {shlex.quote(remote_contract)} "
            f"--server-url {shlex.quote(server_url)} "
            f"--model {shlex.quote(model_name)} "
            f"--num_samples {num_samples} "
            f"--max_workers {workers} "
            f"--save_reasoning "
            f"--save_trajectories {shlex.quote(remote_traj)} "
            f"--output_path {shlex.quote(remote_eval)} "
            f"--seed {seed + shard_idx}"
        )
        # Launch detached so a client disconnect or crash never kills in-flight rollouts.
        wrapper_sh = f"#!/bin/bash\nset -o pipefail\n{eval_cmd}\nrc=$?\necho $rc > /tmp/eval.rc\nexit $rc\n"
        sb.fs.upload_file(wrapper_sh.encode("utf-8"), "/tmp/run_eval.sh")
        launch = sb.process.exec(
            "nohup bash /tmp/run_eval.sh > /tmp/eval.log 2>&1 < /dev/null & echo $! > /tmp/eval.pid && cat /tmp/eval.pid",
            timeout=30,
        )
        if launch.exit_code != 0:
            raise RuntimeError(f"Shard {shard_idx} launch failed: {launch.result}")
        pid = launch.result.strip().splitlines()[-1]
        print(f"[daytona] Shard {shard_idx} ({sb.id}) started pid={pid} ({len(lines)} tasks)", flush=True)
        meta = {
            "shard_idx": shard_idx,
            "sandbox_id": sb.id,
            "orig_indices": orig_indices,
            "num_tasks": len(lines),
            "remote_traj": remote_traj,
            "remote_eval": remote_eval,
            "local_traj_jsonl": shard_dir / f"shard_{shard_idx}_trajectories.jsonl",
            "local_eval_json": shard_dir / f"shard_{shard_idx}_eval_results.json",
            "local_log": shard_dir / f"shard_{shard_idx}_eval.log",
            "rc": None,
        }
        return shard_idx, sb, meta

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(actual_shards, 8)) as pool:
            futs = [pool.submit(_start_shard, i, idxs, lns) for i, (idxs, lns) in enumerate(shards)]
            for fut in concurrent.futures.as_completed(futs):
                s_idx, sb, meta = fut.result()
                shard_meta.append(meta)

        sandboxes.sort(key=lambda p: p[0])
        shard_meta.sort(key=lambda m: m["shard_idx"])
        sb_by_idx = dict(sandboxes)

        # Monitor until all shards finish or timeout_s is reached.
        deadline = t_start + timeout_s
        pending = {m["shard_idx"] for m in shard_meta}
        while pending:
            if time.time() > deadline:
                any_error = True
                print(f"[daytona] Timeout ({timeout_s}s) waiting for shards {sorted(pending)}", flush=True)
                break
            time.sleep(10)
            status_parts = []
            for m in shard_meta:
                s_idx = m["shard_idx"]
                if s_idx not in pending:
                    continue
                sb = sb_by_idx[s_idx]
                try:
                    chk = sb.process.exec(
                        "if [ -f /tmp/eval.rc ]; then echo DONE:$(cat /tmp/eval.rc); "
                        "elif kill -0 $(cat /tmp/eval.pid 2>/dev/null || echo 0) 2>/dev/null; then "
                        "echo RUNNING:$(tail -n 1 /tmp/eval.log 2>/dev/null | cut -c1-100); "
                        "else echo DEAD; fi",
                        timeout=30,
                    )
                    line = chk.result.strip()
                except Exception as exc:
                    status_parts.append(f"s{s_idx}=POLL_RETRY({type(exc).__name__})")
                    continue
                if line.startswith("DONE:"):
                    rc = int(line.split(":", 1)[1].strip())
                    m["rc"] = rc
                    pending.discard(s_idx)
                    if rc != 0:
                        any_error = True
                    status_parts.append(f"s{s_idx}=DONE(rc={rc})")
                elif line == "DEAD":
                    m["rc"] = -1
                    pending.discard(s_idx)
                    any_error = True
                    status_parts.append(f"s{s_idx}=DEAD")
                else:
                    status_parts.append(f"s{s_idx}={line[:60]}")
            elapsed = time.time() - t_start
            print(f"[daytona t={elapsed:.0f}s] " + " | ".join(status_parts), flush=True)

        # Download outputs from every shard.
        for m in shard_meta:
            s_idx = m["shard_idx"]
            sb = sb_by_idx[s_idx]
            for remote, local in (
                ("/tmp/eval.log", m["local_log"]),
                (m["remote_eval"], m["local_eval_json"]),
                (m["remote_traj"], m["local_traj_jsonl"]),
            ):
                try:
                    data = sb.fs.download_file(remote)
                    local.write_bytes(data)
                except Exception as exc:
                    if remote != "/tmp/eval.log":
                        any_error = True
                    print(f"[daytona] Shard {s_idx} could not download {remote}: {exc}", flush=True)

        if any_error:
            return 1
        n_res, n_ep = _merge_outputs(
            shard_meta,
            orig_tasks_path=tasks_path,
            num_samples=num_samples,
            contract_path=contract_path,
            traj_out_path=traj_out,
            eval_out_path=eval_out,
        )
        print(
            f"[daytona] Merged {n_res} results -> {eval_out}, {n_ep} episodes -> {traj_out} "
            f"(wall={time.time() - t_start:.1f}s)",
            flush=True,
        )
        return 0
    except BaseException:
        any_error = True
        raise
    finally:
        if keep_sandboxes_on_error and any_error:
            print("[daytona] Keeping sandboxes for debugging (--keep-sandboxes-on-error).", flush=True)
        else:
            cleanup_errors = []
            for s_idx, sb in sandboxes:
                try:
                    sb.delete()
                    print(f"[daytona] Deleted shard {s_idx} sandbox {sb.id}", flush=True)
                except Exception as exc:
                    cleanup_errors.append(sb.id)
                    print(f"[daytona] Warning: failed to delete sandbox {sb.id}: {exc}", flush=True)
            if cleanup_errors and not any_error:
                raise RuntimeError(f"Failed to delete sandboxes: {cleanup_errors}")


def cleanup_sandboxes(sandbox_ids: list[str]) -> None:
    d = _client()
    for sandbox_id in sandbox_ids:
        d.get(sandbox_id).delete()


def main() -> None:
    p = argparse.ArgumentParser(description="Daytona CPU rollout runner for Halo morphometry")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_snap = sub.add_parser("build-snapshot", help="Build reusable slim Daytona CPU snapshot")
    p_snap.add_argument("--snapshot-name", default=DEFAULT_SNAPSHOT_NAME)
    p_snap.add_argument("--force", action="store_true")

    p_sync = sub.add_parser("sync-crops", help="Upload candidate15b3 crops into reusable Daytona volume")
    p_sync.add_argument("--crops-dir", default=DEFAULT_CROPS_LOCAL)
    p_sync.add_argument("--volume-name", default=DEFAULT_VOLUME_NAME)
    p_sync.add_argument("--snapshot-name", default=DEFAULT_SNAPSHOT_NAME)
    p_sync.add_argument("--force", action="store_true")

    p_run = sub.add_parser("run", help="Run sharded morphometry eval inside Daytona sandboxes")
    p_run.add_argument("--server-url", required=True)
    p_run.add_argument("--model", required=True)
    p_run.add_argument("--tasks-path", required=True)
    p_run.add_argument("--contract-path", required=True)
    p_run.add_argument("--traj-path", required=True)
    p_run.add_argument("--out-json-path", required=True)
    p_run.add_argument("--num-samples", type=int, default=1)
    p_run.add_argument("--max-workers", type=int, default=48)
    p_run.add_argument("--num-shards", type=int, default=0, help="0 = auto (~8 async workers per 4-CPU sandbox)")
    p_run.add_argument("--sandbox-concurrency", type=int, default=SANDBOX_CPU)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--timeout-s", type=int, default=13500)
    p_run.add_argument("--snapshot-name", default=DEFAULT_SNAPSHOT_NAME)
    p_run.add_argument("--volume-name", default=DEFAULT_VOLUME_NAME)
    p_run.add_argument("--worktree", default=DEFAULT_WORKTREE)
    p_run.add_argument("--keep-sandboxes-on-error", action="store_true")
    p_run.add_argument(
        "--api-key-env",
        default="",
        help="Environment variable whose value is passed to the eval client as OPENAI_API_KEY",
    )
    p_run.add_argument("--extra-body", default="", help="JSON string for HALO_EVAL_EXTRA_BODY")

    p_clean = sub.add_parser("cleanup", help="Delete leftover Daytona sandboxes")
    p_clean.add_argument("sandbox_ids", nargs="+")

    args = p.parse_args()
    if args.cmd == "build-snapshot":
        build_snapshot(args.snapshot_name, force=args.force)
    elif args.cmd == "sync-crops":
        sync_crops(args.crops_dir, args.volume_name, args.snapshot_name, force=args.force)
    elif args.cmd == "run":
        rc = run_sharded_eval(
            server_url=args.server_url,
            model_name=args.model,
            tasks_path=args.tasks_path,
            contract_path=args.contract_path,
            traj_path=args.traj_path,
            out_json_path=args.out_json_path,
            num_samples=args.num_samples,
            max_workers=args.max_workers,
            num_shards=args.num_shards,
            sandbox_concurrency=args.sandbox_concurrency,
            seed=args.seed,
            timeout_s=args.timeout_s,
            snapshot_name=args.snapshot_name,
            volume_name=args.volume_name,
            worktree=args.worktree,
            keep_sandboxes_on_error=args.keep_sandboxes_on_error,
            api_key_env=args.api_key_env,
            extra_body=args.extra_body,
        )
        raise SystemExit(rc)
    elif args.cmd == "cleanup":
        cleanup_sandboxes(args.sandbox_ids)


if __name__ == "__main__":
    main()
