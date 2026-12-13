#!/usr/bin/env python3
"""One-command public evaluator for Voluma's White Circle Halo Competition (ft-hf) submission.

Downloads (or reads locally) the held-out 309-task morphometry benchmark and crop library
from ``haowjy/halo-medical-agent-dataset``, hydrates ``eval.jsonl`` in the exact schema
expected by ``scripts/environments/morphometry/environment.py``, writes the exact measured
evaluation contract, and runs ``scripts/environments/morphometry/eval.py``.

Examples:
    # Full evaluation against a running vLLM server:
    python scripts/voluma/reproduce_eval.py \\
        --model Qwen/Qwen4-35B-A3B \\
        --server-url http://localhost:8000/v1 \\
        --dataset-repo haowjy/halo-medical-agent-dataset \\
        --seed 42 \\
        --output-path /tmp/halo-voluma-eval/results.json

    # Offline hydration & environment verification against a local HF dataset directory:
    python scripts/voluma/reproduce_eval.py \\
        --dry-run-hydrate \\
        --local-dataset-dir /path/to/hf_dataset_release
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_REPO = "haowjy/halo-medical-agent-dataset"
DEFAULT_WORK_DIR = Path("/tmp/halo-voluma-eval")
DEFAULT_BASE_MODEL = "Qwen/Qwen4-35B-A3B"
CROPS_ARCHIVE_REL = "assets/crops.tar.zst"
EVAL_PARQUET_REL = "data/tasks/eval-00000-of-00001.parquet"


def _parse_layout(raw: Any) -> dict[str, Any] | None:
    if raw is None or raw == "" or raw == "None":
        return None
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        raise ValueError(f"Unexpected layout type: {type(raw).__name__}")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = ast.literal_eval(raw)
    if parsed is not None and not isinstance(parsed, dict):
        raise ValueError(f"Expected dict or None for layout, got {type(parsed).__name__}")
    return parsed


def hydrate_task_row(row: dict[str, Any]) -> dict[str, Any]:
    """Convert one Parquet row from the ``tasks`` config into a ``SplitTask`` JSONL record."""
    extra = json.loads(row["extra_json"]) if row.get("extra_json") else {}
    return {
        "id": row["id"],
        "prompt": row["prompt"],
        "family": row["family"],
        "protocol": row["protocol"],
        "difficulty": row["difficulty"],
        "split_family": row["split_family"],
        "source_specimen": row["source_specimen"],
        "source_doi": row["source_doi"],
        "source_licence": row["source_licence"],
        "method_source": row["method_source"],
        "layout": _parse_layout(row.get("layout")),
        "metrics": json.loads(row["metrics_json"]),
        "visible_case": json.loads(row["visible_case_json"]),
        "hidden_cases": json.loads(row["hidden_cases_json"]),
        "workspace_files": json.loads(row["workspace_files_json"]),
        **extra,
    }


def _load_eval_rows(dataset_repo: str, local_dataset_dir: Path | None) -> list[dict[str, Any]]:
    if local_dataset_dir is not None:
        parquet_path = local_dataset_dir / EVAL_PARQUET_REL
        if not parquet_path.is_file():
            raise FileNotFoundError(f"Missing local eval parquet: {parquet_path}")
        import pyarrow.parquet as pq

        return pq.read_table(parquet_path).to_pylist()

    try:
        from datasets import load_dataset

        ds = load_dataset(dataset_repo, "tasks", split="eval")
        return [dict(row) for row in ds]
    except ImportError:
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq

        parquet_path = hf_hub_download(repo_id=dataset_repo, repo_type="dataset", filename=EVAL_PARQUET_REL)
        return pq.read_table(parquet_path).to_pylist()


def _resolve_crops_archive(dataset_repo: str, local_dataset_dir: Path | None) -> Path:
    if local_dataset_dir is not None:
        archive = local_dataset_dir / CROPS_ARCHIVE_REL
        if not archive.is_file():
            raise FileNotFoundError(f"Missing local crops archive: {archive}")
        return archive

    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(repo_id=dataset_repo, repo_type="dataset", filename=CROPS_ARCHIVE_REL)
    return Path(downloaded)


def _extract_crops(archive_path: Path, crops_dir: Path) -> None:
    marker = crops_dir / ".extracted_from"
    expected_marker = f"{archive_path.name}:{archive_path.stat().st_size}\n"
    if marker.is_file() and marker.read_text(encoding="utf-8") == expected_marker and (crops_dir / "bone-specimens.jsonl").is_file():
        return
    crops_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["tar", "--zstd", "-xf", str(archive_path), "-C", str(crops_dir)],
        check=True,
    )
    marker.write_text(expected_marker, encoding="utf-8")


def _write_eval_contract(contract_path: Path, *, tasks_path: Path, crops_dir: Path, base_model: str) -> None:
    # Exact measured contract from the White Circle Halo Competition runs.
    contract_yaml = (
        f"model_name_or_path: {base_model}\n"
        "tokenizer_subfolder: tokenizer-compat\n"
        "\n"
        "environment_type: morphometry\n"
        "max_turns: 150\n"
        "environment_kwargs:\n"
        f"  tasks_path: {tasks_path}\n"
        f"  crop_library: {crops_dir}\n"
        "  pointer_mode: true\n"
        "  system_prompt_mode: varied\n"
        "  carry_reasoning: true\n"
        "  reasoning_effort: high\n"
        "\n"
        "rollout_backend: vllm\n"
        "rollout_temperature: 1.0\n"
        "rollout_top_p: 0.95\n"
        "rollout_top_k: 20\n"
        "rollout_max_tokens: 32768\n"
        "rollout_max_episode_tokens: null\n"
        'rollout_stop_tokens: ["<|im_start|>"]\n'
        "request_timeout: 300.0\n"
        "episode_timeout: 1800\n"
        "max_retries: 1\n"
    )
    contract_path.write_text(contract_yaml, encoding="utf-8")


def _verify_environment(tasks_path: Path, crops_dir: Path, expected_count: int) -> dict[str, Any]:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from scripts.environments.morphometry.tasks import load_tasks

    tasks = list(load_tasks(tasks_path, crops_dir))
    if len(tasks) != expected_count:
        raise RuntimeError(f"Expected {expected_count} validated tasks, loaded {len(tasks)}")

    env_initialized = False
    try:
        from scripts.environments.morphometry.environment import MorphometryEnvironment

        env = MorphometryEnvironment(
            tasks_path=str(tasks_path),
            crop_library=str(crops_dir),
            pointer_mode=True,
            system_prompt_mode="varied",
            carry_reasoning=True,
            reasoning_effort="high",
            max_turns=150,
        )
        try:
            if len(env.task_ids) != expected_count:
                raise RuntimeError(f"MorphometryEnvironment loaded {len(env.task_ids)} tasks, expected {expected_count}")
        finally:
            env.close()
        env_initialized = True
    except ModuleNotFoundError as exc:
        # Outside the Halo container (e.g. lightweight host dry-run), full halo runtime deps may not be installed.
        print(f"[reproduce_eval] Note: MorphometryEnvironment import skipped ({exc}); load_tasks schema check passed.")

    families: dict[str, int] = {}
    for task in tasks:
        families[task.family] = families.get(task.family, 0) + 1
    return {
        "tasks_loaded": len(tasks),
        "families": dict(sorted(families.items())),
        "env_initialized": env_initialized,
        "tasks_path": str(tasks_path),
        "crops_dir": str(crops_dir),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Reproduce the held-out 309-task morphometry evaluation.")
    p.add_argument(
        "--model",
        type=str,
        default=None,
        help="Served model or LoRA name exposed by the OpenAI-compatible vLLM server (required unless --dry-run-hydrate).",
    )
    p.add_argument(
        "--base-model",
        type=str,
        default=DEFAULT_BASE_MODEL,
        help=f"Base model ID for tokenizer/contract metadata (default: {DEFAULT_BASE_MODEL}).",
    )
    p.add_argument(
        "--dataset-repo",
        type=str,
        default=DEFAULT_DATASET_REPO,
        help=f"Public HuggingFace dataset repo ID (default: {DEFAULT_DATASET_REPO}).",
    )
    p.add_argument(
        "--local-dataset-dir",
        type=Path,
        default=None,
        help="Optional local HF dataset directory for offline testing (bypasses HuggingFace Hub).",
    )
    p.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_WORK_DIR,
        help=f"Scratch directory outside the repo tree for hydrated tasks, crops, and contract (default: {DEFAULT_WORK_DIR}).",
    )
    p.add_argument(
        "--server-url",
        type=str,
        default=os.environ.get("VLLM_SERVER_URL", "http://localhost:8000/v1"),
        help="OpenAI-compatible vLLM server URL (default: $VLLM_SERVER_URL or http://localhost:8000/v1).",
    )
    p.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42).")
    p.add_argument("--num-samples", type=int, default=1, help="Rollouts per task (default: 1).")
    p.add_argument("--max-workers", type=int, default=16, help="Concurrent evaluation workers (default: 16).")
    p.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_WORK_DIR / "results.json",
        help=f"Path to write per-example JSON results (default: {DEFAULT_WORK_DIR / 'results.json'}).",
    )
    p.add_argument(
        "--save-trajectories",
        type=Path,
        default=None,
        help="Optional path to save full episode trajectories JSONL (default: <work-dir>/trajectories.jsonl).",
    )
    p.add_argument(
        "--dry-run-hydrate",
        action="store_true",
        help="Hydrate eval.jsonl, extract crops.tar.zst, and verify schema/environment without calling a vLLM server.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.dry_run_hydrate and not args.model:
        raise SystemExit("--model is required unless --dry-run-hydrate is set")

    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    tasks_path = work_dir / "eval.jsonl"
    crops_dir = work_dir / "crops"
    contract_path = work_dir / "eval_contract.yaml"

    rows = _load_eval_rows(args.dataset_repo, args.local_dataset_dir)
    with tasks_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(hydrate_task_row(row), ensure_ascii=False) + "\n")

    archive_path = _resolve_crops_archive(args.dataset_repo, args.local_dataset_dir)
    _extract_crops(archive_path, crops_dir)
    _write_eval_contract(contract_path, tasks_path=tasks_path, crops_dir=crops_dir, base_model=args.base_model)

    if args.dry_run_hydrate:
        summary = _verify_environment(tasks_path, crops_dir, expected_count=len(rows))
        summary["contract_path"] = str(contract_path)
        print(json.dumps(summary, indent=2))
        return

    traj_path = args.save_trajectories or (work_dir / "trajectories.jsonl")
    output_path = args.output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "scripts.environments.morphometry.eval",
        "--dataset",
        str(tasks_path),
        "--training_config",
        str(contract_path),
        "--server-url",
        args.server_url,
        "--model",
        args.model,
        "--num_samples",
        str(args.num_samples),
        "--max_workers",
        str(args.max_workers),
        "--save_reasoning",
        "--save_trajectories",
        str(traj_path),
        "--output_path",
        str(output_path),
        "--seed",
        str(args.seed),
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(REPO_ROOT)
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)


if __name__ == "__main__":
    main()
