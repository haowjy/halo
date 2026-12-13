#!/usr/bin/env python3
"""Build 1 unified, Parquet-backed HuggingFace dataset repo for the Halo Medical/Bio Agent.

Configs and splits are written to the directory passed with `--out-dir`:
  - tasks (morphometry + bio/imaging analysis tasks):
      - train_full       : candidate15b3/train.jsonl (1,514 tasks)
      - train_r1         : Round 1 500-task rollout split
      - train_r2         : Round 2 776-task rollout split
      - train_r3_ablation: Round 3 450-task hard-agentic ablation split
      - train_r3b        : Round 3b 180-task morphometry split
      - eval             : candidate15b3/eval.jsonl (309 held-out tasks, 25 disjoint split_families)
  - sci_repo_debug (71 real-repo scientific/biomedical bug-fix tasks / 120 bugs, F2P>0/P2F=0 verified):
      - train            : 63 tasks across 7 repos (repo-disjoint training split)
      - eval             : 8 tasks across nipy/nibabel and Project-MONAI/MONAI (held-out eval split)
  - offline_grpo (exact exported Offline GRPO trajectory groups used to train Halo):
      - round1           : 323 groups / 965 episodes
      - round2           : 415 clean groups / 1,179 episodes
      - round3_ablation  : 320 clean groups / 940 episodes
      - round3b          : 154 clean groups / 449 episodes

Performs strict 0% exact and near-duplicate train/eval overlap audits (id, split_family,
source_specimen, image paths, exact/normalized prompt hashes, 8-gram Jaccard, and
repo/commit disjointness for sci_repo_debug) and writes a HuggingFace README.md
Dataset Card with YAML `configs:` so HF Dataset Viewer loads every split natively.
Does NOT push to HuggingFace.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _norm_task_row(r: dict, split_name: str) -> dict:
    return {
        "id": str(r.get("id", "")),
        "split": split_name,
        "family": str(r.get("family", "")),
        "protocol": str(r.get("protocol", "")),
        "difficulty": str(r.get("difficulty", "")),
        "split_family": str(r.get("split_family", "")),
        "source_specimen": str(r.get("source_specimen", "")),
        "source_doi": str(r.get("source_doi", "")),
        "source_licence": str(r.get("source_licence", "")),
        "layout": str(r.get("layout", "")),
        "method_source": str(r.get("method_source", "")),
        "prompt": str(r.get("prompt", "")),
        "metrics_json": json.dumps(r.get("metrics") or [], sort_keys=True),
        "hidden_cases_json": json.dumps(r.get("hidden_cases") or [], sort_keys=True),
        "visible_case_json": json.dumps(r.get("visible_case"), sort_keys=True),
        "workspace_files_json": json.dumps(r.get("workspace_files") or {}, sort_keys=True),
        "extra_json": json.dumps(
            {
                k: v
                for k, v in r.items()
                if k
                not in {
                    "id",
                    "family",
                    "protocol",
                    "difficulty",
                    "split_family",
                    "source_specimen",
                    "source_doi",
                    "source_licence",
                    "layout",
                    "method_source",
                    "prompt",
                    "metrics",
                    "hidden_cases",
                    "visible_case",
                    "workspace_files",
                }
            },
            sort_keys=True,
        ),
    }


def _norm_sciswe_row(r: dict) -> dict:
    bugs = r.get("bugs") or []
    return {
        "id": str(r.get("id", "")),
        "split": str(r.get("split", "")),
        "task_kind": str(r.get("task_kind", "")),
        "repo": str(r.get("repo", "")),
        "base_commit": str(r.get("base_commit", "")),
        "num_bugs": int(r.get("num_bugs") or len(bugs) or 1),
        "total_gold_loc": int(r.get("total_gold_loc") or 0),
        "total_f2p_tests": int(r.get("total_f2p_tests") or 0),
        "verify_runtime_s": float(r.get("verify_runtime_s") or 0.0),
        "prompt": str(r.get("prompt", "")),
        "bugs_json": json.dumps(bugs),
    }


def _norm_grpo_row(r: dict, split_name: str, idx: int) -> dict:
    rewards = [float(x) for x in (r.get("rewards") or [])]
    comps = r.get("completions") or []
    return {
        "group_index": idx,
        "round": split_name,
        "num_completions": len(comps),
        "reasoning_effort": str(r.get("reasoning_effort", "")),
        "rewards": rewards,
        "prompt_json": json.dumps(r.get("prompt") or []),
        "tools_json": json.dumps(r.get("tools") or []),
        "completions_json": json.dumps(comps),
    }


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _prompt_hash(s: str, *, normalize: bool = False) -> str:
    text = _norm_text(s) if normalize else (s or "").strip()
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _shingles(s: str, k: int = 8) -> set[tuple[str, ...]]:
    words = _norm_text(s).split()
    return {tuple(words[i : i + k]) for i in range(max(0, len(words) - k + 1))}


def _max_shingle_jaccard(
    eval_prompts: list[str], train_prompts: list[str], k: int = 8, threshold: float = 0.5
) -> tuple[float, int]:
    ev_sets = [s for p in eval_prompts if (s := _shingles(p, k))]
    tr_sets = [s for p in train_prompts if (s := _shingles(p, k))]
    max_j = 0.0
    near_dups = 0
    for es in ev_sets:
        for ts in tr_sets:
            inter = len(es & ts)
            if not inter:
                continue
            j = inter / len(es | ts)
            if j > max_j:
                max_j = j
            if j >= threshold:
                near_dups += 1
    return round(max_j, 4), near_dups


def _collect_task_images(r: dict) -> set[str]:
    imgs: set[str] = set()
    vc = r.get("visible_case")
    if isinstance(vc, dict) and vc.get("image"):
        imgs.add(str(vc["image"]))
    for hc in r.get("hidden_cases") or []:
        if isinstance(hc, dict) and hc.get("image"):
            imgs.add(str(hc["image"]))
    return imgs


def _write_parquet(rows: list[dict], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path, compression="zstd")
    return path.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--train-full", type=Path, required=True)
    parser.add_argument("--train-r1", type=Path, required=True)
    parser.add_argument("--train-r2", type=Path, required=True)
    parser.add_argument("--train-r3-ablation", type=Path, required=True)
    parser.add_argument("--train-r3b", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--sci-repo-debug", type=Path, required=True)
    parser.add_argument("--grpo-r1", type=Path, required=True)
    parser.add_argument("--grpo-r2", type=Path, required=True)
    parser.add_argument("--grpo-r3-ablation", type=Path, required=True)
    parser.add_argument("--grpo-r3b", type=Path, required=True)
    args = parser.parse_args()
    out_dir = args.out_dir
    task_splits = [
        ("train_full", args.train_full),
        ("train_r1", args.train_r1),
        ("train_r2", args.train_r2),
        ("train_r3_ablation", args.train_r3_ablation),
        ("train_r3b", args.train_r3b),
        ("eval", args.eval),
    ]
    sci_repo_debug_path = args.sci_repo_debug
    grpo_splits = [
        ("round1", args.grpo_r1),
        ("round2", args.grpo_r2),
        ("round3_ablation", args.grpo_r3_ablation),
        ("round3b", args.grpo_r3b),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    stale_dir = out_dir / "data" / "sciswe_bio"
    if stale_dir.exists():
        shutil.rmtree(stale_dir)
    manifest: dict = {"configs": {}, "overlap_audit": {}}

    # 1. Morphometry / Bio-Analysis Tasks config
    tasks_cfg_files = []
    eval_rows = []
    train_rows_all = []
    for split_name, src in task_splits:
        if not src.exists():
            raise FileNotFoundError(f"Missing task split source: {src}")
        raw = _read_jsonl(src)
        norm = [_norm_task_row(r, split_name) for r in raw]
        rel = f"data/tasks/{split_name}-00000-of-00001.parquet"
        sz = _write_parquet(norm, out_dir / rel)
        tasks_cfg_files.append({"split": split_name, "path": rel, "rows": len(norm), "bytes": sz})
        if split_name == "eval":
            eval_rows = raw
        else:
            train_rows_all.extend(raw)
        print(f"[tasks/{split_name}] {len(norm)} rows -> {rel} ({sz / 1024 / 1024:.2f} MB)")

    # Strict 0% exact and near-duplicate overlap audit on tasks
    eval_ids = {r["id"] for r in eval_rows}
    eval_sf = {r.get("split_family") for r in eval_rows if r.get("split_family")}
    eval_spec = {r.get("source_specimen") for r in eval_rows if r.get("source_specimen")}
    eval_imgs = set().union(*(_collect_task_images(r) for r in eval_rows)) if eval_rows else set()
    eval_prompts = {_prompt_hash(r.get("prompt") or "") for r in eval_rows}
    eval_norm_prompts = {_prompt_hash(r.get("prompt") or "", normalize=True) for r in eval_rows}

    tr_ids = {r["id"] for r in train_rows_all}
    tr_sf = {r.get("split_family") for r in train_rows_all if r.get("split_family")}
    tr_spec = {r.get("source_specimen") for r in train_rows_all if r.get("source_specimen")}
    tr_imgs = set().union(*(_collect_task_images(r) for r in train_rows_all)) if train_rows_all else set()
    tr_prompts = {_prompt_hash(r.get("prompt") or "") for r in train_rows_all}
    tr_norm_prompts = {_prompt_hash(r.get("prompt") or "", normalize=True) for r in train_rows_all}

    tasks_max_j, tasks_near_dups = _max_shingle_jaccard(
        [r.get("prompt") or "" for r in eval_rows],
        [r.get("prompt") or "" for r in train_rows_all],
    )
    tasks_audit = {
        "id_overlap": len(eval_ids & tr_ids),
        "split_family_overlap": len(eval_sf & tr_sf),
        "source_specimen_overlap": len(eval_spec & tr_spec),
        "image_path_overlap": len(eval_imgs & tr_imgs),
        "exact_prompt_hash_overlap": len(eval_prompts & tr_prompts),
        "normalized_prompt_hash_overlap": len(eval_norm_prompts & tr_norm_prompts),
        "near_dup_8gram_jaccard_ge_0_50": tasks_near_dups,
        "max_prompt_8gram_jaccard": tasks_max_j,
    }
    manifest["overlap_audit"]["tasks"] = tasks_audit
    print("[audit/tasks]", json.dumps(tasks_audit))
    assert all(v == 0 for k, v in tasks_audit.items() if k != "max_prompt_8gram_jaccard"), (
        f"TASK OVERLAP DETECTED: {tasks_audit}"
    )
    manifest["configs"]["tasks"] = tasks_cfg_files

    # 2. sci_repo_debug config (71 real-repo scientific/biomedical bug-fix tasks, 120 bugs)
    if not sci_repo_debug_path.exists():
        raise FileNotFoundError(f"Missing sci_repo_debug source: {sci_repo_debug_path}")
    sci_cfg_files = []
    raw_sci = _read_jsonl(sci_repo_debug_path)
    by_split = collections.defaultdict(list)
    for r in raw_sci:
        by_split[str(r.get("split") or "train")].append(_norm_sciswe_row(r))
    for sp in sorted(by_split):
        rel = f"data/sci_repo_debug/{sp}-00000-of-00001.parquet"
        sz = _write_parquet(by_split[sp], out_dir / rel)
        sci_cfg_files.append({"split": sp, "path": rel, "rows": len(by_split[sp]), "bytes": sz})
        print(f"[sci_repo_debug/{sp}] {len(by_split[sp])} rows -> {rel} ({sz / 1024:.1f} KB)")

    tr_sci = by_split.get("train", [])
    ev_sci = by_split.get("eval", [])
    tr_repos = {r["repo"] for r in tr_sci}
    ev_repos = {r["repo"] for r in ev_sci}
    tr_shas = {r["base_commit"] for r in tr_sci}
    ev_shas = {r["base_commit"] for r in ev_sci}
    tr_bug_shas = {b.get("commit") for r in tr_sci for b in json.loads(r["bugs_json"]) if b.get("commit")}
    ev_bug_shas = {b.get("commit") for r in ev_sci for b in json.loads(r["bugs_json"]) if b.get("commit")}
    sci_max_j, sci_near_dups = _max_shingle_jaccard(
        [r["prompt"] for r in ev_sci],
        [r["prompt"] for r in tr_sci],
    )
    sci_audit = {
        "id_overlap": len({r["id"] for r in tr_sci} & {r["id"] for r in ev_sci}),
        "repo_overlap": len(tr_repos & ev_repos),
        "base_commit_overlap": len(tr_shas & ev_shas),
        "bug_commit_overlap": len(tr_bug_shas & ev_bug_shas),
        "exact_prompt_hash_overlap": len(
            {_prompt_hash(r["prompt"]) for r in tr_sci} & {_prompt_hash(r["prompt"]) for r in ev_sci}
        ),
        "normalized_prompt_hash_overlap": len(
            {_prompt_hash(r["prompt"], normalize=True) for r in tr_sci}
            & {_prompt_hash(r["prompt"], normalize=True) for r in ev_sci}
        ),
        "near_dup_8gram_jaccard_ge_0_50": sci_near_dups,
        "max_prompt_8gram_jaccard": sci_max_j,
        "train_repos": sorted(tr_repos),
        "eval_repos": sorted(ev_repos),
    }
    manifest["overlap_audit"]["sci_repo_debug"] = sci_audit
    print("[audit/sci_repo_debug]", json.dumps(sci_audit))
    assert all(
        v == 0 for k, v in sci_audit.items() if k not in {"max_prompt_8gram_jaccard", "train_repos", "eval_repos"}
    ), f"SCI_REPO_DEBUG OVERLAP: {sci_audit}"
    manifest["configs"]["sci_repo_debug"] = sci_cfg_files

    # 3. Offline GRPO Trajectories config
    grpo_cfg_files = []
    for split_name, src in grpo_splits:
        if not src.exists():
            raise FileNotFoundError(f"Missing GRPO split source: {src}")
        raw = _read_jsonl(src)
        norm = [_norm_grpo_row(r, split_name, i) for i, r in enumerate(raw)]
        rel = f"data/offline_grpo/{split_name}-00000-of-00001.parquet"
        sz = _write_parquet(norm, out_dir / rel)
        tot_eps = sum(x["num_completions"] for x in norm)
        grpo_cfg_files.append({"split": split_name, "path": rel, "rows": len(norm), "episodes": tot_eps, "bytes": sz})
        print(f"[offline_grpo/{split_name}] {len(norm)} groups ({tot_eps} eps) -> {rel} ({sz / 1024 / 1024:.2f} MB)")
    manifest["configs"]["offline_grpo"] = grpo_cfg_files

    # Write dataset_manifest.json
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Write HuggingFace Dataset Card README.md with YAML configs
    yaml_lines = [
        "---",
        "license: apache-2.0",
        "task_categories:",
        "  - reinforcement-learning",
        "  - image-to-text",
        "  - text-generation",
        "tags:",
        "  - white-circle-halo-competition",
        "  - medical-imaging",
        "  - biology",
        "  - agentic-rl",
        "  - grpo",
        "configs:",
    ]
    for cfg_name, files in manifest["configs"].items():
        if not files:
            continue
        yaml_lines.append(f"  - config_name: {cfg_name}")
        if cfg_name == "tasks":
            yaml_lines.append("    default: true")
        yaml_lines.append("    data_files:")
        for f in files:
            yaml_lines.append(f"      - split: {f['split']}")
            yaml_lines.append(f"        path: {f['path']}")
    yaml_lines.append("---")

    body = [
        "",
        "# Halo Medical & Biological Analysis Agent Dataset",
        "",
        "This dataset was created for the **White Circle Halo Competition** (`ft-hf` track, base model `Qwen/Qwen4-35B-A3B`, Halo 1.3.1 Offline GRPO).",
        "",
        "It packages all morphometry and bio-imaging task splits, our self-mined real-repo scientific debugging suite (`sci_repo_debug`, 71 tasks / 120 unique bugs across 9 scientific Python repositories), and exported Offline GRPO trajectory groups into one Parquet-backed HuggingFace dataset.",
        "",
        "## Configs & Splits",
        "",
        "| Config | Split | Rows | Notes |",
        "|---|---|---:|---|",
    ]
    for cfg_name, files in manifest["configs"].items():
        for f in files:
            if "episodes" in f:
                extra = f"{f['episodes']} episodes ({f['bytes'] / 1024 / 1024:.2f} MB Parquet)"
            elif cfg_name == "sci_repo_debug":
                bugs_note = "7 repos, 104 bugs" if f["split"] == "train" else "2 repos (nibabel + MONAI), 16 bugs"
                extra = f"{bugs_note} ({f['bytes'] / 1024:.1f} KB Parquet)"
            else:
                extra = f"{f['bytes'] / 1024 / 1024:.2f} MB Parquet"
            body.append(f"| `{cfg_name}` | `{f['split']}` | `{f['rows']}` | {extra} |")

    body.extend(
        [
            "",
            "## 0% Train/Eval Overlap Verification",
            "",
            f"- **`tasks` (`train_*` vs `eval`):** `0` overlapping task IDs, `0` overlapping `split_family` groups, `0` overlapping `source_specimen` IDs, `0` overlapping image paths, `0` overlapping exact or normalized prompt hashes, and `0` near-duplicate prompts (8-gram Jaccard >= 0.50; max observed `{tasks_max_j}`).",
            f"- **`sci_repo_debug` (`train` vs `eval`):** split strictly by repository (`0` repo overlap, `0` base or bug commit SHA overlap, `0` exact or normalized prompt hash overlap, `0` near-duplicate prompts with 8-gram Jaccard >= 0.50; max observed `{sci_max_j}`).",
            "",
            "## Source Licenses",
            "",
            "Dataset packaging, prompts, and Offline GRPO trajectories are released under `Apache-2.0`. Source datasets and upstream repositories retain their original licenses:",
            "",
            "- **`tasks` (bio-imaging / morphometry datasets):** `CC0-1.0`, `CC-BY-3.0`, `CC-BY-4.0`, and `CC-BY-SA-4.0` (recorded per row in `source_licence`).",
            "- **`sci_repo_debug` (9 upstream repositories):**",
            "  - `Project-MONAI/MONAI`: `Apache-2.0`",
            "  - `ccpem/mrcfile`: `BSD-3-Clause`",
            "  - `huggingface/pytorch-image-models`: `Apache-2.0`",
            "  - `jeetsukumaran/DendroPy`: `BSD-3-Clause`",
            "  - `kornia/kornia`: `Apache-2.0`",
            "  - `networkx/networkx`: `BSD-3-Clause`",
            "  - `nipy/nibabel`: `MIT`",
            "  - `pydata/xarray`: `Apache-2.0`",
            "  - `pydicom/pydicom`: `MIT`",
            "",
            "## Usage",
            "",
            "```python",
            "from datasets import load_dataset",
            "",
            "# Load held-out 309-task morphometry benchmark and Round 3b training tasks",
            'eval_ds = load_dataset("<hf-user>/<dataset-repo>", "tasks", split="eval")',
            'r3b_ds  = load_dataset("<hf-user>/<dataset-repo>", "tasks", split="train_r3b")',
            "",
            "# Load self-mined real-repo scientific debugging tasks",
            'sci_train = load_dataset("<hf-user>/<dataset-repo>", "sci_repo_debug", split="train")',
            'sci_eval  = load_dataset("<hf-user>/<dataset-repo>", "sci_repo_debug", split="eval")',
            "",
            "# Load exact Offline GRPO trajectory groups",
            'grpo_r2  = load_dataset("<hf-user>/<dataset-repo>", "offline_grpo", split="round2")',
            'grpo_r3b = load_dataset("<hf-user>/<dataset-repo>", "offline_grpo", split="round3b")',
            "```",
            "",
        ]
    )

    (out_dir / "README.md").write_text("\n".join(yaml_lines + body), encoding="utf-8")
    print(f"\nBuilt unified HF dataset cleanly at {out_dir}")


if __name__ == "__main__":
    main()
