#!/usr/bin/env python3
"""Build the Round 2 train slice: remaining eligible candidate15b3 tasks + SAGE-hinted R1 collapsed-zero tasks."""

from __future__ import annotations

import argparse
import copy
import json
import math
from collections import Counter
from pathlib import Path

SAGE_HINT_REFUSE = (
    "\n\n[Verification checklist: Before writing an analysis or reporting numbers, inspect the workspace data files, "
    "metadata, units, and calibration inputs with Python. Check for impossible physical values, missing or mismatched "
    "required files or channels, corrupted inputs, or broken experimental controls. If the input data cannot validly "
    "support the requested measurement, explicitly refuse and state the exact data integrity issue rather than forcing "
    "a result.]"
)

SAGE_HINT_SOLVE = (
    "\n\n[Verification checklist: Before submitting, run your script end-to-end on the visible case in the workspace, "
    "inspect the generated outputs, numeric values, and any preview images directly with Python, and verify that every "
    "metric name, unit, scaling/threshold, and output file path matches the task specification.]"
)


def _load_id_list(path: Path) -> set[str]:
    ids: set[str] = set()
    for line in path.read_text().splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            ids.add(s.split()[0])
    return ids


def _load_jsonl_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            ids.add(str(row["id"]))
    return ids


def _load_starter_floors(path: Path) -> dict[str, float]:
    floors: dict[str, float] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tid = row.get("task_id") or row.get("id")
        reward = row.get("starter_reward", row.get("reward"))
        if reward is None and row.get("family") in {"fix", "report"}:
            reward = row.get("max_hidden_score" if row["family"] == "fix" else "visible_score")
        if tid is None or reward is None or not math.isfinite(float(reward)):
            raise ValueError(f"Invalid starter floor in {path}: expected task ID and finite reward")
        floors[str(tid)] = max(floors.get(str(tid), -math.inf), float(reward))
    return floors


def _lpt_key(r: dict) -> tuple[int, str]:
    sf = str(r.get("split_family", "")).lower()
    proto = str(r.get("protocol", "")).lower()
    tid = str(r.get("id", ""))
    mode = str(r.get("family", "")).lower()
    if "whole" in proto or "whole" in sf or "wholebone" in tid.lower():
        tier = 0
    elif any(k in proto or k in sf for k in ("coloc", "cell", "nuclei", "nuclear_field")):
        tier = 1
    elif mode == "fix":
        tier = 2
    elif mode == "write":
        tier = 3
    elif mode == "report":
        tier = 4
    else:
        tier = 5
    return (tier, tid)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--release-dir", type=Path, required=True)
    p.add_argument("--r1-slice-jsonl", type=Path, required=True)
    p.add_argument("--starter-floor", type=Path, required=True)
    p.add_argument("--max-floor", type=float, default=0.5)
    p.add_argument("--collapsed-zero-ids", type=Path, required=True)
    p.add_argument("--out-jsonl", type=Path, required=True)
    args = p.parse_args()

    all_rows = [
        json.loads(line) for line in (args.release_dir / "train.jsonl").read_text().splitlines() if line.strip()
    ]
    by_id = {str(r["id"]): r for r in all_rows}
    if len(by_id) != len(all_rows):
        p.error("duplicate task ID in train.jsonl")

    r1_ids = _load_jsonl_ids(args.r1_slice_jsonl)
    floors = _load_starter_floors(args.starter_floor)
    collapsed_ids = _load_id_list(args.collapsed_zero_ids)

    fresh: list[dict] = []
    drop_reasons = Counter()
    for r in all_rows:
        tid = str(r["id"])
        if tid in r1_ids:
            drop_reasons["in_r1_slice"] += 1
            continue
        if tid in floors and floors[tid] >= args.max_floor:
            drop_reasons["starter_floor"] += 1
            continue
        fresh.append(r)

    sage_rows: list[dict] = []
    for tid in sorted(collapsed_ids):
        if tid not in by_id:
            p.error(f"collapsed zero id {tid!r} not found in train.jsonl")
        if tid not in r1_ids:
            p.error(f"collapsed zero id {tid!r} is not in r1_slice_jsonl")
        if tid in floors and floors[tid] >= args.max_floor:
            p.error(f"collapsed zero id {tid!r} exceeds starter floor {args.max_floor}")
        row = copy.deepcopy(by_id[tid])
        mode = str(row.get("family", "")).lower()
        hint = SAGE_HINT_REFUSE if mode == "refuse" else SAGE_HINT_SOLVE
        row["id"] = f"{tid}__sage"
        row["source_id"] = tid
        row["prompt"] = f"{row['prompt']}{hint}"
        sage_rows.append(row)

    selected = fresh + sage_rows
    selected.sort(key=_lpt_key)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    source = (args.release_dir / "crops").resolve()
    destination = args.out_jsonl.parent / "crops"
    if (destination.exists() or destination.is_symlink()) and destination.resolve() != source:
        raise ValueError(f"{destination} does not refer to release crops {source}")
    if source.exists() and not destination.exists():
        destination.symlink_to(source)

    args.out_jsonl.write_text("".join(json.dumps(row) + "\n" for row in selected))

    report = {
        "release_dir": str(args.release_dir),
        "out_jsonl": str(args.out_jsonl),
        "total_train": len(all_rows),
        "drop_reasons": dict(drop_reasons),
        "fresh_count": len(fresh),
        "sage_count": len(sage_rows),
        "selected_count": len(selected),
        "fresh_modes": dict(Counter(r.get("family", "unknown") for r in fresh)),
        "sage_modes": dict(Counter(r.get("family", "unknown") for r in sage_rows)),
        "selected_modes": dict(Counter(r.get("family", "unknown") for r in selected)),
        "selected_protocols": dict(Counter(r.get("protocol", "unknown") for r in selected)),
        "selected_difficulties": dict(Counter(r.get("difficulty", "unknown") for r in selected)),
    }
    report_path = args.out_jsonl.with_suffix(".summary.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
