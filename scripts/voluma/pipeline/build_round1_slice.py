#!/usr/bin/env python3
"""Build a stratified Round 1 train slice from any task release + exclusion lists."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


def _load_id_list(path: Path) -> set[str]:
    ids: set[str] = set()
    for line in path.read_text().splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            ids.add(s.split()[0])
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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--release-dir", type=Path, required=True)
    p.add_argument("--out-jsonl", type=Path, required=True)
    p.add_argument("--exclude-ids", type=Path, action="append", default=[])
    p.add_argument("--starter-floor", type=Path, default=None)
    p.add_argument("--max-floor", type=float, default=0.5)
    p.add_argument("--target-n", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--mode-weights",
        type=str,
        default="write=1.15,refuse=1.20,fix=0.35",
        help="Comma-separated mode=weight multipliers (e.g. write=1.15,refuse=1.20,fix=0.35).",
    )
    p.add_argument(
        "--max-wholebone-write",
        type=int,
        default=12,
        help="Cap whole_bone_*_write rows in Round 1 to avoid burning rollout budget if pass@3 is low.",
    )
    p.add_argument(
        "--sort-only-jsonl", type=Path, default=None, help="If set, just LPT-sort this JSONL without sampling."
    )
    args = p.parse_args()

    mode_weights: dict[str, float] = {}
    for part in args.mode_weights.split(","):
        part = part.strip()
        k, v = part.split("=", 1)
        weight = float(v.strip())
        if not math.isfinite(weight) or weight <= 0:
            p.error("mode weights must be positive and finite")
        mode_weights[k.strip()] = weight

    def _lpt_key(r: dict) -> tuple[int, str]:
        sf = str(r.get("split_family", "")).lower()
        tid = str(r.get("id", ""))
        mode = str(r.get("family", "")).lower()
        if "whole" in sf or "wholebone" in tid.lower():
            tier = 0
        elif "coloc" in sf or "cell" in sf or "nuclei" in sf:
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

    if not math.isfinite(args.max_floor):
        p.error("max-floor must be finite")

    def write_slice(rows):
        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        source = (args.release_dir / "crops").resolve()
        destination = args.out_jsonl.parent / "crops"
        if (destination.exists() or destination.is_symlink()) and destination.resolve() != source:
            raise ValueError(f"{destination} does not refer to release crops {source}")
        if source.exists() and not destination.exists():
            destination.symlink_to(source)
        args.out_jsonl.write_text("".join(json.dumps(row) + "\n" for row in rows))

    if args.sort_only_jsonl is not None:
        if args.exclude_ids or args.starter_floor:
            p.error("sort-only cannot apply eligibility filters")
        rows = [json.loads(line) for line in args.sort_only_jsonl.read_text().splitlines() if line.strip()]
        rows.sort(key=_lpt_key)
        write_slice(rows)
        print(json.dumps({"sorted_count": len(rows), "out_jsonl": str(args.out_jsonl)}, indent=2))
        return

    train_path = args.release_dir / "train.jsonl"
    all_rows = [json.loads(line) for line in train_path.read_text().splitlines() if line.strip()]

    if len({r["id"] for r in all_rows}) != len(all_rows):
        p.error("duplicate task ID in train.jsonl")
    excluded: set[str] = set()
    for ep in args.exclude_ids:
        excluded |= _load_id_list(ep)

    floors = _load_starter_floors(args.starter_floor) if args.starter_floor is not None else {}

    all_families = Counter(r.get("split_family", "unknown") for r in all_rows)
    all_family_mode = Counter(
        (r.get("split_family", "unknown"), r.get("family", r.get("task_mode", r.get("mode", "unknown"))))
        for r in all_rows
    )

    eligible: list[dict] = []
    drop_reasons = Counter()
    for r in all_rows:
        tid = str(r["id"])
        if tid in excluded:
            drop_reasons["excluded_id"] += 1
            continue
        if args.starter_floor is not None and r.get("family") in {"fix", "report"} and tid not in floors:
            p.error(f"missing starter floor for {tid}")
        if tid in floors and floors[tid] >= args.max_floor:
            drop_reasons["starter_floor"] += 1
            continue
        eligible.append(r)

    rng = random.Random(args.seed)
    by_family: dict[str, list[dict]] = defaultdict(list)
    for r in eligible:
        by_family[r.get("split_family", "unknown")].append(r)

    def _row_mode(r: dict) -> str:
        return str(r.get("family", r.get("task_mode", r.get("mode", "unknown"))))

    def _is_wholebone_write(sf: str) -> bool:
        s = sf.lower()
        return "whole_bone" in s and "write" in s

    def _is_image_priority(sf: str) -> bool:
        s = sf.lower()
        return any(
            k in s
            for k in ("coloc", "overlap", "closed_nuclei", "nuclear_signal_weighting", "whole_bone_ranzoni_refuse")
        )

    # Weighted stratified sample: at least 1 per eligible family, oversample high-headroom modes (write/refuse)
    # and image/coloc families, downsample near-ceiling fix, and cap whole_bone_*_write to protect GRPO yield.
    selected: list[dict] = []
    target = args.target_n

    fam_weight_score: dict[str, float] = {}
    for fam, rows in by_family.items():
        mode = _row_mode(rows[0])
        w = mode_weights.get(mode, 1.0)
        if _is_image_priority(fam):
            w *= 1.35
        fam_weight_score[fam] = len(rows) * w

    if not len(by_family) <= target <= len(eligible) or target <= 0:
        p.error(f"cannot select {target} rows covering {len(by_family)} eligible families from {len(eligible)} rows")
    whole = {family for family in by_family if _is_wholebone_write(family)}
    if len(whole) > args.max_wholebone_write:
        p.error("whole-bone write cap is smaller than the number of eligible whole-bone write families")
    counts = dict.fromkeys(sorted(by_family), 1)
    wb_count = len(whole)
    for _family, rows in by_family.items():
        rng.shuffle(rows)
        rows.sort(key=lambda r: r.get("difficulty") != "pipeline")
    while sum(counts.values()) < target:
        available = [
            f
            for f, n in counts.items()
            if n < len(by_family[f]) and (f not in whole or wb_count < args.max_wholebone_write)
        ]
        if not available:
            p.error(f"cannot reach {target} rows under the whole-bone write cap")
        family = min(
            available,
            key=lambda f: (
                by_family[f][counts[f]].get("difficulty") != "pipeline",
                (counts[f] + 1) / fam_weight_score[f],
                f,
            ),
        )
        counts[family] += 1
        wb_count += family in whole
    for family, count in counts.items():
        selected.extend(by_family[family][:count])

    selected.sort(key=_lpt_key)
    write_slice(selected)

    sel_families = Counter(r.get("split_family", "unknown") for r in selected)
    sel_modes = Counter(_row_mode(r) for r in selected)
    sel_diffs = Counter(r.get("difficulty", "unknown") for r in selected)
    elig_family_mode = Counter((r.get("split_family", "unknown"), _row_mode(r)) for r in eligible)

    missing_families = sorted(set(all_families) - set(sel_families))
    missing_family_modes = sorted(
        f"{fam}:{mode} (was {cnt})"
        for (fam, mode), cnt in all_family_mode.items()
        if elig_family_mode[(fam, mode)] == 0
    )

    report = {
        "release_dir": str(args.release_dir),
        "out_jsonl": str(args.out_jsonl),
        "total_train": len(all_rows),
        "drop_reasons": dict(drop_reasons),
        "eligible_count": len(eligible),
        "selected_count": len(selected),
        "all_families_count": len(all_families),
        "selected_families_count": len(sel_families),
        "missing_families": missing_families,
        "missing_family_modes": missing_family_modes,
        "selected_modes": dict(sel_modes),
        "selected_difficulties": dict(sel_diffs),
        "mode_weights": mode_weights,
        "wholebone_selected": {k: v for k, v in sorted(sel_families.items()) if "whole_bone" in k},
    }
    report_path = args.out_jsonl.with_suffix(".summary.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
