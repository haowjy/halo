#!/usr/bin/env python3
"""Build and verify the Round 3b morphometry training dataset (180 tasks: 135 write + 45 report).

Selects:
  - 135 untapped positive `write` tasks from candidate15b3/train.jsonl (never rolled out in Round 2,
    non-whole-bone, image-heavy: 100 image + 35 assay/tabular, prioritizing tasks with R1 GRPO spread).
  - 45 diversified `report` tasks from Round 3's `__r3rep` pool across all 10 protocols,
    prioritizing tasks that showed non-degenerate GRPO spread in Round 3 rollouts.

Strictly verifies:
  - 0 `refuse`, 0 `fix`, 0 `whole_bone`, 0 duplicate IDs
  - 0 overlap with eval_c15b3_lpt.jsonl on `id`, `split_family`, and `source_specimen`
  - LPT-sorted output + rollout_contract.yaml + crops symlink
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

IMAGE_PROTOCOLS = frozenset(
    {
        "histogram_v6",
        "calibration_v6",
        "nuclear_field",
        "reviewed_colocalization",
    }
)

ASSAY_PROTOCOLS = frozenset(
    {
        "plate_v6",
        "plate_audit_v6",
        "viability_4pl",
        "livak",
        "pfaffl",
        "fr_fcm_nested_benchmark",
        "cohort_oim",
    }
)

# 135 untapped positive write tasks: 100 image + 35 assay/tabular (all <= available never-in-R2 pool)
WRITE_QUOTAS: dict[str, int] = {
    # Image protocol quotas total 100.
    "histogram_v6": 35,
    "nuclear_field": 25,
    "calibration_v6": 20,
    "reviewed_colocalization": 20,
    # Assay and tabular protocol quotas total 35.
    "viability_4pl": 8,
    "plate_v6": 8,
    "fr_fcm_nested_benchmark": 8,
    "livak": 6,
    "pfaffl": 5,
}

# 45 diversified report tasks across all 10 protocols (19 image + 26 assay/tabular; 45/45 R3 spread+)
REPORT_QUOTAS: dict[str, int] = {
    # Image protocol quotas total 19.
    "histogram_v6": 6,
    "calibration_v6": 5,
    "reviewed_colocalization": 5,
    "nuclear_field": 3,
    # Assay and tabular protocol quotas total 26.
    "pfaffl": 5,
    "viability_4pl": 5,
    "fr_fcm_nested_benchmark": 5,
    "plate_v6": 4,
    "livak": 4,
    "cohort_oim": 3,
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_episode_rewards(path: Path) -> dict[str, list[float]]:
    rewards: dict[str, list[float]] = defaultdict(list)
    if not path.exists():
        return rewards
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("type") != "episode":
                continue
            tid = str(rec["id"])
            val = rec.get("reward")
            if val is not None:
                rewards[tid].append(float(val))
    return rewards


def load_r2_rolled_out_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("type") == "episode":
                tid = str(rec["id"])
                ids.add(tid)
                ids.add(tid.removesuffix("__sage"))
    return ids


def is_whole_bone(row: dict[str, Any]) -> bool:
    proto = str(row.get("protocol", "")).lower()
    sf = str(row.get("split_family", "")).lower()
    tid = str(row.get("id", "")).lower()
    return "whole" in proto or "whole" in sf or "wholebone" in tid


def has_refusal_case(row: dict[str, Any]) -> bool:
    if str(row.get("family", "")).lower() == "refuse":
        return True
    if row.get("expected_refusal") or row.get("refusal_reason"):
        return True
    vc = row.get("visible_case")
    if isinstance(vc, dict) and (vc.get("expected_refusal") or vc.get("refusal_reason")):
        return True
    for hc in row.get("hidden_cases") or []:
        if isinstance(hc, dict) and (hc.get("expected_refusal") or hc.get("refusal_reason")):
            return True
    return False


def lpt_key(row: dict[str, Any]) -> tuple[int, str]:
    sf = str(row.get("split_family", "")).lower()
    proto = str(row.get("protocol", "")).lower()
    tid = str(row.get("id", ""))
    mode = str(row.get("family", "")).lower()
    if "whole" in proto or "whole" in sf or "wholebone" in tid.lower():
        tier = 0
    elif any(k in proto or k in sf for k in ("coloc", "cell", "nuclei", "nuclear_field")):
        tier = 1
    elif proto in ("histogram_v6", "calibration_v6") and mode == "write":
        tier = 2
    elif mode == "write":
        tier = 3
    elif mode == "report":
        tier = 4
    else:
        tier = 5
    return (tier, tid)


def reward_spread(rews: list[float]) -> float:
    return (max(rews) - min(rews)) if len(rews) >= 2 else 0.0


def select_write_tasks(
    train_rows: list[dict[str, Any]],
    r2_ids: set[str],
    r1_rewards: dict[str, list[float]],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    by_proto_untapped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_proto_fallback: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in train_rows:
        if str(row.get("family", "")).lower() != "write":
            continue
        if is_whole_bone(row) or has_refusal_case(row):
            continue
        proto = str(row.get("protocol", ""))
        if str(row["id"]) not in r2_ids:
            by_proto_untapped[proto].append(row)
        else:
            by_proto_fallback[proto].append(row)

    selected: list[dict[str, Any]] = []
    stats: dict[str, Any] = {"from_r2_untapped": 0, "from_r2_fallback": 0, "r1_spread_positive": 0}

    def rank_pool(pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # Shuffle deterministically first so ties are broken uniformly.
        shuffled = list(pool)
        rng.shuffle(shuffled)

        # Prioritize tasks with non-degenerate R1 spread, then R1 mean < 1.0 (not trivially solved).
        def sort_key(r: dict[str, Any]) -> tuple[int, int, float]:
            rews = r1_rewards.get(str(r["id"]), [])
            sp = reward_spread(rews)
            has_sp = 1 if sp > 1e-9 else 0
            not_solved = 1 if (rews and (sum(rews) / len(rews)) < 0.999) else 0
            return (-has_sp, -not_solved, -sp)

        shuffled.sort(key=sort_key)
        return shuffled

    for proto, quota in WRITE_QUOTAS.items():
        untapped_ranked = rank_pool(by_proto_untapped.get(proto, []))
        chosen = untapped_ranked[:quota]
        stats["from_r2_untapped"] += len(chosen)
        if len(chosen) < quota:
            need = quota - len(chosen)
            fallback_ranked = rank_pool(by_proto_fallback.get(proto, []))
            if len(fallback_ranked) < need:
                raise ValueError(
                    f"Not enough write tasks for {proto}: needed {quota}, found {len(chosen) + len(fallback_ranked)}"
                )
            chosen.extend(fallback_ranked[:need])
            stats["from_r2_fallback"] += need
        for r in chosen:
            if reward_spread(r1_rewards.get(str(r["id"]), [])) > 1e-9:
                stats["r1_spread_positive"] += 1
            selected.append(copy.deepcopy(r))

    return selected, stats


def select_report_tasks(
    r3_hard_rows: list[dict[str, Any]],
    r3_rewards: dict[str, list[float]],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed + 1)
    by_proto: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in r3_hard_rows:
        if "__r3rep" not in str(row.get("id", "")):
            continue
        if str(row.get("family", "")).lower() != "report":
            continue
        if is_whole_bone(row) or has_refusal_case(row):
            continue
        by_proto[str(row.get("protocol", ""))].append(row)

    selected: list[dict[str, Any]] = []
    spread_count = 0
    for proto, quota in REPORT_QUOTAS.items():
        pool = list(by_proto.get(proto, []))
        if len(pool) < quota:
            raise ValueError(f"Not enough __r3rep report tasks for {proto}: needed {quota}, found {len(pool)}")
        rng.shuffle(pool)

        def sort_key(r: dict[str, Any]) -> tuple[int, float, float]:
            rews = r3_rewards.get(str(r["id"]), [])
            sp = reward_spread(rews)
            has_sp = 1 if sp > 1e-9 else 0
            mean_r = (sum(rews) / len(rews)) if rews else 0.5
            # Prefer mid-range mean reward (~0.5) among spread-positive tasks for maximal GRPO signal.
            return (-has_sp, -sp, abs(mean_r - 0.5))

        pool.sort(key=sort_key)
        chosen = pool[:quota]
        for r in chosen:
            if reward_spread(r3_rewards.get(str(r["id"]), [])) > 1e-9:
                spread_count += 1
            selected.append(copy.deepcopy(r))

    return selected, {"r3_spread_positive": spread_count, "total_report": len(selected)}


def verify_dataset(
    selected: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    r2_ids: set[str],
) -> dict[str, Any]:
    eval_ids = {str(e["id"]) for e in eval_rows}
    eval_sfs = {e.get("split_family") for e in eval_rows if e.get("split_family")}
    eval_specs = {e.get("source_specimen") for e in eval_rows if e.get("source_specimen")}

    seen_ids: set[str] = set()
    modes = Counter()
    protocols = Counter()
    image_count = 0
    assay_count = 0
    write_in_r2 = 0

    for row in selected:
        tid = str(row["id"])
        assert tid not in seen_ids, f"Duplicate task id: {tid}"
        seen_ids.add(tid)

        mode = str(row.get("family", "")).lower()
        assert mode in {"write", "report"}, f"Forbidden family {mode!r} on {tid}"
        assert not has_refusal_case(row), f"Refusal case leaked into {tid}"
        assert not is_whole_bone(row), f"Whole-bone task leaked into {tid}"

        assert tid not in eval_ids, f"Eval ID overlap: {tid}"
        assert row.get("split_family") not in eval_sfs, f"Eval split_family overlap: {row.get('split_family')} ({tid})"
        assert row.get("source_specimen") not in eval_specs, (
            f"Eval source_specimen overlap: {row.get('source_specimen')} ({tid})"
        )

        proto = str(row.get("protocol", ""))
        modes[mode] += 1
        protocols[proto] += 1
        if proto in IMAGE_PROTOCOLS:
            image_count += 1
        elif proto in ASSAY_PROTOCOLS:
            assay_count += 1
        else:
            raise AssertionError(f"Unexpected protocol {proto!r} on {tid}")

        if mode == "write" and tid in r2_ids:
            write_in_r2 += 1

    assert len(selected) == 180, f"Expected 180 tasks, got {len(selected)}"
    assert modes["write"] == 135, f"Expected 135 write tasks, got {modes['write']}"
    assert modes["report"] == 45, f"Expected 45 report tasks, got {modes['report']}"
    assert modes["refuse"] == 0 and modes["fix"] == 0
    assert write_in_r2 == 0, f"Expected 0 write tasks from R2, got {write_in_r2}"

    return {
        "total": len(selected),
        "modes": dict(modes),
        "protocols": dict(sorted(protocols.items())),
        "image_tasks": image_count,
        "assay_tabular_tasks": assay_count,
        "write_image_tasks": sum(
            1 for r in selected if r.get("family") == "write" and r.get("protocol") in IMAGE_PROTOCOLS
        ),
        "write_assay_tasks": sum(
            1 for r in selected if r.get("family") == "write" and r.get("protocol") in ASSAY_PROTOCOLS
        ),
        "report_image_tasks": sum(
            1 for r in selected if r.get("family") == "report" and r.get("protocol") in IMAGE_PROTOCOLS
        ),
        "report_assay_tasks": sum(
            1 for r in selected if r.get("family") == "report" and r.get("protocol") in ASSAY_PROTOCOLS
        ),
        "write_in_r2_count": write_in_r2,
        "eval_overlap": {"id": 0, "split_family": 0, "source_specimen": 0},
    }


def write_rollout_contract(src_contract: Path, dst_contract: Path, tasks_jsonl: Path) -> None:
    lines = src_contract.read_text(encoding="utf-8").splitlines()
    out_lines: list[str] = []
    for i, line in enumerate(lines):
        if i == 0 and line.startswith("#"):
            out_lines.append(
                "# Round 3b Morphometry Rollout Contract (180 tasks: 135 untapped positive write + 45 report)"
            )
        elif line.strip().startswith("tasks_path:"):
            indent = line[: len(line) - len(line.lstrip())]
            out_lines.append(f"{indent}tasks_path: {tasks_jsonl}")
        else:
            out_lines.append(line)
    dst_contract.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-jsonl", type=Path, required=True)
    p.add_argument("--crops-dir", type=Path, required=True)
    p.add_argument("--eval-jsonl", type=Path, required=True)
    p.add_argument("--r1-traj", type=Path, required=True)
    p.add_argument("--r2-traj", type=Path, required=True)
    p.add_argument("--r3-hard", type=Path, required=True)
    p.add_argument("--r3-traj", type=Path, required=True)
    p.add_argument("--r3-contract", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261211)
    args = p.parse_args()

    train_rows = load_jsonl(args.train_jsonl)
    eval_rows = load_jsonl(args.eval_jsonl)
    r3_hard_rows = load_jsonl(args.r3_hard)
    r2_ids = load_r2_rolled_out_ids(args.r2_traj)
    r1_rewards = load_episode_rewards(args.r1_traj)
    r3_rewards = load_episode_rewards(args.r3_traj)

    write_tasks, write_stats = select_write_tasks(train_rows, r2_ids, r1_rewards, seed=args.seed)
    report_tasks, report_stats = select_report_tasks(r3_hard_rows, r3_rewards, seed=args.seed)

    selected = write_tasks + report_tasks
    selected.sort(key=lpt_key)
    verified = verify_dataset(selected, eval_rows, r2_ids)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / "train_r3b_morphometry.jsonl"
    out_jsonl.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected), encoding="utf-8")

    # Symlink crops
    crops_dst = args.out_dir / "crops"
    crops_src = args.crops_dir.resolve()
    if crops_dst.is_symlink() or crops_dst.exists():
        if crops_dst.resolve() != crops_src:
            raise ValueError(f"{crops_dst} points to {crops_dst.resolve()}, expected {crops_src}")
    else:
        crops_dst.symlink_to(crops_src)

    # Write rollout_contract.yaml
    out_contract = args.out_dir / "rollout_contract.yaml"
    write_rollout_contract(args.r3_contract, out_contract, out_jsonl)

    summary = {
        "out_jsonl": str(out_jsonl),
        "rollout_contract": str(out_contract),
        "crops_symlink": str(crops_dst),
        "seed": args.seed,
        "write_selection": write_stats,
        "report_selection": report_stats,
        "verified": verified,
    }
    summary_path = args.out_dir / "train_r3b_morphometry.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
