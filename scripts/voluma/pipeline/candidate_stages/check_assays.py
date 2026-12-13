"""Run full release-consistency checks and Bubblewrap self-check over the assays lane."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from halo.environments.sandbox.bubblewrap import BubblewrapSandbox
from scripts.environments.morphometry.bone_release import build_bone_splits
from scripts.environments.morphometry.candidate_release import build_flexible_task, without_empty_write_starter
from scripts.environments.morphometry.case_input import WholeBoneCase
from scripts.environments.morphometry.overlap import verify_overlap
from scripts.environments.morphometry.self_check import _reviewed_drops, _verify_v6
from scripts.environments.morphometry.tasks import load_tasks
from scripts.environments.morphometry.volumes import LIBRARY_DIR
from scripts.environments.morphometry.whole_bone_release import METADATA as WHOLE_BONE_METADATA
from scripts.environments.morphometry.whole_bone_release import REMOVED_STARTERS

ASSAYS_PROTOCOLS = {
    "plate_v6",
    "plate_archive_v6",
    "plate_audit_v6",
    "livak",
    "pfaffl",
    "viability_4pl",
    "fr_fcm_nested_benchmark",
}


def main():
    directory = Path(sys.argv[1])
    log_path = Path(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    library = directory / LIBRARY_DIR

    bone_splits = build_bone_splits(library, seed=0)
    reviewed = _reviewed_drops(directory, seed=0)
    removed_starters = set(json.loads((directory / WHOLE_BONE_METADATA).read_text(encoding="utf-8"))[REMOVED_STARTERS])

    splits = {}
    missing_ids = set()
    removed_seen = set()
    base_count = 0
    for split in ("train", "eval"):
        split_tasks = list(load_tasks(directory / f"{split}.jsonl"))
        original = [build_flexible_task(task, 0, split) for task in bone_splits[split]]
        retained = [task for task in split_tasks if not isinstance(task.visible_case, WholeBoneCase)]
        base_count += len(retained)
        present = {task.id for task in retained}
        missing_ids.update(task.id for task in original if task.id not in present)
        original = [task for task in original if task.id not in reviewed[0]]
        trimmed = [without_empty_write_starter(task) for task in original]
        removed_seen.update(task.id for task, res in zip(original, trimmed, strict=True) if res is not task)
        original = trimmed
        assert len(retained) == len(original), (split, len(retained), len(original))
        assert [replace(task, prompt=task.template_prompt) for task in retained] == original, (
            f"{split}: written records do not match generated tasks"
        )
        splits[split] = split_tasks
    assert missing_ids == reviewed[0] and base_count == reviewed[1], "drop ledger mismatch"
    assert removed_seen == removed_starters, "removed starters mismatch"
    verify_overlap(splits["train"], splits["eval"], library=library)
    print("Release consistency and overlap checks PASSED.", flush=True)

    lane_tasks = [t for split in splits.values() for t in split if t.protocol in ASSAYS_PROTOCOLS]
    print(f"Running _verify_v6 on {len(lane_tasks)} assays lane tasks with {workers} workers...", flush=True)

    summary = defaultdict(lambda: {"count": 0, "ref_min": 1.0, "broken_max": None, "rule_max": None})
    sandbox = BubblewrapSandbox()
    try:
        with log_path.open("w", encoding="utf-8") as log, ThreadPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(lambda t: _verify_v6(t, sandbox, library), lane_tasks):
                log.write(json.dumps(result) + "\n")
                log.flush()
                key = f"{result['protocol']}/{result['family']}"
                s = summary[key]
                s["count"] += 1
                s["ref_min"] = min(s["ref_min"], result["reference_score"])
                if result["broken_score"] is not None:
                    s["broken_max"] = (
                        result["broken_score"]
                        if s["broken_max"] is None
                        else max(s["broken_max"], result["broken_score"])
                    )
                for score in result["rule_breakers"].values():
                    s["rule_max"] = score if s["rule_max"] is None else max(s["rule_max"], score)
    finally:
        sandbox.close()

    print("\n=== ASSAYS SELF-CHECK SUMMARY ===")
    for key, s in sorted(summary.items()):
        print(
            f"{key:35s} n={s['count']:3d} ref_min={s['ref_min']:.3f} broken_max={s['broken_max']} rule_max={s['rule_max']}"
        )


if __name__ == "__main__":
    main()
