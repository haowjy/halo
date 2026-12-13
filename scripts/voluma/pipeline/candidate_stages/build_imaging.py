"""Build trial candidate15 for the imaging lane from candidate14, reusing reviewed prompts.

Run from the repository root inside the Halo image:
    python3 scripts/voluma/pipeline/candidate_stages/build_imaging.py <candidate14> <candidate15>
"""

import ast
import json
import shutil
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from scripts.environments.morphometry.bone_release import build_bone_splits
from scripts.environments.morphometry.candidate_release import (
    build_flexible_task,
    without_empty_write_starter,
)
from scripts.environments.morphometry.tasks import load_tasks

IMAGING_PROTOCOLS = frozenset({"nuclear_field", "nuclei_v6", "reviewed_colocalization", "hippocampal_contours"})


def _copy_with_hardlinked_crops(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=False)
    for item in source.iterdir():
        dst = target / item.name
        if item.is_dir():
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)


def _check_dead_names(code: str, label: str) -> None:
    tree = ast.parse(code)
    assigned: dict[str, int] = {}
    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                assigned[node.id] = assigned.get(node.id, 0) + 1
            elif isinstance(node.ctx, ast.Load):
                used.add(node.id)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                assigned[name] = assigned.get(name, 0) + 1
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                name = alias.asname or alias.name
                assigned[name] = assigned.get(name, 0) + 1
    unused = sorted(name for name in assigned if name not in used and not name.startswith("_"))
    if unused:
        raise ValueError(f"{label}: unused names in starter: {unused}")


def main() -> None:
    source, target = map(Path, sys.argv[1:3])
    if target.exists():
        shutil.rmtree(target)
    stage = target.with_name(target.name + ".staging")
    if stage.exists():
        shutil.rmtree(stage)

    _copy_with_hardlinked_crops(source, stage)
    library = stage / "crops"
    splits = build_bone_splits(library, seed=0)
    generated_by_id = {}
    for split, tasks in splits.items():
        for task in tasks:
            flex = without_empty_write_starter(build_flexible_task(task, 0, split))
            generated_by_id[flex.id] = flex

    counts = Counter()
    for split in ("train", "eval"):
        lines = (source / f"{split}.jsonl").read_bytes().splitlines(keepends=True)
        out = []
        for line in lines:
            row = json.loads(line)
            if row["protocol"] not in IMAGING_PROTOCOLS:
                out.append(line)
                counts["other_lane_byte_identical"] += 1
                continue
            gen = generated_by_id[row["id"]]
            rebuilt = json.loads(json.dumps(asdict(gen), ensure_ascii=False))
            # Preserve candidate14's reviewed prompt verbatim.
            rebuilt["prompt"] = row["prompt"]
            # Check no output-export tail and no dead names in starters.
            if gen.starter_path:
                starter = rebuilt["workspace_files"][gen.starter_path]
                if "_original.unlink()" in starter or "import csv as _csv" in starter:
                    raise ValueError(f"{row['id']}: output-export tail leaked into starter")
                _check_dead_names(starter, row["id"])
            out.append((json.dumps(rebuilt, ensure_ascii=False) + "\n").encode())
            counts[f"{split}:{row['protocol']}:{row['family']}"] += 1
        (stage / f"{split}.jsonl").write_bytes(b"".join(out))
        loaded = list(load_tasks(stage / f"{split}.jsonl"))
        assert len(loaded) == len(lines)

    stage.rename(target)
    print(json.dumps(dict(sorted(counts.items())), indent=2))


if __name__ == "__main__":
    main()
