"""Build the merged structural task stage from a prior release."""

import json
import os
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
from scripts.environments.morphometry.case_input import WholeBoneCase
from scripts.environments.morphometry.layout import WorkspaceLayout
from scripts.environments.morphometry.overlap import verify_overlap
from scripts.environments.morphometry.protocol import PROTOCOLS
from scripts.environments.morphometry.self_check import _reviewed_drops
from scripts.environments.morphometry.tasks import load_tasks
from scripts.environments.morphometry.volumes import LIBRARY_DIR
from scripts.environments.morphometry.whole_bone_release import (
    _DIRECTIONS,
    _OUTPUTS,
    REMOVED_STARTERS,
)
from scripts.environments.morphometry.whole_bone_release import METADATA as WHOLE_BONE_METADATA
from scripts.environments.morphometry.whole_bone_sources import SOURCES
from scripts.environments.workspace_layout import render_protocol

WHOLE_BONE_SOURCE_BY_PROTOCOL = {
    "whole_bone_hasi": "hasi",
    "whole_bone_ranzoni": "ranzoni",
    "whole_bone_stephens": "stephens",
}


def main() -> None:
    source, target = map(Path, sys.argv[1:3])
    if target.exists():
        shutil.rmtree(target)
    stage = target.with_name(target.name + ".staging")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    # Hardlink crops/ and copy metadata files; do not copy old request-review.jsonl sheets.
    shutil.copytree(source / LIBRARY_DIR, stage / LIBRARY_DIR, copy_function=os.link)
    for name in ("ATTRIBUTION.md", "flexible-release.json", WHOLE_BONE_METADATA, "placements.jsonl"):
        if (source / name).is_file():
            shutil.copy2(source / name, stage / name)

    library = stage / LIBRARY_DIR
    bone_splits = build_bone_splits(library, seed=0)
    reviewed_drops, expected_reworded = _reviewed_drops(stage, seed=0)
    removed_starters = set(json.loads((stage / WHOLE_BONE_METADATA).read_text(encoding="utf-8"))[REMOVED_STARTERS])

    counts = Counter()
    loaded_splits = {}

    for split in ("train", "eval"):
        # 1. Regenerate all non-whole-bone tasks directly from merged code.
        generated = {}
        removed_seen = set()
        for task in bone_splits[split]:
            if task.id in reviewed_drops:
                counts[f"dropped_by_flexible_release:{split}"] += 1
                continue
            flex = build_flexible_task(task, 0, split)
            trimmed = without_empty_write_starter(flex)
            if trimmed is not flex:
                removed_seen.add(flex.id)
            generated[trimmed.id] = trimmed

        # 2. Walk candidate14 split in order, replacing non-whole-bone rows with regenerated tasks,
        #    dropping whole_bone_ranzoni/fix, and refreshing kept whole-bone docs + templates.
        out_lines = []
        seen_non_wb = set()
        for line in (source / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            proto = row["protocol"]
            fam = row["family"]
            is_wb = proto in WHOLE_BONE_SOURCE_BY_PROTOCOL
            if not is_wb:
                gen = generated[row["id"]]
                seen_non_wb.add(row["id"])
                out_row = json.loads(json.dumps(asdict(gen), ensure_ascii=False))
                out_row["prompt"] = row["prompt"]
                out_lines.append(json.dumps(out_row, ensure_ascii=False) + "\n")
                counts[f"{split}:{proto}/{fam}"] += 1
            else:
                if proto == "whole_bone_ranzoni" and fam == "fix":
                    counts["dropped:whole_bone_ranzoni/fix"] += 1
                    continue
                layout = WorkspaceLayout(**row["layout"])
                proto_text = render_protocol(PROTOCOLS[proto].text, layout.inputs, layout.protocol_style)
                row["workspace_files"][layout.protocol_path] = proto_text
                src_name = WHOLE_BONE_SOURCE_BY_PROTOCOL[proto]
                spec = SOURCES[src_name]
                direction = _DIRECTIONS[split][fam]
                template_prompt = f"{spec.frame} {direction} {_OUTPUTS[split]}"
                row["template_prompt"] = template_prompt
                out_lines.append(json.dumps(row, ensure_ascii=False) + "\n")
                counts[f"{split}:{proto}/{fam}"] += 1

        assert seen_non_wb == set(generated), (
            split,
            len(seen_non_wb),
            len(generated),
            set(generated) - seen_non_wb,
            seen_non_wb - set(generated),
        )
        assert removed_seen <= removed_starters, (split, removed_seen - removed_starters)
        dst_path = stage / f"{split}.jsonl"
        dst_path.write_text("".join(out_lines), encoding="utf-8")
        loaded = list(load_tasks(dst_path))
        assert len(loaded) == len(out_lines), (split, len(loaded), len(out_lines))
        loaded_splits[split] = loaded

    non_wb_total = sum(
        1 for tasks in loaded_splits.values() for t in tasks if not isinstance(t.visible_case, WholeBoneCase)
    )
    assert non_wb_total == expected_reworded, (non_wb_total, expected_reworded)
    verify_overlap(loaded_splits["train"], loaded_splits["eval"], library=library)

    # Update whole-bone-release.json source counts for dropped ranzoni/fix (35 -> 21).
    wb_meta = json.loads((stage / WHOLE_BONE_METADATA).read_text(encoding="utf-8"))
    wb_meta["sources"]["train"]["ranzoni"] = sum(
        1 for t in loaded_splits["train"] if t.protocol == "whole_bone_ranzoni"
    )
    (stage / WHOLE_BONE_METADATA).write_text(json.dumps(wb_meta, indent=2) + "\n", encoding="utf-8")

    stage.rename(target)
    print(json.dumps(dict(sorted(counts.items())), indent=2))


if __name__ == "__main__":
    main()
