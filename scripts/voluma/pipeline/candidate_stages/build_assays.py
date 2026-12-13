"""Trial-build candidate15 for the assays lane from candidate14, reusing reviewed prompts."""

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

from scripts.environments.morphometry.bone_release import build_bone_splits
from scripts.environments.morphometry.candidate_release import build_flexible_task, without_empty_write_starter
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
    source, target = map(Path, sys.argv[1:])
    if target.exists():
        shutil.rmtree(target)
    stage = target.with_name(target.name + ".staging")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    for item in source.iterdir():
        if item.name == LIBRARY_DIR:
            (stage / item.name).symlink_to(item.resolve())
        elif item.is_file():
            shutil.copy2(item, stage / item.name)

    library = source / LIBRARY_DIR
    bone_splits = build_bone_splits(library, seed=0)
    removed_starters = set(json.loads((source / WHOLE_BONE_METADATA).read_text(encoding="utf-8"))[REMOVED_STARTERS])

    counts = Counter()
    for split in ("train", "eval"):
        generated = {}
        for task in bone_splits[split]:
            flex = build_flexible_task(task, 0, split)
            if flex.id in removed_starters:
                flex = without_empty_write_starter(flex)
            generated[flex.id] = flex

        out_lines = []
        for line in (source / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            gen = generated.get(row["id"])
            if gen is not None:
                changed = []
                if row["workspace_files"] != gen.workspace_files:
                    row["workspace_files"] = gen.workspace_files
                    changed.append("workspace")
                if row["template_prompt"] != gen.template_prompt:
                    row["template_prompt"] = gen.template_prompt
                    changed.append("template_prompt")
                if changed:
                    bucket = "assays" if row["protocol"] in ASSAYS_PROTOCOLS else "other"
                    counts[f"{bucket}:{split}:{'+'.join(changed)}"] += 1
                    if bucket == "assays":
                        counts[f"assays:{row['protocol']}/{row['family']}"] += 1
                else:
                    counts["unchanged"] += 1
            else:
                counts["whole_bone_unchanged"] += 1
            out_lines.append(json.dumps(row, ensure_ascii=False) + "\n")

        (stage / f"{split}.jsonl").write_text("".join(out_lines), encoding="utf-8")
        loaded = list(load_tasks(stage / f"{split}.jsonl"))
        assert len(loaded) == len(out_lines), (split, len(loaded), len(out_lines))

    stage.rename(target)
    print(json.dumps(dict(sorted(counts.items())), indent=2))


if __name__ == "__main__":
    main()
