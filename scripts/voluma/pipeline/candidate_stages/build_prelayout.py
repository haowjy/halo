"""Build the pre-layout task stage for flexible-release capture."""

import json
import os
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

from scripts.environments.morphometry.bone_release import (
    _write_attribution,
    _write_rows,
    build_bone_splits,
)
from scripts.environments.morphometry.bone_specimens import load_bone_specimens
from scripts.environments.morphometry.overlap import verify_overlap
from scripts.environments.morphometry.volumes import LIBRARY_DIR


def main() -> None:
    crops_source, target = map(Path, sys.argv[1:3])
    if target.exists():
        shutil.rmtree(target)
    stage = target.with_name(target.name + ".staging")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    library = stage / LIBRARY_DIR
    shutil.copytree(crops_source, library, copy_function=os.link)
    records = load_bone_specimens(library)
    splits = build_bone_splits(library, seed=0)
    verify_overlap(splits["train"], splits["eval"], library=library)
    _write_attribution(stage, splits, records)
    for split, tasks in splits.items():
        _write_rows(stage / f"{split}.jsonl", (asdict(task) for task in tasks))
    stage.rename(target)
    print(json.dumps({split: len(tasks) for split, tasks in splits.items()}, indent=2))


if __name__ == "__main__":
    main()
