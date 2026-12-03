"""Export a writing-assistant world's situation starts as Halo JSONL."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from writing_assistant.episode.library import Library
from writing_assistant.episode.store import LOCAL_DEV
from writing_assistant.suites.situations import ABOUT

# Arrow infers a struct from each JSON object. Different actors or paths would become
# nullable keys in every example, so these variable-key objects travel as JSON strings.
JSON_FIELDS = ("task", "files", "file_revs", "file_acl")
CONTEXT_FIELDS = (*JSON_FIELDS, "kind", "world", "situation_id", "split")


def reject_private(split: str, paths: set[str]) -> None:
    if split == LOCAL_DEV or any(LOCAL_DEV in Path(path).parts for path in paths):
        raise ValueError("local_dev worlds and paths cannot leave the writing-assistant library")


def export_world(library: Library, world: str, out: Path, kinds: set[str] | None = None) -> int:
    """Write one row per selected situation start, never rollouts or scores."""
    count = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as scratch:
        pending = Path(scratch) / out.name
        with pending.open("w", encoding="utf-8") as stream, library.open(world) as store, store.reading():
            root = store.load(world, at=0)
            reject_private(root.split, root.files.keys() | root.state.get("file_acl", {}).keys())
            for name in store.situations():
                episode = store.load(name, at=0)
                if episode.suite != "situations":
                    continue
                task = episode.state["task"]
                kind = task["kind"]
                if kinds is not None and kind not in kinds:
                    continue
                acl = episode.state.get("file_acl", {})
                reject_private(episode.split, episode.files.keys() | acl.keys())
                row: dict[str, Any] = {
                    "prompt": task["payload"]["request"],
                    "task": task,
                    "files": episode.files,
                    "file_revs": episode.file_revs,
                    "file_acl": acl,
                    "kind": kind,
                    "world": world,
                    "situation_id": name,
                    "split": episode.split,
                }
                for key in JSON_FIELDS:
                    row[key] = json.dumps(row[key], ensure_ascii=False)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
        if not count:
            raise ValueError(f"{world}: no matching situations")
        pending.replace(out)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", required=True)
    parser.add_argument("--library", type=Path, help="Library root (defaults to WA_LIBRARY or the usual library).")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kinds", nargs="+", choices=tuple(ABOUT))
    args = parser.parse_args()
    count = export_world(Library(args.library), args.world, args.out, set(args.kinds) if args.kinds else None)
    print(f"{count} situations → {args.out}")  # noqa: T201


if __name__ == "__main__":
    main()
