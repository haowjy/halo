"""Export a writing-assistant world's situation starts as Halo JSONL."""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from writing_assistant.corpus import Corpus
from writing_assistant.corpus.release import may_leave, works_in
from writing_assistant.episode import norm_path
from writing_assistant.episode.library import Library
from writing_assistant.episode.store import LOCAL_DEV
from writing_assistant.suites import SUBJECT
from writing_assistant.suites.situations import ABOUT, Situations

# Arrow infers a struct from each JSON object. Different actors or paths would become
# nullable keys in every example, so these variable-key objects travel as JSON strings.
WORKSPACE_FIELDS = ("files", "file_revs", "file_acl")
JSON_FIELDS = ("task", *WORKSPACE_FIELDS)
CONTEXT_FIELDS = (*JSON_FIELDS, "kind", "world", "situation_id", "split", "initial_state", "origin")


def reject_private(split: str, paths: set[str]) -> None:
    if split == LOCAL_DEV or any(LOCAL_DEV in Path(path).parts for path in paths):
        raise ValueError("local_dev worlds and paths cannot leave the writing-assistant library")


def workspace_only[T](entries: dict[str, T]) -> dict[str, T]:
    """Exclude the reserved scorer directory from legacy workspaces."""
    return {path: value for path, value in entries.items() if norm_path(path).split("/", 1)[0] != "held"}


def export_world(
    library: Library,
    world: str,
    out: Path,
    kinds: set[str] | None = None,
    *,
    corpus: Corpus | None = None,
) -> int:
    """Write one row per selected situation start, never rollouts or scores."""
    count = 0
    scene = Situations()
    corpus = corpus if corpus is not None else Corpus()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as scratch:
        pending = Path(scratch) / out.name
        with pending.open("w", encoding="utf-8") as stream, library.open(world) as store, store.reading():
            root = store.load(world, at=0)
            reject_private(root.split, root.files.keys() | root.state.get("file_acl", {}).keys())
            root_works = works_in(root.state) | works_in(root.meta)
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
                provenance = root.meta | episode.meta | task["payload"]
                origin = provenance.get("origin", "generated")
                work_ids = root_works | works_in(episode.state) | works_in(episode.meta)
                corpus_start = any(
                    metadata.get("origin") in {"corpus", "public-domain"}
                    for metadata in (root.meta, episode.meta, task["payload"])
                )
                if (work_ids or corpus_start) and (not work_ids or not may_leave(corpus, work_ids)):
                    raise ValueError(f"{name}: corpus work metadata is missing or not redistributable")
                row: dict[str, Any] = {
                    "prompt": task["payload"]["request"],
                    "task": task,
                    "files": workspace_only(episode.files),
                    "file_revs": workspace_only(episode.file_revs),
                    "file_acl": workspace_only(acl),
                    "kind": kind,
                    "world": world,
                    "situation_id": name,
                    "split": episode.split,
                    "initial_state": provenance.get("initial_state", "project"),
                    "origin": origin,
                }
                for key in JSON_FIELDS:
                    row[key] = json.dumps(row[key], ensure_ascii=False)
                if episode.split == "train" and any(
                    cast not in (SUBJECT, "scripted") for cast in episode.actors.values()
                ):
                    # The authored opening and scripted lines need no model. Check who gets the first delivery.
                    delivery = asyncio.run(scene.next_delivery(episode, ""))
                    if delivery is not None and episode.actors[delivery[0]] != SUBJECT:
                        raise ValueError(
                            f"{name}: live counterpart {delivery[0]!r} would run before the first subject turn; "
                            "script that turn or give the first delivery to a subject"
                        )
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
    parser.add_argument("--corpus", type=Path, help="Corpus index root (defaults to the usual corpus cache).")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kinds", nargs="+", choices=tuple(ABOUT))
    args = parser.parse_args()
    count = export_world(
        Library(args.library),
        args.world,
        args.out,
        set(args.kinds) if args.kinds else None,
        corpus=Corpus(args.corpus) if args.corpus else None,
    )
    print(f"{count} situations → {args.out}")  # noqa: T201


if __name__ == "__main__":
    main()
