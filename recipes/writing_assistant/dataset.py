"""Export a writing-assistant world's situation starts as Halo JSONL."""

import argparse
import asyncio
import contextlib
import json
from collections.abc import Mapping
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


def row_length_key(row: Mapping[str, Any]) -> tuple[int, int]:
    """Sort key for longest-first ordering: expected peak/rollout tokens (fallback: files chars // 4), then files chars."""
    task = row.get("task")
    if isinstance(task, str):
        task = json.loads(task)
    payload = task.get("payload") if isinstance(task, Mapping) else None
    ctx = payload.get("context_estimate") if isinstance(payload, Mapping) else None
    if not isinstance(ctx, Mapping):
        initial_state = row.get("initial_state")
        if isinstance(initial_state, str) and initial_state.startswith("{"):
            with contextlib.suppress(ValueError):
                initial_state = json.loads(initial_state)
        if isinstance(initial_state, Mapping):
            ctx = initial_state.get("context_estimate")
    expected = None
    if isinstance(ctx, Mapping):
        expected = ctx.get("expected_peak_tokens")
        if expected is None:
            expected = ctx.get("expected_rollout_tokens")
    files = row.get("files")
    if isinstance(files, str):
        files = json.loads(files)
    files_chars = (
        sum(len(text) for text in files.values() if isinstance(text, str)) if isinstance(files, Mapping) else 0
    )
    primary = int(expected) if isinstance(expected, (int, float)) else files_chars // 4
    return primary, files_chars


def order_jsonl_longest_first(src: Path, dst: Path | None = None) -> int:
    """Sort a Halo JSONL export descending by expected rollout length so long episodes launch first."""
    target = dst or src
    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{src}: no rows to order")
    rows.sort(key=row_length_key, reverse=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as scratch:
        pending = Path(scratch) / target.name
        with pending.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        pending.replace(target)
    return len(rows)


def export_world(
    library: Library,
    world: str,
    out: Path,
    kinds: set[str] | None = None,
    *,
    corpus: Corpus | None = None,
    order_longest_first: bool = False,
) -> int:
    """Write one row per selected situation start, never rollouts or scores."""
    rows: list[dict[str, Any]] = []
    scene = Situations()
    corpus = corpus if corpus is not None else Corpus()
    out.parent.mkdir(parents=True, exist_ok=True)
    with library.open(world) as store, store.reading():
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
            if episode.split == "train" and any(cast not in (SUBJECT, "scripted") for cast in episode.actors.values()):
                # The authored opening and scripted lines need no model. Check who gets the first delivery.
                delivery = asyncio.run(scene.next_delivery(episode, ""))
                if delivery is not None and episode.actors[delivery[0]] != SUBJECT:
                    raise ValueError(
                        f"{name}: live counterpart {delivery[0]!r} would run before the first subject turn; "
                        "script that turn or give the first delivery to a subject"
                    )
            rows.append(row)
    if not rows:
        raise ValueError(f"{world}: no matching situations")
    if order_longest_first:
        rows.sort(key=row_length_key, reverse=True)
    with TemporaryDirectory(dir=out.parent) as scratch:
        pending = Path(scratch) / out.name
        with pending.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        pending.replace(out)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--world", help="World ID in the library to export.")
    source.add_argument("--input", type=Path, help="Existing JSONL export to reorder longest-first.")
    parser.add_argument("--library", type=Path, help="Library root (defaults to WA_LIBRARY or the usual library).")
    parser.add_argument("--corpus", type=Path, help="Corpus index root (defaults to the usual corpus cache).")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kinds", nargs="+", choices=tuple(ABOUT))
    parser.add_argument(
        "--order-longest-first",
        action="store_true",
        help="Sort exported rows descending by context_estimate.expected_peak_tokens (fallback: expected_rollout_tokens, then files char length).",
    )
    args = parser.parse_args()
    if args.input is not None:
        count = order_jsonl_longest_first(args.input, args.out)
        print(f"{count} rows ordered longest-first → {args.out}")  # noqa: T201
        return
    count = export_world(
        Library(args.library),
        args.world,
        args.out,
        set(args.kinds) if args.kinds else None,
        corpus=Corpus(args.corpus) if args.corpus else None,
        order_longest_first=args.order_longest_first,
    )
    print(f"{count} situations → {args.out}")  # noqa: T201


if __name__ == "__main__":
    main()
