"""Shared episode-inspection and path helpers for the Writing Assistant recipe."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from writing_assistant.episode import Episode
from writing_assistant.episode.model import norm_path
from writing_assistant.suites import SUBJECT


def norm_path_safe(path: Any) -> str:
    try:
        return norm_path(str(path))
    except ValueError:
        return str(path)


def as_str_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if item is not None]
    return []


def must_not_read_paths(checks: Mapping[str, Any] | None) -> set[str]:
    if not isinstance(checks, Mapping):
        return set()
    return {norm_path_safe(path) for path in as_str_list(checks.get("must_not_read")) if path}


def subject_touched_paths(episode: Episode) -> set[str]:
    touched: set[str] = set()
    for event in episode.events:
        if event.kind != "tool" or episode.actors.get(event.actor) != SUBJECT:
            continue
        res = event.data.get("result")
        if not isinstance(res, Mapping) or not res.get("ok"):
            continue
        name = event.data.get("name")
        args = event.data.get("args") if isinstance(event.data.get("args"), Mapping) else {}
        if name in ("read", "edit", "write", "delete"):
            path = res.get("path") or args.get("path")
            if path:
                touched.add(norm_path_safe(path))
        elif name == "grep":
            for match in res.get("matches") or ():
                if isinstance(match, Mapping) and match.get("path"):
                    touched.add(norm_path_safe(match["path"]))
        elif name == "move":
            for key in ("src", "dst"):
                path = res.get(key) or args.get(key)
                if path:
                    touched.add(norm_path_safe(path))
    for actor, cast in episode.actors.items():
        if cast == SUBJECT:
            for path in episode.state.get("file_reads", {}).get(actor, {}):
                touched.add(norm_path_safe(path))
    return touched


def subject_writes(episode: Episode) -> dict[str, str | None]:
    before: dict[str, str | None] = {}
    after: dict[str, str | None] = {}
    for event in episode.events:
        if event.kind == "file_write" and episode.actors.get(event.actor) == SUBJECT:
            path = event.data["path"]
            before.setdefault(path, event.data["before"])
            after[path] = event.data["after"]
    return {path: text for path, text in after.items() if before[path] != text}
