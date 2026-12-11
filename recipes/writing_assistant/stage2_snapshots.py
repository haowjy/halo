"""Stage-2 snapshot harvesting and continuation helpers for Writing Assistant."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from writing_assistant.episode import Episode
from writing_assistant.episode.store import LOCAL_DEV
from writing_assistant.suites import SUBJECT

from recipes.writing_assistant.dataset import reject_private
from recipes.writing_assistant.episode_helpers import norm_path_safe, subject_writes
from recipes.writing_assistant.live_author import author_excluded_paths

DEFAULT_MAX_PRIOR_CHARS = 2500
DEFAULT_MAX_MELD_P_AI = 0.75
PRIOR_CONTEXT_PREFIX = "Prior session context (for continuity):\n"
PRIOR_CONTEXT_SEPARATOR = "\n\n---\n"

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_WS_RE = re.compile(r"\s+")


def format_prior_context_delivery(prior_context: str, delivery_content: str) -> str:
    """Prepend a compact prior-session handoff block to an opening delivery."""
    cleaned = prior_context.strip()
    if not cleaned:
        return delivery_content
    return f"{PRIOR_CONTEXT_PREFIX}{cleaned}{PRIOR_CONTEXT_SEPARATOR}{delivery_content}"


def passes_graduation_gate(
    *,
    completed: bool,
    solved: bool,
    repetition_loops: int,
    stalls: int,
    meld_p_ai: float | None = None,
    max_meld_p_ai: float | None = DEFAULT_MAX_MELD_P_AI,
) -> bool:
    """Return True iff a finished episode meets the deterministic Stage-2 graduation gate."""
    if not completed or not solved:
        return False
    if repetition_loops != 0 or stalls != 0:
        return False
    if meld_p_ai is not None:
        if math.isnan(meld_p_ai):
            return False
        if max_meld_p_ai is not None and meld_p_ai > max_meld_p_ai:
            return False
    return True


def snapshot_passes_gate(
    snapshot: Mapping[str, Any],
    *,
    max_meld_p_ai: float | None = DEFAULT_MAX_MELD_P_AI,
) -> bool:
    """Evaluate `passes_graduation_gate` against a loaded snapshot dictionary."""
    raw_meld = snapshot.get("meld_p_ai")
    meld_p_ai = float(raw_meld) if isinstance(raw_meld, (int, float)) else None
    return passes_graduation_gate(
        completed=bool(snapshot.get("completed", True)),
        solved=bool(snapshot.get("solved", False)),
        repetition_loops=int(snapshot.get("repetition_loops", 0)),
        stalls=int(snapshot.get("stalls", 0)),
        meld_p_ai=meld_p_ai,
        max_meld_p_ai=max_meld_p_ai,
    )


def _is_hidden_path(path: str, excluded: frozenset[str]) -> bool:
    norm = norm_path_safe(path)
    if norm in excluded:
        return True
    if norm.split("/", 1)[0] == "held":
        return True
    return LOCAL_DEV in Path(norm).parts


def _truncate_line(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]
    return text[: limit - 3].rstrip() + "..."


def _sanitize_text(text: str, excluded: frozenset[str]) -> str:
    collapsed = _WS_RE.sub(" ", text).strip()
    if not excluded or not collapsed:
        return collapsed
    for path in sorted(excluded, key=len, reverse=True):
        if path and path in collapsed:
            collapsed = collapsed.replace(path, "[redacted]")
    return collapsed


def _subject_file_actions(episode: Episode, excluded: frozenset[str]) -> list[tuple[str, str]]:
    """Return sorted (action, path) pairs for net subject file changes, excluding hidden paths."""
    first_before: dict[str, str | None] = {}
    last_after: dict[str, str | None] = {}
    for event in episode.events:
        if event.kind != "file_write" or episode.actors.get(event.actor) != SUBJECT:
            continue
        path = event.data["path"]
        if _is_hidden_path(path, excluded):
            continue
        first_before.setdefault(path, event.data["before"])
        last_after[path] = event.data["after"]
    actions: list[tuple[str, str]] = []
    for path in sorted(last_after):
        before = first_before[path]
        after = last_after[path]
        if before == after:
            continue
        if after is None:
            actions.append(("deleted", path))
        elif before is None:
            actions.append(("created", path))
        else:
            actions.append(("updated", path))
    return actions


def _dialogue_lines(episode: Episode, excluded: frozenset[str], per_turn_cap: int) -> list[str]:
    """Extract compact visible dialogue lines from `say` events."""
    subject_actors = {actor for actor, cast in episode.actors.items() if cast == SUBJECT}
    lines: list[str] = []
    for event in episode.events:
        if event.kind != "say":
            continue
        # Only lines a subject heard in full; redacted or existence-only lines stay out of the digest.
        if not any((event.visible_to.get(actor) or event.visible_to.get("*")) == "full" for actor in subject_actors):
            continue
        raw_text = str(event.data.get("text") or "")
        cleaned = _sanitize_text(raw_text, excluded)
        if not cleaned:
            continue
        prefix = f"- {event.actor}: "
        body_budget = max(24, per_turn_cap - len(prefix))
        lines.append(prefix + _truncate_line(cleaned, body_budget))
    return lines


def _fit_dialogue(lines: list[str], budget: int) -> str:
    header = "Prior dialogue:\n"
    if not lines or budget <= len(header) + 12:
        return ""
    body_budget = budget - len(header)
    full = "\n".join(lines)
    if len(full) <= body_budget:
        return header + full

    # Keep the opening line and as many recent lines as fit.
    first = _truncate_line(lines[0], min(len(lines[0]), max(24, body_budget // 2)))
    if len(lines) == 1:
        return header + _truncate_line(first, body_budget)

    marker = "- ..."
    tail: list[str] = []
    used = len(first) + 1 + len(marker)
    for line in reversed(lines[1:]):
        cost = 1 + len(line)
        if used + cost <= body_budget:
            tail.append(line)
            used += cost
        else:
            break
    tail.reverse()
    if not tail:
        selected = [first]
    elif len(tail) < len(lines) - 1:
        selected = [first, marker, *tail]
    else:
        selected = [first, *tail]
    return header + _truncate_line("\n".join(selected), body_budget)


def _fit_file_actions(actions: list[tuple[str, str]], budget: int) -> str:
    header = "Files changed:\n"
    if not actions or budget <= len(header) + 8:
        return ""
    body_budget = budget - len(header)
    lines = [f"- {verb}: {path}" for verb, path in actions]
    full = "\n".join(lines)
    if len(full) <= body_budget:
        return header + full
    kept: list[str] = []
    used = 0
    for idx, line in enumerate(lines):
        remaining_count = len(lines) - idx
        suffix = f"\n- ... (+{remaining_count} more)"
        cost = (1 if kept else 0) + len(line)
        if used + cost + (len(suffix) if idx < len(lines) - 1 else 0) <= body_budget:
            kept.append(line)
            used += cost
        else:
            if kept and used + len(suffix) <= body_budget:
                kept.append(f"- ... (+{remaining_count} more)")
            break
    if not kept:
        return header + _truncate_line(lines[0], body_budget)
    return header + "\n".join(kept)


def build_prior_conversation(
    episode: Episode,
    *,
    excluded_paths: frozenset[str] = frozenset(),
    max_chars: int = DEFAULT_MAX_PRIOR_CHARS,
) -> str:
    """Build a bounded plain-text digest of dialogue turns and changed files without leaking excluded paths."""
    if max_chars <= 0:
        return ""
    norm_excluded = frozenset(norm_path_safe(p) for p in excluded_paths if p)
    per_turn_cap = min(320, max(80, max_chars // 4))
    dialogue = _dialogue_lines(episode, norm_excluded, per_turn_cap)
    actions = _subject_file_actions(episode, norm_excluded)

    if not dialogue and not actions:
        return ""

    if dialogue and actions:
        files_budget = min(max_chars // 3, max(120, len("Files changed:\n") + sum(len(p) + 14 for _, p in actions)))
        files_block = _fit_file_actions(actions, files_budget)
        sep = "\n\n" if files_block else ""
        dialogue_budget = max_chars - len(files_block) - len(sep)
        dialogue_block = _fit_dialogue(dialogue, dialogue_budget)
        parts = [part for part in (dialogue_block, files_block) if part]
        digest = "\n\n".join(parts)
    elif dialogue:
        digest = _fit_dialogue(dialogue, max_chars)
    else:
        digest = _fit_file_actions(actions, max_chars)

    return _truncate_line(digest, max_chars)


def snapshot_from_episode(
    episode: Episode,
    *,
    world: str = "",
    task_id: str = "",
    reward: float,
    solved: bool,
    completed: bool = True,
    stalls: int = 0,
    repetition_loops: int = 0,
    meld_p_ai: float | None = None,
    max_prior_chars: int = DEFAULT_MAX_PRIOR_CHARS,
) -> dict[str, Any]:
    """Extract a clean, JSON-serializable Stage-2 snapshot from a finished episode."""
    raw_task = episode.state.get("task")
    task: Mapping[str, Any] = raw_task if isinstance(raw_task, Mapping) else {}
    raw_payload = task.get("payload")
    payload: Mapping[str, Any] = raw_payload if isinstance(raw_payload, Mapping) else {}
    raw_acl = episode.state.get("file_acl")
    acl: Mapping[str, Any] = raw_acl if isinstance(raw_acl, Mapping) else {}

    reject_private(episode.split, set(episode.files.keys()) | set(acl.keys()))

    # Secret and must_not_read files stay out of the snapshot, like held/ and local_dev paths.
    excluded = author_excluded_paths(payload)
    files = {path: text for path, text in episode.files.items() if not _is_hidden_path(path, excluded)}
    file_revs = {path: int(rev) for path, rev in episode.file_revs.items() if not _is_hidden_path(path, excluded)}
    file_acl = {path: list(readers) for path, readers in acl.items() if not _is_hidden_path(path, excluded)}
    changed_files = sorted(path for path in subject_writes(episode) if not _is_hidden_path(path, excluded))
    prior_conversation = build_prior_conversation(
        episode,
        excluded_paths=excluded,
        max_chars=max_prior_chars,
    )

    return {
        "schema_version": 1,
        "world": world or str(episode.meta.get("world") or ""),
        "task_id": task_id or episode.ep_id,
        "source_task_id": str(task.get("task_id") or episode.task_id),
        "source_kind": str(task.get("kind") or episode.meta.get("task_kind") or ""),
        "split": episode.split,
        "initial_state": str(episode.meta.get("initial_state") or "project"),
        "origin": str(episode.meta.get("origin") or "generated"),
        "completed": bool(completed),
        "reward": float(reward),
        "solved": bool(solved),
        "stalls": int(stalls),
        "repetition_loops": int(repetition_loops),
        "meld_p_ai": float(meld_p_ai) if meld_p_ai is not None else None,
        "changed_files": changed_files,
        "files": files,
        "file_revs": file_revs,
        "file_acl": file_acl,
        "prior_conversation": prior_conversation,
    }


def _safe_filename_stem(task_id: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", task_id).strip("._")
    return cleaned[:96] or "snapshot"


def write_snapshot(snapshot: Mapping[str, Any], snapshot_dir: str | Path) -> Path:
    """Atomically write a snapshot JSON file to `<snapshot_dir>/<task_id>_<hash>.json`."""
    target_dir = Path(snapshot_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(snapshot, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    payload_bytes = serialized.encode("utf-8")
    digest = hashlib.sha256(payload_bytes).hexdigest()[:12]
    stem = _safe_filename_stem(str(snapshot.get("task_id") or snapshot.get("situation_id") or "snapshot"))
    target = target_dir / f"{stem}_{digest}.json"

    fd, tmp_name = tempfile.mkstemp(prefix=f".{stem}_", suffix=".tmp", dir=target_dir)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def load_snapshot(path: str | Path) -> dict[str, Any]:
    """Load and minimally validate a snapshot JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    required = ("split", "files", "file_revs", "file_acl")
    missing = [key for key in required if key not in data]
    if "task_id" not in data and "situation_id" not in data:
        missing.insert(0, "task_id")
    if missing:
        raise ValueError(f"{path}: snapshot missing required fields: {', '.join(missing)}")
    if "task_id" not in data and "situation_id" in data:
        data["task_id"] = data["situation_id"]
    return data
