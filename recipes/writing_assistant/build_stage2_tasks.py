"""Build Halo-ready Stage-2 continuation JSONL tasks from harvested Stage-1 snapshots."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from writing_assistant.episode.store import Task

from halo.inference.openai_client import build_openai_client, chat_completion
from recipes.writing_assistant.dataset import (
    CONTEXT_FIELDS,
    JSON_FIELDS,
    reject_private,
    workspace_only,
)
from recipes.writing_assistant.env import WritingAssistantEnv
from recipes.writing_assistant.episode_helpers import norm_path_safe
from recipes.writing_assistant.stage2_snapshots import (
    DEFAULT_MAX_MELD_P_AI,
    load_snapshot,
    snapshot_passes_gate,
)

logger = logging.getLogger(__name__)

STAGE2_KINDS = ("advance_scene", "repair_story", "build_world")
DEFAULT_WRITER_BRIEF = (
    "You are a co-writer working in this story's workspace. "
    "Read the files you need, make the requested updates, and reply concisely."
)
DEFAULT_LLM_BASE_URL = "https://api.tokenfactory.nebius.com/v1"
DEFAULT_LLM_MODEL = "zai-org/GLM-5.3-Flash"
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def _visible_files(snapshot: Mapping[str, Any]) -> dict[str, str]:
    """Return non-empty workspace files that are not restricted in file_acl."""
    files = workspace_only(dict(snapshot.get("files") or {}))
    acl = workspace_only(dict(snapshot.get("file_acl") or {}))
    restricted = {norm_path_safe(path) for path in acl}
    result: dict[str, str] = {}
    for path, text in files.items():
        if not isinstance(text, str) or not text.strip():
            continue
        norm = norm_path_safe(path)
        if norm in restricted or any(norm.startswith(r) for r in restricted if r.endswith("/")):
            continue
        result[path] = text
    return result


def _is_kb_path(path: str) -> bool:
    norm = norm_path_safe(path)
    return norm.startswith("kb/")


def _is_manuscript_path(path: str) -> bool:
    norm = norm_path_safe(path)
    if norm.startswith(("manuscript/", "chapters/", "scenes/")):
        return True
    stem = Path(norm).stem.lower()
    return not _is_kb_path(norm) and (stem.startswith(("chapter", "scene")) or stem.endswith(("scene", "chapter")))


def _choose_template_kind(
    snapshot: Mapping[str, Any],
    manuscript_files: list[str],
    kb_files: list[str],
    requested_kind: str,
) -> str:
    if requested_kind != "auto":
        if requested_kind not in STAGE2_KINDS:
            raise ValueError(f"Unsupported Stage-2 kind {requested_kind!r}; choose from {STAGE2_KINDS}")
        return requested_kind
    source_kind = str(snapshot.get("source_kind") or "")
    if manuscript_files and kb_files and source_kind == "advance_scene":
        return "repair_story"
    if manuscript_files:
        return "advance_scene"
    if kb_files:
        return "build_world"
    return "advance_scene"


def build_template_proposal(
    snapshot: Mapping[str, Any],
    *,
    kind: str = "auto",
) -> dict[str, Any]:
    """Deterministically build a grounded Stage-2 follow-up proposal from evolved workspace files."""
    visible = _visible_files(snapshot)
    all_paths = sorted(visible)
    changed = [p for p in (snapshot.get("changed_files") or ()) if p in visible]

    manuscript_files = sorted(p for p in all_paths if _is_manuscript_path(p))
    if not manuscript_files:
        manuscript_files = sorted(p for p in changed if not _is_kb_path(p))
    kb_files = sorted(p for p in all_paths if _is_kb_path(p))

    chosen_kind = _choose_template_kind(snapshot, manuscript_files, kb_files, kind)
    changed_manuscript = [p for p in changed if p in manuscript_files]
    changed_kb = [p for p in changed if p in kb_files]

    if chosen_kind == "advance_scene":
        anchor = (
            changed_manuscript[-1]
            if changed_manuscript
            else (manuscript_files[-1] if manuscript_files else (all_paths[0] if all_paths else ""))
        )
        if anchor:
            request = (
                f"Continue the story from {anchor}. Draft the next scene while keeping "
                "established facts, character voices, and continuity aligned with the workspace."
            )
            agenda = [
                f"Continue directly from the events in {anchor} with a concrete next scene.",
                "Keep character details and world facts consistent with the existing notes.",
                "Advance the immediate tension rather than summarizing what happens next.",
            ]
        else:
            request = "Draft the next scene of the story in the workspace, keeping continuity with existing notes."
            agenda = [
                "Draft a concrete next scene in the workspace.",
                "Maintain consistency with established world and character details.",
            ]
        return {
            "kind": chosen_kind,
            "request": request,
            "author_agenda": agenda,
            "deterministic_checks": {},
        }

    if chosen_kind == "repair_story":
        anchor_scene = (
            changed_manuscript[-1]
            if changed_manuscript
            else (manuscript_files[-1] if manuscript_files else (all_paths[0] if all_paths else ""))
        )
        anchor_kb = changed_kb[0] if changed_kb else (kb_files[0] if kb_files else "")
        if anchor_scene and anchor_kb:
            request = (
                f"Check continuity between {anchor_scene} and {anchor_kb}, and revise where needed "
                "so the manuscript and notes agree on established details."
            )
            agenda = [
                f"Reconcile any continuity or factual drift between {anchor_scene} and {anchor_kb}.",
                "Preserve the scene's voice and momentum while fixing inconsistencies.",
            ]
        elif anchor_scene:
            request = (
                f"Review {anchor_scene} alongside the rest of the workspace and tighten any "
                "continuity or pacing issues you find."
            )
            agenda = [
                f"Tighten continuity and pacing in {anchor_scene}.",
                "Keep established facts intact across the workspace.",
            ]
        else:
            request = "Review the workspace files and reconcile any continuity inconsistencies."
            agenda = ["Reconcile continuity across the workspace files."]
        return {
            "kind": chosen_kind,
            "request": request,
            "author_agenda": agenda,
            "deterministic_checks": {},
        }

    # build_world
    anchor_kb = changed_kb[0] if changed_kb else (kb_files[0] if kb_files else (all_paths[0] if all_paths else ""))
    if anchor_kb:
        request = (
            f"Expand the world notes starting from {anchor_kb} and draft an opening scene grounded in those details."
        )
        agenda = [
            f"Expand the world, cast, and timeline notes building on {anchor_kb}.",
            "Draft a grounded opening scene that uses the established details.",
        ]
    else:
        request = "Build out the world, cast, and timeline notes and draft an opening scene."
        agenda = [
            "Create concrete world, cast, and timeline notes.",
            "Draft a grounded opening scene.",
        ]
    return {
        "kind": "build_world",
        "request": request,
        "author_agenda": agenda,
        "deterministic_checks": {},
    }


def _build_llm_messages(
    snapshot: Mapping[str, Any],
    *,
    kind: str = "auto",
    max_workspace_chars: int = 16_000,
) -> list[dict[str, str]]:
    visible = _visible_files(snapshot)
    changed = [p for p in (snapshot.get("changed_files") or ()) if p in visible]
    ordered = [*changed, *(p for p in sorted(visible) if p not in changed)]
    chunks: list[str] = []
    used = 0
    for path in ordered:
        text = visible[path]
        excerpt = text if len(text) <= 2400 else text[:2400] + "\n...[truncated]"
        block = f"### {path}\n{excerpt}"
        if used + len(block) > max_workspace_chars:
            break
        chunks.append(block)
        used += len(block)

    kind_hint = f"Use kind {kind!r}." if kind in STAGE2_KINDS else f"Choose kind from {list(STAGE2_KINDS)}."
    system = (
        "You design grounded follow-up writing tasks for an evolved fiction workspace. "
        "Return only a single valid JSON object with keys: "
        '"kind", "request", "author_agenda" (2-3 concrete goals), and optional '
        '"deterministic_checks" (object with optional "must_contain" list of short strings '
        'and "must_leave_unchanged" list of existing file paths). '
        "Keep the request plain, specific to the workspace files, and in the voice of a human author."
    )
    user_parts = [
        f"World: {snapshot.get('world') or 'unknown'}",
        f"Previous task kind: {snapshot.get('source_kind') or 'unknown'}",
        f"Recently changed files: {', '.join(changed) if changed else '(none)'}",
        kind_hint,
    ]
    prior = str(snapshot.get("prior_conversation") or "").strip()
    if prior:
        user_parts.append(f"Prior session summary:\n{prior[:1200]}")
    if chunks:
        user_parts.append("Evolved workspace files:\n\n" + "\n\n".join(chunks))
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def parse_llm_proposal(
    raw_text: str,
    *,
    valid_paths: set[str],
    allowed_kinds: Sequence[str] = STAGE2_KINDS,
) -> dict[str, Any]:
    """Parse and strictly validate a JSON Stage-2 task proposal from an LLM."""
    text = raw_text.strip()
    match = _FENCE_RE.match(text)
    if match:
        text = match.group(1).strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("LLM proposal must be a JSON object")

    kind = parsed.get("kind")
    if not isinstance(kind, str) or kind not in allowed_kinds:
        raise ValueError(f"Invalid proposal kind {kind!r}; expected one of {tuple(allowed_kinds)}")

    request = parsed.get("request")
    if not isinstance(request, str) or not request.strip():
        raise ValueError("Proposal 'request' must be a non-empty string")

    raw_agenda = parsed.get("author_agenda")
    if not isinstance(raw_agenda, list):
        raise ValueError("Proposal 'author_agenda' must be a list of strings")
    agenda = [item.strip() for item in raw_agenda if isinstance(item, str) and item.strip()][:4]
    if not agenda:
        raise ValueError("Proposal 'author_agenda' must contain at least one non-empty goal")

    checks: dict[str, list[str]] = {}
    raw_checks = parsed.get("deterministic_checks")
    if raw_checks is not None:
        if not isinstance(raw_checks, dict):
            raise ValueError("Proposal 'deterministic_checks' must be a JSON object")
        must_contain = raw_checks.get("must_contain")
        if must_contain is not None:
            if not isinstance(must_contain, list):
                raise ValueError("'must_contain' must be a list of strings")
            cleaned_contain = [item.strip() for item in must_contain if isinstance(item, str) and item.strip()]
            if cleaned_contain:
                checks["must_contain"] = cleaned_contain
        must_leave = raw_checks.get("must_leave_unchanged")
        if must_leave is not None:
            if not isinstance(must_leave, list):
                raise ValueError("'must_leave_unchanged' must be a list of strings")
            norm_valid = {norm_path_safe(p) for p in valid_paths}
            cleaned_leave = [
                norm_path_safe(item)
                for item in must_leave
                if isinstance(item, str) and item.strip() and norm_path_safe(item) in norm_valid
            ]
            if cleaned_leave:
                checks["must_leave_unchanged"] = list(dict.fromkeys(cleaned_leave))

    return {
        "kind": kind,
        "request": request.strip(),
        "author_agenda": agenda,
        "deterministic_checks": checks,
    }


async def propose_with_llm(
    snapshot: Mapping[str, Any],
    *,
    client: Any,
    model: str,
    reasoning_effort: str = "low",
    temperature: float = 0.4,
    timeout: float = 90.0,
    kind: str = "auto",
) -> dict[str, Any]:
    """Ask an OpenAI-compatible LLM for a grounded Stage-2 task proposal and validate its JSON."""
    messages = _build_llm_messages(snapshot, kind=kind)
    request_kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 4096,
        "timeout": timeout,
    }
    if reasoning_effort:
        request_kwargs["reasoning_effort"] = reasoning_effort
    completion = await chat_completion(client, **request_kwargs)
    content = (completion.choices[0].message.content or "").strip()
    allowed_kinds = (kind,) if kind in STAGE2_KINDS else STAGE2_KINDS
    visible_paths = set(_visible_files(snapshot).keys())
    return parse_llm_proposal(content, valid_paths=visible_paths, allowed_kinds=allowed_kinds)


def build_stage2_row(
    snapshot: Mapping[str, Any],
    proposal: Mapping[str, Any],
    *,
    include_prior_context: bool = False,
    max_turns: int = 12,
    writer_brief: str = DEFAULT_WRITER_BRIEF,
) -> dict[str, Any]:
    """Assemble one Halo-ready JSONL row from a snapshot and a Stage-2 proposal."""
    split = str(snapshot["split"])
    raw_files = dict(snapshot.get("files") or {})
    raw_revs = dict(snapshot.get("file_revs") or {})
    raw_acl = dict(snapshot.get("file_acl") or {})
    reject_private(split, set(raw_files.keys()) | set(raw_acl.keys()))

    files = workspace_only(raw_files)
    file_revs = workspace_only({path: int(rev) for path, rev in raw_revs.items()})
    file_acl = workspace_only({path: list(readers) for path, readers in raw_acl.items()})

    kind = str(proposal["kind"])
    request = str(proposal["request"]).strip()
    if not request:
        raise ValueError("Stage-2 proposal request cannot be empty")

    source_id = str(snapshot.get("task_id") or snapshot["situation_id"])
    source_task_id = str(snapshot.get("source_task_id") or source_id)
    sig_input = json.dumps(
        {
            "source_task_id": source_id,
            "kind": kind,
            "request": request,
            "files": sorted(files.keys()),
        },
        sort_keys=True,
    ).encode("utf-8")
    short_hash = hashlib.sha256(sig_input).hexdigest()[:8]
    stage2_task_id = f"{source_id}__s2_{kind}_{short_hash}"

    payload: dict[str, Any] = {
        "request": request,
        "opening": "author",
        "max_turns": int(max_turns),
        "actors": {
            "author": {"cast": "scripted"},
            "writer": {"cast": "subject", "brief": writer_brief},
        },
        "stage2": {
            "source_task_id": source_task_id,
            "source_kind": str(snapshot.get("source_kind") or ""),
        },
    }
    agenda = proposal.get("author_agenda")
    if isinstance(agenda, list) and agenda:
        payload["author_agenda"] = [str(item) for item in agenda if str(item).strip()]
    det_checks = proposal.get("deterministic_checks")
    if isinstance(det_checks, Mapping) and det_checks:
        payload["deterministic_checks"] = dict(det_checks)
    if include_prior_context:
        prior = str(snapshot.get("prior_conversation") or "").strip()
        if prior:
            payload["prior_context"] = prior

    task = Task(
        task_id=stage2_task_id,
        suite="situations",
        kind=kind,
        split=split,
        payload=payload,
    )
    row: dict[str, Any] = {
        "prompt": request,
        "task": asdict(task),
        "files": files,
        "file_revs": file_revs,
        "file_acl": file_acl,
        "kind": kind,
        "world": str(snapshot.get("world") or ""),
        "task_id": stage2_task_id,
        "split": split,
        "initial_state": str(snapshot.get("initial_state") or "project"),
        "origin": str(snapshot.get("origin") or "generated"),
    }
    for key in JSON_FIELDS:
        row[key] = json.dumps(row[key], ensure_ascii=False)
    return row


async def _validate_rows_async(rows: Sequence[Mapping[str, Any]], require_train_split: bool) -> None:
    env = WritingAssistantEnv(require_train_split=require_train_split)
    try:
        for idx, row in enumerate(rows):
            ctx = {key: row[key] for key in CONTEXT_FIELDS if key in row}
            trajectory = await env._reset_single_async(row["prompt"], ctx)
            obs = env.observation_view(trajectory.messages)
            if not obs:
                raise ValueError(
                    f"Row {idx} ({row.get('task_id') or row.get('situation_id')}): empty opening observation"
                )
            task_payload = json.loads(row["task"]).get("payload", {})
            prior = task_payload.get("prior_context")
            if isinstance(prior, str) and prior.strip() and prior.strip() not in obs[-1].content:
                raise ValueError(
                    f"Row {idx} ({row.get('task_id') or row.get('situation_id')}): prior_context missing from opening delivery"
                )
    finally:
        env.close()


def validate_stage2_rows(rows: Sequence[Mapping[str, Any]], *, require_train_split: bool = False) -> None:
    """Validate every emitted Stage-2 row by resetting it through WritingAssistantEnv._reset_single_async."""
    asyncio.run(_validate_rows_async(rows, require_train_split))


def _write_jsonl_atomic(rows: Sequence[Mapping[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        pending = Path(scratch) / output.name
        with pending.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        pending.replace(output)


async def _build_rows_async(
    snapshots: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    kind: str,
    include_prior_context: bool,
    max_turns: int,
    base_url: str,
    model: str,
    api_key_env: str,
    reasoning_effort: str,
    temperature: float,
    timeout: float,
    on_llm_error: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    client = None
    if mode == "llm":
        api_key = os.environ.get(api_key_env) if api_key_env else None
        client = build_openai_client(base_url, api_key)
    try:
        for snap in snapshots:
            if mode == "template":
                proposal = build_template_proposal(snap, kind=kind)
            else:
                try:
                    proposal = await propose_with_llm(
                        snap,
                        client=client,
                        model=model,
                        reasoning_effort=reasoning_effort,
                        temperature=temperature,
                        timeout=timeout,
                        kind=kind,
                    )
                except Exception as exc:
                    logger.warning(
                        "LLM proposal failed for %s (%s); action=%s",
                        snap.get("task_id") or snap.get("situation_id"),
                        exc,
                        on_llm_error,
                    )
                    if on_llm_error == "fallback":
                        proposal = build_template_proposal(snap, kind=kind)
                    else:
                        continue
            rows.append(
                build_stage2_row(
                    snap,
                    proposal,
                    include_prior_context=include_prior_context,
                    max_turns=max_turns,
                )
            )
    finally:
        if client is not None:
            await client.close()
    return rows


def build_stage2_tasks(
    snapshots_dir: Path,
    output: Path,
    *,
    mode: str = "template",
    split: str = "train",
    kind: str = "auto",
    include_prior_context: bool = False,
    max_meld_p_ai: float | None = DEFAULT_MAX_MELD_P_AI,
    max_turns: int = 12,
    validate: bool = False,
    base_url: str = DEFAULT_LLM_BASE_URL,
    model: str = DEFAULT_LLM_MODEL,
    api_key_env: str = "NEBIUS_API_KEY",
    reasoning_effort: str = "low",
    temperature: float = 0.4,
    timeout: float = 90.0,
    on_llm_error: str = "skip",
) -> int:
    """Load snapshots from `snapshots_dir`, filter by split/gate, build Stage-2 rows, and write JSONL."""
    snapshots = [load_snapshot(path) for path in sorted(snapshots_dir.glob("*.json"))]
    # A world with any dev snapshot never feeds train output.
    dev_worlds = {snap.get("world") for snap in snapshots if snap["split"] == "dev"}
    eligible: list[dict[str, Any]] = []
    for snap in snapshots:
        if split != "any" and snap["split"] != split:
            continue
        if split == "train" and snap.get("world") in dev_worlds:
            continue
        if not snapshot_passes_gate(snap, max_meld_p_ai=max_meld_p_ai):
            continue
        eligible.append(snap)

    rows = asyncio.run(
        _build_rows_async(
            eligible,
            mode=mode,
            kind=kind,
            include_prior_context=include_prior_context,
            max_turns=max_turns,
            base_url=base_url,
            model=model,
            api_key_env=api_key_env,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            timeout=timeout,
            on_llm_error=on_llm_error,
        )
    )
    if validate and rows:
        validate_stage2_rows(rows, require_train_split=(split == "train"))
    _write_jsonl_atomic(rows, output)
    return len(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshots-dir", type=Path, required=True, help="Directory of harvested snapshot JSON files."
    )
    parser.add_argument("--output", type=Path, required=True, help="Output Halo-ready Stage-2 JSONL path.")
    parser.add_argument("--mode", choices=("template", "llm"), default="template")
    parser.add_argument(
        "--split",
        choices=("train", "dev", "any"),
        default="train",
        help="Split filter (default train; train also drops worlds that have dev snapshots).",
    )
    parser.add_argument("--kind", choices=("auto", *STAGE2_KINDS), default="auto")
    parser.add_argument(
        "--include-prior-context",
        action="store_true",
        help="Carry snapshot prior_conversation into task.payload['prior_context'].",
    )
    parser.add_argument(
        "--max-meld-p-ai",
        type=float,
        default=DEFAULT_MAX_MELD_P_AI,
        help="Maximum allowed meld_p_ai for the graduation gate (pass a negative value to disable).",
    )
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Dry-run every emitted row through WritingAssistantEnv._reset_single_async before writing.",
    )
    parser.add_argument("--base-url", default=os.environ.get("WA_STAGE2_BASE_URL", DEFAULT_LLM_BASE_URL))
    parser.add_argument("--model", default=os.environ.get("WA_STAGE2_MODEL", DEFAULT_LLM_MODEL))
    parser.add_argument("--api-key-env", default="NEBIUS_API_KEY")
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--on-llm-error", choices=("skip", "fallback"), default="skip")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    max_meld = None if args.max_meld_p_ai < 0 else args.max_meld_p_ai
    count = build_stage2_tasks(
        args.snapshots_dir,
        args.output,
        mode=args.mode,
        split=args.split,
        kind=args.kind,
        include_prior_context=args.include_prior_context,
        max_meld_p_ai=max_meld,
        max_turns=args.max_turns,
        validate=args.validate,
        base_url=args.base_url,
        model=args.model,
        api_key_env=args.api_key_env,
        reasoning_effort=args.reasoning_effort,
        temperature=args.temperature,
        timeout=args.timeout,
        on_llm_error=args.on_llm_error,
    )
    print(f"{count} Stage-2 tasks -> {args.output}")  # noqa: T201


if __name__ == "__main__":
    main()
