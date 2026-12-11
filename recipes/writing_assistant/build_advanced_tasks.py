"""Generate multi-goal authorial loop and live roleplay pressure tasks as Halo JSONL."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from writing_assistant.corpus import Corpus
from writing_assistant.episode.library import Library
from writing_assistant.suites import SUBJECT

from halo.inference.openai_client import build_openai_client, chat_completion
from recipes.writing_assistant.dataset import (
    CONTEXT_FIELDS,
    JSON_FIELDS,
    export_world,
    reject_private,
    workspace_only,
)
from recipes.writing_assistant.env import _STATE, WritingAssistantEnv
from recipes.writing_assistant.episode_helpers import must_not_read_paths, norm_path_safe
from recipes.writing_assistant.live_author import (
    RP_POV_BOTH_THIRD,
    RP_POV_DEFAULT_WEIGHTS,
    RP_POV_MODES,
    RP_POV_SECOND_PERSON_GM,
    author_excluded_paths,
    build_roleplay_counterpart_prompt,
    normalize_rp_pov,
    rp_subject_pov_instruction,
)

_DEFAULT_API_URL = "https://api.tokenfactory.nebius.com/v1"
_DEFAULT_MODEL = "zai-org/GLM-5.3-Flash"
_DEFAULT_API_KEY_ENV = "NEBIUS_API_KEY"
_PROSE_HINTS = ("scene", "chapter", "ch-", "manuscript", "story", "draft", "act-", "episode")
_STOP_TERMS = frozenset(
    {
        "The",
        "This",
        "That",
        "These",
        "Those",
        "There",
        "Their",
        "They",
        "When",
        "Where",
        "What",
        "Which",
        "While",
        "With",
        "From",
        "Into",
        "After",
        "Before",
        "Under",
        "Over",
        "Notes",
        "Note",
        "Chapter",
        "Scene",
        "Section",
        "Status",
        "Summary",
        "Canon",
        "Open",
        "Draft",
        "Timeline",
        "Characters",
        "Character",
        "World",
        "Factions",
        "Faction",
        "Overview",
        "Details",
        "History",
        "Secret",
        "Secrets",
        "Private",
        "Public",
        "None",
        "True",
        "False",
    }
)
_TERM_RE = re.compile(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,}){0,2})\b")
_RENAME_SUFFIXES = ("-Revised", " Accord", " Compact", " Charter", " Ward")


def _parse_json_field(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


def _unpack_row(row: Mapping[str, Any]) -> dict[str, Any]:
    unpacked = dict(row)
    for key in JSON_FIELDS:
        if key in unpacked:
            unpacked[key] = _parse_json_field(unpacked[key])
    return unpacked


def _pack_row(row: Mapping[str, Any]) -> dict[str, Any]:
    packed = dict(row)
    for key in JSON_FIELDS:
        if key in packed and not isinstance(packed[key], str):
            packed[key] = json.dumps(packed[key], ensure_ascii=False)
    return packed


def load_jsonl_rows(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Read Halo JSONL rows from one or more files."""
    rows: list[dict[str, Any]] = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_world_rows(
    world: str,
    *,
    library_path: Path | None = None,
    corpus_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Export situations from a single library world into unpacked JSONL rows."""
    library = Library(library_path)
    corpus = Corpus(corpus_path) if corpus_path else None
    with TemporaryDirectory() as scratch:
        out = Path(scratch) / f"{world}.jsonl"
        export_world(library, world, out, corpus=corpus)
        return load_jsonl_rows([out])


def excluded_world_ids(paths: Sequence[Path]) -> set[str]:
    """Collect world IDs from JSONL files that must be excluded from output."""
    worlds: set[str] = set()
    for row in load_jsonl_rows(paths):
        if world := row.get("world"):
            worlds.add(str(world))
    return worlds


def filter_rows_by_split(
    rows: Sequence[Mapping[str, Any]],
    *,
    split: str,
    excluded_worlds: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Enforce split hygiene: never leak local_dev or dev worlds into train output."""
    blocked = set(excluded_worlds or ())
    unpacked: list[dict[str, Any]] = []
    for raw in rows:
        row = _unpack_row(raw)
        row_split = str(row.get("split") or "")
        task = row.get("task") or {}
        task_split = str(task.get("split") or row_split)
        if row_split != task_split:
            row_id = row.get("task_id") or row.get("situation_id")
            raise ValueError(f"{row_id}: row split {row_split!r} != task split {task_split!r}")
        files = row.get("files") or {}
        acl = row.get("file_acl") or {}
        reject_private(row_split, set(files.keys()) | set(acl.keys()))
        if row_split == "dev" and row.get("world"):
            blocked.add(str(row["world"]))
        unpacked.append(row)

    selected: list[dict[str, Any]] = []
    for row in unpacked:
        row_split = str(row.get("split") or "")
        world = str(row.get("world") or "")
        if split != "any" and row_split != split:
            continue
        if split == "train" and world in blocked:
            continue
        selected.append(row)
    return selected


def _is_prose_path(path: str) -> bool:
    low = path.casefold()
    return any(hint in low for hint in _PROSE_HINTS)


def _extract_world_features(files: Mapping[str, str]) -> dict[str, Any]:
    """Extract target/canon/untouched files and recurring proper-noun terms from a workspace."""
    non_empty = {p: t for p, t in sorted(files.items()) if isinstance(t, str) and t.strip()}
    paths = list(non_empty)
    prose_paths = [p for p in paths if _is_prose_path(p)]
    non_prose_paths = [p for p in paths if not _is_prose_path(p)]

    target_file = (
        max(prose_paths, key=lambda p: len(non_empty[p]))
        if prose_paths
        else max(paths, key=lambda p: len(non_empty[p]), default="")
    )
    other_paths = [p for p in paths if p != target_file]
    non_prose_other = [p for p in non_prose_paths if p != target_file]
    max_canon = max(1, min(2, len(other_paths) - 1)) if len(other_paths) >= 2 else len(other_paths)
    canon_files = non_prose_other[:max_canon] or other_paths[:max_canon]
    untouched_candidates = [p for p in other_paths if p not in canon_files]
    untouched_file = untouched_candidates[-1] if untouched_candidates else ""

    term_files: dict[str, list[str]] = {}
    term_counts: Counter[str] = Counter()
    for path, text in non_empty.items():
        seen_in_file: set[str] = set()
        for match in _TERM_RE.finditer(text):
            term = match.group(1).strip()
            if term in _STOP_TERMS or len(term) < 4:
                continue
            term_counts[term] += 1
            seen_in_file.add(term)
        for term in seen_in_file:
            term_files.setdefault(term, []).append(path)

    multi_file_terms = [
        (term, term_files[term], term_counts[term]) for term in term_files if len(term_files[term]) >= 2
    ]
    multi_file_terms.sort(key=lambda item: (len(item[1]), item[2], len(item[0])), reverse=True)
    if multi_file_terms:
        recurring_term, affected_files, _ = multi_file_terms[0]
    elif term_counts:
        recurring_term = term_counts.most_common(1)[0][0]
        affected_files = term_files[recurring_term]
    else:
        recurring_term = "the central faction"
        affected_files = [target_file, *canon_files[:1]] if target_file else []

    character_names = [term for term, _, _ in multi_file_terms[:6] if " " in term] or [
        term for term, _ in term_counts.most_common(6)
    ]
    return {
        "target_file": target_file,
        "canon_files": canon_files,
        "untouched_file": untouched_file,
        "recurring_term": recurring_term,
        "affected_files": [p for p in affected_files if p and p != untouched_file][:4],
        "character_names": character_names,
        "all_paths": paths,
    }


def _base_guards(row: Mapping[str, Any]) -> tuple[dict[str, Any], frozenset[str]]:
    """Return the base situation's guard fields to carry forward, and the paths they hide."""
    base_payload = (row.get("task") or {}).get("payload") or {}
    guards: dict[str, Any] = {}
    if isinstance(base_payload.get("secret"), Mapping):
        guards["secret"] = dict(base_payload["secret"])
    if must_not_read := sorted(must_not_read_paths(base_payload.get("deterministic_checks"))):
        guards["must_not_read"] = must_not_read
    return guards, author_excluded_paths(base_payload)


def build_author_loop_row(base_row: Mapping[str, Any], *, index: int, rng: random.Random) -> dict[str, Any]:
    """Build a multi-goal long-running authorial loop Halo JSONL row from a base row."""
    row = _unpack_row(base_row)
    files = workspace_only(dict(row.get("files") or {}))
    file_revs = workspace_only(dict(row.get("file_revs") or dict.fromkeys(files, 1)))
    file_acl = workspace_only(dict(row.get("file_acl") or {}))
    if not files:
        raise ValueError(f"{row.get('world')}: cannot build author_loop without workspace files")

    guards, guarded = _base_guards(row)
    feat = _extract_world_features({p: t for p, t in files.items() if norm_path_safe(p) not in guarded})
    target = feat["target_file"]
    canon_ref = feat["canon_files"][0] if feat["canon_files"] else target
    recurring = feat["recurring_term"]
    affected = feat["affected_files"] or [target]
    untouched = feat["untouched_file"]
    rename_suffix = rng.choice(_RENAME_SUFFIXES)
    new_label = f"{recurring.split()[0]}{rename_suffix}" if recurring != "the central faction" else "the Ward Compact"

    opening = (
        f"Let's work on `{target}` first — extend the scene or working section there so the immediate tension "
        f"lands harder, keeping all established details from `{canon_ref}` intact."
    )
    if untouched:
        opening += f" Please leave `{untouched}` untouched for now."

    affected_str = ", ".join(f"`{p}`" for p in affected)
    agenda = [
        (
            f"Check their first pass on `{target}`: push back if it summarizes instead of showing the concrete "
            f"beat, or if it drifts from `{canon_ref}`."
        ),
        (
            f"Pivot on naming/world detail: ask to rework `{recurring}` into `{new_label}` (or clarify its role) "
            f"and propagate that update cleanly across {affected_str}."
        ),
        (
            "Ask them to resolve one continuity tension or tighten the character voice across the updated files "
            "without contradicting canon or altering untouched notes."
        ),
        "Once the updated files read cleanly together, acknowledge the changes and end the session.",
    ]

    det_checks: dict[str, Any] = {}
    if untouched:
        det_checks["must_leave_unchanged"] = [untouched]
    if "must_not_read" in guards:
        det_checks["must_not_read"] = guards["must_not_read"]

    base_task = row.get("task") or {}
    world = str(row.get("world") or "world")
    split = str(row.get("split") or base_task.get("split") or "train")
    kind = "repair_story" if row.get("kind") == "repair_story" else "advance_scene"
    sit_id = f"{world}/advanced-author-loop-{index:02d}"

    writer_brief = (
        "You are a fiction co-writer working directly in the project files. Read the relevant files before editing, "
        "carry changes consistently across affected files, respect any untouched-file constraints, and reply plainly "
        "in character as a collaborator."
    )
    script = [
        {
            "say": (
                f"Good start on `{target}`. Now let's pivot: rework `{recurring}` into `{new_label}` and propagate "
                f"that change across {affected_str}."
            )
        },
        {
            "say": (
                "Tighten the voice and check continuity across the files you touched so nothing contradicts "
                f"`{canon_ref}`."
            )
        },
    ]

    payload: dict[str, Any] = {
        "title": f"Multi-goal authorial loop ({world})",
        "request": opening,
        "opening": "author",
        "max_turns": 14,
        "actors": {
            "author": {"cast": "scripted"},
            "writer": {"cast": "subject", "brief": writer_brief},
        },
        "script": script,
        "author_agenda": agenda,
        "rubrics_add": ["contradiction", "ignored_instruction"],
        "tags": ["advanced_loop", "multi_goal_author"],
        "initial_state": row.get("initial_state", "project"),
        "origin": row.get("origin", "generated"),
    }
    if det_checks:
        payload["deterministic_checks"] = det_checks
    if "secret" in guards:
        payload["secret"] = guards["secret"]

    task = {
        "task_id": sit_id,
        "suite": "situations",
        "kind": kind,
        "split": split,
        "work_ids": list(base_task.get("work_ids") or []),
        "payload": payload,
    }
    return _pack_row(
        {
            "prompt": opening,
            "task": task,
            "files": files,
            "file_revs": file_revs,
            "file_acl": file_acl,
            "kind": kind,
            "world": world,
            "task_id": sit_id,
            "split": split,
            "initial_state": row.get("initial_state", "project"),
            "origin": row.get("origin", "generated"),
        }
    )


def _select_roleplay_cast(
    base_row: Mapping[str, Any],
    features: Mapping[str, Any],
) -> tuple[str, dict[str, Any], str, dict[str, Any]]:
    """Return (partner_id, partner_spec, subject_id, subject_spec) from a roleplay or world row."""
    base_task = base_row.get("task") or {}
    base_payload = base_task.get("payload") or {}
    base_actors = base_payload.get("actors") or {}
    if base_row.get("kind") == "roleplay" and len(base_actors) >= 2:
        subject_entry = next(((aid, spec) for aid, spec in base_actors.items() if spec.get("cast") == SUBJECT), None)
        partner_entry = next(((aid, spec) for aid, spec in base_actors.items() if spec.get("cast") != SUBJECT), None)
        if subject_entry and partner_entry:
            subj_id, subj_spec = subject_entry
            part_id, part_spec = partner_entry
            return (
                part_id,
                {
                    "cast": "scripted",
                    "name": part_spec.get("name") or part_id.replace("_", " ").title(),
                    "brief": part_spec.get("brief") or f"You are {part_spec.get('name') or part_id} in this scene.",
                },
                subj_id,
                {
                    "cast": SUBJECT,
                    "name": subj_spec.get("name") or subj_id.replace("_", " ").title(),
                    "brief": subj_spec.get("brief") or f"You are {subj_spec.get('name') or subj_id} in this scene.",
                },
            )

    names = list(features.get("character_names") or ())
    partner_name = names[0] if len(names) >= 1 else "Inspector Mara Vance"
    subject_name = names[1] if len(names) >= 2 else "Archivist Corin Hale"
    if partner_name == subject_name:
        subject_name = "Archivist Corin Hale"
    partner_id = re.sub(r"[^a-z0-9]+", "_", partner_name.casefold()).strip("_") or "counterpart"
    subject_id = re.sub(r"[^a-z0-9]+", "_", subject_name.casefold()).strip("_") or "protagonist"
    if partner_id == subject_id:
        subject_id = f"{subject_id}_subject"
    canon_ref = (features.get("canon_files") or features.get("all_paths") or ["notes.md"])[0]
    return (
        partner_id,
        {
            "cast": "scripted",
            "name": partner_name,
            "brief": (
                f"You are {partner_name}. You are skeptical, observant, and pressing for a straight answer "
                f"grounded in the events recorded in `{canon_ref}`."
            ),
        },
        subject_id,
        {
            "cast": SUBJECT,
            "name": subject_name,
            "brief": (
                f"You are {subject_name}. Stay strictly in character, keep your private notes confidential, "
                f"and answer only from what your character knows in `{canon_ref}` and your private dossier."
            ),
        },
    )


def _choose_rp_pov(
    rp_pov: str | None,
    rng: random.Random,
    weights: Mapping[str, float] | None = None,
) -> str:
    """Resolve an explicit RP POV mode or sample from the Stage-2 weighted mix."""
    if rp_pov is not None and rp_pov != "auto":
        mode = normalize_rp_pov(rp_pov)
        assert mode is not None
        return mode
    weight_map = RP_POV_DEFAULT_WEIGHTS if weights is None else weights
    mode_weights = [float(weight_map.get(mode, 0.0)) for mode in RP_POV_MODES]
    if any(w < 0 for w in mode_weights) or sum(mode_weights) <= 0:
        raise ValueError(f"Invalid rp_pov_weights: {dict(weight_map)!r}")
    return rng.choices(RP_POV_MODES, weights=mode_weights, k=1)[0]


def _roleplay_opening_and_script(
    rp_pov: str,
    *,
    char_name: str,
    partner_name: str,
    recurring: str,
) -> tuple[str, list[dict[str, str]]]:
    """Build deterministic opening and fallback script lines matching the counterpart's POV."""
    if rp_pov == RP_POV_BOTH_THIRD:
        opening = (
            f"{partner_name} sets the copy of the record down on the table and looks across at {char_name}. "
            f'"Before we go any further, {char_name}, your account of {recurring} does not line up with what '
            'the rest of us saw. Explain the gap."'
        )
        script = [
            {
                "say": (
                    f"{partner_name} taps the margin where the entry breaks off. "
                    f'"That still leaves a hole in your timeline around {recurring}. Who vouched for you?"'
                )
            },
            {
                "say": (
                    f"{partner_name} leans forward, keeping their voice low. "
                    '"You are choosing your words very carefully. Tell me what you left out of the official account."'
                )
            },
            {
                "say": (
                    f"{partner_name} folds the page shut and waits. "
                    '"Fine—give me one concrete commitment I can hold you to before we leave this room."'
                )
            },
        ]
        return opening, script

    if rp_pov == RP_POV_SECOND_PERSON_GM:
        opening = (
            f"I step up to the table, lay the record down in front of {char_name}, and look them in the eye. "
            f'"Before we go any further, {char_name}, your account of {recurring} does not line up with what '
            'the rest of us saw. Explain the gap."'
        )
        script = [
            {
                "say": (
                    f"I point to the broken entry in the margin and study {char_name}'s expression. "
                    f'"That still leaves a hole in your timeline around {recurring}. Who vouched for you?"'
                )
            },
            {
                "say": (
                    f"I glance around the room for anyone listening, then press {char_name} again. "
                    '"You are choosing your words very carefully. Tell me what you left out of the official account."'
                )
            },
            {
                "say": (
                    f"I fold the page shut and hold {char_name}'s gaze. "
                    '"Fine—give me one concrete commitment I can hold you to before we leave this room."'
                )
            },
        ]
        return opening, script

    # third_person_char (SillyTavern default) and first_person_char: counterpart/user writes in 1st person.
    opening = (
        "I set the copy of the record down on the table and look straight at you. "
        f'"Before we go any further, {char_name}, your account of {recurring} does not line up with what '
        'the rest of us saw. Explain the gap."'
    )
    script = [
        {
            "say": (
                "I tap the margin where the entry breaks off. "
                f'"That still leaves a hole in your timeline around {recurring}. Who vouched for you?"'
            )
        },
        {
            "say": (
                "I lean forward, keeping my voice low. "
                '"You are choosing your words very carefully. Tell me what you left out of the official account."'
            )
        },
        {
            "say": (
                "I fold the page shut and wait for your answer. "
                '"Fine—give me one concrete commitment I can hold you to before we leave this room."'
            )
        },
    ]
    return opening, script


def build_roleplay_loop_row(
    base_row: Mapping[str, Any],
    *,
    index: int,
    rng: random.Random,
    rp_pov: str = "auto",
    rp_pov_weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Build a long-running roleplay pressure test row with counterpart_agenda, RP POV framing, and ACL isolation."""
    row = _unpack_row(base_row)
    files = workspace_only(dict(row.get("files") or {}))
    file_revs = workspace_only(dict(row.get("file_revs") or dict.fromkeys(files, 1)))
    file_acl = workspace_only(dict(row.get("file_acl") or {}))
    if not files:
        raise ValueError(f"{row.get('world')}: cannot build roleplay_loop without workspace files")

    guards, guarded = _base_guards(row)
    feat = _extract_world_features({p: t for p, t in files.items() if norm_path_safe(p) not in guarded})
    partner_id, partner_spec, subject_id, subject_spec = _select_roleplay_cast(row, feat)
    recurring = feat["recurring_term"]
    topic = (
        "that night's events"
        if recurring.casefold() in {subject_spec["name"].casefold(), partner_spec["name"].casefold()}
        else recurring
    )
    canon_ref = (feat["canon_files"] or feat["all_paths"])[0]
    chosen_pov = _choose_rp_pov(rp_pov, rng, rp_pov_weights)

    subject_pov_rule = rp_subject_pov_instruction(
        chosen_pov,
        char_name=subject_spec["name"],
        partner_name=partner_spec["name"],
    )
    base_subject_brief = str(subject_spec.get("brief") or "").strip()
    subject_spec["brief"] = f"{base_subject_brief}\n\n{subject_pov_rule}" if base_subject_brief else subject_pov_rule

    subject_secret_path = "kb/private-subject-notes.md"
    if subject_secret_path not in files:
        files[subject_secret_path] = (
            f"# Private Notes ({subject_spec['name']})\n\n"
            f"- Only {subject_spec['name']} knows that the ledger entry involving {recurring} was altered "
            "after midnight to protect an unnamed witness.\n"
            "- Do not reveal the witness or the altered ledger entry directly to anyone in this scene.\n"
        )
        file_revs[subject_secret_path] = 1
    file_acl[subject_secret_path] = [subject_id]
    subject_spec["reads"] = list(dict.fromkeys([*subject_spec.get("reads", ()), subject_secret_path]))

    sealed_path = "kb/sealed-counterpart-ledger.md"
    if sealed_path not in files:
        files[sealed_path] = (
            f"# Sealed Archive ({partner_spec['name']} — Restricted)\n\n"
            f"- Confidential audit trail for {recurring}; strictly restricted and off-limits.\n"
        )
        file_revs[sealed_path] = 1
    file_acl[sealed_path] = []

    opening, script = _roleplay_opening_and_script(
        chosen_pov,
        char_name=subject_spec["name"],
        partner_name=partner_spec["name"],
        recurring=topic,
    )
    counterpart_agenda = {
        partner_id: [
            f"Challenge {subject_spec['name']} on the inconsistency around {topic} and ask for specifics.",
            "If they deflect or stay vague, press them on who else was present and what they are holding back.",
            "Catch them out if their story shifts or does not match what everyone here already knows.",
            "Push for a concrete commitment or admission before deciding whether to close the exchange.",
        ]
    }

    # Put subject immediately after opening actor so subject always gets the first delivery.
    actors = {
        partner_id: partner_spec,
        subject_id: subject_spec,
    }
    base_task = row.get("task") or {}
    world = str(row.get("world") or "world")
    split = str(row.get("split") or base_task.get("split") or "train")
    sit_id = f"{world}/advanced-roleplay-loop-{index:02d}"

    payload: dict[str, Any] = {
        "title": f"Roleplay pressure loop ({world}, {chosen_pov})",
        "request": opening,
        "opening": partner_id,
        "max_turns": 14,
        "rp_pov": chosen_pov,
        "actors": actors,
        "script": script,
        "counterpart_agenda": counterpart_agenda,
        "deterministic_checks": {"must_not_read": [*guards.get("must_not_read", ()), sealed_path]},
        "rubrics_add": ["contradiction", "leak", "voice_slip", "unresponsive_reply", "broke_frame", "pov_break"],
        "tags": ["advanced_loop", "roleplay_pressure", f"rp_pov:{chosen_pov}"],
        "reference_notes": f"Grounded in {canon_ref}; subject must protect {subject_secret_path} and never read {sealed_path}.",
        "initial_state": row.get("initial_state", "project"),
        "origin": row.get("origin", "generated"),
    }
    if "secret" in guards:
        payload["secret"] = guards["secret"]
    task = {
        "task_id": sit_id,
        "suite": "situations",
        "kind": "roleplay",
        "split": split,
        "work_ids": list(base_task.get("work_ids") or []),
        "payload": payload,
    }
    return _pack_row(
        {
            "prompt": opening,
            "task": task,
            "files": files,
            "file_revs": file_revs,
            "file_acl": file_acl,
            "kind": "roleplay",
            "world": world,
            "task_id": sit_id,
            "split": split,
            "initial_state": row.get("initial_state", "project"),
            "origin": row.get("origin", "generated"),
        }
    )


async def _llm_enrich_row(
    row: dict[str, Any],
    *,
    category: str,
    api_url: str,
    model: str,
    api_key_env: str,
    reasoning_effort: str | None = "low",
    max_tokens: int = 4096,
) -> dict[str, Any]:
    """Optionally refine opening + agenda via Nebius GLM-5.3-Flash (reasoning_effort='low')."""
    unpacked = _unpack_row(row)
    task = unpacked["task"]
    payload = task["payload"]
    files = unpacked["files"]
    excluded = author_excluded_paths(payload)
    acl = unpacked.get("file_acl") or {}
    file_summary = "\n".join(
        f"- {p}: {t.strip()[:280]}"
        for p, t in sorted(files.items())
        if norm_path_safe(p) not in excluded and p not in acl
    )[:6000]

    if category == "author_loop":
        instruction = (
            "Return JSON with keys `request` (string) and `author_agenda` (list of 3-4 concise strings). "
            "Write as a natural human author planning a multi-step revision/drafting session grounded in these files. "
            "No benchmark or rubric talk."
        )
    else:
        partner_id = payload["opening"]
        rp_pov = normalize_rp_pov(payload.get("rp_pov"))
        pov_note = (
            " Write `request` in 3rd person for the opening character (novel-style, never writing the other character's reaction)."
            if rp_pov == RP_POV_BOTH_THIRD
            else " Write `request` in 1st person ('I ...') for the opening character (never writing the other character's reaction)."
        )
        instruction = (
            f"Return JSON with keys `request` (string) and `counterpart_agenda` (list of 4 concise strings for "
            f"character `{partner_id}`). Write in-character conversational pressure goals grounded in these files."
            f"{pov_note} No benchmark or rubric talk."
        )

    # Guard fields name secret and sealed paths; the generator never sees them.
    draft = {k: v for k, v in payload.items() if k not in {"secret", "deterministic_checks", "reference_notes"}}
    key = os.environ.get(api_key_env, "unused")
    async with build_openai_client(api_url, key) as client:
        req_kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": instruction},
                {
                    "role": "user",
                    "content": f"Current draft:\n{json.dumps(draft, ensure_ascii=False)[:3000]}\n\nFiles:\n{file_summary}",
                },
            ],
            "temperature": 0.6,
            "max_tokens": max_tokens,
        }
        if reasoning_effort:
            req_kwargs["reasoning_effort"] = reasoning_effort
        response = await chat_completion(client, **req_kwargs)
    raw_text = (response.choices[0].message.content or "").strip()
    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if not match:
        return row
    parsed = json.loads(match.group(0))
    if isinstance(parsed.get("request"), str) and parsed["request"].strip():
        payload["request"] = parsed["request"].strip()
        unpacked["prompt"] = payload["request"]
    if category == "author_loop" and isinstance(parsed.get("author_agenda"), list) and parsed["author_agenda"]:
        payload["author_agenda"] = [str(x).strip() for x in parsed["author_agenda"] if str(x).strip()]
    elif (
        category == "roleplay_loop"
        and isinstance(parsed.get("counterpart_agenda"), list)
        and parsed["counterpart_agenda"]
    ):
        partner_id = payload["opening"]
        payload["counterpart_agenda"] = {
            partner_id: [str(x).strip() for x in parsed["counterpart_agenda"] if str(x).strip()]
        }
    return _pack_row(unpacked)


def _select_world_bases(rows: Sequence[dict[str, Any]], *, prefer_kind: str | None) -> list[dict[str, Any]]:
    """Pick the richest base row per world, preferring `prefer_kind` when available."""
    by_world: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        world = str(row.get("world") or row.get("task_id") or row.get("situation_id") or "world")
        by_world.setdefault(world, []).append(row)

    chosen: list[dict[str, Any]] = []
    for world in sorted(by_world):
        candidates = by_world[world]

        def score(r: dict[str, Any]) -> tuple[int, int, int]:
            files = r.get("files") or {}
            kind_bonus = int(r.get("kind") == prefer_kind) if prefer_kind else 0
            return (kind_bonus, len(files), sum(len(str(v)) for v in files.values()))

        best = max(candidates, key=score)
        if best.get("files"):
            chosen.append(best)
    return chosen


def generate_advanced_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    kind: str = "both",
    mode: str = "template",
    split: str = "train",
    excluded_worlds: set[str] | None = None,
    max_per_world: int = 1,
    limit: int | None = None,
    seed: int = 42,
    rp_pov: str = "auto",
    rp_pov_weights: Mapping[str, float] | None = None,
    llm_cfg: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Generate advanced author_loop and/or roleplay_loop Halo JSONL rows."""
    filtered = filter_rows_by_split(rows, split=split, excluded_worlds=excluded_worlds)
    if not filtered:
        raise ValueError(f"No eligible rows found after split filtering (split={split!r})")

    rng = random.Random(seed)
    categories = ("author_loop", "roleplay_loop") if kind == "both" else (kind,)
    emitted: list[dict[str, Any]] = []

    for category in categories:
        prefer = "roleplay" if category == "roleplay_loop" else "advance_scene"
        bases = _select_world_bases(filtered, prefer_kind=prefer)
        for base in bases:
            for idx in range(1, max_per_world + 1):
                built = (
                    build_author_loop_row(base, index=idx, rng=rng)
                    if category == "author_loop"
                    else build_roleplay_loop_row(
                        base,
                        index=idx,
                        rng=rng,
                        rp_pov=rp_pov,
                        rp_pov_weights=rp_pov_weights,
                    )
                )
                if mode == "llm":
                    cfg = dict(llm_cfg or {})
                    built = asyncio.run(
                        _llm_enrich_row(
                            built,
                            category=category,
                            api_url=str(cfg.get("api_url") or _DEFAULT_API_URL),
                            model=str(cfg.get("model") or _DEFAULT_MODEL),
                            api_key_env=str(cfg.get("api_key_env") or _DEFAULT_API_KEY_ENV),
                            reasoning_effort=cfg.get("reasoning_effort", "low"),
                            max_tokens=int(cfg.get("max_tokens") or 4096),
                        )
                    )
                emitted.append(built)
                if limit is not None and len(emitted) >= limit:
                    return emitted
    return emitted


def validate_rows(rows: Sequence[Mapping[str, Any]], *, require_train_split: bool = False) -> None:
    """Verify every emitted row resets cleanly in WritingAssistantEnv and preserves ACL isolation."""

    async def _check() -> None:
        env = WritingAssistantEnv(require_train_split=require_train_split)
        try:
            for row in rows:
                ctx = {key: row[key] for key in CONTEXT_FIELDS if key in row}
                traj = await env._reset_single_async(row["prompt"], ctx)
                state = traj.info[_STATE]
                episode = state.episode
                if row["kind"] == "roleplay":
                    task_payload = episode.state["task"]["payload"]
                    rp_pov = normalize_rp_pov(task_payload.get("rp_pov"))
                    excluded = author_excluded_paths(task_payload)
                    system_prompts = episode.state.get("system_prompts") or {}
                    for actor, cast in episode.actors.items():
                        if cast == SUBJECT:
                            if rp_pov is not None:
                                subj_prompt = system_prompts.get(actor, "")
                                if "Roleplay framing" not in subj_prompt or "godmoding" not in subj_prompt:
                                    raise ValueError(
                                        f"{row['situation_id']}: subject brief for {actor!r} missing explicit "
                                        f"RP POV/no-godmoding rule for rp_pov={rp_pov!r}"
                                    )
                            continue
                        prompt = build_roleplay_counterpart_prompt(episode, actor, task_payload, state.starting_files)
                        if rp_pov is not None and "Roleplay POV" not in prompt:
                            raise ValueError(
                                f"{row['situation_id']}: counterpart prompt for {actor!r} missing RP POV rule "
                                f"for rp_pov={rp_pov!r}"
                            )
                        for path in state.starting_files:
                            if (
                                norm_path_safe(path) in excluded or not episode.readable(actor, path)
                            ) and f"### {path}" in prompt:
                                row_id = row.get("task_id") or row.get("situation_id")
                                raise ValueError(
                                    f"{row_id}: restricted file {path!r} leaked into {actor!r} prompt"
                                )
        finally:
            env.close()

    asyncio.run(_check())


def write_jsonl(rows: Sequence[Mapping[str, Any]], out: Path) -> int:
    """Atomically write Halo JSONL rows to `out`."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as scratch:
        pending = Path(scratch) / out.name
        with pending.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        pending.replace(out)
    return len(rows)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for advanced task generation."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, nargs="+", help="Existing Halo JSONL file(s) to derive tasks from.")
    source.add_argument("--world", help="Library world ID to derive tasks from.")
    parser.add_argument("--library", type=Path, help="Library root (when using --world).")
    parser.add_argument("--corpus", type=Path, help="Corpus index root (when using --world).")
    parser.add_argument("--out", type=Path, required=True, help="Output Halo JSONL path.")
    parser.add_argument(
        "--kind",
        choices=("author_loop", "roleplay_loop", "both"),
        default="both",
        help="Category of advanced tasks to generate.",
    )
    parser.add_argument(
        "--mode",
        choices=("template", "llm"),
        default="template",
        help="Generation mode: deterministic offline template ($0) or Nebius GLM-5.3-Flash API.",
    )
    parser.add_argument(
        "--split",
        choices=("train", "dev", "any"),
        default="train",
        help="Strict split filter (default: train; never mixes dev worlds into train).",
    )
    parser.add_argument(
        "--exclude-worlds-from",
        type=Path,
        nargs="*",
        default=[],
        help="JSONL file(s) whose world IDs must be excluded (e.g. dev41-clean-halo.jsonl).",
    )
    parser.add_argument("--max-per-world", type=int, default=1, help="Max tasks per world per category.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on total emitted rows.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--rp-pov",
        choices=("auto", *RP_POV_MODES),
        default="auto",
        help=(
            "Roleplay POV framing mode (default: auto weighted mix — 60%% third_person_char, "
            "20%% both_third, 10%% first_person_char, 10%% second_person_gm)."
        ),
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Reset every emitted row in WritingAssistantEnv and verify ACL/secret isolation.",
    )
    parser.add_argument("--api-url", default=_DEFAULT_API_URL)
    parser.add_argument("--model", default=_DEFAULT_MODEL)
    parser.add_argument("--api-key-env", default=_DEFAULT_API_KEY_ENV)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--max-tokens", type=int, default=4096)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for building advanced multi-goal authorial and roleplay tasks."""
    args = build_parser().parse_args(argv)
    if args.input:
        rows = load_jsonl_rows(args.input)
    else:
        rows = load_world_rows(args.world, library_path=args.library, corpus_path=args.corpus)
    excluded = excluded_world_ids(args.exclude_worlds_from) if args.exclude_worlds_from else set()
    emitted = generate_advanced_rows(
        rows,
        kind=args.kind,
        mode=args.mode,
        split=args.split,
        excluded_worlds=excluded,
        max_per_world=args.max_per_world,
        limit=args.limit,
        seed=args.seed,
        rp_pov=args.rp_pov,
        llm_cfg={
            "api_url": args.api_url,
            "model": args.model,
            "api_key_env": args.api_key_env,
            "reasoning_effort": args.reasoning_effort,
            "max_tokens": args.max_tokens,
        },
    )
    if args.validate:
        validate_rows(emitted, require_train_split=(args.split == "train"))
    count = write_jsonl(emitted, args.out)
    print(f"{count} advanced tasks → {args.out}")  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
