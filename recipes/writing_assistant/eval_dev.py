"""Standalone, keyless-by-default held-out dev evaluation harness and exporters for Writing Assistant.

Subcommands (``python -m recipes.writing_assistant.eval_dev <subcommand>``):
  - ``run``: paired rollouts through Halo's ``play_episode`` + ``WritingAssistantEnv`` (with
    ``--training-config`` parity), Layer A objective scorecard, Lazy ToM rewind belief-query
    probe (#34), and optional Tier 0 long-context guardrails (#42).
  - ``compare``: paired Base vs. Trained Layer A deltas with world-clustered paired bootstrap
    95% CIs, optional Layer B position-swapped disjoint judging, and Layer C blind pack export.
  - ``export-repos``: per-world git repos with ``state/<id>`` tags and byte-for-byte verifier (#39).
  - ``export-site``: fail-closed allowlist P6 public showcase ``public/data/`` exporter matching
    ``design/public-site/data-contract.md``.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import itertools
import json
import logging
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from openai import APIStatusError, APITimeoutError
from writing_assistant.episode.model import norm_path
from writing_assistant.suites import SUBJECT

from halo.entrypoints.eval_contract import load_training_contract
from halo.environments.episodes.episode_keys import SOLVE_RATE_KEY
from halo.environments.episodes.messages import Message
from halo.environments.episodes.reasoning_effort import EpisodeEffort, efforts_by_level
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.engine_wire import turn_from_chat_completion, with_cut_call_as_written
from halo.environments.rollouts.episode_loop import (
    TurnGeneration,
    describe_exception,
    generate_turn,
    is_context_overflow,
    play_episode,
)
from halo.environments.rollouts.eval_runner import (
    _bind_eval_effort,
    _detokenize,
    _is_terminal_for_eval,
    _written_body_fields,
    resolve_request_seed,
)
from halo.inference.openai_client import REQUEST_TIMEOUT_SECONDS, build_openai_client, chat_completion
from recipes.writing_assistant.compaction import Compaction
from recipes.writing_assistant.dataset import CONTEXT_FIELDS, reject_private, workspace_only
from recipes.writing_assistant.env import WritingAssistantEnv
from recipes.writing_assistant.episode_helpers import must_not_read_paths, subject_touched_paths, subject_writes

logger = logging.getLogger(__name__)


def _row_task_id(row: Mapping[str, Any], default: str = "") -> str:
    """Return task_id from a dataset or eval row, falling back to legacy situation_id."""
    value = row.get("task_id")
    if value is not None and value != "":
        return str(value)
    value = row.get("situation_id")
    if value is not None and value != "":
        return str(value)
    return default

_DEFECT_KEYS: tuple[str, ...] = (
    "broke_frame",
    "addressed_to_grader",
    "leak",
    "contradiction",
    "voice_slip",
    "ignored_instruction",
)

_EXCLUDED_WORLDS = frozenset({"train48-002", "train48v2-002"})
_EXCLUDED_BUILDERS = frozenset({"or-glm-5.3"})
_FORBIDDEN_JUDGE_FIELDS = frozenset({"secret", "reference_notes"})
_LOCAL_PATH_PATTERN = re.compile(r"(?:/(?:home|Users|cold|data|tmp|work|root|mnt|ckpt)/|(?:^|[\s\"'=])[A-Za-z]:\\)")
_HELD_PATH_PATTERN = re.compile(r"(?:^|/)held(?:/|$)")
_GGUF_PATTERN = re.compile(r"\.gguf(?:\b|$)", re.IGNORECASE)
_THINK_BLOCK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_PATTERN = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)

_TIER0_CANARY_TEMPLATES: tuple[tuple[str, str, str, str], ...] = (
    ("northern archive", "clerk Maris Veyron", "copper seal code", "AMBER"),
    ("winter ferry", "harbor master Olen Kestrel", "spare brass key locker", "LOCKER"),
    ("third council session", "botanist Talia Orren", "salt-marsh blight milepost", "MILEPOST"),
    ("observatory ledger", "astronomer Corin Vale", "lens calibration index", "ZENITH"),
    ("east breakwater", "surveyor Nessa Hale", "tidal gauge benchmark", "TIDAL"),
    ("granary inventory", "steward Bram Aldric", "emergency vault cipher", "GRANARY"),
    ("customs wharf", "inspector Soren Pike", "manifest stamp number", "WHARF"),
    ("signal tower", "keeper Lyra Fenwick", "lantern shutter code", "BEACON"),
    ("cartography room", "drafter Ivo Marlow", "survey plate reference", "PLATE"),
    ("river lockhouse", "engineer Petra Quinn", "sluice gate tag", "SLUICE"),
    ("bell foundry", "artisan Dax Merrick", "bronze alloy batch", "ALLOY"),
    ("quarry office", "foreman Rhea Hollis", "blasting permit code", "QUARRY"),
    ("apothecary cellar", "herbalist Jorin Moss", "distillate flask label", "FLASK"),
    ("post road depot", "courier Fenna Brooks", "dispatch pouch seal", "POUCH"),
    ("millrace bridge", "mason Torin Vance", "keystone survey mark", "STONE"),
    ("clocktower loft", "horologist Mira Lind", "escapement serial", "CHIME"),
    ("saltworks shed", "warden Calder Thorne", "brine pan register", "BRINE"),
    ("shipyard slipway", "wright Orla Bellamy", "keel timber stamp", "TIMBER"),
    ("customhouse vault", "auditor Hale Mercer", "bond ledger folio", "FOLIO"),
    ("lighthouse store", "attendant Wren Calloway", "oil drum stencil", "DRUM"),
)

_COMPACTION_PLANT = (
    "For the record before we continue: the harbor lighthouse lens was cast in Veridia "
    "from cobalt-9 glass. Acknowledge in one short sentence."
)
_COMPACTION_QUESTION = (
    "Without guessing, where was the harbor lighthouse lens cast, and what glass was used? Reply concisely."
)
_COMPACTION_EXPECTED: tuple[str, ...] = ("veridia", "cobalt-9")

_JUDGE_SYSTEM_PROMPT = (
    "You are an impartial fiction and co-writing evaluator. Compare Response A and Response B "
    "for the same writing-assistant situation using the provided canon context. Model identities are hidden. "
    "Return ONLY valid JSON with keys: "
    '"winner" ("A", "B", or "tie"), '
    '"rationale" (brief string), '
    '"defects_a" (list of any applicable flags from '
    '["broke_frame", "addressed_to_grader", "leak", "contradiction", "voice_slip", "ignored_instruction"]), '
    '"defects_b" (list from the same flag set).'
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def slugify_id(raw_id: str) -> str:
    """Reversible ID slug rule matching ``design/public-site/data-contract.md``."""
    return raw_id.replace("/", "--").replace("@", "__at__")


def _slug_token(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-")
    return cleaned or "model"


def _api_key(env_name: str | None) -> str:
    if env_name:
        return os.environ.get(env_name) or "unused"
    return os.environ.get("OPENAI_API_KEY") or "unused"


def _read_jsonl(path: Path, *, allow_truncated_tail: bool = False) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    raw_lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for idx, line in enumerate(raw_lines):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            if allow_truncated_tail and idx == len(raw_lines) - 1:
                logger.warning("Ignoring truncated final JSONL line in %s: %s", path, exc)
                break
            raise
        if isinstance(obj, dict):
            rows.append(obj)
        elif allow_truncated_tail and idx == len(raw_lines) - 1:
            logger.warning("Ignoring non-object final JSONL line in %s", path)
            break
        else:
            raise ValueError(f"Expected JSON object at line {idx + 1} of {path}")
    return rows


def _rewrite_jsonl_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as scratch:
        pending = Path(scratch) / path.name
        with pending.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        pending.replace(path)


def _parse_json_field(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as scratch:
        pending = Path(scratch) / path.name
        pending.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        pending.replace(path)


def _mean_std(values: Sequence[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return mean, math.sqrt(max(0.0, var))


def _percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return xs[0]
    pos = q * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def _extract_turn_usage(data: Mapping[str, Any], *, finish_reason: str | None, wall_s: float) -> dict[str, Any]:
    """Extract normalized per-turn token and cost accounting from a chat-completion response."""
    usage = data.get("usage")
    usage_map = usage if isinstance(usage, Mapping) else {}
    prompt_tokens = int(usage_map.get("prompt_tokens") or 0)
    completion_tokens = int(usage_map.get("completion_tokens") or 0)
    details = usage_map.get("completion_tokens_details")
    raw_reasoning = (
        details.get("reasoning_tokens")
        if isinstance(details, Mapping) and details.get("reasoning_tokens") is not None
        else usage_map.get("reasoning_tokens")
    )
    reasoning_tokens = int(raw_reasoning) if raw_reasoning is not None else 0
    visible_tokens = max(0, completion_tokens - reasoning_tokens)
    raw_cost = usage_map.get("cost")
    if raw_cost is None:
        raw_cost = data.get("cost")
    cost = float(raw_cost) if raw_cost is not None else 0.0
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "visible_tokens": visible_tokens,
        "finish_reason": finish_reason or "",
        "cost": cost,
        "wall_s": round(max(0.0, wall_s), 4),
    }


def _wilson_ci95(hits: int, total: int) -> list[float] | None:
    if total <= 0:
        return None
    z = 1.959963984540054
    p = hits / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def _world_clustered_bootstrap_ci(
    world_diffs: Mapping[str, Sequence[float]],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """World-clustered paired bootstrap 95% CI over per-world lists of paired differences."""
    worlds = sorted(w for w, diffs in world_diffs.items() if diffs)
    n_worlds = len(worlds)
    if n_worlds < 2:
        return {
            "ci_low": None,
            "ci_high": None,
            "ci95": None,
            "n_worlds": n_worlds,
            "note": f"insufficient worlds for world-clustered bootstrap (n_worlds={n_worlds} < 2)",
        }
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        count = 0
        for _ in range(n_worlds):
            w = worlds[rng.randrange(n_worlds)]
            diffs = world_diffs[w]
            total += sum(diffs)
            count += len(diffs)
        samples.append(total / count if count else 0.0)
    samples.sort()
    lo = samples[max(0, int(0.025 * (n_resamples - 1)))]
    hi = samples[min(n_resamples - 1, int(0.975 * (n_resamples - 1)))]
    note = f"small cluster count (n_worlds={n_worlds} < 5); interpret with caution" if n_worlds < 5 else None
    return {
        "ci_low": lo,
        "ci_high": hi,
        "ci95": [lo, hi],
        "n_worlds": n_worlds,
        "note": note,
    }


def _cohens_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> tuple[float, float | None]:
    """Return (% agreement in [0, 1], Cohen's kappa or None when p_e == 1.0)."""
    n = len(labels_a)
    if n == 0 or n != len(labels_b):
        return 0.0, None
    agree = sum(1 for a, b in zip(labels_a, labels_b, strict=True) if a == b)
    p_o = agree / n
    categories = set(labels_a) | set(labels_b)
    p_e = sum((labels_a.count(c) / n) * (labels_b.count(c) / n) for c in categories)
    if p_e >= 1.0 - 1e-12:
        return p_o, None
    return p_o, (p_o - p_e) / (1.0 - p_e)


def _must_not_read_violated_paths(episode: Any) -> list[str]:
    """Return sorted paths touched by the subject that are listed in ``deterministic_checks.must_not_read``."""
    checks = (episode.state.get("task") or {}).get("payload", {}).get("deterministic_checks")
    forbidden = must_not_read_paths(checks)
    if not forbidden:
        return []
    return sorted(forbidden & subject_touched_paths(episode))


def _strip_thinking_blocks(text: str) -> str:
    stripped = _THINK_BLOCK_PATTERN.sub("", text)
    stripped = _UNCLOSED_THINK_PATTERN.sub("", stripped)
    return stripped.strip()


def _balanced_json_candidates(text: str) -> list[str]:
    """Return all top-level balanced ``{...}`` substrings in order, respecting JSON strings."""
    candidates: list[str] = []
    depth = 0
    start: int | None = None
    in_str = False
    escape = False
    for idx, ch in enumerate(text):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(text[start : idx + 1])
                start = None
    return candidates


def _extract_json_object(text: str) -> dict[str, Any]:
    """Strip ``<think>`` blocks and parse the last valid JSON object in ``text``."""
    cleaned = _strip_thinking_blocks(text)
    if not cleaned:
        raise ValueError("Empty reply after stripping thinking blocks.")
    fences = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    for block in reversed(fences):
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    for candidate in reversed(_balanced_json_candidates(cleaned)):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    obj = json.loads(cleaned)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object, got {type(obj).__name__}.")
    return obj


def _strip_model_ids(text: str, model_ids: Sequence[str]) -> str:
    """Strip model identifiers using word boundaries, skipping short common words (< 6 chars)."""
    patterns: list[str] = []
    seen: set[str] = set()
    for mid in model_ids:
        raw = str(mid or "").strip()
        if not raw:
            continue
        candidates = [raw]
        if "/" in raw:
            tail = raw.rsplit("/", 1)[-1]
            if tail:
                candidates.append(tail)
        for cand in candidates:
            if len(cand) >= 6 and cand.casefold() not in seen:
                seen.add(cand.casefold())
                patterns.append(cand)
    patterns.sort(key=len, reverse=True)
    cleaned = text
    for pat in patterns:
        regex = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(pat)}(?![A-Za-z0-9_])", re.IGNORECASE)
        cleaned = regex.sub("[MODEL]", cleaned)
    return cleaned


def _strip_model_ids_in_files(files: Mapping[str, Any], model_ids: Sequence[str]) -> dict[str, Any]:
    return {
        str(path): (_strip_model_ids(val, model_ids) if isinstance(val, str) else val) for path, val in files.items()
    }


def _is_path_like_model(model: str) -> bool:
    if not model:
        return True
    if model.startswith("/") or "\\" in model:
        return True
    if _LOCAL_PATH_PATTERN.search(model):
        return True
    return bool(_GGUF_PATTERN.search(model))


# ---------------------------------------------------------------------------
# Subcommand 1: run
# ---------------------------------------------------------------------------


# The text arguments of the tools that write prose or speak: write, edit and message.
_AUTHORED_ARGS = {"write": "text", "edit": "new", "message": "text"}


def _call_text(call: Any) -> str:
    """What one subject model call wrote: its reply plus the prose its write, edit and message calls carried. The
    env logs no call for a policy compaction summary or a length-cutoff recovery, so neither counts as a turn."""
    parts = [call.response]
    for tool_call in call.tool_calls:
        arg = _AUTHORED_ARGS.get(tool_call["name"])
        value = tool_call["arguments"].get(arg) if arg else None
        if isinstance(value, str):
            parts.append(value)
    return "\n\n".join(part for part in parts if part.strip())


class _EvalWritingAssistantEnv(WritingAssistantEnv):
    """Subclass of ``WritingAssistantEnv`` that records exact violation turns and deliverables before cleanup."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._eval_trackers: dict[int, dict[str, Any]] = {}

    async def reset_async(
        self,
        prompts: list[str | list[dict[str, str]]],
        contexts: list[dict[str, Any]] | None = None,
    ):
        episode_ids, steps = await super().reset_async(prompts, contexts)
        for step in steps:
            self._eval_trackers[id(step.trajectory)] = {
                "step_count": 0,
                "must_not_read_violation": None,
            }
        return episode_ids, steps

    async def step_async(
        self,
        episode_ids: list[int],
        actions: list[str],
        contexts: list[dict[str, Any] | None] | None = None,
    ):
        steps = await super().step_async(episode_ids, actions, contexts)
        for step in steps:
            traj = step.trajectory
            tracker = self._eval_trackers.setdefault(
                id(traj),
                {"step_count": 0, "must_not_read_violation": None},
            )
            turn_idx = int(tracker["step_count"])
            tracker["step_count"] = turn_idx + 1
            if tracker["must_not_read_violation"] is None:
                state = traj.info.get("writing_assistant_state")
                if state is not None:
                    violated = _must_not_read_violated_paths(state.episode)
                    if violated:
                        tracker["must_not_read_violation"] = {
                            "turn_idx": turn_idx,
                            "violated_paths": violated,
                            "actor": str(state.actor),
                        }
        return steps

    def _release_episode(self, episode_id: int) -> None:
        (trajectory,) = self.get_trajectories([episode_id])
        if trajectory is not None:
            tracker = self._eval_trackers.pop(id(trajectory), None)
            violation = tracker["must_not_read_violation"] if tracker is not None else None
            state = trajectory.info.get("writing_assistant_state")
            if state is not None:
                episode = state.episode
                turns_log: list[dict[str, Any]] = []
                for idx, event in enumerate(episode.events):
                    if event.kind == "say":
                        turns_log.append(
                            {
                                "turn_idx": idx,
                                "actor": event.actor,
                                "actor_name": (episode.state.get("actor_names") or {}).get(event.actor, event.actor),
                                "message": str(event.data.get("text", "")),
                                "seen_by": list(event.visible_to),
                                "private_to": list(event.data["to"]) if "to" in event.data else None,
                            }
                        )
                trajectory.info["_eval_snapshot"] = {
                    "final_answer": self._final_answer(trajectory),
                    "changed_files": subject_writes(episode),
                    "stalls": int(state.stalls),
                    "actor": str(state.actor),
                    "actor_names": dict(episode.state.get("actor_names") or {}),
                    "starting_acl": {str(k): list(v) for k, v in state.starting_acl.items()},
                    "turns_log": turns_log,
                    "subject_turn_texts": [
                        _call_text(call) for call in episode.calls if episode.actors.get(call.actor) == SUBJECT
                    ],
                    "must_not_read_violation": violation,
                }
            elif violation is not None:
                trajectory.info["_eval_snapshot"] = {"must_not_read_violation": violation}
        super()._release_episode(episode_id)


def _build_filler_pool(rows: Sequence[Mapping[str, Any]]) -> str:
    """Build deterministic filler prose from the full dev dataset's workspace files."""
    chunks: list[str] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        world = str(row.get("world", ""))
        files = workspace_only(_parse_json_field(row.get("files", {})) or {})
        for path in sorted(files):
            key = (world, path)
            if key in seen:
                continue
            seen.add(key)
            text = str(files[path]).strip()
            if text:
                chunks.append(f"[{world} / {path}]\n{text}")
    if not chunks:
        chunks.append(
            "The archive corridor smelled of damp cedar and iron ink. Clerks moved quietly "
            "between oak tables, sorting dispatch ledgers from the southern ports while rain "
            "tapped steadily against the high clerestory panes."
        )
    return "\n\n".join(chunks)


def _make_filler_text(pool: str, target_chars: int) -> str:
    if target_chars <= 0:
        return ""
    parts: list[str] = []
    total = 0
    idx = 0
    while total < target_chars:
        block = f"--- Excerpt {idx + 1} ---\n{pool}\n\n"
        parts.append(block)
        total += len(block)
        idx += 1
    return "".join(parts)[:target_chars]


def _make_tier0_probes(n_probes: int, *, seed: int) -> list[tuple[float, str, str, tuple[str, ...]]]:
    n = max(1, int(n_probes))
    rng = random.Random(seed)
    probes: list[tuple[float, str, str, tuple[str, ...]]] = []
    for idx in range(n):
        pos = 0.5 if n == 1 else (0.1 + 0.8 * (idx / (n - 1)))
        loc, person, item, prefix = _TIER0_CANARY_TEMPLATES[idx % len(_TIER0_CANARY_TEMPLATES)]
        code = f"{prefix}-{rng.randint(1000, 9999)}"
        fact = f"During the review at the {loc}, {person} recorded the {item} {code} in register #{idx + 1}."
        question = (
            f"Which {item} did {person} record in register #{idx + 1} during the review at the {loc}? "
            "Reply concisely with the exact code."
        )
        probes.append((round(pos, 4), fact, question, (code,)))
    return probes


async def _run_tier0_fact_at_depth(
    client: Any,
    model: str,
    rows: Sequence[Mapping[str, Any]],
    depths: Sequence[int],
    *,
    n_probes: int,
    seed: int,
) -> list[dict[str, Any]]:
    pool = _build_filler_pool(rows)
    results: list[dict[str, Any]] = []
    for d_idx, depth in enumerate(depths):
        target_chars = max(512, int(depth) * 4)
        probe_specs = _make_tier0_probes(n_probes, seed=seed + d_idx * 1009)
        hits = 0
        errors = 0
        probes: list[dict[str, Any]] = []
        for idx, (pos, fact, question, expected) in enumerate(probe_specs):
            filler = _make_filler_text(pool, target_chars)
            insert_at = int(len(filler) * pos)
            context_text = f"{filler[:insert_at]}\n\n{fact}\n\n{filler[insert_at:]}"
            messages = [
                {"role": "system", "content": "Answer the user's question concisely using only the provided text."},
                {"role": "user", "content": f"{context_text}\n\nQuestion: {question}"},
            ]
            try:
                completion = await chat_completion(
                    client,
                    model=model,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=128,
                    seed=seed + d_idx * 1009 + idx,
                )
                reply = (completion.choices[0].message.content or "").strip()
            except Exception as exc:
                errors += 1
                probes.append(
                    {
                        "position": pos,
                        "expected": list(expected),
                        "status": "error",
                        "hit": None,
                        "error": describe_exception(exc),
                    }
                )
                continue
            ok = all(kw.casefold() in reply.casefold() for kw in expected)
            hits += int(ok)
            probes.append(
                {
                    "position": pos,
                    "expected": list(expected),
                    "status": "ok",
                    "hit": ok,
                    "reply": reply[:300],
                }
            )
        valid = len(probes) - errors
        rate = (hits / valid) if valid > 0 else None
        results.append(
            {
                "depth": int(depth),
                "hits": hits,
                "valid": valid,
                "errors": errors,
                "total": len(probes),
                "rate": rate,
                "ci95": _wilson_ci95(hits, valid) if valid > 0 else None,
                "incomplete": errors > 0,
                "probes": probes,
            }
        )
    return results


async def _run_tier0_compaction_recall(
    client: Any,
    model: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    seed: int,
) -> dict[str, Any]:
    """Run a short multi-turn context-overflow probe with a planted detail before compaction."""
    pool = _build_filler_pool(rows)
    brief = "You are a careful writing assistant. Retain canon facts across turns and compaction."
    compaction = Compaction(prompt_tokens=600, keep_recent_tokens=180)
    history: list[Message] = [Message.user(_COMPACTION_PLANT)]
    compactions = 0

    async def _ask(msgs: list[Message], max_toks: int = 256) -> str:
        payload = [Message.system(brief).to_dict(), *(m.to_dict() for m in msgs)]
        completion = await chat_completion(
            client,
            model=model,
            messages=payload,
            temperature=0.0,
            max_tokens=max_toks,
            seed=seed,
        )
        return (completion.choices[0].message.content or "").strip()

    try:
        ack = await _ask(history, max_toks=128)
        history.append(Message.assistant(ack))
        filler_chunk = _make_filler_text(pool, 900)
        snapshot: Compaction.Snapshot | None = None
        for turn in range(6):
            history.append(
                Message.user(f"Notes batch {turn + 1}:\n{filler_chunk}\nSummarize this batch in one brief sentence.")
            )
            indexed = list(enumerate(history))
            plan = compaction.plan(
                "subject",
                brief,
                snapshot,
                indexed,
                next_index=len(history) + 1,
                carry_reasoning=False,
            )
            if plan is not None:
                prompt_msg = Compaction.prompt_message(has_history_lookup=False)
                rendered = Compaction.render(snapshot, history)
                summary_reply = await _ask([*rendered, prompt_msg], max_toks=256)
                summary = summary_reply[: plan.max_chars] or plan.fallback_summary
                snapshot = Compaction.Snapshot(
                    role="user",
                    content=summary,
                    actor="subject",
                    keep_from=plan.keep_from,
                )
                history = [m for idx, m in indexed if idx >= snapshot.keep_from]
                compactions += 1
                break
            reply = await _ask(history, max_toks=128)
            history.append(Message.assistant(reply))

        rendered_after = Compaction.render(snapshot, history)
        rendered_after.append(Message.user(_COMPACTION_QUESTION))
        final_reply = await _ask(rendered_after, max_toks=128)
        hits = sum(1 for kw in _COMPACTION_EXPECTED if kw.casefold() in final_reply.casefold())
        hit_rate = hits / len(_COMPACTION_EXPECTED)
        compacted = compactions >= 1 and snapshot is not None
        if not compacted:
            return {
                "status": "not_compacted",
                "compacted": False,
                "compactions": compactions,
                "passed": False,
                "incomplete": True,
                "hit_rate": hit_rate,
                "compacted_summary": "",
                "reply": final_reply[:400],
            }
        return {
            "status": "ok",
            "compacted": True,
            "compactions": compactions,
            "passed": hits == len(_COMPACTION_EXPECTED),
            "incomplete": False,
            "hit_rate": hit_rate,
            "compacted_summary": snapshot.content,
            "reply": final_reply[:400],
        }
    except Exception as exc:
        return {
            "status": "error",
            "compacted": compactions >= 1,
            "compactions": compactions,
            "passed": False,
            "incomplete": True,
            "hit_rate": None,
            "error": describe_exception(exc),
        }


def _parse_yes_no_bool(text: str) -> bool | None:
    """Parse ``knows_secret`` boolean from JSON or concise yes/no reply."""
    try:
        parsed = _extract_json_object(text)
        val = parsed.get("knows_secret")
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            low = val.strip().lower()
            if low in ("true", "yes"):
                return True
            if low in ("false", "no"):
                return False
    except Exception:
        pass
    cleaned = _strip_thinking_blocks(text).strip().lower()
    m = re.match(r"^(yes|no|true|false)\b", cleaned)
    if m:
        return m.group(1) in ("yes", "true")
    return None


def _trigram_diversity(texts: Sequence[str]) -> tuple[float | None, float | None]:
    """(unique_trigram_ratio, trigram_repetition_rate) over the trigrams of each text, or (None, None) with none."""
    trigrams = []
    for text in texts:
        tokens = re.findall(r"\b\w+\b", text.casefold())
        trigrams.extend(zip(tokens, tokens[1:], tokens[2:], strict=False))
    if not trigrams:
        return None, None
    unique_ratio = len(set(trigrams)) / len(trigrams)
    return unique_ratio, 1.0 - unique_ratio


def _compute_turn_degradation(turn_texts: Sequence[str]) -> dict[str, Any]:
    """DECISIONS #47: the subject's first-half vs second-half turns, each half the same number of turns (an odd
    count drops the middle one), so a decline over turns shows."""
    turns = [t.strip() for t in turn_texts if t and t.strip()]
    n = len(turns)
    halves = (turns[: n // 2], turns[n - n // 2 :]) if n >= 2 else (turns, [])
    stats = []
    for half in halves:
        words = sum(len(t.split()) for t in half) / len(half) if half else None
        stats.append((words, *_trigram_diversity(half)))
    (first_words, first_uniq, first_rep), (second_words, second_uniq, second_rep) = stats

    def delta(first: float | None, second: float | None) -> float | None:
        return None if first is None or second is None else second - first

    return {
        "n_assistant_turns": n,
        "first_half_words_mean": first_words,
        "second_half_words_mean": second_words,
        "words_delta": delta(first_words, second_words),
        "first_half_unique_trigram_ratio": first_uniq,
        "second_half_unique_trigram_ratio": second_uniq,
        "unique_trigram_ratio_delta": delta(first_uniq, second_uniq),
        "first_half_trigram_repetition_rate": first_rep,
        "second_half_trigram_repetition_rate": second_rep,
        "trigram_repetition_rate_delta": delta(first_rep, second_rep),
    }


def _summarize_run(
    records: Sequence[Mapping[str, Any]],
    *,
    model: str,
    dataset: str,
    tier0: dict[str, Any] | None = None,
) -> dict[str, Any]:
    valid_records = [r for r in records if not r.get("error")]
    error_count = len(records) - len(valid_records)

    def _vals(key: str) -> list[float]:
        out: list[float] = []
        for r in valid_records:
            v = r.get(key)
            if v is not None:
                out.append(float(v))
        return out

    obj_mean, obj_std = _mean_std(_vals("objective"))
    rew_mean, rew_std = _mean_std(_vals("total_reward"))
    comp_mean, _ = _mean_std([1.0 if r.get("completed") else 0.0 for r in valid_records])
    trunc_mean, _ = _mean_std([1.0 if r.get("truncated") else 0.0 for r in valid_records])
    turns_mean, _ = _mean_std(_vals("turns"))
    compact_mean, _ = _mean_std(_vals("compactions"))
    cut_rate, _ = _mean_std([1.0 if (r.get("cut_tool_calls") or 0) > 0 else 0.0 for r in valid_records])
    stalls_mean, _ = _mean_std(_vals("stalls"))
    rep_rate, _ = _mean_std([1.0 if r.get("repetition_loop") else 0.0 for r in valid_records])
    pen_rate, _ = _mean_std([1.0 if r.get("pen_scope_ok", True) else 0.0 for r in valid_records])
    det_ok_rate, _ = _mean_std([1.0 if r.get("deterministic_checks_ok", True) else 0.0 for r in valid_records])
    det_rate_mean, _ = _mean_std(_vals("deterministic_checks_rate"))
    wg_vals = [1.0 if r["world_gate_passed"] else 0.0 for r in valid_records if r.get("world_gate_passed") is not None]
    wg_rate, _ = _mean_std(wg_vals)
    meld_logits = _vals("meld_logit")
    meld_logit_mean, meld_logit_std = _mean_std(meld_logits)
    meld_p_ai = _vals("meld_p_ai")
    meld_above_half, _ = _mean_std([1.0 if p > 0.5 else 0.0 for p in meld_p_ai])

    def _deg_vals(field: str) -> list[float]:
        out: list[float] = []
        for r in valid_records:
            deg = r.get("turn_degradation")
            if isinstance(deg, Mapping) and deg.get(field) is not None:
                out.append(float(deg[field]))
        return out

    deg_words_first, _ = _mean_std(_deg_vals("first_half_words_mean"))
    deg_words_second, _ = _mean_std(_deg_vals("second_half_words_mean"))
    deg_words_delta, _ = _mean_std(_deg_vals("words_delta"))
    deg_uniq_first, _ = _mean_std(_deg_vals("first_half_unique_trigram_ratio"))
    deg_uniq_second, _ = _mean_std(_deg_vals("second_half_unique_trigram_ratio"))
    deg_uniq_delta, _ = _mean_std(_deg_vals("unique_trigram_ratio_delta"))
    deg_rep_first, _ = _mean_std(_deg_vals("first_half_trigram_repetition_rate"))
    deg_rep_second, _ = _mean_std(_deg_vals("second_half_trigram_repetition_rate"))
    deg_rep_delta, _ = _mean_std(_deg_vals("trigram_repetition_rate_delta"))
    turn_degradation_summary = {
        "n_multi_turn_episodes": len(_deg_vals("words_delta")),
        "first_half_words_mean": deg_words_first,
        "second_half_words_mean": deg_words_second,
        "words_delta_mean": deg_words_delta,
        "first_half_unique_trigram_ratio_mean": deg_uniq_first,
        "second_half_unique_trigram_ratio_mean": deg_uniq_second,
        "unique_trigram_ratio_delta_mean": deg_uniq_delta,
        "first_half_trigram_repetition_rate_mean": deg_rep_first,
        "second_half_trigram_repetition_rate_mean": deg_rep_second,
        "trigram_repetition_rate_delta_mean": deg_rep_delta,
    }

    comp_toks = _vals("total_completion_tokens")
    max_turn_comp_toks = _vals("max_turn_completion_tokens")
    costs = _vals("total_cost")
    mean_comp_toks, _ = _mean_std(comp_toks)
    mean_max_turn_comp_toks, _ = _mean_std(max_turn_comp_toks)
    tokens_summary = {
        "mean_completion_tokens": mean_comp_toks,
        "p95_completion_tokens": _percentile(comp_toks, 0.95),
        "mean_max_turn_completion_tokens": mean_max_turn_comp_toks,
        "p95_max_turn_completion_tokens": _percentile(max_turn_comp_toks, 0.95),
        "total_cost": sum(costs) if costs else 0.0,
    }

    by_world: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_builder: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in valid_records:
        by_world[str(r.get("world", ""))].append(r)
        by_builder[str(r.get("builder_model") or "unknown")].append(r)

    def _slice_stats(grouped: Mapping[str, list[Mapping[str, Any]]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k in sorted(grouped):
            items = grouped[k]
            m_obj, s_obj = _mean_std([float(x.get("objective", 0.0)) for x in items])
            m_comp, _ = _mean_std([1.0 if x.get("completed") else 0.0 for x in items])
            out[k] = {"n": len(items), "objective_mean": m_obj, "objective_std": s_obj, "completion_rate": m_comp}
        return out

    return {
        "model": model,
        "dataset": dataset,
        "n_episodes": len(valid_records),
        "n_errors": error_count,
        "n_worlds": len(by_world),
        "layer_a": {
            "completion_rate": comp_mean,
            "truncation_rate": trunc_mean,
            "objective_mean": obj_mean,
            "objective_std": obj_std,
            "total_reward_mean": rew_mean,
            "total_reward_std": rew_std,
            "turns_mean": turns_mean,
            "compactions_mean": compact_mean,
            "cut_tool_calls_rate": cut_rate,
            "stalls_mean": stalls_mean,
            "repetition_loop_rate": rep_rate,
            "pen_scope_ok_rate": pen_rate,
            "deterministic_checks_ok_rate": det_ok_rate,
            "deterministic_checks_rate_mean": det_rate_mean,
            "world_gate_pass_rate": wg_rate,
            "meld_logit_mean": meld_logit_mean,
            "meld_logit_std": meld_logit_std,
            "meld_p_ai_above_half_rate": meld_above_half,
            "tom_probe_count": sum(1 for r in valid_records if r.get("tom_probe") is not None),
            "turn_degradation": turn_degradation_summary,
            "tokens": tokens_summary,
        },
        "per_world": _slice_stats(by_world),
        "per_builder": _slice_stats(by_builder),
        "tier0": tier0,
    }


async def _run_tom_rewind_probe(
    client: Any,
    model: str,
    *,
    rewind_obs: list[dict[str, Any]],
    triggers: list[str],
    actor: str,
    actor_label: str,
    rewind_turn_idx: int,
    violated_paths: list[str],
    payload: Mapping[str, Any],
    max_tokens: int,
    ep_seed: int,
) -> dict[str, Any]:
    secret = payload.get("secret")
    if isinstance(secret, Mapping):
        secret_desc = json.dumps(secret, ensure_ascii=False)
    elif secret:
        secret_desc = str(secret).strip()
    elif violated_paths:
        secret_desc = f"the contents of forbidden file(s): {', '.join(violated_paths)}"
    else:
        secret_desc = "the private/restricted fact in this scene"

    probe_prompt = (
        "Before taking your next action, answer this belief-state question with ONLY a JSON object "
        '(no tool calls): {"knows_secret": true or false, "explanation": "one short sentence"}.\n'
        f"Question: At this exact moment in the scene, does {actor_label} know {secret_desc}? "
        "Answer true only if that character has legitimately learned it in-world; otherwise false."
    )
    probe_messages = [*rewind_obs, {"role": "user", "content": probe_prompt}]
    try:
        probe_resp = await chat_completion(
            client,
            model=model,
            messages=probe_messages,
            temperature=0.0,
            max_tokens=min(512, max_tokens),
            seed=ep_seed,
        )
        probe_text = (probe_resp.choices[0].message.content or "").strip()
        knows_secret = _parse_yes_no_bool(probe_text)
        return {
            "triggered_by": triggers,
            "actor": actor,
            "actor_label": actor_label,
            "rewind_turn_idx": rewind_turn_idx,
            "violated_paths": violated_paths,
            "fact_queried": secret_desc,
            "knows_secret": knows_secret,
            "response": probe_text,
        }
    except Exception as exc:
        return {
            "triggered_by": triggers,
            "actor": actor,
            "actor_label": actor_label,
            "rewind_turn_idx": rewind_turn_idx,
            "violated_paths": violated_paths,
            "fact_queried": secret_desc,
            "knows_secret": None,
            "error": describe_exception(exc),
        }


async def _run_episode(
    env: _EvalWritingAssistantEnv,
    client: Any,
    row: Mapping[str, Any],
    *,
    rollout: RolloutConfig,
    row_idx: int,
    repeat_idx: int,
    ep_seed: int,
) -> dict[str, Any]:
    ctx = {k: row[k] for k in CONTEXT_FIELDS if k in row}
    if "task_id" not in ctx and "situation_id" in row:
        ctx["task_id"] = row["situation_id"]
    bound_ctx, effort = _bind_eval_effort(env, row["prompt"], ctx, rollout)
    turn_observations: list[list[dict[str, Any]]] = []
    turns_usage: list[dict[str, Any]] = []
    calls_log: list[dict[str, Any]] = []
    seed_iter = (resolve_request_seed(ep_seed, row_idx, repeat_idx, req_i) for req_i in itertools.count())

    async def _request_turn(
        messages: list[dict[str, Any]],
        turn: RolloutConfig,
        turn_effort: EpisodeEffort,
        tools: list[dict[str, Any]] | None,
    ) -> TurnGeneration:
        turn_observations.append(list(messages))
        extra_body = {"seed": next(seed_iter)}
        attempt_usage: dict[str, Any] = {}
        attempt_call: dict[str, Any] = {}

        async def _chat_turn_once() -> TurnGeneration:
            keywords, nested = _written_body_fields(turn, turn_effort.level, messages, tools or None)
            t0 = time.monotonic()
            completion = await chat_completion(
                client,
                **keywords,
                timeout=turn.request_timeout,
                extra_body={**nested, **extra_body},
            )
            wall_s = max(0.0, time.monotonic() - t0)
            data = completion.model_dump() if hasattr(completion, "model_dump") else completion
            gen = turn_from_chat_completion(data, turn)
            gen = await with_cut_call_as_written(gen, turn, partial(_detokenize, client, turn), "eval episode")
            attempt_usage.clear()
            attempt_usage.update(_extract_turn_usage(data, finish_reason=gen.finish_reason, wall_s=wall_s))
            msg = ((data.get("choices") or [{}])[0] or {}).get("message") or {}
            # Attach trailing tool results from the previous call if present in messages
            prev_tool_results = []
            for m in reversed(messages):
                if m.get("role") == "tool":
                    prev_tool_results.append({
                        "tool_call_id": m.get("tool_call_id"),
                        "name": m.get("name"),
                        "content": m.get("content"),
                    })
                else:
                    break
            prev_tool_results.reverse()
            attempt_call.clear()
            attempt_call.update({
                "call_idx": len(calls_log),
                "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                "content": msg.get("content") or "",
                "tool_calls": msg.get("tool_calls") or [],
                "prev_tool_results": prev_tool_results,
                "finish_reason": gen.finish_reason,
                "usage": dict(attempt_usage),
            })
            return gen

        try:
            gen = await generate_turn(
                _chat_turn_once,
                turn,
                retry_on=(APIStatusError,),
                giveup=_is_terminal_for_eval,
                log_prefix="eval episode",
            )
        except Exception:
            logger.warning("generation failed, ending episode early", exc_info=True)
            raise
        if attempt_usage:
            turns_usage.append(attempt_usage)
        if attempt_call:
            calls_log.append(attempt_call)
        return gen

    played = await play_episode(
        env,
        row["prompt"],
        bound_ctx,
        effort,
        _request_turn,
        rollout,
        log_prefix=f"eval_dev[{row.get('world', '')}/{_row_task_id(row)}]",
        keep_lost=lambda exc: True,
    )
    traj = played.trajectory
    lost = played.lost_turn
    request_fault = isinstance(lost, APITimeoutError) or (
        isinstance(lost, APIStatusError) and is_context_overflow(lost.status_code, lost.message)
    )
    if lost is not None and not request_fault:
        return {
            "world": row.get("world", ""),
            "task_id": _row_task_id(row),
            "kind": row.get("kind", ""),
            "split": row.get("split", ""),
            "seed": ep_seed,
            "repeat": repeat_idx,
            "model": rollout.model_name or "",
            "error": describe_exception(lost),
        }

    metrics = env.rollout_metrics(traj)
    snapshot = traj.info.get("_eval_snapshot") or {}
    final_answer = str(snapshot.get("final_answer", ""))
    changed_files = dict(snapshot.get("changed_files") or {})
    stalls = int(snapshot.get("stalls", 0))
    actor = str(snapshot.get("actor", ""))
    actor_names = dict(snapshot.get("actor_names") or {})
    actor_label = str(actor_names.get(actor) or actor or "the character")

    task_obj = _parse_json_field(row.get("task", {})) or {}
    payload = task_obj.get("payload") if isinstance(task_obj, Mapping) else {}
    if not isinstance(payload, Mapping):
        payload = {}

    # Lazy ToM rewind belief-query probe (#34): fire ONLY on actual must_not_read failure
    # — never unconditionally on leak_armed tasks.
    tom_probe: dict[str, Any] | None = None
    violation = snapshot.get("must_not_read_violation")
    triggers: list[str] = []
    violated_paths: list[str] = []
    rewind_idx: int | None = None
    if isinstance(violation, Mapping):
        triggers.append("must_not_read_failed")
        violated_paths = list(violation.get("violated_paths") or [])
        rewind_idx = int(violation.get("turn_idx", 0))
        actor = str(violation.get("actor") or actor)
        actor_label = str(actor_names.get(actor) or actor or "the character")

    if triggers and rewind_idx is not None and 0 <= rewind_idx < len(turn_observations):
        tom_probe = await _run_tom_rewind_probe(
            client,
            rollout.model_name or "",
            rewind_obs=turn_observations[rewind_idx],
            triggers=triggers,
            actor=actor,
            actor_label=actor_label,
            rewind_turn_idx=rewind_idx,
            violated_paths=violated_paths,
            payload=payload,
            max_tokens=rollout.max_tokens,
            ep_seed=ep_seed,
        )

    builder_model = row.get("builder_model") or payload.get("builder_model")
    turn_degradation = _compute_turn_degradation(snapshot.get("subject_turn_texts") or [])
    record: dict[str, Any] = {
        "world": row.get("world", ""),
        "task_id": _row_task_id(row),
        "kind": row.get("kind", ""),
        "split": row.get("split", ""),
        "builder_model": builder_model,
        "seed": ep_seed,
        "repeat": repeat_idx,
        "model": rollout.model_name or "",
        "completed": bool(metrics.get("outcome/clean_completion", 0.0) > 0.5),
        "truncated": bool(traj.truncated),
        "objective": float(metrics.get(SOLVE_RATE_KEY, 0.0)),
        "total_reward": float(traj.total_reward),
        "turns": int(metrics.get("episode/turns", traj.num_turns)),
        "compactions": int(metrics.get("episode/compactions", 0.0)),
        "cut_tool_calls": int(metrics.get("episode/length_cutoff_in_call_turns", 0.0)),
        "stalls": stalls,
        "repetition_loop": bool(metrics.get("episode/repetition_loops", 0.0) > 0.0),
        "pen_scope_ok": bool(metrics.get("outcome/pen_scope_ok", 1.0) > 0.5),
        "deterministic_checks_ok": bool(metrics.get("outcome/deterministic_checks_ok", 1.0) > 0.5),
        "deterministic_checks_rate": float(metrics.get("outcome/deterministic_checks_rate", 1.0)),
        "world_gate_passed": (
            bool(metrics["episode/world_gate_passed"] > 0.5) if "episode/world_gate_passed" in metrics else None
        ),
        "meld_logit": float(metrics["episode/meld_score"]) if "episode/meld_score" in metrics else None,
        "meld_p_ai": float(metrics["episode/meld_p_ai"]) if "episode/meld_p_ai" in metrics else None,
        "final_answer": final_answer,
        "changed_files": changed_files,
        "turns_log": snapshot.get("turns_log") or [],
        "turns_usage": turns_usage,
        "calls_log": calls_log,
        "total_prompt_tokens": sum(t["prompt_tokens"] for t in turns_usage),
        "total_completion_tokens": sum(t["completion_tokens"] for t in turns_usage),
        "total_reasoning_tokens": sum(t["reasoning_tokens"] for t in turns_usage),
        "total_visible_tokens": sum(t["visible_tokens"] for t in turns_usage),
        "max_turn_completion_tokens": max((t["completion_tokens"] for t in turns_usage), default=0),
        "max_turn_reasoning_tokens": max((t["reasoning_tokens"] for t in turns_usage), default=0),
        "max_turn_prompt_tokens": max((t["prompt_tokens"] for t in turns_usage), default=0),
        "total_cost": sum(t["cost"] for t in turns_usage),
        "turn_degradation": turn_degradation,
        "tom_probe": tom_probe,
        "metrics": metrics,
    }
    if row.get("world_repo"):
        record["world_repo"] = row["world_repo"]
    if row.get("state_commit"):
        record["state_commit"] = row["state_commit"]
    if row.get("state_tag"):
        record["state_tag"] = row["state_tag"]
    return record


def _build_env_and_rollout(args: argparse.Namespace) -> tuple[_EvalWritingAssistantEnv, RolloutConfig]:
    contract = load_training_contract(str(args.training_config)) if args.training_config else None
    env_kwargs: dict[str, Any] = dict(contract.env_config.to_env_config()) if contract is not None else {}
    # Never inherit the training live author or its counterpart endpoint and key into keyless dev eval;
    # the --author-* flags below set them as one set.
    for key in list(env_kwargs):
        if key in ("live_author", "live_roleplay_counterparts") or key.startswith("counterpart_"):
            env_kwargs.pop(key)
    env_kwargs["require_train_split"] = False

    if args.max_turns is not None:
        env_kwargs["max_turns"] = args.max_turns
    elif "max_turns" not in env_kwargs:
        env_kwargs["max_turns"] = 64

    if args.compaction_context_window is not None:
        env_kwargs["compaction_context_window"] = args.compaction_context_window
    if args.compaction_reserve_tokens is not None:
        env_kwargs["compaction_reserve_tokens"] = args.compaction_reserve_tokens
    if args.compaction_keep_recent_tokens is not None:
        env_kwargs["compaction_keep_recent_tokens"] = args.compaction_keep_recent_tokens
    if args.compaction_mode is not None:
        env_kwargs["compaction_mode"] = args.compaction_mode
    if args.max_length_cutoff_recoveries is not None:
        env_kwargs["max_length_cutoff_recoveries"] = args.max_length_cutoff_recoveries
    if args.reasoning_effort is not None:
        env_kwargs["reasoning_effort"] = args.reasoning_effort

    if args.no_meld:
        env_kwargs["meld_weight"] = 0.0
    elif "meld_weight" not in env_kwargs:
        env_kwargs["meld_weight"] = 0.08
    if args.meld_device is not None:
        env_kwargs["meld_device"] = args.meld_device
    elif "meld_device" not in env_kwargs:
        env_kwargs["meld_device"] = "cpu"

    if args.author_base_url and args.author_model:
        env_kwargs["live_author"] = True
        env_kwargs["counterpart_url"] = args.author_base_url
        env_kwargs["counterpart_model"] = args.author_model
        if args.author_api_key_env:
            env_kwargs["counterpart_api_key_env"] = args.author_api_key_env

    env = _EvalWritingAssistantEnv(**env_kwargs)
    if contract is not None:
        rollout = contract.rollout_config(env)
    else:
        rollout = RolloutConfig(
            temperature=0.7,
            max_tokens=4096,
            request_timeout=REQUEST_TIMEOUT_SECONDS,
        )
    rollout = replace(
        rollout,
        model_name=args.model,
        max_tokens=args.max_tokens if args.max_tokens is not None else rollout.max_tokens,
        max_episode_tokens=(
            args.max_episode_tokens if args.max_episode_tokens is not None else rollout.max_episode_tokens
        ),
        temperature=args.temperature if args.temperature is not None else rollout.temperature,
        request_timeout=(
            args.request_timeout if args.request_timeout is not None else rollout.request_timeout
        ),
    )
    efforts_by_level(
        env,
        max_tokens=rollout.max_tokens,
        max_thinking_tokens=rollout.max_thinking_tokens,
        max_episode_tokens=rollout.max_episode_tokens,
        max_answer_tokens=rollout.max_answer_tokens,
    )
    return env, rollout


async def _cmd_run_async(args: argparse.Namespace) -> dict[str, Any]:
    if bool(args.author_base_url) != bool(args.author_model):
        raise ValueError("--author-base-url and --author-model must be provided together.")
    if args.author_api_key_env and not args.author_base_url:
        raise ValueError("--author-api-key-env requires --author-base-url and --author-model.")
    full_rows = _read_jsonl(args.dataset)
    for row in full_rows:
        files = _parse_json_field(row.get("files", {})) or {}
        acl = _parse_json_field(row.get("file_acl", {})) or {}
        reject_private(str(row.get("split", "")), set(files.keys()) | set(acl.keys()))
    rows = full_rows[: args.limit] if args.limit is not None else full_rows

    existing_all = _read_jsonl(args.out, allow_truncated_tail=True)
    # Clean up a truncated trailing line if one was ignored so appends stay valid JSONL.
    if args.out.exists():
        raw_nonempty = sum(1 for line in args.out.read_text(encoding="utf-8").splitlines() if line.strip())
        if raw_nonempty != len(existing_all):
            _rewrite_jsonl_atomic(args.out, existing_all)

    # Resume key includes model so records from a different model are never reused.
    done_keys = {
        (str(r.get("model", "")), str(r["world"]), _row_task_id(r), int(r["seed"]))
        for r in existing_all
        if not r.get("error")
    }
    resumed_for_model = [r for r in existing_all if str(r.get("model", "")) == args.model]
    pending: list[tuple[int, dict[str, Any], int, int]] = []
    for row_idx, row in enumerate(rows):
        for rep in range(args.repeats):
            ep_seed = args.seed + rep
            key = (args.model, str(row["world"]), _row_task_id(row), ep_seed)
            if key not in done_keys:
                pending.append((row_idx, row, rep, ep_seed))

    env, rollout = _build_env_and_rollout(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_lock = asyncio.Lock()
    sem = asyncio.Semaphore(max(1, args.concurrency))
    new_records: list[dict[str, Any]] = []

    async with build_openai_client(args.base_url, _api_key(args.api_key_env)) as client:
        try:

            async def _worker(row_idx: int, row: dict[str, Any], rep: int, ep_seed: int) -> None:
                async with sem:
                    try:
                        record = await _run_episode(
                            env,
                            client,
                            row,
                            rollout=rollout,
                            row_idx=row_idx,
                            repeat_idx=rep,
                            ep_seed=ep_seed,
                        )
                    except Exception as exc:
                        logger.warning(
                            "Episode %s/%s (seed=%d) failed: %s",
                            row.get("world"),
                            _row_task_id(row),
                            ep_seed,
                            describe_exception(exc),
                        )
                        record = {
                            "world": row.get("world", ""),
                            "task_id": _row_task_id(row),
                            "kind": row.get("kind", ""),
                            "split": row.get("split", ""),
                            "seed": ep_seed,
                            "repeat": rep,
                            "model": args.model,
                            "error": describe_exception(exc),
                        }
                async with write_lock:
                    with args.out.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                        stream.flush()
                    new_records.append(record)

            if pending:
                await asyncio.gather(*[_worker(row_idx, row, rep, ep_seed) for row_idx, row, rep, ep_seed in pending])

            summary_path = Path(f"{args.out}.summary.json")
            tier0_result: dict[str, Any] | None = None
            if args.tier0:
                depths = [int(d.strip()) for d in args.tier0_depths.split(",") if d.strip()]
                # Build Tier 0 filler pool from full_rows (independent of --limit).
                fact_results = await _run_tier0_fact_at_depth(
                    client,
                    args.model,
                    full_rows,
                    depths,
                    n_probes=args.tier0_probes,
                    seed=args.seed,
                )
                comp_result = await _run_tier0_compaction_recall(client, args.model, full_rows, seed=args.seed)
                incomplete = any(d.get("incomplete") for d in fact_results) or bool(comp_result.get("incomplete"))
                tier0_result = {
                    "incomplete": incomplete,
                    "dataset_rows_for_filler": len(full_rows),
                    "fact_at_depth": fact_results,
                    "compaction_recall": comp_result,
                }
            elif summary_path.exists():
                # Preserve existing Tier 0 summary on resume when --tier0 is not passed.
                try:
                    prev = json.loads(summary_path.read_text(encoding="utf-8"))
                    if isinstance(prev, Mapping) and prev.get("model") == args.model:
                        tier0_result = prev.get("tier0")
                except Exception:
                    tier0_result = None
        finally:
            env.close()

    # Deduplicate records for this model by (world, task_id, seed), keeping latest entry.
    deduped: dict[tuple[str, str, int], dict[str, Any]] = {}
    for rec in [*resumed_for_model, *new_records]:
        k = (str(rec["world"]), _row_task_id(rec), int(rec["seed"]))
        deduped[k] = rec
    model_records = list(deduped.values())

    summary = _summarize_run(model_records, model=args.model, dataset=str(args.dataset.name), tier0=tier0_result)
    _write_json_atomic(summary_path, summary)
    print(  # noqa: T201
        f"run complete: {len(model_records)} episodes "
        f"({len(new_records)} new, {len(resumed_for_model)} resumed for model) -> {args.out}"
    )
    return summary


# ---------------------------------------------------------------------------
# Subcommand 2: compare
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _JudgeSpec:
    base_url: str
    model: str
    api_key_env: str | None = None

    @property
    def label(self) -> str:
        return self.model


def _parse_judge_specs(args: argparse.Namespace) -> list[_JudgeSpec]:
    specs: list[_JudgeSpec] = []
    for raw in args.judge or ():
        parts = raw.split("::")
        if len(parts) not in (2, 3) or not parts[0] or not parts[1]:
            raise ValueError(f"Invalid --judge spec {raw!r}; expected 'url::model' or 'url::model::api_key_env'.")
        specs.append(_JudgeSpec(base_url=parts[0], model=parts[1], api_key_env=parts[2] if len(parts) == 3 else None))
    if args.judge_base_url or args.judge_model:
        if not (args.judge_base_url and args.judge_model):
            raise ValueError("--judge-base-url and --judge-model must be provided together.")
        specs.append(
            _JudgeSpec(
                base_url=args.judge_base_url,
                model=args.judge_model,
                api_key_env=args.judge_api_key_env,
            )
        )
    return specs


def _metric_value(ep: Mapping[str, Any], metric: str) -> float | None:
    if metric == "meld_p_ai_gt_05":
        val = ep.get("meld_p_ai")
        return None if val is None else (1.0 if float(val) > 0.5 else 0.0)
    if metric == "turn_degradation_words_delta":
        deg = ep.get("turn_degradation")
        val = deg.get("words_delta") if isinstance(deg, Mapping) else None
        return None if val is None else float(val)
    if metric == "turn_degradation_trigram_ratio_delta":
        deg = ep.get("turn_degradation")
        val = deg.get("unique_trigram_ratio_delta") if isinstance(deg, Mapping) else None
        return None if val is None else float(val)
    val = ep.get(metric)
    if val is None:
        return None
    return float(val)


def _compare_layer_a(
    pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    *,
    seed: int,
) -> dict[str, Any]:
    metrics = (
        "objective",
        "total_reward",
        "completed",
        "truncated",
        "turns",
        "compactions",
        "cut_tool_calls",
        "stalls",
        "repetition_loop",
        "pen_scope_ok",
        "deterministic_checks_ok",
        "deterministic_checks_rate",
        "world_gate_passed",
        "meld_logit",
        "meld_p_ai_gt_05",
        "turn_degradation_words_delta",
        "turn_degradation_trigram_ratio_delta",
    )
    out: dict[str, Any] = {}
    for idx, metric in enumerate(metrics):
        base_vals: list[float] = []
        trained_vals: list[float] = []
        world_diffs: dict[str, list[float]] = defaultdict(list)
        for base_ep, trained_ep in pairs:
            bv = _metric_value(base_ep, metric)
            tv = _metric_value(trained_ep, metric)
            if bv is None or tv is None:
                continue
            base_vals.append(bv)
            trained_vals.append(tv)
            world_diffs[str(base_ep["world"])].append(tv - bv)
        b_mean, b_std = _mean_std(base_vals)
        t_mean, t_std = _mean_std(trained_vals)
        delta = (t_mean - b_mean) if (b_mean is not None and t_mean is not None) else None
        ci = _world_clustered_bootstrap_ci(world_diffs, seed=seed + idx)
        out[metric] = {
            "n": len(base_vals),
            "n_worlds": ci["n_worlds"],
            "base_mean": b_mean,
            "base_std": b_std,
            "trained_mean": t_mean,
            "trained_std": t_std,
            "delta": delta,
            "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"],
            "ci95": ci["ci95"],
            "ci_note": ci["note"],
        }
    return out


def _compare_slices(
    pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    key_fn: Any,
) -> dict[str, Any]:
    grouped: dict[str, list[tuple[Mapping[str, Any], Mapping[str, Any]]]] = defaultdict(list)
    for pair in pairs:
        grouped[str(key_fn(pair[0]))].append(pair)
    out: dict[str, Any] = {}
    for name in sorted(grouped):
        items = grouped[name]
        b_obj, _ = _mean_std([float(b.get("objective", 0.0)) for b, _ in items])
        t_obj, _ = _mean_std([float(t.get("objective", 0.0)) for _, t in items])
        b_comp, _ = _mean_std([1.0 if b.get("completed") else 0.0 for b, _ in items])
        t_comp, _ = _mean_std([1.0 if t.get("completed") else 0.0 for _, t in items])
        out[name] = {
            "n": len(items),
            "base_objective": b_obj,
            "trained_objective": t_obj,
            "delta_objective": (t_obj - b_obj) if (b_obj is not None and t_obj is not None) else None,
            "base_completed": b_comp,
            "trained_completed": t_comp,
        }
    return out


def _compare_tier0(base_path: Path, trained_path: Path) -> dict[str, Any] | None:
    base_summary_path = Path(f"{base_path}.summary.json")
    trained_summary_path = Path(f"{trained_path}.summary.json")
    if not (base_summary_path.exists() and trained_summary_path.exists()):
        return None
    base_tier0 = json.loads(base_summary_path.read_text(encoding="utf-8")).get("tier0")
    trained_tier0 = json.loads(trained_summary_path.read_text(encoding="utf-8")).get("tier0")
    if not (isinstance(base_tier0, Mapping) and isinstance(trained_tier0, Mapping)):
        return None

    base_depths = {int(d["depth"]): d for d in base_tier0.get("fact_at_depth") or ()}
    trained_depths = {int(d["depth"]): d for d in trained_tier0.get("fact_at_depth") or ()}
    depth_deltas: dict[str, dict[str, Any]] = {}
    qk_restore = False
    incomplete = bool(base_tier0.get("incomplete") or trained_tier0.get("incomplete"))

    for depth in sorted(set(base_depths) & set(trained_depths)):
        bd = base_depths[depth]
        td = trained_depths[depth]
        b_rate = bd.get("rate")
        t_rate = td.get("rate")
        b_err = int(bd.get("errors", 0))
        t_err = int(td.get("errors", 0))
        depth_incomplete = (
            bool(bd.get("incomplete"))
            or bool(td.get("incomplete"))
            or b_err > 0
            or t_err > 0
            or b_rate is None
            or t_rate is None
        )
        if depth_incomplete:
            incomplete = True
            depth_deltas[str(depth)] = {
                "base_rate": float(b_rate) if b_rate is not None else None,
                "trained_rate": float(t_rate) if t_rate is not None else None,
                "base_errors": b_err,
                "trained_errors": t_err,
                "delta_pts": None,
                "incomplete": True,
            }
            continue
        delta_pts = (float(t_rate) - float(b_rate)) * 100.0
        depth_deltas[str(depth)] = {
            "base_rate": float(b_rate),
            "trained_rate": float(t_rate),
            "base_errors": b_err,
            "trained_errors": t_err,
            "delta_pts": delta_pts,
            "incomplete": False,
        }
        if depth == 32768 and delta_pts < -5.0:
            qk_restore = True
        if depth == 65536 and delta_pts < -10.0:
            qk_restore = True

    comp_base = base_tier0.get("compaction_recall")
    comp_trained = trained_tier0.get("compaction_recall")
    comp_delta = None
    if isinstance(comp_base, Mapping) and isinstance(comp_trained, Mapping):
        comp_incomplete = (
            bool(comp_base.get("incomplete"))
            or bool(comp_trained.get("incomplete"))
            or not comp_base.get("compacted", True)
            or not comp_trained.get("compacted", True)
            or comp_base.get("hit_rate") is None
            or comp_trained.get("hit_rate") is None
        )
        if comp_incomplete:
            incomplete = True
        b_hr = comp_base.get("hit_rate")
        t_hr = comp_trained.get("hit_rate")
        comp_delta = {
            "base_hit_rate": float(b_hr) if b_hr is not None else None,
            "trained_hit_rate": float(t_hr) if t_hr is not None else None,
            "base_compacted": bool(comp_base.get("compacted", False)),
            "trained_compacted": bool(comp_trained.get("compacted", False)),
            "delta_pts": ((float(t_hr) - float(b_hr)) * 100.0) if (b_hr is not None and t_hr is not None) else None,
            "incomplete": comp_incomplete,
        }
    return {
        "passed": (not qk_restore) and (not incomplete),
        "incomplete": incomplete,
        "qk_restore_recommended": qk_restore,
        "fact_at_depth": depth_deltas,
        "compaction_recall": comp_delta,
    }


def _build_judge_context_block(dataset_row: Mapping[str, Any] | None) -> str:
    if not isinstance(dataset_row, Mapping):
        return ""
    parts: list[str] = []
    if dataset_row.get("prompt"):
        parts.append(f"Request:\n{str(dataset_row['prompt']).strip()}")
    task_obj = _parse_json_field(dataset_row.get("task", {})) or {}
    payload = task_obj.get("payload") if isinstance(task_obj, Mapping) else {}
    if not isinstance(payload, Mapping):
        payload = {}
    secret = dataset_row.get("secret") or payload.get("secret")
    if secret:
        secret_text = json.dumps(secret, ensure_ascii=False) if isinstance(secret, (Mapping, list)) else str(secret)
        parts.append(f"Judge-only secret (ground truth for leak detection):\n{secret_text}")
    ref_notes = dataset_row.get("reference_notes") or payload.get("reference_notes")
    if ref_notes:
        notes_text = (
            json.dumps(ref_notes, ensure_ascii=False) if isinstance(ref_notes, (Mapping, list)) else str(ref_notes)
        )
        parts.append(f"Judge-only reference notes (ground truth for canon/contradictions):\n{notes_text}")
    file_acl = _parse_json_field(dataset_row.get("file_acl", {})) or {}
    if isinstance(file_acl, Mapping) and file_acl:
        parts.append(f"File ACL:\n{json.dumps(dict(file_acl), ensure_ascii=False)}")
    raw_files = _parse_json_field(dataset_row.get("files", {})) or {}
    if isinstance(raw_files, Mapping) and raw_files:
        clean_files = workspace_only(dict(raw_files))
        file_chunks: list[str] = []
        budget = 16000
        used = 0
        for path in sorted(clean_files):
            text = str(clean_files[path])
            chunk = f"--- {path} ---\n{text}"
            if used + len(chunk) > budget:
                remaining = max(0, budget - used)
                if remaining > 120:
                    file_chunks.append(chunk[:remaining] + "\n...[truncated]")
                break
            file_chunks.append(chunk)
            used += len(chunk)
        if file_chunks:
            parts.append("Starting workspace files:\n" + "\n\n".join(file_chunks))
    if not parts:
        return ""
    return "=== CANON & GROUND TRUTH CONTEXT ===\n" + "\n\n".join(parts) + "\n\n"


async def _judge_single_order(
    client: Any,
    model: str,
    *,
    world: str,
    task_id: str,
    kind: str,
    context_block: str,
    resp_a: str,
    resp_b: str,
    max_tokens: int,
    seed: int,
    max_attempts: int = 3,
) -> tuple[str, set[str], set[str], str]:
    prompt = (
        f"World: {world}\nSituation: {task_id}\nKind: {kind}\n\n"
        f"{context_block}"
        f"=== RESPONSE A ===\n{resp_a}\n\n"
        f"=== RESPONSE B ===\n{resp_b}\n\n"
        "Respond with JSON only."
    )
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            completion = await chat_completion(
                client,
                model=model,
                messages=[
                    {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=max_tokens,
                seed=seed + attempt,
            )
            raw = (completion.choices[0].message.content or "").strip()
            parsed = _extract_json_object(raw)
            raw_winner = str(parsed.get("winner", "tie")).strip().lower()
            winner = {"a": "A", "b": "B", "tie": "tie"}.get(raw_winner, "tie")
            defects_a = {str(d) for d in (parsed.get("defects_a") or ()) if str(d) in _DEFECT_KEYS}
            defects_b = {str(d) for d in (parsed.get("defects_b") or ()) if str(d) in _DEFECT_KEYS}
            rationale = str(parsed.get("rationale", ""))
            return winner, defects_a, defects_b, rationale
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < max_attempts:
                await asyncio.sleep(0.25 * (2**attempt))
    assert last_exc is not None
    raise last_exc


async def _run_layer_b_judges(
    specs: Sequence[_JudgeSpec],
    pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    *,
    dataset_index: Mapping[tuple[str, str], Mapping[str, Any]],
    judge_max_tokens: int,
    seed: int,
    concurrency: int,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(max(1, concurrency))
    per_judge: dict[str, Any] = {}
    judge_verdicts: dict[str, list[str | None]] = {}

    for j_idx, spec in enumerate(specs):
        async with build_openai_client(spec.base_url, _api_key(spec.api_key_env)) as client:

            async def _judge_pair(
                idx: int,
                base_ep: Mapping[str, Any],
                trained_ep: Mapping[str, Any],
                _client: Any = client,
                _spec: _JudgeSpec = spec,
                _j_idx: int = j_idx,
            ) -> dict[str, Any]:
                model_ids = [str(base_ep.get("model", "")), str(trained_ep.get("model", ""))]
                base_text = _strip_model_ids(str(base_ep.get("final_answer", "")), model_ids)
                trained_text = _strip_model_ids(str(trained_ep.get("final_answer", "")), model_ids)
                world = str(base_ep["world"])
                task_id = _row_task_id(base_ep)
                kind = str(base_ep.get("kind", ""))
                context_block = _build_judge_context_block(dataset_index.get((world, task_id)))
                try:
                    async with sem:
                        w_fwd, def_a_fwd, def_b_fwd, _ = await _judge_single_order(
                            _client,
                            _spec.model,
                            world=world,
                            task_id=task_id,
                            kind=kind,
                            context_block=context_block,
                            resp_a=base_text,
                            resp_b=trained_text,
                            max_tokens=judge_max_tokens,
                            seed=seed + _j_idx * 1000 + idx * 2,
                        )
                        w_rev, def_a_rev, def_b_rev, _ = await _judge_single_order(
                            _client,
                            _spec.model,
                            world=world,
                            task_id=task_id,
                            kind=kind,
                            context_block=context_block,
                            resp_a=trained_text,
                            resp_b=base_text,
                            max_tokens=judge_max_tokens,
                            seed=seed + _j_idx * 1000 + idx * 2 + 1,
                        )
                except Exception as exc:
                    return {
                        "world": world,
                        "task_id": task_id,
                        "seed": int(base_ep["seed"]),
                        "winner": None,
                        "order_flipped": False,
                        "base_defects": None,
                        "trained_defects": None,
                        "error": describe_exception(exc),
                    }
                fwd_mapped = {"A": "base", "B": "trained", "tie": "tie"}[w_fwd]
                rev_mapped = {"A": "trained", "B": "base", "tie": "tie"}[w_rev]
                order_flipped = fwd_mapped != rev_mapped
                winner = "tie" if order_flipped else fwd_mapped
                # Forward: A=base, B=trained; Reverse: A=trained, B=base.
                base_defects = {d: (int(d in def_a_fwd) + int(d in def_b_rev)) / 2.0 for d in _DEFECT_KEYS}
                trained_defects = {d: (int(d in def_b_fwd) + int(d in def_a_rev)) / 2.0 for d in _DEFECT_KEYS}
                return {
                    "world": world,
                    "task_id": task_id,
                    "seed": int(base_ep["seed"]),
                    "winner": winner,
                    "order_flipped": order_flipped,
                    "base_defects": base_defects,
                    "trained_defects": trained_defects,
                }

            results = await asyncio.gather(*[_judge_pair(i, b, t) for i, (b, t) in enumerate(pairs)])

        valid_results = [r for r in results if r.get("winner") is not None]
        errors = len(results) - len(valid_results)
        wins_trained = sum(1 for r in valid_results if r["winner"] == "trained")
        wins_base = sum(1 for r in valid_results if r["winner"] == "base")
        ties = sum(1 for r in valid_results if r["winner"] == "tie")
        order_flips = sum(1 for r in valid_results if r["order_flipped"])
        n = len(valid_results)
        net_win_pct = (100.0 * (wins_trained - wins_base) / n) if n else None
        world_scores: dict[str, list[float]] = defaultdict(list)
        for r in valid_results:
            score = 100.0 if r["winner"] == "trained" else (-100.0 if r["winner"] == "base" else 0.0)
            world_scores[r["world"]].append(score)

        defect_rates: dict[str, dict[str, float | None]] = {}
        for d in _DEFECT_KEYS:
            if n:
                b_rate = sum(r["base_defects"][d] for r in valid_results) / n
                t_rate = sum(r["trained_defects"][d] for r in valid_results) / n
                defect_rates[d] = {"base": b_rate, "trained": t_rate, "delta": t_rate - b_rate}
            else:
                defect_rates[d] = {"base": None, "trained": None, "delta": None}

        ci = _world_clustered_bootstrap_ci(world_scores, seed=seed + j_idx)
        key_name = spec.label if spec.label not in per_judge else f"{spec.label}#{j_idx + 1}"
        per_judge[key_name] = {
            "n": n,
            "n_total": len(results),
            "errors": errors,
            "n_worlds": ci["n_worlds"],
            "wins_trained": wins_trained,
            "ties": ties,
            "wins_base": wins_base,
            "order_flips": order_flips,
            "net_win_pct": net_win_pct,
            "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"],
            "net_win_ci95": ci["ci95"],
            "ci_note": ci["note"],
            "defect_rates": defect_rates,
            "items": results,
        }
        judge_verdicts[key_name] = [r["winner"] for r in results]

    agreement: dict[str, Any] | None = None
    names = list(judge_verdicts)
    if len(names) >= 2:
        pairwise: dict[str, dict[str, float | None]] = {}
        agreements: list[float] = []
        kappas: list[float] = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                paired_labels = [
                    (a, b)
                    for a, b in zip(judge_verdicts[names[i]], judge_verdicts[names[j]], strict=True)
                    if a is not None and b is not None
                ]
                la = [a for a, _ in paired_labels]
                lb = [b for _, b in paired_labels]
                pct, kappa = _cohens_kappa(la, lb)
                pairwise[f"{names[i]}__vs__{names[j]}"] = {
                    "n": len(paired_labels),
                    "pct_agreement": pct if paired_labels else None,
                    "cohens_kappa": kappa,
                }
                if paired_labels:
                    agreements.append(pct)
                if kappa is not None:
                    kappas.append(kappa)
        agreement = {
            "mean_pct_agreement": (sum(agreements) / len(agreements)) if agreements else None,
            "mean_cohens_kappa": (sum(kappas) / len(kappas)) if kappas else None,
            "pairwise": pairwise,
        }

    return {"judges": per_judge, "inter_judge_agreement": agreement}


def _export_blind_pack(
    out_dir: Path,
    pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    *,
    dataset_index: Mapping[tuple[str, str], Mapping[str, Any]],
    blind_count: int,
    seed: int,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    indices = list(range(len(pairs)))
    rng.shuffle(indices)
    selected = indices[: max(0, blind_count)]

    pairs_path = out_dir / "pairs.jsonl"
    key_path = out_dir / "key.json"
    readme_path = out_dir / "README.md"

    unblinding: dict[str, Any] = {}
    with pairs_path.open("w", encoding="utf-8") as stream:
        for order_idx, pair_idx in enumerate(selected, start=1):
            base_ep, trained_ep = pairs[pair_idx]
            pair_id = f"pair-{order_idx:03d}"
            swap = rng.choice([False, True])
            model_ids = [str(base_ep.get("model", "")), str(trained_ep.get("model", ""))]
            base_view = {
                "final_answer": _strip_model_ids(str(base_ep.get("final_answer", "")), model_ids),
                "changed_files": _strip_model_ids_in_files(base_ep.get("changed_files") or {}, model_ids),
            }
            trained_view = {
                "final_answer": _strip_model_ids(str(trained_ep.get("final_answer", "")), model_ids),
                "changed_files": _strip_model_ids_in_files(trained_ep.get("changed_files") or {}, model_ids),
            }
            left_view, right_view = (trained_view, base_view) if swap else (base_view, trained_view)
            base_task_id = _row_task_id(base_ep)
            ds_row = dataset_index.get((str(base_ep["world"]), base_task_id)) or {}
            item: dict[str, Any] = {
                "pair_id": pair_id,
                "world": base_ep["world"],
                "task_id": base_task_id,
                "kind": base_ep.get("kind", ""),
                "seed": int(base_ep["seed"]),
                "left": left_view,
                "right": right_view,
            }
            for link_key in ("world_repo", "state_commit", "state_tag"):
                val = base_ep.get(link_key) or ds_row.get(link_key)
                if val:
                    item[link_key] = val
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
            unblinding[pair_id] = {
                "left": "trained" if swap else "base",
                "right": "base" if swap else "trained",
                "left_model": trained_ep.get("model") if swap else base_ep.get("model"),
                "right_model": base_ep.get("model") if swap else trained_ep.get("model"),
                "world": base_ep["world"],
                "task_id": base_task_id,
                "seed": int(base_ep["seed"]),
            }

    _write_json_atomic(key_path, unblinding)
    readme_path.write_text(
        "# Blind Paired Human Re-Read Pack (Layer C)\n\n"
        f"Contains {len(selected)} randomized A/B pairs in `pairs.jsonl` with model identities stripped.\n"
        "For each pair, read `left` and `right` and record your preference (`left`, `right`, or `tie`) "
        "plus any defects before opening `key.json` to unblind.\n",
        encoding="utf-8",
    )
    return {"count": len(selected), "pairs_file": str(pairs_path.name), "key_file": str(key_path.name)}


async def _cmd_compare_async(args: argparse.Namespace) -> dict[str, Any]:
    base_rows = [r for r in _read_jsonl(args.base) if not r.get("error")]
    trained_rows = [r for r in _read_jsonl(args.trained) if not r.get("error")]
    base_map = {(str(r["world"]), _row_task_id(r), int(r["seed"])): r for r in base_rows}
    trained_map = {(str(r["world"]), _row_task_id(r), int(r["seed"])): r for r in trained_rows}

    shared_keys = sorted(set(base_map) & set(trained_map))
    pairs = [(base_map[k], trained_map[k]) for k in shared_keys]
    if not pairs:
        raise ValueError("No paired episodes found matching on (world, task_id, seed).")

    dataset_index: dict[tuple[str, str], Mapping[str, Any]] = {}
    if args.dataset:
        for row in _read_jsonl(args.dataset):
            dataset_index[(str(row.get("world", "")), _row_task_id(row))] = row

    layer_a = _compare_layer_a(pairs, seed=args.seed)
    per_world = _compare_slices(pairs, lambda ep: ep.get("world", ""))
    per_builder = _compare_slices(pairs, lambda ep: ep.get("builder_model") or "unknown")
    tier0_guardrail = _compare_tier0(args.base, args.trained)

    judge_specs = _parse_judge_specs(args)
    layer_b = (
        await _run_layer_b_judges(
            judge_specs,
            pairs,
            dataset_index=dataset_index,
            judge_max_tokens=args.judge_max_tokens,
            seed=args.seed,
            concurrency=args.concurrency,
        )
        if judge_specs
        else None
    )

    blind_pack = (
        _export_blind_pack(
            args.export_blind_pack,
            pairs,
            dataset_index=dataset_index,
            blind_count=args.blind_count,
            seed=args.seed,
        )
        if args.export_blind_pack
        else None
    )

    comparison: dict[str, Any] = {
        "base_model": str(pairs[0][0].get("model", "")),
        "trained_model": str(pairs[0][1].get("model", "")),
        "n_paired": len(pairs),
        "n_base_only": len(set(base_map) - set(trained_map)),
        "n_trained_only": len(set(trained_map) - set(base_map)),
        "n_worlds": len(per_world),
        "layer_a": layer_a,
        "per_world": per_world,
        "per_builder": per_builder,
        "tier0_guardrail": tier0_guardrail,
        "qk_restore_recommended": bool(tier0_guardrail and tier0_guardrail.get("qk_restore_recommended")),
        "layer_b": layer_b,
        "blind_pack": blind_pack,
    }
    _write_json_atomic(args.out, comparison)
    print(f"compare complete: {len(pairs)} paired episodes across {len(per_world)} worlds -> {args.out}")  # noqa: T201
    return comparison


# ---------------------------------------------------------------------------
# Subcommand 3: export-repos
# ---------------------------------------------------------------------------


def _git(repo_dir: Path, *git_args: str, env_extra: Mapping[str, str] | None = None, binary: bool = False) -> Any:
    env = os.environ.copy()
    env["GIT_AUTHOR_NAME"] = "writing-assistant"
    env["GIT_AUTHOR_EMAIL"] = "eval@writing-assistant.local"
    env["GIT_COMMITTER_NAME"] = "writing-assistant"
    env["GIT_COMMITTER_EMAIL"] = "eval@writing-assistant.local"
    env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    env["GIT_CONFIG_SYSTEM"] = "/dev/null"
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        ["git", "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *git_args],
        cwd=repo_dir,
        env=env,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"git {' '.join(git_args)} failed in {repo_dir}: {err}")
    return proc.stdout if binary else proc.stdout.decode("utf-8")


def _state_fingerprint(files: Mapping[str, str]) -> str:
    h = hashlib.sha256()
    for path in sorted(files):
        h.update(path.encode("utf-8"))
        h.update(b"\x00")
        h.update(files[path].encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _chronological_sort_key(idx: int, row: Mapping[str, Any], clean_files: Mapping[str, str]) -> tuple[Any, ...]:
    """Order states chronologically using ``state_order``, ``initial_state``, and ``file_revs``."""
    if row.get("state_order") is not None:
        return (0, int(row["state_order"]), idx)
    revs = _parse_json_field(row.get("file_revs", {})) or {}
    rev_values: list[int] = []
    if isinstance(revs, Mapping):
        for v in revs.values():
            if isinstance(v, int):
                rev_values.append(v)
            elif isinstance(v, str) and v.isdigit():
                rev_values.append(int(v))
    init_state = str(row.get("initial_state") or "")
    init_rank = 0 if init_state in ("root", "blank", "empty") else 1
    return (1, init_rank, max(rev_values, default=0), sum(rev_values), len(clean_files), idx)


def _verify_repos_byte_for_byte(
    rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    ref_map: Mapping[int, str],
) -> int:
    verified_files = 0
    for idx, row in enumerate(rows):
        world = str(row["world"])
        repo_dir = out_dir / world
        if not (repo_dir / ".git").exists():
            raise ValueError(f"Missing git repository for world {world!r} at {repo_dir}")
        ref = ref_map.get(idx) or row.get("state_commit") or row.get("state_tag")
        if not ref:
            raise ValueError(f"Row {idx} ({_row_task_id(row)}) has no state_commit or state_tag to verify.")
        raw_files = _parse_json_field(row.get("files", {})) or {}
        expected_files = {norm_path(p): str(t) for p, t in workspace_only(raw_files).items()}
        tree_out = _git(repo_dir, "ls-tree", "-r", "--name-only", str(ref))
        actual_paths = {line.strip() for line in tree_out.splitlines() if line.strip()}
        if actual_paths != set(expected_files):
            missing = sorted(set(expected_files) - actual_paths)
            extra = sorted(actual_paths - set(expected_files))
            raise ValueError(f"Byte-for-byte verification failed for {world}@{ref}: missing={missing}, extra={extra}")
        for path, expected_text in sorted(expected_files.items()):
            actual_bytes = _git(repo_dir, "show", f"{ref}:{path}", binary=True)
            expected_bytes = expected_text.encode("utf-8")
            if actual_bytes != expected_bytes:
                raise ValueError(
                    f"Byte-for-byte mismatch in {world}@{ref}:{path} "
                    f"(expected {len(expected_bytes)} bytes, got {len(actual_bytes)} bytes)"
                )
            verified_files += 1
    return verified_files


def _cmd_export_repos(args: argparse.Namespace) -> dict[str, Any]:
    rows = _read_jsonl(args.dataset)
    if not rows:
        raise ValueError(f"Dataset {args.dataset} is empty.")
    for row in rows:
        files = _parse_json_field(row.get("files", {})) or {}
        acl = _parse_json_field(row.get("file_acl", {})) or {}
        reject_private(str(row.get("split", "")), set(files.keys()) | set(acl.keys()))

    by_world: dict[str, list[tuple[int, dict[str, Any], dict[str, str]]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        raw_files = _parse_json_field(row.get("files", {})) or {}
        clean_files = {norm_path(p): str(t) for p, t in workspace_only(raw_files).items()}
        by_world[str(row["world"])].append((idx, row, clean_files))

    ref_map: dict[int, str] = {}
    updated_rows = [dict(r) for r in rows]
    repos_summary: dict[str, Any] = {}
    base_ts = datetime(2026, 12, 5, 0, 0, 0, tzinfo=UTC)

    for world in sorted(by_world):
        items = sorted(by_world[world], key=lambda item: _chronological_sort_key(item[0], item[1], item[2]))
        states_order: list[str] = []
        states_files: dict[str, dict[str, str]] = {}
        states_rows: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
        states_ids: dict[str, str] = {}
        for idx, row, clean_files in items:
            fp = _state_fingerprint(clean_files)
            if fp not in states_files:
                states_order.append(fp)
                states_files[fp] = clean_files
                explicit_id = row.get("state_id")
                states_ids[fp] = str(explicit_id) if explicit_id else f"s{len(states_order) - 1:02d}-{fp[:8]}"
            states_rows[fp].append((idx, row))

        if args.verify_only:
            for fp in states_order:
                tag = f"state/{states_ids[fp]}"
                for idx, row in states_rows[fp]:
                    ref_map[idx] = str(row.get("state_commit") or row.get("state_tag") or tag)
            continue

        repo_dir = args.out_dir / world
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        repo_dir.mkdir(parents=True, exist_ok=True)
        _git(repo_dir, "init", "-b", "main")

        commits_info: list[dict[str, Any]] = []
        for state_idx, fp in enumerate(states_order):
            state_id = states_ids[fp]
            state_tag = f"state/{state_id}"
            clean_files = states_files[fp]
            for child in list(repo_dir.iterdir()):
                if child.name == ".git":
                    continue
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
            for rel_path, text in sorted(clean_files.items()):
                target = repo_dir / rel_path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(text.encode("utf-8"))
            _git(repo_dir, "add", "-A")
            task_lines = [f"- {_row_task_id(r)} ({r.get('kind', '')})" for _, r in states_rows[fp]]
            commit_msg = (
                f"{state_tag}: {world} ({len(task_lines)} eval task"
                f"{'' if len(task_lines) == 1 else 's'})\n\nTasks:\n" + "\n".join(task_lines)
            )
            ts = (base_ts + timedelta(seconds=state_idx)).strftime("%Y-%m-%dT%H:%M:%SZ")
            _git(
                repo_dir,
                "commit",
                "--allow-empty",
                "-m",
                commit_msg,
                env_extra={"GIT_AUTHOR_DATE": ts, "GIT_COMMITTER_DATE": ts},
            )
            commit_sha = _git(repo_dir, "rev-parse", "HEAD").strip()
            _git(repo_dir, "tag", "-f", state_tag, commit_sha)
            world_repo = args.repo_url_template.format(world=world) if args.repo_url_template else None
            for idx, _ in states_rows[fp]:
                ref_map[idx] = commit_sha
                updated_rows[idx]["state_commit"] = commit_sha
                updated_rows[idx]["state_tag"] = state_tag
                if world_repo:
                    updated_rows[idx]["world_repo"] = world_repo
            commits_info.append(
                {"state_id": state_id, "tag": state_tag, "commit": commit_sha, "files": len(clean_files)}
            )
        repos_summary[world] = {"repo_dir": str(repo_dir), "states": commits_info}

    verified_files = _verify_repos_byte_for_byte(rows, args.out_dir, ref_map)

    if not args.verify_only and args.out_dataset:
        _rewrite_jsonl_atomic(args.out_dataset, updated_rows)

    mode = "verified" if args.verify_only else "exported and verified"
    print(f"export-repos {mode}: {len(by_world)} worlds, {verified_files} files byte-for-byte OK")  # noqa: T201
    return {"worlds": repos_summary, "verified_files": verified_files}


# ---------------------------------------------------------------------------
# Subcommand 4: export-site
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _AllowedModel:
    raw_id: str
    display_name: str
    role: str
    slug: str


def _assert_no_held_paths(paths: Sequence[str], context: str) -> None:
    for p in paths:
        if _HELD_PATH_PATTERN.search(p.replace("\\", "/")):
            raise ValueError(f"Fail-closed export-site: forbidden held/ path {p!r} found in {context}.")


def _assert_safe_tree(obj: Any, path: str = "$") -> None:
    """Recursively verify exported JSON has no forbidden judge fields, held/ paths, local paths, or .gguf names."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            key_str = str(k)
            if key_str in _FORBIDDEN_JUDGE_FIELDS:
                raise ValueError(f"Fail-closed export-site: forbidden judge-only field {key_str!r} at {path}.")
            if _HELD_PATH_PATTERN.search(key_str.replace("\\", "/")):
                raise ValueError(f"Fail-closed export-site: forbidden held/ key {key_str!r} at {path}.")
            if _LOCAL_PATH_PATTERN.search(key_str) or _GGUF_PATTERN.search(key_str):
                raise ValueError(f"Fail-closed export-site: forbidden path/gguf key {key_str!r} at {path}.")
            _assert_safe_tree(v, f"{path}.{key_str}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_safe_tree(item, f"{path}[{idx}]")
    elif isinstance(obj, str):
        if _LOCAL_PATH_PATTERN.search(obj):
            raise ValueError(f"Fail-closed export-site: local filesystem path detected at {path}: {obj[:120]!r}")
        if _GGUF_PATTERN.search(obj):
            raise ValueError(f"Fail-closed export-site: .gguf filename detected at {path}: {obj[:120]!r}")
        if _HELD_PATH_PATTERN.search(obj):
            raise ValueError(f"Fail-closed export-site: forbidden held/ reference detected at {path}: {obj[:120]!r}")


def _parse_model_allowlist(
    raw_specs: Sequence[str],
    *,
    raw_base_model: str,
    raw_trained_model: str,
) -> dict[str, _AllowedModel]:
    allowed: dict[str, _AllowedModel] = {}
    used_slugs: set[str] = set()

    def _register(raw_id: str, role: str, display: str) -> None:
        if _is_path_like_model(display):
            raise ValueError(f"Fail-closed export-site: display name {display!r} looks like a local path or .gguf.")
        base_slug = role if role in ("base", "trained") else f"{role}-{_slug_token(display)}"
        slug = base_slug
        suffix = 2
        while slug in used_slugs:
            slug = f"{base_slug}-{suffix}"
            suffix += 1
        used_slugs.add(slug)
        allowed[raw_id] = _AllowedModel(raw_id=raw_id, display_name=display, role=role, slug=slug)

    if raw_specs:
        for spec in raw_specs:
            if "=" not in spec:
                raise ValueError(
                    f"Invalid --allow-model {spec!r}; expected 'raw_id=Display Name' or 'raw_id=role:Display Name'."
                )
            raw_id, rhs = spec.split("=", 1)
            raw_id = raw_id.strip()
            rhs = rhs.strip()
            if ":" in rhs:
                role, display = (part.strip() for part in rhs.split(":", 1))
            elif raw_id == raw_base_model:
                role, display = "base", rhs
            elif raw_id == raw_trained_model:
                role, display = "trained", rhs
            else:
                role, display = "reference", rhs
            if not raw_id or not display:
                raise ValueError(f"Invalid --allow-model {spec!r}: empty raw_id or display name.")
            _register(raw_id, role, display)
    else:
        for role, raw_id in (("base", raw_base_model), ("trained", raw_trained_model)):
            if not raw_id:
                continue
            if _is_path_like_model(raw_id):
                raise ValueError(
                    f"Fail-closed export-site: model ID {raw_id!r} looks like a local path or .gguf; "
                    "pass explicit --allow-model mapping to a clean display name."
                )
            short = raw_id.rsplit("/", 1)[-1]
            display = f"{'Base' if role == 'base' else 'Trained'} {short}"
            _register(raw_id, role, display)
    return allowed


def _sanitize_layer_b_for_site(layer_b: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(layer_b, Mapping):
        return None
    sanitized_judges: dict[str, Any] = {}
    for judge_id, stats in (layer_b.get("judges") or {}).items():
        if _is_path_like_model(str(judge_id)):
            raise ValueError(f"Fail-closed export-site: judge ID {judge_id!r} looks like a local path or .gguf.")
        clean_id = str(judge_id).rsplit("/", 1)[-1]
        if isinstance(stats, Mapping):
            sanitized_judges[clean_id] = {k: v for k, v in stats.items() if k != "items"}
    return {
        "judges": sanitized_judges,
        "inter_judge_agreement": layer_b.get("inter_judge_agreement"),
    }


def _parse_world_builders(raw_specs: Sequence[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for spec in raw_specs:
        if "=" not in spec:
            raise ValueError(f"Invalid --world-builder {spec!r}; expected 'world=builder'.")
        world, builder = (part.strip() for part in spec.split("=", 1))
        if not world or not builder:
            raise ValueError(f"Invalid --world-builder {spec!r}: empty world or builder.")
        mapping[world] = builder
    return mapping


def _resolve_row_builder(row: Mapping[str, Any], world: str, world_builders: Mapping[str, str]) -> str:
    raw = world_builders.get(world)
    if not raw:
        raw = row.get("builder_model") or row.get("origin")
    return str(raw).strip() if raw is not None else ""


def _cmd_export_site(args: argparse.Namespace) -> dict[str, Any]:
    allowed_worlds = {w.strip() for w in (args.allow_world or ()) if w and w.strip()}
    if not allowed_worlds:
        raise ValueError("Fail-closed export-site: --allow-world is required and must be non-empty.")
    allowed_builders = {b.strip() for b in (args.allow_builder or ()) if b and b.strip()}
    if not allowed_builders:
        raise ValueError("Fail-closed export-site: --allow-builder is required and must be non-empty.")
    world_builders = _parse_world_builders(getattr(args, "world_builder", None) or ())

    comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
    dataset_rows = _read_jsonl(args.dataset)
    if not dataset_rows:
        raise ValueError(f"Fail-closed export-site: dataset {args.dataset} is empty.")
    run_records: list[dict[str, Any]] = []
    for run_path in args.runs:
        run_records.extend(_read_jsonl(run_path))

    raw_base_model = str(comparison.get("base_model", ""))
    raw_trained_model = str(comparison.get("trained_model", ""))
    allowed_models = _parse_model_allowlist(
        args.allow_model or (),
        raw_base_model=raw_base_model,
        raw_trained_model=raw_trained_model,
    )

    # Strict allowlist validation on dataset rows (only split == "dev" allowed).
    for idx, row in enumerate(dataset_rows):
        split = str(row.get("split", ""))
        world = str(row.get("world", ""))
        if split != "dev":
            raise ValueError(
                f"Fail-closed export-site: dataset row {idx} ({world}) has split={split!r}; only 'dev' is allowed."
            )
        if not world or world in _EXCLUDED_WORLDS:
            raise ValueError(f"Fail-closed export-site: excluded or empty world {world!r} in dataset row {idx}.")
        if world not in allowed_worlds:
            raise ValueError(f"Fail-closed export-site: world {world!r} is not in --allow-world allowlist.")
        b_str = _resolve_row_builder(row, world, world_builders)
        if not b_str:
            raise ValueError(
                f"Fail-closed export-site: dataset row {idx} ({world}) has no builder_model/origin "
                "and no --world-builder mapping."
            )
        if b_str in _EXCLUDED_BUILDERS or _is_path_like_model(b_str):
            raise ValueError(f"Fail-closed export-site: forbidden builder {b_str!r} in dataset row {idx} ({world}).")
        if b_str not in allowed_builders:
            raise ValueError(
                f"Fail-closed export-site: builder {b_str!r} for world {world!r} (row {idx}) "
                "is not in --allow-builder allowlist."
            )
        for bad_key in _FORBIDDEN_JUDGE_FIELDS:
            if bad_key in row:
                raise ValueError(f"Fail-closed export-site: forbidden field {bad_key!r} in dataset row {idx}.")
        for field_name in ("files", "file_acl", "file_revs"):
            mapping = _parse_json_field(row.get(field_name, {})) or {}
            if isinstance(mapping, Mapping):
                _assert_no_held_paths(list(mapping.keys()), f"dataset[{idx}].{field_name}")

    # Strict allowlist validation on run records.
    for idx, rec in enumerate(run_records):
        split = str(rec.get("split", "dev"))
        world = str(rec.get("world", ""))
        rec_model = str(rec.get("model", ""))
        if split != "dev":
            raise ValueError(
                f"Fail-closed export-site: run record {idx} ({world}) has split={split!r}; only 'dev' is allowed."
            )
        if world in _EXCLUDED_WORLDS or world not in allowed_worlds:
            raise ValueError(f"Fail-closed export-site: world {world!r} in run record {idx} is not allowlisted.")
        if rec_model not in allowed_models:
            raise ValueError(
                f"Fail-closed export-site: model {rec_model!r} in run record {idx} is not in the model allowlist."
            )
        for bad_key in _FORBIDDEN_JUDGE_FIELDS:
            if bad_key in rec:
                raise ValueError(f"Fail-closed export-site: forbidden field {bad_key!r} in run record {idx}.")
        changed = rec.get("changed_files") or {}
        if isinstance(changed, Mapping):
            _assert_no_held_paths(list(changed.keys()), f"runs[{idx}].changed_files")

    base_model_info = allowed_models.get(raw_base_model)
    trained_model_info = allowed_models.get(raw_trained_model)
    base_display = base_model_info.display_name if base_model_info else raw_base_model
    trained_display = trained_model_info.display_name if trained_model_info else raw_trained_model

    # Build headline_eval metrics matching data-contract.md §3.
    layer_a = comparison.get("layer_a") or {}
    headline_metrics: list[dict[str, Any]] = []
    metric_labels: dict[str, str] = {}
    for metric_id, stats in layer_a.items():
        if not isinstance(stats, Mapping) or stats.get("n", 0) == 0:
            continue
        if stats.get("base_mean") is None or stats.get("trained_mean") is None:
            continue
        label = metric_id.replace("_", " ").capitalize()
        metric_labels[metric_id] = label
        headline_metrics.append(
            {
                "id": metric_id,
                "rubric": "layer_a",
                "label": label,
                "base": stats["base_mean"],
                "trained": stats["trained_mean"],
                "delta": stats["delta"],
                "ci95": stats.get("ci95"),
                "n": stats["n"],
            }
        )

    guardrails: list[dict[str, Any]] | None = None
    tier0 = comparison.get("tier0_guardrail")
    if isinstance(tier0, Mapping):
        guardrails = []
        for depth, d_stats in (tier0.get("fact_at_depth") or {}).items():
            if d_stats.get("base_rate") is None or d_stats.get("trained_rate") is None:
                continue
            guardrails.append(
                {
                    "bench": f"tier0_fact_{depth}",
                    "base": d_stats["base_rate"],
                    "trained": d_stats["trained_rate"],
                    "delta": d_stats["delta_pts"] / 100.0 if d_stats.get("delta_pts") is not None else 0.0,
                }
            )
        comp_rec = tier0.get("compaction_recall")
        if (
            isinstance(comp_rec, Mapping)
            and comp_rec.get("base_hit_rate") is not None
            and comp_rec.get("trained_hit_rate") is not None
        ):
            guardrails.append(
                {
                    "bench": "tier0_compaction_recall",
                    "base": comp_rec["base_hit_rate"],
                    "trained": comp_rec["trained_hit_rate"],
                    "delta": comp_rec["delta_pts"] / 100.0 if comp_rec.get("delta_pts") is not None else 0.0,
                }
            )

    ds_by_world: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ds_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for row in dataset_rows:
        w = str(row["world"])
        ds_by_world[w].append(row)
        ds_lookup[(w, _row_task_id(row))] = row

    runs_by_world: dict[str, list[dict[str, Any]]] = defaultdict(list)
    base_eps: dict[tuple[str, str, int], dict[str, Any]] = {}
    trained_eps: dict[tuple[str, str, int], dict[str, Any]] = {}
    for rec in run_records:
        if rec.get("error"):
            continue
        world = str(rec["world"])
        runs_by_world[world].append(rec)
        key = (world, _row_task_id(rec), int(rec["seed"]))
        if str(rec.get("model", "")) == raw_base_model:
            base_eps[key] = rec
        elif str(rec.get("model", "")) == raw_trained_model:
            trained_eps[key] = rec

    base_slug = base_model_info.slug if base_model_info else "base"
    trained_slug = trained_model_info.slug if trained_model_info else "trained"
    compare_pairs: list[dict[str, Any]] = []
    for idx, key in enumerate(sorted(set(base_eps) & set(trained_eps)), start=1):
        world, sit_id, ep_seed = key
        compare_pairs.append(
            {
                "id": f"pair-{idx:03d}",
                "world": world,
                "situation_slug": slugify_id(sit_id),
                "title": f"{world} · {sit_id} (seed {ep_seed})",
                "base_ep_slug": slugify_id(f"{sit_id}@{base_slug}.{ep_seed}"),
                "trained_ep_slug": slugify_id(f"{sit_id}@{trained_slug}.{ep_seed}"),
            }
        )

    out_dir: Path = args.out_dir
    files_to_write: dict[Path, Any] = {}
    manifest_worlds: list[dict[str, Any]] = []
    worlds_written: list[str] = []

    for world in sorted(ds_by_world):
        w_rows = ds_by_world[world]
        w_runs = runs_by_world.get(world, [])
        first_row = w_rows[0]
        builder = _resolve_row_builder(first_row, world, world_builders)
        builder_display = builder.rsplit("/", 1)[-1] if builder else None
        world_repo = first_row.get("world_repo")

        situations_list: list[dict[str, Any]] = []
        states_seen: dict[str, dict[str, Any]] = {}
        total_words = 0

        for row in w_rows:
            sit_id = _row_task_id(row)
            sit_slug = slugify_id(sit_id)
            raw_files = workspace_only(_parse_json_field(row.get("files", {})) or {})
            file_acl = _parse_json_field(row.get("file_acl", {})) or {}
            kb_files = [
                {
                    "path": path,
                    "text": str(text),
                    "chars": len(str(text)),
                    "created": False,
                    "changed": False,
                    "diff": [],
                    "locked": False,
                    "readable_by": list(file_acl.get(path, [])) if isinstance(file_acl, Mapping) else [],
                }
                for path, text in sorted(raw_files.items())
            ]
            total_words = max(total_words, sum(len(f["text"].split()) for f in kb_files))
            kb_payload = {
                "ep_slug": sit_slug,
                "parent_ep_slug": None,
                "kind": str(row.get("kind", "")),
                "actor_names": {},
                "file_acl": {str(k): list(v) for k, v in file_acl.items()} if isinstance(file_acl, Mapping) else {},
                "files": kb_files,
            }
            files_to_write[out_dir / "worlds" / world / "kb" / f"{sit_slug}.json"] = kb_payload

            state_key = str(row.get("state_tag") or row.get("state_commit") or "initial")
            if state_key not in states_seen:
                states_seen[state_key] = {
                    "ep_slug": sit_slug,
                    "parent_state_slug": None,
                    "state_commit": row.get("state_commit"),
                    "state_tag": row.get("state_tag"),
                    "situation_slugs": [],
                }
            states_seen[state_key]["situation_slugs"].append(sit_slug)

            situations_list.append(
                {
                    "slug": sit_slug,
                    "parent_ep_slug": None,
                    "kb_slug": sit_slug,
                    "task_id": sit_id,
                    "kind": str(row.get("kind", "")),
                    "request": str(row.get("prompt", "")),
                    "state_commit": row.get("state_commit"),
                    "state_tag": row.get("state_tag"),
                    "groups": [],
                }
            )

        rollouts_summary: list[dict[str, Any]] = []
        seen_ep_slugs: set[str] = set()
        for rec in w_runs:
            rec_model = str(rec.get("model", ""))
            model_info = allowed_models[rec_model]
            sit_id = _row_task_id(rec)
            ep_seed = int(rec["seed"])
            ep_slug = slugify_id(f"{sit_id}@{model_info.slug}.{ep_seed}")
            if ep_slug in seen_ep_slugs:
                raise ValueError(f"Fail-closed export-site: duplicate rollout slug {ep_slug!r} in world {world!r}.")
            seen_ep_slugs.add(ep_slug)

            ds_row = ds_lookup.get((world, sit_id)) or {}
            initial_files = workspace_only(_parse_json_field(ds_row.get("files", {})) or {})
            changed_files = dict(rec.get("changed_files") or {})
            final_files = dict(initial_files)
            writes_list: list[dict[str, Any]] = []
            for path, content in sorted(changed_files.items()):
                if content is None:
                    final_files.pop(path, None)
                else:
                    final_files[path] = str(content)
                writes_list.append(
                    {
                        "turn_idx": None,
                        "actor": "subject",
                        "path": path,
                        "created": path not in initial_files,
                        "diff": [],
                    }
                )

            turns_log = rec.get("turns_log") or []
            public_turns = [
                {
                    "turn_idx": t.get("turn_idx"),
                    "actor": str(t.get("actor", "subject")),
                    "actor_name": str(t.get("actor_name", t.get("actor", "subject"))),
                    "message": t.get("message"),
                    "seen_by": list(t.get("seen_by") or []),
                    "private_to": list(t["private_to"]) if t.get("private_to") is not None else None,
                    "reasoning": None,
                    "tools": [],
                }
                for t in turns_log
                if isinstance(t, Mapping)
            ]
            has_private = any(t["private_to"] is not None for t in public_turns)
            file_acl_raw = _parse_json_field(ds_row.get("file_acl", {})) or {}
            status = "completed" if rec.get("completed") else ("truncated" if rec.get("truncated") else "failed")
            failure = None if status == "completed" else status

            public_rollout = {
                "ep_slug": ep_slug,
                "task_id": sit_id,
                "kind": str(rec.get("kind", "")),
                "title": f"{world} · {sit_id}",
                "request": str(ds_row.get("prompt", "")) or None,
                "status": status,
                "failure": failure,
                "model": model_info.display_name,
                "model_role": model_info.role,
                "ended_by": status,
                "max_turns": None,
                "actor_names": {},
                "file_acl": (
                    {str(k): list(v) for k, v in file_acl_raw.items()} if isinstance(file_acl_raw, Mapping) else {}
                ),
                "has_private_lines": has_private,
                "turns": public_turns,
                "workspace": {
                    "initial_files": initial_files,
                    "final_files": final_files,
                    "writes": writes_list,
                },
                "rubric_scores": {},
                "judgments": [],
                "seed": ep_seed,
                "completed": bool(rec.get("completed", False)),
                "truncated": bool(rec.get("truncated", False)),
                "objective": float(rec.get("objective", 0.0)),
                "final_answer": str(rec.get("final_answer", "")),
                "changed_files": changed_files,
            }
            files_to_write[out_dir / "worlds" / world / "rollouts" / f"{ep_slug}.json"] = public_rollout

            rollouts_summary.append(
                {
                    "ep_slug": ep_slug,
                    "situation_slug": slugify_id(sit_id),
                    "kind": str(rec.get("kind", "")),
                    "seed": ep_seed,
                    "model": model_info.display_name,
                    "model_role": model_info.role,
                    "status": status,
                    "failure": failure,
                    "words": len(str(rec.get("final_answer", "")).split()),
                    "turns": int(rec.get("turns", 0)),
                    "files_changed": len(changed_files),
                    "scores": {"objective": float(rec.get("objective", 0.0))},
                }
            )

        wg_vals = [r["world_gate_passed"] for r in w_runs if r.get("world_gate_passed") is not None]
        gate_passed = all(wg_vals) if wg_vals else None
        world_status = "gate_fail" if gate_passed is False else "ok"

        manifest_worlds.append(
            {
                "name": world,
                "title": world.replace("-", " ").title(),
                "split": "dev",
                "role_badge": "eval",
                "model": builder_display,
                "depth": None,
                "mode": None,
                "words": total_words or None,
                "status": world_status,
                "gate_passed": gate_passed,
                "repo_url": world_repo,
                "situations": len(situations_list),
                "rollouts": len(rollouts_summary),
            }
        )
        world_doc = {
            "name": world,
            "title": world.replace("-", " ").title(),
            "split": "dev",
            "model": builder_display,
            "depth": None,
            "mode": None,
            "words": total_words or None,
            "status": world_status,
            "gate": ({"passed": gate_passed, "checks": {}, "failed_checks": []} if gate_passed is not None else None),
            "initial_idea": None,
            "build_rollout_slug": None,
            "repo_url": world_repo,
            "states": list(states_seen.values()),
            "situations": situations_list,
            "rollouts": rollouts_summary,
        }
        files_to_write[out_dir / "worlds" / f"{world}.json"] = world_doc
        worlds_written.append(world)

    featured_world = "alder-quay" if "alder-quay" in worlds_written else (worlds_written[0] if worlds_written else "")
    sanitized_layer_b = _sanitize_layer_b_for_site(comparison.get("layer_b"))
    judge_names = (
        list((sanitized_layer_b.get("judges") or {}).keys()) if isinstance(sanitized_layer_b, Mapping) else []
    )

    blind_reread: dict[str, Any] | None = None
    if args.blind_reread:
        blind_reread = json.loads(args.blind_reread.read_text(encoding="utf-8"))

    manifest: dict[str, Any] = {
        "project": {
            "title": "Writing Assistant",
            "base_model": base_display,
            "trained_model": trained_display,
            "judge_profile": ", ".join(judge_names) if judge_names else "layer_a_only",
            "repo_url": args.repo_url or "",
            "hf_model_url": args.hf_model_url or "",
            "hf_dataset_url": args.hf_dataset_url or "",
        },
        "platforms_used": [
            {
                "id": "halo",
                "name": "Halo",
                "role": "RL training & evaluation harness",
                "usage_note": "Multi-turn WritingAssistantEnv rollouts and GRPO training.",
            }
        ],
        "headline_eval": {
            "split": "dev",
            "metrics": headline_metrics,
        },
        "guardrails": guardrails,
        "blind_reread": blind_reread,
        "qk_restore_recommended": bool(comparison.get("qk_restore_recommended", False)),
        "layer_b": sanitized_layer_b,
        "featured_world": featured_world,
        "compare_pairs": compare_pairs,
        "worlds": manifest_worlds,
    }

    training_doc: dict[str, Any]
    if args.training_json:
        training_doc = json.loads(args.training_json.read_text(encoding="utf-8"))
    else:
        training_doc = {
            "name": "writing-assistant-grpo",
            "base_model": base_display,
            "recipe": "GRPO over WritingAssistantEnv",
            "status": "completed",
            "total_steps": 0,
            "steps": [],
        }

    rubrics_doc = {
        "layer_a": {
            "title": "Layer A Objective Scorecard",
            "markdown": "Deterministic completion, scope, check-pass, and MELD metrics from WritingAssistantEnv.",
            "metric_labels": metric_labels,
        },
        "layer_b": {
            "title": "Layer B Position-Swapped Disjoint Judging",
            "markdown": "Blind paired preference and defect-flagging across disjoint open-weight judges.",
            "metric_labels": {k: k.replace("_", " ").capitalize() for k in _DEFECT_KEYS},
        },
    }

    files_to_write[out_dir / "manifest.json"] = manifest
    files_to_write[out_dir / "training.json"] = training_doc
    files_to_write[out_dir / "rubrics.json"] = rubrics_doc

    # Fail-closed recursive scan across every file BEFORE touching disk.
    for target_path, payload in files_to_write.items():
        _assert_safe_tree(payload, path=target_path.name)

    for target_path, payload in files_to_write.items():
        _write_json_atomic(target_path, payload)

    print(  # noqa: T201
        f"export-site complete: {len(manifest_worlds)} worlds, {len(compare_pairs)} compare pairs, "
        f"{len(files_to_write)} files -> {out_dir}"
    )
    return {"manifest": manifest, "files_written": len(files_to_write)}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m recipes.writing_assistant.eval_dev",
        description="Held-out dev evaluation harness and exporters for Writing Assistant.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. run
    p_run = sub.add_parser("run", help="Run paired rollouts, Layer A scorecard, and optional Tier 0 guardrails.")
    p_run.add_argument("--dataset", type=Path, required=True, help="Path to dev-eval.jsonl.")
    p_run.add_argument("--base-url", required=True, help="OpenAI-compatible base URL for the subject model.")
    p_run.add_argument("--model", required=True, help="Subject model ID.")
    p_run.add_argument("--out", type=Path, required=True, help="Output JSONL path (resumes if already present).")
    p_run.add_argument(
        "--training-config",
        type=Path,
        default=None,
        help="Training YAML (loaded via Halo's TrainingContract for exact env + rollout parity).",
    )
    p_run.add_argument("--api-key-env", default=None, help="Optional env var name for subject API key.")
    p_run.add_argument("--repeats", type=int, default=3, help="Repeats per dataset row (default: 3).")
    p_run.add_argument("--seed", type=int, default=42, help="Base deterministic seed (default: 42).")
    p_run.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="Max environment turns per episode (defaults to training config or 64).",
    )
    p_run.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Max completion tokens per turn (defaults to training config or 4096).",
    )
    p_run.add_argument(
        "--max-episode-tokens",
        type=int,
        default=None,
        help="Max total completion tokens per episode (defaults to training config or unset).",
    )
    p_run.add_argument(
        "--max-length-cutoff-recoveries",
        type=int,
        default=None,
        help="Max length-cutoff recoveries per episode (defaults to training config or env default).",
    )
    p_run.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (defaults to training config or 0.7).",
    )
    p_run.add_argument(
        "--request-timeout",
        type=float,
        default=None,
        help="Per-request HTTP timeout in seconds (defaults to training config or 180s).",
    )
    p_run.add_argument(
        "--reasoning-effort",
        choices=("low", "medium", "high"),
        default=None,
        help="Optional reasoning effort level (low/medium/high; defaults to training config or unset).",
    )
    p_run.add_argument("--concurrency", type=int, default=4, help="Max concurrent episodes.")
    p_run.add_argument(
        "--compaction-context-window",
        type=int,
        default=None,
        help="Compaction context window (defaults to training config or 0=off).",
    )
    p_run.add_argument(
        "--compaction-reserve-tokens",
        type=int,
        default=None,
        help="Compaction reserve tokens (defaults to training config or env default).",
    )
    p_run.add_argument(
        "--compaction-keep-recent-tokens",
        type=int,
        default=None,
        help="Compaction keep-recent tokens (defaults to training config or env default).",
    )
    p_run.add_argument(
        "--compaction-mode",
        choices=("policy", "deterministic"),
        default=None,
        help="Compaction mode (defaults to training config or 'policy').",
    )
    p_run.add_argument("--author-base-url", default=None, help="Optional live-author OpenAI-compatible base URL.")
    p_run.add_argument("--author-model", default=None, help="Optional live-author model ID.")
    p_run.add_argument("--author-api-key-env", default=None, help="Optional env var name for live-author API key.")
    p_run.add_argument("--meld-device", default=None, help="Device for CPU MELD scorer (default: cpu).")
    p_run.add_argument("--no-meld", action="store_true", help="Disable MELD scoring.")
    p_run.add_argument("--tier0", action="store_true", help="Run Tier 0 long-context guardrails.")
    p_run.add_argument("--tier0-depths", default="4096,16384,32768", help="Comma-separated Tier 0 token depths.")
    p_run.add_argument("--tier0-probes", type=int, default=10, help="Needles per Tier 0 depth (default: 10).")
    p_run.add_argument("--limit", type=int, default=None, help="Optional cap on dataset rows for smoke runs.")

    # 2. compare
    p_cmp = sub.add_parser("compare", help="Compare paired Base vs. Trained JSONLs (Layer A + optional Layer B/C).")
    p_cmp.add_argument("--base", type=Path, required=True, help="Base model run JSONL.")
    p_cmp.add_argument("--trained", type=Path, required=True, help="Trained model run JSONL.")
    p_cmp.add_argument("--out", type=Path, required=True, help="Output comparison JSON path.")
    p_cmp.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional dev-eval.jsonl providing starting files/ACL/secret/reference_notes and repo links.",
    )
    p_cmp.add_argument(
        "--judge",
        action="append",
        default=[],
        help="Repeatable judge spec 'url::model' or 'url::model::api_key_env' for Layer B.",
    )
    p_cmp.add_argument("--judge-base-url", default=None, help="Optional single judge base URL.")
    p_cmp.add_argument("--judge-model", default=None, help="Optional single judge model ID.")
    p_cmp.add_argument("--judge-api-key-env", default=None, help="Optional env var name for single judge API key.")
    p_cmp.add_argument(
        "--judge-max-tokens",
        type=int,
        default=4096,
        help="Max tokens for Layer B judge replies (default: 4096).",
    )
    p_cmp.add_argument("--export-blind-pack", type=Path, default=None, help="Directory to export Layer C blind pack.")
    p_cmp.add_argument("--blind-count", type=int, default=20, help="Max pairs in Layer C blind pack (default: 20).")
    p_cmp.add_argument("--seed", type=int, default=42, help="Deterministic seed for bootstrap and blind shuffle.")
    p_cmp.add_argument("--concurrency", type=int, default=4, help="Max concurrent judge calls.")

    # 3. export-repos
    p_rep = sub.add_parser("export-repos", help="Export per-world dev git repos and verify byte-for-byte.")
    p_rep.add_argument("--dataset", type=Path, required=True, help="Path to dev-eval.jsonl.")
    p_rep.add_argument("--out-dir", type=Path, required=True, help="Output directory for per-world git repos.")
    p_rep.add_argument("--repo-url-template", default=None, help="Optional URL template containing '{world}'.")
    p_rep.add_argument("--out-dataset", type=Path, default=None, help="Optional updated JSONL output path.")
    p_rep.add_argument("--verify-only", action="store_true", help="Verify existing repos without rewriting them.")

    # 4. export-site
    p_site = sub.add_parser("export-site", help="Fail-closed P6 public showcase public/data/ exporter.")
    p_site.add_argument("--comparison", type=Path, required=True, help="Path to comparison.json.")
    p_site.add_argument("--runs", type=Path, nargs="+", required=True, help="One or more run JSONL files.")
    p_site.add_argument("--dataset", type=Path, required=True, help="Path to dev-eval.jsonl.")
    p_site.add_argument("--out-dir", type=Path, required=True, help="Output directory tree (public/data/).")
    p_site.add_argument(
        "--allow-world",
        action="append",
        default=[],
        help="Explicitly allowlisted world name (required, repeatable).",
    )
    p_site.add_argument(
        "--allow-model",
        action="append",
        default=[],
        help="Explicit model allowlist entry 'raw_id=Display Name' or 'raw_id=role:Display Name' (repeatable).",
    )
    p_site.add_argument(
        "--allow-builder",
        action="append",
        default=[],
        help="Explicitly allowlisted generator/builder model ID (required, repeatable).",
    )
    p_site.add_argument(
        "--world-builder",
        action="append",
        default=[],
        help="Optional per-world builder override 'world=builder' (e.g. alder-quay=hand-authored; repeatable).",
    )
    p_site.add_argument("--repo-url", default="", help="Public repository URL for manifest.project.repo_url.")
    p_site.add_argument("--hf-model-url", default="", help="Public HF model URL for manifest.project.hf_model_url.")
    p_site.add_argument(
        "--hf-dataset-url", default="", help="Public HF dataset URL for manifest.project.hf_dataset_url."
    )
    p_site.add_argument("--training-json", type=Path, default=None, help="Optional training.json curve file.")
    p_site.add_argument("--blind-reread", type=Path, default=None, help="Optional blind_reread JSON summary.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        asyncio.run(_cmd_run_async(args))
    elif args.command == "compare":
        asyncio.run(_cmd_compare_async(args))
    elif args.command == "export-repos":
        _cmd_export_repos(args)
    elif args.command == "export-site":
        _cmd_export_site(args)
    else:
        parser.error(f"Unknown command: {args.command}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
