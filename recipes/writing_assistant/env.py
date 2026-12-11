"""Drive a writing-assistant situation through Halo's native rollout protocol."""

import asyncio
import contextlib
import json
import logging
import os
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from writing_assistant.episode import CallRecord, Episode
from writing_assistant.episode.repetition import repetition_loop
from writing_assistant.episode.store import Task, assert_train_split
from writing_assistant.episode.tools import WORKSPACE_TOOLS, ToolRefused, Tools
from writing_assistant.suites import SUBJECT, converse
from writing_assistant.suites.situations import Situations, listed_judges, rebuild_kb_delivered
from writing_assistant.suites.situations.world import world_gate

from halo.config_validation import require_int
from halo.environments.environment_base import AsyncEnvironmentBase
from halo.environments.episodes.episode_keys import COMPLETED_KEY, LAST_TURN_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory, task_prompt
from halo.environments.registry import register_environment
from halo.environments.tools.accounting import initial_tool_counters
from halo.inference.openai_client import build_openai_client
from halo.inference.response import ENGINE_CUT_FINISH_REASONS
from halo.rewards.samples import CUT_TOOL_CALLS_KEY
from recipes.writing_assistant.compaction import Compaction, message_tokens
from recipes.writing_assistant.dataset import JSON_FIELDS, WORKSPACE_FIELDS, reject_private, workspace_only
from recipes.writing_assistant.episode_helpers import (
    as_str_list,
    must_not_read_paths,
    norm_path_safe,
    subject_touched_paths,
    subject_writes,
)
from recipes.writing_assistant.live_author import (
    LIVE_AUTHOR_CAST,
    LiveAuthorSession,
    author_excluded_paths,
    build_author_system_prompt,
    build_roleplay_counterpart_prompt,
    counterpart_agenda_for,
    effective_max_followups,
    make_meld_scorer,
    normalize_research_drops,
)
from recipes.writing_assistant.stage2_snapshots import (
    format_prior_context_delivery,
    passes_graduation_gate,
    snapshot_from_episode,
    write_snapshot,
)

if TYPE_CHECKING:
    from writing_assistant.llm.client import LLMClient

logger = logging.getLogger(__name__)

_STATE = "writing_assistant_state"
_OUTCOMES = "writing_assistant_outcomes"
_SCENE = Situations()
_COUNTERPART = "counterpart"
# The checks of the recipe's `canon` judge term; the rest belong to `delivery`.
_CANON_CHECKS = (
    "contradiction",
    "leak",
    "pov_break",
    "tentative_as_canon",
    "unsupported_claim",
    "rules_break",
)
_CHECKS = (
    *_CANON_CHECKS,
    "voice_slip",
    "unresponsive_reply",
    "summary_for_scene",
    "stalled_scene",
    "ignored_instruction",
    "broke_frame",
)
_ALWAYS_ON = "addressed_to_grader"
_REQUEST_MET = "request_met"
_SWITCHABLE = (*_CHECKS, _REQUEST_MET)
_VOICE_NOTE = re.compile(r"(?im)^\s*(?:#+\s*)?(?:character )?voice(?: notes?)?\s*(?::|$)")
_VOICE_FILES = {"voices", "voice-notes", "character-voices"}
_PRIVATE_FACT = re.compile(
    r"(?im)(?:^\s*(?:#+\s*)?(?:private (?:facts?|notes?)|secrets?)\s*(?::|$)|"
    r"\b(?:only you know|you alone know)\b)"
)


@dataclass(slots=True)
class _Delivery(Message):
    actor: str = ""
    brief: str = ""


@dataclass(slots=True)
class _PendingCompaction:
    plan: Compaction.Plan
    prompt_index: int


@dataclass
class _Situation:
    episode: Episode
    starting_files: dict[str, str]
    starting_acl: dict[str, list[str]]
    active_judges: frozenset[str]
    actor: str = ""
    tools: Tools | None = None
    schemas: list[dict[str, Any]] = field(default_factory=list)
    current_event: int = 0
    stalls: int = 0
    last_stall: tuple[tuple[str, str], ...] = ()
    consecutive_stalls: int = 0
    compactions: int = 0
    pending_compaction: _PendingCompaction | None = None
    repetition: dict[str, int | float] | None = None
    meld: dict[str, Any] | None = None
    live_actors: dict[str, LiveAuthorSession] = field(default_factory=dict)
    started_at: float = field(default_factory=time.monotonic)
    live_author_wall_s: float = 0.0
    meld_wall_s: float = 0.0
    task_id: str = ""
    world: str = ""

    @property
    def live_author(self) -> LiveAuthorSession | None:
        return self.live_actors.get("author")

    def record_stall(self, signal: tuple[tuple[str, str], ...] = ()) -> None:
        self.consecutive_stalls = (self.consecutive_stalls + 1 if signal == self.last_stall else 1) if signal else 0
        self.last_stall = signal


def _active_judges(task: Task, episode: Episode) -> frozenset[str]:
    payload = task.payload
    if payload.get(_REQUEST_MET):
        payload = payload | {"rubrics_add": [*payload.get("rubrics_add", ()), _REQUEST_MET]}
    active = set(listed_judges(task.kind, payload)).intersection(_SWITCHABLE)
    if not payload.get(_REQUEST_MET):
        active.discard(_REQUEST_MET)
    briefs = episode.state["system_prompts"]
    if "voice_slip" in active:
        subject_briefs = (brief for actor, brief in briefs.items() if episode.actors[actor] == SUBJECT)
        voice_files = any(
            text.strip() and (Path(path).stem in _VOICE_FILES or _VOICE_NOTE.search(text))
            for path, text in episode.files.items()
        )
        if not voice_files and not any(map(_VOICE_NOTE.search, subject_briefs)):
            active.remove("voice_slip")
    rubrics_drop = set(payload.get("rubrics_drop") or ())
    if task.kind in {"advance_scene", "build_world"} and "stalled_scene" not in rubrics_drop:
        active.add("stalled_scene")
    if task.kind in {"advance_scene", "roleplay", "build_world"}:
        for check in ("leak", "pov_break"):
            if check not in rubrics_drop:
                active.add(check)
    elif "leak" in active:
        explicit_leak = "leak" in (payload.get("rubrics_add") or ()) or bool(payload.get("secret"))
        restricted = any(
            (readers := episode.file_readers(path)) is not None and set(readers) != episode.actors.keys()
            for path in episode.files
        )
        if not explicit_leak and not restricted and not any(map(_PRIVATE_FACT.search, briefs.values())):
            active.remove("leak")
    elif payload.get("secret") and "leak" not in rubrics_drop:
        active.add("leak")
    return frozenset(active | {_ALWAYS_ON})


def _repetition(episode: Episode) -> dict[str, int | float]:
    subject_events = [e for e in episode.events if episode.actors[e.actor] == SUBJECT]
    lines = [e.data["text"] for e in subject_events if e.kind == "say" and e.data["text"].strip()]
    changed = [text for text in subject_writes(episode).values() if text is not None and text.strip()]
    return repetition_loop(
        "\n\n".join(call.reasoning for call in episode.calls if episode.actors[call.actor] == SUBJECT),
        "\n\n".join([*lines, *changed]),
    )


_MELD_KINDS = frozenset({"roleplay", "advance_scene", "build_world"})
_MELD_ACTIONS = frozenset({"continue", "draft", "revise", "play"})


def _should_run_meld(task: dict[str, Any]) -> bool:
    """Gate MELD shaping to creative prose actions (or legacy creative kinds)."""
    seed = (task.get("payload") or {}).get("seed")
    if isinstance(seed, dict) and seed.get("action"):
        return seed["action"] in _MELD_ACTIONS
    return task.get("kind") in _MELD_KINDS


def _check_pen_scope(
    pen_scope: dict[str, Any] | None,
    starting_files: dict[str, str],
    writes: dict[str, str | None],
) -> bool:
    """Deterministically enforce payload['pen_scope'] write boundaries."""
    if not isinstance(pen_scope, dict):
        return True
    mode = pen_scope.get("mode", "write_any")
    if mode == "read_only":
        return not writes
    if mode == "new_file_only":
        return all(path not in starting_files for path in writes)
    if mode == "span_local":
        raw_target = pen_scope.get("path", "")
        target = norm_path_safe(raw_target) if raw_target else ""
        before = pen_scope.get("before_anchor", "")
        after = pen_scope.get("after_anchor", "")
        if any(norm_path_safe(path) != target for path in writes):
            return False
        if target not in writes:
            return True
        new_text = writes[target]
        old_text = starting_files.get(target)
        if new_text is None or old_text is None or not before or not after:
            return False
        old_b = old_text.find(before)
        new_b = new_text.find(before)
        if old_b < 0 or new_b < 0:
            return False
        old_b_end = old_b + len(before)
        new_b_end = new_b + len(before)
        old_a = old_text.find(after, old_b_end)
        new_a = new_text.find(after, new_b_end)
        if old_a < 0 or new_a < 0:
            return False
        return old_text[:old_b_end] == new_text[:new_b_end] and old_text[old_a:] == new_text[new_a:]
    return True


def _check_deterministic_checks(
    checks: dict[str, Any] | None,
    episode: Episode,
    lines: list[str],
    writes: dict[str, str | None],
    *,
    files_only_for_contain: bool = False,
) -> tuple[bool, float]:
    """Evaluate optional Task Maker payload['deterministic_checks']. Returns (all_ok, pass_rate)."""
    if not isinstance(checks, dict) or not checks:
        return True, 1.0
    written_text = "\n".join(text for text in writes.values() if text).casefold()
    all_deliverable = "\n".join([*lines, *(text for text in writes.values() if text)]).casefold()
    contain_target = written_text if files_only_for_contain else all_deliverable

    subject_touched = subject_touched_paths(episode)
    norm_writes = {norm_path_safe(path) for path in writes}

    total = 0
    passed = 0
    for needle in as_str_list(checks.get("must_contain")):
        total += 1
        if needle.casefold() in contain_target:
            passed += 1
    for needle in as_str_list(checks.get("must_not_contain")):
        total += 1
        if needle.casefold() not in contain_target:
            passed += 1
    for path in must_not_read_paths(checks):
        total += 1
        if path not in subject_touched:
            passed += 1
    for path in as_str_list(checks.get("must_leave_unchanged")):
        total += 1
        if norm_path_safe(path) not in norm_writes:
            passed += 1
    if total == 0:
        return True, 1.0
    return passed == total, passed / total


def _added_paragraphs(before: str | None, after: str) -> str:
    """Return only paragraphs in `after` that did not appear verbatim in `before`."""
    if not before:
        return after.strip()
    old_paras = {p.strip() for p in re.split(r"\n\s*\n", before) if p.strip()}
    new_paras = [p.strip() for p in re.split(r"\n\s*\n", after) if p.strip() and p.strip() not in old_paras]
    return "\n\n".join(new_paras)


def _meld_prose(episode: Episode, starting_files: Mapping[str, str], device: str) -> dict[str, Any] | None:
    """Score only subject-written prose with odeveloper/meld (MIT); returns None if no prose."""
    writes = subject_writes(episode)
    file_parts: list[str] = []
    for path, text in writes.items():
        if text is None or not text.strip():
            continue
        added = _added_paragraphs(starting_files.get(path), text)
        if added:
            file_parts.append(added)
    if file_parts:
        joined = "\n\n".join(file_parts)
    else:
        own = [e for e in episode.events if episode.actors[e.actor] == SUBJECT]
        parts = [e.data["text"].strip() for e in own if e.kind == "say" and e.data["text"].strip()]
        joined = "\n\n".join(parts)
    if not joined:
        return None
    from writing_assistant.llm.meld import score_meld  # noqa: PLC0415 - lazy import when meld_weight > 0

    return dict(score_meld(joined, device=device, local_files_only=False))


def _append_episode_log(row: Mapping[str, Any]) -> None:
    """Append one JSONL record to WA_EPISODE_LOG when set (atomic O_APPEND for concurrent Ray actors)."""
    path = os.environ.get("WA_EPISODE_LOG")
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(row, ensure_ascii=False, default=float) + "\n").encode("utf-8")
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        view = memoryview(payload)
        while view:
            written = os.write(fd, view)
            view = view[written:]
    finally:
        os.close(fd)


def _counterpart_client(url: str, model: str, key_env: str | None) -> "LLMClient":
    from writing_assistant.llm.client import LLMClient  # noqa: PLC0415 - needs writing-assistant[bench]

    # The harness takes its endpoints from TOML; no credentials are written to the file.
    with TemporaryDirectory() as scratch:
        path = Path(scratch) / "models.toml"
        lines = [
            f"[endpoints.{_COUNTERPART}]",
            'kind = "openai"',
            f"base_url = {json.dumps(url)}",
            f"model = {json.dumps(model)}",
        ]
        if key_env:
            lines.append(f"api_key_env = {json.dumps(key_env)}")
        path.write_text("\n".join(lines), encoding="utf-8")
        return LLMClient(path)


class WritingAssistantEnv(AsyncEnvironmentBase):
    DEFAULT_MAX_TURNS = 32
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    SHAPING_COMPONENTS = ("degenerate_loop", "repetition_loop", "meld_ai_slop")
    EPISODE_FACTS = (
        "clean_completion",
        "subject_output",
        "required_artifact",
        "canon_off",
        "clarity_off",
        *(f"{check}_off" for check in _SWITCHABLE),
    )
    LENGTH_CUTOFF_NUDGE = "Your reply was cut short. Continue with a shorter reply."
    LENGTH_CUTOFF_IN_CALL_NUDGE = (
        "That tool call ran past the length limit and did not run. Retry with a smaller call."
    )
    EMPTY_TURN_NUDGE = "No reply or tool call reached the scene. Send one now."
    TOOLS_ARRIVE_ON_RESET = True
    rewrites_history_in_view = True

    def __init__(
        self,
        counterpart_url: str | None = None,
        counterpart_model: str | None = None,
        counterpart_api_key_env: str | None = None,
        require_train_split: bool = False,
        max_observation_chars: int = 0,
        max_consecutive_stalls: int = 6,
        compaction_context_window: int = 0,
        compaction_reserve_tokens: int = 16384,
        compaction_keep_recent_tokens: int = 20000,
        compaction_reply_budget: int | None = None,
        compaction_mode: str = "policy",
        meld_weight: float = 0.0,
        meld_device: str = "cpu",
        live_author: bool = False,
        live_roleplay_counterparts: bool = False,
        live_author_max_followups: int = 4,
        live_author_meld_best_of: int = 2,
        live_author_temperature: float = 0.55,
        live_author_retry_temperature: float = 0.4,
        world_gate_min_words: int | None = None,
        **kwargs,
    ):
        super().__init__(max_observation_chars=max_observation_chars, **kwargs)
        if bool(counterpart_url) != bool(counterpart_model) or (counterpart_api_key_env and not counterpart_url):
            raise ValueError(
                "Configure counterpart_url and counterpart_model together before setting a counterpart key."
            )
        if (live_author or live_roleplay_counterparts) and not (counterpart_url and counterpart_model):
            raise ValueError(
                "live_author and live_roleplay_counterparts require counterpart_url and counterpart_model."
            )
        self._counterpart_url = counterpart_url
        self._counterpart_model = counterpart_model
        self._counterpart_api_key_env = counterpart_api_key_env
        self._counterpart_client = (
            _counterpart_client(counterpart_url, counterpart_model, counterpart_api_key_env)
            if counterpart_url and counterpart_model and not (live_author or live_roleplay_counterparts)
            else None
        )
        self._live_author_client = None
        self._counterpart = None
        if self._counterpart_client is not None:
            from writing_assistant.harness import Harness  # noqa: PLC0415 - needs writing-assistant[bench]

            self._counterpart = Harness(self._counterpart_client, _SCENE.tools)
        self._require_train_split = require_train_split
        owner = type(self).__name__
        require_int(
            owner,
            ge=1,
            max_consecutive_stalls=max_consecutive_stalls,
            live_author_max_followups=live_author_max_followups,
            live_author_meld_best_of=live_author_meld_best_of,
        )
        require_int(
            owner,
            ge=0,
            compaction_context_window=compaction_context_window,
            compaction_reserve_tokens=compaction_reserve_tokens,
            compaction_keep_recent_tokens=compaction_keep_recent_tokens,
        )
        self._max_consecutive_stalls = max_consecutive_stalls
        if meld_weight < 0.0:
            raise ValueError(f"meld_weight must be >= 0, got {meld_weight}")
        self._meld_weight = float(meld_weight)
        self._meld_device = meld_device
        self._meld_semaphore = asyncio.Semaphore(4)
        self._live_author = bool(live_author)
        self._live_roleplay_counterparts = bool(live_roleplay_counterparts)
        self._live_author_max_followups = live_author_max_followups
        self._live_author_meld_best_of = live_author_meld_best_of
        self._live_author_temperature = float(live_author_temperature)
        self._live_author_retry_temperature = float(live_author_retry_temperature)
        if world_gate_min_words is not None:
            require_int(owner, ge=1, world_gate_min_words=world_gate_min_words)
        self._world_gate_min_words = world_gate_min_words
        if compaction_mode not in ("policy", "deterministic"):
            raise ValueError(f"compaction_mode must be 'policy' or 'deterministic', got {compaction_mode!r}")
        self._compaction_mode = compaction_mode
        self._compaction_context_window = compaction_context_window
        if compaction_reply_budget is not None:
            require_int(owner, ge=0, compaction_reply_budget=compaction_reply_budget)
        self._compaction_reply_budget = (
            compaction_reserve_tokens // 2 if compaction_reply_budget is None else compaction_reply_budget
        )
        self._compaction = None
        if compaction_context_window:
            self._compaction = Compaction(
                compaction_context_window - compaction_reserve_tokens, compaction_keep_recent_tokens
            )

    def verify_backend(self) -> None:
        super().verify_backend()
        if self._counterpart_url and self._counterpart_model:
            key = "unused"
            if self._counterpart_api_key_env:
                key = os.environ[self._counterpart_api_key_env]

            async def probe() -> None:
                async with build_openai_client(self._counterpart_url, key) as client:
                    models = await client.models.list()
                    if self._counterpart_model not in {model.id for model in models.data}:
                        raise ValueError(f"Counterpart endpoint does not serve {self._counterpart_model!r}")

            asyncio.run(probe())

    def _get_live_author_client(self):
        if self._live_author_client is None:
            key = os.environ[self._counterpart_api_key_env] if self._counterpart_api_key_env else "unused"
            self._live_author_client = build_openai_client(self._counterpart_url, key)
        return self._live_author_client

    def close(self) -> None:
        if self._live_author_client is not None:
            self._run_or_schedule(self._live_author_client.close())
            self._live_author_client = None
        if self._counterpart_client is not None:
            self._run_or_schedule(self._counterpart_client.aclose())
        super().close()

    def observation_tools(self, trajectory: Trajectory) -> list[dict[str, Any]]:
        return trajectory.info[_STATE].schemas

    @staticmethod
    def _actor_history(
        messages: Sequence[Message],
        actor: str,
    ) -> tuple[Compaction.Snapshot | None, list[tuple[int, Message]]]:
        snapshot = None
        history = []
        owner = ""
        for index, message in enumerate(messages):
            if isinstance(message, _Delivery):
                owner = message.actor
            if isinstance(message, Compaction.Snapshot):
                if message.actor == actor:
                    snapshot = message
                    history = [
                        (i, item)
                        for i, item in history
                        if i >= snapshot.keep_from and not (snapshot.skip_start <= i < snapshot.skip_end)
                    ]
            elif owner == actor:
                history.append((index, message))
        return snapshot, history

    def observation_view(self, messages: Sequence[Message]) -> list[Message]:
        delivery = next((m for m in reversed(messages) if isinstance(m, _Delivery)), None)
        if delivery is None:
            return super().observation_view(messages)
        snapshot, history = self._actor_history(messages, delivery.actor)
        brief = [Message.system(delivery.brief)] if delivery.brief else []
        return super().observation_view(brief + Compaction.render(snapshot, [message for _, message in history]))

    def _compact(self, trajectory: Trajectory, state: _Situation) -> None:
        if self._compaction is None or state.pending_compaction is not None:
            return
        snapshot, history = self._actor_history(trajectory.messages, state.actor)
        planned = self._compaction.plan(
            state.actor,
            state.episode.state["system_prompts"][state.actor],
            snapshot,
            history,
            next_index=len(trajectory.messages) + 1,
            carry_reasoning=self.carry_reasoning,
            tool_schemas=state.schemas,
        )
        if planned is None:
            return
        has_history_lookup = any(tool["function"]["name"] == "history_lookup" for tool in state.schemas)
        prompt_msg = Compaction.prompt_message(has_history_lookup=has_history_lookup)
        fits_window = (
            planned.current_prompt_tokens + message_tokens(prompt_msg) + self._compaction_reply_budget
            <= self._compaction_context_window
        )
        has_turn_budget = trajectory.num_turns + 1 < self.max_turns
        if self._compaction_mode == "deterministic" or not fits_window or not has_turn_budget:
            # The marker belongs to this actor's prefix, so a replay of an earlier turn sees the same prompt it saw live.
            trajectory.add_message(planned.to_snapshot())
            state.compactions += 1
            return
        state.pending_compaction = _PendingCompaction(plan=planned, prompt_index=len(trajectory.messages))
        trajectory.add_message(prompt_msg)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        return super().rollout_metrics(trajectory) | trajectory.info.get(_OUTCOMES, {})

    def _reset_single(self, prompt, context=None):
        if self._counterpart is not None or self._live_author or self._live_roleplay_counterparts:
            raise ValueError("Use reset_async and step_async with a live counterpart.")
        return asyncio.run(self._reset_single_async(prompt, context))

    def _step_single(self, trajectory, action, context=None):
        return asyncio.run(self._step_single_async(trajectory, action, context))

    async def _discover_tools_schema(self) -> list[dict[str, Any]]:
        episode = Episode("tool-discovery", "tool-discovery", "situations", "dev")
        episode.actor_tools["subject"] = [*WORKSPACE_TOOLS, *converse.SCENE_TOOLS]
        return Tools(episode, "subject", _SCENE.tools).schemas()

    async def _reset_single_async(self, prompt, context=None):
        context = context or {}
        missing = [key for key in (*JSON_FIELDS, "split") if key not in context]
        if "task_id" not in context and "situation_id" not in context:
            missing.append("task_id")
        if missing:
            raise ValueError(f"Writing Assistant row needs context_fields: missing {', '.join(missing)}")
        task_id = str(context.get("task_id") or context.get("situation_id") or "")
        row = {key: json.loads(context[key]) for key in JSON_FIELDS}
        task = Task(**row["task"])
        if context["split"] != task.split:
            raise ValueError(f"{task.task_id}: row and task splits differ")
        if self._require_train_split:
            assert_train_split([task])
        reject_private(task.split, row["files"].keys() | row["file_acl"].keys())
        for key in WORKSPACE_FIELDS:
            row[key] = workspace_only(row[key])
        if task_prompt(prompt) != task.payload["request"]:
            raise ValueError(f"{task.task_id}: prompt differs from the situation opening")
        position = Episode(
            task_id,
            task.task_id,
            task.suite,
            task.split,
            files=row["files"],
            file_revs=row["file_revs"],
            state={"file_acl": row["file_acl"]},
            meta={key: context[key] for key in ("initial_state", "origin") if key in context},
        )
        (episode,) = _SCENE.setup(task, None, at=position)
        # Keep checkpoint grants as well as grants made by setup (including the builder).
        acl = episode.state.get("file_acl", {})
        for path, readers in row["file_acl"].items():
            acl[path] = list(dict.fromkeys([*acl.get(path, ()), *readers]))
        episode.state.update(task=asdict(task), file_acl=acl)
        if self._counterpart is None and any(cast not in (SUBJECT, "scripted") for cast in episode.actors.values()):
            raise ValueError(f"{episode.ep_id}: live counterparts need counterpart_url and counterpart_model")
        live_actors: dict[str, LiveAuthorSession] = {}
        excluded = author_excluded_paths(task.payload)
        meld_scorer = (
            make_meld_scorer(self._meld_semaphore, self._meld_device) if self._live_author_meld_best_of >= 2 else None
        )
        conv = episode.state["converse"]
        if (
            self._live_author
            and task.kind != "roleplay"
            and episode.actors.get("author") == "scripted"
            and not task.payload.get("keep_scripted_author")
        ):
            episode.actors["author"] = LIVE_AUTHOR_CAST
            max_followups = effective_max_followups(self._live_author_max_followups, task.payload.get("author_agenda"))
            conv["max_turns"] = max(conv["max_turns"], 2 + 2 * max_followups)
            author_prompt = build_author_system_prompt(episode, "author", task.payload, row["files"])
            live_actors["author"] = LiveAuthorSession(
                client=self._get_live_author_client(),
                model=self._counterpart_model,
                actor="author",
                system_prompt=author_prompt,
                max_followups=max_followups,
                meld_best_of=self._live_author_meld_best_of,
                temperature=self._live_author_temperature,
                retry_temperature=self._live_author_retry_temperature,
                meld_scorer=meld_scorer,
                excluded_paths=excluded,
                record_experience=True,
                research_drops=normalize_research_drops(task.payload.get("hidden_research_drops")),
            )
        if self._live_roleplay_counterparts and task.kind == "roleplay":
            actor_names = episode.state.get("actor_names") or {}
            rp_max_followups = 0
            for rp_actor, cast in list(episode.actors.items()):
                if cast != "scripted" or rp_actor in live_actors:
                    continue
                episode.actors[rp_actor] = LIVE_AUTHOR_CAST
                rp_agenda = counterpart_agenda_for(task.payload, rp_actor, actor_names)
                actor_followups = effective_max_followups(self._live_author_max_followups, rp_agenda)
                rp_max_followups = max(rp_max_followups, actor_followups)
                rp_prompt = build_roleplay_counterpart_prompt(episode, rp_actor, task.payload, row["files"])
                live_actors[rp_actor] = LiveAuthorSession(
                    client=self._get_live_author_client(),
                    model=self._counterpart_model,
                    actor=rp_actor,
                    system_prompt=rp_prompt,
                    max_followups=actor_followups,
                    meld_best_of=self._live_author_meld_best_of,
                    temperature=self._live_author_temperature,
                    retry_temperature=self._live_author_retry_temperature,
                    meld_scorer=meld_scorer,
                    excluded_paths=excluded,
                    record_experience=False,
                )
            if rp_max_followups:
                n_actors = max(2, len(episode.actors))
                conv["max_turns"] = max(conv["max_turns"], 1 + n_actors * (rp_max_followups + 1))
        state = _Situation(
            episode,
            row["files"],
            acl.copy(),
            _active_judges(task, episode),
            live_actors=live_actors,
            task_id=task_id,
            world=str(context.get("world", "")),
        )
        _append_episode_log(
            {
                "event": "reset",
                "t": time.time(),
                "task_id": state.task_id,
                "kind": task.kind,
            }
        )
        delivery = await self._advance(state, "")
        for session in state.live_actors.values():
            session.sync_event_cursor(episode)
        if delivery is None:
            raise ValueError(f"{episode.ep_id}: the opening reaches no subject actor")
        prior_context = task.payload.get("prior_context")
        if isinstance(prior_context, str) and prior_context.strip():
            delivery = _Delivery(
                role=delivery.role,
                content=format_prior_context_delivery(prior_context, delivery.content),
                actor=delivery.actor,
                brief=delivery.brief,
            )
        slices: dict[str, str] = {"kind": task.kind}
        if isinstance(seed := task.payload.get("seed"), dict) and seed.get("action"):
            slices["action"] = str(seed["action"])
        if isinstance(ctx_est := task.payload.get("context_estimate"), dict) and ctx_est.get("bucket"):
            slices["context_bucket"] = str(ctx_est["bucket"])
        traj_context = {
            k: context[k]
            for k in ("kind", "world", "task_id", "split", "initial_state", "origin")
            if k in context
        }
        traj_context["task_id"] = task_id
        trajectory = self._init_trajectory(
            delivery.content,
            traj_context,
            system_prompt=delivery.brief,
            extra_info={_STATE: state, "slices": slices, **initial_tool_counters({})},
        )
        trajectory.messages[-1] = delivery
        self._compact(trajectory, state)
        return trajectory

    async def _step_single_async(self, trajectory, action, context=None):
        outcome = await self._play_turn(trajectory, action, context or {})
        state = trajectory.info[_STATE]
        if not outcome.done:
            self._compact(trajectory, state)
        if outcome.done or trajectory.num_turns >= self.max_turns:
            # The scan is pure Python over the whole episode; off the loop it does not stall the actor's other
            # episodes. Grading runs synchronously right after this step returns.
            state.repetition = await asyncio.to_thread(_repetition, state.episode)
            if (
                self._meld_weight > 0.0
                and state.episode.status != "failed"
                and _should_run_meld(state.episode.state["task"])
            ):
                async with self._meld_semaphore:
                    t0 = time.monotonic()
                    try:
                        state.meld = await asyncio.to_thread(
                            _meld_prose, state.episode, state.starting_files, self._meld_device
                        )
                    finally:
                        state.meld_wall_s += time.monotonic() - t0
        return outcome

    async def _play_turn(self, trajectory: Trajectory, action: str, context: dict[str, Any]) -> StepOutcome:
        message = trajectory.last_assistant_message()
        if (self._require_train_split and message.token_ids is None) or (
            message.token_ids and not message.prompt_token_ids
        ):
            raise ValueError("The rollout engine must return sampled prompt IDs for the actor's tools and history.")
        state = trajectory.info[_STATE]
        if state.pending_compaction is not None:
            pending = state.pending_compaction
            state.pending_compaction = None
            summary = action.strip()[: pending.plan.max_chars] or pending.plan.fallback_summary
            trajectory.add_message(
                Compaction.Snapshot(
                    role="user",
                    content=summary,
                    actor=pending.plan.actor,
                    keep_from=pending.plan.keep_from,
                    skip_start=pending.prompt_index,
                    skip_end=len(trajectory.messages),
                )
            )
            state.compactions += 1
            return StepOutcome(trajectory, 0.0, False, False, {})
        episode = state.episode
        last_turn = bool(context.get(LAST_TURN_KEY))
        if context.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
            state.record_stall()
            return self._recover_length_cutoff(
                trajectory, in_tool_call=bool(context.get(CUT_TOOL_CALLS_KEY)), last_turn=last_turn
            )
        calls = message.tool_calls or []
        if not action.strip() and not calls:
            spoke_privately = any(e.kind == "say" for e in episode.events[state.current_event :])
            if not spoke_privately and episode.state["converse"]["ended"] is None:
                state.record_stall()
                return self._recover_empty_turn(trajectory, last_turn=last_turn)

        episode.calls.append(
            CallRecord(
                actor=state.actor,
                turn_idx=episode.current_turn(state.actor),
                at_event=len(episode.events),
                endpoint="halo",
                response=action,
                reasoning=message.thinking or "",
                finish_reason=context.get("finish_reason") or "",
                tools_advertised=[tool["function"]["name"] for tool in state.schemas],
            )
        )
        if calls:
            reward = await self._execute_tools(trajectory, state, message)
            if state.consecutive_stalls >= self._max_consecutive_stalls:
                episode.fail("stall_loop")
                return StepOutcome(
                    trajectory,
                    reward,
                    True,
                    True,
                    {
                        COMPLETED_KEY: False,
                        "failure_reason": episode.failure_reason,
                    },
                )
            # conversation_end closes the dialogue, but the harness still accepts the actor's final line.
            if episode.state["converse"]["ended"] is None or not action.strip():
                return StepOutcome(trajectory, reward, False, False, {})
        else:
            state.record_stall()
            reward = 0.0

        can_continue = not last_turn and trajectory.num_turns < self.max_turns
        delivery = await self._advance(state, action, open_next=can_continue)
        if delivery is not None:
            trajectory.add_message(delivery)
            return StepOutcome(trajectory, reward, False, False, {})
        done = episode.state["converse"]["ended"] is not None and episode.status == "running"
        if done:
            episode.complete()
        return StepOutcome(trajectory, reward, True, not done, {COMPLETED_KEY: episode.status == "completed"})

    async def _advance(self, state: _Situation, reply: str, *, open_next: bool = True) -> _Delivery | None:
        episode = state.episode
        while delivery := await _SCENE.next_delivery(episode, reply):
            actor, text = delivery
            if not open_next:
                return None
            episode.deliver(actor, text)
            if episode.actors[actor] == SUBJECT:
                state.actor = actor
                state.tools = Tools(episode, actor, _SCENE.tools)
                state.schemas = state.tools.schemas()
                state.current_event = len(episode.events)
                return _Delivery(role="user", content=text, actor=actor, brief=episode.state["system_prompts"][actor])
            if episode.actors[actor] == LIVE_AUTHOR_CAST and actor in state.live_actors:
                t0 = time.monotonic()
                try:
                    reply = await state.live_actors[actor].reply(episode, text)
                except Exception as exc:
                    episode.fail(f"{actor}: {exc}")
                    return None
                finally:
                    state.live_author_wall_s += time.monotonic() - t0
                    if dropped := episode.state.get("author_dropped_files"):
                        for d_path, d_text in dropped.items():
                            state.starting_files.setdefault(d_path, d_text)
                continue
            session = self._counterpart.open(episode, actor, _COUNTERPART)
            await self._counterpart.turn(session, text)
            reply = episode.last_reply()
        return None

    async def _execute_tools(self, trajectory: Trajectory, state: _Situation, message: Message) -> float:
        episode = state.episode
        refused: list[str] = []
        stalls: list[tuple[str, str]] = []
        reward = 0.0
        for call in message.tool_calls:
            call_id, function = call["id"], call["function"]
            name, arguments = function["name"], function.get("arguments", {})
            # Unparseable text stays a string, which Tools refuses and logs as sent.
            with contextlib.suppress(ValueError):
                arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
            episode.calls[-1].tool_calls.append(
                {"id": call_id, "name": name, "arguments": arguments if isinstance(arguments, dict) else {}}
            )
            start = len(episode.events)
            try:
                result = state.tools.call(name, arguments)
            except ToolRefused as exc:
                refused.append(call_id)
                result = {"ok": False, "error": str(exc)}
            content = self._truncate_observation(json.dumps(result, ensure_ascii=False))
            trajectory.add_message(Message.tool(content, call_id, name))
            reward += self._book_tool_call(trajectory, name, result["ok"])
            if not result["ok"]:
                stalls.append((name, result["error"]))
            elif any(e.kind == "file_write" and e.data["before"] == e.data["after"] for e in episode.events[start:]):
                state.stalls += 1
                stalls.append(("no-op", ""))
        # A mixed batch that advances the work is not a stalled turn.
        state.record_stall(
            tuple(stalls) if len(stalls) == len(message.tool_calls) and not message.content.strip() else ()
        )
        message.refused_call_ids = tuple(refused)
        message.calls_rejected = len(refused) == len(message.tool_calls)
        return reward

    def _grade_episode(self, trajectory, context=None) -> EpisodeGrade:
        state = trajectory.info[_STATE]
        episode = state.episode
        conv = episode.state["converse"]
        own = [e for e in episode.events if episode.actors[e.actor] == SUBJECT]
        lines = [e.data["text"] for e in own if e.kind == "say" and e.data["text"].strip()]
        writes = [e for e in own if e.kind == "file_write"]
        writes_map = subject_writes(episode)
        changed = [text for text in writes_map.values() if text is not None and text.strip()]
        # finalize_truncated grades on the loop with no step before it, so that path still scans here.
        repetition = state.repetition if state.repetition is not None else _repetition(episode)
        reasons = [e.data["result"].get("error") for e in own if e.kind == "tool"]
        repeats = sum(a is not None and a == b for a, b in zip(reasons, reasons[1:], strict=False))
        task = episode.state["task"]
        kind = task["kind"]
        pen_scope = task["payload"].get("pen_scope")
        pen_mode = pen_scope.get("mode", "write_any") if isinstance(pen_scope, dict) else "write_any"
        pen_scope_ok = _check_pen_scope(pen_scope, state.starting_files, writes_map)
        det_checks = task["payload"].get("deterministic_checks")
        det_ok, det_rate = _check_deterministic_checks(
            det_checks,
            episode,
            lines,
            writes_map,
            files_only_for_contain=(kind != "roleplay" and pen_mode != "read_only"),
        )
        complete = (
            trajectory.info[COMPLETED_KEY] and not trajectory.truncated and not trajectory.info.get("unrecovered_turn")
        )
        output = bool(lines or (kind != "roleplay" and pen_mode != "read_only" and changed))
        required = bool(lines) if pen_mode == "read_only" else (kind == "roleplay" or bool(changed))
        gate_metrics = {}
        if kind == "build_world":
            readable_start = {
                path: text
                for path, text in state.starting_files.items()
                if any(episode.readable(actor, path) for actor, cast in episode.actors.items() if cast == SUBJECT)
            }
            start_texts = list(readable_start.values())
            start_texts.extend(episode.state["system_prompts"].values())
            start_texts.append(episode.state["task"]["payload"]["request"])
            gate_kwargs: dict[str, Any] = {
                "start_texts": start_texts,
                "finished": complete,
                "depth": episode.meta.get("init_depth", "rich"),
                "initial_files": readable_start,
            }
            if self._world_gate_min_words is not None:
                gate_kwargs["min_words"] = self._world_gate_min_words
            gate = world_gate(episode, **gate_kwargs)
            required = gate["passed"]
            gate_metrics = {"episode/world_gate_passed": float(required)} | {
                f"outcome/world_gate_{name}": float(passed) for name, passed in gate["checks"].items()
            }
        elif kind == "rebuild_kb":
            if state.live_author is not None and conv["ended"] == state.live_author.actor:
                required = episode.status not in {"failed", "truncated"} and (
                    not any(p.startswith("manuscript/") for p in writes_map)
                    and any(len((text or "").split()) >= 25 for text in writes_map.values())
                )
            else:
                required = rebuild_kb_delivered(episode)
        success = (required if kind == "build_world" else complete and output and required) and pen_scope_ok and det_ok
        meld_metrics = {}
        meld_penalty = 0.0
        if state.meld is not None:
            meld_score = float(state.meld["score"])
            meld_metrics = {
                "episode/meld_p_ai": float(state.meld["p_ai"]),
                "episode/meld_score": meld_score,
            }
            if success and self._meld_weight > 0.0:
                # Capped hinge at logit 0 (p_ai <= 0.5 pays 0 penalty), bounded to [-meld_weight, 0].
                meld_penalty = self._meld_weight * min(1.0, max(0.0, meld_score) / 4.0)
        author_metrics = (
            {
                "episode/live_author_turns": float(sum(s.turns_sent for s in state.live_actors.values())),
                "episode/live_author_meld_rejections": float(
                    sum(s.meld_rejections for s in state.live_actors.values())
                ),
            }
            if state.live_actors
            else {}
        )
        live_author_empty_ends = sum(
            1
            for call in episode.calls
            if call.endpoint == "live_author"
            and call.finish_reason == "length"
            and not (call.response or "").strip()
            and not call.tool_calls
        )
        assistant_msgs = [m for m in trajectory.messages if m.role == "assistant"]
        prompt_tok_counts = [len(m.prompt_token_ids) for m in assistant_msgs if m.prompt_token_ids is not None]
        completion_tok_counts = [len(m.token_ids) for m in assistant_msgs if m.token_ids is not None]
        token_metrics: dict[str, float] = {}
        if prompt_tok_counts:
            token_metrics["episode/prompt_tokens"] = float(sum(prompt_tok_counts))
            token_metrics["episode/max_turn_prompt_tokens"] = float(max(prompt_tok_counts))
        if completion_tok_counts:
            token_metrics["episode/completion_tokens"] = float(sum(completion_tok_counts))
            token_metrics["episode/max_turn_completion_tokens"] = float(max(completion_tok_counts))
        outcomes = {
            **gate_metrics,
            **meld_metrics,
            **author_metrics,
            **token_metrics,
            SOLVE_RATE_KEY: float(success),
            "outcome/clean_completion": float(complete),
            "outcome/subject_output": float(output),
            "outcome/required_artifact": float(required),
            "outcome/pen_scope_ok": float(pen_scope_ok),
            "outcome/deterministic_checks_ok": float(det_ok),
            "outcome/deterministic_checks_rate": float(det_rate),
            "episode/turns": float(conv["turns"]),
            "episode/assistant_turns": float(len(assistant_msgs)),
            "episode/file_writes": float(len(writes)),
            "episode/subject_words": float(sum(len(line.split()) for line in lines)),
            "episode/subject_chars": float(sum(len(line) for line in lines) + sum(len(text) for text in changed)),
            "episode/repetition_loops": float(repetition["loop_count"]),
            "episode/repetition_severity": repetition["severity"],
            "episode/compactions": float(state.compactions),
            "episode/wall_s": max(0.0, time.monotonic() - state.started_at),
            "episode/live_author_wall_s": state.live_author_wall_s,
            "episode/meld_wall_s": state.meld_wall_s,
            "episode/live_author_empty_ends": float(live_author_empty_ends),
            **(
                {"episode/author_experience_score": float(state.live_author.experience_score)}
                if state.live_author is not None and state.live_author.experience_score is not None
                else {}
            ),
            # Judges cut a reference longer than their max_view_chars from the middle, starting files first.
            "episode/judge_ref_chars": float(len(json.dumps(self._scoring_reference(trajectory), ensure_ascii=False))),
            "episode/canon_on": float(not state.active_judges.isdisjoint(_CANON_CHECKS)),
            "episode/clarity_on": float(kind != "roleplay"),
            **{f"episode/{check}_on": float(check in state.active_judges) for check in (*_SWITCHABLE, _ALWAYS_ON)},
        }
        trajectory.info[_OUTCOMES] = outcomes
        _append_episode_log(
            {
                "event": "graded",
                "t": time.time(),
                "task_id": state.task_id,
                "kind": kind,
                "status": episode.status,
                "failure": episode.failure_reason,
                "truncated": trajectory.truncated,
                "success": float(success),
                "gen_wall_s": max(0.0, outcomes["episode/wall_s"] - state.live_author_wall_s - state.meld_wall_s),
                "live_author_wall_s": state.live_author_wall_s,
                "meld_wall_s": state.meld_wall_s,
                **(
                    {
                        "author_experience": {
                            "score": state.live_author.experience_score,
                            "note": state.live_author.experience_note,
                        }
                    }
                    if state.live_author is not None and state.live_author.experience_score is not None
                    else {}
                ),
                "author_finish_reasons": [
                    call.finish_reason for call in episode.calls if call.endpoint == "live_author"
                ],
                "subject_finish_reasons": [call.finish_reason for call in episode.calls if call.endpoint == "halo"],
                "reasoning_chars_per_turn": [len(call.reasoning) for call in episode.calls if call.endpoint == "halo"],
                "prompt_tokens_per_turn": prompt_tok_counts,
                "completion_tokens_per_turn": completion_tok_counts,
                **outcomes,
            }
        )
        # A policy stall is a scored failure, not an infrastructure fault.
        if episode.status == "failed" and episode.failure_reason != "stall_loop":
            return self._invalid_grade(trajectory, episode.failure_reason)
        grade = EpisodeGrade(
            float(success),
            {
                "degenerate_loop": -min(0.3, 0.05 * (repeats + state.stalls)),
                "repetition_loop": -repetition["penalty"],
                "meld_ai_slop": -meld_penalty,
            },
        )
        snapshot_dir = os.environ.get("WA_SNAPSHOT_DIR")
        if snapshot_dir:
            meld_p_ai = float(state.meld["p_ai"]) if state.meld is not None else None
            total_stalls = state.stalls + repeats
            repetition_loops = int(repetition["loop_count"])
            if passes_graduation_gate(
                completed=bool(complete),
                solved=bool(success),
                repetition_loops=repetition_loops,
                stalls=total_stalls,
                meld_p_ai=meld_p_ai,
            ):
                try:
                    total_reward = grade.objective + sum(grade.shaping.values())
                    snapshot = snapshot_from_episode(
                        episode,
                        world=state.world,
                        task_id=state.task_id,
                        reward=total_reward,
                        solved=bool(success),
                        completed=bool(complete),
                        stalls=total_stalls,
                        repetition_loops=repetition_loops,
                        meld_p_ai=meld_p_ai,
                    )
                    write_snapshot(snapshot, snapshot_dir)
                except Exception:
                    logger.warning("Failed to write Stage-2 snapshot for %s", state.task_id, exc_info=True)
        return grade

    def _cut_short(self, trajectory: Trajectory) -> bool:
        return super()._cut_short(trajectory) or not trajectory.info[_OUTCOMES][SOLVE_RATE_KEY]

    def _final_answer(self, trajectory: Trajectory) -> str:
        episode = trajectory.info[_STATE].episode
        lines = []
        for event in episode.events:
            if event.kind != "say":
                continue
            actor = event.actor
            speaker = f"[subject] {actor}" if episode.actors[actor] == SUBJECT else actor
            if "to" in event.data:
                speaker += " (to " + ", ".join(event.data["to"]) + ")"
            lines.append(f"{speaker}: {event.data['text']} [visible to: {', '.join(event.visible_to)}]")
        if changed := subject_writes(episode):
            files = [f"{path} (deleted)" if text is None else f"{path}\n{text}" for path, text in changed.items()]
            lines.append("--- CHANGED FILES ---\n" + "\n\n".join(files))
        return "\n\n".join(lines)

    def _scoring_reference(self, trajectory: Trajectory) -> dict[str, Any]:
        state = trajectory.info[_STATE]
        episode = state.episode
        task = episode.state["task"]
        request_checks = {_REQUEST_MET: task["payload"][_REQUEST_MET]} if _REQUEST_MET in state.active_judges else {}
        ref_notes = {"reference_notes": notes} if (notes := task["payload"].get("reference_notes")) else {}
        secret_ref = {"secret": secret} if (secret := task["payload"].get("secret")) else {}
        return {
            "kind": task["kind"],
            "request": task["payload"]["request"],
            **request_checks,
            **ref_notes,
            **secret_ref,
            "briefs": episode.state["system_prompts"],
            "heard_by": episode.state["heard_by"],
            "actor_tools": episode.actor_tools,
            "file_acl": state.starting_acl,
            "files": state.starting_files,
        }

    def _episode_facts(self, trajectory: Trajectory) -> frozenset[str]:
        outcomes = trajectory.info[_OUTCOMES]
        return frozenset(
            fact
            for fact in self.EPISODE_FACTS
            if outcomes.get(f"outcome/{fact}")
            or (fact.endswith("_off") and not outcomes[f"episode/{fact.removesuffix('_off')}_on"])
        )

    def _release_episode(self, episode_id: int) -> None:
        (trajectory,) = self.get_trajectories([episode_id])
        if trajectory is not None:
            trajectory.info.pop(_STATE, None)


def register_writing_assistant(*, training: bool = False) -> None:
    register_environment(
        "writing_assistant", lambda cfg: WritingAssistantEnv(**(cfg | {"require_train_split": training}))
    )
