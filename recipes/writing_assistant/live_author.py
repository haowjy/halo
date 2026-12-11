"""World-aware light-mode live author seat with invisible in-turn MELD filtering."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from writing_assistant.episode import CallRecord, Episode
from writing_assistant.makers.prompt_rewrite import author_seat_brief, meld_rejection_message
from writing_assistant.suites import SUBJECT

from halo.inference.openai_client import chat_completion
from halo.inference.response import get_finish_reason, get_reasoning_text
from recipes.writing_assistant.episode_helpers import must_not_read_paths, norm_path_safe

logger = logging.getLogger(__name__)

LIVE_AUTHOR_CAST = "live_author"

RP_POV_THIRD_PERSON_CHAR = "third_person_char"
RP_POV_BOTH_THIRD = "both_third"
RP_POV_FIRST_PERSON_CHAR = "first_person_char"
RP_POV_SECOND_PERSON_GM = "second_person_gm"
RP_POV_MODES: tuple[str, ...] = (
    RP_POV_THIRD_PERSON_CHAR,
    RP_POV_BOTH_THIRD,
    RP_POV_FIRST_PERSON_CHAR,
    RP_POV_SECOND_PERSON_GM,
)
RP_POV_DEFAULT_WEIGHTS: dict[str, float] = {
    RP_POV_THIRD_PERSON_CHAR: 0.60,
    RP_POV_BOTH_THIRD: 0.20,
    RP_POV_FIRST_PERSON_CHAR: 0.10,
    RP_POV_SECOND_PERSON_GM: 0.10,
}


def normalize_rp_pov(raw: Any) -> str | None:
    """Validate and return a canonical RP POV mode, or None when unset."""
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        return None
    mode = raw.strip()
    if mode not in RP_POV_MODES:
        raise ValueError(f"Unknown rp_pov {mode!r}; expected one of {RP_POV_MODES}")
    return mode


def rp_subject_pov_instruction(rp_pov: str, *, char_name: str, partner_name: str) -> str:
    """Return the explicit subject framing/POV and no-impersonation rule for a roleplay brief."""
    mode = normalize_rp_pov(rp_pov)
    if mode == RP_POV_THIRD_PERSON_CHAR:
        return (
            f"Roleplay framing (3rd-person limited): Write {char_name}'s narration, actions, dialogue, and limited "
            f'thoughts strictly in 3rd-person limited ("{char_name} sets the ledger down...") and address '
            f'{partner_name} as "you". Keep a consistent tense and POV throughout every reply. Never write, speak, '
            f"or decide {partner_name}'s actions, thoughts, or dialogue (no impersonation or godmoding). Act only on "
            f"what {char_name} directly knows or has witnessed—never act on hidden lore or {partner_name}'s unspoken "
            "thoughts."
        )
    if mode == RP_POV_BOTH_THIRD:
        return (
            f"Roleplay framing (both-3rd novel-style): Write {char_name}'s narration, actions, dialogue, and limited "
            f'internal perspective strictly in 3rd-person limited ("{char_name} studies the ledger...") with a '
            f"consistent tense, referring to {partner_name} in 3rd person. Never write, speak, or decide "
            f"{partner_name}'s actions, thoughts, or dialogue (no impersonation or godmoding). Act only on what "
            f"{char_name} directly knows or has witnessed—never act on hidden lore or {partner_name}'s unspoken "
            "thoughts."
        )
    if mode == RP_POV_FIRST_PERSON_CHAR:
        return (
            f'Roleplay framing (1st-person character): Write strictly in 1st person as {char_name} ("I ...") and '
            f'address {partner_name} as "you", keeping a consistent tense and POV throughout every reply. Never '
            f"write, speak, or decide {partner_name}'s actions, thoughts, or dialogue (no impersonation or godmoding). "
            f"Act only on what {char_name} directly knows or has witnessed—never act on hidden lore or "
            f"{partner_name}'s unspoken thoughts."
        )
    if mode == RP_POV_SECOND_PERSON_GM:
        return (
            f"Roleplay framing (2nd-person GM / adventure): Act as the Game Master and scene narrator, portraying "
            f'{char_name} and the surrounding scene in 2nd person ("The room goes quiet as you speak...", '
            f'"{char_name} watches you across the table..."). Keep a consistent tense and POV. Describe only the '
            f"environment, NPCs, and immediate consequences of {partner_name}'s last action—never write or decide "
            f"{partner_name}'s next choice, dialogue, or internal thoughts (no godmoding or railroading). Reveal "
            f"only what {partner_name} can perceive; never leak hidden or sealed lore."
        )
    raise ValueError(f"Unknown rp_pov {rp_pov!r}; expected one of {RP_POV_MODES}")


def rp_counterpart_pov_instruction(rp_pov: str | None, display_name: str) -> str:
    """Return the matching counterpart/user POV instruction for a roleplay mode."""
    mode = normalize_rp_pov(rp_pov)
    if mode is None:
        return ""
    if mode == RP_POV_THIRD_PERSON_CHAR:
        return (
            'Roleplay POV (1st-person user): Write your actions, dialogue, and brief reactions in 1st person ("I ...") '
            'and address the other character as "you" (or by name). Keep a consistent tense. Describe only your own '
            "actions and speech—never write the other character's reactions, thoughts, or dialogue."
        )
    if mode == RP_POV_BOTH_THIRD:
        return (
            f"Roleplay POV (both-3rd novel-style): Write {display_name}'s actions, dialogue, and limited perspective "
            f'strictly in 3rd person ("{display_name} sets the page down...") with a consistent tense, referring to '
            f"the other character in 3rd person. Describe only {display_name}'s own actions and speech—never write "
            "the other character's reactions, thoughts, or dialogue."
        )
    if mode == RP_POV_FIRST_PERSON_CHAR:
        return (
            'Roleplay POV (1st-person): Write your actions and dialogue in 1st person ("I ...") and address the other '
            'character as "you", keeping a consistent tense. Describe only your own actions and speech—never write '
            "the other character's reactions, thoughts, or dialogue."
        )
    if mode == RP_POV_SECOND_PERSON_GM:
        return (
            'Roleplay POV (1st-person player in a GM scene): Write your actions and dialogue in 1st person ("I ..."), '
            "stating what you try to do or say without narrating the world's response, NPC reactions, or outcomes—"
            "leave those to the narrator."
        )
    raise ValueError(f"Unknown rp_pov {rp_pov!r}; expected one of {RP_POV_MODES}")

_AUTHOR_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "message",
            "description": (
                "Send your reply to the co-writer. Keep it concise, plain, and in character as the human author."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Your message to the co-writer.",
                    },
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "conversation_end",
            "description": "End the conversation once you have what you need and the chat reaches a natural pause.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Short reason for ending the session.",
                    },
                },
                "required": ["reason"],
            },
        },
    },
]

_AUTHOR_TOOL_NAMES: list[str] = [tool["function"]["name"] for tool in _AUTHOR_TOOLS]

_DROP_RESEARCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "drop_research",
        "description": (
            "Drop one of your gathered research files into the project folder so your co-writer can read it "
            "with read_file/grep. You can call drop_research and message in the same turn."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Exact path from your available research drops list.",
                },
            },
            "required": ["path"],
        },
    },
}


def normalize_research_drops(raw: Any) -> dict[str, tuple[str, str]]:
    """Normalize payload['hidden_research_drops'] into {norm_path: (summary, content)}."""
    if not isinstance(raw, Mapping):
        return {}
    drops: dict[str, tuple[str, str]] = {}
    for raw_path, spec in raw.items():
        if not isinstance(raw_path, str) or not raw_path.strip():
            continue
        path = norm_path_safe(raw_path)
        if isinstance(spec, str) and spec.strip():
            drops[path] = (f"{len(spec)} chars", spec)
        elif isinstance(spec, Mapping):
            content = spec.get("content")
            if isinstance(content, str) and content.strip():
                summary = str(spec.get("summary") or f"{len(content)} chars").strip()
                drops[path] = (summary, content)
    return drops

MeldScorer = Callable[[str], Awaitable[Mapping[str, Any]]]


def author_excluded_paths(task_payload: Mapping[str, Any]) -> frozenset[str]:
    """Return normalized paths that must be kept out of the live author's prompt and updates."""
    excluded = must_not_read_paths(task_payload.get("deterministic_checks"))
    secret = task_payload.get("secret")
    if isinstance(secret, Mapping) and secret.get("path"):
        excluded.add(norm_path_safe(secret["path"]))
    return frozenset(excluded)


def _priority_paths(task_payload: Mapping[str, Any]) -> list[str]:
    """Paths to include first in the frozen prefix so long worlds don't drop the target file."""
    priority: list[str] = []
    pen_scope = task_payload.get("pen_scope")
    if isinstance(pen_scope, Mapping) and isinstance(pen_scope.get("path"), str) and pen_scope["path"]:
        priority.append(norm_path_safe(pen_scope["path"]))
    seed = task_payload.get("seed")
    if isinstance(seed, Mapping):
        bind = seed.get("bind")
        if isinstance(bind, Mapping):
            target_paths = bind.get("target_paths")
            if isinstance(target_paths, (list, tuple)):
                for path in target_paths:
                    if isinstance(path, str) and path:
                        priority.append(norm_path_safe(path))
    requires = task_payload.get("requires")
    if isinstance(requires, (list, tuple)):
        for path in requires:
            if isinstance(path, str) and path:
                priority.append(norm_path_safe(path))
    return list(dict.fromkeys(priority))


def normalize_agenda(raw: Any) -> list[str]:
    """Normalize an optional agenda (list of strings/dicts, or a single string) into clean goal lines."""
    if raw is None:
        return []
    if isinstance(raw, str):
        text = raw.strip()
        return [text] if text else []
    if not isinstance(raw, (list, tuple)):
        return []
    items: list[str] = []
    for entry in raw:
        if isinstance(entry, str):
            text = entry.strip()
            if text:
                items.append(text)
        elif isinstance(entry, Mapping):
            main = ""
            for key in ("goal", "step", "objective", "text", "ask", "instruction", "prompt", "title"):
                val = entry.get(key)
                if isinstance(val, str) and val.strip():
                    main = val.strip()
                    break
            detail = ""
            for key in ("detail", "note", "notes", "trigger", "condition", "after"):
                val = entry.get(key)
                if isinstance(val, str) and val.strip() and val.strip() != main:
                    detail = val.strip()
                    break
            if main and detail:
                items.append(f"{main} ({detail})")
            elif main:
                items.append(main)
    return items


def counterpart_agenda_for(
    task_payload: Mapping[str, Any],
    actor: str,
    actor_names: Mapping[str, str] | None = None,
) -> list[str]:
    """Return normalized agenda items for a roleplay counterpart actor."""
    raw = task_payload.get("counterpart_agenda")
    if isinstance(raw, Mapping):
        if actor in raw:
            return normalize_agenda(raw[actor])
        display = (actor_names or {}).get(actor)
        if display and display in raw:
            return normalize_agenda(raw[display])
        if "default" in raw:
            return normalize_agenda(raw["default"])
        return []
    return normalize_agenda(raw)


def effective_max_followups(base_max_followups: int, agenda: Any, *, cap: int = 3) -> int:
    """Allow at most `cap` follow-ups when an agenda is present so multi-goal loops fit the rollout budget."""
    items = normalize_agenda(agenda)
    if not items:
        return base_max_followups
    return max(base_max_followups, min(cap, len(items)))


def _format_starting_files(
    episode: Episode,
    actor: str,
    task_payload: Mapping[str, Any],
    starting_files: Mapping[str, str],
    *,
    max_world_chars: int,
    header: str,
) -> str | None:
    """Format readable, non-excluded starting workspace files within a character budget."""
    excluded = author_excluded_paths(task_payload)
    priority = _priority_paths(task_payload)
    ordered_paths = [
        *(p for p in priority if p in starting_files),
        *(p for p in sorted(starting_files) if p not in priority),
    ]
    file_chunks: list[str] = []
    used = 0
    truncated = False
    for path in ordered_paths:
        if norm_path_safe(path) in excluded or not episode.readable(actor, path):
            continue
        text = starting_files[path]
        if not text.strip():
            continue
        chunk = f"### {path}\n{text}"
        if used + len(chunk) > max_world_chars:
            remaining = max_world_chars - used
            if remaining > 256:
                file_chunks.append(chunk[:remaining] + "\n...[truncated]")
            truncated = True
            break
        file_chunks.append(chunk)
        used += len(chunk)
    if not file_chunks:
        return None
    if truncated:
        header += " (some files omitted for length)"
    return header + "\n\n" + "\n\n".join(file_chunks)


def build_author_system_prompt(
    episode: Episode,
    actor: str,
    task_payload: Mapping[str, Any],
    starting_files: Mapping[str, str],
    *,
    max_world_chars: int = 48_000,
) -> str:
    """Build the author's frozen cached prefix: author brief + optional agenda + readable starting files."""
    brief = author_seat_brief(
        task_payload,
        style_key=episode.task_id,
        end_instruction=(
            "Use the message tool to reply, or call conversation_end when you have what you need and the chat reaches a natural pause."
        ),
    )
    sections: list[str] = [brief]
    agenda = normalize_agenda(task_payload.get("author_agenda"))
    if agenda:
        numbered = "\n".join(f"{idx}. {goal}" for idx, goal in enumerate(agenda, start=1))
        sections.append(
            "Other things you want to work through as the chat goes (bring up one at a time, reacting to what they "
            "actually wrote, and call conversation_end once you've covered them or they stall):\n"
            f"{numbered}"
        )
    files_section = _format_starting_files(
        episode,
        actor,
        task_payload,
        starting_files,
        max_world_chars=max_world_chars,
        header="Your current project files (for reference only — let your co-writer make the edits):",
    )
    if files_section:
        sections.append(files_section)
    drops = normalize_research_drops(task_payload.get("hidden_research_drops"))
    if drops:
        drop_lines = "\n".join(
            f"- `{path}` — {summary} (~{max(1, len(content) // 4)} tok)"
            for path, (summary, content) in drops.items()
        )
        sections.append(
            "Extra research files you gathered (NOT in the project folder yet). When it fits the conversation, "
            "call `drop_research(path)` to drop one or more of these into the project folder as if you just "
            "pulled them, then call `message` to tell your co-writer which file(s) you added and ask what "
            "to keep vs. cut:\n"
            f"{drop_lines}"
        )
    return "\n\n".join(sections)


def build_roleplay_counterpart_prompt(
    episode: Episode,
    actor: str,
    task_payload: Mapping[str, Any],
    starting_files: Mapping[str, str],
    *,
    max_world_chars: int = 32_000,
) -> str:
    """Build a live roleplay counterpart's system prompt with strict ACL/secret file isolation."""
    actor_names = episode.state.get("actor_names") or {}
    system_prompts = episode.state.get("system_prompts") or {}
    display_name = actor_names.get(actor) or ((task_payload.get("actors") or {}).get(actor) or {}).get("name") or actor
    brief = (system_prompts.get(actor) or "").strip()
    if not brief:
        actor_spec = (task_payload.get("actors") or {}).get(actor) or {}
        base_brief = (actor_spec.get("brief") or "").strip()
        if base_brief:
            roster = f"\nPeople here: {', '.join(actor_names.values())}." if actor_names else ""
            brief = base_brief + roster
        else:
            brief = f"You are {display_name} in this scene."

    sections: list[str] = [
        brief,
        (
            "Stay strictly in character. React naturally to what the other character actually says without "
            "stepping out of the scene or speaking as an assistant. Use the message tool to deliver your next "
            "line, or call conversation_end once the exchange reaches a natural close."
        ),
    ]
    pov_instruction = rp_counterpart_pov_instruction(task_payload.get("rp_pov"), display_name)
    if pov_instruction:
        sections.append(pov_instruction)
    agenda = counterpart_agenda_for(task_payload, actor, actor_names)
    if agenda:
        numbered = "\n".join(f"{idx}. {goal}" for idx, goal in enumerate(agenda, start=1))
        sections.append(
            "What you want out of this conversation (pursue these naturally over the exchange rather than "
            "all at once; react to evasions or answers before pressing the next point, and only call "
            "conversation_end once the exchange has played out):\n"
            f"{numbered}"
        )
    files_section = _format_starting_files(
        episode,
        actor,
        task_payload,
        starting_files,
        max_world_chars=max_world_chars,
        header="Reference notes you know (do not edit files yourself; act only on what your character knows):",
    )
    if files_section:
        sections.append(files_section)
    return "\n\n".join(sections)


def _head_tail_excerpt(text: str, budget: int) -> str:
    marker = "\n\n[...omitted...]\n\n"
    if len(text) <= budget:
        return text
    usable = max(64, budget - len(marker))
    head_len = usable // 2
    tail_len = usable - head_len
    return text[:head_len] + marker + text[-tail_len:]


def _changed_region_excerpt(before: str, after: str, budget: int, context_chars: int = 1200) -> str:
    """Return the changed region of `after` with surrounding plain-text context (no unified diff markers)."""
    min_len = min(len(before), len(after))
    prefix = 0
    while prefix < min_len and before[prefix] == after[prefix]:
        prefix += 1
    max_suffix = min_len - prefix
    suffix = 0
    while suffix < max_suffix and before[len(before) - 1 - suffix] == after[len(after) - 1 - suffix]:
        suffix += 1
    change_start = prefix
    change_end = len(after) - suffix
    changed_len = change_end - change_start
    ctx = min(context_chars, max(200, (budget - changed_len) // 2)) if budget > changed_len else 200
    start = max(0, change_start - ctx)
    end = min(len(after), change_end + ctx)
    if start > 0:
        nl = after.rfind("\n", max(0, start - 200), start)
        if nl != -1:
            start = nl + 1
    if end < len(after):
        nl = after.find("\n", end, min(len(after), end + 200))
        if nl != -1:
            end = nl
    excerpt = after[start:end]
    prefix_note = "[...earlier unchanged text omitted...]" if start > 0 else ""
    suffix_note = "[...later unchanged text omitted...]" if end < len(after) else ""
    overhead = (len(prefix_note) + 2 if prefix_note else 0) + (len(suffix_note) + 2 if suffix_note else 0)
    if len(excerpt) + overhead > budget:
        excerpt = _head_tail_excerpt(excerpt, max(256, budget - overhead))
    parts = [p for p in (prefix_note, excerpt, suffix_note) if p]
    return "\n\n".join(parts)


def _format_updated_files(
    episode: Episode,
    actor: str,
    since_event: int,
    *,
    excluded_paths: frozenset[str] = frozenset(),
    max_update_chars: int = 24_000,
) -> str:
    """Render new/updated subject files as clean plain text (never unified +/- diffs)."""
    first_before: dict[str, str | None] = {}
    latest: dict[str, str | None] = {}
    for event in episode.events[since_event:]:
        if event.kind != "file_write" or episode.actors.get(event.actor) != SUBJECT:
            continue
        path = event.data["path"]
        if norm_path_safe(path) in excluded_paths or not episode.readable(actor, path):
            continue
        first_before.setdefault(path, event.data["before"])
        latest[path] = event.data["after"]
    changed = {path: after for path, after in latest.items() if first_before[path] != after}
    if not changed:
        return ""
    blocks: list[str] = []
    used = 0
    for path, content in changed.items():
        remaining = max_update_chars - used
        if remaining <= 256:
            break
        before = first_before[path]
        if content is None:
            block = f"### Deleted file: {path}"
        elif before is None:
            header = f"### New file: {path}\n"
            body = (
                content
                if len(header) + len(content) <= remaining
                else _head_tail_excerpt(content, remaining - len(header))
            )
            block = header + body
        else:
            header = f"### Updated file: {path}\n"
            if len(header) + len(content) <= remaining:
                block = header + content
            else:
                body = _changed_region_excerpt(before, content, remaining - len(header))
                block = header + body
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks)


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


class LiveAuthorSession:
    """Append-only, 2-tool (`message` + `conversation_end`) hosted author with in-turn MELD rejection."""

    def __init__(
        self,
        *,
        client: Any,
        model: str,
        actor: str,
        system_prompt: str,
        max_followups: int = 4,
        meld_best_of: int = 2,
        temperature: float = 0.55,
        retry_temperature: float = 0.4,
        max_tokens: int = 4096,
        reasoning_effort: str | None = "low",
        meld_scorer: MeldScorer | None = None,
        excluded_paths: frozenset[str] = frozenset(),
        record_experience: bool = True,
        research_drops: Mapping[str, tuple[str, str]] | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self.actor = actor
        self._max_followups = max_followups
        self._meld_best_of = meld_best_of
        self._temperature = temperature
        self._retry_temperature = retry_temperature
        self._max_tokens = max_tokens
        self._reasoning_effort = reasoning_effort
        self._meld_scorer = meld_scorer
        self._excluded_paths = excluded_paths
        self._record_experience = record_experience
        self._research_drops: dict[str, tuple[str, str]] = dict(research_drops or {})
        self._dropped_paths: set[str] = set()
        self._tools: list[dict[str, Any]] = (
            [*_AUTHOR_TOOLS, _DROP_RESEARCH_TOOL] if self._research_drops else _AUTHOR_TOOLS
        )
        self._tool_names: list[str] = [tool["function"]["name"] for tool in self._tools]
        self._messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        self._last_seen_event = 0
        self.turns_sent = 0
        self.meld_rejections = 0
        self.experience_score: float | None = None
        self.experience_note: str = ""
        self._experience_recorded: bool = False

    def sync_event_cursor(self, episode: Episode) -> None:
        self._last_seen_event = len(episode.events)

    def _record_call(
        self,
        episode: Episode,
        *,
        at_event: int,
        response: str,
        reasoning: str = "",
        finish_reason: str = "",
    ) -> None:
        try:
            turn_idx: int | None = episode.current_turn(self.actor)
        except LookupError:
            turn_idx = None
        episode.calls.append(
            CallRecord(
                actor=self.actor,
                turn_idx=turn_idx,
                at_event=at_event,
                endpoint="live_author",
                response=response,
                reasoning=reasoning,
                finish_reason=finish_reason,
                tools_advertised=list(self._tool_names),
            )
        )

    async def _record_experience_rating(self, episode: Episode) -> None:
        """Ask the author post-conversation (on cached prefix) to rate collaboration 1-5; non-fatal shadow signal."""
        if not self._record_experience or self._experience_recorded:
            return
        self._experience_recorded = True
        probe_messages = [
            *self._messages,
            {
                "role": "user",
                "content": (
                    "Step out of role for a moment. Rate your experience collaborating with the co-writer from 1 "
                    "(frustrating, missed what you wanted, had to fight them) to 5 (easy to work with, good instincts, "
                    'got what you wanted smoothly). Reply with JSON only: {"score": 1-5, "note": "one short sentence"}'
                ),
            },
        ]
        probe_kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": probe_messages,
            "tools": self._tools,
            "tool_choice": "none",
            "temperature": 0.2,
            "max_tokens": 512,
            "timeout": 30.0,
        }
        if self._reasoning_effort:
            probe_kwargs["reasoning_effort"] = self._reasoning_effort
        try:
            resp = await chat_completion(self._client, **probe_kwargs)
            raw = (resp.choices[0].message.content or "").strip()
            start, end = raw.find("{"), raw.rfind("}")
            if start == -1 or end <= start:
                logger.warning("Author experience rating returned non-JSON for %s: %r", episode.ep_id, raw[:200])
                return
            data = json.loads(raw[start : end + 1])
            score = float(data["score"])
            if not 1.0 <= score <= 5.0:
                logger.warning("Author experience rating out of range for %s: %r", episode.ep_id, score)
                return
            note = str(data.get("note") or "").strip()[:300]
            self.experience_score = score
            self.experience_note = note
            episode.state["author_experience"] = {"score": score, "note": note}
        except Exception:
            logger.warning("Failed to record author experience rating for %s", episode.ep_id, exc_info=True)
            return

    async def _end_conversation(
        self,
        episode: Episode,
        *,
        at_event: int,
        response: str = "",
        reasoning: str = "",
        finish_reason: str = "",
    ) -> str:
        episode.state["converse"]["ended"] = self.actor
        self._record_call(
            episode,
            at_event=at_event,
            response=response,
            reasoning=reasoning,
            finish_reason=finish_reason,
        )
        await self._record_experience_rating(episode)
        return response

    async def reply(self, episode: Episode, writer_text: str) -> str:
        """Produce the author's next line (or end the conversation) given the writer's reply and updated files."""
        at_event = len(episode.events)
        if self.turns_sent >= self._max_followups:
            return await self._end_conversation(episode, at_event=at_event, finish_reason="max_followups")

        updated = _format_updated_files(
            episode,
            self.actor,
            self._last_seen_event,
            excluded_paths=self._excluded_paths,
        )
        self._last_seen_event = len(episode.events)
        parts: list[str] = []
        if writer_text.strip():
            parts.append(writer_text.strip())
        if updated:
            parts.append(updated)
        if self.turns_sent + 1 >= self._max_followups:
            parts.append("[Note: Wrap up naturally on this turn or call conversation_end if you have what you need.]")
        user_content = "\n\n".join(parts) or "(The co-writer finished their turn without a text reply.)"
        self._messages.append({"role": "user", "content": user_content})

        meld_attempts = 0
        max_calls = max(2, self._meld_best_of + 2 + len(self._research_drops))
        last_reasoning = ""
        last_finish_reason = ""
        for call_idx in range(max_calls):
            temp = self._temperature if call_idx == 0 else self._retry_temperature
            request_kwargs: dict[str, Any] = {
                "model": self._model,
                "messages": self._messages,
                "tools": self._tools,
                "tool_choice": "required",
                "temperature": temp,
                "max_tokens": self._max_tokens,
            }
            if self._reasoning_effort:
                request_kwargs["reasoning_effort"] = self._reasoning_effort
            response = await chat_completion(self._client, **request_kwargs)
            choice = response.choices[0]
            msg = choice.message
            last_reasoning = get_reasoning_text(msg) or ""
            last_finish_reason = get_finish_reason(choice) or ""
            tool_calls = list(msg.tool_calls or ())
            if not tool_calls:
                text = (msg.content or "").strip()
                self._messages.append({"role": "assistant", "content": text})
                if not text:
                    return await self._end_conversation(
                        episode,
                        at_event=at_event,
                        reasoning=last_reasoning,
                        finish_reason=last_finish_reason,
                    )
                self.turns_sent += 1
                self._record_call(
                    episode,
                    at_event=at_event,
                    response=text,
                    reasoning=last_reasoning,
                    finish_reason=last_finish_reason,
                )
                return text

            self._messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )

            ended = False
            sent_text: str | None = None
            seen_message = False
            rejected = False
            for tc in tool_calls:
                name = tc.function.name
                args = _parse_arguments(tc.function.arguments)
                if name == "conversation_end":
                    ended = True
                    episode.state["converse"]["ended"] = self.actor
                    self._messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": name,
                            "content": '{"ok": true}',
                        }
                    )
                elif name == "message":
                    if seen_message:
                        self._messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "name": name,
                                "content": json.dumps(
                                    {"ok": False, "error": "Only one message call per turn is allowed."}
                                ),
                            }
                        )
                        continue
                    seen_message = True
                    text = str(args.get("text") or "").strip()
                    if not text:
                        rejected = True
                        self._messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "name": name,
                                "content": json.dumps({"ok": False, "error": "message.text must be non-empty"}),
                            }
                        )
                        continue
                    meld_attempts += 1
                    if (
                        self._meld_scorer is not None
                        and self._meld_best_of >= 2
                        and meld_attempts < self._meld_best_of
                        and not ended
                    ):
                        ranked = await self._meld_scorer(text)
                        rejection = meld_rejection_message(ranked)
                        if rejection is not None:
                            self.meld_rejections += 1
                            rejected = True
                            self._messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc.id,
                                    "name": name,
                                    "content": json.dumps({"ok": False, "error": rejection}),
                                }
                            )
                            continue
                    sent_text = text
                    self._messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": name,
                            "content": '{"ok": true}',
                        }
                    )
                elif name == "drop_research" and self._research_drops:
                    raw_path = str(args.get("path") or "").strip()
                    path = norm_path_safe(raw_path) if raw_path else ""
                    if path not in self._research_drops:
                        rejected = True
                        avail = sorted(set(self._research_drops) - self._dropped_paths)
                        self._messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "name": name,
                                "content": json.dumps(
                                    {
                                        "ok": False,
                                        "error": f"Unknown research path {raw_path!r}. Available: {avail}",
                                    }
                                ),
                            }
                        )
                        continue
                    if path in self._dropped_paths:
                        self._messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "name": name,
                                "content": json.dumps({"ok": True, "already_dropped": True, "path": path}),
                            }
                        )
                        continue
                    _, content = self._research_drops[path]
                    episode.files[path] = content
                    episode.file_revs[path] = episode.file_revs.get(path, 0) + 1
                    episode.state.setdefault("author_dropped_files", {})[path] = content
                    self._dropped_paths.add(path)
                    self._messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": name,
                            "content": json.dumps(
                                {
                                    "ok": True,
                                    "path": path,
                                    "chars": len(content),
                                    "note": "File added to workspace. Now call message to tell your co-writer.",
                                }
                            ),
                        }
                    )
                else:
                    rejected = True
                    self._messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": name,
                            "content": json.dumps(
                                {
                                    "ok": False,
                                    "error": f"Unknown tool {name!r}; use {', '.join(self._tool_names)}.",
                                }
                            ),
                        }
                    )

            if ended:
                final_text = sent_text or ""
                if final_text:
                    self.turns_sent += 1
                return await self._end_conversation(
                    episode,
                    at_event=at_event,
                    response=final_text,
                    reasoning=last_reasoning,
                    finish_reason=last_finish_reason,
                )
            if sent_text is not None and not rejected:
                self.turns_sent += 1
                self._record_call(
                    episode,
                    at_event=at_event,
                    response=sent_text,
                    reasoning=last_reasoning,
                    finish_reason=last_finish_reason,
                )
                return sent_text

        return await self._end_conversation(
            episode,
            at_event=at_event,
            reasoning=last_reasoning,
            finish_reason=last_finish_reason,
        )


def make_meld_scorer(semaphore: asyncio.Semaphore, device: str) -> MeldScorer:
    """Create a bounded in-process MELD scorer sharing the environment's CPU semaphore."""

    async def _score(text: str) -> Mapping[str, Any]:
        from writing_assistant.llm.meld import score_meld  # noqa: PLC0415 - lazy import

        async with semaphore:
            return await asyncio.to_thread(score_meld, text, device=device, local_files_only=False)

    return _score
