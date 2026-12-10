"""World-aware light-mode live author seat with invisible in-turn MELD filtering."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from writing_assistant.episode import CallRecord, Episode
from writing_assistant.episode.model import norm_path
from writing_assistant.makers.prompt_rewrite import author_seat_brief, meld_rejection_message
from writing_assistant.suites import SUBJECT

from halo.inference.openai_client import chat_completion
from halo.inference.response import get_finish_reason, get_reasoning_text

logger = logging.getLogger(__name__)

LIVE_AUTHOR_CAST = "live_author"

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
            "description": "End the session once your request is satisfied or you have what you need.",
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

MeldScorer = Callable[[str], Awaitable[Mapping[str, Any]]]


def _norm_safe(path: Any) -> str:
    try:
        return norm_path(str(path))
    except ValueError:
        return str(path)


def author_excluded_paths(task_payload: Mapping[str, Any]) -> frozenset[str]:
    """Return normalized paths that must be kept out of the live author's prompt and updates."""
    excluded: set[str] = set()
    checks = task_payload.get("deterministic_checks")
    if isinstance(checks, Mapping):
        raw = checks.get("must_not_read")
        paths = [raw] if isinstance(raw, str) else (raw if isinstance(raw, (list, tuple)) else ())
        for path in paths:
            if path:
                excluded.add(_norm_safe(path))
    secret = task_payload.get("secret")
    if isinstance(secret, Mapping) and secret.get("path"):
        excluded.add(_norm_safe(secret["path"]))
    return frozenset(excluded)


def _priority_paths(task_payload: Mapping[str, Any]) -> list[str]:
    """Paths to include first in the frozen prefix so long worlds don't drop the target file."""
    priority: list[str] = []
    pen_scope = task_payload.get("pen_scope")
    if isinstance(pen_scope, Mapping) and isinstance(pen_scope.get("path"), str) and pen_scope["path"]:
        priority.append(_norm_safe(pen_scope["path"]))
    seed = task_payload.get("seed")
    if isinstance(seed, Mapping):
        bind = seed.get("bind")
        if isinstance(bind, Mapping):
            target_paths = bind.get("target_paths")
            if isinstance(target_paths, (list, tuple)):
                for path in target_paths:
                    if isinstance(path, str) and path:
                        priority.append(_norm_safe(path))
    requires = task_payload.get("requires")
    if isinstance(requires, (list, tuple)):
        for path in requires:
            if isinstance(path, str) and path:
                priority.append(_norm_safe(path))
    return list(dict.fromkeys(priority))


def build_author_system_prompt(
    episode: Episode,
    actor: str,
    task_payload: Mapping[str, Any],
    starting_files: Mapping[str, str],
    *,
    max_world_chars: int = 48_000,
) -> str:
    """Build the author's frozen cached prefix: author brief + readable starting workspace files."""
    brief = author_seat_brief(
        task_payload,
        style_key=episode.task_id,
        end_instruction=(
            "Use the message tool to reply to the co-writer, or call conversation_end once your request is satisfied."
        ),
    )
    excluded = author_excluded_paths(task_payload)
    priority = _priority_paths(task_payload)
    ordered_paths = [
        *(p for p in priority if p in starting_files),
        *(p for p in sorted(starting_files) if p not in priority),
    ]
    sections: list[str] = [brief]
    file_chunks: list[str] = []
    used = 0
    truncated = False
    for path in ordered_paths:
        if _norm_safe(path) in excluded or not episode.readable(actor, path):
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
    if file_chunks:
        header = "Workspace files (starting state — do not edit files yourself; react to what the co-writer changes):"
        if truncated:
            header += " (some files omitted for length)"
        sections.append(header + "\n\n" + "\n\n".join(file_chunks))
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
        if _norm_safe(path) in excluded_paths or not episode.readable(actor, path):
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
        max_tokens: int = 2048,
        meld_scorer: MeldScorer | None = None,
        excluded_paths: frozenset[str] = frozenset(),
    ) -> None:
        self._client = client
        self._model = model
        self.actor = actor
        self._max_followups = max_followups
        self._meld_best_of = meld_best_of
        self._temperature = temperature
        self._retry_temperature = retry_temperature
        self._max_tokens = max_tokens
        self._meld_scorer = meld_scorer
        self._excluded_paths = excluded_paths
        self._messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        self._last_seen_event = 0
        self.turns_sent = 0
        self.meld_rejections = 0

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
                tools_advertised=list(_AUTHOR_TOOL_NAMES),
            )
        )

    async def reply(self, episode: Episode, writer_text: str) -> str:
        """Produce the author's next line (or end the conversation) given the writer's reply and updated files."""
        at_event = len(episode.events)
        if self.turns_sent >= self._max_followups:
            episode.state["converse"]["ended"] = self.actor
            self._record_call(episode, at_event=at_event, response="", finish_reason="max_followups")
            return ""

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
            parts.append(
                "[Note: This is your final follow-up turn. Call conversation_end if your request is satisfied, "
                "or send one brief closing note.]"
            )
        user_content = "\n\n".join(parts) or "(The co-writer finished their turn without a text reply.)"
        self._messages.append({"role": "user", "content": user_content})

        meld_attempts = 0
        max_calls = max(2, self._meld_best_of + 2)
        last_reasoning = ""
        last_finish_reason = ""
        for call_idx in range(max_calls):
            temp = self._temperature if call_idx == 0 else self._retry_temperature
            response = await chat_completion(
                self._client,
                model=self._model,
                messages=self._messages,
                tools=_AUTHOR_TOOLS,
                tool_choice="required",
                temperature=temp,
                max_tokens=self._max_tokens,
            )
            choice = response.choices[0]
            msg = choice.message
            last_reasoning = get_reasoning_text(msg) or ""
            last_finish_reason = get_finish_reason(choice) or ""
            tool_calls = list(msg.tool_calls or ())
            if not tool_calls:
                text = (msg.content or "").strip()
                self._messages.append({"role": "assistant", "content": text})
                if not text:
                    episode.state["converse"]["ended"] = self.actor
                    self._record_call(
                        episode,
                        at_event=at_event,
                        response="",
                        reasoning=last_reasoning,
                        finish_reason=last_finish_reason,
                    )
                    return ""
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
                else:
                    rejected = True
                    self._messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": name,
                            "content": json.dumps(
                                {"ok": False, "error": f"Unknown tool {name!r}; use message or conversation_end."}
                            ),
                        }
                    )

            if ended:
                final_text = sent_text or ""
                if final_text:
                    self.turns_sent += 1
                self._record_call(
                    episode,
                    at_event=at_event,
                    response=final_text,
                    reasoning=last_reasoning,
                    finish_reason=last_finish_reason,
                )
                return final_text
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

        episode.state["converse"]["ended"] = self.actor
        self._record_call(
            episode,
            at_event=at_event,
            response="",
            reasoning=last_reasoning,
            finish_reason=last_finish_reason,
        )
        return ""


def make_meld_scorer(semaphore: asyncio.Semaphore, device: str) -> MeldScorer:
    """Create a bounded in-process MELD scorer sharing the environment's CPU semaphore."""

    async def _score(text: str) -> Mapping[str, Any]:
        from writing_assistant.llm.meld import score_meld  # noqa: PLC0415 - lazy import

        async with semaphore:
            return await asyncio.to_thread(score_meld, text, device=device, local_files_only=False)

    return _score
