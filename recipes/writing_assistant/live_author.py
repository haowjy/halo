"""World-aware light-mode live author seat with invisible in-turn MELD filtering."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from writing_assistant.episode import Episode
from writing_assistant.gm.prompt_rewrite import author_seat_brief, meld_rejection_message
from writing_assistant.suites import SUBJECT
from writing_assistant.suites.situations.world import PRIVATE_DIR, PRIVATE_NOTES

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

MeldScorer = Callable[[str], Awaitable[Mapping[str, Any]]]


def _is_private(path: str) -> bool:
    return path == PRIVATE_NOTES or path.startswith(f"{PRIVATE_DIR}/")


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
    sections: list[str] = [brief]
    file_chunks: list[str] = []
    used = 0
    truncated = False
    for path in sorted(starting_files):
        if _is_private(path) or not episode.readable(actor, path):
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


def _format_updated_files(
    episode: Episode,
    actor: str,
    since_event: int,
    *,
    max_update_chars: int = 24_000,
) -> str:
    """Render new/updated subject files as clean full text (never unified +/- diffs)."""
    latest: dict[str, str | None] = {}
    for event in episode.events[since_event:]:
        if event.kind != "file_write" or episode.actors.get(event.actor) != SUBJECT:
            continue
        path = event.data["path"]
        if _is_private(path) or not episode.readable(actor, path):
            continue
        if event.data["before"] == event.data["after"]:
            continue
        latest[path] = event.data["after"]
    if not latest:
        return ""
    blocks: list[str] = []
    used = 0
    for path, content in latest.items():
        block = f"### Deleted file: {path}" if content is None else f"### Updated file: {path}\n{content}"
        if used + len(block) > max_update_chars:
            remaining = max_update_chars - used
            if remaining > 256:
                blocks.append(block[:remaining] + "\n...[truncated]")
            break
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
        max_tokens: int = 512,
        meld_scorer: MeldScorer | None = None,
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
        self._messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        self._last_seen_event = 0
        self.turns_sent = 0
        self.meld_rejections = 0

    def sync_event_cursor(self, episode: Episode) -> None:
        self._last_seen_event = len(episode.events)

    async def reply(self, episode: Episode, writer_text: str) -> str:
        """Produce the author's next line (or end the conversation) given the writer's reply and updated files."""
        if self.turns_sent >= self._max_followups:
            episode.state["converse"]["ended"] = self.actor
            return ""

        updated = _format_updated_files(episode, self.actor, self._last_seen_event)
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
        for call_idx in range(max_calls):
            temp = self._temperature if call_idx == 0 else self._retry_temperature
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=self._messages,
                tools=_AUTHOR_TOOLS,
                tool_choice="required",
                temperature=temp,
                max_tokens=self._max_tokens,
            )
            msg = response.choices[0].message
            tool_calls = list(msg.tool_calls or ())
            if not tool_calls:
                text = (msg.content or "").strip()
                self._messages.append({"role": "assistant", "content": text})
                if not text:
                    episode.state["converse"]["ended"] = self.actor
                    return ""
                self.turns_sent += 1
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
                if sent_text:
                    self.turns_sent += 1
                    return sent_text
                return ""
            if sent_text is not None and not rejected:
                self.turns_sent += 1
                return sent_text

        episode.state["converse"]["ended"] = self.actor
        return ""


def make_meld_scorer(semaphore: asyncio.Semaphore, device: str) -> MeldScorer:
    """Create a bounded in-process MELD scorer sharing the environment's CPU semaphore."""

    async def _score(text: str) -> Mapping[str, Any]:
        from writing_assistant.llm.meld import score_meld  # noqa: PLC0415 - lazy import

        async with semaphore:
            return await asyncio.to_thread(score_meld, text, device=device, local_files_only=False)

    return _score
