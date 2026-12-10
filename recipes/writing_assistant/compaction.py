"""Keep a bounded memory of earlier actor-visible turns without changing sampled turns."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from halo.environments.episodes.messages import Message, engine_view

_HEADER = "[Compacted earlier turns]"
_COMPACTION_PROMPT_BASE = (
    "Context is being compacted. Summarize the earlier turns so you can continue seamlessly: "
    "decisions made, files created or edited, canon facts, open threads, and what the author asked for."
)
_HISTORY_LOOKUP_HINT = " You can use `history_lookup` later if you need exact wording from earlier turns."
_COMPACTION_PROMPT_TAIL = " Reply with plain text only (no tool calls) and stay concise."


def message_tokens(message: Message) -> int:
    body = message.content + (message.thinking or "") + (message.name or "") + (message.tool_call_id or "")
    if message.tool_calls:
        body += json.dumps(message.tool_calls, ensure_ascii=False)
    return (len(body) + 3) // 4 + 4


def schema_tokens(tool_schemas: Sequence[Mapping[str, Any]]) -> int:
    if not tool_schemas:
        return 0
    return (len(json.dumps(tool_schemas, ensure_ascii=False)) + 3) // 4 + 4


def _beats(message: Message) -> list[str]:
    if message.role == "tool":
        if message.name not in ("read", "write", "edit", "ls", "move", "delete", "message", "conversation_end"):
            return []
        # A large result can already be truncated by the observation cap.
        try:
            result = json.loads(message.content)
        except ValueError:
            return [f"- {message.name} result: {message.content[:200]}"]
        if not result["ok"]:
            return [f"- {message.name} failed: {result['error'][:200]}"]
        if message.name == "move":
            detail = f"{result['src']} -> {result['dst']}"
        elif message.name == "ls":
            detail = ", ".join(file["path"] for file in result["files"]) or "no visible files"
        else:
            detail = " ".join(str(result.get(key, "")) for key in ("path", "text")).strip()
        return [f"- {message.name}: {detail[:200]}" if detail else f"- {message.name} succeeded"]
    beats = [f"- {message.role}: {message.content.strip()[:200]}"] if message.content.strip() else []
    for call in message.tool_calls or ():
        function = call["function"]
        if function["name"] == "message":
            args = function.get("arguments", {})
            try:
                args = json.loads(args) if isinstance(args, str) else args
            except ValueError:
                continue
            if isinstance(args, dict) and args.get("text"):
                beats.append(f"- assistant (message {args.get('to', [])}): {str(args['text'])[:200]}")
    return beats


@dataclass(frozen=True)
class Compaction:
    prompt_tokens: int
    keep_recent_tokens: int

    @dataclass(frozen=True, slots=True)
    class Plan:
        actor: str
        keep_from: int
        memory_tokens: int
        fallback_summary: str
        current_prompt_tokens: int

        @property
        def max_chars(self) -> int:
            return self.memory_tokens * 4

        def to_snapshot(self) -> "Compaction.Snapshot":
            return Compaction.Snapshot(
                role="user",
                content=self.fallback_summary,
                actor=self.actor,
                keep_from=self.keep_from,
            )

    @dataclass(slots=True)
    class Snapshot(Message):
        actor: str = ""
        keep_from: int = 0
        skip_start: int = -1
        skip_end: int = -1

    def __post_init__(self) -> None:
        if not 0 <= self.keep_recent_tokens < self.prompt_tokens:
            raise ValueError("Compaction needs 0 <= keep recent < context window minus reserve.")

    @staticmethod
    def prompt_message(*, has_history_lookup: bool = True) -> Message:
        hint = _HISTORY_LOOKUP_HINT if has_history_lookup else ""
        return Message.user(f"{_COMPACTION_PROMPT_BASE}{hint}{_COMPACTION_PROMPT_TAIL}")

    @staticmethod
    def render(snapshot: Snapshot | None, history: list[Message]) -> list[Message]:
        if snapshot is None:
            return history
        summary = f"{_HEADER}\n{snapshot.content}"
        if history and history[0].role == "user":
            return [replace(history[0], content=f"{summary}\n\n{history[0].content}"), *history[1:]]
        return [Message.user(summary), *history]

    def plan(
        self,
        actor: str,
        brief: str,
        prior: Snapshot | None,
        history: list[tuple[int, Message]],
        *,
        next_index: int,
        carry_reasoning: bool,
        tool_schemas: Sequence[Mapping[str, Any]] = (),
    ) -> Plan | None:
        if not history:
            return None
        visible = engine_view([message for _, message in history], carry_reasoning)
        sizes = list(map(message_tokens, visible))
        brief_tokens = message_tokens(Message.system(brief))
        tools_tokens = schema_tokens(tool_schemas)
        summary_tokens = message_tokens(Message.user(_HEADER + (prior.content if prior else "")))
        current_prompt_tokens = brief_tokens + tools_tokens + sum(sizes) + (summary_tokens if prior else 0)
        if current_prompt_tokens <= self.prompt_tokens:
            return None

        # Reserve at most a quarter of the prompt for memory, leaving room for both memory and recent turns.
        room = self.prompt_tokens - brief_tokens - tools_tokens - message_tokens(Message.user(_HEADER))
        if room < 0:
            raise ValueError(f"{actor}: the actor brief and tool schemas leave no room for compaction.")
        memory_tokens = min(1024, room // 4)
        recent_limit = min(self.keep_recent_tokens, room - memory_tokens)
        used = 0
        cut = len(history)
        for i in reversed(range(len(history))):
            used += sizes[i]
            if used > recent_limit:
                break
            # An assistant's calls and their tool replies must survive or be compacted together.
            if visible[i].role != "tool":
                cut = i

        # Never compact away the newest turn (assistant + its tool replies, or a trailing user delivery).
        last_turn = next((i for i in reversed(range(len(visible))) if visible[i].role != "tool"), None)
        if last_turn is not None:
            cut = min(cut, last_turn)
        if cut == 0:
            return None

        older = prior.content.splitlines() if prior else []
        for message in visible[:cut]:
            older.extend(" ".join(beat.split()) for beat in _beats(message))
        # Deduplicate and prefer recent beats when memory is full.
        selected = []
        remaining = memory_tokens * 4
        for beat in dict.fromkeys(reversed(older)):
            selected.append(beat[:remaining])
            remaining -= len(selected[-1]) + 1
            if remaining <= 0:
                break
        keep_from = history[cut][0] if cut < len(history) else next_index
        return self.Plan(
            actor=actor,
            keep_from=keep_from,
            memory_tokens=memory_tokens,
            fallback_summary="\n".join(reversed(selected)),
            current_prompt_tokens=current_prompt_tokens,
        )
