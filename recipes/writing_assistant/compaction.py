"""Keep a bounded memory of earlier actor-visible turns without changing sampled turns."""

import json
from dataclasses import dataclass, replace

from halo.environments.episodes.messages import Message, engine_view

_HEADER = "[Compacted earlier turns]"


def _tokens(message: Message) -> int:
    body = message.content + (message.thinking or "") + (message.name or "") + (message.tool_call_id or "")
    if message.tool_calls:
        body += json.dumps(message.tool_calls, ensure_ascii=False)
    return (len(body) + 3) // 4 + 4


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
                beats.append(f"- assistant (message {args.get('actors', [])}): {str(args['text'])[:200]}")
    return beats


@dataclass(frozen=True)
class Compaction:
    prompt_tokens: int
    keep_recent_tokens: int

    @dataclass(slots=True)
    class Snapshot(Message):
        actor: str = ""
        keep_from: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.keep_recent_tokens < self.prompt_tokens:
            raise ValueError("Compaction needs 0 <= keep recent < context window minus reserve.")

    @staticmethod
    def render(snapshot: Snapshot | None, history: list[Message]) -> list[Message]:
        if snapshot is None:
            return history
        summary = f"{_HEADER}\n{snapshot.content}"
        if history and history[0].role == "user":
            return [replace(history[0], content=f"{summary}\n\n{history[0].content}"), *history[1:]]
        return [Message.user(summary), *history]

    def snapshot(
        self,
        actor: str,
        brief: str,
        prior: Snapshot | None,
        history: list[tuple[int, Message]],
        *,
        next_index: int,
        carry_reasoning: bool,
    ) -> Snapshot | None:
        if not history:
            return None
        visible = engine_view([message for _, message in history], carry_reasoning)
        sizes = list(map(_tokens, visible))
        brief_tokens = _tokens(Message.system(brief))
        summary_tokens = _tokens(Message.user(_HEADER + (prior.content if prior else "")))
        if brief_tokens + sum(sizes) + (summary_tokens if prior else 0) <= self.prompt_tokens:
            return None

        # Reserve at most a quarter of the prompt for memory, leaving room for both memory and recent turns.
        room = self.prompt_tokens - brief_tokens - _tokens(Message.user(_HEADER))
        if room < 0:
            raise ValueError(f"{actor}: the actor brief leaves no room for compaction.")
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
        return self.Snapshot(role="user", content="\n".join(reversed(selected)), actor=actor, keep_from=keep_from)
