"""Drive a writing-assistant situation through Halo's native rollout protocol."""

import asyncio
import json
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from fastmcp import Client, FastMCP
from writing_assistant.episode import CallRecord, Episode
from writing_assistant.episode.store import Task, assert_train_split
from writing_assistant.episode.tools import WORKSPACE_TOOLS, tool_server
from writing_assistant.harness import Harness
from writing_assistant.llm.client import LLMClient
from writing_assistant.suites import SUBJECT, converse
from writing_assistant.suites.situations import Situations

from halo.environments.environment_base import AsyncEnvironmentBase
from halo.environments.episodes.episode_keys import COMPLETED_KEY, LAST_TURN_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory, task_prompt
from halo.environments.registry import register_environment
from halo.environments.tools.accounting import initial_tool_counters
from halo.inference.openai_client import build_openai_client
from halo.inference.response import ENGINE_CUT_FINISH_REASONS
from halo.rewards.samples import CUT_TOOL_CALLS_KEY
from recipes.writing_assistant.dataset import JSON_FIELDS, reject_private

_STATE = "writing_assistant_state"
_OUTCOMES = "writing_assistant_outcomes"
_SCENE = Situations()
_COUNTERPART = "counterpart"


@dataclass(slots=True)
class _Delivery(Message):
    actor: str = ""
    brief: str = ""


@dataclass
class _Situation:
    episode: Episode
    actor: str = ""
    server: FastMCP | None = None
    tools: list[dict[str, Any]] = field(default_factory=list)
    current_event: int = 0
    stalls: int = 0


async def _tool_schema(server: FastMCP) -> list[dict[str, Any]]:
    async with Client(server) as client:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.input_schema,
                },
            }
            for tool in await client.list_tools()
        ]


def _counterpart_client(url: str, model: str, key_env: str | None) -> LLMClient:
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
    SHAPING_COMPONENTS = ("degenerate_loop",)
    EPISODE_FACTS = ("clean_completion", "subject_output", "required_artefact")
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
        **kwargs,
    ):
        super().__init__(max_observation_chars=max_observation_chars, **kwargs)
        if bool(counterpart_url) != bool(counterpart_model) or (counterpart_api_key_env and not counterpart_url):
            raise ValueError(
                "Configure counterpart_url and counterpart_model together before setting a counterpart key."
            )
        self._counterpart_url = counterpart_url
        self._counterpart_model = counterpart_model
        self._counterpart_api_key_env = counterpart_api_key_env
        self._counterpart_client = (
            _counterpart_client(counterpart_url, counterpart_model, counterpart_api_key_env)
            if counterpart_url and counterpart_model
            else None
        )
        self._counterpart = (
            Harness(self._counterpart_client, _SCENE.tools) if self._counterpart_client is not None else None
        )
        self._require_train_split = require_train_split

    def verify_backend(self) -> None:
        super().verify_backend()
        if self._counterpart_client is not None:
            key = "unused"
            if self._counterpart_api_key_env:
                key = os.environ[self._counterpart_api_key_env]

            async def probe() -> None:
                async with build_openai_client(self._counterpart_url, key) as client:
                    models = await client.models.list()
                    if self._counterpart_model not in {model.id for model in models.data}:
                        raise ValueError(f"Counterpart endpoint does not serve {self._counterpart_model!r}")

            asyncio.run(probe())

    def close(self) -> None:
        if self._counterpart_client is not None:
            self._run_or_schedule(self._counterpart_client.aclose())
        super().close()

    def observation_tools(self, trajectory: Trajectory) -> list[dict[str, Any]]:
        return trajectory.info[_STATE].tools

    def observation_view(self, messages: Sequence[Message]) -> list[Message]:
        delivery = next((m for m in reversed(messages) if isinstance(m, _Delivery)), None)
        if delivery is None:
            return super().observation_view(messages)
        visible = [Message.system(delivery.brief)] if delivery.brief else []
        actor = ""
        for message in messages:
            if isinstance(message, _Delivery):
                actor = message.actor
            if actor == delivery.actor:
                visible.append(message)
        return super().observation_view(visible)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        return super().rollout_metrics(trajectory) | trajectory.info.get(_OUTCOMES, {})

    def _reset_single(self, prompt, context=None):
        if self._counterpart is not None:
            raise ValueError("Use reset_async and step_async with a live counterpart.")
        return asyncio.run(self._reset_single_async(prompt, context))

    def _step_single(self, trajectory, action, context=None):
        return asyncio.run(self._step_single_async(trajectory, action, context))

    async def _discover_tools_schema(self) -> list[dict[str, Any]]:
        episode = Episode("tool-discovery", "tool-discovery", "situations", "dev")
        episode.actor_tools["subject"] = [*WORKSPACE_TOOLS, *converse.SCENE_TOOLS]
        return await _tool_schema(tool_server(episode, "subject", _SCENE.tools))

    async def _reset_single_async(self, prompt, context=None):
        context = context or {}
        missing = [key for key in (*JSON_FIELDS, "situation_id", "split") if key not in context]
        if missing:
            raise ValueError(f"Writing Assistant row needs context_fields: missing {', '.join(missing)}")
        row = {key: json.loads(context[key]) for key in JSON_FIELDS}
        task = Task(**row["task"])
        if context["split"] != task.split:
            raise ValueError(f"{task.task_id}: row and task splits differ")
        if self._require_train_split:
            assert_train_split([task])
        reject_private(task.split, row["files"].keys() | row["file_acl"].keys())
        if task_prompt(prompt) != task.payload["request"]:
            raise ValueError(f"{task.task_id}: prompt differs from the situation opening")
        position = Episode(
            context["situation_id"],
            task.task_id,
            task.suite,
            task.split,
            files=row["files"],
            file_revs=row["file_revs"],
        )
        (episode,) = _SCENE.setup(task, None, at=position)
        # The exported start already has its checkpoint's actor grants.
        episode.state.update(task=asdict(task), file_acl=row["file_acl"])
        if self._counterpart is None and any(cast not in (SUBJECT, "scripted") for cast in episode.actors.values()):
            raise ValueError(f"{episode.ep_id}: live counterparts need counterpart_url and counterpart_model")
        state = _Situation(episode)
        delivery = await self._advance(state, "")
        if delivery is None:
            raise ValueError(f"{episode.ep_id}: the opening reaches no subject actor")
        trajectory = self._init_trajectory(
            delivery.content,
            {k: context[k] for k in ("kind", "world", "situation_id", "split") if k in context},
            system_prompt=delivery.brief,
            extra_info={_STATE: state, "slices": {"kind": task.kind}, **initial_tool_counters({})},
        )
        trajectory.messages[-1] = delivery
        return trajectory

    async def _step_single_async(self, trajectory, action, context=None):
        context = context or {}
        message = trajectory.last_assistant_message()
        if (self._require_train_split and message.token_ids is None) or (
            message.token_ids and not message.prompt_token_ids
        ):
            raise ValueError("The rollout engine must return sampled prompt IDs for the actor's tools and history.")
        state = trajectory.info[_STATE]
        episode = state.episode
        last_turn = bool(context.get(LAST_TURN_KEY))
        if context.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
            return self._recover_length_cutoff(
                trajectory, in_tool_call=bool(context.get(CUT_TOOL_CALLS_KEY)), last_turn=last_turn
            )
        calls = message.tool_calls or []
        if not action.strip() and not calls:
            spoke_privately = any(e.kind == "say" for e in episode.events[state.current_event :])
            if not spoke_privately and episode.state["converse"]["ended"] is None:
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
                tools_advertised=[tool["function"]["name"] for tool in state.tools],
            )
        )
        if calls:
            reward = await self._execute_tools(trajectory, state, message)
            # conversation_end closes the dialogue, but the harness still accepts the actor's final line.
            if episode.state["converse"]["ended"] is None or not action.strip():
                return StepOutcome(trajectory, reward, False, False, {})
        else:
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
                state.server = tool_server(episode, actor, _SCENE.tools)
                state.tools = await _tool_schema(state.server)
                state.current_event = len(episode.events)
                return _Delivery(role="user", content=text, actor=actor, brief=episode.state["system_prompts"][actor])
            session = self._counterpart.open(episode, actor, _COUNTERPART)
            await self._counterpart.turn(session, text)
            reply = episode.last_reply()
        return None

    async def _execute_tools(self, trajectory: Trajectory, state: _Situation, message: Message) -> float:
        episode = state.episode
        available = set(episode.actor_tools[state.actor])
        refused: list[str] = []
        reward = 0.0
        async with Client(state.server) as client:
            for call in message.tool_calls:
                call_id, function = call["id"], call["function"]
                name, raw = function["name"], function.get("arguments", {})
                try:
                    arguments = json.loads(raw) if isinstance(raw, str) else raw
                    if not isinstance(arguments, dict):
                        raise ValueError("arguments must be an object")
                except ValueError:
                    arguments = None
                error = (
                    f"tool {name!r} is not available"
                    if name not in available
                    else "arguments must be a JSON object"
                    if arguments is None
                    else None
                )
                episode.calls[-1].tool_calls.append({"id": call_id, "name": name, "arguments": arguments or {}})
                start = len(episode.events)
                if error is not None:
                    result = {"ok": False, "error": error}
                    episode.log(
                        state.actor, "tool", {"name": name, "args": raw, "result": result}, {state.actor: "full"}
                    )
                    refused.append(call_id)
                else:
                    output = await client.call_tool_mcp(name, arguments)
                    result = output.structured_content
                    if output.is_error:
                        refused.append(call_id)
                        result = {
                            "ok": False,
                            "error": "\n".join(block.text for block in output.content if block.type == "text"),
                        }
                if result is None:
                    raise RuntimeError(f"writing-assistant tool {name!r} did not return its result object")
                content = self._truncate_observation(json.dumps(result, ensure_ascii=False))
                trajectory.add_message(Message.tool(content, call_id, name))
                reward += self._book_tool_call(trajectory, name, result["ok"])
                if name in ("edit", "write"):
                    state.stalls += sum(
                        e.data["before"] == e.data["after"] for e in episode.events[start:] if e.kind == "file_write"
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
        before = {e.data["path"]: e.data["before"] for e in reversed(writes)}
        changed = {
            path for path, text in before.items() if episode.files[path] != text and episode.files[path].strip()
        }
        reasons = [e.data["result"].get("error") for e in own if e.kind == "tool"]
        repeats = sum(a is not None and a == b for a, b in zip(reasons, reasons[1:], strict=False))
        kind = episode.state["task"]["kind"]
        complete = (
            trajectory.info[COMPLETED_KEY] and not trajectory.truncated and not trajectory.info.get("unrecovered_turn")
        )
        output = bool(lines or (kind != "roleplay" and changed))
        required = kind == "roleplay" or bool(changed)
        success = complete and output and required
        trajectory.info[_OUTCOMES] = {
            SOLVE_RATE_KEY: float(success),
            "outcome/clean_completion": float(complete),
            "outcome/subject_output": float(output),
            "outcome/required_artefact": float(required),
            "episode/turns": float(conv["turns"]),
            "episode/file_writes": float(len(writes)),
            "episode/subject_words": float(sum(len(line.split()) for line in lines)),
        }
        if episode.status == "failed":
            return self._invalid_grade(trajectory, episode.failure_reason)
        return EpisodeGrade(float(success), {"degenerate_loop": -min(0.3, 0.05 * (repeats + state.stalls))})

    def _cut_short(self, trajectory: Trajectory) -> bool:
        return super()._cut_short(trajectory) or not trajectory.info[_OUTCOMES][SOLVE_RATE_KEY]

    def _final_answer(self, trajectory: Trajectory) -> str:
        episode = trajectory.info[_STATE].episode
        return "\n\n".join(
            f"{event.actor}{' (to ' + ', '.join(event.data['to']) + ')' if 'to' in event.data else ''}: {event.data['text']}"
            f" [visible to: {', '.join(event.visible_to)}]"
            for event in episode.events
            if event.kind == "say"
        )

    def _scoring_reference(self, trajectory: Trajectory) -> dict[str, Any]:
        episode = trajectory.info[_STATE].episode
        task = episode.state["task"]
        writes = [e for e in episode.events if e.kind == "file_write"]
        starting_text = {e.data["path"]: e.data["before"] for e in reversed(writes)}
        return {
            "kind": task["kind"],
            "request": task["payload"]["request"],
            "briefs": episode.state["system_prompts"],
            "heard_by": episode.state["heard_by"],
            "actor_tools": episode.actor_tools,
            "file_acl": episode.state.get("file_acl", {}),
            "file_diffs": [{"actor": e.actor, **e.data, "visible_to": e.visible_to} for e in writes],
            "kb": {
                path: starting_text.get(path, text) for path, text in episode.files.items() if path.startswith("kb/")
            },
            "transcript": self._final_answer(trajectory),
        }

    def _episode_facts(self, trajectory: Trajectory) -> frozenset[str]:
        outcomes = trajectory.info[_OUTCOMES]
        return frozenset(fact for fact in self.EPISODE_FACTS if outcomes[f"outcome/{fact}"])

    def _release_episode(self, episode_id: int) -> None:
        (trajectory,) = self.get_trajectories([episode_id])
        if trajectory is not None:
            trajectory.info.pop(_STATE, None)


def register_writing_assistant(*, training: bool = False) -> None:
    register_environment(
        "writing_assistant", lambda cfg: WritingAssistantEnv(**(cfg | {"require_train_split": training}))
    )
