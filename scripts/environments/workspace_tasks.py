"""One native tool-use episode lifecycle over Bubblewrap workspaces, routing each episode to its task's domain."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import replace

from halo.environments.episodes.episode_keys import CONTEXT_KEY, LAST_TURN_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.sandbox.bubblewrap import BubblewrapSandbox, BubblewrapSession
from halo.environments.tools.accounting import initial_tool_counters
from halo.environments.tools.pi import build_pi_system_prompt, build_pi_tools, verify_pi_search
from halo.environments.tools.pi_managed_bash import managed_bash_notices
from halo.rewards.samples import ScoringSample


class TaskDomain(ABC):
    """A source of workspace tasks: its records, workspace contents, grading and metrics. The host owns the tools, the
    sessions and the episode lifecycle; each hook receives the episode its task ID routed here."""

    @property
    @abstractmethod
    def task_ids(self) -> frozenset[str]: ...

    @abstractmethod
    def prompt(self, task_id: str) -> str: ...

    def system_prompt(self, task_id: str) -> str | None:
        """Optional per-task system prompt; None uses the host environment's default."""
        return None

    def opens_workspace(self, context: dict | None) -> bool:
        """Whether a step with ``context`` opens the episode's workspace when it has none yet."""
        return True

    @abstractmethod
    def prepare_workspace(self, session: BubblewrapSession, task_id: str) -> None: ...

    def verify_workspace(self, session: BubblewrapSession) -> None:
        """Raise if this host cannot build a workspace for the domain's tasks."""
        return None

    def closed_tools_reply(self, trajectory: Trajectory) -> str | None:
        """The reply to every tool call while the episode takes only a text answer, or None while tools are open."""
        return None

    def follow_up(
        self, trajectory: Trajectory, action: str, session: BubblewrapSession | None, *, last_turn: bool
    ) -> str | None:
        """A user message that continues the episode after a text answer, or None to let the answer end it."""
        return None

    def observe_tools(self, trajectory: Trajectory, results: list) -> None:
        """Record what this turn's tool results show, before the host appends its notices."""
        return None

    @abstractmethod
    def grade(self, host: "WorkspaceTaskEnvironment", trajectory: Trajectory) -> EpisodeGrade: ...

    def work_end(self, trajectory: Trajectory) -> int | None:
        """Index just past the reply that ended the work, when an exchange the judges should not see follows it."""
        return None

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        return {}


class WorkspaceTaskEnvironment(NativeToolUseEnvironment):
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    def __init__(self, domains: Sequence[TaskDomain], **kwargs):
        self._routes: dict[str, TaskDomain] = {}
        for domain in domains:
            if duplicates := self._routes.keys() & domain.task_ids:
                raise ValueError(f"Task IDs occur in two task sources: {', '.join(sorted(duplicates))}")
            self._routes |= dict.fromkeys(domain.task_ids, domain)
        self._domains = tuple(domains)
        self._sessions: dict[int, BubblewrapSession] = {}
        self.sandbox = BubblewrapSandbox()
        kwargs.setdefault("max_observation_chars", 0)
        kwargs.setdefault("system_prompt", build_pi_system_prompt(include_search=True, managed_bash=True))
        super().__init__(
            tool_registry=build_pi_tools(self._active_session, include_search=True, managed_bash=True),
            **kwargs,
        )

    @property
    def task_ids(self) -> frozenset[str]:
        return frozenset(self._routes)

    def verify_backend(self) -> None:
        super().verify_backend()
        with self.sandbox.open_session() as session:
            verify_pi_search(session)
            for domain in self._domains:
                domain.verify_workspace(session)

    def close(self) -> None:
        self.cleanup(list(self._sessions))
        self.sandbox.close()
        super().close()

    def session(self, trajectory: Trajectory) -> BubblewrapSession | None:
        """The episode's workspace, or None before it opened one."""
        return self._sessions.get(trajectory.info["episode_id"])

    def _domain(self, trajectory: Trajectory) -> TaskDomain:
        return self._routes[trajectory.info[CONTEXT_KEY]["id"]]

    def _reset_single(self, prompt, context=None):
        task_id = (context or {}).get("id")
        if task_id not in self._routes:
            raise ValueError(f"Unknown task ID {task_id!r}; carry the id column in context_fields")
        domain = self._routes[task_id]
        system_prompt = domain.system_prompt(task_id)
        return self._init_trajectory(
            domain.prompt(task_id),
            {"id": task_id},
            system_prompt=self.system_prompt if system_prompt is None else system_prompt,
            extra_info=initial_tool_counters(self.tool_budgets),
        )

    def _step_single(self, trajectory, action, context=None):
        domain = self._domain(trajectory)
        episode_id = trajectory.info["episode_id"]
        if episode_id not in self._sessions and domain.opens_workspace(context):
            session = self.sandbox.open_session()
            try:
                domain.prepare_workspace(session, trajectory.info[CONTEXT_KEY]["id"])
            except BaseException:
                session.close()
                raise
            self._sessions[episode_id] = session
        if (reply := domain.closed_tools_reply(trajectory)) is not None:
            calls = trajectory.last_assistant_message().tool_calls
            for call in self._coerce_tool_calls(calls or []):
                trajectory.add_message(Message.tool(reply, call.id, call.name))
            return self._finalize_text_response(
                trajectory, "" if calls else action, last_turn=bool((context or {}).get(LAST_TURN_KEY))
            )
        return super()._step_single(trajectory, action, context)

    def _finalize_text_response(self, trajectory: Trajectory, action: str, *, last_turn: bool) -> StepOutcome:
        last_turn = last_turn or trajectory.num_turns >= self.max_turns
        prompt = self._domain(trajectory).follow_up(trajectory, action, self.session(trajectory), last_turn=last_turn)
        if prompt is not None:
            trajectory.add_message(Message.user(prompt))
            return StepOutcome(trajectory, reward=0.0, done=False, truncated=False, info={})
        return super()._finalize_text_response(trajectory, action, last_turn=last_turn)

    def _record_tool_interaction(self, results, trajectory):
        self._domain(trajectory).observe_tools(trajectory, results)
        # Native tool chat templates require every tool reply to answer a call from this turn.
        if (
            results
            and all(result.sandbox_fault is None for result in results)
            and (notice := managed_bash_notices(self._sessions[trajectory.info["episode_id"]]))
        ):
            results[-1].append_text(f"\n\n{notice}")
        return super()._record_tool_interaction(results, trajectory)

    def _grade_episode(self, trajectory, context=None) -> EpisodeGrade:
        return self._domain(trajectory).grade(self, trajectory)

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        answer = super()._final_answer(trajectory)
        if answer is None or (end := self._domain(trajectory).work_end(trajectory)) is None:
            return answer
        return trajectory.messages[end - 1].content

    def _scoring_sample(self, trajectory: Trajectory) -> ScoringSample:
        sample = super()._scoring_sample(trajectory)
        if (end := self._domain(trajectory).work_end(trajectory)) is None:
            return sample
        return replace(sample, completion=sample.completion[: end - len(sample.prompt)])

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        return super().rollout_metrics(trajectory) | self._domain(trajectory).rollout_metrics(trajectory)

    def _release_episode(self, episode_id: int) -> None:
        if (session := self._sessions.pop(episode_id, None)) is not None:
            session.close()

    def _active_session(self) -> BubblewrapSession:
        return self._sessions[self.active_trajectory().info["episode_id"]]
