"""Run science exercises in disposable pi workspaces."""

import json
from pathlib import Path

from halo.environments.episodes.episode_keys import CONTEXT_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.registry import register_environment
from halo.environments.sandbox.bubblewrap import BubblewrapSession

from ..workspace_tasks import TaskDomain, WorkspaceTaskEnvironment
from .grading import Task, grade


class ScienceTasks(TaskDomain):
    """Science exercises: workspace files written on the first tool call, the final answer graded on its evidence."""

    def __init__(self, tasks_path: str):
        self.tasks: dict[str, Task] = {}
        for line in Path(tasks_path).read_text(encoding="utf-8").splitlines():
            task = Task(**json.loads(line))
            if task.id in self.tasks:
                raise ValueError(f"Duplicate science task ID: {task.id}")
            self.tasks[task.id] = task
        if not self.tasks:
            raise ValueError("Science tasks_path has no exercises")

    @property
    def task_ids(self) -> frozenset[str]:
        return frozenset(self.tasks)

    def prompt(self, task_id: str) -> str:
        return self.tasks[task_id].prompt

    def opens_workspace(self, context: dict | None) -> bool:
        return bool((context or {}).get("tool_calls"))

    def prepare_workspace(self, session: BubblewrapSession, task_id: str) -> None:
        for path, content in self.tasks[task_id].files.items():
            session.write_file(path, content)

    def observe_tools(self, trajectory: Trajectory, results: list) -> None:
        task = self.tasks[trajectory.info[CONTEXT_KEY]["id"]]
        # Private to grading: Halo drops `_` stamps after settlement, so the saved trajectory keeps only the tool
        # messages, not a second copy of every literature reply.
        observed = trajectory.info.setdefault("_observed_evidence", [])
        for result in results:
            if not result.success or not isinstance(content := result.content, str) or not content.strip():
                continue
            if task.family == "pubmedqa":
                observed.append(content)
            elif not observed and (
                result.name in {"read", "grep", "find", "ls"}
                or (
                    result.name in {"bash", "bash_manage"}
                    and " (exit code 0)\n" in content
                    and content.partition("\n")[2].strip()
                )
            ):
                # A shell script can inspect and compute without echoing any source rows.
                observed.append("workspace inspected")

    def grade(self, host: WorkspaceTaskEnvironment, trajectory: Trajectory) -> EpisodeGrade:
        task = self.tasks[trajectory.info[CONTEXT_KEY]["id"]]
        return EpisodeGrade(
            grade(task, host._final_answer(trajectory) or "", trajectory.info.get("_observed_evidence", []))
        )


class ScienceTasksEnvironment(WorkspaceTaskEnvironment):
    def __init__(self, tasks_path: str, **kwargs):
        super().__init__([ScienceTasks(tasks_path)], **kwargs)


def build_science_tasks(env_config: dict) -> ScienceTasksEnvironment:
    return ScienceTasksEnvironment(**env_config)


def register_science_tasks() -> None:
    register_environment("science_tasks", build_science_tasks)
