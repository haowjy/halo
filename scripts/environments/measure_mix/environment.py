"""Serve morphometry and science tasks, chosen by ID, from one native rollout lifecycle."""

from halo.environments.registry import register_environment
from scripts.environments.morphometry.environment import MorphometryTasks
from scripts.environments.science_tasks.environment import ScienceTasks
from scripts.environments.workspace_tasks import WorkspaceTaskEnvironment


class MeasureMixEnvironment(WorkspaceTaskEnvironment):
    def __init__(
        self,
        morphometry_tasks_path: str,
        science_tasks_path: str,
        crop_library: str | None = None,
        *,
        pointer_mode: bool = False,
        delivery_contracts_path: str | None = None,
        **kwargs,
    ):
        morphometry = MorphometryTasks(
            morphometry_tasks_path,
            crop_library,
            pointer_mode=pointer_mode,
            delivery_contracts_path=delivery_contracts_path,
        )
        super().__init__([morphometry, ScienceTasks(science_tasks_path)], **kwargs)


def build_measure_mix(env_config: dict) -> MeasureMixEnvironment:
    return MeasureMixEnvironment(**env_config)


def register_measure_mix() -> None:
    register_environment("measure_mix", build_measure_mix)
