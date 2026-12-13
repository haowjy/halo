"""Workspace editing and hidden-case scoring on Halo's native tool protocol."""

import hashlib
import logging
from pathlib import Path

from halo.config_validation import require_bool, require_int
from halo.environments.episodes.episode_keys import CONTEXT_KEY, EPISODE_ERROR_KEY, EPISODE_INVALID_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.registry import register_environment
from halo.environments.sandbox.bubblewrap import BubblewrapSession
from halo.environments.sandbox.results import SandboxAgentFault, SandboxInfraError

from ..workspace_tasks import TaskDomain, WorkspaceTaskEnvironment
from .case_dispatch import read_case_inputs
from .grader import case_perturbation, grade, task_cases
from .perturbation_scores import summarize_unaltered_vs_perturbed
from .pointer import (
    ACCEPTED_POINTER_STATUSES,
    SubmissionPointer,
    build_follow_up,
    build_retry,
    load_delivery_contracts,
    parse_pointer,
)
from .tasks import load_tasks
from .volumes import LIBRARY_DIR
from .workspace import prepare_workspace

logger = logging.getLogger(__name__)

SYSTEM_PROMPT_MODES = frozenset({"canonical", "varied"})
SYSTEM_PROMPT_VARIANTS = (
    (
        "You are a computational scientist's assistant working in an offline lab analysis workspace at /sandbox.\n\n"
        "Environment:\n"
        "- Python 3 is installed with numpy, scipy, pandas, PIL (Pillow), scikit-learn, and torch.\n"
        "- There is no network access.\n"
        "- The read tool displays PNG and JPEG images directly in addition to text files.\n"
        "- Any script you deliver may be rerun in a fresh workspace on unseen cases.\n\n"
        "Tools:\n"
        "- read: Read text files or view PNG and JPEG images.\n"
        "- write: Create or overwrite files.\n"
        "- edit: Replace exact text spans in existing files.\n"
        "- bash / bash_manage: Run shell commands and manage background processes.\n"
        "- grep / find / ls: Search and list workspace files.\n\n"
        "<cwd>\n/sandbox\n</cwd>"
    ),
    (
        "You assist a computational scientist in a local laboratory analysis workspace (/sandbox) with no network "
        "access.\n\n"
        "Workspace facts:\n"
        "- Available Python 3 packages include numpy, scipy, pandas, PIL (Pillow), scikit-learn, and torch.\n"
        "- read supports both text files and direct viewing of PNG and JPEG images.\n"
        "- Scripts you provide may be executed again on unseen cases.\n\n"
        "Available tools:\n"
        "- read: Inspect text files or display PNG/JPEG images.\n"
        "- write / edit: Create, overwrite, or apply exact edits to files.\n"
        "- bash / bash_manage: Execute shell commands and control background jobs.\n"
        "- ls / find / grep: Browse and search workspace contents.\n\n"
        "<cwd>\n/sandbox\n</cwd>"
    ),
    (
        "You are working as a computational scientist's assistant inside an offline lab workspace mounted at "
        "/sandbox.\n\n"
        "Available tools: read (reads text files and displays PNG/JPEG images directly), write, edit, bash, "
        "bash_manage, grep, find, and ls.\n\n"
        "Runtime notes:\n"
        "- Python 3 is available with numpy, scipy, pandas, PIL (Pillow), scikit-learn, and torch.\n"
        "- Network access is disabled.\n"
        "- Delivered scripts may be rerun on unseen cases in clean workspaces.\n\n"
        "<cwd>\n/sandbox\n</cwd>"
    ),
    (
        "Role: computational scientist's assistant in a lab analysis workspace at /sandbox.\n\n"
        "Setup:\n"
        "- Offline environment (no network access).\n"
        "- Python 3 with numpy, scipy, pandas, PIL (Pillow), scikit-learn, and torch.\n"
        "- read renders PNG and JPEG images directly as well as text files.\n"
        "- Submitted scripts may be run again on unseen cases.\n\n"
        "Tools: read, write, edit, bash, bash_manage, grep, find, ls.\n\n"
        "<cwd>\n/sandbox\n</cwd>"
    ),
)
CANONICAL_SYSTEM_PROMPT = SYSTEM_PROMPT_VARIANTS[0]


def select_system_prompt(task_id: str, *, mode: str = "canonical", seed: int = 0) -> str:
    if mode not in SYSTEM_PROMPT_MODES:
        raise ValueError(f"system_prompt_mode must be one of {sorted(SYSTEM_PROMPT_MODES)}, got {mode!r}")
    if mode == "canonical":
        return CANONICAL_SYSTEM_PROMPT
    digest = hashlib.sha256(f"{seed}:{task_id}".encode()).digest()
    return SYSTEM_PROMPT_VARIANTS[int.from_bytes(digest, "big") % len(SYSTEM_PROMPT_VARIANTS)]


class MorphometryTasks(TaskDomain):
    """Morphometry tasks: visible case inputs in the workspace, an optional pointer exchange, hidden-case grading."""

    def __init__(
        self,
        tasks_path: str,
        crop_library: str | None = None,
        *,
        pointer_mode: bool = False,
        delivery_contracts_path: str | None = None,
        system_prompt_mode: str = "canonical",
        system_prompt_seed: int = 0,
    ):
        require_bool(type(self).__name__, pointer_mode=pointer_mode)
        require_int(type(self).__name__, system_prompt_seed=system_prompt_seed)
        if system_prompt_mode not in SYSTEM_PROMPT_MODES:
            raise ValueError(
                f"system_prompt_mode must be one of {sorted(SYSTEM_PROMPT_MODES)}, got {system_prompt_mode!r}"
            )
        self._pointer_mode = pointer_mode
        self._system_prompt_mode = system_prompt_mode
        self._system_prompt_seed = system_prompt_seed
        self._delivery_contracts = {}
        if pointer_mode:
            sidecar = (
                Path(delivery_contracts_path)
                if delivery_contracts_path is not None
                else Path(tasks_path).with_name("delivery-contracts.jsonl")
            )
            if delivery_contracts_path is not None or sidecar.exists():
                self._delivery_contracts = load_delivery_contracts(sidecar)
        self.library = Path(crop_library) if crop_library else Path(tasks_path).parent / LIBRARY_DIR
        self.tasks = {}
        for task in load_tasks(Path(tasks_path), self.library):
            if task.layout is not None and not pointer_mode:
                raise ValueError("Flexible morphometry workspaces require pointer_mode=True")
            if task.id in self.tasks:
                raise ValueError(f"Duplicate morphometry task ID: {task.id}")
            self.tasks[task.id] = task
        if not self.tasks:
            raise ValueError("Morphometry tasks_path has no tasks")

    @property
    def task_ids(self) -> frozenset[str]:
        return frozenset(self.tasks)

    def prompt(self, task_id: str) -> str:
        return self.tasks[task_id].prompt

    def system_prompt(self, task_id: str) -> str:
        return select_system_prompt(task_id, mode=self._system_prompt_mode, seed=self._system_prompt_seed)

    def prepare_workspace(self, session: BubblewrapSession, task_id: str) -> None:
        task = self.tasks[task_id]
        visible = read_case_inputs(self.library, task.visible_case, task.metrics, task.protocol)
        prepare_workspace(session, visible, task.workspace_files, layout=task.layout)

    def verify_workspace(self, session: BubblewrapSession) -> None:
        self.prepare_workspace(session, next(iter(self.tasks)))

    def closed_tools_reply(self, trajectory: Trajectory) -> str | None:
        # Tools must not change work after the cut that export will use.
        if self._pointer_mode and trajectory.info.get("awaiting_submit"):
            return "Only the submission pointer is accepted now."
        return None

    def follow_up(
        self, trajectory: Trajectory, action: str, session: BubblewrapSession | None, *, last_turn: bool
    ) -> str | None:
        if not self._pointer_mode:
            return None
        info = trajectory.info
        task = self.tasks[info[CONTEXT_KEY]["id"]]
        if not info.get("awaiting_submit"):
            if last_turn:
                info["pointer_status"] = "missing"
                return None
            session.stop_shell()
            # The model's final work message is already the trajectory's last.
            info["submit_message_index"] = len(trajectory.messages)
            info["awaiting_submit"] = True
            info["submit_attempts"] = 0
            return build_follow_up(task.id, task.family, self._delivery_contracts.get(task.id))
        if pointer := parse_pointer(action, task.family):
            info["submission_pointer"] = pointer.to_dict()
            info["pointer_status"] = "retried_ok" if info["submit_attempts"] else "ok"
        elif not info["submit_attempts"] and not last_turn:
            info["submit_attempts"] = 1
            return build_retry(task.family)
        else:
            info["pointer_status"] = "malformed"
        info["awaiting_submit"] = False
        return None

    @staticmethod
    def _zero_case_grades(task) -> list[dict]:
        return [{"perturbation": case_perturbation(case), "score": 0.0} for case in task_cases(task)]

    def grade(self, host: WorkspaceTaskEnvironment, trajectory: Trajectory) -> EpisodeGrade:
        task = self.tasks[trajectory.info[CONTEXT_KEY]["id"]]
        if host._cut_short(trajectory):
            if "awaiting_submit" in trajectory.info:
                trajectory.info["awaiting_submit"] = False
            # An agent-side sandbox fault scores 0.0 per case; a lost or invalid episode carries no case verdict.
            if EPISODE_ERROR_KEY not in trajectory.info and not trajectory.info.get(EPISODE_INVALID_KEY):
                trajectory.info["case_grades"] = self._zero_case_grades(task)
                trajectory.info["science_score"] = 0.0
            return EpisodeGrade(0.0)
        pointer = None
        if self._pointer_mode:
            status = trajectory.info.get("pointer_status")
            if status is None and not trajectory.info.get("awaiting_submit"):
                trajectory.info["case_grades"] = self._zero_case_grades(task)
                trajectory.info["science_score"] = 0.0
                return EpisodeGrade(0.0)
            if status is None:
                status = trajectory.info["pointer_status"] = "missing"
            trajectory.info["awaiting_submit"] = False
            if status not in ACCEPTED_POINTER_STATUSES:
                # A model-caused missing or malformed terminal pointer is a valid zero, not an infra invalidation.
                trajectory.info["case_grades"] = self._zero_case_grades(task)
                trajectory.info["science_score"] = 0.0
                return EpisodeGrade(0.0)
            pointer = SubmissionPointer(**trajectory.info["submission_pointer"])
        session = host.session(trajectory)
        if session is None:
            trajectory.info["case_grades"] = self._zero_case_grades(task)
            trajectory.info["science_score"] = 0.0
            return EpisodeGrade(0.0)
        try:
            session.stop_shell()
            reply = ""
            if task.family == "report" and pointer is not None:
                reply = trajectory.messages[self.work_end(trajectory) - 1].content
            result = grade(
                task, session.workdir, library=self.library, sandbox=host.sandbox, pointer=pointer, reply=reply
            )
            case_grades = [
                {key: row[key] for key in ("perturbation", "score", "science_score")}
                for row in result["checks"]
                if "perturbation" in row
            ]
            trajectory.info["case_grades"] = case_grades or self._zero_case_grades(task)
            trajectory.info["science_score"] = float(result["science_score"])
            return EpisodeGrade(objective=result["score"])
        except SandboxAgentFault:
            trajectory.info["case_grades"] = self._zero_case_grades(task)
            trajectory.info["science_score"] = 0.0
            return EpisodeGrade(0.0)
        except (SandboxInfraError, OSError):
            logger.exception("Morphometry grading failed for %s", task.id)
            return host._invalid_grade(trajectory, "morphometry grading sandbox failed")

    def work_end(self, trajectory: Trajectory) -> int | None:
        return trajectory.info.get("submit_message_index")

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        return {
            f"morphometry/{group}_case_score": scores.mean_score
            for group, scores in summarize_unaltered_vs_perturbed(trajectory.info.get("case_grades", ())).items()
        }


class MorphometryEnvironment(WorkspaceTaskEnvironment):
    def __init__(
        self,
        tasks_path: str,
        crop_library: str | None = None,
        *,
        pointer_mode: bool = False,
        delivery_contracts_path: str | None = None,
        system_prompt_mode: str = "canonical",
        system_prompt_seed: int = 0,
        **kwargs,
    ):
        tasks = MorphometryTasks(
            tasks_path,
            crop_library,
            pointer_mode=pointer_mode,
            delivery_contracts_path=delivery_contracts_path,
            system_prompt_mode=system_prompt_mode,
            system_prompt_seed=system_prompt_seed,
        )
        kwargs.setdefault("system_prompt", CANONICAL_SYSTEM_PROMPT)
        super().__init__([tasks], **kwargs)


def build_morphometry(env_config: dict) -> MorphometryEnvironment:
    return MorphometryEnvironment(**env_config)


def register_morphometry() -> None:
    register_environment("morphometry", build_morphometry)
