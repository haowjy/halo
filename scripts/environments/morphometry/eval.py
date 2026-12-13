"""Evaluate morphometry episodes against a served model."""

import logging
import threading
from contextlib import contextmanager

from halo.environments.registry import register_environment, resolve_environment
from scripts.environments.file_task_eval import parse_args, run_task_eval

from .environment import MorphometryEnvironment, build_morphometry
from .perturbation_scores import CaseScores, summarize_by_perturbation, summarize_unaltered_vs_perturbed

logger = logging.getLogger(__name__)


class _CaseGradeRecorder(MorphometryEnvironment):
    """Collects every graded case of the eval, whether or not trajectories are saved."""

    def __init__(self, case_grades: list[dict], lock: threading.Lock, **kwargs):
        super().__init__(**kwargs)
        self._case_grades = case_grades
        # Episodes are graded on the eval loop's executor threads.
        self._lock = lock

    def _grade_episode(self, trajectory, context=None):
        grade = super()._grade_episode(trajectory, context)
        with self._lock:
            self._case_grades.extend(trajectory.info.get("case_grades", ()))
        return grade


@contextmanager
def register_case_grade_recorder(case_grades: list[dict]):
    try:
        previous = resolve_environment("morphometry").factory
    except ValueError:
        previous = build_morphometry
    lock = threading.Lock()
    register_environment(
        "morphometry", lambda env_config: _CaseGradeRecorder(case_grades, lock, **env_config), override=True
    )
    try:
        yield
    finally:
        register_environment("morphometry", previous, override=True)


def _format(group: str, scores: CaseScores) -> str:
    return f"{group}: cases={scores.cases}  mean_score={scores.mean_score:.3f}"


def main() -> None:
    args = parse_args()
    case_grades: list[dict] = []
    with register_case_grade_recorder(case_grades):
        run_task_eval(args, "morphometry", tasks_path=args.dataset)
    if not case_grades:
        logger.info("No case was graded; no perturbation breakdown to report")
        return
    lines = ["morphometry graded cases by perturbation"]
    lines += [f"  {_format(group, s)}" for group, s in summarize_unaltered_vs_perturbed(case_grades).items()]
    lines += [f"    {_format(name, s)}" for name, s in summarize_by_perturbation(case_grades).items()]
    logger.info("\n%s", "\n".join(lines))


if __name__ == "__main__":
    main()
