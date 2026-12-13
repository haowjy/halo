"""Evaluate measure_mix episodes against a served model."""

from scripts.environments.file_task_eval import parse_args as parse_args
from scripts.environments.file_task_eval import run_task_eval

from .environment import register_measure_mix


def main() -> None:
    args = parse_args()
    register_measure_mix()
    run_task_eval(args, "measure_mix")


if __name__ == "__main__":
    main()
