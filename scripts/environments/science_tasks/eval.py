"""Evaluate science_tasks episodes against a served model."""

from scripts.environments.file_task_eval import parse_args, run_task_eval

from .environment import register_science_tasks


def main() -> None:
    args = parse_args()
    register_science_tasks()
    run_task_eval(args, "science_tasks", tasks_path=args.dataset)


if __name__ == "__main__":
    main()
