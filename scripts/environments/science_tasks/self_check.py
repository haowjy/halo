"""Audit both science splits and replay independently solved answers through pi."""

import argparse
import hashlib
import json
import shlex
from collections import Counter
from decimal import Decimal
from pathlib import Path

from .environment import ScienceTasksEnvironment
from .grading import Task, grade
from .reference import BUGS, solve


def _check_overlap(splits: dict[str, list[Task]]) -> dict[str, int]:
    flexible = any(
        (not name.endswith(".csv") and name != "protocol.md") or (name.endswith(".csv") and "/" in name)
        for tasks in splits.values()
        for task in tasks
        if task.family == "research_compute"
        for name in task.files
    )
    fingerprints = {}
    for split, tasks in splits.items():
        sources, task_ids, dois, data, prompts, protocol_paths, input_dirs = (
            set(),
            set(),
            set(),
            set(),
            set(),
            set(),
            set(),
        )
        for task in tasks:
            if task.split != split or task.id in task_ids:
                raise ValueError(f"Unexpected split or duplicate ID: {task.id}")
            task_ids.add(task.id)
            prompts.add(task.prompt)
            sources.update(task.sources)
            dois.update(source["doi"].casefold() for source in task.sources.values() if source.get("doi"))
            if task.family == "pubmedqa":
                if task.files.keys() != {f"papers/pmid_{pmid}.txt" for pmid in task.sources}:
                    raise ValueError(f"{task.id}: paper files and attribution differ")
                if not 4 <= len(task.files) <= 6:
                    raise ValueError(f"{task.id}: missing distractors")
                for paper in task.files.values():
                    data.add(hashlib.sha256(paper.encode()).hexdigest())
            else:
                for name, content in task.files.items():
                    if name.endswith(".csv"):
                        if flexible:
                            input_dirs.add(name.rpartition("/")[0])
                        if Path(name).name != "analysis.csv":
                            data.add(hashlib.sha256(content.encode()).hexdigest())
                    elif flexible:
                        protocol_paths.add(name)
        fingerprints[split] = (sources, task_ids, dois, data, prompts, protocol_paths, input_dirs)
    intersection = {
        label: len(a & b)
        for label, a, b in zip(
            ("source_ids", "task_ids", "doi", "data_hashes", "prompts", "protocol_paths", "input_dirs"),
            fingerprints["train"],
            fingerprints["held-out"],
            strict=True,
        )
    }
    if any(intersection.values()):
        raise ValueError(f"Train/held-out overlap: {intersection}")
    return intersection


def _reference(task: Task, caught: Counter, attempts: Counter) -> dict:
    if task.family == "pubmedqa":
        return task.answer | {"quote": task.evidence_sections[-1][:80].strip()}
    kind = task.id.split("-")[1]
    files = {Path(path).name: value for path, value in task.files.items() if path.endswith(".csv")}
    expected = solve(files, kind)
    # Check the reference at a tighter threshold than the reward uses.
    for metric, value in expected.items():
        error = abs(Decimal(str(value)) - Decimal(task.answer[metric]))
        if error > Decimal(task.tolerance[metric]) / 10:
            raise ValueError(f"{task.id}: independent solver disagreed on {metric}: {error}")
    for bug in BUGS[kind]:
        attempts[bug] += 1
        mutant = solve(files, kind, bug=bug)
        if grade(task, json.dumps(mutant), ["workspace inspected"]) == 0:
            caught[bug] += 1
    return expected


def _replay(env: ScienceTasksEnvironment, task: Task, response: dict) -> None:
    ids, _ = env.reset([task.prompt], [{"id": task.id}])
    try:
        # Exercise the shell path. Compute output need not repeat raw input.
        if task.family == "pubmedqa":
            file = shlex.quote(f"papers/pmid_{task.answer['pmid']}.txt")
            command = f"cat {file}"
        else:
            command = shlex.join(["wc", "-l", *task.files])
        call = {
            "id": "inspect",
            "type": "function",
            "function": {"name": "bash", "arguments": json.dumps({"command": command})},
        }
        step = env.step(ids, [""], [{"tool_calls": [call]}])[0]
        if step.done:
            raise RuntimeError(f"{task.id}: inspection ended the episode")
        output = f"Report follows.\n```json\n{json.dumps(response)}\n```"
        step = env.step(ids, [output], [{}])[0]
        if not step.done or step.trajectory.total_reward != 1:
            raise RuntimeError(f"{task.id}: correct bash-backed response was not rewarded: {step.trajectory}")
    finally:
        env.cleanup(ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    paths = {split: args.directory / f"{split}.trusted.jsonl" for split in ("train", "held-out")}
    splits = {
        split: [Task(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]
        for split, path in paths.items()
    }
    print(json.dumps({"overlap": _check_overlap(splits)}), flush=True)
    caught, attempts = Counter(), Counter()
    # Finish all solver comparisons even on systems that cannot start a sandbox.
    answers = {task.id: _reference(task, caught, attempts) for rows in splits.values() for task in rows}
    print(json.dumps({"mutation_rejected": caught, "mutation_attempted": attempts}), flush=True)
    if any(not caught[bug] for bug in attempts):
        raise ValueError("A common analysis mistake escaped grading on every case")
    for split, tasks in splits.items():
        env = ScienceTasksEnvironment(str(paths[split]))
        try:
            env.verify_backend()
            for task in tasks:
                _replay(env, task, answers[task.id])
        finally:
            env.close()
        print(json.dumps({"replayed": split, "counts": Counter(task.family for task in tasks)}), flush=True)


if __name__ == "__main__":
    main()
