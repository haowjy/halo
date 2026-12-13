"""Capture, build or verify request-only flexible workspaces from the original releases."""

import argparse
import json
from collections import Counter
from dataclasses import asdict, replace
from filecmp import cmp
from pathlib import Path

from .flexible_requests import (
    DefectTerms,
    Request,
    approved_requests,
    capture_repetition,
    capture_requests,
    load_defect_terms,
    revalidate_requests,
    select_requests,
)
from .framing_drafts import CompletionClient
from .morphometry.candidate_release import build_flexible_task
from .morphometry.case_input import WholeBoneCase
from .morphometry.cohort import CONTRASTS
from .morphometry.overlap import resolve_source_balance_drops, verify_overlap
from .morphometry.protocol import PROTOCOLS
from .morphometry.rewrite import Release
from .morphometry.tasks import load_tasks
from .morphometry.volumes import LIBRARY_DIR
from .release_staging import stage_release
from .request_assignment import (
    DRAFT_USE_CAP,
    MEASUREMENT_SPLIT_CAP_FRACTION,
    ScaffoldingBaseline,
    frequent_scaffolding,
)
from .science_tasks.grading import Task as ScienceTask
from .science_tasks.layout import build_flexible_files
from .science_tasks.self_check import _check_overlap as check_science_overlap

_REVIEW = "request-review.jsonl"
_METADATA = "flexible-release.json"
_ADDITIVE_REVIEW = "whole-bone-request-review.jsonl"
_CONTRASTS_BY_PROTOCOL = {contrast.protocol: contrast for contrast in CONTRASTS.values()}


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _requests(release):
    if release.science:
        jobs = {job.id: job for job in release.jobs}
        for split, rows in release.splits.items():
            for row in rows:
                if row["family"] == "research_compute":
                    job = jobs[row["id"]]
                    yield Request(
                        row["id"],
                        split,
                        job.domain,
                        row["family"],
                        job.scope.source,
                        row["files"]["protocol.md"],
                        tuple(row["answer"]),
                        (),
                        "json",
                        protocol_name=row.get("protocol", job.domain),
                    )
    else:
        for split, (_, tasks) in release.splits.items():
            for task in tasks:
                yield _measurement_request(task, split)


def _measurement_request(task, split):
    protocol = PROTOCOLS[task.protocol]
    whole_bone = isinstance(task.visible_case, WholeBoneCase)
    return Request(
        task.id,
        split,
        task.split_family,
        task.family,
        task.template_prompt if whole_bone else task.template_prompt.partition("\n\n")[0],
        protocol.text,
        task.metrics,
        tuple(protocol.unit(metric) for metric in task.metrics),
        task.report_file.rsplit(".", 1)[1],
        contrast=_CONTRASTS_BY_PROTOCOL.get(task.protocol),
        region_mask=whole_bone,
        protocol_name=task.protocol,
    )


def _load_additive_requests(source):
    metadata = source / _METADATA
    if not metadata.is_file():
        raise ValueError(f"Additive source needs its original {_METADATA}")
    scaffold = json.loads(metadata.read_text(encoding="utf-8")).get("scaffolding")
    splits = ("train", "eval")
    limits = {}
    for split in splits:
        entry = scaffold.get(split) if isinstance(scaffold, dict) else None
        cap = entry.get("cap") if isinstance(entry, dict) else None
        if type(cap) is not int or cap < 8:
            raise ValueError(f"Additive source needs a valid {split} phrase cap in {_METADATA}")
        limits[split] = cap

    requests = []
    counts = {split: Counter() for split in splits}
    kept = {split: [] for split in splits}
    for split in splits:
        for task in load_tasks(source / f"{split}.jsonl"):
            request = _measurement_request(task, split)
            if task.prompt == task.template_prompt:
                requests.append(request)
            else:
                counts[split].update(request.scaffolding(task.prompt))
                kept[split].append(task.prompt)
    return requests, ScaffoldingBaseline(limits, counts, {split: tuple(prompts) for split, prompts in kept.items()})


def _records(release, prompts, seed):
    if release.science:
        splits = {}
        for split, rows in release.splits.items():
            trusted = [
                {
                    **row,
                    "prompt": prompts[row["id"]],
                    "files": build_flexible_files(row["id"], split, row["files"], seed),
                }
                if row["family"] == "research_compute"
                else row
                for row in rows
                if row["family"] != "research_compute" or row["id"] in prompts
            ]
            splits[split] = [ScienceTask(**row) for row in trusted]
            yield f"{split}.trusted.jsonl", trusted
            yield f"{split}.candidate.jsonl", [{"id": row["id"], "prompt": row["prompt"]} for row in trusted]
        check_science_overlap(splits)
    else:
        splits = {
            split: [
                replace(build_flexible_task(task, seed, split), prompt=prompts[task.id])
                for task in tasks
                if task.id in prompts
            ]
            for split, (_, tasks) in release.splits.items()
        }
        verify_overlap(splits["train"], splits["eval"], library=release.source / LIBRARY_DIR)
        for split, tasks in splits.items():
            # Round-trip tuples to JSON arrays before comparing to a read-back.
            yield f"{split}.jsonl", [json.loads(json.dumps(asdict(task))) for task in tasks]


def _validate_output(source, output):
    if output.exists() or output.is_relative_to(source) or output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Output must be a new path outside the original release and checkout")


def _verify_assets(source, output, row_files):
    for path in source.rglob("*"):
        relative = path.relative_to(source)
        if (
            path.is_file()
            and str(relative) not in row_files
            and not ((output / relative).is_file() and cmp(path, output / relative, shallow=False))
        ):
            raise ValueError(f"Original release asset changed: {relative}")


def _stage_and_verify_release(source, output, records, review_name, review, metadata, *, building, check=None):
    def verify(directory):
        if json.loads((directory / _METADATA).read_text(encoding="utf-8")) != metadata:
            raise ValueError("Release metadata does not match approved requests")
        for name, expected in records.items():
            actual = (directory / name).read_bytes() if isinstance(expected, bytes) else _rows(directory / name)
            if actual != expected:
                raise ValueError(f"{name}: release differs from its original records, layout or approved requests")
        if check is not None:
            check(directory)

    if not building:
        _verify_assets(source, output, {*records, _METADATA, review_name})
        verify(output)
        return

    def prepare(stage):
        for name, rows in records.items():
            if isinstance(rows, bytes):
                (stage / name).write_bytes(rows)
            else:
                _write(stage / name, rows)
        _write(stage / review_name, review)
        (stage / _METADATA).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        verify(stage)

    stage_release(source, output, prepare)


def _additive_records(source, prompts):
    records = {}
    for split in ("train", "eval"):
        name = f"{split}.jsonl"
        chunks = []
        for line in (source / name).read_bytes().splitlines(keepends=True):
            row = json.loads(line)
            if row["id"] in prompts:
                row["prompt"] = prompts[row["id"]]
                line = (json.dumps(row, ensure_ascii=False) + "\n").encode()
            chunks.append(line)
        records[name] = b"".join(chunks)
    return records


def _matches_additive_template(row, representatives):
    request = representatives.get(row["representative_id"])
    return (
        request is not None
        and (row["split"], row["template"], row.get("format")) == request.key
        and row["original_request"] == request.opening
        and row["protocol"] == request.protocol
    )


def _defect_terms_metadata(
    defect_terms: DefectTerms,
    removed_by_group: Counter[str],
    *,
    building: bool,
    previous_metadata: dict | None,
) -> dict:
    if building:
        removed = {group: count for group, count in sorted(removed_by_group.items()) if count}
    else:
        prior = (previous_metadata or {}).get("defect_terms")
        removed = prior["removed_by_group"] if isinstance(prior, dict) and "removed_by_group" in prior else {}
    return {"files": list(defect_terms.files), "removed_by_group": removed}


def _apply_additive(args, source, output, requests, scaffolding_baseline, defect_terms: DefectTerms | None = None):
    frozen = json.loads((source / _METADATA).read_text(encoding="utf-8"))
    if "additive" in frozen:
        raise ValueError("Use a candidate before additive requests were assigned")
    building = args.action == "build"
    previous = None if building else json.loads((output / _METADATA).read_text(encoding="utf-8"))["additive"]
    seed = args.seed if building else previous["seed"]
    max_uses = (args.max_uses if args.max_uses is not None else DRAFT_USE_CAP) if building else previous["max_uses"]
    if not 1 <= max_uses <= DRAFT_USE_CAP or args.max_unassigned != 0:
        raise ValueError(f"Additive releases require 1 to {DRAFT_USE_CAP} uses per draft and no unassigned tasks")
    review_paths = args.approvals if building else [output / _ADDITIVE_REVIEW]
    review = [row for path in review_paths for row in _rows(path)]
    representatives = {request.id: request for request in requests}
    if any(not _matches_additive_template(row, representatives) for row in review):
        raise ValueError(
            "Additive reviews include a superseded opening or unrelated template; use the current top-up reviews"
        )
    captured = [
        row for path in args.capture for row in _rows(path) if _matches_additive_template(row, representatives)
    ]
    removed_by_group = Counter()
    pools, accepted = approved_requests(
        requests,
        review,
        captured=captured,
        defect_terms=defect_terms,
        removed_by_group=removed_by_group,
    )
    assignment = select_requests(requests, pools, seed, max_uses=max_uses, scaffolding_baseline=scaffolding_baseline)
    if assignment.draft_gaps:
        raise ValueError(
            f"Additive pools need more drafts at a {max_uses}-use cap: {sorted(assignment.draft_gaps.items())}"
        )
    records = _additive_records(source, assignment.prompts)
    metadata = {
        "seed": seed,
        "max_uses": max_uses,
        "scaffolding_policy": "inherited_split_caps",
        "tasks_reworded": len(assignment.prompts),
        "scaffolding": assignment.scaffolding,
    }
    if defect_terms is not None:
        metadata["defect_terms"] = _defect_terms_metadata(
            defect_terms, removed_by_group, building=building, previous_metadata=previous
        )

    def check(directory):
        splits = {split: list(load_tasks(directory / f"{split}.jsonl")) for split in ("train", "eval")}
        verify_overlap(splits["train"], splits["eval"], library=directory / LIBRARY_DIR)

    _stage_and_verify_release(
        source,
        output,
        records,
        _ADDITIVE_REVIEW,
        accepted,
        {**frozen, "additive": metadata},
        building=building,
        check=check,
    )
    return metadata


def _dry_run(args, source: Path, defect_terms: DefectTerms | None) -> dict:
    additive = getattr(args, "additive", False)
    built_release = (source / _METADATA).is_file() and not (source / "train.trusted.jsonl").is_file()
    if additive:
        science = False
        requests, _ = _load_additive_requests(source)
        if not requests:
            raise ValueError("No unreviewed templates")
    elif built_release:
        science = False
        requests = [
            _measurement_request(task, split)
            for split in ("train", "eval")
            for task in load_tasks(source / f"{split}.jsonl")
        ]
    else:
        release = Release(source)
        science = release.science
        requests = list(_requests(release))

    max_uses = args.max_uses
    if max_uses is None and (source / _METADATA).is_file():
        meta = json.loads((source / _METADATA).read_text(encoding="utf-8"))
        max_uses = meta.get("max_uses") if not additive else meta.get("additive", {}).get("max_uses")
    if max_uses is None:
        max_uses = 6 if science else 4
    if max_uses < 1:
        raise ValueError("--max-uses must be positive")

    review = [row for path in args.approvals for row in _rows(path)]
    if built_release and not additive:
        request_keys = {request.key for request in requests}
        request_pools = {request.key[:2] for request in requests}
        review = [
            row
            for row in review
            if (
                (row["split"], row["template"], row["format"]) in request_keys
                if row.get("format") is not None
                else (row["split"], row["template"]) in request_pools
            )
        ]
    before_pools, _ = approved_requests(requests, review)
    removed_by_group: Counter[str] = Counter()
    after_pools, _ = approved_requests(
        requests,
        review,
        defect_terms=defect_terms,
        removed_by_group=removed_by_group,
    )

    pool_sizes = Counter(request.key for request in requests)
    pool_groups = {request.key: request.defect_group for request in requests}
    pool_entries = []
    for pool in sorted(pool_sizes):
        tasks = pool_sizes[pool]
        before = len(set(before_pools.get(pool, ())))
        after = len(set(after_pools.get(pool, ())))
        shortfall = max(0, (tasks + max_uses - 1) // max_uses - after)
        pool_entries.append(
            {
                "split": pool[0],
                "template": pool[1],
                "format": pool[2],
                "group": pool_groups[pool],
                "tasks": tasks,
                "before": before,
                "after": after,
                "removed": before - after,
                "shortfall": shortfall,
            }
        )
    short_pools = [entry for entry in pool_entries if entry["shortfall"] > 0]
    return {
        "max_uses": max_uses,
        "defect_terms": {
            "files": list(defect_terms.files) if defect_terms is not None else [],
            "removed_by_group": {group: count for group, count in sorted(removed_by_group.items()) if count},
        },
        "summary": {
            "total_pools": len(pool_entries),
            "pools_affected": sum(1 for entry in pool_entries if entry["removed"] > 0),
            "pools_short": len(short_pools),
            "total_shortfall": sum(entry["shortfall"] for entry in short_pools),
        },
        "short_pools": short_pools,
        "pools": pool_entries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("capture", "build", "verify", "revalidate", "dry-run"):
        command = commands.add_parser(action)
        command.add_argument("source", type=Path)
        if action == "revalidate":
            command.add_argument("input", type=Path)
        if action != "dry-run":
            command.add_argument("output", type=Path)
        command.add_argument(
            "--defect-terms",
            type=Path,
            action="append",
            default=[],
            help="JSON file of per-group regular expressions to filter; repeat for more files",
        )
        if action not in ("verify", "revalidate", "dry-run"):
            command.add_argument("--seed", type=int, default=0)
        if action == "capture":
            opening = command.add_mutually_exclusive_group(required=True)
            opening.add_argument("--openings", type=Path, help="Reviewed opening-only r7 sheet")
            opening.add_argument(
                "--additive", action="store_true", help="Draft only the template rows in a flexible release"
            )
            command.add_argument("--endpoint", required=True)
            command.add_argument("--model", required=True, help="Served Gemma model name")
            command.add_argument("--workers", type=int, choices=(1, 2), default=1)
            budget = command.add_mutually_exclusive_group()
            budget.add_argument(
                "--attempts", type=int, help="Gemma requests per pool (default: 64 science, 8 measurement)"
            )
            budget.add_argument(
                "--top-up-pass-rate",
                type=float,
                help="Size attempts in each short pool from its draft deficit and this expected approval fraction",
            )
            size = command.add_mutually_exclusive_group()
            size.add_argument("--sample", type=int, help="Try at most this many pools")
            size.add_argument("--top-up", type=Path, help="Copy a marked sheet and draft for its short pools")
            size.add_argument(
                "--top-up-unreviewed",
                type=Path,
                help="Count passing pending rows for top-up coverage only; preserve every review mark",
            )
        if action in ("build", "dry-run"):
            command.add_argument(
                "--approvals",
                type=Path,
                action="append",
                required=True,
                help="Marked request-review JSONL; repeat for more sheets",
            )
        if action in ("capture", "build", "verify", "dry-run"):
            command.add_argument(
                "--max-uses",
                type=int,
                help="Maximum tasks per approved draft (default: 6 science, 4 measurement)",
            )
        if action in ("capture", "build", "verify"):
            command.add_argument(
                "--measurement-split-cap-fraction",
                type=float,
                help=(
                    "Split cap fraction for full measurement assignment "
                    f"(floor 8, default: {MEASUREMENT_SPLIT_CAP_FRACTION:.2f}); additive uses the source release caps"
                ),
            )
        if action == "dry-run":
            command.add_argument(
                "--additive", action="store_true", help="Count only unchanged template rows in a flexible release"
            )
        if action in ("build", "verify"):
            command.add_argument(
                "--additive", action="store_true", help="Assign or verify prompts only on unchanged template rows"
            )
            command.add_argument(
                "--max-unassigned",
                type=float,
                default=0.0,
                help="Maximum fraction of each split allowed to drop when no approved draft fits (default: 0)",
            )
            command.add_argument(
                "--science-split-cap-fraction",
                type=float,
                default=0.25,
                help="Cross-template split cap fraction for science builds (floor 8, default: 0.25)",
            )
            command.add_argument(
                "--science-pool-cap-fraction",
                type=float,
                default=0.5,
                help="Within-pool cap fraction for science builds (floor 8, default: 0.5)",
            )
            command.add_argument(
                "--capture",
                nargs="+",
                type=Path,
                required=True,
                help="Capture JSONL file(s) that produced the reviewed drafts",
            )
    args = parser.parse_args()
    try:
        result = _run(args)
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, indent=2))


def _run(args):
    defect_term_paths = getattr(args, "defect_terms", None) or []
    defect_terms = load_defect_terms(defect_term_paths) if defect_term_paths else None
    source = args.source.resolve()
    if args.action == "dry-run":
        return _dry_run(args, source, defect_terms)
    output = args.output.resolve()
    if args.action != "verify":
        _validate_output(source, output)
    additive = getattr(args, "additive", False)
    split_cap_fraction = args.measurement_split_cap_fraction if args.action != "revalidate" else None
    scaffolding_baseline = None
    if additive:
        if split_cap_fraction is not None:
            raise ValueError("Additive releases use the source release caps, not --measurement-split-cap-fraction")
        science = False
        requests, scaffolding_baseline = _load_additive_requests(source)
        if not requests:
            raise ValueError("No unreviewed templates")
        if args.action != "capture":
            return _apply_additive(args, source, output, requests, scaffolding_baseline, defect_terms=defect_terms)
    else:
        release = Release(source)
        science = release.science
        requests = list(_requests(release))
    if args.action == "revalidate":
        revalidated, stats = revalidate_requests(requests, _rows(args.input), defect_terms=defect_terms)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            for row in revalidated:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        return stats
    if split_cap_fraction is None:
        split_cap_fraction = MEASUREMENT_SPLIT_CAP_FRACTION
    if args.action == "capture":
        attempts = args.attempts if args.attempts is not None else (64 if science else 8)
        max_uses = args.max_uses if args.max_uses is not None else (6 if science else 4)
        if (
            "gemma" not in args.model.casefold()
            or attempts < 1
            or max_uses < 1
            or (args.sample is not None and args.sample < 1)
        ):
            raise ValueError("Capture requires Gemma and positive --attempts, --max-uses and --sample")
        prior_path = args.top_up or args.top_up_unreviewed
        if args.top_up_pass_rate is not None and (not prior_path or not 0 < args.top_up_pass_rate <= 1):
            raise ValueError("--top-up-pass-rate requires a top-up sheet and a fraction in (0, 1]")
        prior = _rows(prior_path) if prior_path else []
        if additive:
            pool_keys = {request.key for request in requests}
            if any((row["split"], row["template"], row.get("format")) not in pool_keys for row in prior):
                raise ValueError("Additive capture top-up contains other task families")
            representatives = {request.id: request for request in requests}
            current = [row for row in prior if _matches_additive_template(row, representatives)]
            superseded = len(prior) - len(current)
            prior = current
        client = CompletionClient(args.endpoint, args.model)
        results = []
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8", buffering=1) as stream:
            for row in prior:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            for pool in capture_requests(
                requests,
                [] if additive else _rows(args.openings),
                client=client,
                seed=args.seed,
                workers=args.workers,
                attempts=attempts,
                sample=args.sample,
                prior=prior,
                provisional=args.top_up_unreviewed is not None,
                pass_rate=args.top_up_pass_rate,
                max_uses=max_uses,
                measurement_split_cap_fraction=split_cap_fraction,
                scaffolding_baseline=scaffolding_baseline,
                defect_terms=defect_terms,
            ):
                for row in pool:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    results.append(row)
        return {
            "attempts": len(results),
            "candidates": sum(row["rejection"] is None for row in results),
            "scaffolding_top_10": capture_repetition(requests, results),
            **({"superseded_prior_rows": superseded} if additive else {}),
        }
    max_uses = args.max_uses if args.max_uses is not None else (6 if release.science else 4)
    if max_uses < 1:
        raise ValueError("--max-uses must be positive")
    building = args.action == "build"
    previous_metadata = None if building else json.loads((output / _METADATA).read_text(encoding="utf-8"))
    review_paths = args.approvals if building else [output / _REVIEW]
    review = [row for path in review_paths for row in _rows(path)]
    captured = [row for path in args.capture for row in _rows(path)]
    removed_by_group = Counter()
    pools, accepted = approved_requests(
        requests,
        review,
        captured=captured,
        defect_terms=defect_terms,
        removed_by_group=removed_by_group,
    )
    seed = args.seed if building else previous_metadata["seed"]
    assignment = select_requests(
        requests,
        pools,
        seed,
        max_uses=max_uses,
        max_unassigned=args.max_unassigned,
        measurement_split_cap_fraction=split_cap_fraction,
        science_split_cap_fraction=args.science_split_cap_fraction,
        science_pool_cap_fraction=args.science_pool_cap_fraction,
    )
    prompts = assignment.prompts
    balance_drops = (
        resolve_source_balance_drops(
            (task for task in release.splits["train"][1] if task.id in prompts), source / LIBRARY_DIR
        )
        if not release.science
        else {}
    )
    if balance_drops:
        prompts = {task_id: prompt for task_id, prompt in prompts.items() if task_id not in balance_drops}
    records = dict(_records(release, prompts, seed))
    dropped = [
        {"id": request.id, "pool": list(request.key)}
        for request in sorted(requests, key=lambda item: item.id)
        if request.id not in prompts
    ]
    metadata = {
        "seed": seed,
        "max_uses": max_uses,
        "tasks_reworded": len(prompts),
        "tasks_dropped": len(dropped),
        "request_pools": len(pools),
        "scaffolding": assignment.scaffolding,
        "draft_gaps": [[*pool, count] for pool, count in sorted(assignment.draft_gaps.items())],
        "dropped_tasks": dropped,
    }
    if defect_terms is not None:
        metadata["defect_terms"] = _defect_terms_metadata(
            defect_terms, removed_by_group, building=building, previous_metadata=previous_metadata
        )
    if balance_drops:
        metadata["tasks_dropped_by_assignment"] = len(dropped) - len(balance_drops)
        metadata["tasks_dropped_for_source_balance"] = len(balance_drops)
        metadata["source_balance_dropped_tasks"] = [
            {**row, "source": balance_drops[row["id"]]} for row in dropped if row["id"] in balance_drops
        ]
        counts = Counter(
            gram
            for request in requests
            if request.split == "train" and request.id in prompts
            for gram in request.scaffolding(prompts[request.id])
        )
        metadata["scaffolding"]["train"]["top_10"] = frequent_scaffolding(counts)
    _stage_and_verify_release(source, output, records, _REVIEW, accepted, metadata, building=building)
    return metadata


if __name__ == "__main__":
    main()
