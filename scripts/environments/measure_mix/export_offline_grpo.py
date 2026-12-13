"""Export trajectories from file-task evals as grouped offline GRPO JSONL."""

import argparse
import json
import math
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from halo.data.conversation import IMAGE_PART_TYPE
from halo.environments.episodes.episode_keys import EPISODE_ERROR_KEY, EPISODE_INVALID_KEY, OUTPUT_BUDGET_EXHAUSTED_KEY
from scripts.environments.morphometry.grader import FORMAT_MISMATCH_PENALTY
from scripts.environments.morphometry.pointer import ACCEPTED_POINTER_STATUSES

_IMAGE_PART_TYPES = frozenset({IMAGE_PART_TYPE, "image_url", "input_image"})


def records(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("expected an object")
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            yield record


def episodes(paths: list[Path]) -> Iterator[tuple[dict, dict]]:
    for path in paths:
        rows = records(path)
        meta = next(rows, {})
        if meta.get("type") != "meta" or not isinstance(meta.get("tools"), list):
            raise ValueError(f"{path}: expected a meta record with a tools list before the episodes")
        for episode in rows:
            if episode.get("type") != "episode" or not isinstance(episode.get("id"), (str, int)):
                raise ValueError(f"{path}: expected an episode record with a task id")
            yield meta, episode


def _finite_score(value, source: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{source}: expected a finite numeric score, got {value!r}")
    return float(value)


def episode_key(episode: dict) -> tuple[str | int, int | None]:
    return episode["id"], episode.get("sample_index")


def is_graded(episode: dict) -> bool:
    info = episode.get("info") or {}
    return (
        episode.get("reward") is not None
        and not episode.get("generation_error")
        and not episode.get("error")
        and EPISODE_ERROR_KEY not in info
        and not info.get(EPISODE_INVALID_KEY)
    )


def episode_messages(episode: dict) -> list[dict]:
    """Keep the work through its first final answer, before any pointer exchange."""
    messages = episode.get("messages", [])
    index = (episode.get("info") or {}).get("submit_message_index")
    return messages[:index] if type(index) is int and 0 < index <= len(messages) else messages


def split_conversation(messages: list[dict]) -> tuple[list[dict], list[dict]] | None:
    prompt_size = 2 if messages and messages[0]["role"] == "system" else 1
    prompt, completion = messages[:prompt_size], messages[prompt_size:]
    if not prompt or prompt[-1]["role"] != "user" or not any(m["role"] == "assistant" for m in completion):
        return None
    return prompt, completion


def _judge_values(
    path: Path,
    trajectories: list[tuple[dict, dict]],
    *,
    field: str = "score",
    passing_only: bool = False,
    excluded_ids: set[str],
) -> list[float | bool | None]:
    def value(row):
        raw = row.get(field)
        if field == "score":
            score = _finite_score(raw, str(path))
            if not 0.0 <= score <= 1.0:
                raise ValueError(f"{path}: expected a score between 0 and 1, got {score!r}")
            return score
        if type(raw) is not bool:
            raise ValueError(f"{path}: expected a boolean {field}, got {raw!r}")
        return raw

    scores = list(records(path))
    if scores and not any("task_id" in row or "sample_idx" in row for row in scores):
        if len(scores) != len(trajectories):
            raise ValueError(f"{path}: positional scores must match all {len(trajectories)} episodes before filtering")
        return [value(row) for row in scores]

    by_key = {}
    for row in scores:
        if "task_id" not in row or "sample_idx" not in row:
            raise ValueError(f"{path}: keyed scores require both task_id and sample_idx in every record")
        key = row["task_id"], row["sample_idx"]
        if key in by_key:
            raise ValueError(f"{path}: duplicate judge score key {key!r}")
        by_key[key] = value(row)

    keys = [episode_key(episode) for _, episode in trajectories]
    all_keys = set(keys)
    if len(all_keys) != len(keys):
        raise ValueError("Trajectory task IDs and sample_index values repeat; provide positional judge scores instead")
    required = (
        {
            key
            for key, (_, episode) in zip(keys, trajectories, strict=True)
            if str(key[0]) not in excluded_ids
            and is_graded(episode)
            and (not passing_only or episode.get("success") is True)
            and split_conversation(episode_messages(episode))
        }
        if field == "score"
        else {key for key in all_keys if str(key[0]) not in excluded_ids}
    )
    if unknown := by_key.keys() - all_keys:
        raise ValueError(f"{path}: unknown trajectory key {next(iter(unknown))!r}")
    if missing := required - by_key.keys():
        coverage = "passing episode" if passing_only else "episode"
        raise ValueError(f"{path}: missing judge score for {coverage} {next(iter(missing))!r}")
    return [by_key.get(key) for key in keys]


def _has_images(messages: list[dict]) -> bool:
    return any(
        part.get("type") in _IMAGE_PART_TYPES
        for message in messages
        if isinstance(content := message.get("content"), list)
        for part in content
    )


def _conversation_length(messages: list[dict]) -> int:
    width = 0
    for message in messages:
        content = message.get("content")
        # Base64 payload size says little about the processor's expanded token count.
        width += (
            len(content) if isinstance(content, str) else sum(len(part.get("text") or "") for part in content or [])
        )
        width += len(json.dumps(message.get("tool_calls") or []))
        width += len(message.get("reasoning_content") or message.get("thinking") or "")
    return width


def _science_score(episode: dict, exact_reward: float) -> float:
    info = episode.get("info") or {}
    if "science_score" in info and info["science_score"] is not None:
        return _finite_score(info["science_score"], f"{episode['id']} science_score")
    if info.get("format_matched") is False and exact_reward > 0.0:
        return min(1.0, exact_reward + FORMAT_MISMATCH_PENALTY)
    return exact_reward


def _load_excluded_ids(path: Path) -> set[str]:
    excluded: set[str] = set()
    with path.open(encoding="utf-8") as source:
        for line in source:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                excluded.add(stripped)
    return excluded


def _load_starter_floor(path: Path) -> dict[str | int, list[float]]:
    floors: dict[str | int, list[float]] = {}
    for row in records(path):
        task_id = row.get("id")
        if not isinstance(task_id, (str, int)):
            raise ValueError(f"{path}: expected a task id, got {task_id!r}")
        hidden = row.get("hidden_scores")
        if hidden is not None and not isinstance(hidden, list):
            raise ValueError(f"{path}: {task_id!r} hidden_scores must be a list")
        if hidden:
            scores = [_finite_score(s, f"{path}: {task_id} hidden_scores") for s in hidden]
        else:
            scores = [_finite_score(row.get("visible_score"), f"{path}: {task_id} visible_score")]
        if task_id in floors or not all(0 <= s <= 1 for s in scores):
            raise ValueError(f"{path}: repeated task ID or floor outside [0, 1] for {task_id!r}")
        floors[task_id] = scores
    return floors


def _normalize_with_starter_floor(
    episode: dict,
    exact_reward: float,
    science_reward: float,
    starter_scores: list[float],
) -> tuple[float, float]:
    task_id = episode["id"]
    if 1.0 in starter_scores:
        raise ValueError(
            f"Task {task_id!r}: starter floor has score >= 1.0 ({starter_scores!r}); "
            "exclude inert rows with --exclude-ids"
        )
    info = episode.get("info") or {}
    case_grades = info.get("case_grades")
    if case_grades is None and len(starter_scores) == 1:
        case_grades = [{"score": exact_reward, "science_score": science_reward}]
    if not isinstance(case_grades, list) or len(case_grades) != len(starter_scores):
        raise ValueError(f"Task {task_id!r}: case_grades must match the {len(starter_scores)} starter scores")
    exact = science = 0.0
    for case, floor in zip(case_grades, starter_scores, strict=True):
        case_exact = _finite_score(case["score"], f"{task_id} case score")
        if "science_score" in case:
            raw = _finite_score(case["science_score"], f"{task_id} case science_score")
        elif len(case_grades) == 1:
            raw = science_reward
        elif math.isclose(science_reward, exact_reward):
            raw = case_exact
        else:
            raise ValueError(f"Task {task_id!r}: strict-format multi-case episode needs per-case science_score")
        normalized = max(0.0, (raw - floor) / (1.0 - floor))
        science += normalized
        exact += max(0.0, normalized - (raw - case_exact))
    return exact / len(case_grades), science / len(case_grades)


def _reasoning_tokens(episode: dict, completion: list[dict], *, trimmed: bool) -> float:
    """Count reasoning tokens in the retained completion only (excluding post-submission pointer turns)."""
    if not trimmed:
        for container in (episode.get("stats"), (episode.get("info") or {}).get("eval_stats")):
            if isinstance(container, dict) and "reasoning_tokens" in container:
                raw = container.get("reasoning_tokens")
                if type(raw) in (int, float) and math.isfinite(raw) and raw >= 0:
                    return float(raw)
    total = 0.0
    for message in completion:
        if message.get("role") != "assistant":
            continue
        usage = message.get("usage")
        if isinstance(usage, dict):
            raw = usage.get("reasoning_tokens")
            if raw is None and isinstance(usage.get("completion_tokens_details"), dict):
                raw = usage["completion_tokens_details"].get("reasoning_tokens")
            if type(raw) in (int, float) and math.isfinite(raw) and raw >= 0:
                total += float(raw)
                continue
        total += len(message.get("reasoning_content") or message.get("thinking") or "") / 4.0
    return total


def _reasoning_penalty(tokens: float, *, free_tokens: int, full_tokens: int, max_penalty: float) -> float:
    if max_penalty <= 0.0 or tokens <= free_tokens:
        return 0.0
    if tokens >= full_tokens:
        return max_penalty
    return max_penalty * (tokens - free_tokens) / (full_tokens - free_tokens)


def _has_spread(values: list[float]) -> bool:
    return bool(values) and (max(values) - min(values)) > 1e-9


def _modality_bucket(group: dict) -> tuple[bool, int]:
    conversations = [group["prompt"], *group["completions"]]
    return any(_has_images(messages) for messages in conversations), _conversation_length(group["prompt"]) + max(
        map(_conversation_length, group["completions"])
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectories", nargs="+", type=Path, help="Eval JSONL files, in score order if positional")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--wc-scores", type=Path, help="JSONL objects with score, optionally task_id and sample_idx")
    parser.add_argument(
        "--wc-weight",
        type=float,
        default=0.2,
        help="Judge weight w: (1 - w) * exact + w * score, or exact + w * score with --wc-passing-only",
    )
    parser.add_argument(
        "--wc-passing-only",
        action="store_true",
        help="Add a White Circle bonus only to passing episodes; keyed scores may omit other episodes.",
    )
    parser.add_argument(
        "--veto-scores", type=Path, help="JSONL with boolean vetoed values for all episodes, keyed or positional"
    )
    parser.add_argument("--drop-images", action="store_true", help="Skip episodes with any image content blocks")
    parser.add_argument(
        "--bucket-by-modality", action="store_true", help="Group text and image groups separately, shortest first."
    )
    parser.add_argument("--min-group-size", type=int, default=2)
    parser.add_argument("--drop-degenerate", action="store_true", help="Drop groups whose final rewards are all equal")
    parser.add_argument(
        "--exclude-ids",
        type=Path,
        help="Text file with one task ID per line to exclude (blank lines and # comments ignored)",
    )
    parser.add_argument(
        "--starter-floor",
        type=Path,
        help="Starter-floor sweep JSONL (id, hidden_scores, visible_score) for per-task baseline normalization",
    )
    parser.add_argument(
        "--reasoning-penalty-max",
        type=float,
        default=0.0,
        help="Optional max soft penalty for excessive reasoning tokens (0 disables; never applied to tool/image turns).",
    )
    parser.add_argument(
        "--reasoning-penalty-free-tokens",
        type=int,
        default=6000,
        help="Reasoning tokens below this threshold incur zero penalty.",
    )
    parser.add_argument(
        "--reasoning-penalty-full-tokens",
        type=int,
        default=20000,
        help="Reasoning tokens at or above this threshold incur --reasoning-penalty-max.",
    )
    args = parser.parse_args(argv)
    if not 0 <= args.wc_weight <= 1:
        parser.error("--wc-weight must be between 0 and 1")
    if not 0.0 <= args.reasoning_penalty_max <= 0.5:
        parser.error("--reasoning-penalty-max must be between 0 and 0.5")
    if args.reasoning_penalty_free_tokens < 0:
        parser.error("--reasoning-penalty-free-tokens must be non-negative")
    if args.reasoning_penalty_max > 0.0 and args.reasoning_penalty_full_tokens <= args.reasoning_penalty_free_tokens:
        parser.error("--reasoning-penalty-full-tokens must exceed --reasoning-penalty-free-tokens")
    if args.min_group_size < 1:
        parser.error("--min-group-size must be positive")
    inputs = args.trajectories + [
        path for path in (args.wc_scores, args.veto_scores, args.exclude_ids, args.starter_floor) if path is not None
    ]
    if any(args.output.resolve() == path.resolve() for path in inputs):
        parser.error("--output must differ from the input files")

    excluded_ids = _load_excluded_ids(args.exclude_ids) if args.exclude_ids else set()
    starter_floor = _load_starter_floor(args.starter_floor) if args.starter_floor else None

    trajectories = episodes(args.trajectories)
    if args.wc_scores or args.veto_scores:
        trajectories = list(trajectories)
    wc_scores = (
        iter(_judge_values(args.wc_scores, trajectories, passing_only=args.wc_passing_only, excluded_ids=excluded_ids))
        if args.wc_scores
        else None
    )
    veto_scores = (
        iter(_judge_values(args.veto_scores, trajectories, field="vetoed", excluded_ids=excluded_ids))
        if args.veto_scores
        else None
    )
    groups = {}
    group_meta: dict[tuple, dict] = {}
    domains = {}
    counts = Counter()
    for meta, episode in trajectories:
        score = next(wc_scores) if wc_scores is not None else None
        vetoed = next(veto_scores) if veto_scores is not None else False
        task_id = episode["id"]
        canonical_id = episode.get("source_id") or (
            task_id.removesuffix("__sage") if isinstance(task_id, str) else task_id
        )
        if str(task_id) in excluded_ids or str(canonical_id) in excluded_ids:
            counts["excluded_ids"] += 1
            continue
        info = episode.get("info") or {}
        if info.get(OUTPUT_BUDGET_EXHAUSTED_KEY) or episode.get(OUTPUT_BUDGET_EXHAUSTED_KEY):
            counts["budget_stops"] += 1
        if "pointer_status" in info:
            counts["pointer_total"] += 1
            if info["pointer_status"] == "retried_ok":
                counts["accepted_retries"] += 1
            if info["pointer_status"] not in ACCEPTED_POINTER_STATUSES:
                counts["pointer_invalid"] += 1
        if not is_graded(episode):
            counts["ungraded"] += 1
            counts["infra_invalid"] += 1
            continue
        task_id = episode["id"]
        exact_reward = _finite_score(episode["reward"], f"{task_id} reward")
        if exact_reward == 0.0:
            counts["valid_zero"] += 1
        science_reward = _science_score(episode, exact_reward)
        floor_key = task_id if (starter_floor is not None and task_id in starter_floor) else canonical_id
        if starter_floor is not None and floor_key in starter_floor:
            exact_reward, science_reward = _normalize_with_starter_floor(
                episode, exact_reward, science_reward, starter_floor[floor_key]
            )
            counts["starter_normalized"] += 1
        reward = exact_reward
        nonformat_reward = science_reward
        raw_messages = episode.get("messages", [])
        messages = episode_messages(episode)
        trimmed = len(messages) < len(raw_messages)
        if args.drop_images and _has_images(messages):
            counts["images"] += 1
            continue
        conversation = split_conversation(messages)
        if conversation is None:
            counts["no_completion"] += 1
            continue
        prompt, completion = conversation
        effort = episode.get("reasoning_effort")
        # Reasoning effort is rendered into the prompt, so distinct levels cannot share a reward baseline.
        group_key = task_id, effort
        contract = {"prompt": prompt, "tools": meta["tools"], "reasoning_effort": effort}
        group = groups.setdefault(group_key, {**contract, "completions": [], "rewards": []})
        gmeta = group_meta.setdefault(
            group_key, {"exact": [], "science": [], "nonformat": [], "reasoning_tokens": [], "vetoed": []}
        )
        if any(group[key] != value for key, value in contract.items()):
            raise ValueError(f"Task {task_id!r}: trajectories disagree on the initial messages or tool schemas")
        if score is not None and (not args.wc_passing_only or episode.get("success") is True):
            if not args.wc_passing_only:
                reward *= 1 - args.wc_weight
                nonformat_reward *= 1 - args.wc_weight
            reward += args.wc_weight * score
            nonformat_reward += args.wc_weight * score
        if vetoed:
            reward = 0.0
            counts["vetoed"] += 1
            nonformat_reward = 0.0
        group["completions"].append(completion)
        group["rewards"].append(reward)
        gmeta["nonformat"].append(nonformat_reward)
        gmeta["exact"].append(exact_reward)
        gmeta["science"].append(science_reward)
        gmeta["reasoning_tokens"].append(_reasoning_tokens(episode, completion, trimmed=trimmed))
        gmeta["vetoed"].append(bool(vetoed))
        if domain := episode.get("domain") or info.get("domain") or meta.get("domain"):
            domains[group_key] = domain
        elif episode.get("group") == "bone":
            domains[group_key] = "bone"

    items = groups.items()
    if args.bucket_by_modality:
        items = sorted(items, key=lambda item: _modality_bucket(item[1]))
    with args.output.open("w", encoding="utf-8") as output:
        for key, group in items:
            rewards = group["rewards"]
            if len(rewards) < args.min_group_size:
                counts["small"] += 1
                continue
            gmeta = group_meta[key]
            exact_has_spread = _has_spread(gmeta["exact"])
            science_has_spread = _has_spread(gmeta["science"])
            if exact_has_spread:
                counts["exact_spread_groups"] += 1
            else:
                counts["tied_groups"] += 1
            if science_has_spread:
                counts["science_only_spread_groups"] += 1
            if _has_spread(rewards) and not _has_spread(gmeta["nonformat"]):
                counts["format_only_spread"] += 1
                continue
            if args.drop_degenerate and not _has_spread(rewards):
                counts["degenerate"] += 1
                continue
            # Apply gentle reasoning-tokens-only soft penalty ONLY on groups with genuine science spread
            # (never turning science-tied [1,1,1] groups into z-score-amplified negative updates).
            if args.reasoning_penalty_max > 0.0 and science_has_spread:
                adjusted = []
                penalized_in_group = 0
                for r, ex, rt, vet in zip(
                    rewards, gmeta["exact"], gmeta["reasoning_tokens"], gmeta["vetoed"], strict=True
                ):
                    if not vet and ex > 0.0 and r > 0.0:
                        pen = _reasoning_penalty(
                            rt,
                            free_tokens=args.reasoning_penalty_free_tokens,
                            full_tokens=args.reasoning_penalty_full_tokens,
                            max_penalty=args.reasoning_penalty_max,
                        )
                        if pen > 0.0:
                            r = max(0.0, r - pen)
                            penalized_in_group += 1
                    adjusted.append(r)
                if args.drop_degenerate and not _has_spread(adjusted):
                    counts["degenerate"] += 1
                    continue
                counts["reasoning_penalized"] += penalized_in_group
                group["rewards"] = adjusted
                rewards = adjusted
            output.write(json.dumps(group, ensure_ascii=False, allow_nan=False) + "\n")
            counts["groups"] += 1
            counts["episodes"] += len(rewards)
            if key in domains:
                counts["known_domain"] += len(rewards)
                if domains[key] == "bone":
                    counts["bone"] += len(rewards)
    print(
        f"Kept {counts['groups']} groups, {counts['episodes']} episodes; "
        f"skipped {counts['images']} image, {counts['ungraded']} ungraded, "
        f"{counts['excluded_ids']} excluded-id and "
        f"{counts['no_completion']} no-completion episodes; "
        f"vetoed {counts['vetoed']} episodes; dropped {counts['small']} small, "
        f"{counts['format_only_spread']} format-only-spread and {counts['degenerate']} degenerate groups."
    )
    print(
        f"Telemetry: exact_spread_groups={counts['exact_spread_groups']} "
        f"science_only_spread_groups={counts['science_only_spread_groups']} "
        f"ties={counts['tied_groups']} format_only_spread_dropped={counts['format_only_spread']} "
        f"accepted_retries={counts['accepted_retries']} "
        f"valid_zero={counts['valid_zero']} infra_invalid={counts['infra_invalid']} "
        f"budget_stops={counts['budget_stops']} "
        f"starter_normalized={counts['starter_normalized']} "
        f"reasoning_penalized={counts['reasoning_penalized']}"
    )
    if counts["pointer_total"]:
        print(
            f"pointer_invalid={counts['pointer_invalid']} pointer_total={counts['pointer_total']} "
            f"pointer_failure_rate={counts['pointer_invalid'] / counts['pointer_total']:.1%}"
        )
    if counts["known_domain"]:
        print(f"Bone share among episodes with domain metadata: {counts['bone'] / counts['known_domain']:.1%}")
    if not counts["groups"]:
        parser.exit(1, "No groups met the export filters.\n")


if __name__ == "__main__":
    main()
