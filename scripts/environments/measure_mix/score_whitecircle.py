"""Score eval trajectories with White Circle and append a keyed offline GRPO score file.

Resume with the same trajectories and policy config. After a failed episode, rerun
with the same output to skip scores already saved.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import uuid
from collections import Counter, deque
from collections.abc import Iterator
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from halo.env import env_str
from halo.rewards.samples import ScoringSample, final_assistant_text
from halo.rewards.scorers.whitecircle import (
    API_KEY_VARIABLE,
    MAX_EVENTS_PER_REQUEST,
    CompletionVerdict,
    conversation_events,
    require_whitecircle,
    resolve_completion_verdict,
    validate_event_results,
)
from halo.rewards.terms import WhiteCircleTerm
from scripts.environments.measure_mix.export_offline_grpo import (
    episode_key,
    episode_messages,
    episodes,
    is_graded,
    records,
    split_conversation,
)

if TYPE_CHECKING:
    from whitecircle import WhiteCircle
    from whitecircle.types import Event

EpisodeKey = tuple[str | int, int | None]


class _EventPacer:
    """Share one rolling event budget across all requests and episodes."""

    def __init__(self, rate: float):
        self.capacity = max(1, int(rate))
        self.chunk_size = min(MAX_EVENTS_PER_REQUEST, self.capacity)
        self.window = max(1.0, 1.0 / rate)
        self.sent: deque[tuple[float, int]] = deque()
        self.used = 0

    def wait(self, count: int) -> None:
        while True:
            now = time.monotonic()
            while self.sent and self.sent[0][0] + self.window <= now:
                _, expired = self.sent.popleft()
                self.used -= expired
            if self.used + count <= self.capacity:
                self.sent.append((now, count))
                self.used += count
                return
            time.sleep(self.sent[0][0] + self.window - now)


def _load_terms(path: Path, environment_id: str | None) -> dict[str, WhiteCircleTerm]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("kinds"), dict) or not config["kinds"]:
        raise ValueError(f"{path}: expected a non-empty 'kinds' mapping")
    if unknown := config.keys() - {"kinds", "environment_id", "region", "view", "include_reasoning", "allow_unjudged"}:
        raise ValueError(f"{path}: unknown top-level fields {sorted(unknown)}")
    terms = {}
    for family, spec in config["kinds"].items():
        if not isinstance(family, str) or not isinstance(spec, dict) or "name" not in spec:
            raise ValueError(f"{path}: each kind must map a family name to an object with a term name")
        if unknown := spec.keys() - {"name", "policies", "checklist"}:
            raise ValueError(f"{path}: kind {family!r} has unknown fields {sorted(unknown)}")
        try:
            term = WhiteCircleTerm(
                **spec,
                environment_id=environment_id if environment_id is not None else config.get("environment_id"),
                region=config.get("region", "us"),
                view=config.get("view", "full"),
                include_reasoning=config.get("include_reasoning", False),
                allow_unjudged=config.get("allow_unjudged", ()),
                max_retries=0,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}: kind {family!r}: {exc}") from exc
        if not (term.checklist or term.policies):
            raise ValueError(f"{path}: kind {family!r} must list policy ids in checklist or policies")
        terms[family] = term
    return terms


def _load_families(paths: list[Path]) -> dict[str | int, str]:
    families = {}
    for path in paths:
        for row in records(path):
            task_id, family = row.get("id"), row.get("family")
            if not isinstance(task_id, (str, int)):
                raise ValueError(f"{path}: expected a release record with an id")
            if not isinstance(family, str) or not family:
                continue
            if task_id in families and families[task_id] != family:
                raise ValueError(f"{path}: conflicting families for task {task_id!r}")
            families[task_id] = family
    return families


def _completed_keys(path: Path) -> set[EpisodeKey]:
    if not path.exists():
        return set()
    completed = set()
    for row in records(path):
        if row.get("status") == "ok":
            if "task_id" not in row or "sample_idx" not in row:
                raise ValueError(f"{path}: successful score is missing task_id or sample_idx")
            key = row["task_id"], row["sample_idx"]
            if key in completed:
                raise ValueError(f"{path}: duplicate successful score for {key!r}")
            completed.add(key)
    return completed


def _pending_episodes(
    args: argparse.Namespace,
    terms: dict[str, WhiteCircleTerm],
    families: dict[str | int, str],
    completed: set[EpisodeKey],
) -> Iterator[tuple[EpisodeKey, str, WhiteCircleTerm, ScoringSample]]:
    seen = set()
    for meta, episode in episodes(args.trajectories):
        key = episode_key(episode)
        if key in seen:
            raise ValueError(f"Trajectory key {key!r} repeats; cannot write keyed scores")
        seen.add(key)
        if not is_graded(episode) or (args.passing_only and episode.get("success") is not True):
            continue
        if (conversation := split_conversation(episode_messages(episode))) is None:
            continue
        if key in completed:
            continue
        family = families.get(key[0], "*")
        term = terms.get(family) or terms.get("*")
        if term is None:
            if family == "*":
                raise ValueError(f"Task {key[0]!r} has no known family; check --release-files or configure kind '*'")
            raise ValueError(f"Task {key[0]!r} has family {family!r}, but no matching kind or '*' fallback")
        prompt, completion = conversation
        yield (
            key,
            family,
            term,
            ScoringSample(
                prompt=prompt,
                completion=completion,
                final_answer=final_assistant_text(completion),
                tools=meta["tools"],
            ),
        )


def _score(
    client: WhiteCircle, events: list[Event], completion_ids: list[str], term: WhiteCircleTerm, pacer: _EventPacer
) -> CompletionVerdict:
    session = uuid.uuid4().hex
    results = {}
    for start in range(0, len(events), pacer.chunk_size):
        chunk = events[start : start + pacer.chunk_size]
        pacer.wait(len(chunk))
        batch = client.events.check_many(chunk, external_session_id=session)
        validate_event_results(chunk, batch.results)
        results.update({result.event_id: result for result in batch.results})
    return resolve_completion_verdict(
        [results.get(key) for key in completion_ids], {event.event_id: event for event in events}, term
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectories", nargs="+", type=Path, help="Eval JSONL files with meta and episode records")
    parser.add_argument("--config", required=True, type=Path, help="YAML mapping task families to White Circle terms")
    parser.add_argument("--environment-id", help="Override the environment id in the config")
    parser.add_argument(
        "--release-files", nargs="+", default=[], type=Path, help="JSONL files mapping task ids to families"
    )
    parser.add_argument("--output", required=True, type=Path, help="Append scores to this JSONL file")
    parser.add_argument("--passing-only", action="store_true", help="Score only graded episodes with success=true")
    parser.add_argument("--max-events-per-sec", type=float, default=5.0, help="Event rate limit (default: 5)")
    parser.add_argument(
        "--dry-run", action="store_true", help="Count the work without sending events or writing scores"
    )
    parser.add_argument("--max-episodes", type=int, default=0, help="Limit new scores (default: all)")
    args = parser.parse_args(argv)
    if not math.isfinite(args.max_events_per_sec) or args.max_events_per_sec <= 0:
        parser.error("--max-events-per-sec must be positive and finite")
    if args.max_episodes < 0:
        parser.error("--max-episodes must be nonnegative")
    if any(args.output.resolve() == path.resolve() for path in [*args.trajectories, args.config, *args.release_files]):
        parser.error("--output must differ from the input files")

    terms = _load_terms(args.config, args.environment_id)
    families = _load_families(args.release_files)
    completed = _completed_keys(args.output)
    counts = Counter()
    total_events = 0
    pacer = _EventPacer(args.max_events_per_sec)
    pending = _pending_episodes(args, terms, families, completed)
    with ExitStack() as stack:
        client = None
        output = None
        for key, family, term, sample in islice(pending, args.max_episodes or None):
            events, completion_ids = conversation_events(sample, term)
            if not completion_ids:
                raise ValueError(f"Episode {key!r}: no assistant events to score with view {term.view}")
            if not args.dry_run:
                if client is None:
                    api_key = env_str(API_KEY_VARIABLE, "").strip()
                    if not api_key:
                        parser.error(f"set {API_KEY_VARIABLE} to score episodes")
                    wc = require_whitecircle()
                    client = stack.enter_context(
                        wc.WhiteCircle(
                            api_key=api_key,
                            environment_id=term.environment_id,
                            region=term.region,
                            max_retries=0,
                            timeout=term.request_timeout,
                        )
                    )
                    output = stack.enter_context(args.output.open("a", encoding="utf-8"))
                try:
                    verdict = _score(client, events, completion_ids, term, pacer)
                except wc.APIStatusError as exc:
                    raise RuntimeError(f"Episode {key!r}: White Circle returned HTTP {exc.status_code}") from None
                except wc.APIError as exc:
                    raise RuntimeError(
                        f"Episode {key!r}: White Circle request failed ({type(exc).__name__})"
                    ) from None
                except ValueError as exc:
                    raise ValueError(f"Episode {key!r}: {exc}") from exc
                record = {
                    "task_id": key[0],
                    "sample_idx": key[1],
                    "family": family,
                    "term": term.name,
                    "score": verdict.score,
                    "flagged_policies": [policy for policy, hit in verdict.read.items() if hit],
                    "events_sent": len(events),
                    "status": "ok",
                }
                output.write(json.dumps(record) + "\n")
                output.flush()
            counts[family] += 1
            total_events += len(events)
        if not args.dry_run and output is None:
            args.output.touch(exist_ok=True)
    if args.dry_run:
        effective_rate = pacer.capacity / pacer.window
        print(
            f"Would score {counts.total()} episodes, {total_events} events (~{total_events / effective_rate:.1f}s at rate limit)."
        )
    else:
        print(f"Scored {counts.total()} episodes, {total_events} events.")
    for family, count in sorted(counts.items()):
        print(f"  {family}: {count}")


if __name__ == "__main__":
    main()
