"""Reject overlapping held-out families, case seeds, prompts and Python starters."""

import argparse
import io
import json
import keyword
import re
import token
import tokenize
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from functools import partial
from pathlib import Path

from .bone_specimens import ANIMAL_CAP, load_bone_specimens, load_bone_split_settings, validate_configured_sources
from .case_input import CohortCase
from .tasks import BONE_PREFIX, SplitTask, load_tasks, task_animals
from .volumes import LIBRARY_DIR

_PROMPT_LIMIT = 0.55
_STARTER_LIMIT = 0.48
_STARTER_SHAPE_LIMIT = 0.65
_PUNCTUATION = re.compile(r"[^\W\d]+|\d+(?:\.\d+)?|[^\s\w]")
_SKIP = {token.COMMENT, token.DEDENT, token.ENDMARKER, token.INDENT, token.NEWLINE, token.NL}


def framing_key(frame: str) -> tuple[str, ...]:
    """Normalize opening prose without weighting the fixed contract."""
    return tuple(re.findall(r"\w+", unicodedata.normalize("NFKC", frame).casefold()))


def framing_ngrams(frame: str) -> set:
    return _ngrams(_prompt_tokens(frame), 3)


def _similarity(left, right):
    return len(left & right) / len(left | right) if left or right else 0.0


def verify_framing_overlap(train, held_out):
    """Check train/eval openings, ignoring rows without an opening."""
    pairs = _closest(train, held_out, lambda item: item[1], _prompt_tokens, 3, _PROMPT_LIMIT, allow_empty=True)
    if pairs and pairs["similarity"] >= pairs["threshold"]:
        raise ValueError(f"Cross-split near-duplicate prompt framing: {pairs}")
    return pairs


def has_framing_overlap(grams, other_grams) -> bool:
    return _similarity(grams, other_grams) >= _PROMPT_LIMIT


def _prompt_tokens(prompt):
    return tuple("<num>" if word[0].isdigit() else word for word in _PUNCTUATION.findall(prompt.lower()))


def _starter_tokens(source, *, shape_only=False):
    tokens = []
    for entry in tokenize.generate_tokens(io.StringIO(source).readline):
        if entry.type in _SKIP:
            continue
        word = entry.string
        if entry.type == token.NUMBER:
            word = "<num>"
        elif entry.type == token.STRING:
            word = "<str>" if shape_only else re.sub(r"\d+(?:\.\d+)?", "<num>", word)
        elif shape_only and entry.type == token.NAME and not keyword.iskeyword(word):
            word = "<id>"
        tokens.append(word)
    return tuple(tokens)


def _ngrams(tokens, width):
    return set(zip(*(tokens[i:] for i in range(min(width, len(tokens)))), strict=False))


def _fingerprints(tasks, get_text, tokenize_text, width):
    unique = {}
    for task in tasks:
        if (raw := get_text(task)) and (normalized := tokenize_text(raw)) not in unique:
            unique[normalized] = (task[0] if isinstance(task, tuple) else task.id, _ngrams(normalized, width))
    return unique


def _closest(train, evaluation, get_text, tokenize_text, width, limit, *, allow_empty=False):
    left = _fingerprints(train, get_text, tokenize_text, width)
    right = _fingerprints(evaluation, get_text, tokenize_text, width)
    if not left or not right:
        if allow_empty:
            return None
        raise ValueError("Both splits need nonempty prompts and starters.")
    score, pair = max(
        (
            1.0 if a == b else _similarity(grams_a, grams_b),
            (train_id, eval_id),
        )
        for a, (train_id, grams_a) in left.items()
        for b, (eval_id, grams_b) in right.items()
    )
    return {"train": pair[0], "eval": pair[1], "similarity": score, "threshold": limit, "ngram_width": width}


def _bone_animals(tasks, split):
    usage = Counter()
    for task in tasks:
        ids = [case.animal_id for case in task_animals(task)]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{task.id}: an animal repeats within the task")
        usage.update(ids)
    if overused := {animal: count for animal, count in usage.items() if count > ANIMAL_CAP}:
        raise ValueError(f"{split}: animal reuse exceeds {ANIMAL_CAP}: {overused}")
    return usage.keys()


def _train_bone_by_source(tasks, specimens):
    groups = defaultdict(list)
    for task in tasks:
        if any(task_animals(task)):
            groups[specimens[task.source_specimen].source].append(task)
    return groups


def resolve_source_balance_drops(train: Iterable[SplitTask], library: Path) -> dict[str, str]:
    """Return IDs and sources of the fewest drops needed to preserve the train bone cap."""
    settings = load_bone_split_settings(library)
    if settings is None:
        return {}
    specimens = load_bone_specimens(library)
    groups = _train_bone_by_source(train, specimens)
    total = sum(map(len, groups.values()))
    if not total:
        return {}
    cohort_counts = {
        source: sum(isinstance(task.visible_case, CohortCase) for task in tasks) for source, tasks in groups.items()
    }
    for retained in range(total, 0, -1):
        source_limit = int(settings.train_source_cap * retained)
        if surplus := sorted(source for source, count in cohort_counts.items() if count > source_limit):
            raise ValueError(
                f"Train bone source cap cannot retain the cohorts from {', '.join(surplus)}; "
                "approve more drafts from other sources"
            )
        if sum(min(len(tasks), source_limit) for tasks in groups.values()) >= retained:
            # Cohorts take priority, then earlier candidates within each source.
            return {
                task.id: source
                for source, tasks in groups.items()
                for task in sorted(tasks, key=lambda t: (not isinstance(t.visible_case, CohortCase), t.id))[
                    source_limit:
                ]
            }
    raise ValueError("Assigned train bone tasks cannot meet the source cap; approve more drafts for other sources")


def verify_overlap(
    train: Iterable[SplitTask],
    evaluation: Iterable[SplitTask],
    *,
    framing: tuple[list[str], list[str]] | None = None,
    library: Path | None = None,
) -> dict:
    """Return closest cross-split pairs or raise on a shared group or near duplicate."""
    train, evaluation = tuple(train), tuple(evaluation)
    if any(task.id.startswith(f"{BONE_PREFIX}-") for task in (*train, *evaluation)):
        if not all(task.id.startswith(f"{BONE_PREFIX}-") for task in (*train, *evaluation)):
            raise ValueError("Cannot mix bone-first and legacy task versions")
        train_animals, eval_animals = _bone_animals(train, "train"), _bone_animals(evaluation, "eval")
        if shared := train_animals & eval_animals:
            raise ValueError(f"Shared animals: {sorted(shared)}")
        if library is not None and (settings := load_bone_split_settings(library)) is not None:
            holdout = settings.holdout_source
            prefix = f"{holdout}:"
            specimens = load_bone_specimens(library)
            validate_configured_sources((item.source for item in specimens.values()), settings)
            if any(animal.startswith(prefix) for animal in train_animals):
                raise ValueError(f"{holdout} must appear only in evaluation")
            if any(specimen.source == holdout for specimen in specimens.values()) and not any(
                animal.startswith(prefix) for animal in eval_animals
            ):
                raise ValueError(f"{holdout} has eligible scans but no evaluation case")
            source_counts = {source: len(tasks) for source, tasks in _train_bone_by_source(train, specimens).items()}
            if max(source_counts.values(), default=0) > int(settings.train_source_cap * sum(source_counts.values())):
                raise ValueError(f"Train bone source cap exceeded: {dict(source_counts)}")
            used_species = []
            for tasks in (train, evaluation):
                used = set()
                for task in tasks:
                    for member in task_animals(task):
                        specimen = specimens[member.source_specimen]
                        if settings.source_policies[specimen.source].split_unit == "species":
                            used.add((specimen.source, specimen.species))
                used_species.append(used)
            if shared := used_species[0] & used_species[1]:
                raise ValueError(f"Shared held-out species: {sorted(shared)}")
    train_protocols = {task.protocol for task in train}
    if train_protocols != {"bench"} and not ({task.protocol for task in evaluation} - train_protocols):
        raise ValueError("Evaluation needs a held-out protocol")
    if train_protocols != {"bench"} and not {getattr(task.visible_case, "domain", "bone") for task in evaluation} - {
        getattr(task.visible_case, "domain", "bone") for task in train
    }:
        raise ValueError("Evaluation needs a held-out domain")
    for dimension, keys in (
        ("task IDs", lambda tasks: {task.id for task in tasks}),
        ("template families", lambda tasks: {task.split_family for task in tasks}),
        (
            "source specimens",
            lambda tasks: {case.source_specimen for task in tasks for case in (task.visible_case, *task.hidden_cases)},
        ),
        (
            ("bug types", lambda tasks: {bug for task in tasks for bug in task.bug_ids})
            if train_protocols == {"bench"}
            else ("bug combinations", lambda tasks: {task.bug_ids for task in tasks if task.bug_ids})
        ),
        (
            "case seeds",
            lambda tasks: {case.seed for task in tasks for case in (task.visible_case, *task.hidden_cases)},
        ),
    ):
        if shared := keys(train) & keys(evaluation):
            raise ValueError(f"Shared {dimension}: {sorted(shared)}")

    def measure_source(task):
        return (
            task.workspace_files.get(task.starter_path)
            if task.family in {"fix", "report"} or task.protocol == "bench"
            else None
        )

    if any(task.layout for task in (*train, *evaluation)):
        if not all(task.layout for task in (*train, *evaluation)):
            raise ValueError("Cannot mix fixed and flexible workspace layouts")
        for label, values in (
            ("protocol paths", lambda task: (task.protocol_path,)),
            ("input directories", lambda task: {name.rpartition("/")[0] for name in task.layout.inputs.values()}),
            ("input basenames", lambda task: {name.rpartition("/")[2] for name in task.layout.inputs.values()}),
            ("starter paths", lambda task: (task.starter_path,) if task.starter_path else ()),
        ):
            shared = {v for task in train for v in values(task)} & {v for task in evaluation for v in values(task)}
            if shared:
                raise ValueError(f"Shared {label}: {sorted(shared)}")

    pairs = {
        "prompts": _closest(
            train,
            evaluation,
            lambda task: task.prompt
            if task.protocol == "bench" or task.layout is not None
            else task.prompt.partition("\n\n")[0],
            _prompt_tokens,
            3,
            _PROMPT_LIMIT,
        ),
        "starters": _closest(train, evaluation, measure_source, _starter_tokens, 5, _STARTER_LIMIT),
        "starter shapes": _closest(
            train, evaluation, measure_source, partial(_starter_tokens, shape_only=True), 5, _STARTER_SHAPE_LIMIT
        ),
    }
    if framing is not None:
        train_frames, eval_frames = framing
        pairs["prompt framing"] = verify_framing_overlap(
            [(task.id, frame) for task, frame in zip(train, train_frames, strict=True)],
            [(task.id, frame) for task, frame in zip(evaluation, eval_frames, strict=True)],
        )
    for name, pair in pairs.items():
        if pair and pair["similarity"] >= pair["threshold"]:
            raise ValueError(f"Cross-split near-duplicate {name}: {pair}")
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("eval", type=Path)
    args = parser.parse_args()
    overlap = verify_overlap(load_tasks(args.train), load_tasks(args.eval), library=args.train.parent / LIBRARY_DIR)
    print(json.dumps(overlap, indent=2))


if __name__ == "__main__":
    main()
