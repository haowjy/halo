"""Build the bone-first candidate mix from a snapshot of converted scans."""

import argparse
import json
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import cohort
from .bone_specimens import (
    ANIMAL_CAP,
    BONE_MANIFEST,
    BONE_SPLIT_SETTINGS,
    DEFAULT_HOLDOUT,
    DEFAULT_SOURCE_POLICIES,
    DEFAULT_TRAIN_SOURCE_CAP,
    BoneSplitSettings,
    load_bone_specimens,
    load_bone_split_settings,
    parse_source_policies,
    parse_volume_record,
    validate_configured_sources,
)
from .candidate_release import (
    DEFAULT_VARIANTS,
    REPORT_FORMATS,
    build_candidate_task,
    build_candidates,
    build_scan_cases,
    candidate_bank,
    draw_bugs,
    invalid_cases,
)
from .case_input import CohortCase, CohortMember
from .crop_library import build_specimen_crops
from .overlap import verify_overlap
from .protocol import TRABECULAR
from .release import Request
from .tasks import BONE_PREFIX, SOURCE_ATTRIBUTION, BoneCase, task_animals
from .volumes import CROP_OFFSETS, LIBRARY_DIR

_BONE = {"train": 900, "eval": 174}
_COHORT = {"train": 24, "eval": 18}
_COHORT_MUTATIONS = tuple(cohort.BUGS)
_OTHER = {
    "train": {"plate": 65, "dose_response": 75, "qpcr": 85, "cell_imaging": 170, "colocalization": 130, "flow": 75},
    "eval": {"plate": 30, "microscopy": 30, "clinical": 55},
}
# A valid crop can make some legacy mutations indistinguishable, even on a fresh animal.
_SCAN_MUTATIONS = {
    "archive_centroid": "archive_centroid_unscaled",
    "archive_labels": "archive_cubic_voxel",
    "full_scan_otsu": "assume_unit_voxel_volume",
    "wrong_euler_denominator": "tv_whole_scan",
}
_ASSETS = (
    "cell_imaging",
    "colocalization",
    "bbbc050-*.npz",
    "msd-hippocampus-*.npz",
    "fr-fcm-*.npy",
    "raw_OD600_kinetics_57_plate_runs.zip",
    "prism_curves.csv",
    "snail_cq.csv",
    "cell_imaging-sources.jsonl",
    "clinical-sources.jsonl",
    "colocalization-sources.jsonl",
    "experiment-sources.jsonl",
    "flow-sources.jsonl",
)


def _ranked(animals, usage, rng):
    return sorted(rng.permutation(sorted(animals)).tolist(), key=usage.__getitem__)


def _buckets(specimens, settings, rng):
    animals = defaultdict(list)
    for specimen in specimens.values():
        animals[specimen.animal_id].append(specimen)
    sources = defaultdict(list)
    for animal, records in animals.items():
        group = {record.group for record in records if record.group is not None}
        if len(group) > 1 or len({record.species for record in records}) != 1:
            raise ValueError(f"{animal}: inconsistent group or species across scans")
        sources[records[0].source].append((animal, next(iter(group), None)))
    splits = {"train": {}, "eval": {}}
    for source, records in sorted(sources.items()):
        group_members = defaultdict(list)
        for animal, group in records:
            group_members[group].append(animal)
        if source == settings.holdout_source:
            held_out = {animal for animal, _ in records}
        elif settings.source_policies[source].split_unit == "species":
            species = sorted({animals[animal][0].species for animal, _ in records})
            count = min(max(1, round(len(species) / 4)), len(species) - 1)
            excluded = set(rng.permutation(species)[:count])
            held_out = {animal for animal, _ in records if animals[animal][0].species in excluded}
        elif source in cohort.CONTRASTS:
            held_out = set()
        else:
            held_out = set()
            for members in group_members.values():
                desired = max(1, round(len(members) / 4))
                held_out.update(rng.permutation(sorted(members))[: min(desired, len(members) - 1)])
            if not held_out and len(records) > 1:
                held_out.add(str(rng.choice(sorted(animal for animal, _ in records))))
        for animal, _ in records:
            splits["eval" if animal in held_out else "train"][animal] = sorted(
                animals[animal], key=lambda record: record.scan_id
            )
    # The scan templates need one visible and two hidden animals.
    train, evaluation = splits["train"], splits["eval"]
    while len(evaluation) < 3:
        remaining = Counter(records[0].source for records in train.values())
        candidates = [
            animal
            for animal, records in train.items()
            if records[0].source not in cohort.CONTRASTS
            and settings.source_policies[records[0].source].split_unit == "animal"
            and remaining[records[0].source] > 1
        ]
        if not candidates:
            break
        animal = min(candidates, key=lambda item: (-remaining[train[item][0].source], item))
        evaluation[animal] = train.pop(animal)
    return splits


def _cohorts(library, split, source, all_animals, usage, rng):
    target = _COHORT[split]
    contrast = cohort.CONTRASTS[source]
    arms = {
        group: {
            animal: [record for record in records if record.source == source and record.group == group]
            for animal, records in all_animals.items()
            if any(record.source == source and record.group == group for record in records)
        }
        for group in (contrast.test, contrast.reference)
    }
    tasks = []
    for _ in range(target * 6):
        if len(tasks) == target:
            break
        ranks = [
            _ranked((animal for animal in arm if usage[animal] < ANIMAL_CAP), usage, rng) for arm in arms.values()
        ]
        if any(len(rank) < 4 for rank in ranks):
            break
        cases = []
        for offset in (0, 2):
            roster = []
            for rank, arm in zip(ranks, arms.values(), strict=True):
                for animal in rank[offset : offset + 2]:
                    member = rng.choice(arm[animal])
                    roster.append(CohortMember(member.scan_id, animal, int(rng.integers(len(CROP_OFFSETS)))))
            rng.shuffle(roster)
            cases.append(CohortCase(int(rng.integers(1, 2**62)), tuple(roster)))
        bug = _COHORT_MUTATIONS[len(tasks) % len(_COHORT_MUTATIONS)]
        if not cohort.is_discriminating(cohort.read_inputs(library, cases[1]), contrast):
            continue
        task_id = f"{BONE_PREFIX}-{split}-{len(tasks) + 1:04d}"
        # The eval split has the reusable analysis without a near-identical starter.
        kind = "fix" if split == "train" else "write"
        recipe = Request(contrast.protocol, kind, "", contrast.protocol, contrast.request, tuple(cohort.UNITS))
        source_record = load_bone_specimens(library)[cases[0].source_specimen]
        tasks.append(
            build_candidate_task(
                task_id,
                cohort.DOMAIN,
                recipe,
                cases,
                source_record.attribution,
                REPORT_FORMATS[len(tasks) % len(REPORT_FORMATS)],
                bugs=(bug,) if kind == "fix" else (),
            )
        )
        usage.update(member.animal_id for case in cases for member in case.members)
    return tasks


def _visible_schedule(sources, usage, tasks, cap):
    """Fill the largest balanced train quota, with square-root weights on single scans."""
    weights = {source: sqrt(count) for source, count in Counter(sources.values()).items()}
    available = Counter()
    for animal, source in sources.items():
        available[source] += ANIMAL_CAP - usage[animal]
    seeded = Counter(sources[task.visible_case.members[0].animal_id] for task in tasks)
    maximum = min(_BONE["train"], len(tasks) + sum(available.values()) // 3)
    for count in range(maximum, len(tasks) - 1, -1):
        ceiling = int(cap * count)
        limits = {source: min(available[source], ceiling - seeded[source]) for source in weights}
        if min(limits.values(), default=-1) >= 0 and sum(limits.values()) >= count - len(tasks):
            break
    else:
        raise ValueError("Train bone source cap cannot be met with the available cohorts and animals")
    assigned = Counter()
    schedule = []
    for _ in range(count - len(tasks)):
        source = min(
            (source for source in weights if assigned[source] < limits[source]),
            key=lambda key: ((assigned[key] + 1) / weights[key], key),
        )
        assigned[source] += 1
        schedule.append(source)
    return schedule


def _choose_scans(animals, usage, rng, size, source, reserved):
    if source is None:
        selected = _ranked((animal for animal in animals if usage[animal] < ANIMAL_CAP), usage, rng)[:size]
        rng.shuffle(selected)
        return selected
    ready = _ranked((animal for animal in animals if usage[animal] < ANIMAL_CAP), usage, rng)
    by_source = {animal: animals[animal][0].source for animal in ready}
    selected = [next(animal for animal in ready if by_source[animal] == source)]
    free = Counter()
    for animal, dataset in by_source.items():
        free[dataset] += ANIMAL_CAP - usage[animal]
    reserved[source] -= 1
    free[source] -= 1
    for animal in ready:
        dataset = by_source[animal]
        if animal != selected[0] and free[dataset] > reserved[dataset]:
            selected.append(animal)
            free[dataset] -= 1
            if len(selected) == size:
                break
    return selected


def _single_scans(split, animals, usage, rng, limit, start, source_policies, *, schedule=None):
    bank, _ = candidate_bank("bone", split)
    if split == "train":
        bank = tuple(recipe for recipe in bank if recipe.kind != "report")
    bank = tuple(replace(recipe, bugs=tuple(_SCAN_MUTATIONS.get(bug, bug) for bug in recipe.bugs)) for recipe in bank)
    reserved = Counter(schedule or ())
    for offset in range(len(schedule) if schedule is not None else limit):
        cycle, within = divmod(offset, len(bank))
        recipe = bank[within]
        size = 1 if recipe.kind == "report" else 3
        source = schedule[offset] if schedule is not None else None
        selected = _choose_scans(animals, usage, rng, size, source, reserved)
        if len(selected) < size:
            if source is not None:
                raise ValueError("Not enough distinct hidden animals for the balanced train quota")
            break
        records = [rng.choice(animals[animal]) for animal in selected]
        if not set(TRABECULAR).isdisjoint(recipe.metrics) and not all(
            source_policies[record.source].supports_spheres(record) for record in records
        ):
            compatible = tuple(
                candidate
                for candidate in bank
                if set(TRABECULAR).isdisjoint(candidate.metrics) and candidate.kind != "report"
            )
            matching = tuple(candidate for candidate in compatible if candidate.kind == recipe.kind)
            choices = matching or compatible
            recipe = choices[offset % len(choices)]
        bugs = draw_bugs(recipe, cycle, rng, DEFAULT_VARIANTS)
        invalid = invalid_cases(recipe, cycle, rng, DEFAULT_VARIANTS)
        base = build_scan_cases(recipe, [record.scan_id for record in records], rng, invalid, bugs)
        cases = [
            BoneCase(**asdict(case), animal_id=record.animal_id) for case, record in zip(base, records, strict=True)
        ]
        task_id = f"{BONE_PREFIX}-{split}-{start + offset + 1:04d}"
        yield build_candidate_task(
            task_id,
            "bone",
            recipe,
            cases,
            records[0].attribution,
            REPORT_FORMATS[(offset + cycle) % len(REPORT_FORMATS)],
            bugs=bugs,
            partial_starter=split == "train" and cycle % DEFAULT_VARIANTS.partial_starter_every == 0,
        )
        usage.update(selected)


def _other_tasks(split, seed, bone_count, start):
    quotas = {domain: max(1, round(count * bone_count / _BONE[split])) for domain, count in _OTHER[split].items()}
    used = Counter()
    for task in build_candidates(split, seed):
        domain = getattr(task.visible_case, "domain", "bone")
        if used[domain] < quotas.get(domain, 0):
            used[domain] += 1
            start += 1
            yield replace(task, id=f"{BONE_PREFIX}-{split}-{start:04d}")


def build_bone_splits(library: Path, seed: int):
    """Reproduce both splits from the frozen specimen library and seed."""
    specimens = load_bone_specimens(library)
    settings = load_bone_split_settings(library)
    if settings is None:
        raise ValueError("Bone-first crop libraries need frozen split settings")
    validate_configured_sources((item.source for item in specimens.values()), settings)
    holdout_source = settings.holdout_source
    splits = {}
    for split, animals in _buckets(specimens, settings, np.random.default_rng([seed, 7])).items():
        rng = np.random.default_rng([seed, 7, int(split == "eval")])
        usage = Counter()
        source = holdout_source if split == "eval" else "stephens" if holdout_source == "ranzoni" else "ranzoni"
        tasks = _cohorts(library, split, source, animals, usage, rng) if source in cohort.CONTRASTS else []
        schedule = None
        if split == "train":
            sources = {animal: records[0].source for animal, records in animals.items()}
            schedule = _visible_schedule(sources, usage, tasks, settings.train_source_cap)
        tasks.extend(
            _single_scans(
                split,
                animals,
                usage,
                rng,
                _BONE[split] - len(tasks),
                len(tasks),
                settings.source_policies,
                schedule=schedule,
            )
        )
        if not tasks:
            raise ValueError(f"{split}: too few eligible animals to make bone tasks")
        tasks.extend(_other_tasks(split, seed, len(tasks), len(tasks)))
        splits[split] = tasks
    return splits


def load_volume_rows(volumes, settings, excluded_sources):
    """Read eligible converted rows and reject sources without an explicit policy."""
    rows = [
        row
        for row in map(json.loads, (volumes / "manifest.jsonl").read_text(encoding="utf-8").splitlines())
        if row["real_intensity"] and row["source"] not in excluded_sources
    ]
    validate_configured_sources((row["source"] for row in rows), settings)
    if not rows:
        raise ValueError("Bone volume manifest has no eligible real-intensity scans")
    return rows


def _copy_library(volumes, base, output, rows):
    library = output / LIBRARY_DIR
    library.mkdir()
    for pattern in _ASSETS:
        for item in base.glob(pattern):
            target = library / item.name
            (shutil.copytree if item.is_dir() else shutil.copyfile)(item, target)
    old = {
        row["file"]: row for row in map(json.loads, (base / "manifest.jsonl").read_text(encoding="utf-8").splitlines())
    }
    records, provenance = {}, []
    for row in rows:
        record = parse_volume_record(row)
        if record.scan_id in records:
            raise ValueError(f"Duplicate converted scan: {record.scan_id}")
        records[record.scan_id] = record
        filenames = [f"{record.scan_id}-{index}.npz" for index in range(len(CROP_OFFSETS))]
        if all(name in old for name in filenames):
            for name in filenames:
                shutil.copyfile(base / name, library / name)
                provenance.append(old[name])
        else:
            provenance.extend(build_specimen_crops(volumes, library, row, output / "member.npy", record.attribution))
    (output / "member.npy").unlink(missing_ok=True)
    _write_rows(library / "manifest.jsonl", provenance)
    _write_rows(library / BONE_MANIFEST, (asdict(record) for record in records.values()))
    return library, records


def _write_rows(filename, rows):
    with filename.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_attribution(output, splits, records):
    attribution = {}
    for task in (task for tasks in splits.values() for task in tasks):
        for member in task_animals(task):
            item = records[member.source_specimen].attribution
            attribution[item.doi] = item
        if not any(task_animals(task)):
            for case in (task.visible_case, *task.hidden_cases):
                item = SOURCE_ATTRIBUTION[case.source_specimen]
                attribution[item.doi] = item
    lines = [
        "# Source attribution",
        "",
        "Distribute the clinical subset and its adapted assets separately under CC BY-SA 4.0.",
        "",
        "| Creator | Dataset | DOI | License | Changes |",
        "|---|---|---|---|---|",
        *(
            f"| {item.creator} | {item.title} | [{item.doi}](https://doi.org/{item.doi}) | "
            f"[{item.licence}]({item.licence_url}) | {item.intensity_changes} |"
            for item in attribution.values()
        ),
    ]
    (output / "ATTRIBUTION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--volumes", required=True, type=Path)
    parser.add_argument("--source-release", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--holdout-source", default=DEFAULT_HOLDOUT)
    parser.add_argument("--train-source-cap", type=float, default=DEFAULT_TRAIN_SOURCE_CAP)
    parser.add_argument("--source-policies", type=Path, help="JSON policies to add to or replace the defaults")
    parser.add_argument("--exclude-source", action="append", default=[], help="Explicitly omit a dataset; repeatable")
    args = parser.parse_args()
    try:
        overrides = (
            parse_source_policies(json.loads(args.source_policies.read_text(encoding="utf-8")))
            if args.source_policies
            else {}
        )
        settings = BoneSplitSettings(
            args.holdout_source, args.train_source_cap, {**DEFAULT_SOURCE_POLICIES, **overrides}
        )
        rows = load_volume_rows(args.volumes, settings, set(args.exclude_source))
    except ValueError as error:
        parser.error(str(error))
    output = args.output.resolve()
    if output.exists() or output.is_relative_to(Path(__file__).resolve().parents[3]):
        parser.error("output must be a new directory outside the checkout")
    if any(output.is_relative_to(source.resolve()) for source in (args.volumes, args.source_release)):
        parser.error("output must be separate from both inputs")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
        staging = Path(temporary) / "release"
        staging.mkdir()
        library, records = _copy_library(args.volumes, args.source_release / LIBRARY_DIR, staging, rows)
        (library / BONE_SPLIT_SETTINGS).write_text(json.dumps(asdict(settings)) + "\n", encoding="utf-8")
        splits = build_bone_splits(library, args.seed)
        verify_overlap(splits["train"], splits["eval"], library=library)
        _write_attribution(staging, splits, records)
        for split, tasks in splits.items():
            _write_rows(staging / f"{split}.jsonl", (asdict(task) for task in tasks))
            counts = Counter(
                (
                    records[task.source_specimen].source
                    if task.source_specimen in records
                    else task.visible_case.domain,
                    task.family,
                    getattr(task.visible_case, "domain", "bone"),
                )
                for task in tasks
            )
            bone_count = sum(n for (_, _, domain), n in counts.items() if domain in ("bone", "cohort"))
            cohort_count = sum(n for (_, _, domain), n in counts.items() if domain == "cohort")
            print(
                f"{split}: {len(tasks)} tasks; bone {bone_count}/{_BONE[split]}, "
                f"cohort {cohort_count}/{_COHORT[split]}"
            )
            for (source, family, domain), count in sorted(counts.items()):
                print(f"  {source} / {domain} / {family}: {count}")
        if not any(record.source == settings.holdout_source for record in records.values()):
            print(f"Whole-dataset eval holdout {settings.holdout_source}: no eligible scans in this snapshot")
        staging.rename(output)


if __name__ == "__main__":
    main()
