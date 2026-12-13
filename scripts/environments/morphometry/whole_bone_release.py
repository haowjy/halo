"""Add anatomically placed whole-bone tasks to a frozen flexible release."""

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from filecmp import cmp
from itertools import combinations
from pathlib import Path

import numpy as np

from ..release_staging import stage_release
from .bone_specimens import ANIMAL_CAP, load_bone_specimens
from .candidate_release import build_candidate_task, build_flexible_task, without_empty_write_starter
from .case_input import WHOLE_BONE, WholeBoneCase
from .overlap import verify_overlap
from .protocol import VOLUMES, WHOLE_BONE_PROTOCOLS
from .reference_whole_bone import MUTATIONS
from .release import Request
from .tasks import BONE_PREFIX, load_tasks, task_animals
from .volumes import LIBRARY_DIR
from .whole_bone_case import WHOLE_BONE_DIRECTORY, read_whole_bone
from .whole_bone_sources import SOURCES

METADATA = "whole-bone-release.json"
REMOVED_STARTERS = "removed_empty_write_starters"
_PLACEMENTS = "placements.jsonl"
_ATTRIBUTION = "ATTRIBUTION.md"
_METHOD_SOURCE = "https://doi.org/10.1002/jbmr.141"
_TARGETS = {"train": {"hasi": 80, "ranzoni": 80}, "eval": {"stephens": 40}}
# The flexible release already holds all base cases and their locked split assignments.
_DIRECTIONS = {
    "train": {
        "write": "Write a script that repeats this analysis on fresh scans.",
        "fix": "Repair the supplied script so it places the region and measures it correctly on fresh scans.",
        "refuse": "Write a script for fresh scans following the protocol's reporting gates.",
    },
    "eval": {
        "write": "Automate the measurement for the remaining scans in the series.",
        "refuse": "Set up a reusable analysis for this series following the protocol's reporting gates.",
    },
}
_OUTPUTS = {
    "train": "Save a Boolean mask on the input grid in region.npy and a JSON report with TV (mm^3), BV (mm^3), and BV/TV (%).",
    "eval": "Mark the voxels used as a Boolean array named region.npy. Give BV/TV (%) alongside BV and TV in mm^3 in JSON.",
}


def _members(base, specimens, archives, split, source):
    assigned = {case.animal_id for task in base[split] for case in task_animals(task)}
    members = defaultdict(list)
    for scan in archives:
        specimen = specimens[scan]
        if specimen.source == source and specimen.animal_id in assigned:
            members[specimen.animal_id].append(specimen)
    return members


def _assign_cases(members, usage, count, rng):
    triads = list(combinations(sorted(members), 3))
    rng.shuffle(triads)
    # Each unordered trio is used at most once; changing only orientation is not a new trio.
    for _ in range(min(count, len(triads))):
        position = min(
            range(len(triads)),
            key=lambda i: (
                max(usage[animal] for animal in triads[i]),
                sum(usage[animal] for animal in triads[i]),
            ),
        )
        animals = triads.pop(position)
        if any(usage[animal] >= ANIMAL_CAP for animal in animals):
            return
        usage.update(animals)
        yield [rng.choice(members[animal]) for animal in rng.permutation(animals)]


def _source_tasks(split, source, assignments, members, seed, rng, *, id_offset, clippable):
    protocol = WHOLE_BONE_PROTOCOLS[source]
    spec = SOURCES[source]
    for cycle, records in enumerate(assignments):
        family = "write"
        if cycle % 5 == 2:
            for position, record in enumerate(records):
                clips = [scan for scan in members[record.animal_id] if scan.scan_id in clippable]
                if clips:
                    records[position] = records[-1]
                    records[-1] = rng.choice(clips)
                    family = "refuse"
                    break
        bugs = (MUTATIONS[(cycle // 2) % len(MUTATIONS)],) if family == "fix" else ()
        request = Request(f"{protocol}_{family}", family, "", protocol, spec.frame, VOLUMES, bugs)
        cases = tuple(
            WholeBoneCase(int(rng.integers(1, 2**62)), record.scan_id, record.animal_id, family == "refuse" and i == 2)
            for i, record in enumerate(records)
        )
        task_id = f"{BONE_PREFIX}-{split}-wholebone-{id_offset + cycle + 1:04d}"
        task = build_candidate_task(task_id, WHOLE_BONE, request, cases, records[0].attribution, "json", bugs=bugs)
        direction = _DIRECTIONS[split][family]
        prompt = f"{spec.frame} {direction} {_OUTPUTS[split]}"
        task = build_flexible_task(task, seed, split)
        yield replace(task, prompt=prompt, template_prompt=prompt, method_source=_METHOD_SOURCE)


def build_whole_bone_tasks(base, library, archives, seed, *, clippable=frozenset()):
    """Return deterministic additions using only animals already assigned to each split."""
    specimens = load_bone_specimens(library)
    archive_ids = tuple(sorted(archives))
    unknown = set(archive_ids) - specimens.keys()
    if unknown:
        raise ValueError(f"Prepared scans not in the frozen specimen roster: {sorted(unknown)}")
    rng = np.random.default_rng(seed)
    result = {}
    for split, source_targets in _TARGETS.items():
        usage = Counter(case.animal_id for task in base[split] for case in task_animals(task))
        tasks = []
        for source, target in source_targets.items():
            members = _members(base, specimens, archive_ids, split, source)
            assignments = _assign_cases(members, usage, target, rng)
            tasks.extend(
                _source_tasks(
                    split,
                    source,
                    assignments,
                    members,
                    seed,
                    rng,
                    id_offset=len(tasks),
                    clippable=clippable,
                )
            )
        result[split] = tasks
    return result


def _load_splits(directory):
    return {split: list(load_tasks(directory / f"{split}.jsonl")) for split in _TARGETS}


def _base_rows(base, tasks):
    """Retain each raw row except for the two fields in exact write stubs."""
    chunks = {}
    removed = {}
    for split, records in tasks.items():
        raw = (base / f"{split}.jsonl").read_bytes().splitlines(keepends=True)
        updated = []
        for line, task in zip(raw, records, strict=True):
            trimmed = without_empty_write_starter(task)
            if trimmed is task:
                updated.append(line)
                continue
            row = json.loads(line)
            del row["workspace_files"][task.starter_path]
            row["layout"]["starter_path"] = None
            updated.append((json.dumps(row, ensure_ascii=False) + "\n").encode())
            fields = {
                "prompt": task.prompt,
                "template_prompt": task.template_prompt,
                "methods": task.workspace_files[task.protocol_path],
            }
            names = "|".join(re.escape(part) for part in {task.starter_path, Path(task.starter_path).name})
            pattern = (
                rf"(?<![\w/.-])(?:{names})(?![\w/-]|\.\w)"
                r"|complete the calculation|(?:starter|supplied|provided|existing) (?:script|code|file)"
            )
            matches = {
                field: re.findall(pattern, text, re.I)
                for field, text in fields.items()
                if re.search(pattern, text, re.I)
            }
            removed[task.id] = {"path": task.starter_path, "mentions": matches}
        chunks[split] = b"".join(updated)
    return chunks, removed


def _rows(tasks):
    return b"".join((json.dumps(asdict(task), ensure_ascii=False) + "\n").encode() for task in tasks)


def _used_scans(added):
    return {case.source_specimen for tasks in added.values() for task in tasks for case in task_animals(task)}


def _source_counts(splits):
    return {
        split: dict(Counter(task.visible_case.source_specimen.partition("-")[0] for task in tasks))
        for split, tasks in splits.items()
    }


def _manifest(added, seed, removed):
    return {
        "seed": seed,
        "targets": _TARGETS,
        "sources": _source_counts(added),
        "scans": sorted(_used_scans(added)),
        REMOVED_STARTERS: removed,
    }


def _read_scan_ledger(path):
    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    by_scan = {entry["specimen"]: entry for entry in entries}
    if len(by_scan) != len(entries):
        raise ValueError(f"{path.name}: ledger repeats a specimen")
    return by_scan


def _verify_prepared_digests(archives, entries):
    for scan, path in archives.items():
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != entries[scan].get("archive_sha256"):
            raise ValueError(f"{scan}: prepared archive digest differs from the placement ledger")


def _attribution(base):
    return (
        (base / _ATTRIBUTION).read_text(encoding="utf-8")
        + """
## Whole-bone micro-CT tasks

- HASI (CC BY 4.0): Downsampled whole knee scans and resampled them along the distal femoral axis.
- Ranzoni: Downsampled whole proximal tibia scans.
- Stephens: Downsampled whole femur scans and excluded the scan holder.

Task cases permute and flip the array axes; refusal cases clip out the growth plate.
"""
    )


def _verify(base, prepared, candidate, base_rows, added, manifest):
    split_paths = {Path(f"{split}.jsonl") for split in added}
    for relative in (file.relative_to(base) for file in base.rglob("*") if file.is_file()):
        copied = candidate / relative
        if relative in split_paths:
            if copied.read_bytes() != base_rows[relative.stem] + _rows(added[relative.stem]):
                raise ValueError(f"Base rows or new task recipes differ in {relative}")
        elif relative == Path(_ATTRIBUTION):
            if copied.read_text(encoding="utf-8") != _attribution(base):
                raise ValueError("Whole-bone attribution differs")
        elif not copied.is_file() or not cmp(base / relative, copied, shallow=False):
            raise ValueError(f"Base artifact differs: {relative}")
    if not cmp(prepared / _PLACEMENTS, candidate / _PLACEMENTS, shallow=False):
        raise ValueError("Whole-bone placement ledger changed in the candidate")
    library = candidate / LIBRARY_DIR
    archives = library / WHOLE_BONE_DIRECTORY
    expected_assets = {archives / f"{scan}.npz" for scan in manifest["scans"]}
    if set(archives.iterdir()) != expected_assets:
        raise ValueError("New whole-bone archives do not match the task recipes")
    specimens = load_bone_specimens(library)
    for archive in expected_assets:
        if not cmp(prepared / archive.name, archive, shallow=False):
            raise ValueError(f"Prepared archive differs in candidate: {archive.name}")
        specimen = specimens[archive.stem]
        read_whole_bone(library, WholeBoneCase(0, specimen.scan_id, specimen.animal_id), VOLUMES)
    if json.loads((candidate / METADATA).read_text(encoding="utf-8")) != manifest:
        raise ValueError("Whole-bone release manifest does not match its generated tasks")
    splits = _load_splits(candidate)
    return verify_overlap(splits["train"], splits["eval"], library=library)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "verify"))
    parser.add_argument("base", type=Path)
    parser.add_argument("prepared", type=Path, help="Accepted whole-bone NPZs")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    base, prepared, candidate = (path.resolve() for path in (args.base, args.prepared, args.candidate))
    if any(
        candidate.is_relative_to(path) or path.is_relative_to(candidate)
        for path in (base, prepared, Path(__file__).resolve().parents[3])
    ):
        parser.error("Candidate must be outside the checkout, frozen release and prepared scans")
    entries = _read_scan_ledger(prepared / _PLACEMENTS)
    accepted = {scan for scan, entry in entries.items() if "excluded" not in entry}
    archives = {path.stem: path for path in prepared.glob("*.npz")}
    if accepted != archives.keys():
        parser.error("Prepared archives do not match the placement ledger")
    if not archives:
        parser.error("No prepared whole-bone NPZs")
    if (base / METADATA).exists():
        parser.error("Use the frozen release before whole-bone tasks were added")
    _verify_prepared_digests(archives, entries)
    base_tasks = _load_splits(base)
    clippable = {scan for scan, entry in entries.items() if entry.get("supports_truncation") is True}
    base_rows, removed = _base_rows(base, base_tasks)
    added = build_whole_bone_tasks(base_tasks, base / LIBRARY_DIR, archives, args.seed, clippable=clippable)
    if not all(added.values()):
        parser.error("Each split needs a trio of prepared scans from distinct assigned animals")
    manifest = _manifest(added, args.seed, removed)
    if args.action == "build":
        if candidate.exists():
            parser.error("Candidate path already exists")

        def prepare(staged):
            (staged / _ATTRIBUTION).write_text(_attribution(base), encoding="utf-8")
            for split, tasks in added.items():
                (staged / f"{split}.jsonl").write_bytes(base_rows[split] + _rows(tasks))
            shutil.copyfile(prepared / _PLACEMENTS, staged / _PLACEMENTS)
            assets = staged / LIBRARY_DIR / WHOLE_BONE_DIRECTORY
            assets.mkdir()
            for scan in manifest["scans"]:
                shutil.copyfile(archives[scan], assets / f"{scan}.npz")
            (staged / METADATA).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            return _verify(base, prepared, staged, base_rows, added, manifest)

        overlap = stage_release(base, candidate, prepare)
    else:
        overlap = _verify(base, prepared, candidate, base_rows, added, manifest)
    print(json.dumps({**manifest, "overlap": overlap}, indent=2))


if __name__ == "__main__":
    main()
