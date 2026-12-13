#!/usr/bin/env python
"""Keep candidate recipes balanced and separate from their evaluation inputs."""

import json
import os
import sys
from collections import Counter
from dataclasses import asdict, replace

import numpy as np
import pytest

from scripts.environments.morphometry import bone_release
from scripts.environments.morphometry.bone_release import build_bone_splits
from scripts.environments.morphometry.bone_release import main as build_bone_release
from scripts.environments.morphometry.bone_specimens import (
    BONE_MANIFEST,
    BONE_SPLIT_SETTINGS,
    BoneSpecimen,
    parse_source_policies,
    parse_volume_record,
)
from scripts.environments.morphometry.candidate_release import build_candidates, build_flexible_task
from scripts.environments.morphometry.case_dispatch import read_case_inputs
from scripts.environments.morphometry.case_input import CohortCase, CohortMember
from scripts.environments.morphometry.overlap import resolve_source_balance_drops, verify_overlap
from scripts.environments.morphometry.protocol import TRABECULAR
from scripts.environments.morphometry.tasks import BoneCase, load_tasks, task_animals
from scripts.environments.morphometry.volumes import LIBRARY_DIR
from scripts.environments.workspace_layout import render_protocol


def test_v6_source_groups_and_training_mix():
    train, evaluation = (list(build_candidates(split, 0)) for split in ("train", "eval"))
    assert 1500 <= len(train) <= 2000
    assert len(evaluation) == 150
    assert max(Counter(task.split_family for task in train).values()) <= 0.15 * len(train)
    assert not any(task.family == "report" for task in train)
    assert not {task.protocol for task in train} & {task.protocol for task in evaluation}
    assert {
        case.source_specimen for task in evaluation for case in (task.visible_case, *task.hidden_cases)
    }.isdisjoint(case.source_specimen for task in train for case in (task.visible_case, *task.hidden_cases))
    assert all(task.report_files == (task.report_file,) for task in train if task.family == "fix")
    assert any(getattr(task.visible_case, "domain", "") == "clinical" for task in evaluation)
    assert all(getattr(task.visible_case, "domain", "") != "clinical" for task in train)
    verify_overlap(train, evaluation)


def test_flexible_layout_is_deterministic_and_holds_out_new_paths():
    train, evaluation = (
        [build_flexible_task(task, 0, split) for task in build_candidates(split, 0)] for split in ("train", "eval")
    )
    verify_overlap(
        [replace(task, prompt=task.prompt.partition("\n\n")[0]) for task in train],
        [replace(task, prompt=task.prompt.partition("\n\n")[0]) for task in evaluation],
    )
    assert {task.protocol_path for task in train}.isdisjoint(task.protocol_path for task in evaluation)
    assert len({task.protocol_path for task in train}) == 6
    assert len({task.protocol_path for task in evaluation}) == 3
    assert all(task.starter_path is None for task in train + evaluation if task.family == "refuse")
    train_paths, eval_paths = (
        {name.rsplit("/", 1)[-1] for task in tasks for name in task.layout.inputs.values()}
        for tasks in (train, evaluation)
    )
    assert train_paths.isdisjoint(eval_paths)

    original = next(build_candidates("train", 0))
    first = train[0]
    assert first == build_flexible_task(original, 0, "train")
    assert (first.visible_case, first.hidden_cases, first.metrics, first.bug_ids) == (
        original.visible_case,
        original.hidden_cases,
        original.metrics,
        original.bug_ids,
    )
    assert first.workspace_files[first.protocol_path] == render_protocol(
        original.workspace_files["PROTOCOL.txt"], first.layout.inputs, first.layout.protocol_style
    )


def test_load_tasks_rejects_mismatched_layout_inputs(tmp_path):
    task = build_flexible_task(next(build_candidates("train", 0)), 0, "train")
    row = json.loads(json.dumps(asdict(task)))
    first_key = next(iter(row["layout"]["inputs"]))
    del row["layout"]["inputs"][first_key]
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="layout inputs"):
        list(load_tasks(path))


@pytest.mark.parametrize("holdout", ["stephens", "ranzoni"])
def test_bone_splits_use_the_frozen_whole_dataset_holdout(tmp_path, holdout):
    records = [
        BoneSpecimen(
            f"{source}-{i}",
            f"{source}:{i}",
            source,
            "mouse",
            "leg",
            None,
            None,
            None,
            "Study author",
            "Study title",
            "CC0-1.0",
            f"10.0000/{source}",
        )
        for source in ("hasi", "zenzes", "ranzoni", "stephens")
        for i in range(4)
    ]
    (tmp_path / BONE_MANIFEST).write_text(
        "".join(json.dumps(asdict(record)) + "\n" for record in records), encoding="utf-8"
    )
    (tmp_path / BONE_SPLIT_SETTINGS).write_text(
        json.dumps({"holdout_source": holdout, "train_source_cap": 0.35}), encoding="utf-8"
    )
    splits = build_bone_splits(tmp_path, seed=0)
    train, evaluation = (
        {member.animal_id for task in splits[name] for member in task_animals(task)} for name in ("train", "eval")
    )
    assert not train & evaluation
    assert {record.animal_id for record in records if record.source == holdout} <= evaluation
    other = "ranzoni" if holdout == "stephens" else "stephens"
    assert {record.animal_id for record in records if record.source == other} <= train
    source_counts = Counter(
        task.source_specimen.split("-", 1)[0] for task in splits["train"] if any(task_animals(task))
    )
    assert max(source_counts.values()) / sum(source_counts.values()) <= 0.35
    verify_overlap(splits["train"], splits["eval"], library=tmp_path)


def test_both_splits_can_build_cohorts_without_exposing_specimen_ids(tmp_path):
    groups = {"ranzoni": ("oim", "wild-type"), "stephens": ("OVX", "sham"), "hasi": (None,), "zenzes": (None,)}
    rng = np.random.default_rng(5)
    records = []
    for source, arms in groups.items():
        for arm, group in enumerate(arms):
            for i in range(4):
                name = f"{arm}-{i}"
                record = BoneSpecimen(
                    f"{source}-{name}",
                    f"{source}:{name}",
                    source,
                    "mouse",
                    "leg",
                    None,
                    group,
                    None,
                    "Study author",
                    "Study title",
                    "CC0-1.0",
                    f"10.0000/{source}/{name}",
                )
                records.append(record)
                if group is not None:
                    data = rng.normal(67 + 21 * arm + 9 * i, 22, (56, 56, 56)).clip(0, 255).astype(np.uint8)
                    path = tmp_path / f"{record.scan_id}-0.npz"
                    np.savez(path, grey=data, affine=[1, 90])
                    for index in range(1, 4):
                        os.link(path, tmp_path / f"{record.scan_id}-{index}.npz")
    (tmp_path / BONE_MANIFEST).write_text(
        "".join(json.dumps(asdict(record)) + "\n" for record in records), encoding="utf-8"
    )
    (tmp_path / BONE_SPLIT_SETTINGS).write_text(json.dumps({"holdout_source": "stephens"}), encoding="utf-8")
    splits = build_bone_splits(tmp_path, seed=0)
    verify_overlap(splits["train"], splits["eval"], library=tmp_path)
    for split, tasks in splits.items():
        cohorts = [task for task in tasks if isinstance(task.visible_case, CohortCase)]
        assert cohorts
        for task in cohorts:
            assert bool(task.bug_ids) == (split == "train")
            for case in (task.visible_case, *task.hidden_cases):
                files = read_case_inputs(tmp_path, case, task.metrics, task.protocol)
                workspace = [text.encode() for text in (*task.workspace_files.values(), *files.text.values())]
                workspace.extend(files.binary.values())
                forbidden = [
                    b"animal_id",
                    b"scan_id",
                    *(record.scan_id.encode() for record in records),
                    *(record.animal_id.encode() for record in records),
                    *(record.doi.encode() for record in records),
                ]
                assert not any(fragment in body for fragment in forbidden for body in workspace)


def test_source_mix_respects_pair_species_and_sphere_policies(tmp_path):
    sources = ("hasi", "zenzes", "ranzoni", "stephens", "lee", "otter", "doube", "zack", "engel")
    records = [
        parse_volume_record(
            {
                "source": source,
                "id": str(i),
                "animal_id": f"{source}:{i // 2 if source == 'lee' else i}",
                "species": f"Fixture species {i // 2}" if source == "doube" else "mouse",
                "anatomy": "calvaria" if source == "engel" else "trabecular crop",
                "source_creator": "Study author",
                "source_title": "Study title",
                "license": "CC0 1.0" if source == "lee" else "CC0",
                "doi": f"10.0000/{source}/{i}",
                "spacing_zyx_mm": [0.05 if i % 2 == 0 else 0.051, 0.01, 0.01] if source == "zack" else [0.01] * 3,
                "mask_method": "Source reference TIFF labels" if source in {"lee", "otter"} else None,
            }
        )
        for source in sources
        for i in range(8)
    ]
    specimens = {record.scan_id: record for record in records}
    (tmp_path / BONE_MANIFEST).write_text(
        "".join(json.dumps(asdict(record)) + "\n" for record in records), encoding="utf-8"
    )
    (tmp_path / BONE_SPLIT_SETTINGS).write_text(
        json.dumps({"holdout_source": "stephens", "train_source_cap": 0.4}), encoding="utf-8"
    )
    splits = build_bone_splits(tmp_path, seed=0)
    verify_overlap(splits["train"], splits["eval"], library=tmp_path)
    species = {}
    lee_pairs = {}
    sphere_sources = set()
    for split, tasks in splits.items():
        species[split] = set()
        lee_pairs[split] = set()
        for task in tasks:
            cases = [specimens[case.source_specimen] for case in task_animals(task)]
            species[split].update(record.species for record in cases if record.source == "doube")
            lee_pairs[split].update(record.animal_id for record in cases if record.source == "lee")
            if set(TRABECULAR) & set(task.metrics) and cases:
                sphere_sources.add(cases[0].source)
            if any(
                record.source == "engel" or record.source == "zack" and record.voxel_size_um > 50 for record in cases
            ):
                assert set(TRABECULAR).isdisjoint(task.metrics), task.id
    assert species["train"] and species["eval"] and species["train"].isdisjoint(species["eval"])
    assert lee_pairs["train"] and lee_pairs["eval"] and lee_pairs["train"].isdisjoint(lee_pairs["eval"])
    assert {"lee", "otter"} <= sphere_sources
    assert {record.attribution.licence_url for record in records if record.source == "lee"} == {
        "https://creativecommons.org/publicdomain/zero/1.0/"
    }
    assert {record.mask_method for record in records if record.source in {"lee", "otter"}} == {
        "Source reference TIFF labels"
    }
    train_counts = Counter(
        specimens[task.source_specimen].source for task in splits["train"] if any(task_animals(task))
    )
    assert train_counts.keys() == set(sources) - {"stephens"}
    assert max(train_counts.values()) / sum(train_counts.values()) <= 0.4

    training_scan = next(
        record for record in records if record.source == "doube" and record.species in species["train"]
    )
    leak = replace(training_scan, scan_id="doube-held-out", animal_id="doube:held-out")
    broken = tmp_path / "species-leak"
    broken.mkdir()
    (broken / BONE_MANIFEST).write_text(
        "".join(json.dumps(asdict(record)) + "\n" for record in (*records, leak)),
        encoding="utf-8",
    )
    (broken / BONE_SPLIT_SETTINGS).write_text(
        (tmp_path / BONE_SPLIT_SETTINGS).read_text(encoding="utf-8"), encoding="utf-8"
    )
    evaluation = splits["eval"].copy()
    index = next(i for i, task in enumerate(evaluation) if task.hidden_cases)
    task = evaluation[index]
    hidden = replace(task.hidden_cases[0], source_specimen=leak.scan_id, animal_id=leak.animal_id)
    evaluation[index] = replace(task, hidden_cases=(hidden, *task.hidden_cases[1:]))
    with pytest.raises(ValueError, match="Shared held-out species"):
        verify_overlap(splits["train"], evaluation, library=broken)


@pytest.mark.parametrize(
    "policy", ["species", {"split": "species"}, {"sphere_max_voxel_um": True}, {"sphere_max_voxel_um": "50"}]
)
def test_invalid_source_policy_names_its_dataset(policy):
    with pytest.raises(ValueError, match="cry"):
        parse_source_policies({"cry": policy})


def test_bone_builder_rejects_an_unconfigured_frozen_source(tmp_path):
    record = BoneSpecimen(
        "cry-1",
        "cry:1",
        "cry",
        "mouse",
        "mandible",
        None,
        None,
        None,
        "Study author",
        "Study title",
        "CC0-1.0",
        "10.0000/cry",
    )
    with pytest.raises(ValueError, match="Invalid bone specimen: 'cry-1'"):
        replace(record, voxel_size_um=True)
    (tmp_path / BONE_MANIFEST).write_text(json.dumps(asdict(record)) + "\n", encoding="utf-8")
    (tmp_path / BONE_SPLIT_SETTINGS).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Unconfigured bone sources: cry"):
        build_bone_splits(tmp_path, seed=0)


def test_bone_builder_rejects_unconfigured_converted_source(tmp_path, monkeypatch, capsys):
    volumes, base, output = (tmp_path / name for name in ("volumes", "base", "output"))
    volumes.mkdir()
    (base / LIBRARY_DIR).mkdir(parents=True)
    (base / LIBRARY_DIR / "manifest.jsonl").write_text("", encoding="utf-8")
    (volumes / "manifest.jsonl").write_text('{"source": "unknown", "real_intensity": true}\n', encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv", ["bone_release", str(output), "--volumes", str(volumes), "--source-release", str(base)]
    )

    def fail_if_copied(*args):
        pytest.fail("unconfigured source reached _copy_library")

    monkeypatch.setattr(bone_release, "_copy_library", fail_if_copied)
    with pytest.raises(SystemExit, match="2"):
        build_bone_release()
    assert "Unconfigured bone sources: unknown" in capsys.readouterr().err
    assert not output.exists()


def test_bone_builder_excludes_repeated_sources_from_the_entire_release(tmp_path, monkeypatch):
    volumes, base, output = (tmp_path / name for name in ("volumes", "base", "output"))
    volumes.mkdir()
    base_crops = base / LIBRARY_DIR
    base_crops.mkdir(parents=True)
    (base_crops / "manifest.jsonl").write_text('{"file": "cry-0-0.npz"}\n', encoding="utf-8")
    (base_crops / "cry-0-0.npz").touch()
    included = ("hasi", "zenzes", "lee", "stephens")
    excluded = ("cry", "per2")
    mask = np.indices((16, 16, 16))[0] < 8
    np.savez(volumes / "fixture.npz", mask=mask, intensity=mask.astype(np.uint8) * 200)
    rows = [
        {
            "source": source,
            "id": str(i),
            "animal_id": f"{source}:{i}",
            "anatomy": "knee",
            "species": "mouse",
            "source_creator": "Study author",
            "source_title": f"{source} study",
            "license": "CC0",
            "doi": f"10.0000/{source}",
            "real_intensity": True,
            "npz": "fixture.npz",
            "shape": [16] * 3,
            "spacing_zyx_mm": [0.01] * 3,
        }
        for source in (*included, *excluded)
        for i in range(3)
    ]
    (volumes / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bone_release",
            str(output),
            "--volumes",
            str(volumes),
            "--source-release",
            str(base),
            "--exclude-source",
            "cry",
            "--exclude-source",
            "per2",
        ],
    )

    build_bone_release()

    library = output / LIBRARY_DIR
    assert {path.name.split("-")[0] for path in library.glob("*.npz")} == set(included)
    for path in (output / "ATTRIBUTION.md", library / BONE_MANIFEST, library / "manifest.jsonl"):
        assert all(source not in path.read_text(encoding="utf-8") for source in excluded)
    case_sources = set()
    for split in ("train", "eval"):
        for task in load_tasks(output / f"{split}.jsonl"):
            case_sources.update(case.source_specimen.split("-")[0] for case in task_animals(task))
    assert case_sources == set(included)


def test_source_balance_drops_only_the_lowest_priority_surplus(tmp_path):
    base = next(build_candidates("train", 0))
    train, specimens = [], []
    for source, count in (("ranzoni", 10), ("hasi", 6), ("zenzes", 4)):
        for i in range(count):
            scan = f"{source}-{i}"
            animal = f"{source}:{i}"
            specimens.append(
                BoneSpecimen(
                    scan,
                    animal,
                    source,
                    "mouse",
                    "bone",
                    None,
                    None,
                    None,
                    "Study author",
                    "Study title",
                    "CC0-1.0",
                    f"10.0000/{source}/{i}",
                )
            )
            case = BoneCase(**{**asdict(base.visible_case), "source_specimen": scan, "animal_id": animal})
            if source == "ranzoni" and i == 9:
                case = CohortCase(
                    case.seed, tuple(CohortMember(f"{source}-{j}", f"{source}:{j}", 0) for j in range(9, 5, -1))
                )
            train.append(
                replace(
                    base,
                    id=f"analysis-v7-train-{len(train) + 1:04d}",
                    source_specimen=scan,
                    visible_case=case,
                    hidden_cases=(),
                )
            )
    (tmp_path / BONE_MANIFEST).write_text(
        "".join(json.dumps(asdict(record)) + "\n" for record in specimens), encoding="utf-8"
    )
    (tmp_path / BONE_SPLIT_SETTINGS).write_text("{}", encoding="utf-8")
    drops = resolve_source_balance_drops(reversed(train), tmp_path)
    assert drops == {task.id: "ranzoni" for task in train[5:9]}
    kept = [task for task in train if task.id not in drops]
    assert len(kept) == 16
    assert not resolve_source_balance_drops(kept, tmp_path)
    members = train[9].visible_case.members
    cohort_heavy = [
        replace(
            task, visible_case=CohortCase(task.visible_case.seed, members), source_specimen=members[0].source_specimen
        )
        if i < 6
        else task
        for i, task in enumerate(train)
    ]
    with pytest.raises(ValueError, match="ranzoni.*approve more drafts from other sources"):
        resolve_source_balance_drops(cohort_heavy, tmp_path)
    (tmp_path / BONE_SPLIT_SETTINGS).write_text('{"train_source_cap": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="Train bone source cap"):
        resolve_source_balance_drops(train, tmp_path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
