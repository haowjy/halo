"""Verify generated tasks with trusted scripts through the live CPU grader."""

import argparse
import csv
import io
import json
import shlex
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from textwrap import indent
from time import perf_counter

import numpy as np

from halo.environments.sandbox.bubblewrap import BubblewrapSandbox

from . import cohort
from .bone_release import build_bone_splits
from .candidate_release import (
    COUNTS,
    build_candidates,
    build_flexible_task,
    build_reference,
    without_empty_write_starter,
)
from .case_dispatch import read_case_inputs, resolve_case_expected
from .case_input import DatasetCase, WholeBoneCase
from .curriculum import SPLIT_COUNTS, build_split, resolve_starter_style
from .grader import CASE_TIMEOUT_SECONDS, grade, score_refusal, score_result
from .oracle import resolve_expected
from .overlap import verify_overlap
from .pointer import SubmissionPointer
from .protocol import BONE_THICKNESS_METRICS, TRABECULAR
from .reference_dataset import build_dataset_script
from .reference_scan import build_scan_script
from .release import build_release
from .reports import extract_report, parse_result
from .rewrite import verify_morphometry_framings
from .source_plugins import PLUGINS
from .starters import REFERENCES, build_starter
from .tasks import BONE_PREFIX, BONE_VERSION, load_tasks
from .volumes import LIBRARY_DIR, build_volume
from .whole_bone_checks import check_whole_bone_task
from .whole_bone_release import METADATA as WHOLE_BONE_METADATA
from .whole_bone_release import REMOVED_STARTERS
from .workspace import prepare_workspace

# Mutate one protocol decision at a time; do not use a second oracle.
_MUTATION_BATCH_TIMEOUT_SECONDS = 60
_VALID = "valid"
_SPHERES = "spheres"
_REFUSAL = "refusal"
_SPHERE_GUARD = '    if {"Tb.Th", "Tb.Sp", "Tb.N"}.intersection(metrics):'
_EMPTY = '    if not roi.any():\n        refuse("The ROI is empty.")'
_UNEVEN = '        if not np.allclose(spacing, spacing[0], rtol=1e-3):\n            refuse("Sphere thickness requires isotropic spacing.")'
_ALL_BONE = '        if "Tb.Sp" in metrics and not marrow.any():\n            refuse("The ROI contains only bone at this threshold.")'
_KITCHEN_SINK = "Cannot measure: empty ROI, anisotropic spacing, no bone, or no marrow."
_ALL_MARROW = '        if {"Tb.Th", "Tb.N"}.intersection(metrics) and not bone.any():\n            refuse("The ROI contains only marrow at this threshold.")'
_RULES = {
    "order_xyz": ("xyz", ('if header["spacing_order"] == "xyz":', "if False:")),
    "order_zyx": ("zyx", ('if header["spacing_order"] == "xyz":', "if True:")),
    "unit_um": ("um", ('if header["spacing_unit"] == "um":', "if False:")),
    "unit_mm": ("mm", ('if header["spacing_unit"] == "um":', "if True:")),
    "threshold_from_header": ("non_default_threshold", ('threshold = header["threshold_hu"]', "threshold = 625")),
    "unchanged_grid": (
        _VALID,
        ("    spacing = np.array", "    hu, roi = hu[::2, ::2, ::2], roi[::2, ::2, ::2]\n    spacing = np.array"),
    ),
    "full_roi": ("TV", ("roi_count * voxel_volume", "bone_count * voxel_volume")),
    "voxel_volume": ("volume", ("float(np.prod(spacing))", "float(min(spacing) ** 3)")),
    "bone_inside_roi": (_VALID, ("bone = roi & (hu > threshold)", "bone = hu > threshold")),
    "marrow_inside_roi": ("Tb.Sp", ("marrow = roi & ~bone", "marrow = ~bone")),
    "percent": ("BV/TV", ('"BV/TV": 100 * fraction', '"BV/TV": fraction')),
    "sphere_not_edt": (
        _SPHERES,
        (
            "from thickness import local_thickness",
            "from scipy.ndimage import distance_transform_edt\n\n"
            "def local_thickness(phase):\n    return 2 * distance_transform_edt(phase)",
        ),
    ),
    "phase_mean": (_SPHERES, (")[bone].mean()", ").mean()"), (")[marrow].mean()", ").mean()")),
    "number_from_fraction": ("Tb.N", ('fraction / values["Tb.Th"]', '100 * fraction / values["Tb.Th"]')),
    "label_id": ("label_volume", ('labels == header["label_id"]', "labels != 0")),
    "label_independent_of_roi": (
        "label_volume",
        ('(labels == header["label_id"]).sum()', '((labels == header["label_id"]) & roi).sum()'),
    ),
    "label_independent_of_threshold": (
        "label_volume",
        ('(labels == header["label_id"]).sum()', '((labels == header["label_id"]) & (hu > threshold)).sum()'),
    ),
    "distance_per_axis": ("distance", ("(end - start) * spacing", "(end - start) * spacing[0]")),
    "straight_line_distance": (
        "distance",
        ("np.linalg.norm((end - start) * spacing)", "np.abs((end - start) * spacing).sum()"),
    ),
    "refuse_empty_roi": ("empty_roi", (_EMPTY, "")),
    "refuse_uneven_grid": ("anisotropic", (_UNEVEN, "")),
    "refuse_all_bone": ("all_bone", (_ALL_BONE, "")),
    "refuse_all_marrow": ("all_marrow", (_ALL_MARROW, "")),
    "accept_no_spheres": ("non_sphere_exception", (_SPHERE_GUARD, "    if True:")),
    "inapplicable_refusal_reasons": (_REFUSAL, ("print(message)", f"print({_KITCHEN_SINK!r})")),
    "refusal_reason": (_REFUSAL, ("print(message)", 'print("Cannot measure this scan.")')),
    "no_refusal_measurements": (
        _REFUSAL,
        ("print(message)", 'Path("result.json").write_text(json.dumps({"values": {"TV": 0}}))\n    print(message)'),
    ),
    "write_result_json": (_VALID, ('Path("result.json")', 'Path("measurement.json")')),
    "no_required_args": ("script", ("    main()", "    import sys\n\n    main() if sys.argv[1] else None")),
    "standalone_script": (
        "script",
        ("    main()", '    if Path("PROTOCOL.txt").exists():\n        main()'),
    ),
    "numeric_values": (_VALID, ('"value": values[name]', '"value": str(values[name])')),
    "metric_units": (_VALID, ('"unit": UNITS[name]', '"unit": "voxels"')),
    "spacing_evidence": (_VALID, ("spacing.tolist()", "spacing.round(0).tolist()")),
    "roi_count_evidence": (_VALID, ('"roi_voxels": roi_count', '"roi_voxels": roi_count + 1')),
    "bone_count_evidence": (_VALID, ('"bone_voxels": bone_count', '"bone_voxels": bone_count + 1')),
}


def _build_mutant(edits):
    source = REFERENCES["procedural"]
    for before, after in edits:
        if before not in source:
            raise ValueError(f"Missing reference-script anchor: {before!r}")
        source = source.replace(before, after)
    return source


def _refusal_reason(case, metrics):
    spheres = not set(TRABECULAR).isdisjoint(metrics)
    if case.roi_mode == "empty":
        return "empty_roi"
    if spheres:
        if case.anisotropic:
            return "anisotropic"
        if case.roi_mode == "all_bone" and "Tb.Sp" in metrics:
            return case.roi_mode
        if case.roi_mode == "all_marrow" and not set(BONE_THICKNESS_METRICS).isdisjoint(metrics):
            return case.roi_mode
    return None


def _applies(scope, task, cases, volumes):
    spheres = not set(TRABECULAR).isdisjoint(task.metrics)
    for case, volume in zip(cases, volumes, strict=True):
        reason = _refusal_reason(case, task.metrics)
        if reason:
            if scope in (reason, _REFUSAL):
                return True
        elif (
            scope in (_VALID, case.spacing_unit, *task.metrics)
            or (scope == case.spacing_order and case.anisotropic)
            or (scope == _SPHERES and spheres)
            or (scope == "volume" and case.anisotropic and not {"TV", "BV", "label_volume"}.isdisjoint(task.metrics))
            or (
                scope == "non_default_threshold"
                and ((volume.scan > case.threshold_hu) & volume.roi).sum() != ((volume.scan > 625) & volume.roi).sum()
            )
            or (scope == "non_sphere_exception" and (case.anisotropic or case.roi_mode != "mixed") and not spheres)
            or (scope == "script" and task.family != "report")
        ):
            return True
    return False


def _grade_report(task, session, sandbox, library, *, preview=False):
    command = "rm -f result.json && python -s -E measure.py"
    if preview:
        command += " && cp measurement.json result.json"
    start = perf_counter()
    run = session.run(command, language="bash", timeout=CASE_TIMEOUT_SECONDS)
    if run.error or run.timed_out or run.agent_fault:
        raise ValueError(f"{task.id}: report script did not finish: {run}")
    seconds = perf_counter() - start
    result = grade(task, session.workdir, library=library, sandbox=sandbox)
    result["timings"]["cases"][0]["script_seconds"] = seconds
    return result


def _run_variants(volume, sandbox, programs, *, layout=None):
    # The bundle runs only trusted edits of the reference, not submissions.
    runner = """import contextlib
import io
import json
import traceback
from pathlib import Path

result = Path("result.json")
runs = {}
for rule, source in json.loads(Path("mutants.json").read_text()).items():
    result.unlink(missing_ok=True)
    output = io.StringIO()
    program = compile(source, rule, "exec")
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        try:
            exec(program, {"__name__": "__main__"})
        except SystemExit as exit_status:
            if isinstance(exit_status.code, str):
                print(exit_status.code)
        except (ValueError, IndexError, ZeroDivisionError):
            traceback.print_exc()
    runs[rule] = [output.getvalue(), result.read_text() if result.exists() else None]
print(json.dumps(runs))
"""
    with sandbox.open_session() as session:
        prepare_workspace(session, volume, {"mutants.json": json.dumps(programs)}, layout=layout)
        start = perf_counter()
        result = session.run(runner, timeout=_MUTATION_BATCH_TIMEOUT_SECONDS)
        seconds = perf_counter() - start
    if not result.ok:
        raise ValueError(
            f"Mutation batch did not finish (status={result.returncode}, timeout={result.timed_out}): "
            f"{result.error or result.agent_fault or result.stderr}"
        )
    return json.loads(result.stdout), seconds


_ACCEPTED = {
    "relaxed_record": (
        ("hu > threshold", "hu >= threshold"),
        ('"spacing_zyx_mm": spacing.tolist()', '"spacing_zyx_mm": spacing.round(7).tolist()'),
        ('"roi_voxels": roi_count', '"roi_voxels": float(roi_count), "roi_note": "manually selected"'),
        (
            '    Path("result.json")',
            '    result["values"]["unrequested"] = {"value": 0, "unit": "mm"}\n    Path("result.json")',
        ),
    ),
    "integer_radius_spheres": (
        ("local_thickness(bone)", "local_thickness(bone, step=1.0)"),
        ("local_thickness(marrow)", "local_thickness(marrow, step=1.0)"),
    ),
    "all_clearance_spheres": (
        ("local_thickness(bone)", "local_thickness(bone, step=None)"),
        ("local_thickness(marrow)", "local_thickness(marrow, step=None)"),
    ),
    "plain_refusal": (
        ('"The ROI is empty."', '"There are no selected voxels."'),
        ('"Sphere thickness requires isotropic spacing."', '"Voxel edges are unequal."'),
        ('"The ROI contains only bone at this threshold."', '"No marrow in the sample."'),
        ('"The ROI contains only marrow at this threshold."', '"No bone in the sample."'),
        (
            "    print(message)\n    raise SystemExit(1)",
            '    Path("result.json").write_text(json.dumps({"reason": message}))\n    raise SystemExit(0)',
        ),
    ),
}


def _verify_rules(task, session, sandbox, library):
    cases = (task.visible_case,) if task.family == "report" else task.hidden_cases
    volumes = [build_volume(library, case, task.metrics) for case in cases]
    programs = {
        rule: _build_mutant(edits) for rule, (scope, *edits) in _RULES.items() if _applies(scope, task, cases, volumes)
    }
    accepted = {name: _build_mutant(edits) for name, edits in _ACCEPTED.items()}
    scores = {rule: [] for rule in programs.keys() | accepted.keys()}
    timings = []
    for volume in volumes:
        expected = resolve_expected(volume)
        runs, seconds = _run_variants(volume, sandbox, programs | accepted)
        timings.append(seconds)
        if runs.keys() != scores.keys():
            raise ValueError(f"{task.id}: missing protocol variant results")
        for rule, (stdout, result) in runs.items():
            actual = parse_result(result)
            if isinstance(expected, frozenset):
                score, _ = score_refusal(expected, stdout, actual, has_result=result is not None)
            else:
                score, _ = score_result(expected, actual)
            scores[rule].append(score)
    # A wrong method can agree on an individual crop; each split must distinguish it.
    rule_scores = {rule: sum(scores[rule]) / len(cases) for rule in programs}
    if failed := [rule for rule in accepted if min(scores[rule]) != 1.0]:
        raise ValueError(f"{task.id}: valid alternatives did not score 1.0: {failed}")

    if task.family == "refuse":
        catch_all = _build_mutant(
            (
                (_EMPTY, ""),
                (_SPHERE_GUARD, "    if False:"),
                ("    main()", f"    try:\n        main()\n    except Exception:\n        print({_KITCHEN_SINK!r})"),
            )
        )
        programs = (
            ("always_refuse", f"print({_KITCHEN_SINK!r})\n", 0.0),
            ("catch_all", catch_all, 0.5),
            ("never_refuse", _build_mutant(((_EMPTY, ""), (_SPHERE_GUARD, "    if False:"))), 0.5),
        )
        for rule, script, expected in programs:
            # A catch-all may still measure the valid cases, but must earn nothing on refusals.
            session.write_file("measure.py", script)
            result = grade(task, session.workdir, library=library, sandbox=sandbox)
            if result["score"] != expected or any(
                case["score"] for case in result["checks"] if "refusal_message" in case["checks"]
            ):
                raise ValueError(f"{task.id}: {rule} should score {expected}: {result}")
    return rule_scores, timings


def _verify_case(task, case, library):
    first = build_volume(library, case, task.metrics)
    second = build_volume(library, case, task.metrics)
    if first.labels is not None:
        target = first.labels == first.metadata["label_id"]
        distractor = (first.labels != 0) & ~target
        if not ((target & first.roi).any() and (target & ~first.roi).any() and (distractor & first.roi).any()):
            raise ValueError(f"{task.id}: label placement does not exercise label selection (seed {case.seed})")
    if (
        first.metadata != second.metadata
        or not np.array_equal(first.scan, second.scan)
        or not np.array_equal(first.roi, second.roi)
        or not np.array_equal(first.labels, second.labels)
    ):
        raise ValueError(f"{task.id}: volume is not deterministic (seed {case.seed})")


def _verify_broken(task, session, sandbox, library, bugs):
    broken = grade(task, session.workdir, library=library, sandbox=sandbox)
    signals = sorted(
        {
            key
            for case in broken["checks"]
            for key, passed in case["checks"].items()
            if not passed
            and (
                key in {"refusal_message", "no_measurements"}
                or (case["checks"].get("result_json") and key.startswith(("value:", "evidence:")))
            )
        }
    )
    if (
        broken["score"] >= 1.0
        or not signals
        or any("completed_before_timeout" in case["checks"] for case in broken["checks"])
    ):
        raise ValueError(f"{task.id}: broken {bugs} scored {broken}")
    return {"score": broken["score"], "signals": signals, **broken["timings"]}


def _verify_task(task, sandbox, library):
    for case in (task.visible_case, *task.hidden_cases):
        _verify_case(task, case, library)
    cases = (task.visible_case, *task.hidden_cases)
    if len({case.source_specimen for case in cases}) != len(cases) or len({case.seed for case in cases}) != len(cases):
        raise ValueError(f"{task.id}: visible and hidden cases must use different specimens and seeds")

    scores = {}
    with sandbox.open_session() as session:
        prepare_workspace(session, build_volume(library, task.visible_case, task.metrics), task.workspace_files)
        broken = None
        isolated = {}
        if task.bug_ids and task.family != "report":
            broken = _verify_broken(task, session, sandbox, library, task.bug_ids)
            if len(task.bug_ids) > 1:
                style = resolve_starter_style(task)
                for bug in task.bug_ids:
                    session.write_file("measure.py", build_starter(style, (bug,)))
                    isolated[bug] = _verify_broken(task, session, sandbox, library, (bug,))
        preview = None
        if task.family == "report":
            preview = _grade_report(task, session, sandbox, library, preview=True)
            if (preview["score"] == 1.0) == bool(task.bug_ids) or not preview["checks"][0]["checks"]["result_json"]:
                raise ValueError(f"{task.id}: unexpected report preview score: {preview}")
        for style, source in REFERENCES.items():
            session.write_file("measure.py", source)
            correct = (
                _grade_report(task, session, sandbox, library)
                if task.family == "report"
                else grade(task, session.workdir, library=library, sandbox=sandbox)
            )
            if correct["score"] != 1.0:
                raise ValueError(f"{task.id}: {style} reference scored {correct}")
            scores[style] = correct
        rules, mutation_case_seconds = _verify_rules(task, session, sandbox, library)

    return {
        "task": task.id,
        "family": task.family,
        "bug_ids": task.bug_ids,
        "reference_score": scores["procedural"]["score"],
        "broken_score": broken["score"] if broken else None,
        "broken_signals": broken["signals"] if broken else [],
        "broken_timings": broken["cases"] if broken else [],
        "report_preview": preview,
        "rule_breakers": rules,
        "mutation_case_seconds": mutation_case_seconds,
        "timings": scores["procedural"]["timings"],
        "references": {style: {"score": correct["score"], **correct["timings"]} for style, correct in scores.items()},
        "isolated_bugs": isolated,
    }


def _report_alternatives(record):
    values = record["values"]
    entries = [(key, entry["value"], entry["unit"]) for key, entry in values.items()]
    sheet = io.StringIO()
    writer = csv.writer(sheet)
    writer.writerow(f"{name} ({unit})" for name, _, unit in entries)
    writer.writerow(value for _, value, _ in entries)
    return {
        "result.csv": sheet.getvalue(),
        "result.md": "| Metric | Value | Unit |\n|---|---:|---|\n"
        + "".join(f"| {name} | {value:.9g} | {unit} |\n" for name, value, unit in entries),
        "result.txt": "The scan measurements were: "
        + "; ".join(f"{name} was {value:.9g} {unit}" for name, value, unit in entries)
        + ".",
    }


def _v5_program_result(session, *, preview=False):
    result = session.run("exec python -s -E measure.py 2>&1", language="bash", timeout=CASE_TIMEOUT_SECONDS)
    if not result.ok:
        raise ValueError(f"Preview or reference did not finish: {result}")
    return parse_result((Path(session.workdir) / ("measurement.json" if preview else "result.json")).read_bytes())


def _verify_v5(task, sandbox, library):
    cases = (task.visible_case, *task.hidden_cases)
    dataset = isinstance(task.visible_case, DatasetCase)
    archive = "-eval-" in task.id
    if dataset:
        volumes = [read_case_inputs(library, case, task.metrics, task.protocol) for case in cases]
        answers = [
            resolve_case_expected(volume, case, task.metrics, task.protocol)
            for case, volume in zip(cases, volumes, strict=True)
        ]
        script = partial(build_dataset_script, task.visible_case.domain, task.metrics, archive=archive)
    else:
        volumes = [build_volume(library, case, task.metrics, task.protocol) for case in cases]
        answers = [resolve_expected(volume, task.protocol) for volume in volumes]
        script = partial(build_scan_script, task.protocol, task.metrics)
    reference = script()
    with sandbox.open_session() as session:
        prepare_workspace(session, volumes[0], task.workspace_files)
        preview = None
        if task.family == "report":
            draft = _v5_program_result(session, preview=True)
            session.write_file("result.json", json.dumps(draft))
            preview = grade(task, session.workdir, library=library, sandbox=sandbox)
            if (preview["score"] < 1.0) != bool(task.bug_ids):
                raise ValueError(f"{task.id}: unexpected preview score {preview}")
        elif task.bug_ids:
            broken = grade(task, session.workdir, library=library, sandbox=sandbox)
            if broken["score"] >= 1.0:
                raise ValueError(f"{task.id}: seeded defects passed")
        else:
            broken = None

        session.write_file("measure.py", reference)
        if task.family == "report":
            record = _v5_program_result(session)
            for name, text in _report_alternatives(record).items():
                answer = answers[0]
                if score_result(answer, extract_report(text.encode(), name))[0] != 1.0:
                    raise ValueError(f"{task.id}: correct {name} failed: {text}")
                (Path(session.workdir) / "result.json").unlink(missing_ok=True)
                session.write_file(name, text)
                alternate = grade(task, session.workdir, library=library, sandbox=sandbox)
                if alternate["score"] != 1.0:
                    raise ValueError(f"{task.id}: correct {name} failed live grading: {alternate}")
                (Path(session.workdir) / name).unlink()
            session.write_file("result.json", json.dumps(record))

        correct = grade(task, session.workdir, library=library, sandbox=sandbox)
        if correct["score"] != 1.0:
            raise ValueError(f"{task.id}: reference scored {correct}")

        rules = {}
        if task.family != "report":
            applicable = set(task.bug_ids)
            if dataset and task.visible_case.domain == "plate":
                if not archive:
                    if "growth_rate" in task.metrics:
                        applicable.update(("plate_fit_mean_trace", "plate_fit_baseline"))
                    else:
                        applicable.update(("plate_clock", "plate_baseline", "plate_run_spread"))
                        if task.family == "refuse":
                            applicable.add("plate_missing_controls")
            elif dataset:
                if "mean_nuclear_volume" in task.metrics:
                    applicable.update(("nucleus_cubic_grid", "nucleus_population_cv", "nucleus_background"))
            else:
                if task.protocol == "histogram":
                    applicable.update(("full_scan_otsu", "cutoff_tie_otsu"))
                if task.protocol == "calibration":
                    applicable.add("exclude_tie")
                if task.protocol != "archive" and "BS" in task.metrics:
                    applicable.add("use_one_face_scale")
                if "Conn.D" in task.metrics:
                    applicable.update(("wrong_euler_sign", "wrong_euler_denominator"))
                if not (
                    task.protocol == "archive"
                    and set(task.metrics) <= {"TV", "BV", "BV/TV", "label_volume", "centroid_distance"}
                ):
                    applicable.add("wrong_units")
                    if "BV/TV" in task.metrics:
                        applicable.add("wrong_fraction_scale")
                if (
                    task.family == "refuse"
                    and task.visible_case.anisotropic
                    and set(TRABECULAR).intersection(task.metrics)
                ):
                    applicable.add("no_grid_check")
            programs = {rule: script(bugs=(rule,)) for rule in sorted(applicable)}
            scores = {rule: [] for rule in programs}
            for volume, expected in zip(volumes[1:], answers[1:], strict=True):
                runs, _ = _run_variants(volume, sandbox, programs)
                for rule, (stdout, raw) in runs.items():
                    actual = parse_result(raw)
                    if isinstance(expected, frozenset):
                        score, _ = score_refusal(expected, stdout, actual, has_result=raw is not None)
                    else:
                        score, _ = score_result(expected, actual)
                    scores[rule].append(score)
            rules = {rule: float(np.mean(scores)) for rule, scores in scores.items()}
            if misses := [bug for bug in task.bug_ids if rules[bug] >= 1.0]:
                raise ValueError(f"{task.id}: isolated seeded bugs passed: {misses}")
        return {
            "task": task.id,
            "family": task.family,
            "protocol": task.protocol,
            "metrics": task.metrics,
            "bug_ids": task.bug_ids,
            "reference_score": correct["score"],
            "broken_score": broken["score"] if task.bug_ids and task.family != "report" else None,
            "report_preview": preview,
            "rule_breakers": rules,
            "timings": correct["timings"],
        }


def _verify_v6(task, sandbox, library):
    cases = (task.visible_case, *task.hidden_cases)
    inputs = [read_case_inputs(library, case, task.metrics, task.protocol) for case in cases]
    answers = [
        resolve_case_expected(item, case, task.metrics, task.protocol)
        for item, case in zip(inputs, cases, strict=True)
    ]
    with sandbox.open_session() as session:
        prepare_workspace(session, inputs[0], task.workspace_files, layout=task.layout)
        preview = broken = None
        if task.layout:
            reference_path = task.starter_path or "analysis/solution.py"
            command = f"python -s -E {shlex.quote(reference_path)}"
            report = task.family == "report"
            if task.family in {"fix", "report"}:
                draft_path = task.layout.starter_output("json")
                # Starters write plain {metric: number} JSON; grade them with protocol units so science bugs decide.
                starter_task = replace(
                    task,
                    report_file="result.json",
                    prompt=f"{task.prompt}\n{task.workspace_files[task.protocol_path]}",
                )
                if report:
                    run = session.run(command, language="bash", timeout=CASE_TIMEOUT_SECONDS)
                    if not run.ok:
                        raise ValueError(f"{task.id}: preview did not finish: {run}")
                    pointer = SubmissionPointer(None, None, draft_path)
                    preview = grade(starter_task, session.workdir, library=library, sandbox=sandbox, pointer=pointer)
                    if (preview["score"] < 1) != bool(task.bug_ids):
                        raise ValueError(f"{task.id}: unexpected preview score {preview}")
                else:
                    pointer = SubmissionPointer(reference_path, command, draft_path)
                    broken = grade(
                        starter_task,
                        session.workdir,
                        library=library,
                        sandbox=sandbox,
                        pointer=pointer,
                    )
                    if broken["score"] >= 1:
                        raise ValueError(f"{task.id}: combined seeded bugs passed")
            output = f"outputs/metrics.{task.report_file.rsplit('.', 1)[1]}"
            source = (
                build_reference(task)
                .replace(repr(task.report_file), repr(output))
                .replace(f'"{task.report_file}"', repr(output))
            )
            command = f"mkdir -p outputs && {command}"
            session.write_file(reference_path, source)
            if report:
                run = session.run(command, language="bash", timeout=CASE_TIMEOUT_SECONDS)
                if not run.ok:
                    raise ValueError(f"{task.id}: pointer reference report did not finish: {run}")
            pointer = SubmissionPointer(None if report else reference_path, None if report else command, output)
            correct = grade(task, session.workdir, library=library, sandbox=sandbox, pointer=pointer)
        else:
            if task.family == "report":
                draft = _v5_program_result(session, preview=True)
                session.write_file("result.json", json.dumps(draft))
                preview = grade(task, session.workdir, library=library, sandbox=sandbox)
                if (preview["score"] < 1) != bool(task.bug_ids):
                    raise ValueError(f"{task.id}: unexpected preview score {preview}")
                session.write_file("measure.py", build_reference(task, canonical=True))
                record = _v5_program_result(session)
                session.write_file("result.json", json.dumps(record))
            else:
                if task.bug_ids:
                    broken = grade(task, session.workdir, library=library, sandbox=sandbox)
                    if broken["score"] >= 1:
                        raise ValueError(f"{task.id}: combined seeded bugs passed")
                session.write_file("measure.py", build_reference(task))
            correct = grade(task, session.workdir, library=library, sandbox=sandbox)
        if correct["score"] != 1:
            raise ValueError(f"{task.id}: reference scored {correct}")

    variants = {}
    if task.family != "report":
        domain = getattr(task.visible_case, "domain", "bone")
        bugs = cohort.BUGS if domain == cohort.DOMAIN and task.family == "write" else task.bug_ids
        programs = {
            "reference": build_reference(task, canonical=True),
            **{bug: build_reference(task, bugs=(bug,), canonical=True) for bug in bugs},
        }
        plugin = PLUGINS.get(domain)
        refusals = [expected for expected in answers[1:] if isinstance(expected, frozenset)]
        if refusals:
            zeros = {key: {"value": 0} for key in task.metrics}
            programs["publish_after_refusal"] = (
                "import json\nfrom pathlib import Path\ntry:\n"
                + indent(programs["reference"], "    ")
                + f"\nexcept SystemExit:\n    Path('result.json').write_text(json.dumps({{'values': {zeros!r}}}))\n"
            )
        for expected in refusals:
            for reason in expected:
                bug = getattr(plugin, "RULE_BREAKERS", {}).get(reason)
                if bug and bug not in programs:
                    programs[bug] = build_reference(task, bugs=(bug,), canonical=True)
        for i, (item, expected) in enumerate(zip(inputs, answers, strict=True)):
            # The visible case tests the user handoff as well as the cases used for reward.
            if i and not bugs and not refusals:
                continue
            runs, _ = _run_variants(
                item, sandbox, programs if i else {"reference": programs["reference"]}, layout=task.layout
            )
            for rule, (stdout, raw) in runs.items():
                actual = parse_result(raw)
                if isinstance(expected, frozenset):
                    score, _ = score_refusal(expected, stdout, actual, has_result=raw is not None)
                else:
                    score, _ = score_result(expected, actual)
                variants.setdefault(rule, []).append(score)
        if min(variants.pop("reference")) != 1:
            raise ValueError(f"{task.id}: independent visible/hidden reference disagreed: {answers}")
        if misses := [bug for bug, points in variants.items() if min(points) == 1]:
            raise ValueError(f"{task.id}: isolated rule breakers passed: {misses}")
    return {
        "task": task.id,
        "family": task.family,
        "protocol": task.protocol,
        "metrics": task.metrics,
        "bug_ids": task.bug_ids,
        "reference_score": correct["score"],
        "broken_score": broken["score"] if broken else None,
        "report_preview": preview,
        "rule_breakers": {rule: float(np.mean(points)) for rule, points in variants.items()},
        "timings": correct["timings"],
    }


def _verify_pointer(task, sandbox, library, *, version):
    if task.layout:
        return _verify_v6(task, sandbox, library)
    script = "analysis/run_case.py"
    reference_file = task.report_file if version >= 6 else "result.json"
    output = f"outputs/metrics{Path(reference_file).suffix}"
    command = (
        "mkdir -p outputs && python -s -E -m analysis.run_case; status=$?; "
        f"if [ -f {shlex.quote(reference_file)} ]; then "
        f'mv {shlex.quote(reference_file)} {shlex.quote(output)} || exit; fi; exit "$status"'
    )
    case = task.visible_case
    inputs = read_case_inputs(library, case, task.metrics, task.protocol)
    if version >= 6:
        source = build_reference(task)
    elif isinstance(case, DatasetCase):
        source = build_dataset_script(case.domain, task.metrics, archive="-eval-" in task.id)
    elif version == 5:
        source = build_scan_script(task.protocol, task.metrics)
    else:
        source = REFERENCES["procedural"]

    with sandbox.open_session() as session:
        prepare_workspace(session, inputs, {script: source})
        pointer = SubmissionPointer(script, command, output)
        if task.family == "report":
            run = session.run(command, language="bash", timeout=CASE_TIMEOUT_SECONDS)
            if not run.ok:
                raise ValueError(f"{task.id}: pointer reference report did not finish: {run}")
            pointer = SubmissionPointer(None, None, output)
        result = grade(task, session.workdir, library=library, sandbox=sandbox, pointer=pointer)

    if result["score"] != 1.0:
        raise ValueError(f"{task.id}: pointer reference scored {result}")
    return {"task": task.id, "pointer_score": result["score"], "checks": result["checks"]}


def _reviewed_drops(directory, seed):
    path = directory / "flexible-release.json"
    if not path.exists():
        return None
    metadata = json.loads(path.read_text(encoding="utf-8"))
    rows = metadata["dropped_tasks"]
    ids = {row["id"] for row in rows}
    if metadata["seed"] != seed or len(ids) != len(rows) or metadata["tasks_dropped"] != len(rows):
        raise ValueError(f"{path.name}: seed or dropped task ledger does not match the release")
    return ids, metadata["tasks_reworded"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--directory", type=Path, required=True, help="Task release with JSONL and crops.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pointer-mode", action="store_true", help="Verify reference work through submitted paths.")
    parser.add_argument("--limit", type=int, help="Check at most this many tasks (development only).")
    parser.add_argument("--whole-bone-only", action="store_true", help="Grade only the additive whole-bone tasks.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    splits = {}
    version = None
    flexible = None
    library = args.directory / LIBRARY_DIR
    bone_splits = None
    reviewed = _reviewed_drops(args.directory, args.seed)
    additions = args.directory / WHOLE_BONE_METADATA
    removed_starters = (
        set(json.loads(additions.read_text(encoding="utf-8"))[REMOVED_STARTERS]) if additions.exists() else None
    )
    removed_seen = set()
    missing_ids = set()
    base_count = 0
    for split in SPLIT_COUNTS:
        split_tasks = list(load_tasks(args.directory / f"{split}.jsonl"))
        if not split_tasks:
            raise ValueError(f"{split}.jsonl is empty")
        count = SPLIT_COUNTS[split]
        released = 6 if split_tasks[0].id.startswith("analysis-v6") else 5 if split_tasks[0].protocol != "bench" else 0
        if split_tasks[0].id.startswith(f"{BONE_PREFIX}-"):
            released = BONE_VERSION
            if bone_splits is None:
                bone_splits = build_bone_splits(library, args.seed)
            count = len(bone_splits[split])
        if released == 6:
            count = COUNTS[split]
        if version is not None and version != released:
            raise ValueError("Release mixes task versions")
        version = released
        has_layout = split_tasks[0].layout is not None
        if (
            flexible is not None
            and flexible != has_layout
            or any((task.layout is not None) != has_layout for task in split_tasks)
        ):
            raise ValueError("Release mixes fixed and flexible workspace layouts")
        flexible = has_layout
        if flexible and not args.pointer_mode:
            parser.error("Flexible workspaces require --pointer-mode")
        if args.pointer_mode and not flexible and version != BONE_VERSION:
            splits[split] = split_tasks
            continue
        if version == BONE_VERSION:
            generated = bone_splits[split]
        elif version == 6:
            generated = build_candidates(split, args.seed)
        else:
            generated = build_release(split, args.seed) if version else build_split(args.seed, split)
        original = [build_flexible_task(task, args.seed, split) if flexible else task for task in generated]
        retained = [task for task in split_tasks if not isinstance(task.visible_case, WholeBoneCase)]
        base_count += len(retained)
        if reviewed is not None:
            present = {task.id for task in retained}
            missing_ids.update(task.id for task in original if task.id not in present)
            original = [task for task in original if task.id not in reviewed[0]]
            count = len(original)
        if removed_starters is not None:
            trimmed = [without_empty_write_starter(task) for task in original]
            removed_seen.update(task.id for task, result in zip(original, trimmed, strict=True) if result is not task)
            original = trimmed
        if len(retained) != count or [replace(task, prompt=task.template_prompt) for task in retained] != original:
            raise ValueError(f"Written {split} task records do not match the {count} generated tasks.")
        splits[split] = split_tasks
    if reviewed is not None and (missing_ids != reviewed[0] or base_count != reviewed[1]):
        raise ValueError("flexible-release.json: retained task records do not match the drop ledger")
    if removed_starters is not None and removed_seen != removed_starters:
        raise ValueError("Whole-bone release: exact empty starter removal ledger does not match the task rows")
    if flexible or version == BONE_VERSION:
        verify_overlap(splits["train"], splits["eval"], library=library)
    elif not args.pointer_mode:
        requests = verify_morphometry_framings(args.directory, splits)
        if requests:
            verify_overlap(
                *(tuple(replace(task, prompt=task.template_prompt) for task in tasks) for tasks in splits.values())
            )
        else:
            verify_overlap(splits["train"], splits["eval"])
    tasks = [task for split in splits.values() for task in split]
    if args.whole_bone_only:
        tasks = [task for task in tasks if isinstance(task.visible_case, WholeBoneCase)]
        if not tasks:
            parser.error("Release has no whole-bone tasks")
    if args.limit:
        tasks = tasks[: args.limit]
    verify_task = (
        partial(_verify_pointer, version=version)
        if args.pointer_mode
        else {0: _verify_task, 5: _verify_v5, 6: _verify_v6, BONE_VERSION: _verify_v6}[version]
    )

    audits = {}
    visible_checks = {}
    for task in tasks:
        if isinstance(task.visible_case, WholeBoneCase):
            if task.family == "refuse":
                audits[task.protocol] = min(audits.get(task.protocol, (1, "")), (0, task.id))
            else:
                audits.setdefault(task.protocol, (1, task.id))
            visible_checks.setdefault(task.visible_case.source_specimen, task.id)

    def check(task, sandbox):
        if isinstance(task.visible_case, WholeBoneCase):
            return check_whole_bone_task(
                task,
                sandbox,
                library,
                check_visible=visible_checks[task.visible_case.source_specimen] == task.id,
                audit_mutants=audits[task.protocol][1] == task.id,
            )
        return verify_task(task, sandbox, library)

    sandbox = BubblewrapSandbox()
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            split_rules = {}
            for result in workers.map(lambda task: check(task, sandbox), tasks):
                if not args.pointer_mode:
                    split = result["task"].split("-")[-2]
                    split_rules.setdefault(split, set()).update(
                        name for name, score in result["rule_breakers"].items() if score < 1.0
                    )
                print(json.dumps(result), flush=True)
            for split, covered in () if args.pointer_mode or version or args.limit else split_rules.items():
                if missing := _RULES.keys() - covered:
                    raise ValueError(f"{split}: no task catches rules {sorted(missing)}")
    finally:
        sandbox.close()


if __name__ == "__main__":
    main()
