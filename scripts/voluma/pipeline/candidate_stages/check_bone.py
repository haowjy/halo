"""Self-check all bone-lane tasks in candidate15 + grep audit on docs & starters."""

import ast
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from halo.environments.sandbox.bubblewrap import BubblewrapSandbox
from scripts.environments.morphometry.case_input import WholeBoneCase
from scripts.environments.morphometry.self_check import _verify_pointer
from scripts.environments.morphometry.tasks import load_tasks
from scripts.environments.morphometry.volumes import LIBRARY_DIR
from scripts.environments.morphometry.whole_bone_checks import check_whole_bone_task

BONE_PROTOS = {
    "archive_v6",
    "calibration_v6",
    "histogram_v6",
    "cohort_oim",
    "cohort_ovx",
    "whole_bone_hasi",
    "whole_bone_ranzoni",
    "whole_bone_stephens",
}

FORBIDDEN_DOC_PHRASES = [
    "adapted from",
    "pmc.ncbi.nlm.nih.gov",
    "neighbouring voxels",
    "include the lower corner",
    "do not extrapolate",
    "not a smoothed mesh",
    "count every component",
    "do not pool voxels",
    "not by csv row position",
    "not by array order",
    "do not fit a new threshold",
    "using the slot column",
    "retain the cutoff level",
    "use the physical edge lengths in array order",
    "without the roi or segmentation",
    "long bone axis can lie",
    "excluding cortical bone",
    "maximize the between-class variance",
    "within the roi only",
]

FORBIDDEN_STARTER_PHRASES = [
    "_original.unlink()",
    "import csv as _csv",
    "_preview.csv",
    "_preview.md",
    "_preview.txt",
]


def audit_text(tasks):
    doc_hits = []
    starter_hits = []
    ast_errors = []
    no_bug_fix_or_report = []
    for task in tasks:
        doc = task.workspace_files[task.protocol_path].lower()
        for phrase in FORBIDDEN_DOC_PHRASES:
            if phrase in doc:
                doc_hits.append((task.id, task.protocol, phrase))
        if task.family in {"fix", "report"}:
            if not task.bug_ids:
                no_bug_fix_or_report.append((task.id, task.protocol, task.family))
            code = task.workspace_files[task.starter_path]
            for phrase in FORBIDDEN_STARTER_PHRASES:
                if phrase in code:
                    starter_hits.append((task.id, task.protocol, phrase))
            try:
                ast.parse(code)
            except SyntaxError as exc:
                ast_errors.append((task.id, str(exc)))
    return {
        "doc_hits": doc_hits,
        "starter_hits": starter_hits,
        "ast_errors": ast_errors,
        "no_bug_fix_or_report": no_bug_fix_or_report,
    }


def main():
    directory = Path(sys.argv[1])
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    library = directory / LIBRARY_DIR
    tasks = []
    for split in ("train", "eval"):
        for task in load_tasks(directory / f"{split}.jsonl"):
            if task.protocol in BONE_PROTOS:
                tasks.append(task)

    audit = audit_text(tasks)
    print("AUDIT:", json.dumps({k: len(v) for k, v in audit.items()}))
    for k, v in audit.items():
        if v:
            print(f"  {k} sample:", v[:5])
            raise SystemExit(1)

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
        return _verify_pointer(task, sandbox, library, version=7)

    summary = defaultdict(lambda: Counter())
    failures = []
    sandbox = BubblewrapSandbox()
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(lambda t: check(t, sandbox), tasks):
                key = f"{result['protocol']}/{result['family']}"
                summary[key]["total"] += 1
                if result["reference_score"] == 1.0:
                    summary[key]["ref_ok"] += 1
                else:
                    failures.append(("ref", result["task"], result["reference_score"]))
                if result.get("broken_score") is not None:
                    if result["broken_score"] < 1.0:
                        summary[key]["broken_ok"] += 1
                    else:
                        failures.append(("broken", result["task"], result["broken_score"]))
                if result.get("report_preview") is not None:
                    sc = result["report_preview"]["score"]
                    if sc < 1.0:
                        summary[key]["preview_ok"] += 1
                        summary[key][f"preview_score_{sc:.2f}"] += 1
                    else:
                        failures.append(("preview", result["task"], sc))
                if result.get("rule_breakers"):
                    if all(s < 1.0 for s in result["rule_breakers"].values()):
                        summary[key]["mutants_ok"] += 1
                    else:
                        failures.append(("mutants", result["task"], result["rule_breakers"]))
    finally:
        sandbox.close()

    print("SUMMARY:")
    for key in sorted(summary):
        print(f"  {key}: {dict(summary[key])}")
    if failures:
        print("FAILURES:", failures[:10])
        raise SystemExit(1)
    print(f"ALL {len(tasks)} BONE TASKS PASSED SELF-CHECK!")


if __name__ == "__main__":
    main()
