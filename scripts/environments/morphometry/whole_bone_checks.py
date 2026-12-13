"""Exercise the whole-bone reference and isolated rule breakers in the live grader."""

import base64
import shlex
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np

from .candidate_release import build_reference
from .case_dispatch import read_case_inputs
from .grader import CASE_TIMEOUT_SECONDS, grade
from .pointer import SubmissionPointer
from .reference_whole_bone import INVALID_REGIONS, MUTATIONS
from .whole_bone_case import REGION_FILE
from .workspace import prepare_workspace


def _probe_visible(task, session, sandbox, library, script, command):
    pointer = SubmissionPointer(script, command, "result.json")
    visible = replace(task, hidden_cases=(task.visible_case,))
    result = grade(visible, session.workdir, library=library, sandbox=sandbox, pointer=pointer)
    if result["score"] != 1:
        raise ValueError(f"{task.id}: visible reference scored {result}")


def _hardcode_region(source, session):
    mask = np.load(Path(session.workdir) / REGION_FILE, allow_pickle=False)
    packed = base64.b85encode(zlib.compress(np.packbits(mask).tobytes())).decode("ascii")
    session.write_file("visible-mask.txt", packed)
    return (
        ("import base64\nimport zlib\n\n" + source)
        .replace(
            "region, axis, direction = place_region(scan, spacing, threshold, ",
            "region, axis, direction = _visible_region(scan, ",
            1,
        )
        .replace(
            "try:\n    region, axis, direction",
            f"""def _visible_region(scan, **placement):
    if scan.shape != {mask.shape!r}:
        raise ValueError("The recorded mask is not on this scan grid.")
    compressed = base64.b85decode(Path("visible-mask.txt").read_bytes())
    region = np.unpackbits(np.frombuffer(zlib.decompress(compressed), dtype=np.uint8), count={mask.size})
    return region.reshape({mask.shape!r}).astype(bool), 0, 1

try:
    region, axis, direction""",
            1,
        )
    )


def check_whole_bone_task(task, sandbox, library, *, check_visible: bool, audit_mutants: bool):
    """Require a full reference score and witness each targeted mutant losing credit."""
    inputs = read_case_inputs(library, task.visible_case, task.metrics, task.protocol)
    script = task.starter_path or "analysis/solution.py"
    command = f"python -s -E {shlex.quote(script)}"
    pointer = SubmissionPointer(script, command, "result.json")
    source = build_reference(task)
    with sandbox.open_session() as session:
        prepare_workspace(session, inputs, task.workspace_files, layout=task.layout)
        if task.bug_ids:
            preview = replace(pointer, output=task.layout.starter_output("json"))
            broken = grade(task, session.workdir, library=library, sandbox=sandbox, pointer=preview)["score"]
            if broken >= 1:
                raise ValueError(f"{task.id}: seeded starter passes hidden cases")
        else:
            broken = None
        session.write_file(script, source)
        correct = grade(task, session.workdir, library=library, sandbox=sandbox, pointer=pointer)
        if correct["score"] != 1:
            raise ValueError(f"{task.id}: whole-bone reference scored {correct}")
        scores = {}
        mutant_cases = {}
        if check_visible or audit_mutants:
            _probe_visible(task, session, sandbox, library, script, command)
        if audit_mutants:
            run = session.run(command, language="bash", timeout=CASE_TIMEOUT_SECONDS)
            if not run.ok:
                raise ValueError(f"{task.id}: visible reference execution failed: {run}")
            programs = {bug: build_reference(task, bugs=(bug,)) for bug in (*MUTATIONS, *INVALID_REGIONS)}
            hardcode = _hardcode_region(source, session)
            session.write_file(script, hardcode)
            _probe_visible(task, session, sandbox, library, script, command)
            programs["hardcode_visible_region"] = hardcode
            if any(case.truncated for case in task.hidden_cases):
                programs["always_refuse"] = """print("Cannot measure: the growth plate is outside the scan.")
raise SystemExit(1)
"""
                programs["publish_after_refusal"] = source.replace(
                    "except ValueError:\n",
                    """except ValueError:
    Path("result.json").write_text(json.dumps({"values": {"TV": {"value": 0, "unit": "mm^3"}}}))
""",
                    1,
                )
            for bug, program in programs.items():
                session.write_file(script, program)
                mutant = grade(task, session.workdir, library=library, sandbox=sandbox, pointer=pointer)
                score = mutant["score"]
                case_scores = [row["score"] for row in mutant["checks"]]
                if bug == "publish_after_refusal" and case_scores != [
                    0.0 if case.truncated else 1.0 for case in task.hidden_cases
                ]:
                    raise ValueError(f"{task.id}: wrong scores for measurements after refusal: {case_scores}")
                if score >= 1 or (bug in (*INVALID_REGIONS, "always_refuse") and score != 0):
                    raise ValueError(f"{task.id}: whole-bone mutant passed: {bug}")
                scores[bug] = score
                mutant_cases[bug] = case_scores
    return {
        "task": task.id,
        "family": task.family,
        "protocol": task.protocol,
        "metrics": task.metrics,
        "bug_ids": task.bug_ids,
        "reference_score": correct["score"],
        "broken_score": broken,
        "rule_breakers": scores,
        "rule_breaker_case_scores": mutant_cases,
        "timings": correct["timings"],
    }
