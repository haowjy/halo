"""Score a report or run a submitted script on fresh hidden cases in Bubblewrap."""

import math
import os
import re
import stat
import time
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path, PurePosixPath

from halo.environments.sandbox.bubblewrap import BubblewrapSandbox
from halo.environments.sandbox.results import SandboxAgentFault, SandboxInfraError

from .case_dispatch import read_case_inputs, resolve_case_expected
from .case_input import WholeBoneCase
from .cohort import ABS_TOL, GROUP_METRICS
from .cohort import UNITS as COHORT_UNITS
from .layout import CASE_INPUTS
from .pointer import SubmissionPointer, json_fences
from .protocol import UNITS
from .refusal_terms import ZERO
from .reports import (
    REPORT_FILES,
    embedded_json_reports,
    extract_report,
    has_stream_measurements,
    in_unit,
    is_diagnostic_count,
    names_unit,
    parse_python_record,
)
from .source_plugins import PLUGINS
from .tasks import SplitTask
from .whole_bone_case import REGION_FILE, WHOLE_BONE_REFUSALS, WholeBoneInputs, score_whole_bone_case
from .workspace import prepare_workspace

CASE_TIMEOUT_SECONDS = 10
# Exact numbers in a format other than the one a strict task requested lose this much, not the whole case.
FORMAT_MISMATCH_PENALTY = 0.05
_REPORT_SUFFIXES = tuple(dict.fromkeys(PurePosixPath(name).suffix for name in REPORT_FILES))
_NON_REPORT_SUFFIXES = frozenset(
    {".npy", ".npz", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".pdf", ".h5", ".nii", ".gz"}
)
_MAX_RESULT_BYTES = 64 * 1024
_MAX_SOURCE_BYTES = 64 * 1024
_MAX_HELPER_FILES = 64
_MAX_HELPER_TOTAL_BYTES = 512 * 1024
_ROI = r"(?:roi|region of interest|(?:selection|roi) mask|selected region)"
_SPACING = r"(?:spacing|(?:voxel )?edge(?: lengths?)?s?|pitch(?:es)?|(?:voxel )?grid|voxel (?:sizes?|dimensions?))"
_UNEQUAL = r"(?:unequal|uneven|different|non[- ]?uniform)"
_EMPTY = r"(?:empty|absent|missing|not present)"
_APPEARS = r"(?:(?:is|are|has|have|contains?|equals?) |[:=] *)?"
_VOXELS_ARE = r"(?:(?:selected|roi) )?voxels? (?:in (?:the )?roi )?(?:is|are|fall below|belong to|are classified as) "


def _absent_phase(phase):
    return (
        rf"\b(?:no|{ZERO}|without(?: a| any)?|devoid of|{_EMPTY}) {phase}\b|"
        rf"\b{phase}(?: (?:phase|mask|volume|voxels?(?: count)?))? *{_APPEARS}"
        rf"(?:{_EMPTY}|{ZERO}|no voxels)\b|"
        rf"\bno {_VOXELS_ARE}{phase}\b"
    )


_REFUSAL_PATTERNS = {
    "insufficient_nuclei": re.compile(
        r"\b(?:needs? (?:at least )?(?:two|2) (?:labeled )?nuclei|only one (?:labeled )?nucleus|fewer than two nuclei)\b",
        re.IGNORECASE,
    ),
    "no_nuclei": re.compile(
        r"\b(?:no (?:labeled |labelled )?nuclei|no positive labels|(?:zero|0) nuclei|(?:label\w*|label mask|annotation) (?:is )?empty|empty (?:label\w*|annotation))\b",
        re.IGNORECASE,
    ),
    "missing_controls": re.compile(
        r"\b(?:(?:no|0|zero|missing|lacks?) controls?|control wells? (?:are |is )?(?:absent|missing))\b", re.IGNORECASE
    ),
    "missing_samples": re.compile(r"\b(?:no samples?|missing samples?)\b", re.IGNORECASE),
    "zero_control": re.compile(r"\b(?:(?:zero|0) control median|control median (?:is )?(?:zero|0))\b", re.IGNORECASE),
    "empty_roi": re.compile(
        rf"\b(?:empty|no) {_ROI}\b|\b{_ROI} (?:is |has |contains? )?"
        rf"(?:empty|nothing|no (?:foreground |selected )?(?:voxels|tissue)|{ZERO} voxels)\b|"
        rf"\b(?:no|{ZERO}) (?:roi|selected|foreground|in[- ]roi) voxels?\b|"
        rf"\b(?:no|{ZERO}) voxels? (?:lie )?(?:in|within) (?:the )?{_ROI}\b|"
        rf"(?:^|\bthere (?:are|were) )(?:(?:no|{ZERO}) voxels?)\b(?= *[.;,!]| *$)|"
        r"(?:^|\bthe )mask is empty\b|"
        rf"\b(?:roi|selected) voxel count *{_APPEARS}{ZERO}",
        re.IGNORECASE,
    ),
    "anisotropic": re.compile(
        rf"\b(?:aniso|non[- ]?iso)trop\w*\b|\bnot isotropic\b|\brequires? (?:an? )?isotropic\b|"
        rf"\bisotropic (?:\w+ ){{0,3}}(?:required|needed|necessary)\b|"
        rf"\b{_UNEQUAL} (?:\w+ ){{0,2}}{_SPACING}\b|"
        rf"\b{_SPACING}\b(?:[^.;!?]|\.(?=\d)){{0,64}}?\b(?:{_UNEQUAL}|(?:not|aren.t|isn.t) (?:equal|uniform)|"
        r"must be isotropic|differ(?:s|ing)?|varies|vary)\b",
        re.IGNORECASE,
    ),
    "all_bone": re.compile(
        rf"{_absent_phase(r'(?:marrow|pores?|voids?)')}|"
        rf"\b(?:(?:only|all|entirely) (?:mineralized )?bone|bone only|"
        rf"(?:every|all) (?:{_VOXELS_ARE})(?:mineralized )?bone)\b|\bno bone (?:or|nor) marrow\b",
        re.IGNORECASE,
    ),
    "all_marrow": re.compile(
        rf"{_absent_phase(r'(?:mineralized bone|bone|struts?|mineralized(?= voxels))')}|"
        rf"\b(?:(?:only|all|entirely) marrow|marrow only|(?:every|all) {_VOXELS_ARE}marrow|"
        r"(?:every|all) (?:selected )?voxels? fall below the bone threshold)\b|\bno marrow (?:or|nor) bone\b",
        re.IGNORECASE,
    ),
}
_PLUGIN_REFUSALS = tuple(
    {reason: re.compile(pattern, re.IGNORECASE) for reason, pattern in plugin.REFUSALS.items()}
    for plugin in PLUGINS.values()
) + (WHOLE_BONE_REFUSALS,)
_PRINTED_MEASUREMENT = re.compile(
    rf"(?<!\w)(?:{'|'.join(map(re.escape, UNITS))})[ \"']*(?:\([^\n)]*\)[ ]*)?[:=]\s*"
    r'(?:\{[^}]{0,200}"value"\s*:\s*)?(?P<number>[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:e[+-]?[0-9]+)?)',
    re.IGNORECASE,
)
_CLAUSE_SPLIT = re.compile(r"[\r\n;,]+|\.(?!\w)")
_NEGATION_FILLERS = r"(?:[ \t]+(?:a|an|the|any|at[ \t]+all|actually|even|really|strictly|truly|be|have))*"
_DEFECT_WORDS = (
    r"aniso\w*|unequal|uneven|different|differ\w*|var(?:y|ies|ying)|"
    r"empty|absent|missing|mismatch\w*|incompatible|unregistered|"
    r"bad|invalid|unusable|unassessable|truncat\w*|incomplete|insufficient|too few|fewer|failed|"
    rf"outside|exceed\w*|clip\w*|{ZERO}"
)
_NEGATED_PREFIX = re.compile(
    rf"(?:(?<!\w)(?:not|no|never|neither|nor|without|cannot|\w+n['’]t){_NEGATION_FILLERS}[ \t]*|(?<!\w)non[- \t]+)$",
    re.IGNORECASE,
)
_NEGATED_DEFECT = re.compile(
    rf"(?<!\w)(?:(?:not|no|never|neither|nor|cannot|\w+n['’]t){_NEGATION_FILLERS}[ \t]+"
    rf"(?:{_DEFECT_WORDS}|non[- ]?iso\w*|non[- ]?uniform)|"
    rf"non[- \t]?(?:{_DEFECT_WORDS}))\b",
    re.IGNORECASE,
)


def _matches_refusal(pattern, message):
    for clause in _CLAUSE_SPLIT.split(message):
        if not clause:
            continue
        for match in pattern.finditer(clause):
            prefix = clause[max(0, match.start() - 128) : match.start()]
            if not _NEGATED_PREFIX.search(prefix) and not _NEGATED_DEFECT.search(match.group(0)):
                return True
    return False


@contextmanager
def _open_workspace(path, *, dir_fd=None):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dir_fd)
    try:
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _open_parent(directory, name):
    # O_NOFOLLOW on just the file would still follow symlinked parent directories.
    *parents, basename = PurePosixPath(name).parts
    with ExitStack() as stack:
        for parent in parents:
            directory = stack.enter_context(_open_workspace(parent, dir_fd=directory))
        yield directory, basename


def _read_file(directory, name, limit):
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, "rb") as file:
            info = os.fstat(file.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
                return None
            data = file.read(limit + 1)
    except OSError:
        return None
    return data if len(data) <= limit else None


def _matches_number(actual, expected, *, rel_tol=0, abs_tol=0):
    if type(actual) not in {int, float}:
        return False
    try:
        return math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol)
    except OverflowError:
        return False


def _matches_value(name, actual, expected, bounds, voxel_mm3, unit):
    if unit == "count":
        return _matches_number(actual, expected)
    if name == "label_volume":
        return _matches_number(actual, expected, abs_tol=in_unit(0.49 * voxel_mm3, "mm^3", unit))
    if bounds is not None and type(actual) in {int, float}:
        low, high = bounds
        if low <= actual <= high:
            return True
        expected = low if actual < low else high
    abs_tol = in_unit(0.05, "%", unit) if name == "BV/TV" else ABS_TOL if name in COHORT_UNITS else 0
    return _matches_number(actual, expected, rel_tol=0.005, abs_tol=abs_tol)


def _matches_evidence(key, actual, expected):
    if key == "spacing_zyx_mm":
        return (
            isinstance(actual, list)
            and len(actual) == 3
            and all(_matches_number(a, e, rel_tol=0.001) for a, e in zip(actual, expected, strict=True))
        )
    return _matches_number(actual, expected, abs_tol=0.49)


def _number_consistent(values, evidence):
    fraction = evidence["bone_voxels"] / evidence["roi_voxels"]
    return _matches_number(values["Tb.N"] * values["Tb.Th"], fraction, rel_tol=0.01)


def score_result(expected, actual, request=""):
    """Score the requested measurements and supporting evidence.

    A reading without a unit counts in the target unit only when the request names that unit.
    """
    checks = {"result_json": actual is not None}
    values = actual.get("values") if actual is not None else None
    values = values if isinstance(values, dict) else {}
    evidence = actual.get("evidence") if actual is not None else None
    expected_evidence = expected.get("evidence", {})
    voxel_mm3 = math.prod(expected_evidence.get("spacing_zyx_mm", ()))
    correct_values = {}
    for name, target in expected["values"].items():
        entry = values.get(name)
        entry = entry if isinstance(entry, dict) else {}
        unit = entry.get("unit")
        if unit is None and names_unit(request, target["unit"]):
            unit = target["unit"]
        converted = in_unit(entry.get("value"), unit, target["unit"])
        number = _matches_value(
            name, converted, target["value"], expected["bounds"].get(name), voxel_mm3, target["unit"]
        )
        checks.update({f"value:{name}": number, f"unit:{name}": converted is not None})
        if number:
            correct_values[name] = in_unit(converted, target["unit"], UNITS[name])
    if {"Tb.Th", "Tb.N"}.issubset(correct_values) and not _number_consistent(correct_values, expected["evidence"]):
        checks["value:Tb.N"] = False
        del correct_values["Tb.N"]
    if set(GROUP_METRICS) <= expected["values"].keys() and not set(GROUP_METRICS) <= correct_values.keys():
        checks["any_measurement_correct"] = False
        return 0.0, checks
    checks["any_measurement_correct"] = bool(correct_values)
    evidence_checks = {
        f"evidence:{key}": isinstance(evidence, dict) and _matches_evidence(key, evidence.get(key), target)
        for key, target in expected_evidence.items()
    }
    score = len(correct_values) / len(expected["values"])
    if expected.get("requires_evidence", True):
        checks.update(evidence_checks)
        score = 0.8 * score + 0.2 * (sum(evidence_checks.values()) / len(evidence_checks))
    return score, checks


def _refusal_fields(value):
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            yield item
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, str):
            yield item


def _reports_measurements(result):
    values = result.get("values")
    if values is not None and not isinstance(values, dict):
        return True
    entries = [*(values or {}).values(), *(result[key] for key in UNITS.keys() & result.keys())]
    return any(
        (entry.get("value", entry.get("conflict")) if isinstance(entry, dict) else entry) is not None
        for entry in entries
    )


def score_refusal(expected, stdout, result, *, has_result):
    """Accept a true explanation without reported measurements."""
    messages = [stdout]
    fields = tuple(_refusal_fields(result))
    messages.extend(value for value in fields if isinstance(value, str))
    messages = tuple(dict.fromkeys(messages))
    if any(
        len(message) > _MAX_RESULT_BYTES or len(message.encode("utf-8", errors="replace")) > _MAX_RESULT_BYTES
        for message in messages
    ):
        return 0.0, {"refusal_message": False, "no_measurements": False}
    patterns = next((items for items in _PLUGIN_REFUSALS if not expected.isdisjoint(items)), _REFUSAL_PATTERNS)
    claimed = {
        reason
        for reason, pattern in patterns.items()
        if any(_matches_refusal(pattern, message) for message in messages)
    }
    # A metric label can introduce a diagnostic voxel count rather than a measurement.
    printed_measurements = any(
        not is_diagnostic_count(float(match["number"]), message, match.end())
        for message in messages
        for match in _PRINTED_MEASUREMENT.finditer(message)
    )
    structured_measurements = not printed_measurements and any(
        has_stream_measurements(message)
        or any(
            _reports_measurements(field)
            for record in embedded_json_reports(message)
            for field in _refusal_fields(record)
            if isinstance(field, dict)
        )
        for message in messages
    )
    checks = {
        "refusal_message": bool(claimed) and claimed <= expected,
        "no_measurements": not (printed_measurements or structured_measurements)
        and (
            not has_result
            or (
                result is not None
                and not any(_reports_measurements(field) for field in fields if isinstance(field, dict))
            )
        ),
    }
    return float(all(checks.values())), checks


def _json_record(text):
    """The record ``text`` states as JSON or a printed Python dict: the whole text, else its last fenced block that
    parses. Such a record is authoritative over any table or prose around it."""
    for body in (text, *reversed(json_fences(text))):
        if (record := extract_report(body, ".json")) is not None or (record := parse_python_record(body)) is not None:
            return record
    return None


def _entries_agree(name, left, right, request=""):
    if not isinstance(left, dict) or not isinstance(right, dict):
        return False
    if left.get("conflict") or right.get("conflict"):
        return False
    target = UNITS[name]
    left_unit = left.get("unit")
    right_unit = right.get("unit")
    if left_unit is None and names_unit(request, target):
        left_unit = target
    if right_unit is None and names_unit(request, target):
        right_unit = target
    left_val = in_unit(left.get("value"), left_unit, target)
    right_val = in_unit(right.get("value"), right_unit, target)
    if left_val is None or right_val is None:
        return False
    if target == "count":
        return _matches_number(left_val, right_val)
    abs_tol = in_unit(0.05, "%", target) if name == "BV/TV" else ABS_TOL if name in COHORT_UNITS else 1e-9
    return _matches_number(left_val, right_val, rel_tol=0.005, abs_tol=abs_tol)


def _merge_reports(parsed_reports, request=""):
    """Pick a single unambiguous report record across multiple files or embedded JSON blocks, preserving conflicts."""
    populated = [
        (record, matched)
        for record, matched in parsed_reports
        if record is not None and isinstance(record.get("values"), dict) and record["values"]
    ]
    if not populated:
        return None, False
    if len(populated) == 1:
        return populated[0]
    merged_values = {}
    evidence = {}
    has_conflict = False
    for record, _ in populated:
        if isinstance(record.get("evidence"), dict):
            for name, value in record["evidence"].items():
                if name in evidence and evidence[name] != value:
                    evidence[name] = None
                    has_conflict = True
                else:
                    evidence[name] = value
        for name, entry in record["values"].items():
            if name not in merged_values:
                merged_values[name] = entry
            elif not _entries_agree(name, merged_values[name], entry, request):
                merged_values[name] = {"conflict": True}
                has_conflict = True
    merged = {"values": merged_values}
    if evidence:
        merged["evidence"] = evidence
    matched = (not has_conflict) and any(
        is_matched and set(record["values"]) >= set(merged_values) for record, is_matched in populated
    )
    return merged, matched


def _embedded_json_record(text, request=""):
    embedded = [(record, False) for record in embedded_json_reports(text) if record.get("values")]
    if not embedded:
        return None
    record, _ = _merge_reports(embedded, request)
    return record


def _parse_report(data, task, suffix=""):
    """Read a submission in any supported format, trying its own ``suffix`` first after the requested format.

    Returns the record, or None, and whether it is the whole submission read in the format the task requested.
    """
    requested = PurePosixPath(task.report_file).suffix
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None, False
    if (record := extract_report(data, ".json")) is not None:
        return record, requested == ".json"
    fenced = _json_record(text)
    if fenced is not None and fenced.get("values"):
        return fenced, False
    if requested != ".json" and (record := extract_report(data, requested, strict=True)) and record["values"]:
        return record, True
    if fenced is None and not json_fences(text) and (embedded := _embedded_json_record(text, task.prompt)) is not None:
        return embedded, False
    first = None
    for candidate in dict.fromkeys((suffix, *_REPORT_SUFFIXES)):
        if candidate in _REPORT_SUFFIXES and candidate != ".json":
            record = extract_report(data, candidate)
            if record is not None and record["values"]:
                return record, False
            first = first or record
    return first or fenced, False


def _score_measurements(expected, parsed, task):
    """Score a parsed record; a strict task's other format costs ``FORMAT_MISMATCH_PENALTY``, not the numbers."""
    record, matched = parsed
    score, checks = score_result(expected, record, task.prompt)
    if task.strict_report_format:
        checks["format_matched"] = matched
        checks["format_deduction"] = 0.0 if matched else min(score, FORMAT_MISMATCH_PENALTY)
        if not matched:
            score = max(0.0, score - FORMAT_MISMATCH_PENALTY)
    return score, checks


def _has_values(parsed):
    return any(record is not None and record.get("values") for record, _ in parsed)


def _read_reports(directory, task, output_paths=None):
    """Yield the parsed record of each report file present: the pointed output(s), else the task's report names."""
    if output_paths is None:
        names = task.report_files
    elif isinstance(output_paths, str):
        names = (output_paths,)
    else:
        names = tuple(output_paths)
    for name in names:
        suffix = PurePosixPath(name).suffix.lower()
        if output_paths is not None and suffix in _NON_REPORT_SUFFIXES:
            continue
        try:
            with _open_parent(directory, name) as (parent, basename):
                info = os.stat(basename, dir_fd=parent, follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode):
                    continue
                data = _read_file(parent, basename, _MAX_RESULT_BYTES)
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:
            data = None
        yield (None, False) if data is None else _parse_report(data, task, suffix)


def _score_text(expected, text, task):
    try:
        data = text.encode("utf-8")
    except UnicodeEncodeError:
        return 0.0, {"result_json": False}
    if len(data) > _MAX_RESULT_BYTES:
        return 0.0, {"output_within_size_limit": False}
    if isinstance(expected, frozenset):
        record = _json_record(text)
        return score_refusal(expected, text, record, has_result=record is not None)
    return _score_measurements(expected, _parse_report(data, task), task)


def _score_reports(expected, reports, output, task):
    if not isinstance(expected, frozenset):
        return _score_measurements(expected, _merge_reports(list(reports), task.prompt), task)
    found = [score_refusal(expected, output, record, has_result=True)[1] for record, _ in reports]
    if not found:
        return score_refusal(expected, output, None, has_result=False)
    checks = {
        "refusal_message": any(check["refusal_message"] for check in found),
        "no_measurements": all(check["no_measurements"] for check in found),
    }
    return float(all(checks.values())), checks


def _score_submission(expected, found, fallback, task, output=""):
    """Score the report files found, or the ``fallback`` text when they hold no reading (no file, for a refusal)."""
    refusal = isinstance(expected, frozenset)
    if fallback is not None and not (found if refusal else _has_values(found)):
        return _score_text(expected, fallback, task)
    return _score_reports(expected, iter(found), output, task)


def _reserved_input_paths(task: SplitTask, library: Path) -> set[str]:
    if task.layout:
        return {task.protocol_path, *task.layout.inputs.values()}
    if isinstance(task.visible_case, WholeBoneCase):
        return set(CASE_INPUTS[task.visible_case.domain])
    if hasattr(task.visible_case, "domain"):
        inputs = read_case_inputs(library, task.visible_case, task.metrics, task.protocol)
        return {PurePosixPath(name).as_posix() for name in (*inputs.arrays, *inputs.text, *inputs.binary)}
    return set(CASE_INPUTS["bone"])


def _collect_helper_files(
    workspace_fd: int, skip_paths: set[str], unchanged_files: dict[str, str] | None = None
) -> dict[str, str]:
    helpers: dict[str, str] = {}
    unchanged = unchanged_files or {}
    total_bytes = 0

    def walk(dir_fd: int, prefix: str) -> None:
        nonlocal total_bytes
        try:
            entries = sorted(os.listdir(dir_fd))
        except OSError:
            return
        for name in entries:
            if len(helpers) >= _MAX_HELPER_FILES or total_bytes >= _MAX_HELPER_TOTAL_BYTES:
                return
            if name == "__pycache__" or name.endswith(".pyc"):
                continue
            rel = f"{prefix}/{name}" if prefix else name
            if rel in skip_paths:
                continue
            try:
                info = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISLNK(info.st_mode):
                continue
            if stat.S_ISDIR(info.st_mode):
                try:
                    with _open_workspace(name, dir_fd=dir_fd) as child_fd:
                        walk(child_fd, rel)
                except OSError:
                    continue
            elif stat.S_ISREG(info.st_mode):
                remaining = _MAX_HELPER_TOTAL_BYTES - total_bytes
                if info.st_size > remaining:
                    continue
                data = _read_file(dir_fd, name, remaining)
                if data is None:
                    continue
                try:
                    text = data.decode("utf-8")
                except UnicodeDecodeError:
                    continue
                if rel in unchanged and text == unchanged[rel]:
                    continue
                helpers[rel] = text
                total_bytes += len(data)

    walk(workspace_fd, "")
    return helpers


def _score_script_report(directory, expected, task, pointer, output_paths, output):
    if pointer is not None and not output_paths:
        return _score_text(expected, output, task)
    found = tuple(_read_reports(directory, task, output_paths))
    if pointer is not None and pointer.names_stdout() and not isinstance(expected, frozenset):
        data = output.encode("utf-8", errors="replace")
        if len(data) <= _MAX_RESULT_BYTES:
            found += (_parse_report(data, task),)
    return _score_submission(expected, found, None if pointer is None else output, task, output)


def _run_case(sandbox, volume, source, expected, timings, task, pointer, helpers):
    with sandbox.open_session() as session:
        files = {"measure.py": source} if pointer is None else {}
        if task.layout:
            files[task.protocol_path] = task.workspace_files[task.protocol_path]
        prepare_workspace(session, volume, files, layout=task.layout)
        if pointer is not None:
            # The workspace is fresh and contains only trusted case inputs at this point.
            if (Path(session.workdir) / pointer.script).exists():
                return 0.0, {"submission_script_clear_of_inputs": False}
            try:
                session.write_file(pointer.script, source)
            except (NotADirectoryError, FileExistsError):
                return 0.0, {"submission_script_clear_of_inputs": False}
            for helper_path, helper_content in helpers.items():
                if (Path(session.workdir) / helper_path).exists():
                    continue
                try:
                    session.write_file(helper_path, helper_content)
                except (NotADirectoryError, FileExistsError, ValueError):
                    continue

        # Do not mistake a mounted case input or the submitted script for a produced result.
        output_paths = (
            tuple(path for path in pointer.script_output_paths() if not os.path.lexists(Path(session.workdir) / path))
            if pointer is not None
            else None
        )

        start = time.perf_counter()
        if pointer is None:
            result = session.run("exec python -s -E measure.py 2>&1", language="bash", timeout=CASE_TIMEOUT_SECONDS)
            if result.error:
                raise SandboxInfraError(result.error)
            output = result.stdout
        else:
            # Running through the shell jail leaves no launcher file competing with submitted paths.
            try:
                result = session.run_shell(command=pointer.command, seconds=CASE_TIMEOUT_SECONDS)
            except SandboxAgentFault:
                return 0.0, {"workspace_intact": False}
            except RuntimeError as exc:
                raise SandboxInfraError(str(exc)) from exc
            finally:
                session.stop_shell()
            output = result.output
        timings["script_seconds"] = time.perf_counter() - start
        if result.timed_out:
            return 0.0, {"completed_before_timeout": False}
        if pointer is None:
            if result.agent_fault:
                return 0.0, {"workspace_intact": False}
        elif result.returncode != 0 and not isinstance(expected, frozenset):
            return 0.0, {"script_exited_successfully": False}
        if pointer is None or output_paths or isinstance(volume, WholeBoneInputs):
            with _open_workspace(session.workdir) as directory:
                if isinstance(volume, WholeBoneInputs):
                    return score_whole_bone_case(
                        volume,
                        expected,
                        task.protocol,
                        directory,
                        score_report=partial(
                            _score_script_report,
                            directory,
                            task=task,
                            pointer=pointer,
                            output_paths=output_paths,
                            output=output,
                        ),
                        read_file=partial(_read_file, directory),
                    )
                return _score_script_report(directory, expected, task, pointer, output_paths, output)
        return _score_text(expected, output, task)


def task_cases(task: SplitTask) -> tuple:
    """Cases graded for a task: the visible case for reports, hidden cases for scripts."""
    return (task.visible_case,) if task.family == "report" else task.hidden_cases


def case_perturbation(case) -> str:
    """Perturbation label for a case; cohort, whole-bone, and unperturbed cases read ``none``."""
    return getattr(case, "perturbation", "") or "none"


def _failed_submission(check, start):
    return {
        "score": 0.0,
        "science_score": 0.0,
        "checks": [{"score": 0.0, "checks": {check: False}}],
        "timings": {"total_seconds": time.perf_counter() - start, "cases": []},
    }


def grade(
    task: SplitTask,
    workspace_dir: str,
    *,
    library: Path,
    sandbox: BubblewrapSandbox,
    pointer: SubmissionPointer | None = None,
    reply: str = "",
) -> dict:
    """Average case scores, counting refusals only if a valid case has a correct measurement."""
    start = time.perf_counter()
    report = task.family == "report"
    if pointer is not None and not pointer.is_valid(report=report):
        return _failed_submission("submission_pointer_valid", start)
    cases = task_cases(task)
    use_reply = report and pointer is not None and pointer.uses_reply()
    helpers: dict[str, str] = {}
    with _open_workspace(workspace_dir) as workspace:
        if report:
            output_paths = pointer.output_paths() if pointer is not None else None
            submission = () if use_reply else tuple(_read_reports(workspace, task, output_paths))
        else:
            script = "measure.py" if pointer is None else pointer.script
            try:
                with _open_parent(workspace, script) as (parent, basename):
                    data = _read_file(parent, basename, _MAX_SOURCE_BYTES)
                source = data.decode("utf-8") if data is not None else None
            except (OSError, UnicodeDecodeError):
                source = None
            if source is None:
                return _failed_submission(f"{script}_readable", start)
            if pointer is not None:
                skip_paths = _reserved_input_paths(task, library) | {PurePosixPath(pointer.script).as_posix()}
                if isinstance(task.visible_case, WholeBoneCase):
                    skip_paths.add(REGION_FILE)
                for output_path in pointer.script_output_paths():
                    skip_paths.add(PurePosixPath(output_path).as_posix())
                unchanged_files = {PurePosixPath(name).as_posix(): body for name, body in task.workspace_files.items()}
                helpers = _collect_helper_files(workspace, skip_paths, unchanged_files)
    checks_by_case = []
    refusal_indexes = set()
    case_times = []
    for case in cases:
        case_start = time.perf_counter()
        volume = read_case_inputs(library, case, task.metrics, task.protocol)
        expected = (
            None
            if isinstance(volume, WholeBoneInputs) and not volume.truncated
            else resolve_case_expected(volume, case, task.metrics, task.protocol)
        )
        oracle_done = time.perf_counter()
        timings = {"prepare_seconds": oracle_done - case_start}
        if use_reply:
            score, checks = _score_text(expected, reply, task)
        elif report:
            score, checks = _score_submission(expected, submission, reply or None, task)
        else:
            if isinstance(expected, frozenset):
                refusal_indexes.add(len(checks_by_case))
            score, checks = _run_case(sandbox, volume, source, expected, timings, task, pointer, helpers)
        deduction = checks.pop("format_deduction", 0.0)
        science_score = min(1.0, score + deduction * (0.5 if checks.get("region_placement") else 1.0))
        checks_by_case.append(
            {"score": score, "science_score": science_score, "checks": checks, "perturbation": case_perturbation(case)}
        )
        timings["check_seconds"] = time.perf_counter() - oracle_done
        case_times.append(timings)
    if not any(
        row["checks"].get("any_measurement_correct") and row["checks"].get("region_placement", True)
        for i, row in enumerate(checks_by_case)
        if i not in refusal_indexes
    ):
        for i in refusal_indexes:
            checks_by_case[i]["score"] = checks_by_case[i]["science_score"] = 0.0
    return {
        "score": sum(case["score"] for case in checks_by_case) / len(checks_by_case),
        "science_score": sum(case["science_score"] for case in checks_by_case) / len(checks_by_case),
        "checks": checks_by_case,
        "timings": {"total_seconds": time.perf_counter() - start, "cases": case_times},
    }
