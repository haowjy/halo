"""Artifact locations returned after a request-only morphometry task."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath

from halo.environments.sandbox.base import SandboxSession

_FENCES = re.compile(r"^[ \t]*```([^\n]*)\n(.*?)^[ \t]*```[ \t]*\r?$", re.MULTILINE | re.DOTALL)
_FOLLOW_UPS = (
    "Thanks. Where should I look for your result?",
    "Before we wrap up, could you point me to your result?",
    "Could you tell me where to find the finished work?",
    "One last thing: where can I find your result?",
)
_SCRIPT_FIELDS = {
    "script": "<relative path>",
    "command": "<command to run from the workspace>",
    "output": "<file the command writes, or stdout if it prints the result>",
}
_REPORT_FIELDS = {"output": "<relative path or reply>"}
ACCEPTED_POINTER_STATUSES = frozenset({"ok", "retried_ok"})


_MAX_TEXT_BYTES = 4096
_MAX_PATH_BYTES = 4096
_MAX_SEGMENT_BYTES = 255
_NOT_PATH = re.compile(r"[\x00-\x1f\x7f:{}]")
_STDOUT_ALIASES = frozenset({"stdout", "standard output", "-"})
_PARENTHETICAL = re.compile(r"\(([^()]*)\)")
_PATH_SEPARATORS = re.compile(r"\s*(?:,|;|(?:\s+and\s+)|&)\s*", re.IGNORECASE)


def _is_text(value: object) -> bool:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        return False
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return len(encoded) <= _MAX_TEXT_BYTES


def _is_path(value: object) -> bool:
    # Pasted report text ("TV (mm^3): 1.2\n...", a dict literal) is not a path; rejecting it prompts a retry.
    if (
        not isinstance(value, str)
        or value != value.strip()
        or _NOT_PATH.search(value)
        or value.split("/")[-1] in ("", ".")
        or PureWindowsPath(value).is_absolute()
    ):
        return False
    try:
        encoded = value.encode("utf-8")
        if len(encoded) > _MAX_PATH_BYTES or any(
            len(part.encode("utf-8")) > _MAX_SEGMENT_BYTES for part in value.split("/")
        ):
            return False
        SandboxSession.reject_unsafe_path(value)
    except (UnicodeEncodeError, ValueError):
        return False
    return True


def _extract_output_targets(value: object) -> tuple[tuple[str, ...], bool] | None:
    """Parse one or more safe relative output paths (plus optional stdout mention), or None if invalid."""
    if isinstance(value, (list, tuple)):
        if not value or not all(isinstance(item, str) for item in value):
            return None
        paths: list[str] = []
        names_stdout = False
        for item in value:
            if item.strip().casefold() in _STDOUT_ALIASES:
                names_stdout = True
            elif _is_path(item):
                if item not in paths:
                    paths.append(item)
            else:
                return None
        return (tuple(paths), names_stdout) if (paths or names_stdout) else None
    if not isinstance(value, str) or not _is_text(value):
        return None
    if value.strip().casefold() in _STDOUT_ALIASES:
        return (), True
    if value != value.strip() or _NOT_PATH.search(value):
        return None
    if not _PATH_SEPARATORS.search(value) and not _PARENTHETICAL.search(value):
        return ((value,), False) if _is_path(value) else None
    names_stdout = any(
        re.search(r"\b(?:stdout|standard output)\b", note, re.IGNORECASE) for note in _PARENTHETICAL.findall(value)
    )
    cleaned = _PARENTHETICAL.sub("", value).strip()
    paths = []
    for raw_part in _PATH_SEPARATORS.split(cleaned):
        part = raw_part.strip().strip("\"'`")
        if not part:
            continue
        if part.casefold() in _STDOUT_ALIASES:
            names_stdout = True
        elif _is_path(part):
            if part not in paths:
                paths.append(part)
        else:
            return None
    return (tuple(paths), names_stdout) if (paths or names_stdout) else None


@dataclass(frozen=True)
class SubmissionPointer:
    script: str | None
    command: str | None
    output: str | tuple[str, ...]

    def __post_init__(self) -> None:
        if isinstance(self.output, list):
            object.__setattr__(self, "output", tuple(self.output))

    def output_paths(self) -> tuple[str, ...]:
        targets = _extract_output_targets(self.output)
        return targets[0] if targets is not None else ()

    def script_output_paths(self) -> tuple[str, ...]:
        return self.output_paths()

    def script_output_path(self) -> str | None:
        paths = self.output_paths()
        return paths[0] if len(paths) == 1 else None

    def names_stdout(self) -> bool:
        targets = _extract_output_targets(self.output)
        return targets[1] if targets is not None else False

    def uses_reply(self) -> bool:
        return isinstance(self.output, str) and self.output.strip().casefold() in {"reply", "chat"}

    def is_valid(self, *, report: bool) -> bool:
        if report:
            if self.uses_reply():
                return True
            targets = _extract_output_targets(self.output)
            return targets is not None and bool(targets[0])
        output_ok = (
            _extract_output_targets(self.output) is not None
            if isinstance(self.output, (list, tuple))
            else _is_text(self.output)
        )
        return output_ok and _is_path(self.script) and _is_text(self.command)

    def to_dict(self) -> dict[str, str | list[str] | None]:
        data = asdict(self)
        if isinstance(self.output, tuple):
            data["output"] = list(self.output)
        return data


def json_fences(text: str) -> list[str]:
    """Bodies of the JSON-labelled or unlabelled fences in ``text``, in order."""
    return [body for label, body in _FENCES.findall(text) if label.strip().casefold() in ("", "json")]


def parse_pointer(reply: str, family: str) -> SubmissionPointer | None:
    fenced = json_fences(reply)
    try:
        data = json.loads(fenced[-1] if fenced else reply)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict):
        return None
    report = family == "report"
    output = data.get("output")
    output_ok = isinstance(output, str) or (isinstance(output, list) and all(isinstance(item, str) for item in output))
    if not output_ok:
        return None
    if not report and not (isinstance(data.get("script"), str) and isinstance(data.get("command"), str)):
        return None
    pointer = SubmissionPointer(
        data.get("script") if not report else None,
        data.get("command") if not report else None,
        tuple(output) if isinstance(output, list) else output,
    )
    return pointer if pointer.is_valid(report=report) else None


def _pointer_block(family: str) -> str:
    hint = '\nUse "reply" if your previous reply contains the result.' if family == "report" else ""
    fields = _REPORT_FIELDS if family == "report" else _SCRIPT_FIELDS
    return f"{hint}\n\n```json\n{json.dumps(fields)}\n```"


def build_follow_up(task_id: str, family: str, contract: dict | None = None) -> str:
    # Sidecar metadata can vary the wording, but cannot add a requirement to the request.
    seed = json.dumps([task_id, contract], sort_keys=True)
    choice = int.from_bytes(hashlib.sha256(seed.encode()).digest(), "big") % len(_FOLLOW_UPS)
    return f"{_FOLLOW_UPS[choice]} Reply with a fenced JSON block using these fields:" + _pointer_block(family)


def build_retry(family: str) -> str:
    return "I couldn't read that pointer. Please send a fenced JSON block with non-empty strings:" + _pointer_block(
        family
    )


def load_delivery_contracts(path: Path) -> dict[str, dict]:
    contracts = {}
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                task_id = row.pop("task_id") if isinstance(row, dict) else None
                if not isinstance(task_id, str) or not task_id.strip() or task_id in contracts:
                    raise ValueError("expected a unique non-empty task_id")
            except (ValueError, KeyError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            contracts[task_id] = row
    return contracts
