"""Pi’s coding tools and prompt, backed by a Bubblewrap session."""

# Ported from badlogic/pi-mono at 647b873adc4a744148df2f1970decaa2459dd32c.
# MIT License
#
# Copyright (c) 2026 Earendil Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
import io
import json
import math
import posixpath
import re
import shlex
import unicodedata
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from uuid import uuid4

from PIL import Image, ImageOps

from halo.config_validation import require_int
from halo.environments.episodes.content import MessageContent, build_image_part
from halo.environments.sandbox.base import SANDBOX_DEFAULT_TIMEOUT, SandboxSession
from halo.environments.sandbox.bubblewrap import BubblewrapSession
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter
from halo.environments.tools.pi_managed_bash import BASH_SNIPPET, MANAGE_SNIPPET, build_managed_bash_tools
from halo.environments.tools.pi_search import GREP_MAX_LINE_LENGTH, PI_MAX_OUTPUT_BYTES

_MAX_LINES = 2000
_IMAGE_READ_BYTES = 16 * 1024**2
_IMAGE_SOURCE_PIXELS = 16 * 1024**2
_PI_IMAGE_MAX_EDGE = 1024
_IMAGE_FILE_SUFFIXES = {".png", ".jpg", ".jpeg"}
_MAX_TIMEOUT_SECONDS = 2_147_483_647 / 1000
_CWD = "/sandbox"
_SEARCH_SOURCE = Path(__file__).with_name("pi_search.py").read_text(encoding="utf-8")
_SEARCH_SNIPPETS = """
- grep: Search file contents for patterns (respects .gitignore)
- find: Find files by glob pattern (respects .gitignore)
- ls: List directory contents"""
_GLOB_DESCRIPTION = "e.g. 'src/**/*.ts'. Without '/', e.g. '*.ts', it matches file names at any depth"
_SIZE_KB = PI_MAX_OUTPUT_BYTES // 1024
_GREP_LIMIT = 100
_FIND_LIMIT = 1000
_LS_LIMIT = 500
_FUZZY_CHARS = str.maketrans(
    {
        **dict.fromkeys("‘’‚‛", "'"),
        **dict.fromkeys("“”„‟", '"'),
        **dict.fromkeys("‐‑‒–—−", "-"),
        **dict.fromkeys("\u00a0\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000", " "),
    }
)

_PROMPT = """You are a coding assistant running inside pi, a coding agent harness. Help users inspect files, run commands, and modify code.

<tools>
- read: Read file contents
- bash: Execute bash commands (ls, grep, find, etc.)
- edit: Make precise file edits with exact text replacement, including multiple disjoint edits in one call
- write: Create or overwrite files
</tools>

<rules>
- Use bash for file operations like ls, rg, find
- Use read to examine files instead of cat or sed.
- Use edit for targeted changes. Batch changes to one file in a single call.
- Each edits[].oldText must exactly and uniquely match the original file. Keep matches short and non-overlapping; merge nearby changes without including large unchanged regions.
- Use write only for new files or complete rewrites.
- Be concise in your responses
- Show file paths clearly when working with files
</rules>"""


def verify_pi_search(session: BubblewrapSession) -> None:
    """Raise unless the in-jail search program runs in the episode shell."""
    probe = shlex.join(["python3", "-I", "-S", "-c", _SEARCH_SOURCE, "ls", json.dumps({"path": ".", "limit": 1})])
    result = session.run_shell(command=probe, seconds=SANDBOX_DEFAULT_TIMEOUT)
    if result.timed_out or result.returncode:
        detail = "timed out" if result.timed_out else result.output.strip() or f"exit code {result.returncode}"
        raise SandboxInfraError(f"Pi search needs working python3 in the Bubblewrap shell: {detail}")


def build_pi_system_prompt(cwd: str = _CWD, *, include_search: bool = False, managed_bash: bool = False) -> str:
    """Pi's default prompt without host docs, project instructions or session metadata."""
    prompt = _PROMPT
    if managed_bash:
        prompt = prompt.replace(
            "- bash: Execute bash commands (ls, grep, find, etc.)",
            f"- bash: {BASH_SNIPPET}\n- bash_manage: {MANAGE_SNIPPET}",
        )
    if include_search:
        prompt = prompt.replace("\n</tools>", f"{_SEARCH_SNIPPETS}\n</tools>").replace(
            "- Use bash for file operations like ls, rg, find\n", ""
        )
    return f"{prompt}\n\n<cwd>\n{cwd}\n</cwd>"


def _workspace_path(path: str, cwd: str, *, allow_root: bool = False) -> str:
    path = path.removeprefix("@")
    if allow_root and path == cwd:
        return "."
    if path.startswith(cwd + "/"):
        path = path[len(cwd) + 1 :]
    relative = str(PurePosixPath(path))
    if allow_root and relative == ".":
        return relative
    SandboxSession.reject_unsafe_path(path)
    SandboxSession.reject_unsafe_path(relative)
    return relative


def _format_size(size: int) -> str:
    if size < 1024:
        return f"{size}B"
    if size < 1024**2:
        return f"{size / 1024:.1f}KB"
    return f"{size / 1024**2:.1f}MB"


def _is_number(value: object) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


@dataclass(frozen=True)
class _OutputSlice:
    text: str
    lines: int
    by: str | None = None
    partial: bool = False


def _fit_output(text: str, *, tail: bool = False) -> _OutputSlice:
    total_lines = text.count("\n") + int(bool(text) and not text.endswith("\n"))
    if total_lines <= _MAX_LINES and len(text.encode()) <= PI_MAX_OUTPUT_BYTES:
        return _OutputSlice(text, total_lines)
    body = text.removesuffix("\n")
    # Keep at most the lines we might display, plus one remainder.
    lines = body.rsplit("\n", _MAX_LINES)[::-1] if tail else body.split("\n", _MAX_LINES)
    kept = []
    used = 0
    for line in lines[:_MAX_LINES]:
        remaining = PI_MAX_OUTPUT_BYTES - used - bool(kept)
        data = line.encode()
        if len(data) > remaining:
            if tail and (not kept or (line.strip() and not any(part.strip() for part in kept) and remaining > 0)):
                kept.append(data[-remaining:].decode(errors="ignore"))
                return _OutputSlice("\n".join(reversed(kept)), len(kept), "bytes", partial=True)
            return _OutputSlice("\n".join(reversed(kept) if tail else kept), len(kept), "bytes")
        used += len(data) + bool(kept)
        kept.append(line)
    return _OutputSlice("\n".join(reversed(kept) if tail else kept), len(kept), "lines")


def _read_text(text: str, path: str, offset: int | float, limit: int | float | None) -> str:
    if not _is_number(offset) or (limit is not None and not _is_number(limit)):
        raise ValueError("offset and limit must be finite numbers")
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")
    start = max(0, int(offset - 1))
    lines = text.split("\n")
    total = len(lines)
    if start >= total:
        raise ValueError(f"Offset {offset} is beyond end of file ({total} lines total)")
    end = total if limit is None else min(total, start + int(limit))
    selected = _fit_output("\n".join(lines[start:end]))
    if selected.by and not selected.lines:
        size = _format_size(len(lines[start].encode()))
        return (
            f"[Line {start + 1} is {size}, exceeds {_format_size(PI_MAX_OUTPUT_BYTES)} limit. "
            f"Use bash: sed -n '{start + 1}p' {path} | head -c {PI_MAX_OUTPUT_BYTES}]"
        )
    if selected.by:
        end = start + selected.lines
        suffix = f" ({_format_size(PI_MAX_OUTPUT_BYTES)} limit)" if selected.by == "bytes" else ""
        return f"{selected.text}\n\n[Showing lines {start + 1}-{end} of {total}{suffix}. Use offset={end + 1} to continue.]"
    if end < total:
        return f"{selected.text}\n\n[{total - end} more lines in file. Use offset={end + 1} to continue.]"
    return selected.text


def _normalize_endings(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _normalize_for_fuzzy_match(text: str) -> str:
    return "\n".join(line.rstrip() for line in unicodedata.normalize("NFKC", text).split("\n")).translate(_FUZZY_CHARS)


def _is_replacement(value: object) -> bool:
    return isinstance(value, dict) and all(isinstance(value.get(key), str) for key in ("oldText", "newText"))


def _resolve_edits(edits: object) -> list[tuple[str, str]]:
    if isinstance(edits, str):
        with suppress(json.JSONDecodeError):
            edits = json.loads(edits)
    if _is_replacement(edits):
        edits = [edits]
    if not isinstance(edits, list) or not edits:
        raise ValueError("Edit tool input is invalid. edits must contain at least one replacement.")
    if not all(_is_replacement(edit) for edit in edits):
        raise ValueError("Edit tool input is invalid. Each edit must have oldText and newText strings.")
    return [(_normalize_endings(edit["oldText"]), _normalize_endings(edit["newText"])) for edit in edits]


@dataclass(frozen=True)
class _Replacement:
    start: int
    end: int
    text: str
    index: int = 0


def _splice(text: str, replacements: list[_Replacement], *, offset: int = 0) -> str:
    pieces = []
    previous = 0
    for item in replacements:
        pieces.extend((text[previous : item.start - offset], item.text))
        previous = item.end - offset
    return "".join([*pieces, text[previous:]])


def _widen_fuzzy_edits(original: str, base: str, replacements: list[_Replacement]) -> list[_Replacement]:
    """Normalize only lines touched by a fuzzy edit, with ranges from the matches, not a line diff."""
    base_starts = [0, *(m.end() for m in re.finditer("\n", base)), len(base)]
    old_starts = [0, *(m.end() for m in re.finditer("\n", original)), len(original)]
    groups = []
    for item in replacements:
        start = bisect_right(base_starts, item.start) - 1
        end = max(start + 1, bisect_left(base_starts, item.end))
        if start >= len(base_starts) - 1:
            raise ValueError("Replacement range is outside the base content.")
        if groups and start < groups[-1][1]:
            before, after, items = groups[-1]
            items.append(item)
            groups[-1] = (before, max(after, end), items)
        else:
            groups.append((start, end, [item]))
    return [
        _Replacement(
            old_starts[start],
            old_starts[end],
            _splice(base[base_starts[start] : base_starts[end]], items, offset=base_starts[start]),
        )
        for start, end, items in groups
    ]


def _preserve_endings(original: str, replacements: list[_Replacement]) -> str:
    normalized_crlf = [m.start() - i for i, m in enumerate(re.finditer("\r\n", original))]
    new = []
    for item in replacements:
        start = item.start + bisect_left(normalized_crlf, item.start)
        end = item.end + bisect_left(normalized_crlf, item.end)
        newline = original.find("\n", start)
        if newline == -1:
            newline = original.rfind("\n", 0, start)
        ending = "\r\n" if newline > 0 and original[newline - 1] == "\r" else "\n"
        if newline == -1:
            ending = "\r"
        new.append(_Replacement(start, end, item.text.replace("\n", ending)))
    return _splice(original, new)


def _edit_text(original: str, path: str, edits: list[tuple[str, str]]) -> str:
    single = len(edits) == 1
    for index, (old, _) in enumerate(edits):
        if not old:
            label = "oldText" if single else f"edits[{index}].oldText"
            raise ValueError(f"{label} must not be empty in {path}.")
    bom = "\ufeff" if original.startswith("\ufeff") else ""
    original = original.removeprefix(bom)
    content = _normalize_endings(original)
    fuzzy = _normalize_for_fuzzy_match(content)
    needles = [_normalize_for_fuzzy_match(old) for old, _ in edits]
    use_fuzzy = any(old not in content and needle in fuzzy for (old, _), needle in zip(edits, needles, strict=True))
    base = fuzzy if use_fuzzy else content
    replacements = []
    for index, ((old, new), needle) in enumerate(zip(edits, needles, strict=True)):
        match = old if old in base else needle if use_fuzzy else old
        at = base.find(match)
        if at < 0:
            message = (
                f"Could not find the exact text in {path}. The old text must match exactly including all whitespace and newlines."
                if single
                else f"Could not find edits[{index}] in {path}. The oldText must match exactly including all whitespace and newlines."
            )
            raise ValueError(message)
        count = fuzzy.count(needle) if needle else max(0, len(fuzzy) - 1)
        if count > 1:
            problem = "the text" if single else f"edits[{index}]"
            subject = "The text" if single else "Each oldText"
            raise ValueError(
                f"Found {count} occurrences of {problem} in {path}. {subject} must be unique. Please provide more context to make it unique."
            )
        replacements.append(_Replacement(at, at + len(match), new, index))
    replacements.sort(key=lambda edit: edit.start)
    for left, right in zip(replacements, replacements[1:], strict=False):
        if left.end > right.start:
            raise ValueError(
                f"edits[{left.index}] and edits[{right.index}] overlap in {path}. Merge them into one edit or target disjoint regions."
            )
    if use_fuzzy:
        replacements = _widen_fuzzy_edits(content, base, replacements)
    updated = _splice(content, replacements)
    if updated == content:
        detail = (
            "The replacement produced identical content. This might indicate an issue with special characters or the text not existing as expected."
            if single
            else "The replacements produced identical content."
        )
        raise ValueError(f"No changes made to {path}. {detail}")
    return bom + (updated if original == content else _preserve_endings(original, replacements))


def _bash_output(output: str, log: str) -> str:
    shown = _fit_output(output, tail=True)
    if not shown.by:
        return output
    full = f"Full output: {log}"
    end = output.count("\n") + int(not output.endswith("\n"))
    start = end - shown.lines + 1
    if shown.partial:
        size = _format_size(len(output.removesuffix("\n").rsplit("\n", 1)[-1].encode()))
        return f"{shown.text}\n\n[Showing last {_format_size(len(shown.text.encode()))} of line {start} (line is {size}). {full}]"
    suffix = f" ({_format_size(PI_MAX_OUTPUT_BYTES)} limit)" if shown.by == "bytes" else ""
    return f"{shown.text}\n\n[Showing lines {start}-{end} of {end}{suffix}. {full}]"


def _read_image(data: bytes, max_edge: int) -> MessageContent:
    with Image.open(io.BytesIO(data), formats=("PNG", "JPEG")) as original:
        if original.width * original.height > _IMAGE_SOURCE_PIXELS:
            raise ValueError(f"Image exceeds {_IMAGE_SOURCE_PIXELS:,} source pixels; resize it before reading")
        image = ImageOps.exif_transpose(original).convert("RGB")
        image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        with io.BytesIO() as encoded:
            image.save(encoded, original.format)
            part = build_image_part(encoded.getvalue())
        mime = Image.MIME[original.format]
    return [{"type": "text", "text": f"Read image file [{mime}]"}, part]


def build_pi_tools(
    session_getter: Callable[[], BubblewrapSession | None],
    *,
    cwd: str = _CWD,
    include_search: bool = False,
    managed_bash: bool = False,
    image_max_edge: int = _PI_IMAGE_MAX_EDGE,
) -> NativeToolRegistry:
    """Bind pi's default tools and optional search tools to the active episode shell jail."""
    require_int("pi read", ge=1, image_max_edge=image_max_edge)

    def require_session() -> BubblewrapSession:
        session = session_getter()
        if session is None:
            raise SandboxInfraError("no active sandbox session for this episode")
        return session

    def read(path: str, offset: int | float = 1, limit: int | float | None = None) -> MessageContent:
        relative = _workspace_path(path, cwd)
        session = require_session()
        if PurePosixPath(relative).suffix.lower() in _IMAGE_FILE_SUFFIXES:
            data = session.read_file_bytes(relative, _IMAGE_READ_BYTES)
            if data is not None:
                return _read_image(data, image_max_edge)
            content = None
        else:
            content = session.read_file(relative)
        if content is None:
            raise FileNotFoundError(f"ENOENT: no such file or directory, access '{posixpath.join(cwd, relative)}'")
        return _read_text(content, path, offset, limit)

    def bash(command: str, timeout: int | float | None = None) -> str:
        if timeout is not None and (not _is_number(timeout) or timeout <= 0):
            raise ValueError("Invalid timeout: must be a finite number of seconds")
        if timeout is not None and timeout > _MAX_TIMEOUT_SECONDS:
            raise ValueError(f"Invalid timeout: maximum is {_MAX_TIMEOUT_SECONDS} seconds")
        path = f"pi-bash-{uuid4().hex}.log"
        log = posixpath.join(cwd, path)
        result = require_session().run_shell(
            command=command,
            seconds=timeout,
            log=path,
            max_bytes=PI_MAX_OUTPUT_BYTES,
            max_lines=_MAX_LINES,
        )
        output = _bash_output(result.output, log)
        if result.timed_out:
            status = f"Command timed out after {str(timeout).removesuffix('.0')} seconds"
        elif result.returncode:
            status = result.cpu_limit_message or f"Command exited with code {result.returncode}"
            output = output or "(no output)"
        else:
            return output or "(no output)"
        raise RuntimeError(f"{output}\n\n{status}" if output else status)

    def search(tool: str, path: str | None, limit: int | float, **options) -> str:
        if not _is_number(limit):
            raise ValueError("limit must be a finite number")
        # A directory query can name the workspace itself, unlike a file read/write.
        relative = _workspace_path(path or ".", cwd, allow_root=True)
        payload = json.dumps({"path": relative, "limit": max(1, math.floor(limit)), **options})
        command = shlex.join(["python3", "-I", "-S", "-c", _SEARCH_SOURCE, tool, payload])
        result = require_session().run_shell(command=command, seconds=SANDBOX_DEFAULT_TIMEOUT)
        if result.timed_out:
            raise RuntimeError(f"{tool} timed out after {SANDBOX_DEFAULT_TIMEOUT:g} seconds")
        if result.returncode:
            raise RuntimeError(result.output.strip() or f"{tool} exited with code {result.returncode}")
        return result.output

    def grep(
        pattern: str,
        path: str | None = None,
        glob: str = "",
        ignoreCase: bool = False,
        literal: bool = False,
        context: int | float = 0,
        limit: int | float = _GREP_LIMIT,
    ) -> str:
        if not _is_number(context):
            raise ValueError("context must be a finite number")
        return search(
            "grep",
            path,
            limit,
            pattern=pattern,
            glob=glob,
            ignore_case=ignoreCase,
            literal=literal,
            context=max(0, min(math.floor(context), 2**53 - 1)),
        )

    def find(pattern: str, path: str | None = None, limit: int | float = _FIND_LIMIT) -> str:
        return search("find", path, limit, pattern=pattern)

    def ls(path: str | None = None, limit: int | float = _LS_LIMIT) -> str:
        return search("ls", path, limit)

    def edit(path: str, edits: object) -> str:
        replacements = _resolve_edits(edits)
        relative = _workspace_path(path, cwd)
        session = require_session()
        original = session.read_file(relative)
        if original is None:
            raise FileNotFoundError(f"Could not edit file: {path}. Error code: ENOENT.")
        session.write_file(relative, _edit_text(original, path, replacements))
        return f"Successfully replaced {len(replacements)} block(s) in {path}."

    def write(path: str, content: str) -> str:
        require_session().write_file(_workspace_path(path, cwd), content)
        return f"Successfully wrote to {path}"

    registry = NativeToolRegistry()
    registry.register(
        NativeTool(
            name="read",
            description=(
                "Read a text file or a PNG/JPEG image. "
                f"Text output is truncated to {_MAX_LINES} lines or {PI_MAX_OUTPUT_BYTES // 1024}KB "
                "(whichever is hit first). Use offset/limit for large text files. "
                "When you need the full text, continue with offset until complete."
            ),
            parameters=[
                ToolParameter("path", "string", "Path to the file to read (relative or absolute)"),
                ToolParameter("offset", "number", "Line number to start reading from (1-indexed)", required=False),
                ToolParameter("limit", "number", "Maximum number of lines to read", required=False),
            ],
            handler=read,
        )
    )
    if managed_bash:
        for tool in build_managed_bash_tools(require_session):
            registry.register(tool)
    else:
        registry.register(
            NativeTool(
                name="bash",
                description=(
                    f"Execute a bash command in the current working directory. Returns stdout and stderr. Output is truncated to last "
                    f"{_MAX_LINES} lines or {PI_MAX_OUTPUT_BYTES // 1024}KB (whichever is hit first). If truncated, full output is saved to a temp file. "
                    "Optionally provide a timeout in seconds."
                ),
                parameters=[
                    ToolParameter("command", "string", "Shell command to execute"),
                    ToolParameter(
                        "timeout",
                        "number",
                        "Timeout in seconds (optional, no default timeout)",
                        required=False,
                    ),
                ],
                handler=bash,
            )
        )
    edit_tool = NativeTool(
        name="edit",
        description=(
            "Edit a single file using exact text replacement. Every edits[].oldText must match a unique, non-overlapping "
            "region of the original file. If two changes affect the same block or nearby lines, merge them into one edit "
            "instead of emitting overlapping edits. Do not include large unchanged regions just to connect distant changes."
        ),
        parameters=[
            ToolParameter("path", "string", "Path to the file to edit (relative or absolute)"),
            ToolParameter(
                "edits",
                "array",
                "One or more targeted replacements. Each edit is matched against the original file, not incrementally. "
                "Do not include overlapping or nested edits. If two changes touch the same block or nearby lines, merge them into one edit instead.",
            ),
        ],
        handler=edit,
    )
    schema = edit_tool.to_openai_schema()["function"]["parameters"]
    schema["properties"]["edits"]["items"] = {
        "type": "object",
        "properties": {
            "oldText": {
                "type": "string",
                "description": (
                    "Exact text for one targeted replacement. It must be unique in the original file and "
                    "must not overlap with any other edits[].oldText in the same call."
                ),
            },
            "newText": {"type": "string", "description": "Replacement text for this targeted edit."},
        },
        "required": ["oldText", "newText"],
    }
    edit_tool.input_schema = schema
    registry.register(edit_tool)
    registry.register(
        NativeTool(
            name="write",
            description=(
                "Write content to a file. Creates the file if it doesn't exist, overwrites if it does. Automatically creates parent directories."
            ),
            parameters=[
                ToolParameter("path", "string", "Path to the file to write (relative or absolute)"),
                ToolParameter("content", "string", "Content to write to the file"),
            ],
            handler=write,
        )
    )
    if include_search:
        registry.register(
            NativeTool(
                name="grep",
                description=(
                    "Search file contents for a pattern. Returns matching lines with file paths and line numbers. "
                    f"Respects .gitignore. Output is truncated to {_GREP_LIMIT} matches or {_SIZE_KB}KB "
                    f"(whichever is hit first). Long lines are truncated to {GREP_MAX_LINE_LENGTH} chars."
                ),
                parameters=[
                    ToolParameter("pattern", "string", "Search pattern (regex or literal string)"),
                    ToolParameter(
                        "path", "string", "Directory or file to search (default: current directory)", required=False
                    ),
                    ToolParameter(
                        "glob",
                        "string",
                        f"Filter files by glob pattern relative to path, {_GLOB_DESCRIPTION}",
                        required=False,
                    ),
                    ToolParameter("ignoreCase", "boolean", "Case-insensitive search (default: false)", required=False),
                    ToolParameter(
                        "literal",
                        "boolean",
                        "Treat pattern as literal string instead of regex (default: false)",
                        required=False,
                    ),
                    ToolParameter(
                        "context",
                        "number",
                        "Number of lines to show before and after each match (default: 0)",
                        required=False,
                    ),
                    ToolParameter(
                        "limit",
                        "number",
                        f"Maximum number of matches to return (default: {_GREP_LIMIT})",
                        required=False,
                    ),
                ],
                handler=grep,
            )
        )
        registry.register(
            NativeTool(
                name="find",
                description=(
                    "Search for files by glob pattern. Returns matching file paths relative to the search directory. "
                    f"Respects .gitignore. Output is truncated to {_FIND_LIMIT} results or {_SIZE_KB}KB (whichever is hit first)."
                ),
                parameters=[
                    ToolParameter(
                        "pattern", "string", f"Glob pattern relative to the search directory, {_GLOB_DESCRIPTION}"
                    ),
                    ToolParameter(
                        "path", "string", "Directory to search in (default: current directory)", required=False
                    ),
                    ToolParameter(
                        "limit", "number", f"Maximum number of results (default: {_FIND_LIMIT})", required=False
                    ),
                ],
                handler=find,
            )
        )
        registry.register(
            NativeTool(
                name="ls",
                description=(
                    "List directory contents. Returns entries sorted alphabetically, with '/' suffix for directories. "
                    f"Includes dotfiles. Output is truncated to {_LS_LIMIT} entries or {_SIZE_KB}KB (whichever is hit first)."
                ),
                parameters=[
                    ToolParameter("path", "string", "Directory to list (default: current directory)", required=False),
                    ToolParameter(
                        "limit",
                        "number",
                        f"Maximum number of entries to return (default: {_LS_LIMIT})",
                        required=False,
                    ),
                ],
                handler=ls,
            )
        )
    return registry
