#!/usr/bin/env python3
"""Multi-worker SciSWE-Bio rollout runner, offline pytest bundle grader, and Halo Offline GRPO exporter.

Modes:
  - `run`: Run multi-turn tool-use rollouts against an OpenAI-compatible vLLM server, grade each episode
    offline inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.1` (`--network none`), and stream
    resumable trajectories to `trajectories.jsonl` + `summary.json`.
  - `export`: Convert `trajectories.jsonl` to Halo Offline GRPO JSONL (`prompt`, `tools`,
    `reasoning_effort`, `completions`, `rewards`), matching `offline-grpo-r2-clean.jsonl` byte-for-byte
    with soft reasoning penalty (6k-20k tokens, max 0.08) gated strictly on science reward spread.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import fnmatch
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DEFAULT_TASKS_PATH = Path("sciswe_bio_work/sciswe_bio_v2_tasks.jsonl")
DEFAULT_REPOS_DIR = Path("sciswe_bio_work/repos")
DEFAULT_DOCKER_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.1"

MAX_TOOL_OUTPUT_CHARS = 8000
MAX_READ_LINES = 2000
MAX_GREP_LIMIT = 100
MAX_FIND_LIMIT = 1000
MAX_LS_LIMIT = 500
GREP_MAX_LINE_LENGTH = 500

REPO_DIR_OVERRIDES: dict[str, str] = {
    "huggingface/pytorch-image-models": "timm",
}

SYSTEM_PROMPT = """You are a scientific software engineer working in a local Python repository at /sandbox with no network access.

Available tools:
- read: Inspect text files with optional line offset and limit.
- edit: Apply exact, non-overlapping text replacements to a file.
- write: Create or overwrite files.
- bash: Execute shell commands (such as pytest and python) inside /sandbox.
- grep / find / ls: Search file contents, find files by glob, and list directories.

<cwd>
/sandbox
</cwd>"""

# Exact Pi OpenAI tool definitions for the 7 tools (read, bash, edit, write, grep, find, ls).
TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": (
                "Read a text file. Text output is truncated to 2000 lines or 8000 chars "
                "(whichever is hit first). Use offset/limit for large files."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"description": "Path to the file to read (relative or absolute)", "type": "string"},
                    "offset": {"description": "Line number to start reading from (1-indexed)", "type": "number"},
                    "limit": {"description": "Maximum number of lines to read", "type": "number"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Execute a shell command in /sandbox (no network access). Output is truncated to 8000 chars."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"description": "Shell command to execute", "type": "string"},
                    "timeout": {
                        "description": "Timeout in seconds (optional, default 30, max 120)",
                        "type": "number",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": (
                "Edit a single file using exact text replacement. Every edits[].oldText must match a unique, "
                "non-overlapping region of the original file. If two changes affect the same block or nearby "
                "lines, merge them into one edit instead of emitting overlapping edits. Do not include large "
                "unchanged regions just to connect distant changes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"description": "Path to the file to edit (relative or absolute)", "type": "string"},
                    "edits": {
                        "description": (
                            "One or more targeted replacements. Each edit is matched against the original file, "
                            "not incrementally. Do not include overlapping or nested edits."
                        ),
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "oldText": {
                                    "type": "string",
                                    "description": (
                                        "Exact text for one targeted replacement. It must be unique in the "
                                        "original file and must not overlap with any other edits[].oldText."
                                    ),
                                },
                                "newText": {
                                    "type": "string",
                                    "description": "Replacement text for this targeted edit.",
                                },
                            },
                            "required": ["oldText", "newText"],
                        },
                    },
                },
                "required": ["path", "edits"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": (
                "Write content to a file. Creates the file if it doesn't exist, overwrites if it does. "
                "Automatically creates parent directories."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"description": "Path to the file to write (relative or absolute)", "type": "string"},
                    "content": {"description": "Content to write to the file", "type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": (
                "Search file contents for a pattern. Returns matching lines with file paths and line numbers. "
                "Output is truncated to 100 matches or 8000 chars (whichever is hit first). Long lines are "
                "truncated to 500 chars."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"description": "Search pattern (regex or literal string)", "type": "string"},
                    "path": {
                        "description": "Directory or file to search (default: current directory)",
                        "type": "string",
                    },
                    "glob": {
                        "description": (
                            "Filter files by glob pattern relative to path, e.g. 'src/**/*.py'. "
                            "Without '/', e.g. '*.py', it matches file names at any depth"
                        ),
                        "type": "string",
                    },
                    "ignoreCase": {"description": "Case-insensitive search (default: false)", "type": "boolean"},
                    "literal": {
                        "description": "Treat pattern as literal string instead of regex (default: false)",
                        "type": "boolean",
                    },
                    "context": {
                        "description": "Number of lines to show before and after each match (default: 0)",
                        "type": "number",
                    },
                    "limit": {
                        "description": "Maximum number of matches to return (default: 100)",
                        "type": "number",
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find",
            "description": (
                "Search for files by glob pattern. Returns matching file paths relative to the search directory. "
                "Output is truncated to 1000 results or 8000 chars (whichever is hit first)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "description": (
                            "Glob pattern relative to the search directory, e.g. 'src/**/*.py'. "
                            "Without '/', e.g. '*.py', it matches file names at any depth"
                        ),
                        "type": "string",
                    },
                    "path": {"description": "Directory to search in (default: current directory)", "type": "string"},
                    "limit": {"description": "Maximum number of results (default: 1000)", "type": "number"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ls",
            "description": (
                "List directory contents. Returns entries sorted alphabetically, with '/' suffix for directories. "
                "Includes dotfiles. Output is truncated to 500 entries or 8000 chars (whichever is hit first)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"description": "Directory to list (default: current directory)", "type": "string"},
                    "limit": {"description": "Maximum number of entries to return (default: 500)", "type": "number"},
                },
                "required": [],
            },
        },
    },
]

_THINK_TAG_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.DOTALL)
_PATCH_PATH_RE = re.compile(r"^(?:---|\+\+\+)\s+(?:a/|b/)?([^\t\r\n]+)")
_IGNORE_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".tox", "node_modules"})


def truncate_output(text: str, max_chars: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    head = max_chars // 2 - 40
    tail = max_chars - head - 80
    omitted = len(text) - head - tail
    return f"{text[:head]}\n\n... [truncated {omitted} chars] ...\n\n{text[-tail:]}"


def resolve_repo_dir(repo: str, repos_dir: Path) -> Path:
    if repo in REPO_DIR_OVERRIDES:
        candidate = repos_dir / REPO_DIR_OVERRIDES[repo]
        if candidate.is_dir():
            return candidate
    short = repo.split("/")[-1]
    direct = repos_dir / short
    if direct.is_dir():
        return direct
    for p in repos_dir.iterdir():
        if p.is_dir() and p.name.lower() == short.lower():
            return p
    raise FileNotFoundError(f"Repository clone for {repo!r} not found under {repos_dir}")


def extract_base_workspace(repo_dir: Path, base_commit: str, dest_dir: Path) -> None:
    """Extract `git archive <base_commit>` cleanly into `dest_dir`."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive_proc = subprocess.Popen(
        ["git", "-C", str(repo_dir), "archive", base_commit],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    tar_proc = subprocess.Popen(
        ["tar", "-x", "-C", str(dest_dir)],
        stdin=archive_proc.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert archive_proc.stdout is not None
    archive_proc.stdout.close()
    _, tar_err = tar_proc.communicate()
    _, arc_err = archive_proc.communicate()
    if archive_proc.returncode != 0:
        raise RuntimeError(f"git archive {base_commit} failed in {repo_dir}: {arc_err.decode(errors='replace')}")
    if tar_proc.returncode != 0:
        raise RuntimeError(f"tar extract failed into {dest_dir}: {tar_err.decode(errors='replace')}")


def _patch_touched_paths(patch_text: str) -> list[str]:
    paths: list[str] = []
    seen: set[str] = set()
    for line in patch_text.splitlines():
        m = _PATCH_PATH_RE.match(line)
        if not m:
            continue
        p = m.group(1).strip()
        if p == "/dev/null" or p in seen:
            continue
        seen.add(p)
        paths.append(p)
    return paths


def _restore_file_from_commit(repo_dir: Path, commit: str, rel_path: str, dest_dir: Path) -> None:
    target = (dest_dir / rel_path).resolve()
    root = dest_dir.resolve()
    target.relative_to(root)  # raises ValueError on escape
    check = subprocess.run(
        ["git", "-C", str(repo_dir), "cat-file", "-e", f"{commit}:{rel_path}"],
        capture_output=True,
    )
    if check.returncode == 0:
        show = subprocess.run(
            ["git", "-C", str(repo_dir), "show", f"{commit}:{rel_path}"],
            capture_output=True,
            check=True,
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(show.stdout)
    elif target.exists() or target.is_symlink():
        target.unlink()


def apply_patch_in_dir(work_dir: Path, patch_text: str) -> tuple[bool, str]:
    if not patch_text or not patch_text.strip():
        return True, ""
    # git apply works without a .git directory when run with --unsafe-paths / inside work_dir.
    check = subprocess.run(
        ["git", "apply", "--check", "--whitespace=nowarn", "-"],
        input=patch_text,
        text=True,
        cwd=str(work_dir),
        capture_output=True,
    )
    if check.returncode != 0:
        return False, (check.stderr or check.stdout or "git apply --check failed").strip()
    apply_res = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"],
        input=patch_text,
        text=True,
        cwd=str(work_dir),
        capture_output=True,
    )
    if apply_res.returncode != 0:
        return False, (apply_res.stderr or apply_res.stdout or "git apply failed").strip()
    return True, ""


def grade_workspace(
    task: dict[str, Any],
    workspace_dir: Path,
    *,
    repos_dir: Path = DEFAULT_REPOS_DIR,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    timeout_s: int = 35,
) -> dict[str, Any]:
    """Grade all bugs in `task` offline inside `docker_image` (`--network none`).

    For each bug, copies `workspace_dir` to a fresh temp dir, restores all test files from
    `base_commit` (anti-tampering), applies `bug["test_patch"]`, and runs `bug["pytest_cmd"]`.
    """
    repo_dir = resolve_repo_dir(task["repo"], repos_dir)
    base_commit = task["base_commit"]
    bugs = task["bugs"]
    bug_results: list[dict[str, Any]] = []
    passed_bugs = 0

    for idx, bug in enumerate(bugs):
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix=f"sciswe_grade_{idx}_") as tmp:
            grade_dir = Path(tmp) / "sandbox"
            shutil.copytree(
                workspace_dir,
                grade_dir,
                symlinks=True,
                ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"),
            )

            # Anti-tampering: restore every test file touched by test_patch or changed_test_files.
            test_files = list(
                dict.fromkeys(
                    [*(bug.get("changed_test_files") or []), *_patch_touched_paths(bug.get("test_patch") or "")]
                )
            )
            restore_err = ""
            for rel_path in test_files:
                try:
                    _restore_file_from_commit(repo_dir, base_commit, rel_path, grade_dir)
                except Exception as exc:
                    restore_err = f"restore {rel_path}: {exc}"
                    break

            if restore_err:
                bug_results.append(
                    {
                        "commit_sha": bug.get("commit_sha", ""),
                        "passed": False,
                        "returncode": -1,
                        "timed_out": False,
                        "duration_s": round(time.monotonic() - t0, 2),
                        "error": restore_err,
                        "output_tail": "",
                    }
                )
                continue

            ok_patch, patch_err = apply_patch_in_dir(grade_dir, bug.get("test_patch") or "")
            if not ok_patch:
                bug_results.append(
                    {
                        "commit_sha": bug.get("commit_sha", ""),
                        "passed": False,
                        "returncode": -1,
                        "timed_out": False,
                        "duration_s": round(time.monotonic() - t0, 2),
                        "error": f"test_patch failed: {patch_err}",
                        "output_tail": "",
                    }
                )
                continue

            cname = f"sciswe-grade-{uuid.uuid4().hex[:12]}"
            cmd = [
                "docker",
                "run",
                "--rm",
                "--name",
                cname,
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "--network",
                "none",
                "--cpus",
                "2",
                "--memory",
                "8g",
                "--pids-limit",
                "256",
                "-e",
                "CUDA_VISIBLE_DEVICES=",
                "-e",
                "PYTHONDONTWRITEBYTECODE=1",
                "-e",
                "HOME=/tmp",
                "-v",
                f"{grade_dir}:/sandbox",
                "-w",
                "/sandbox",
                docker_image,
                "bash",
                "-lc",
                bug["pytest_cmd"],
            ]
            timed_out = False
            returncode = -1
            output = ""
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
                returncode = proc.returncode
                output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
                out_b = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                err_b = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                output = out_b + ("\n" + err_b if err_b else "")

            passed = (returncode == 0) and (not timed_out)
            if passed:
                passed_bugs += 1
            bug_results.append(
                {
                    "commit_sha": bug.get("commit_sha", ""),
                    "passed": passed,
                    "returncode": returncode,
                    "timed_out": timed_out,
                    "duration_s": round(time.monotonic() - t0, 2),
                    "error": "timeout" if timed_out else "",
                    "output_tail": output[-1200:].strip(),
                }
            )

    num_bugs = len(bugs)
    science_reward = round(passed_bugs / num_bugs, 4) if num_bugs > 0 else 0.0
    return {
        "science_reward": science_reward,
        "passed_bugs": passed_bugs,
        "num_bugs": num_bugs,
        "bug_results": bug_results,
    }


class SandboxExecutor:
    """Isolated per-episode workspace + persistent `--network none` Docker container for tool execution."""

    def __init__(
        self,
        workspace_dir: Path,
        *,
        docker_image: str = DEFAULT_DOCKER_IMAGE,
        bash_timeout_s: int = 30,
    ) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self.docker_image = docker_image
        self.bash_timeout_s = bash_timeout_s
        self.container_name = f"sciswe-ep-{uuid.uuid4().hex[:12]}"
        self._started = False

    def __enter__(self) -> SandboxExecutor:
        cmd = [
            "docker",
            "run",
            "-d",
            "--rm",
            "--name",
            self.container_name,
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--network",
            "none",
            "--cpus",
            "2",
            "--memory",
            "8g",
            "--pids-limit",
            "256",
            "-e",
            "CUDA_VISIBLE_DEVICES=",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "HOME=/tmp",
            "-v",
            f"{self.workspace_dir}:/sandbox",
            "-w",
            "/sandbox",
            self.docker_image,
            "sleep",
            "infinity",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to start sandbox container {self.container_name}: {res.stderr}")
        self._started = True
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self._started:
            subprocess.run(["docker", "rm", "-f", self.container_name], capture_output=True)
            self._started = False

    def _resolve_path(self, raw_path: str | None, *, allow_root: bool = False) -> Path:
        p = (raw_path or ".").strip().removeprefix("@")
        if p == "/sandbox":
            rel = "."
        elif p.startswith("/sandbox/"):
            rel = p[len("/sandbox/") :]
        elif p.startswith("/"):
            raise ValueError(f"Path outside /sandbox is not allowed: {raw_path!r}")
        else:
            rel = p or "."
        target = (self.workspace_dir / rel).resolve()
        try:
            target.relative_to(self.workspace_dir)
        except ValueError as exc:
            raise ValueError(f"Path escapes /sandbox: {raw_path!r}") from exc
        if not allow_root and target == self.workspace_dir:
            raise ValueError(f"Expected a file path inside /sandbox, got {raw_path!r}")
        return target

    def _rel_str(self, path: Path) -> str:
        rel = path.relative_to(self.workspace_dir)
        return "." if str(rel) == "." else rel.as_posix()

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        try:
            if name == "bash":
                return self._tool_bash(arguments)
            if name == "read":
                return self._tool_read(arguments)
            if name == "write":
                return self._tool_write(arguments)
            if name == "edit":
                return self._tool_edit(arguments)
            if name == "grep":
                return self._tool_grep(arguments)
            if name == "find":
                return self._tool_find(arguments)
            if name == "ls":
                return self._tool_ls(arguments)
            return f"Error: unknown tool {name!r}"
        except Exception as exc:
            return f"Error ({name}): {exc}"

    def _tool_bash(self, args: dict[str, Any]) -> str:
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            return "Error: bash requires a non-empty string 'command'"
        timeout = args.get("timeout", self.bash_timeout_s)
        try:
            timeout_s = max(1, min(120, int(timeout)))
        except (TypeError, ValueError):
            timeout_s = self.bash_timeout_s
        cmd = ["docker", "exec", "-w", "/sandbox", self.container_name, "bash", "-c", command]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
            combined = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
            header = f"command: exited (exit code {proc.returncode})\n"
            return truncate_output(header + combined.rstrip("\n"))
        except subprocess.TimeoutExpired as exc:
            out_b = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err_b = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            combined = out_b + (("\n" + err_b) if err_b else "")
            return truncate_output(f"command: timed out after {timeout_s}s\n{combined.rstrip()}")

    def _tool_read(self, args: dict[str, Any]) -> str:
        target = self._resolve_path(args.get("path"), allow_root=False)
        if not target.exists():
            return f"Error: file not found: {self._rel_str(target)}"
        if target.is_dir():
            return f"Error: {self._rel_str(target)} is a directory; use ls instead."
        text = target.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        offset = max(1, int(args.get("offset") or 1))
        limit = max(1, min(MAX_READ_LINES, int(args.get("limit") or MAX_READ_LINES)))
        selected = lines[offset - 1 : offset - 1 + limit]
        if not selected and offset > len(lines) and lines:
            return f"(offset {offset} is past end of file with {len(lines)} lines)"
        out = "\n".join(selected)
        if offset - 1 + len(selected) < len(lines):
            out += f"\n\n[Showing lines {offset}-{offset + len(selected) - 1} of {len(lines)}. Use offset={offset + len(selected)} to continue.]"
        return truncate_output(out)

    def _tool_write(self, args: dict[str, Any]) -> str:
        target = self._resolve_path(args.get("path"), allow_root=False)
        content = args.get("content")
        if not isinstance(content, str):
            return "Error: write requires string 'content'"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Successfully wrote {len(content.encode('utf-8'))} bytes to {self._rel_str(target)}"

    def _tool_edit(self, args: dict[str, Any]) -> str:
        target = self._resolve_path(args.get("path"), allow_root=False)
        if not target.is_file():
            return f"Error: file not found: {self._rel_str(target)}"
        edits = args.get("edits")
        if not isinstance(edits, list) or not edits:
            return "Error: edit requires a non-empty 'edits' list"
        original = target.read_text(encoding="utf-8")
        spans: list[tuple[int, int, str]] = []
        for idx, item in enumerate(edits):
            if not isinstance(item, dict) or "oldText" not in item or "newText" not in item:
                return f"Error: edits[{idx}] must have 'oldText' and 'newText'"
            old_text = item["oldText"]
            new_text = item["newText"]
            if not isinstance(old_text, str) or not isinstance(new_text, str) or not old_text:
                return f"Error: edits[{idx}] oldText must be a non-empty string and newText a string"
            first = original.find(old_text)
            if first == -1:
                return f"Error: edits[{idx}].oldText not found in {self._rel_str(target)}"
            if original.find(old_text, first + 1) != -1:
                return f"Error: edits[{idx}].oldText matched multiple locations in {self._rel_str(target)}; add more context"
            spans.append((first, first + len(old_text), new_text))

        spans.sort(key=lambda s: s[0])
        for i in range(1, len(spans)):
            if spans[i][0] < spans[i - 1][1]:
                return "Error: edits overlap; merge nearby edits into one replacement"

        parts: list[str] = []
        cursor = 0
        for start, end, new_text in spans:
            parts.append(original[cursor:start])
            parts.append(new_text)
            cursor = end
        parts.append(original[cursor:])
        updated = "".join(parts)
        target.write_text(updated, encoding="utf-8")
        return f"Successfully applied {len(spans)} edit(s) to {self._rel_str(target)}"

    def _iter_files(self, base: Path) -> list[Path]:
        if base.is_file():
            return [base]
        files: list[Path] = []
        for root, dirs, filenames in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in _IGNORE_DIRS)
            for fn in sorted(filenames):
                files.append(Path(root) / fn)
        return files

    def _tool_grep(self, args: dict[str, Any]) -> str:
        pattern = args.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            return "Error: grep requires a non-empty string 'pattern'"
        base = self._resolve_path(args.get("path"), allow_root=True)
        if not base.exists():
            return f"Error: path not found: {self._rel_str(base)}"
        glob_pat = args.get("glob")
        ignore_case = bool(args.get("ignoreCase", False))
        literal = bool(args.get("literal", False))
        context = max(0, min(10, int(args.get("context") or 0)))
        limit = max(1, min(MAX_GREP_LIMIT, int(args.get("limit") or MAX_GREP_LIMIT)))

        flags = re.IGNORECASE if ignore_case else 0
        regex = re.compile(re.escape(pattern) if literal else pattern, flags)

        matches_out: list[str] = []
        match_count = 0
        for fpath in self._iter_files(base):
            rel = fpath.relative_to(base).as_posix() if base.is_dir() else fpath.name
            if glob_pat:
                if "/" in glob_pat:
                    if not fnmatch.fnmatch(rel, glob_pat):
                        continue
                else:
                    if not fnmatch.fnmatch(fpath.name, glob_pat):
                        continue
            try:
                raw = fpath.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw[:4096]:
                continue
            lines = raw.decode("utf-8", errors="replace").splitlines()
            display_path = self._rel_str(fpath)
            for idx, line in enumerate(lines):
                if regex.search(line):
                    start = max(0, idx - context)
                    end = min(len(lines), idx + context + 1)
                    for j in range(start, end):
                        sep = ":" if j == idx else "-"
                        snippet = lines[j]
                        if len(snippet) > GREP_MAX_LINE_LENGTH:
                            snippet = snippet[:GREP_MAX_LINE_LENGTH] + "..."
                        matches_out.append(f"{display_path}{sep}{j + 1}{sep}{snippet}")
                    match_count += 1
                    if match_count >= limit:
                        break
            if match_count >= limit:
                break

        if not matches_out:
            return "No matches found."
        if match_count >= limit:
            matches_out.append(f"\n[Truncated at {limit} matches]")
        return truncate_output("\n".join(matches_out))

    def _tool_find(self, args: dict[str, Any]) -> str:
        pattern = args.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            return "Error: find requires a non-empty string 'pattern'"
        base = self._resolve_path(args.get("path"), allow_root=True)
        if not base.is_dir():
            return f"Error: directory not found: {self._rel_str(base)}"
        limit = max(1, min(MAX_FIND_LIMIT, int(args.get("limit") or MAX_FIND_LIMIT)))
        results: list[str] = []
        for fpath in self._iter_files(base):
            rel = fpath.relative_to(base).as_posix()
            matched = fnmatch.fnmatch(rel, pattern) if "/" in pattern else fnmatch.fnmatch(fpath.name, pattern)
            if matched:
                results.append(rel)
                if len(results) >= limit:
                    break
        if not results:
            return "No files matched."
        return truncate_output("\n".join(results))

    def _tool_ls(self, args: dict[str, Any]) -> str:
        base = self._resolve_path(args.get("path"), allow_root=True)
        if not base.is_dir():
            return f"Error: directory not found: {self._rel_str(base)}"
        limit = max(1, min(MAX_LS_LIMIT, int(args.get("limit") or MAX_LS_LIMIT)))
        entries = sorted(base.iterdir(), key=lambda p: p.name)
        lines = [f"{p.name}/" if p.is_dir() else p.name for p in entries[:limit]]
        if len(entries) > limit:
            lines.append(f"... [{len(entries) - limit} more entries]")
        return truncate_output("\n".join(lines) if lines else "(empty directory)")


def _call_chat_completion(
    *,
    server_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    reasoning_effort: str,
    request_timeout_s: float = 300.0,
    max_retries: int = 3,
) -> dict[str, Any]:
    url = server_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions" if url.endswith("/v1") else f"{url}/v1/chat/completions"

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=request_timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
            last_err = RuntimeError(f"HTTP {exc.code}: {err_body}")
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise last_err from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
    assert last_err is not None
    raise last_err


def _normalize_assistant_message(raw_msg: dict[str, Any]) -> dict[str, Any]:
    """Normalize an OpenAI/vLLM assistant response message to Halo Offline GRPO schema."""
    content = raw_msg.get("content")
    if content is None:
        content = ""
    elif not isinstance(content, str):
        content = str(content)

    reasoning = raw_msg.get("reasoning_content")
    if reasoning is None:
        reasoning = raw_msg.get("reasoning") or raw_msg.get("thinking")
    if not reasoning and content:
        m = _THINK_TAG_RE.match(content)
        if m:
            reasoning = m.group(1)
            content = m.group(2)

    msg: dict[str, Any] = {"role": "assistant", "content": content}

    raw_tcs = raw_msg.get("tool_calls") or []
    if raw_tcs:
        norm_tcs: list[dict[str, Any]] = []
        for idx, tc in enumerate(raw_tcs):
            fn = tc.get("function") or {}
            fn_args = fn.get("arguments", "{}")
            if not isinstance(fn_args, str):
                fn_args = json.dumps(fn_args, ensure_ascii=False)
            norm_tcs.append(
                {
                    "id": str(tc.get("id") or f"call_{uuid.uuid4().hex[:16]}_{idx}"),
                    "type": "function",
                    "function": {
                        "name": str(fn.get("name") or ""),
                        "arguments": fn_args,
                    },
                }
            )
        msg["tool_calls"] = norm_tcs

    if reasoning:
        # Match Halo's exact Offline GRPO schema (both `thinking` and `reasoning_content`).
        msg["thinking"] = str(reasoning)
        msg["reasoning_content"] = str(reasoning)

    return msg


def run_episode(
    task: dict[str, Any],
    sample_index: int,
    *,
    server_url: str,
    api_key: str,
    model: str,
    temperature: float,
    max_turns: int,
    max_tokens: int,
    reasoning_effort: str,
    bash_timeout_s: int,
    grade_timeout_s: int,
    repos_dir: Path,
    docker_image: str,
) -> dict[str, Any]:
    t0 = time.monotonic()
    repo_dir = resolve_repo_dir(task["repo"], repos_dir)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task["prompt"]},
    ]
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_reasoning_tokens = 0
    turns = 0
    tool_calls_count = 0
    generation_error: str | None = None
    finish_reason: str | None = None

    with tempfile.TemporaryDirectory(prefix="sciswe_ep_") as tmp:
        ws_dir = Path(tmp) / "sandbox"
        extract_base_workspace(repo_dir, task["base_commit"], ws_dir)

        with SandboxExecutor(ws_dir, docker_image=docker_image, bash_timeout_s=bash_timeout_s) as sandbox:
            for _ in range(max_turns):
                turns += 1
                try:
                    resp = _call_chat_completion(
                        server_url=server_url,
                        api_key=api_key,
                        model=model,
                        messages=messages,
                        tools=TOOLS_SCHEMA,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        reasoning_effort=reasoning_effort,
                    )
                except Exception as exc:
                    generation_error = str(exc)
                    break

                usage = resp.get("usage") or {}
                total_prompt_tokens += int(usage.get("prompt_tokens") or 0)
                total_completion_tokens += int(usage.get("completion_tokens") or 0)
                rt = usage.get("reasoning_tokens")
                if rt is None and isinstance(usage.get("completion_tokens_details"), dict):
                    rt = usage["completion_tokens_details"].get("reasoning_tokens")
                if isinstance(rt, (int, float)):
                    total_reasoning_tokens += int(rt)

                choices = resp.get("choices") or []
                if not choices:
                    generation_error = "Empty choices in chat completion response"
                    break
                choice = choices[0]
                finish_reason = choice.get("finish_reason")
                assistant_msg = _normalize_assistant_message(choice.get("message") or {})
                messages.append(assistant_msg)

                tool_calls = assistant_msg.get("tool_calls") or []
                if not tool_calls:
                    break

                for tc in tool_calls:
                    tool_calls_count += 1
                    fn_name = tc["function"]["name"]
                    raw_args = tc["function"]["arguments"]
                    try:
                        parsed_args = json.loads(raw_args) if raw_args else {}
                        if not isinstance(parsed_args, dict):
                            raise ValueError("tool arguments must decode to a JSON object")
                        tool_out = sandbox.execute(fn_name, parsed_args)
                    except Exception as exc:
                        tool_out = f"Error parsing arguments for {fn_name}: {exc}"

                    messages.append(
                        {
                            "role": "tool",
                            "content": tool_out,
                            "name": fn_name,
                            "tool_call_id": tc["id"],
                        }
                    )

        grade: dict[str, Any] | None = None
        if generation_error is None:
            grade = grade_workspace(
                task,
                ws_dir,
                repos_dir=repos_dir,
                docker_image=docker_image,
                timeout_s=grade_timeout_s,
            )

    if total_reasoning_tokens == 0:
        # Fallback estimate when server doesn't emit reasoning_tokens in usage.
        total_reasoning_tokens = int(
            sum(len(m.get("reasoning_content") or "") / 4.0 for m in messages if m.get("role") == "assistant")
        )

    reward = grade["science_reward"] if grade is not None else None
    return {
        "type": "episode",
        "id": task["id"],
        "sample_index": sample_index,
        "repo": task["repo"],
        "split": task.get("split", ""),
        "task_kind": task.get("task_kind", ""),
        "num_bugs": task.get("num_bugs", len(task.get("bugs", []))),
        "reasoning_effort": reasoning_effort,
        "reward": reward,
        "success": (reward == 1.0) if reward is not None else False,
        "generation_error": generation_error,
        "messages": messages,
        "stats": {
            "turns": turns,
            "tool_calls": tool_calls_count,
            "finish_reason": finish_reason,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "reasoning_tokens": total_reasoning_tokens,
            "duration_s": round(time.monotonic() - t0, 2),
        },
        "info": {
            "domain": "sciswe_bio",
            "science_score": reward,
            "grade": grade,
        },
    }


def _has_spread(values: list[float]) -> bool:
    return bool(values) and (max(values) - min(values)) > 1e-9


def _reasoning_tokens(episode: dict[str, Any], completion: list[dict[str, Any]]) -> float:
    stats = episode.get("stats")
    if isinstance(stats, dict) and "reasoning_tokens" in stats:
        raw = stats["reasoning_tokens"]
        if type(raw) in (int, float) and math.isfinite(raw) and raw >= 0:
            return float(raw)
    total = 0.0
    for m in completion:
        if m.get("role") == "assistant":
            total += len(m.get("reasoning_content") or m.get("thinking") or "") / 4.0
    return total


def _reasoning_penalty(tokens: float, *, free_tokens: int, full_tokens: int, max_penalty: float) -> float:
    if max_penalty <= 0.0 or tokens <= free_tokens:
        return 0.0
    if tokens >= full_tokens:
        return max_penalty
    return max_penalty * (tokens - free_tokens) / (full_tokens - free_tokens)


def _conversation_length(messages: list[dict[str, Any]]) -> int:
    width = 0
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            width += len(content)
        elif isinstance(content, list):
            width += sum(len(part.get("text") or "") for part in content if isinstance(part, dict))
        width += len(json.dumps(m.get("tool_calls") or []))
        width += len(m.get("reasoning_content") or m.get("thinking") or "")
    return width


def export_trajectories(
    trajectory_paths: list[Path],
    output_path: Path,
    *,
    min_group_size: int = 2,
    drop_degenerate: bool = True,
    reasoning_penalty_max: float = 0.08,
    reasoning_penalty_free_tokens: int = 6000,
    reasoning_penalty_full_tokens: int = 20000,
    sort_by_length: bool = True,
) -> dict[str, Any]:
    """Export SciSWE trajectories to Halo Offline GRPO JSONL (byte-for-byte compatible schema)."""
    groups: dict[tuple[str, str | None], dict[str, Any]] = {}
    group_meta: dict[tuple[str, str | None], dict[str, list[float]]] = {}
    counts: Counter[str] = Counter()

    for path in trajectory_paths:
        with path.open(encoding="utf-8") as f:
            meta: dict[str, Any] = {}
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("type") == "meta":
                    meta = rec
                    continue
                if rec.get("type") != "episode":
                    continue
                if rec.get("generation_error") or rec.get("error") or rec.get("reward") is None:
                    counts["ungraded"] += 1
                    continue
                messages = rec.get("messages") or []
                prompt_size = 2 if messages and messages[0].get("role") == "system" else 1
                prompt, completion = messages[:prompt_size], messages[prompt_size:]
                if (
                    not prompt
                    or prompt[-1].get("role") != "user"
                    or not any(m.get("role") == "assistant" for m in completion)
                ):
                    counts["no_completion"] += 1
                    continue

                task_id = str(rec["id"])
                effort = rec.get("reasoning_effort") or "high"
                tools = meta.get("tools") or TOOLS_SCHEMA
                key = (task_id, effort)
                contract = {"prompt": prompt, "tools": tools, "reasoning_effort": effort}
                group = groups.setdefault(key, {**contract, "completions": [], "rewards": []})
                gmeta = group_meta.setdefault(key, {"science": [], "reasoning_tokens": []})
                if any(group[k] != v for k, v in contract.items()):
                    raise ValueError(f"Task {task_id!r}: episodes disagree on prompt, tools, or reasoning_effort")

                reward = float(rec["reward"])
                info = rec.get("info") or {}
                science = float(info["science_score"]) if info.get("science_score") is not None else reward
                group["completions"].append(completion)
                group["rewards"].append(reward)
                gmeta["science"].append(science)
                gmeta["reasoning_tokens"].append(_reasoning_tokens(rec, completion))

    items = list(groups.items())
    if sort_by_length:
        items.sort(
            key=lambda kv: (
                _conversation_length(kv[1]["prompt"])
                + max((_conversation_length(c) for c in kv[1]["completions"]), default=0)
            )
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out:
        for key, group in items:
            rewards = group["rewards"]
            if len(rewards) < min_group_size:
                counts["small"] += 1
                continue
            gmeta = group_meta[key]
            science_has_spread = _has_spread(gmeta["science"])
            if drop_degenerate and not _has_spread(rewards):
                counts["degenerate"] += 1
                continue

            # Soft reasoning penalty gated strictly on genuine science spread (matches export_offline_grpo.py).
            if reasoning_penalty_max > 0.0 and science_has_spread:
                adjusted: list[float] = []
                for r, rt in zip(rewards, gmeta["reasoning_tokens"], strict=True):
                    if r > 0.0:
                        pen = _reasoning_penalty(
                            rt,
                            free_tokens=reasoning_penalty_free_tokens,
                            full_tokens=reasoning_penalty_full_tokens,
                            max_penalty=reasoning_penalty_max,
                        )
                        if pen > 0.0:
                            r = max(0.0, round(r - pen, 6))
                            counts["reasoning_penalized"] += 1
                    adjusted.append(r)
                if drop_degenerate and not _has_spread(adjusted):
                    counts["degenerate"] += 1
                    continue
                group["rewards"] = adjusted
                rewards = adjusted

            out.write(json.dumps(group, ensure_ascii=False, allow_nan=False) + "\n")
            counts["groups"] += 1
            counts["episodes"] += len(rewards)

    return dict(counts)


def cmd_run(args: argparse.Namespace) -> None:
    tasks = [json.loads(line) for line in args.tasks.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.split != "all":
        tasks = [t for t in tasks if t.get("split") == args.split]
    if not tasks:
        raise SystemExit(f"No tasks matched split={args.split!r} in {args.tasks}")

    temperature = args.temperature
    if temperature is None:
        temperature = 0.0 if args.split == "eval" else 1.0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    traj_path = args.out_dir / "trajectories.jsonl"
    summary_path = args.out_dir / "summary.json"

    completed_keys: set[tuple[str, int]] = set()
    existing_episodes: list[dict[str, Any]] = []
    if traj_path.exists():
        with traj_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("type") == "episode" and not rec.get("generation_error") and rec.get("reward") is not None:
                    completed_keys.add((str(rec["id"]), int(rec["sample_index"])))
                    existing_episodes.append(rec)
    else:
        meta = {
            "type": "meta",
            "model": args.model,
            "split": args.split,
            "tasks_path": str(args.tasks),
            "reasoning_effort": args.reasoning_effort,
            "temperature": temperature,
            "max_turns": args.max_turns,
            "max_tokens": args.max_tokens,
            "tools": TOOLS_SCHEMA,
        }
        traj_path.write_text(json.dumps(meta, ensure_ascii=False) + "\n", encoding="utf-8")

    pending: list[tuple[dict[str, Any], int]] = []
    for task in tasks:
        for s_idx in range(args.num_samples):
            if (str(task["id"]), s_idx) not in completed_keys:
                pending.append((task, s_idx))

    print(
        f"[sciswe_rollout] split={args.split} tasks={len(tasks)} G={args.num_samples} "
        f"already_done={len(completed_keys)} pending={len(pending)} workers={args.max_workers}",
        flush=True,
    )

    write_lock = threading.Lock()
    all_episodes = list(existing_episodes)
    t_start = time.monotonic()

    def _worker(item: tuple[dict[str, Any], int]) -> dict[str, Any]:
        task, s_idx = item
        return run_episode(
            task,
            s_idx,
            server_url=args.server_url,
            api_key=args.api_key,
            model=args.model,
            temperature=temperature,
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            bash_timeout_s=args.bash_timeout,
            grade_timeout_s=args.grade_timeout,
            repos_dir=args.repos_dir,
            docker_image=args.docker_image,
        )

    done_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futures = [pool.submit(_worker, item) for item in pending]
        for fut in concurrent.futures.as_completed(futures):
            ep = fut.result()
            done_count += 1
            with write_lock:
                with traj_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(ep, ensure_ascii=False) + "\n")
                    f.flush()
                all_episodes.append(ep)
            print(
                f"[{done_count}/{len(pending)}] {ep['id']}#{ep['sample_index']} "
                f"reward={ep['reward']} turns={ep['stats']['turns']} "
                f"dur={ep['stats']['duration_s']}s err={ep['generation_error']}",
                flush=True,
            )

    graded = [e for e in all_episodes if e.get("reward") is not None and not e.get("generation_error")]
    errors = [e for e in all_episodes if e.get("generation_error") or e.get("reward") is None]
    by_repo: dict[str, list[float]] = defaultdict(list)
    by_task: dict[str, list[float]] = defaultdict(list)
    for e in graded:
        by_repo[e["repo"]].append(float(e["reward"]))
        by_task[str(e["id"])].append(float(e["reward"]))

    spread_tasks = sum(1 for rews in by_task.values() if _has_spread(rews))
    summary = {
        "split": args.split,
        "model": args.model,
        "tasks_count": len(tasks),
        "num_samples": args.num_samples,
        "total_episodes": len(all_episodes),
        "graded_episodes": len(graded),
        "error_episodes": len(errors),
        "mean_reward": round(sum(float(e["reward"]) for e in graded) / len(graded), 4) if graded else 0.0,
        "pass_rate_1_0": round(sum(1 for e in graded if float(e["reward"]) == 1.0) / len(graded), 4)
        if graded
        else 0.0,
        "tasks_with_spread": spread_tasks,
        "by_repo": {
            r: {"episodes": len(vals), "mean_reward": round(sum(vals) / len(vals), 4)}
            for r, vals in sorted(by_repo.items())
        },
        "wall_s": round(time.monotonic() - t_start, 2),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def cmd_export(args: argparse.Namespace) -> None:
    counts = export_trajectories(
        args.trajectories,
        args.output,
        min_group_size=args.min_group_size,
        drop_degenerate=not args.keep_degenerate,
        reasoning_penalty_max=args.reasoning_penalty_max,
        reasoning_penalty_free_tokens=args.reasoning_penalty_free_tokens,
        reasoning_penalty_full_tokens=args.reasoning_penalty_full_tokens,
        sort_by_length=not args.no_sort,
    )
    print(json.dumps({"output": str(args.output), "counts": counts}, indent=2))
    if not counts.get("groups"):
        raise SystemExit("No groups met the export filters.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run multi-turn SciSWE rollouts and offline pytest grading")
    p_run.add_argument("--tasks", type=Path, default=DEFAULT_TASKS_PATH)
    p_run.add_argument("--split", choices=["train", "eval", "all"], default="train")
    p_run.add_argument("--server-url", required=True)
    p_run.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    p_run.add_argument("--model", required=True)
    p_run.add_argument("--num-samples", type=int, default=3)
    p_run.add_argument("--max-workers", type=int, default=4)
    p_run.add_argument("--temperature", type=float, default=None, help="Defaults to 1.0 for train, 0.0 for eval")
    p_run.add_argument("--max-turns", type=int, default=30)
    p_run.add_argument("--max-tokens", type=int, default=16384)
    p_run.add_argument("--reasoning-effort", default="high")
    p_run.add_argument("--bash-timeout", type=int, default=30)
    p_run.add_argument("--grade-timeout", type=int, default=35)
    p_run.add_argument("--repos-dir", type=Path, default=DEFAULT_REPOS_DIR)
    p_run.add_argument("--docker-image", default=DEFAULT_DOCKER_IMAGE)
    p_run.add_argument("--out-dir", type=Path, required=True)
    p_run.set_defaults(func=cmd_run)

    p_exp = sub.add_parser("export", help="Export trajectories.jsonl to Halo Offline GRPO JSONL")
    p_exp.add_argument("--trajectories", nargs="+", type=Path, required=True)
    p_exp.add_argument("--output", type=Path, required=True)
    p_exp.add_argument("--min-group-size", type=int, default=2)
    p_exp.add_argument("--keep-degenerate", action="store_true")
    p_exp.add_argument("--reasoning-penalty-max", type=float, default=0.08)
    p_exp.add_argument("--reasoning-penalty-free-tokens", type=int, default=6000)
    p_exp.add_argument("--reasoning-penalty-full-tokens", type=int, default=20000)
    p_exp.add_argument("--no-sort", action="store_true")
    p_exp.set_defaults(func=cmd_export)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
