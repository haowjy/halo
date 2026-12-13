"""Pi search and listing operations run inside the episode jail; pi.py holds their tool schemas.

Standard-library Python only, so search behaves the same in any image with python3 and needs no ripgrep or fd.
"""

# The pi-mono license notice is in pi.py.
import errno
import json
import os
import re
import stat
import sys
from collections import deque
from contextlib import closing, contextmanager
from fnmatch import fnmatchcase
from heapq import nsmallest
from pathlib import Path

PI_MAX_OUTPUT_BYTES = 50 * 1024
GREP_MAX_LINE_LENGTH = 500
_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


class _Listing:
    def __init__(self):
        self.lines: list[str] = []
        self.bytes = 0
        self.truncated = False

    def add(self, line: str) -> None:
        if self.truncated:
            return
        self.bytes += len(line.encode()) + bool(self.lines)
        if self.bytes <= PI_MAX_OUTPUT_BYTES:
            self.lines.append(line)
        else:
            self.truncated = True

    def render(self, empty: str, limit_notice: str = "", line_notice: str = "") -> str:
        notices = [
            notice
            for notice in (limit_notice, "50.0KB limit reached" if self.truncated else "", line_notice)
            if notice
        ]
        output = "\n".join(self.lines) if self.lines or self.truncated else empty
        return output + ("\n\n[" + ". ".join(notices) + "]" if notices else "")


def _run_path(relative: str) -> Path:
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Search path must be inside the workspace")
    path = Path.cwd() / relative
    if any(parent.is_symlink() for parent in (path, *path.parents) if parent != Path.cwd()):
        raise ValueError(f"Symbolic links are not allowed: {path}")
    if not path.exists():
        raise ValueError(f"Path not found: {path}")
    return path


def _glob_match(name: str, pattern: str) -> bool:
    if pattern.startswith("/"):
        pattern = pattern[1:]
        name = name.removeprefix("/")
    elif "/" not in pattern:
        return fnmatchcase(name.rsplit("/", 1)[-1], pattern)
    # Only a whole ** component crosses directory boundaries.
    parts = pattern.split("/")
    positions = {0}
    for part in name.split("/"):
        for index, token in enumerate(parts):
            if index in positions and token == "**":
                positions.add(index + 1)
        positions = {
            index if parts[index] == "**" else index + 1
            for index in positions
            if index < len(parts) and (parts[index] == "**" or fnmatchcase(part, parts[index]))
        }
        if not positions:
            return False
    return len(parts) in positions


@contextmanager
def _regular_file(fd: int, name: str):
    try:
        child = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    except (FileNotFoundError, PermissionError, IsADirectoryError):
        yield None
        return
    except OSError as exc:
        if exc.errno != errno.ELOOP:
            raise
        yield None
        return
    try:
        if stat.S_ISREG(os.fstat(child).st_mode):
            with os.fdopen(child, "rb", closefd=False) as stream:
                yield stream
        else:
            yield None
    finally:
        os.close(child)


def _ignore_rules(fd: int, sources: tuple[str, ...]):
    for filename in sources:
        with _regular_file(fd, filename) as stream:
            if stream is not None:
                for line in stream:
                    rule = line.decode(errors="replace").rstrip()
                    if rule and not rule.startswith("#"):
                        pattern = rule.removeprefix("!")
                        yield pattern.rstrip("/"), pattern.endswith("/"), not rule.startswith("!")


def _ignored(name: str, is_dir: bool, rules: tuple) -> bool:
    ignored = False
    for prefix, pattern, dir_only, exclude in rules:
        if (not dir_only or is_dir) and name.startswith(prefix) and _glob_match(name[len(prefix) :], pattern):
            ignored = exclude
    return ignored


@contextmanager
def _search_directory(path: Path, sources: tuple[str, ...]):
    fd = os.open(".", _DIRECTORY_FLAGS)
    rules = ()
    prefix = ""
    try:
        for name in path.relative_to(Path.cwd()).parts:
            rules += tuple((prefix, *rule) for rule in _ignore_rules(fd, sources))
            child = os.open(name, _DIRECTORY_FLAGS, dir_fd=fd)
            os.close(fd)
            fd = child
            prefix += name + "/"
        yield fd, rules, prefix
    finally:
        os.close(fd)


def _walk(fd: int, prefix: str, rules: tuple, sources: tuple[str, ...]):
    rules += tuple((prefix, *rule) for rule in _ignore_rules(fd, sources))
    with os.scandir(fd) as entries:
        ordered = sorted(entries, key=lambda entry: (entry.name.casefold(), entry.name))
    for entry in ordered:
        if entry.name == ".git":
            continue
        directory = entry.is_dir(follow_symlinks=False)
        name = prefix + entry.name
        if _ignored(name, directory, rules):
            continue
        if directory or entry.is_file(follow_symlinks=False):
            yield name, directory, fd, entry.name
        if directory:
            try:
                child = os.open(entry.name, _DIRECTORY_FLAGS, dir_fd=fd)
            except (FileNotFoundError, NotADirectoryError, PermissionError):
                continue
            try:
                yield from _walk(child, name + "/", rules, sources)
            finally:
                os.close(child)


def _file_events(stream, name: str, regex: re.Pattern, context: int):
    if stream is None:
        return
    # Do not emit early matches from a file with a NUL later on.
    if any(b"\0" in chunk for chunk in iter(lambda: stream.read(65536), b"")):
        return
    stream.seek(0)
    before = deque(maxlen=context)
    trailing_end = 0
    for number, raw in enumerate(stream, 1):
        text = raw.decode(errors="replace").removesuffix("\n").removesuffix("\r")
        if regex.search(text):
            for previous, line in before:
                yield False, name, previous, line
            before.clear()
            yield True, name, number, text
            trailing_end = number + context
        elif number <= trailing_end:
            yield False, name, number, text
        else:
            before.append((number, text))


def _grep_events(path: Path, pattern: str, glob: str, ignore_case: bool, literal: bool, context: int):
    try:
        regex = re.compile(re.escape(pattern) if literal else pattern, re.IGNORECASE if ignore_case else 0)
    except re.error as exc:
        raise ValueError(f"Invalid regex: {exc}") from exc
    if not path.is_dir():
        with _search_directory(path.parent, ()) as (fd, _, _), _regular_file(fd, path.name) as stream:
            yield from _file_events(stream, path.name, regex, context)
        return
    sources = (".gitignore", ".ignore", ".rgignore")
    exclude = glob.startswith("!")
    glob = glob.removeprefix("!")
    with _search_directory(path, sources) as (fd, rules, prefix):
        for name, directory, parent, basename in _walk(fd, prefix, rules, sources):
            relative = name[len(prefix) :]
            if directory or (glob and _glob_match(relative, glob) == exclude):
                continue
            with _regular_file(parent, basename) as stream:
                yield from _file_events(stream, relative, regex, context)


def _find_paths(path: Path, pattern: str):
    ignore_case = pattern == pattern.lower()
    absolute = pattern.startswith("/")
    sources = (".gitignore", ".ignore", ".fdignore")
    with _search_directory(path, sources) as (fd, rules, prefix):
        for name, directory, _, _ in _walk(fd, prefix, rules, sources):
            relative = name[len(prefix) :]
            candidate = str(path / relative) if absolute else relative
            if _glob_match(candidate.lower() if ignore_case else candidate, pattern or "*"):
                yield relative + ("/" if directory else "")


def _grep(path: Path, limit: int, pattern: str, glob: str, ignore_case: bool, literal: bool, context: int) -> str:
    glob = re.sub(r"^(!?)(?:\./)+", r"\1", glob)
    output = _Listing()
    matches = 0
    more = shortened = False
    last_file = ""
    trailing_end = 0
    with closing(_grep_events(path, pattern, glob, ignore_case, literal, context)) as rows:
        for matched, file, number, text in rows:
            if matches == limit:
                more |= matched
                if file != last_file or number > trailing_end:
                    if more:
                        break
                    continue
                matched = False
            units = text.encode("utf-16-le")
            if len(units) > 2 * GREP_MAX_LINE_LENGTH:
                text = units[: 2 * GREP_MAX_LINE_LENGTH].decode("utf-16-le", errors="ignore") + "... [truncated]"
                shortened = True
            sep = ":" if matched else "-"
            output.add(f"{file}{sep}{number}{sep} {text}")
            if matched:
                matches += 1
                last_file, trailing_end = file, number + context
    return output.render(
        "No matches found",
        f"{limit} matches limit reached. Use limit={limit * 2} for more, or refine pattern" if more else "",
        f"Some lines truncated to {GREP_MAX_LINE_LENGTH} chars. Use read tool to see full lines" if shortened else "",
    )


def _find(path: Path, limit: int, pattern: str) -> str:
    if not path.is_dir():
        raise ValueError(f"Not a directory: {path}")
    pattern = re.sub(r"^(?:\./)+", "", pattern)
    paths = nsmallest(limit + 1, _find_paths(path, pattern), key=lambda name: (name.casefold(), name))
    output = _Listing()
    for name in paths[:limit]:
        output.add(name)
    return output.render(
        "No files found matching pattern",
        f"{limit} results limit reached. Use limit={limit * 2} for more, or refine pattern"
        if len(paths) > limit
        else "",
    )


def _ls(path: Path, limit: int) -> str:
    if not path.is_dir():
        raise ValueError(f"Not a directory: {path}")
    output = _Listing()
    with os.scandir(path) as entries:
        ordered = sorted(entries, key=lambda entry: entry.name.lower())
    for entry in ordered[:limit]:
        output.add(entry.name + ("/" if entry.is_dir(follow_symlinks=False) else ""))
    return output.render(
        "(empty directory)",
        f"{limit} entries limit reached. Use limit={limit * 2} for more" if len(ordered) > limit else "",
    )


def main() -> None:
    tool, raw = sys.argv[1:]
    args = json.loads(raw)
    try:
        handler = {"grep": _grep, "find": _find, "ls": _ls}[tool]
        output = handler(_run_path(args.pop("path")), **args)
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
    sys.stdout.write(output)


if __name__ == "__main__":
    main()
