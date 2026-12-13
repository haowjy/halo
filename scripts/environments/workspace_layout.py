"""Deterministic presentation choices for measurement workspaces."""

import re
from pathlib import PurePosixPath
from random import Random
from textwrap import indent

PROTOCOL_PATHS = {
    "train": (
        "PROTOCOL.txt",
        "protocol.md",
        "docs/methods.md",
        "notes/analysis_plan.txt",
        "guides/worksheet.md",
        "method.txt",
    ),
    "eval": ("SOP.md", "README.md", "reference/lab-notes.md"),
}
INPUT_DIRS = {
    "train": ("", "data", "inputs", "records", "assets", "specimen"),
    "eval": ("case", "batch", "acquisition"),
}
PROTOCOL_STYLES = ("plain", "markdown", "numbered")


def choose_workspace(seed: int, task_id: str, split: str):
    rng = Random(f"{seed}:{task_id}:workspace")
    return (
        rng,
        rng.choice(PROTOCOL_PATHS[split]),
        rng.choice(PROTOCOL_STYLES),
        rng.choice(INPUT_DIRS[split]),
    )


def render_protocol(text: str, paths: dict[str, str], style: str) -> str:
    """Substitute local path references and format paragraphs without rewriting them."""
    if paths:
        names = "|".join(re.escape(name) for name in sorted(paths, key=len, reverse=True))
        text = re.sub(rf"(?<![\w./-])(?:{names})(?![\w/-])", lambda match: paths[match[0]], text)
    if style == "markdown":
        return "# Protocol\n\n" + text
    if style == "numbered":
        return (
            "\n\n".join(
                f"{i}. {indent(block, '   ').lstrip()}" for i, block in enumerate(text.rstrip("\n").split("\n\n"), 1)
            )
            + "\n"
        )
    if style != "plain":
        raise ValueError(f"Unsupported protocol style: {style}")
    return text


def validate_workspace_paths(paths) -> None:
    """Reject unsafe, noncanonical or conflicting paths in a trusted task record."""
    seen = set(paths)
    if len(seen) != len(paths):
        raise ValueError("Workspace paths are not unique")
    for name in seen:
        path = PurePosixPath(name)
        if (
            not path.parts
            or path.is_absolute()
            or path.as_posix() != name
            or not all(re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", part) for part in path.parts)
            or any(str(parent) in seen for parent in path.parents)
        ):
            raise ValueError(f"Invalid workspace path: {name!r}")
