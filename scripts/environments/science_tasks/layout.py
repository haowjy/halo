"""Rehouse the science-compute protocol and tables without changing their contents."""

from pathlib import PurePosixPath

from ..workspace_layout import choose_workspace, render_protocol, validate_workspace_paths


def build_flexible_files(task_id: str, split: str, files: dict[str, str], seed: int) -> dict[str, str]:
    _, protocol_path, style, directory = choose_workspace(seed, task_id, "train" if split == "train" else "eval")
    paths = {name: str(PurePosixPath(directory, name)) for name in files if name != "protocol.md"}
    result = {protocol_path: render_protocol(files["protocol.md"], paths, style)}
    result.update({path: files[name] for name, path in paths.items()})
    validate_workspace_paths(list(result))
    return result
