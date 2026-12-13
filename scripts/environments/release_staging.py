"""Build a task release in a writable copy before publishing it."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory


def stage_release(source, output, prepare):
    """Publish only after the staged release passes its caller's checks."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        stage = Path(staging) / "release"
        stage.mkdir()
        # Frozen releases may have read-only modes. Copy contents, not modes.
        for path in source.rglob("*"):
            target = stage / path.relative_to(source)
            if path.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            elif path.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                copyfile(path, target)
        result = prepare(stage)
        stage.rename(output)
        return result
