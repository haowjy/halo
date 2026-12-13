"""Send the final case arrays through Halo's text-only sandbox API."""

import base64
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from halo.environments.sandbox.base import SandboxSession
from halo.environments.sandbox.results import SandboxInfraError

from .case_input import InputFiles
from .layout import WorkspaceLayout
from .volumes import Volume

_THICKNESS = Path(__file__).with_name("thickness.py").read_text(encoding="utf-8")
_PREPARE = """import base64
import io
import pathlib
import sys
import zipfile

with zipfile.ZipFile(io.BytesIO(base64.b64decode(sys.stdin.buffer.read(), validate=True))) as archive:
    archive.extractall()
pathlib.Path(__file__).unlink()
"""


def _scan_files(volume: Volume):
    arrays = {"scan.npy": volume.scan}
    if "roi_bounds_zyx" not in volume.metadata:
        arrays["roi.npy"] = volume.roi
    if volume.labels is not None:
        arrays["labels.npy"] = volume.labels
    metadata = json.dumps(volume.metadata, indent=2) + "\n"
    return InputFiles(arrays, {"scan.json": metadata, "thickness.py": _THICKNESS})


def prepare_workspace(
    session: SandboxSession,
    inputs: Volume | InputFiles,
    workspace_files: dict[str, str],
    *,
    layout: WorkspaceLayout | None = None,
) -> None:
    """Populate a fresh session, leaving neither the payload nor the unpacker."""
    if isinstance(inputs, Volume):
        inputs = _scan_files(inputs)
    if layout:
        inputs = InputFiles(
            {layout.inputs[name]: array for name, array in inputs.arrays.items()},
            {layout.inputs[name]: content for name, content in inputs.text.items()},
            {layout.inputs[name]: content for name, content in inputs.binary.items()},
        )
    data = BytesIO()
    with ZipFile(data, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for name, content in inputs.binary.items():
            archive.writestr(name, content)
        for name, array in inputs.arrays.items():
            with archive.open(name, "w") as target:
                np.lib.format.write_array(target, np.ascontiguousarray(array), allow_pickle=False)
    result = session.run(
        _PREPARE,
        stdin=base64.b64encode(data.getbuffer()).decode("ascii"),
        files={**workspace_files, **inputs.text},
    )
    if not result.ok:
        raise SandboxInfraError(f"Could not prepare morphometry case: {result.error or result.stderr}")
