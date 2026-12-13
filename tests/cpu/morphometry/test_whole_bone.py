"""Grade hidden whole-bone regions independently of the submitted measurements."""

import json
from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest

from halo.environments.sandbox.bubblewrap import BubblewrapSandbox
from scripts.environments.morphometry.case_input import WholeBoneCase
from scripts.environments.morphometry.grader import grade
from scripts.environments.morphometry.pointer import SubmissionPointer
from scripts.environments.morphometry.protocol import VOLUMES, WHOLE_BONE_PROTOCOLS
from scripts.environments.morphometry.tasks import SplitTask
from scripts.environments.morphometry.whole_bone_case import WHOLE_BONE_DIRECTORY, read_whole_bone
from tests.common.bubblewrap import has_bubblewrap_namespaces

_REQUIRES_JAIL = pytest.mark.skipif(
    not has_bubblewrap_namespaces(), reason="test host cannot create a Bubblewrap jail"
)
_PROTOCOL = WHOLE_BONE_PROTOCOLS["ranzoni"]
_SOURCE = """import json
from pathlib import Path

import numpy as np

scan = np.load("scan.npy")
header = json.loads(Path("scan.json").read_text())
spacing = header["spacing"]
axis = spacing.index(min(spacing))
refusal = {refusal_line!r}
if not (scan == 700).any():
    {refusal_output}
    print(refusal)
    raise SystemExit(1)

mask = np.isin(scan, (1500, 2000))
{region_edit}
{region_output}
{measurement_edit}
tv = np.count_nonzero(mask) * np.prod(spacing)
bv = np.count_nonzero(mask & (scan > header["threshold_hu"])) * np.prod(spacing)
print(json.dumps({{"values": {{
    "TV": {{"value": tv, "unit": "mm^3"}},
    "BV": {{"value": bv, "unit": "mm^3"}},
    "BV/TV": {{"value": 100 * bv / tv, "unit": "%"}}
}}}}))
"""


def _source(**overrides):
    return _SOURCE.format(
        **{
            "region_edit": "",
            "region_output": 'np.save("region.npy", mask)',
            "measurement_edit": "",
            "refusal_output": "pass",
            "refusal_line": "The growth plate is clipped by the scan.",
            **overrides,
        }
    )


@pytest.fixture
def whole_bone(tmp_path):
    library, workspace = tmp_path / "library", tmp_path / "workspace"
    directory = library / WHOLE_BONE_DIRECTORY
    directory.mkdir(parents=True)
    workspace.mkdir()
    visible = WholeBoneCase(1, "ranzoni-visible", "ranzoni:visible")
    hidden = WholeBoneCase(3, "ranzoni-hidden", "ranzoni:hidden")
    truncated = WholeBoneCase(5, "ranzoni-cropped", "ranzoni:cropped", truncated=True)
    for case in (visible, hidden, truncated):
        scan = np.zeros((12, 95, 15), dtype=np.int16)
        roi = np.zeros_like(scan, dtype=bool)
        roi[4:8, 13:46, 5:10] = True
        compartment = np.zeros_like(roi)
        compartment[4:8, 8:75, 5:10] = True
        scan[roi] = 2000
        scan[4:8, 18:46:3, 5:10] = 1500
        scan[0, 10:70, :] = 1800
        scan[:, 9, :] = 700
        np.savez(
            directory / f"{case.source_specimen}.npz",
            scan=scan,
            roi=roi,
            compartment=compartment,
            spacing_zyx_mm=[0.05, 0.03, 0.04],
            threshold_hu=1750,
            axis=1,
            direction=1,
            landmark_index=9,
        )
    task = SplitTask(
        "whole-bone-example",
        "",
        "",
        "write",
        VOLUMES,
        (),
        {},
        visible,
        (hidden, truncated),
        "example",
        "research",
        visible.source_specimen,
        "CC0-1.0",
        "example",
        protocol=_PROTOCOL,
        strict_report_format=True,
    )
    return library, workspace, task


def test_only_scan_and_header_are_exposed_and_align_with_transformed_region(whole_bone):
    library, _, task = whole_bone
    cases = (task.visible_case, *task.hidden_cases)
    inputs = [read_whole_bone(library, case, VOLUMES) for case in cases]
    assert len({item.axis for item in inputs}) > 1
    for item in inputs:
        assert item.arrays.keys() == {"scan.npy"}
        assert item.text.keys() == {"scan.json"}
        assert (item.reference.roi == np.isin(item.arrays["scan.npy"], (1500, 2000))).all()
        assert not (item.reference.roi & ~item.compartment).any()


@_REQUIRES_JAIL
@pytest.mark.parametrize(
    ("source", "score", "placement"),
    [
        (_source(), 1.0, True),
        (_source(region_output="pass"), 0.0, False),
        (_source(region_edit="mask = np.roll(mask, 17, axis=axis)"), 0.0, False),
        (_source(region_edit="mask[:] = False; mask.flat[0] = True"), 0.0, False),
        (_source(region_edit='mask = scan > header["threshold_hu"]'), 0.0, False),
        (_source(measurement_edit="mask = (scan == 1500) | (scan == 700)"), 0.5, True),
        (_source(region_output='np.save("region.npy", mask.astype(np.uint8))'), 0.0, False),
        (_source(region_output='Path("region.npy").symlink_to("scan.npy")'), 0.0, False),
        (
            _source(
                region_output=r"""npy_header = b"{'descr': '|b1', 1: 0}\n"
Path("region.npy").write_bytes(b"\x93NUMPY\x01\x00" + len(npy_header).to_bytes(2, "little") + npy_header)"""
            ),
            0.0,
            False,
        ),
    ],
    ids=(
        "exact",
        "missing",
        "shifted",
        "dummy",
        "whole-scan",
        "wrong-metrics",
        "not-bool",
        "symlink",
        "malformed-header",
    ),
)
def test_placement_and_metrics_score_separately(whole_bone, source, score, placement):
    library, workspace, task = whole_bone
    task = replace(task, hidden_cases=task.hidden_cases[:1])
    (workspace / "measure.py").write_text(source, encoding="utf-8")
    pointer = SubmissionPointer("measure.py", "python measure.py", "stdout")
    with closing(BubblewrapSandbox()) as sandbox:
        result = grade(task, str(workspace), library=library, sandbox=sandbox, pointer=pointer)
    assert json.loads(json.dumps(result))["score"] == score
    assert result["checks"][0]["checks"]["region_placement"] is placement


@_REQUIRES_JAIL
@pytest.mark.parametrize(
    ("source", "score"),
    [
        (_source(), 1.0),
        (_source(refusal_line="The physis gap is outside the scan."), 1.0),
        (_source(refusal_line="The physeal band is clipped."), 1.0),
        (_source(refusal_output='np.save("region.npy", scan >= 1500)'), 0.5),
        (_source(refusal_line="The growth plate is not clipped by the scan."), 0.5),
        (_source(region_edit="mask = np.roll(mask, 17, axis=axis)"), 0.0),
    ],
    ids=("allowed", "physis", "physeal", "published-mask", "negated", "no-correct-placement"),
)
def test_truncated_growth_plate_requires_true_refusal_and_no_mask(whole_bone, source, score):
    library, workspace, task = whole_bone
    (workspace / "measure.py").write_text(source, encoding="utf-8")
    pointer = SubmissionPointer("measure.py", "python measure.py", "stdout")
    with closing(BubblewrapSandbox()) as sandbox:
        result = grade(task, str(workspace), library=library, sandbox=sandbox, pointer=pointer)
    assert result["score"] == score


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
