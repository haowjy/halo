"""Build trusted case inputs and answer records for scan and experiment recipes."""

from dataclasses import replace
from pathlib import Path

from .bone_specimens import load_bone_specimens
from .case_input import CohortCase, DatasetCase, InputFiles, WholeBoneCase
from .dataset_inputs import read_dataset, resolve_dataset
from .oracle import resolve_expected
from .tasks import BoneCase
from .volumes import Case, Volume, build_volume
from .whole_bone_case import TRUNCATED_LANDMARK, WholeBoneInputs, read_whole_bone


def read_case_inputs(
    library: Path, case: Case | DatasetCase | CohortCase | WholeBoneCase, metrics, protocol
) -> Volume | InputFiles:
    if isinstance(case, WholeBoneCase):
        return read_whole_bone(library, case, metrics)
    if not isinstance(case, Case):
        return read_dataset(library, case)
    volume = build_volume(library, case, metrics, protocol)
    if isinstance(case, BoneCase):
        specimen = load_bone_specimens(library)[case.source_specimen]
        metadata = {key: value for key, value in volume.metadata.items() if key != "source_specimen"}
        return replace(volume, metadata={**metadata, "specimen": specimen.metadata()})
    return volume


def resolve_case_expected(inputs: Volume | InputFiles, case, metrics, protocol):
    if isinstance(inputs, WholeBoneInputs):
        return frozenset({TRUNCATED_LANDMARK}) if inputs.truncated else resolve_expected(inputs.reference, protocol)
    return resolve_expected(inputs, protocol) if isinstance(inputs, Volume) else resolve_dataset(inputs, case, metrics)
