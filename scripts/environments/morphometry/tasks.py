"""Task records and JSONL serialization for the morphometry curriculum."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from ..workspace_layout import render_protocol
from .bone_specimens import load_bone_specimens
from .case_input import WHOLE_BONE, CohortCase, CohortMember, DatasetCase, WholeBoneCase
from .cohort import CONTRASTS
from .cohort import UNITS as COHORT_UNITS
from .layout import CASE_INPUTS, WorkspaceLayout
from .protocol import PROTOCOLS, VOLUMES, WHOLE_BONE_PROTOCOL_SOURCES, WHOLE_BONE_PROTOCOLS
from .reports import REPORT_FILES
from .source_plugins import PLUGINS
from .specimens import ATTRIBUTION, MICROSCOPY_SPECIMENS, PLATE_SPECIMENS
from .volumes import CROP_OFFSETS, LIBRARY_DIR, Case

SOURCE_ATTRIBUTION = {**ATTRIBUTION, **{k: v for plugin in PLUGINS.values() for k, v in plugin.SOURCES.items()}}
_DATASET_SPECIMENS = {
    "microscopy": (*MICROSCOPY_SPECIMENS["train"], *MICROSCOPY_SPECIMENS["eval"]),
    "plate": (*PLATE_SPECIMENS["train"], *PLATE_SPECIMENS["eval"]),
    **{domain: plugin.SOURCES for domain, plugin in PLUGINS.items()},
}


BONE_VERSION = 7
BONE_PREFIX = f"analysis-v{BONE_VERSION}"


@dataclass(frozen=True, kw_only=True)
class BoneCase(Case):
    animal_id: str


@dataclass(frozen=True)
class SplitTask:
    id: str
    prompt: str
    template_prompt: str
    family: str
    metrics: tuple[str, ...]
    bug_ids: tuple[str, ...]
    workspace_files: dict[str, str]
    visible_case: Case | DatasetCase | CohortCase | WholeBoneCase
    hidden_cases: tuple[Case | DatasetCase | CohortCase | WholeBoneCase, ...]
    split_family: str
    difficulty: str
    source_specimen: str
    source_licence: str
    source_doi: str
    protocol: str = "bench"
    report_file: str = "result.json"
    method_source: str = ""
    strict_report_format: bool = False
    layout: WorkspaceLayout | None = None

    @property
    def protocol_path(self) -> str:
        return self.layout.protocol_path if self.layout else "PROTOCOL.txt"

    @property
    def starter_path(self) -> str | None:
        return self.layout.starter_path if self.layout else "measure.py"

    @property
    def report_files(self) -> tuple[str, ...]:
        """Report names a submission without a pointer may write, the requested one first."""
        if self.strict_report_format or self.protocol == "bench":
            return (self.report_file,)
        return (self.report_file, *(name for name in REPORT_FILES if name != self.report_file))


def _validate_member(specimens, specimen, animal, crop):
    if specimen not in specimens or specimens[specimen].animal_id != animal or not 0 <= crop < len(CROP_OFFSETS):
        raise ValueError(f"Unknown manifest specimen, animal or crop: {specimen}/{animal}/{crop}")


def _load_case(data: dict, specimens) -> Case | DatasetCase | CohortCase | WholeBoneCase:
    if "members" in data:
        members = tuple(CohortMember(**item) for item in data["members"])
        if len(members) != 4 or len({member.animal_id for member in members}) != 4:
            raise ValueError("A cohort case needs four distinct animals")
        for member in members:
            _validate_member(specimens, member.source_specimen, member.animal_id, member.crop_index)
        records = [specimens[member.source_specimen] for member in members]
        sources = {record.source for record in records}
        if len(sources) != 1 or records[0].source not in CONTRASTS:
            raise ValueError("A cohort case needs a single registered disease dataset")
        contrast = CONTRASTS[records[0].source]
        groups = [record.group for record in records]
        if groups.count(contrast.test) != 2 or groups.count(contrast.reference) != 2:
            raise ValueError("A cohort case needs two animals per comparison group")
        return CohortCase(**{**data, "members": members})
    if data.get("domain") == WHOLE_BONE:
        case = WholeBoneCase(**{key: value for key, value in data.items() if key != "domain"})
        record = specimens.get(case.source_specimen)
        if record is None or record.animal_id != case.animal_id or record.source not in WHOLE_BONE_PROTOCOLS:
            raise ValueError(f"Unknown whole-bone specimen or animal: {case.source_specimen}/{case.animal_id}")
        return case
    if "domain" in data:
        dataset = DatasetCase(**data)
        if dataset.source_specimen not in _DATASET_SPECIMENS.get(dataset.domain, ()):
            raise ValueError(f"Unknown {dataset.domain} specimen: {dataset.source_specimen}")
        return dataset
    data = {**data, "shape": tuple(data["shape"])}
    if "animal_id" in data:
        case = BoneCase(**data)
        _validate_member(specimens, case.source_specimen, case.animal_id, case.crop_index)
        return case
    case = Case(**data)
    if case.source_specimen not in ATTRIBUTION or not 0 <= case.crop_index < len(CROP_OFFSETS):
        raise ValueError(f"Unknown specimen crop: {case.source_specimen}/{case.crop_index}")
    return case


def task_animals(task: SplitTask):
    """Yield each mouse scan appearance, whether solo or a cohort member."""
    for case in (task.visible_case, *task.hidden_cases):
        if isinstance(case, (BoneCase, WholeBoneCase)):
            yield case
        elif isinstance(case, CohortCase):
            yield from case.members


def load_tasks(path: Path, library: Path | None = None) -> Iterator[SplitTask]:
    """Read released real-bone JSONL records into gradeable tasks; the library defaults to crops/ beside them."""
    specimens = load_bone_specimens(library or path.parent / LIBRARY_DIR)
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            row["visible_case"] = _load_case(row["visible_case"], specimens)
            row["hidden_cases"] = tuple(_load_case(case, specimens) for case in row["hidden_cases"])
            row["metrics"] = tuple(row["metrics"])
            row["bug_ids"] = tuple(row["bug_ids"])
            if row.get("layout") is not None:
                row["layout"] = WorkspaceLayout(**row["layout"])
            task = SplitTask(**row)
            if task.protocol not in PROTOCOLS:
                raise ValueError(f"{task.id}: unsupported protocol {task.protocol}")
            if task.protocol != "bench":
                protocol_text = PROTOCOLS[task.protocol].text
                if task.layout:
                    domain = getattr(task.visible_case, "domain", "bone")
                    expected_inputs = set(CASE_INPUTS[domain])
                    if task.layout.inputs.keys() != expected_inputs:
                        raise ValueError(
                            f"{task.id}: layout inputs {sorted(task.layout.inputs)} do not match "
                            f"{domain} inputs {sorted(expected_inputs)}"
                        )
                    protocol_text = render_protocol(protocol_text, task.layout.inputs, task.layout.protocol_style)
                    expected = {task.protocol_path}
                    if task.starter_path:
                        expected.add(task.starter_path)
                    if task.workspace_files.keys() != expected:
                        raise ValueError(f"{task.id}: workspace files do not match its layout")
                if task.workspace_files.get(task.protocol_path) != protocol_text:
                    raise ValueError(f"{task.id}: visible protocol does not match its grading profile")
            if task.report_file not in REPORT_FILES:
                raise ValueError(f"{task.id}: unsupported report file")
            if task.source_specimen != task.visible_case.source_specimen:
                raise ValueError(f"{task.id}: source_specimen must name the visible specimen")
            cases = (task.visible_case, *task.hidden_cases)
            if task.id.startswith(f"{BONE_PREFIX}-"):
                if any(type(case) is not type(task.visible_case) or type(case) is Case for case in cases):
                    raise ValueError(f"{task.id}: inconsistent v7 case types")
                if isinstance(task.visible_case, CohortCase) and (
                    set(task.metrics) != COHORT_UNITS.keys()
                    or any(
                        CONTRASTS[specimens[case.source_specimen].source].protocol != task.protocol for case in cases
                    )
                ):
                    raise ValueError(f"{task.id}: cohort disagrees with its registered comparison")
            whole_bone = task.protocol in WHOLE_BONE_PROTOCOL_SOURCES or any(
                isinstance(case, WholeBoneCase) for case in cases
            )
            if whole_bone and (
                task.family not in {"write", "fix", "refuse"}
                or task.metrics != VOLUMES
                or task.report_file != "result.json"
                or any(
                    not isinstance(case, WholeBoneCase)
                    or specimens[case.source_specimen].source != WHOLE_BONE_PROTOCOL_SOURCES.get(task.protocol)
                    for case in cases
                )
                or len({case.animal_id for case in cases}) != len(cases)
                or all(case.truncated for case in task.hidden_cases)
            ):
                raise ValueError(f"{task.id}: invalid whole-bone task contract")
            source = (
                specimens[task.source_specimen].attribution
                if task.source_specimen in specimens
                else SOURCE_ATTRIBUTION[task.source_specimen]
            )
            if (task.source_licence, task.source_doi) != (source.licence, source.doi):
                raise ValueError(f"{task.id}: attribution does not match {task.source_specimen}")
            yield task
