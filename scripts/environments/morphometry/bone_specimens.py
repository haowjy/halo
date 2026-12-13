"""Source records for dataset and animal holdouts in the bone-first release."""

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field, fields
from functools import lru_cache
from math import isfinite
from pathlib import Path
from typing import Literal, get_args

from .specimens import ATTRIBUTION, Attribution

BONE_MANIFEST = "bone-specimens.jsonl"
DEFAULT_HOLDOUT = "stephens"
DEFAULT_TRAIN_SOURCE_CAP = 0.4
BONE_SPLIT_SETTINGS = "bone-split.json"
ANIMAL_CAP = 72
_ID = re.compile(r"[a-zA-Z0-9_+.-]+")
BoneSplitUnit = Literal["animal", "species"]


def _is_positive_number(value: object) -> bool:
    return type(value) is int and value > 0 or type(value) is float and isfinite(value) and value > 0


@dataclass(frozen=True)
class BoneSpecimen:
    scan_id: str
    animal_id: str
    source: str
    species: str
    anatomy: str
    disease_model: str | None
    group: str | None
    time_point: str | None
    creator: str
    title: str
    licence: str
    doi: str
    voxel_size_um: float | None = None
    mask_method: str | None = None

    def __post_init__(self):
        if (
            not _ID.fullmatch(self.source)
            or not self.species
            or not _ID.fullmatch(self.scan_id)
            or not self.scan_id.startswith(f"{self.source}-")
            or not self.animal_id.startswith(f"{self.source}:")
            or not all((self.anatomy, self.creator, self.title, self.licence, self.doi))
            or (self.voxel_size_um is not None and not _is_positive_number(self.voxel_size_um))
        ):
            raise ValueError(f"Invalid bone specimen: {self.scan_id!r}")

    @property
    def attribution(self):
        return Attribution(self.creator, self.title, self.doi, self.licence, "Cropped and measured on the task grid")

    def metadata(self):
        """Return the documented study context, omitting unknown values."""
        return {
            key: value
            for key in ("species", "anatomy", "disease_model", "group", "time_point")
            if (value := getattr(self, key)) is not None
        }


def parse_volume_record(row):
    """Read a converted scan row, with one adapter for the original six scans."""
    scan_id = row.get("scan_id", f"{row['source']}-{row['id']}")
    source = row["source"]
    legacy = ATTRIBUTION.get(scan_id)
    animal = row.get("animal_id")
    if animal is None and legacy is not None:
        if source == "hasi":
            _, age, number, _ = row["id"].split("-")
            animal = f"hasi:F9-{age}-{number}"
            row = {
                **row,
                "anatomy": "knee",
                "time_point": f"{age.removesuffix('wk')} weeks",
            }
        elif source == "zenzes":
            animal = f"zenzes:{row['id']}"
            row = {**row, "anatomy": "lumbar spine"}
    if animal is None:
        raise ValueError(f"{scan_id}: missing animal identity")
    licence = row.get("license", row.get("licence"))
    licence = {"CC0": "CC0-1.0", "CC0 1.0": "CC0-1.0", "CC BY 4.0": "CC-BY-4.0"}.get(licence, licence)
    voxel_size = row.get("voxel_size_um")
    return BoneSpecimen(
        scan_id,
        animal,
        source,
        row.get("species") or ("mouse" if legacy is not None else ""),
        row.get("anatomy"),
        row.get("disease_model"),
        row.get("group"),
        row.get("time_point"),
        row.get("source_creator") or (legacy.creator if legacy else ""),
        row.get("source_title") or (legacy.title if legacy else ""),
        licence,
        row.get("doi") or (legacy.doi if legacy else ""),
        1000 * max(row["spacing_zyx_mm"]) if voxel_size is None else voxel_size,
        row.get("mask_method"),
    )


@lru_cache
def load_bone_specimens(library: Path) -> dict[str, BoneSpecimen]:
    """Read the immutable release-local lookup, or return empty for legacy releases."""
    path = library / BONE_MANIFEST
    if not path.is_file():
        return {}
    records = [BoneSpecimen(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]
    result = {record.scan_id: record for record in records}
    if not result or len(result) != len(records):
        raise ValueError("Bone manifest is empty or repeats a scan ID")
    return result


@dataclass(frozen=True)
class BoneSourcePolicy:
    split_unit: BoneSplitUnit = "animal"
    allow_spheres: bool = True
    sphere_max_voxel_um: float | None = None

    def __post_init__(self):
        if self.split_unit not in get_args(BoneSplitUnit) or type(self.allow_spheres) is not bool:
            raise ValueError("A bone source needs split_unit animal or species and a Boolean allow_spheres")
        if self.sphere_max_voxel_um is not None and not _is_positive_number(self.sphere_max_voxel_um):
            raise ValueError("Bone sphere spacing limit must be positive and finite")

    def supports_spheres(self, specimen: BoneSpecimen) -> bool:
        maximum = self.sphere_max_voxel_um
        return self.allow_spheres and (
            maximum is None or (specimen.voxel_size_um is not None and specimen.voxel_size_um <= maximum)
        )


DEFAULT_SOURCE_POLICIES = {
    **dict.fromkeys(("hasi", "stephens", "ranzoni", "zenzes", "lee"), BoneSourcePolicy()),
    # Otter source animal IDs identify individual specimens. Lee source animal IDs identify pairs.
    "otter": BoneSourcePolicy(),
    "doube": BoneSourcePolicy(split_unit="species"),
    "zack": BoneSourcePolicy(sphere_max_voxel_um=50),
    "engel": BoneSourcePolicy(allow_spheres=False),
}


@dataclass(frozen=True)
class BoneSplitSettings:
    holdout_source: str = DEFAULT_HOLDOUT
    train_source_cap: float = DEFAULT_TRAIN_SOURCE_CAP
    source_policies: dict[str, BoneSourcePolicy] = field(default_factory=lambda: dict(DEFAULT_SOURCE_POLICIES))

    def __post_init__(self):
        if self.holdout_source not in self.source_policies:
            raise ValueError(f"Unknown bone holdout source: {self.holdout_source!r}")
        if not _is_positive_number(self.train_source_cap) or self.train_source_cap > 1:
            raise ValueError("Train bone source cap must be in (0, 1]")


def parse_source_policies(rows: object) -> dict[str, BoneSourcePolicy]:
    """Read a named policy map supplied by a release or the builder CLI."""
    if not isinstance(rows, dict):
        raise ValueError("Source policies must map dataset IDs to policy objects")
    allowed = {field.name for field in fields(BoneSourcePolicy)}
    policies = {}
    for source, row in rows.items():
        if not isinstance(source, str) or not _ID.fullmatch(source) or not isinstance(row, dict):
            raise ValueError(f"Expected a dataset ID and policy object for {source!r}")
        if unknown := row.keys() - allowed:
            raise ValueError(f"{source}: unknown source policy fields: {sorted(map(str, unknown))}")
        try:
            policies[source] = BoneSourcePolicy(**row)
        except ValueError as error:
            raise ValueError(f"{source}: {error}") from error
    return policies


def load_bone_split_settings(library: Path) -> BoneSplitSettings | None:
    """Read the frozen bone split settings; legacy libraries have none."""
    path = library / BONE_SPLIT_SETTINGS
    if not path.is_file():
        return None
    values = json.loads(path.read_text(encoding="utf-8"))
    if "source_policies" in values:
        values["source_policies"] = parse_source_policies(values["source_policies"])
    return BoneSplitSettings(**values)


def validate_configured_sources(sources: Iterable[str], settings: BoneSplitSettings) -> None:
    """Reject dataset IDs that have no source policy."""
    if missing := set(sources) - settings.source_policies.keys():
        raise ValueError(f"Unconfigured bone sources: {', '.join(sorted(missing))}; add a source policy")
