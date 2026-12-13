"""Dataset recipe and the exact arrays and text supplied to a case."""

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np


@dataclass(frozen=True)
class DatasetCase:
    seed: int
    source_specimen: str
    domain: str
    selection: int
    invalid: bool = False
    perturbation: str = ""


WHOLE_BONE = "whole_bone"


@dataclass(frozen=True)
class WholeBoneCase:
    seed: int
    source_specimen: str
    animal_id: str
    truncated: bool = False
    domain: str = field(default=WHOLE_BONE, init=False)

    def __post_init__(self):
        if type(self.seed) is not int or self.seed < 0 or type(self.truncated) is not bool:
            raise ValueError("A whole-bone case needs a nonnegative integer seed and Boolean truncated flag")


@dataclass(frozen=True)
class InputFiles:
    arrays: dict[str, np.ndarray]
    text: dict[str, str]
    binary: dict[str, bytes] = field(default_factory=dict)


@dataclass(frozen=True)
class CohortMember:
    source_specimen: str
    animal_id: str
    crop_index: int


@dataclass(frozen=True)
class CohortCase:
    seed: int
    members: tuple[CohortMember, ...]
    domain: ClassVar[str] = "cohort"

    @property
    def source_specimen(self) -> str:
        return self.members[0].source_specimen
