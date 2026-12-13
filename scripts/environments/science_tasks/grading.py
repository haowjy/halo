"""Score scientific reports against trusted answers and observed inputs."""

import json
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?")
LABELS = ("yes", "no", "maybe")
MIN_QUOTE = 20
EVIDENCE_SECTION = re.compile(r"\[(?:METHODS|RESULTS)\]\n([^\n]+)")
LICENCES = {"CC0-1.0", "CC-BY-2.0", "CC-BY-2.5", "CC-BY-3.0", "CC-BY-4.0", "MIT", "Apache-2.0"}


@dataclass(frozen=True)
class Task:
    id: str
    family: Literal["pubmedqa", "research_compute"]
    split: Literal["train", "held-out"]
    prompt: str
    files: dict[str, str]
    answer: dict[str, str]
    tolerance: dict[str, str]
    sources: dict[str, dict[str, str]]

    def __post_init__(self) -> None:
        if not self.sources or any(
            not source["source"] or not source["url"] or source["license"] not in LICENCES
            for source in self.sources.values()
        ):
            raise ValueError(f"{self.id}: missing source attribution or nonpermissive license")
        if self.family == "research_compute":
            if (
                not self.answer
                or self.answer.keys() != self.tolerance.keys()
                or any(
                    not NUMBER.fullmatch(answer)
                    or not NUMBER.fullmatch(tolerance := self.tolerance[metric])
                    or Decimal(tolerance) <= 0
                    for metric, answer in self.answer.items()
                )
            ):
                raise ValueError(f"{self.id}: expected numeric answers and positive absolute tolerances")
        elif (
            self.family != "pubmedqa"
            or self.answer.keys() != {"pmid", "answer"}
            or self.answer["answer"] not in LABELS
            or self.tolerance
            or not any(len(section) >= MIN_QUOTE for section in self.evidence_sections)
        ):
            raise ValueError(f"{self.id}: expected a labelled target paper with METHODS or RESULTS")

    @property
    def evidence_sections(self) -> list[str]:
        paper = self.files[f"papers/pmid_{self.answer['pmid']}.txt"]
        return EVIDENCE_SECTION.findall(paper)


def _object(response: str) -> dict | None:
    """Use the last report object, not a competing object earlier in the explanation."""
    if len(response) > 4096:
        return None
    decoder = json.JSONDecoder(parse_int=str, parse_float=str)
    try:
        output = decoder.decode(response.strip())
    except (ValueError, RecursionError):
        # A fence is just surrounding text. Skip the full span of each decoded
        # object so a nested object cannot replace the enclosing report.
        output, end = None, 0
        for match in re.finditer(r"\{", response):
            if match.start() >= end:
                try:
                    output, end = decoder.raw_decode(response, match.start())
                except (ValueError, RecursionError):
                    continue
    return output if isinstance(output, dict) else None


def grade(task: Task, response: str, observed: list[str]) -> float:
    """Require successful workspace tool use and, for literature, an observed quote."""
    if not observed or (output := _object(response)) is None:
        return 0.0
    if task.family == "pubmedqa":
        quote = output.get("quote")
        return float(
            output.keys() == {"answer", "pmid", "quote"}
            and all(output[key] == value for key, value in task.answer.items())
            and isinstance(quote, str)
            and len(quote.strip()) >= MIN_QUOTE
            and any(quote in section for section in task.evidence_sections)
            and any(quote in content for content in observed)
        )
    if output.keys() != task.answer.keys():
        return 0.0
    return float(
        all(
            isinstance(value, str)
            and NUMBER.fullmatch(value)
            and abs(Decimal(value) - Decimal(task.answer[key])) <= Decimal(task.tolerance[key])
            for key, value in output.items()
        )
    )
