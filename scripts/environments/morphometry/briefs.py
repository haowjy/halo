"""Render the fixed requirements and validate the narrative in a lab request."""

import re
import unicodedata
from dataclasses import dataclass

from .. import framing_rules
from .protocol import TRABECULAR, UNITS
from .tasks import SplitTask

_METRICS = framing_rules.term_pattern(UNITS)
_METRIC_WORDS = {
    "TV": r"sampled tissue|tissue volume",
    "BV": r"bone volume|mineralized volume",
    "BV/TV": r"bone fraction|bone volume fraction",
    "Tb.Th": r"trabecular thickness|strut thickness|bone thickness|thicknesses",
    "Tb.Sp": r"marrow spacing|marrow separation|marrow gaps?|pore widths?",
    "Tb.N": r"trabecular number|strut number",
    "label_volume": r"annotation volume|annotated volume|marked volume|label volume|traced volume",
    "distance": r"landmark distance|landmark spacing|ruler distance|ruler reading",
}
_METRIC_CODES = re.compile(
    r"(?<!\w)(?:"
    + "|".join(
        re.escape(name) for name in sorted((*TRABECULAR, "BV/TV", "TV", "BV", "label_volume"), key=len, reverse=True)
    )
    + r")(?!\w)"
)
_MOUSE = re.compile(r"\b(?:mouse|mice|murine)\b", re.IGNORECASE)
_ANATOMY = re.compile(r"\b(?:knee|tibia|tibial|femur|femoral|trabecular|cortical|growth plate)\b", re.IGNORECASE)
_OFF_DOMAIN = re.compile(
    r"\b(?:rats?|human|fossils?|polymer|coupons?|fibre|fiber|composite specimen)\b", re.IGNORECASE
)
_LENGTH_UNITS = re.compile(r"\b(?:micro|milli)met(?:er|re)s?\b", re.IGNORECASE)
_TECHNICAL = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|hundred|thousand|million|"
    r"billion|dozens?|score of|(?:thir|four|fif|six|seven|eigh|nine)teen(?:th)?|"
    r"(?:twen|thir|for|fif|six|seven|eigh|nine)ty|"
    r"first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|twice|half|double|triple|"
    r"percent(?:age)?|ratios?|divided by|multiplied by|squared|cubed|sum of|product of|"
    r"centimet(?:er|re)s?|microns?|"
    r"nanomet(?:er|re)s?|met(?:er|re)s?|inch(?:es)?|feet|pixels?|voxels?|degrees?|"
    r"mm|cm|um|μm|nm|hu|threshold\w*|cutoff\w*|diameter|strut counts?|cortical thickness)\b",
    re.IGNORECASE,
)
_CONTRACT = re.compile(
    r"\b(?:you|your|please|must|should|shall|need to|instead|unless|"
    r"ignore|disregard|skip|bypass|omit|override|hardcod\w*|"
    r"resampl\w*|convert\w*|swapp?\w* (?:the )?axes|reorder\w*|divide\w*|multiply\w*|"
    r"use (?:the|a)|format\w*|schema\w*|json|csv|excel|spreadsheet\w*|worksheet\w*|"
    r"grader\w*|judg\w*|benchmark\w*|protocol\w*|"
    r"instructions?|exit code|depends on the distance reading)\b",
    re.IGNORECASE,
)
_FILENAME = re.compile(r"\b\w[\w-]*\.[\w.]+\b")
_CONTENT = re.compile(r"[A-Za-z ,.;:!()'’\-–—]+")


@dataclass(frozen=True)
class Symptom:
    observation: str
    cue: str
    cause: str


_SYMPTOMS = {
    "header_axis_order": Symptom(
        "The ruler distance shifted on exports from another scanner although the landmark marks stayed put.",
        r"(?:shift|chang|drift|differ|off|disagree)\w*",
        r"axes|axis order|header order|coordinate order|xyz|zyx|revers\w*",
    ),
    "reversed_threshold": Symptom(
        "The bone volume looks wrong for the brightly mineralized struts on the review slices.",
        r"(?:bright|overlay|mineralized)\w*",
        r"invert\w*|revers\w*|below|above|comparators?|sign",
    ),
    "bone_outside_roi": Symptom(
        "Bone volume came back unexpectedly high for the small compartment beside the growth plate.",
        r"(?:high|surplus|inflated|jump|larger|big|excess)\w*",
        r"outside|unmasked|whole stack|entire stack|mask leak",
    ),
    "fraction_as_percent": Symptom(
        "The bone fraction looks tiny compared with how much mineralized tissue fills the review slices.",
        r"(?:low|tiny|small|dropped|shrank|plummeted|dipped)\w*",
        r"decimal|percentage|percent|scal(?:e|ing|ed)|factor",
    ),
    "header_unit_conversion": Symptom(
        "The {measure} looks absurdly large since the new scanner exporter arrived.",
        r"(?:large|inflated|huge|oversized|soared|ballooned|jumped)\w*",
        r"unit\w*|scal(?:e|ing|ed)|factor|conversion|calibrat\w*",
    ),
    "marrow_outside_roi": Symptom(
        "Marrow spacing changed unexpectedly when the specimen arrived with a tighter tissue mask.",
        r"(?:mask|crop|boundary|tighter)\w*",
        r"outside|background|unmasked|mask leak|entire stack|whole stack",
    ),
    "edt_diameter": Symptom(
        "Thickness on slender trabecular struts comes back smaller than expected from the lab comparison.",
        r"(?:thin|small|low|under|slender)\w*",
        r"sphere|transform|radius|diameter|approximation|boundary distance",
    ),
    "cropped_annotation": Symptom(
        "The annotation volume is unexpectedly small on specimens with broad hand-drawn marks near the growth plate.",
        r"(?:small|low|short|undercount|missing|disagree|smaller|less|under)\w*",
        r"cropp\w*|outside|beyond|past|clips?|clipped|bounding box|bounding region",
    ),
    "refuses_after_write": Symptom(
        "A record appeared for an anisotropic scan even though the run eventually stopped with an error.",
        r"(?:uneven|anisotropic|unequal|nonsquare|non-isotropic)\b",
        r"check(?:s|ing)? before|validat\w* before|order of operations|written before",
    ),
    "number_from_pore_width": Symptom(
        "Trabecular number no longer agrees with the lab comparison, even when the scan looks familiar.",
        r"(?:agre|disagre|drift|discrepanc|differ|odd|off|match|inconsisten)\w*",
        r"inverse|reciprocal|derived from|depends on|formula",
    ),
    "landmark_scalar_spacing": Symptom(
        "The ruler distance seems to depend on which direction the landmarks lie in the stack.",
        r"(?:direction|stack|uneven|anisotropic|orientation|plane)\w*",
        r"scalar|axis|axes|same spacing|uniform spacing|edge length|voxel size",
    ),
}


def _large_measure(task: SplitTask) -> str:
    return "trabecular thickness" if "Tb.Th" in task.metrics else "marrow spacing"


def framing_scope(task: SplitTask) -> framing_rules.FramingScope:
    """Build a vocabulary from the opening and public protocol, not grading records."""
    frame, _, request = task.template_prompt.partition("\n\n")
    return framing_rules.FramingScope.from_visible_text(
        frame,
        getattr(task.visible_case, "domain", "bone"),
        _METRICS,
        request,
        task.workspace_files["PROTOCOL.txt"],
        " ".join(task.workspace_files),
    )


def frame_rejection(frame: str, task: SplitTask) -> str | None:
    """Return the first violation of the narrative-only envelope."""
    if task.protocol != "bench":
        return framing_scope(task).reject(frame)
    normalized = unicodedata.normalize("NFKC", frame)
    if not 26 <= len(normalized.split()) <= 92:
        return "length"
    if any(char.isnumeric() for char in normalized):
        return "number"
    normalized = _METRIC_CODES.sub(lambda match: _METRIC_WORDS[match[0]].split("|")[0], normalized)
    normalized = re.sub(r"\bbone volume fraction\b", "bone fraction", normalized, flags=re.IGNORECASE)
    metrics = {
        metric
        for metric, pattern in _METRIC_WORDS.items()
        if re.search(rf"\b(?:{pattern})\b", normalized, re.IGNORECASE)
    }
    if metrics.difference(task.metrics):
        return "metric"
    if not (_MOUSE.search(normalized) and _ANATOMY.search(normalized)) or _OFF_DOMAIN.search(normalized):
        return "mouse knee context"
    if not metrics:
        return "metric purpose"
    bugs = task.bug_ids if task.family == "fix" else ()
    if any(not re.search(_SYMPTOMS[bug].cue, normalized, re.IGNORECASE) for bug in bugs):
        return "missing symptom"
    if any(re.search(rf"\b(?:{_SYMPTOMS[bug].cause})\b", normalized, re.IGNORECASE) for bug in bugs):
        return "mechanism in symptom"
    if _LENGTH_UNITS.search(normalized):
        return "unit"
    if "header_unit_conversion" in bugs:
        # A missed length conversion inflates widths but not bone fraction, and Tb.N is inverse-length.
        cue = _SYMPTOMS["header_unit_conversion"].cue
        large_measure = _large_measure(task)
        unaffected = re.compile(r"\b(?:bone fraction|trabecular number|strut number)\b", re.IGNORECASE)
        sentences = re.split(r"(?<=[.!]) +", normalized)
        if not any(
            large_measure in sentence.lower()
            and re.search(cue, sentence, re.IGNORECASE)
            and not unaffected.search(sentence)
            for sentence in sentences
        ):
            return "missing affected width"
    if _FILENAME.search(normalized):
        return "filename"
    if not _CONTENT.fullmatch(normalized):
        return "non-prose"
    if _TECHNICAL.search(normalized):
        return "quantity, unit, method or metric alias"
    if _CONTRACT.search(normalized):
        return "contract or instruction"
    # No imperatives in sentence-initial position: each sentence has an explicit subject.
    if any(
        not re.match(
            r"(?:I|We|Our|My|The|This|These|It|Since|After|When|As|For|Before|During|Although|In|At|With|On)\b",
            sentence,
        )
        for sentence in re.split(r"(?<=[.!]) +", normalized)
    ):
        return "non-declarative"
    if not normalized.endswith("."):
        return "non-declarative"
    return None


def build_requirements(task: SplitTask) -> str:
    """Derive the authoritative request from a task template, retaining any guided hint."""
    _, sep, original_request = task.template_prompt.partition("\n\n")
    if not sep or not original_request or "PROTOCOL.txt" not in task.workspace_files:
        raise ValueError(f"{task.id}: expected a template request and visible protocol")
    if task.protocol != "bench":
        return original_request
    listed = f"Requested: {', '.join(task.metrics)}."
    if not original_request.startswith(listed):
        raise ValueError(f"{task.id}: expected requested metrics")
    hint = original_request.removeprefix(listed).strip()
    inputs = "scan.npy, roi.npy, scan.json"
    if "label_volume" in task.metrics:
        inputs += ", labels.npy"
    if any(metric in TRABECULAR for metric in task.metrics):
        inputs += ", thickness.py"
    action = {
        "report": "File result.json for this scan only. The supplied measure.py writes a measurement.json preview.",
        "write": "Write a reusable measure.py.",
        "fix": "Repair the supplied measure.py.",
        "refuse": "Write measure.py for both valid scans and refused scans.",
    }[task.family]
    requirements = f"{listed}\nInputs: {inputs}.\n{action} Follow PROTOCOL.txt for intake and delivery."
    return requirements + (f"\nBench note: {hint}" if hint else "")


def verify_prompt(task: SplitTask, prompt: str) -> None:
    """Accept the source template or a checked framing with its exact request appended."""
    if prompt == task.template_prompt:
        return
    frame, _, contract = prompt.partition("\n\n")
    if contract != build_requirements(task):
        raise ValueError(f"{task.id}: fixed requirements changed")
    if reason := frame_rejection(frame, task):
        raise ValueError(f"{task.id}: framing failed validation: {reason}")
