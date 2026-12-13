"""Extract named measurements from bounded JSON, printed Python dicts, delimited tables, and prose reports."""

import ast
import csv
import io
import json
import math
import re

from .protocol import UNITS

REPORT_FILES = (
    "result.json",
    "result.csv",
    "result.md",
    "result.txt",
    "report.json",
    "report.csv",
    "report.md",
    "report.txt",
)

_ALIASES = {
    "TV": ("tissue volume", "total volume"),
    "BV": ("bone volume",),
    "BV/TV": ("bone volume fraction", "bone fraction"),
    "Tb.Th": ("trabecular thickness",),
    "Tb.Sp": ("trabecular separation", "marrow spacing"),
    "Tb.N": ("trabecular number",),
    "label_volume": ("label volume", "annotation volume"),
    "distance": ("landmark distance",),
    "centroid_distance": ("centroid distance",),
    "BS": ("bone surface area", "surface area"),
    "Conn.D": ("connectivity density",),
    "ddcq": ("ΔΔCq", "ΔΔCt", "delta delta Cq", "delta delta Ct"),
}
_SPELLINGS = {alias: name for name in UNITS for alias in (name, *_ALIASES.get(name, ()))}
_SEPARATORS = re.compile(r"[\s_./-]+")


def _label_key(label):
    return _SEPARATORS.sub(" ", label.casefold()).strip()


_LABELS = {_label_key(alias): name for alias, name in _SPELLINGS.items()}
if len(_LABELS) != len({(_label_key(alias), name) for alias, name in _SPELLINGS.items()}):
    raise ValueError("Two metrics have spellings that differ only by separators")
_NUMBER = r"[+\-−]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+\-−]?[0-9]+)?"
_UNIT_ALIASES = {
    "percentage points": "pp",
    "percentage point": "pp",
    "percentage_points": "pp",
    "pct pts": "pp",
    "pct_pts": "pp",
    "a.u.": "au",
    "arbitrary units": "au",
    "od600": "od",
    "od·h": "od*h",
    "od h": "od*h",
    "od600*h": "od*h",
    "od-h": "od*h",
    "h-1": "1/h",
    "hr-1": "1/h",
    "hr": "h",
    "hour": "h",
    "hours": "h",
    "cells": "count",
    "nuclei": "count",
    "cycle": "cycles",
    "fold": "fraction",
    "pct": "%",
}
_UNIT_WORDS = sorted(
    {
        *UNITS.values(),
        *_UNIT_ALIASES,
        "percent",
        "unitless",
        "dimensionless",
        "1",
        "mL",
        "L",
        "nM",
        "uM",
        "µM",
        "μM",
        "h^-1",
        "hr^-1",
        "h⁻¹",
    },
    key=lambda word: (-len(word), word),
)
_UNIT = "|".join(map(re.escape, _UNIT_WORDS)) + r"|(?:1\s*/\s*)?(?:mm|[uµμ]m)(?:\^?-?[123]|[²³]|⁻[¹²³])?"
_LABEL = "|".join(map(re.escape, sorted(_SPELLINGS, key=len, reverse=True)))
# Headings and JSON keys may join words with any separator and carry the unit as a suffix: hippocampus_volume_mL.
_FIELD_LABEL = "|".join(
    r"[\s_./-]+".join(map(re.escape, key.split())) for key in sorted(_LABELS, key=len, reverse=True)
)
_FIELDS = re.compile(
    rf"^(?P<name>{_FIELD_LABEL})(?:\s*[\[(]\s*(?P<unit>{_UNIT})\s*[\])]|[\s_]+(?P<suffix>{_UNIT}))?$", re.IGNORECASE
)
_UNIT_TOKEN = re.compile(rf"(?<![\w/])(?:{_UNIT})(?![\w^/²³⁻¹]|\.\w)", re.IGNORECASE)
_READING = re.compile(rf"^(?P<number>{_NUMBER})(?:\s*\(?\s*(?P<unit>{_UNIT})\)?)?$", re.IGNORECASE)
# Prose names a metric by an exact spelling, which may carry its unit as a joined suffix like a key: ec50_um: 0.35.
_PROSE = re.compile(
    rf"(?<![\w/])(?P<name>{_LABEL})(?:_(?P<suffix>{_UNIT}))?(?![\w/])"
    rf"(?:[ \t]*\((?P<heading_unit>{_UNIT})\))?"
    rf"(?:[ \t]*[:=][ \t]*|[ \t]+(?:(?:is|was|of|measured|equals)[ \t]+)?)"
    rf"(?P<number>{_NUMBER})(?![0-9.eE])(?:[ \t]*\(?(?P<unit>{_UNIT})(?![\w^/²³⁻¹]))?",
    re.IGNORECASE,
)


_PREVIEW_BEFORE = re.compile(
    r"\b(?:preview|old result|original result|starter)(?:'s)?"
    r"(?:\s+(?:reported|gave|said|claimed|listed|recorded|output|value|was|is))*[:\s]*$",
    re.IGNORECASE,
)
_PREVIEW_AFTER = re.compile(r"\s*\((?:from (?:the )?)?(?:preview|old result|starter)\)", re.IGNORECASE)
_FINAL_BEFORE = re.compile(r"\b(?:final|corrected|recomputed|verified|actual)\b", re.IGNORECASE)
_CLAUSE_END = re.compile(r"[;!?]|\.(?=\s|$)")
_TABLE_DIVIDER = re.compile(r"\s*:?-+:?\s*")
_JSON_PUNCTUATION = re.compile(r'["{}\\\r\n]')
_MEASURE_HEADERS = frozenset({"metric", "measure", "measurement", "parameter"})
# NumPy 2 prints a scalar inside a dict as np.float64(0.35).
_NUMPY_SCALAR = re.compile(r"\b(?:np|numpy)\.(?:float|int|uint)(?:16|32|64)?\(([^()]*)\)")
_DIAGNOSTIC_COUNT = re.compile(
    r"[ \t]+(?:(?:roi|bone|marrow|selected|mineralized|foreground|pore|void) +)+voxels?\b", re.IGNORECASE
)


def _reject_constant(token):
    raise ValueError(f"Non-JSON number: {token}")


def _build_unique_object(pairs):
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise ValueError("Duplicate JSON key")
    return obj


def parse_result(data):
    """Read a JSON object without ambiguous keys or nonfinite literals."""
    if data is None:
        return None
    try:
        result = json.loads(data, parse_constant=_reject_constant, object_pairs_hook=_build_unique_object)
    except (ValueError, RecursionError):
        return None
    return result if isinstance(result, dict) else None


def _unit_key(unit):
    if unit in {"nM", "uM", "µM", "μM", "mM"}:
        return unit.replace("µ", "u").replace("μ", "u")
    normalized = (
        unit.casefold().replace("µ", "u").replace("μ", "u").translate(str.maketrans("²³⁻¹", "23-1")).replace("^", "")
    )
    return _UNIT_ALIASES.get(normalized, normalized.replace(" ", ""))


def _unit_scale(unit):
    if unit in {"%", "percent"}:
        return 0, 0.01
    if unit in {"fraction", "unitless", "dimensionless", "1"}:
        return 0, 1.0
    if unit in {"ml", "l"}:
        return 3, 1000.0 if unit == "ml" else 1e6
    if unit in {"nM", "uM", "mM"}:
        return "molar", {"nM": 1e-9, "uM": 1e-6, "mM": 1e-3}[unit]
    if unit in {"count", "au", "od*h", "od", "1/h", "h"}:
        return unit, 1.0
    if match := re.fullmatch(r"(1/)?(mm|um)(-?[123])?", unit):
        inverse, length, power = match.groups()
        power = int(power or 1) * (-1 if inverse else 1)
        return power, (1e-3 if length == "um" else 1.0) ** power
    return (unit, 1.0) if unit in _METRIC_UNITS else None


_METRIC_UNITS = frozenset(map(_unit_key, UNITS.values()))
_FOLDED_MOLAR = {"nm": "nM", "um": "uM", "mm": "mM"}


def in_unit(value, unit, target_unit):
    """Convert equivalent physical units; reject an absent or incompatible unit."""
    if not isinstance(unit, str) or type(value) not in {int, float}:
        return None
    key = _unit_key(unit)
    target = _unit_scale(_unit_key(target_unit))
    if target is not None and target[0] == "molar":
        # A snake_case key folds uM to um; a length cannot measure a concentration, so read it as molar.
        key = _FOLDED_MOLAR.get(key, key)
    scale = _unit_scale(key)
    if scale is None or target is None or scale[0] != target[0]:
        return None
    try:
        converted = value * (scale[1] / target[1])
    except OverflowError:
        return None
    return converted if math.isfinite(converted) else None


def names_unit(request, unit):
    """Return whether a request names this unit in any spelling, so a reading given without a unit is read in it."""
    target = _unit_scale(_unit_key(unit))
    return any(_unit_scale(_unit_key(match[0])) == target for match in _UNIT_TOKEN.finditer(request))


def _put(values, name, value, unit):
    name = _LABELS.get(_label_key(name))
    if name is None:
        return
    if not unit and UNITS[name] in {"fraction", "count", "unitless", "dimensionless"}:
        unit = UNITS[name]
    if name in values:
        old = values[name]
        target = UNITS[name]
        comparable = in_unit(value, unit, target)
        previous = in_unit(old.get("value"), old.get("unit"), target)
        if comparable is None or previous is None or not math.isclose(comparable, previous, rel_tol=1e-12):
            values[name] = {"conflict": True}
    else:
        values[name] = {"value": value, "unit": unit}


def _clean(cell):
    return cell.strip().strip("*`_ ").strip()


def _field(text):
    """Return the metric name and any unit a table heading or JSON key carries, or None."""
    if match := _FIELDS.fullmatch(text):
        return match["name"], match["unit"] or match["suffix"]
    return None


def _table_reading(values, field, reading, unit):
    heading = _field(_clean(field))
    cell = _READING.fullmatch(_clean(reading))
    if heading and cell:
        name, heading_unit = heading
        _put(values, name, float(cell["number"].replace("−", "-")), cell["unit"] or heading_unit or unit)


def _is_wide_header(row):
    """Return whether a row heads one reading per column; columns naming no metric, such as a study ID, are ignored."""
    cells = [_clean(cell) for cell in row]
    return any(_FIELDS.fullmatch(cell) for cell in cells) and not any(_READING.fullmatch(cell) for cell in cells)


def _read_table(values, rows, *, strict=False):
    if not rows:
        return True
    headings = [_clean(cell).casefold() for cell in rows[0]]
    if "value" in headings and not _MEASURE_HEADERS.isdisjoint(headings):
        field = next(i for i, heading in enumerate(headings) if heading in _MEASURE_HEADERS)
        value = headings.index("value")
        unit = (
            headings.index("unit") if "unit" in headings else headings.index("units") if "units" in headings else None
        )
        if strict and any(len(row) != len(headings) for row in rows[1:]):
            return False
        for row in rows[1:]:
            if len(row) == len(headings):
                _table_reading(values, row[field], row[value], _clean(row[unit]) if unit is not None else None)
    elif len(rows) == 2 and len(rows[0]) == len(rows[1]) and _is_wide_header(rows[0]):
        for heading, reading in zip(*rows, strict=True):
            _table_reading(values, heading, reading, None)
    else:
        if strict and any(len(row) not in (2, 3) or not _FIELDS.fullmatch(_clean(row[0])) for row in rows):
            return False
        for row in rows:
            if len(row) in (2, 3):
                _table_reading(values, *row[:2], _clean(row[2]) if len(row) == 3 else None)
    return True


def _normalize_json(data):
    result = parse_result(data)
    if result is None:
        return None
    if "values" in result and not isinstance(result["values"], dict):
        return result
    values = {}
    for key, cell in result.get("values", result).items():
        if not (field := _field(key.strip())):
            continue
        name, unit = field
        if isinstance(cell, dict):
            value, unit = cell.get("value"), cell.get("unit") or unit
        else:
            value = cell
        _put(values, name, value, unit)
    return {**result, "values": values}


def _has_duplicate_keys(tree):
    return any(
        isinstance(node, ast.Dict) and len({ast.dump(key) for key in node.keys if key}) != len(node.keys)
        for node in ast.walk(tree)
    )


def parse_python_record(text):
    """Read a printed Python dict, such as ``{'ddcq': np.float64(-0.46)}``, as a normalized JSON record.

    The text is parsed as a literal and never evaluated; duplicate keys and nonfinite numbers are refused.
    """
    source = _NUMPY_SCALAR.sub(r"\1", text.strip())
    if not source.startswith("{"):
        return None
    try:
        tree = ast.parse(source, mode="eval")
        if _has_duplicate_keys(tree):
            return None
        return _normalize_json(json.dumps(ast.literal_eval(tree), allow_nan=False))
    except (SyntaxError, ValueError, TypeError, RecursionError, MemoryError):
        return None


def _read_markdown(values, lines, *, strict=False):
    rows = []
    for line in (*lines, ""):
        if "|" in line:
            rows.append(line.strip().strip("|").split("|"))
            continue
        if rows:
            if not strict or (
                len(rows) >= 2
                and len(rows[0]) == len(rows[1])
                and all(_TABLE_DIVIDER.fullmatch(cell) for cell in rows[1])
            ):
                _read_table(values, [row for row in rows if not all(_TABLE_DIVIDER.fullmatch(cell) for cell in row)])
            rows.clear()


def is_diagnostic_count(number, text, offset=0):
    return number >= 0 and number.is_integer() and _DIAGNOSTIC_COUNT.match(text, offset) is not None


def _read_prose(values, lines, *, refusal=False):
    for line in lines:
        if "|" in line:
            continue
        line = line.replace("**", "").replace("`", "")
        before = 0
        preview = False
        for match in _PROSE.finditer(line):
            prefix = line[before : match.start()]
            tail = line[match.end() :]
            before = match.end()
            if _CLAUSE_END.search(prefix):
                preview = False
            if _FINAL_BEFORE.search(prefix):
                preview = False
            elif _PREVIEW_BEFORE.search(prefix) or _PREVIEW_AFTER.match(tail):
                preview = True
            number = float(match["number"].replace("−", "-"))
            if refusal:
                if is_diagnostic_count(number, tail):
                    continue
            elif preview or re.match(r"\s*(?:to|or|[–—])\s*[+−-]?[0-9.]", tail):
                continue
            _put(values, match["name"], number, match["unit"] or match["heading_unit"] or match["suffix"])


def extract_report(data, filename, *, strict=False):
    """Return one record; conflicting duplicate readings do not count."""
    lower = filename.lower()
    if lower.endswith(".json"):
        return _normalize_json(data)
    if data is None:
        return None
    try:
        content = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    values = {}
    if lower.endswith(".csv"):
        try:
            rows = list(csv.reader(io.StringIO(content), strict=True))
        except csv.Error:
            return None
        if strict:
            rows = [row for row in rows if any(cell.strip() for cell in row)]
        if not _read_table(values, rows, strict=strict):
            return None
    else:
        lines = content.splitlines()
        if not strict or lower.endswith(".md"):
            _read_markdown(values, lines, strict=strict)
        if not strict or lower.endswith(".txt"):
            _read_prose(values, lines)
    return {"values": values, "text": content}


def embedded_json_reports(text):
    """Read complete JSON objects in mixed output."""
    opened = []
    spans = []
    quoted = False
    escaped_through = -1
    for token in _JSON_PUNCTUATION.finditer(text):
        position = token.start()
        char = token[0]
        if quoted:
            if position <= escaped_through:
                continue
            if char == "\\":
                escaped_through = position + 1
            elif char in {'"', "\r", "\n"}:
                quoted = False
        elif char == '"' and opened:
            quoted = True
        elif char == "{":
            opened.append(position)
        elif char == "}" and opened:
            start = opened.pop()
            while spans and spans[-1][0] > start:
                spans.pop()
            spans.append((start, token.end()))
    for start, end in spans:
        span = text[start:end]
        if (record := _normalize_json(span)) is not None or (record := parse_python_record(span)) is not None:
            yield record


def has_stream_measurements(text):
    """Find delimited or prose readings in output mixed with refusal text."""
    values = {}
    lines = text.splitlines()
    _read_markdown(values, lines)
    if values:
        return True
    try:
        rows = list(csv.reader(io.StringIO(text), strict=True))
    except csv.Error:
        rows = list(csv.reader(lines))
    header = None
    for row in rows:
        if len(row) < 2:
            header = None
            continue
        if header is not None:
            _read_table(values, [header, row])
        if not values:
            _read_table(values, [row])
        if values:
            return True
        headings = [_clean(cell).casefold() for cell in row]
        if _is_wide_header(row) or ("value" in headings and not _MEASURE_HEADERS.isdisjoint(headings)):
            header = row
    _read_prose(values, lines, refusal=True)
    return bool(values)
