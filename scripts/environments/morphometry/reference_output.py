"""Match runnable starter output to the requested lab record."""

import re

_STANDARD_RECORD = re.compile(
    r"^units = \{[^\n]*\}\n"
    r'record = \{"values": \{(?P<var>key|name): \{"value": (?P<expr>[^,]+), "unit": unit\} '
    r"for (?P=var), unit in units\.items\(\)\}\}\n",
    re.MULTILINE,
)
_SCAN_RECORD = (
    'record = {"values": {key: {"value": scalars[key], "unit": units[key]} for key in metadata["metrics"]}}\n'
)
_ARCHIVE_RECORD = re.compile(
    r"^requested = \{[^\n]*\}\n"
    r'rows = \{key: \{"value": summary\[key\], "unit": units\} for key, units in requested\.items\(\)\}\n'
    r'Path\((?P<file>[^)]+)\)\.write_text\(json\.dumps\(\{"values": rows\}\)\)\n',
    re.MULTILINE,
)
_COHORT_RECORD = re.compile(
    r'Path\((?P<file>[^)]+)\)\.write_text\(json\.dumps\(\{"values": \{\n'
    r'    key: \{"value": values\[key\], "unit": units\[key\]\} for key in metrics\n'
    r"\}\}\)\)\n",
    re.MULTILINE,
)
_UNITS_LINE = re.compile(r"^units = \{[^\n]*\}\n", re.MULTILINE)


def plain_starter_output(source: str, metrics: tuple[str, ...]) -> str:
    """Write plain ``{metric: number}`` JSON from a starter, without a units map or ``values`` wrapper."""
    if match := _STANDARD_RECORD.search(source):
        var, expr = match.group("var", "expr")
        replacement = f"record = {{{var}: {expr} for {var} in {metrics!r}}}\n"
        return source[: match.start()] + replacement + source[match.end() :]
    if _SCAN_RECORD in source:
        updated = _UNITS_LINE.sub("", source, count=1)
        return updated.replace(_SCAN_RECORD, 'record = {key: scalars[key] for key in metadata["metrics"]}\n', 1)
    if match := _ARCHIVE_RECORD.search(source):
        replacement = (
            f"rows = {{key: summary[key] for key in {metrics!r}}}\n"
            f"Path({match.group('file')}).write_text(json.dumps(rows))\n"
        )
        return source[: match.start()] + replacement + source[match.end() :]
    if match := _COHORT_RECORD.search(source):
        updated = (
            source[: match.start()]
            + f"Path({match.group('file')}).write_text(json.dumps({{key: values[key] for key in metrics}}))\n"
            + source[match.end() :]
        )
        return _UNITS_LINE.sub("", updated, count=1)
    raise ValueError("Unrecognized starter JSON output block")


def build_output_script(source: str, filename: str) -> str:
    """Use the requested record format in both the starter and the reference."""
    if filename == "result.json":
        return source
    return (
        source
        + f"""

import csv as _csv
import json as _json
from pathlib import Path as _Path

_original = _Path("result.json")
_values = _json.loads(_original.read_text())["values"]
_rows = [(name, entry["value"], entry["unit"]) for name, entry in _values.items()]
_output = _Path({filename!r})
if _output.suffix == ".csv":
    with _output.open("w", newline="") as _stream:
        _writer = _csv.writer(_stream)
        _writer.writerow(("Metric", "Value", "Unit"))
        _writer.writerows(_rows)
elif _output.suffix == ".md":
    _output.write_text("| Metric | Value | Unit |\\n|---|---|---|\\n" +
                       "".join(f"| {{name}} | {{value}} | {{unit}} |\\n" for name, value, unit in _rows))
else:
    _output.write_text("".join(f"{{name}}: {{value}} {{unit}}\\n" for name, value, unit in _rows))
_original.unlink()
"""
    )
