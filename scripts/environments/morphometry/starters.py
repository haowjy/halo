"""Reference styles and the local edits that produce starter scripts."""

from pathlib import Path

_DIRECTORY = Path(__file__).parent
REFERENCES = {
    "procedural": (_DIRECTORY / "reference.py").read_text(encoding="utf-8"),
    "functions": (_DIRECTORY / "reference_functions.py").read_text(encoding="utf-8"),
    "region": (_DIRECTORY / "reference_region.py").read_text(encoding="utf-8"),
}

_EDITS = {
    "header_axis_order": (('    if header["spacing_order"] == "xyz":\n        spacing = spacing[::-1]\n', ""),),
    "reversed_threshold": (("hu > threshold", "hu < threshold"),),
    "bone_outside_roi": (("bone = roi & (hu > threshold)", "bone = hu > threshold"),),
    "fraction_as_percent": (('"BV/TV": 100 * fraction', '"BV/TV": fraction'),),
    "header_unit_conversion": (
        ('    to_mm = {"mm": 1.0, "um": 0.001}[meta["spacing_unit"]]\n', ""),
        ('by_axis[axis] * to_mm for axis in "zyx"', 'by_axis[axis] for axis in "zyx"'),
    ),
    "marrow_outside_roi": (("pore = np.logical_and(roi, ~bone)", "pore = ~bone"),),
    "edt_diameter": (
        ("from thickness import local_thickness", "from scipy.ndimage import distance_transform_edt"),
        (
            "    return local_thickness(phase).sum(dtype=np.float64)",
            "    return (2 * distance_transform_edt(phase)).sum(dtype=np.float64)",
        ),
    ),
    "cropped_annotation": (
        (
            'labels = np.load(self.directory / "labels.npy", mmap_mode="r")',
            'labels = np.load(self.directory / "labels.npy", mmap_mode="r")[self.box]',
        ),
    ),
    "refuses_after_write": (
        ("        self.check_sphere_grid(required)\n", ""),
        (
            "        measurement = Region(Path.cwd()).report()",
            "        region = Region(Path.cwd())\n        measurement = region.report()\n"
            '        Path("result.json").write_text(json.dumps(measurement))\n'
            '        region.check_sphere_grid(region.header["metrics"])',
        ),
        ('\n    Path("result.json").write_text(json.dumps(measurement))', ""),
    ),
    "number_from_pore_width": (
        ('"Tb.Th" in required or "Tb.N" in required', '"Tb.Th" in required'),
        ('if "Tb.Sp" in required:', 'if "Tb.Sp" in required or "Tb.N" in required:'),
        ('percent / 100 / table["Tb.Th"][0]', '1 / table["Tb.Sp"][0]'),
    ),
    "landmark_scalar_spacing": (
        ("from math import sqrt", "from math import dist"),
        (
            "            squared = ((b - a) ** 2 * dx**2 for a, b, dx in zip(first, second, self.voxel_mm, strict=True))\n"
            '            table["distance"] = (sqrt(sum(squared)), "mm")',
            '            table["distance"] = (dist(first, second) * self.voxel_mm[0], "mm")',
        ),
    ),
}


def _replace_source_anchor(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected one reference-script anchor: {before!r}")
    return source.replace(before, after, 1)


def build_starter(style: str, bugs: tuple[str, ...] = (), *, report: bool = False) -> str:
    """Return a standalone script with the selected edits, or a report preview."""
    source = REFERENCES[style]
    for bug in bugs:
        for before, after in _EDITS[bug]:
            source = _replace_source_anchor(source, before, after)
    if report:
        source = _replace_source_anchor(source, '"result.json"', '"measurement.json"')
    return "\n".join(line.rstrip() for line in source.splitlines()) + "\n"
