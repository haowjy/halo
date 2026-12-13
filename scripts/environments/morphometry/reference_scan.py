"""Build standalone scan scripts without exporting the trusted oracle."""

from pathlib import Path
from textwrap import indent

from .protocol import PROTOCOLS

_IMPORTS = """import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from thickness import local_thickness
"""


def _build_body(metrics):
    lines = [
        'spacing = np.array(header["spacing"], dtype=float)',
        'spacing = spacing[[header["spacing_order"].index(axis) for axis in "zyx"]]',
        'spacing = spacing * {"um": 0.001, "mm": 1}[header["spacing_unit"]]',
        'if "roi_bounds_zyx" in header:',
        '    lo, hi = header["roi_bounds_zyx"]',
        "    roi = np.zeros(scan.shape, dtype=bool)",
        "    roi[tuple(slice(a, b) for a, b in zip(lo, hi))] = True",
        "else:",
        '    roi = np.load("roi.npy")',
        "if not roi.any():",
        '    refuse("The ROI is empty.")',
        "cutoff = select_cutoff(scan, roi, header)",
        "high = roi & compare(scan, cutoff)",
    ]
    if "Tb.Sp" in metrics:
        lines.append("low = roi & ~high")
    lines.extend(
        [
            "n_roi = int(roi.sum())",
            "n_high = int(high.sum())",
            "fraction = n_high / n_roi",
            "voxel = float(spacing.prod())",
            'scalars = {"TV": n_roi * voxel, "BV": n_high * voxel, "BV/TV": fraction * fraction_scale}',
        ]
    )
    if {"Tb.Th", "Tb.N", "Tb.Sp"}.intersection(metrics):
        lines.extend(
            [
                "if not np.allclose(spacing, spacing[0], rtol=0.001, atol=0):",
                '    refuse("Sphere measurements require isotropic spacing.")',
            ]
        )
        if {"Tb.Th", "Tb.N"}.intersection(metrics):
            lines.extend(
                [
                    "if not n_high:",
                    '    refuse("There is no bone in the ROI.")',
                    "thickness_mm = local_thickness(high)[high].mean(dtype=float) * spacing[0]",
                    'scalars.update({"Tb.Th": thickness_mm * length_scale, "Tb.N": fraction / thickness_mm})',
                ]
            )
        if "Tb.Sp" in metrics:
            lines.extend(
                [
                    "if not low.any():",
                    '    refuse("There is no marrow in the ROI.")',
                    'scalars["Tb.Sp"] = local_thickness(low)[low].mean(dtype=float) * spacing[0] * length_scale',
                ]
            )
    if "BS" in metrics:
        lines.append('scalars["BS"] = exposed_face_area(high, spacing)')
    if "Conn.D" in metrics:
        lines.append('scalars["Conn.D"] = (1 - euler_26(high)) / (n_roi * voxel)')
    if "distance" in metrics:
        lines.extend(
            [
                'a, b = np.array(header["points_zyx"])',
                'scalars["distance"] = np.linalg.norm((b - a) * spacing) * length_scale',
            ]
        )
    if {"label_volume", "centroid_distance"}.intersection(metrics):
        lines.append('labels = np.load("labels.npy")')
        if "label_volume" in metrics:
            lines.append('scalars["label_volume"] = np.count_nonzero(labels == header["label_id"]) * voxel')
        if "centroid_distance" in metrics:
            lines.extend(
                [
                    'a, b = ndi.center_of_mass(np.ones(labels.shape), labels, header["centroid_labels"])',
                    'scalars["centroid_distance"] = np.linalg.norm((np.array(b) - a) * spacing) * length_scale',
                ]
            )
    lines.append("return scalars")
    return "\n".join(lines)


_GEOMETRY = Path(__file__).with_name("geometry.py").read_text(encoding="utf-8").split("def otsu_threshold", 1)[1]
_OTSUS = """def select_cutoff(scan, roi, header):
    levels = scan[roi]
    counts = np.bincount(levels - levels.min()).astype(float)
    if len(counts) == 1:
        return levels.min()
    p = counts.cumsum()[:-1]
    q = counts.sum() - p
    mass = np.cumsum(np.arange(len(counts)) * counts)
    scores = p * q * (mass[:-1] / p - (mass[-1] - mass[:-1]) / q) ** 2
    return levels.min() + np.argmax(scores)
"""
_FIXED = """def select_cutoff(scan, roi, header):
    return header["threshold_hu"]
"""

_EDITS = {
    "full_scan_otsu": ("levels = scan[roi]", "levels = scan.ravel()"),
    "cutoff_tie_otsu": ("compare = np.greater\n", "compare = np.greater_equal\n"),
    "missed_box_end": ("slice(a, b)", "slice(a, b + 1)"),
    "include_tie": ("compare = np.greater\n", "compare = np.greater_equal\n"),
    "exclude_tie": ("compare = np.greater_equal\n", "compare = np.greater\n"),
    "wrong_calibration_axis": (
        'spacing = spacing[[header["spacing_order"].index(axis) for axis in "zyx"]]',
        'spacing = spacing[[header["spacing_order"].index(axis) for axis in "xyz"]]',
    ),
    "use_one_face_scale": ("np.prod(np.delete(spacing, axis))", "spacing[0] ** 2"),
    "unscaled_surface_faces": ("area += faces * np.prod(np.delete(spacing, axis))", "area += faces"),
    "cubic_voxel_volume": ("voxel = float(spacing.prod())", "voxel = float(spacing[0] ** 3)"),
    "tv_whole_scan": ("n_roi = int(roi.sum())", "n_roi = int(scan.size)"),
    "tbsp_voxels": (
        "local_thickness(low)[low].mean(dtype=float) * spacing[0] * length_scale",
        "local_thickness(low)[low].mean(dtype=float)",
    ),
    "cut_surface_boundary": ("int(plane[0].sum() + plane[-1].sum()) + transitions", "transitions"),
    "wrong_euler_sign": ("(1 - euler_26(high))", "(euler_26(high) - 1)"),
    "wrong_euler_denominator": ("(n_roi * voxel)", "(max(1, n_high) * voxel)"),
    "euler_characteristic_as_connectivity": ("(1 - euler_26(high))", "euler_26(high)"),
    "centroid_no_spacing": ("(np.array(b) - a) * spacing", "(np.array(b) - a) * spacing[0]"),
    "label_excludes_outside": ('labels == header["label_id"]', '(labels == header["label_id"]) & roi'),
    "no_grid_check": ("if not np.allclose(spacing, spacing[0], rtol=0.001, atol=0):", "if False:"),
    "wrong_fraction_scale": ("fraction * fraction_scale", "fraction * (100 / fraction_scale)"),
    "assume_unit_voxel_volume": ("voxel = float(spacing.prod())", "voxel = 1.0"),
    "wrong_length_output": ("length_scale = 1000", "length_scale = 1"),
    "wrong_units": ('"unit": units[key]', '"unit": "voxels"'),
    "bone_outside_region": ("high = roi & compare(scan, cutoff)", "high = compare(scan, cutoff)"),
    "invert_phase": ("high = roi & compare(scan, cutoff)", "high = roi & ~compare(scan, cutoff)"),
    "otsu_unweighted_scores": (
        "scores = p * q * (mass[:-1] / p - (mass[-1] - mass[:-1]) / q) ** 2",
        "scores = (mass[:-1] / p - (mass[-1] - mass[:-1]) / q) ** 2",
    ),
    "tbsp_full_volume_mean": (
        "local_thickness(low)[low].mean(dtype=float)",
        "local_thickness(low).mean(dtype=float)",
    ),
    "bvtv_bone_to_marrow": ("fraction = n_high / n_roi", "fraction = n_high / (n_roi - n_high)"),
    "roi_open_start": (
        '        lo, hi = header["roi_bounds_zyx"]\n'
        "        roi = np.zeros(scan.shape, dtype=bool)\n"
        "        roi[tuple(slice(a, b) for a, b in zip(lo, hi))] = True",
        '        hi = header["roi_bounds_zyx"][1]\n'
        "        roi = np.zeros(scan.shape, dtype=bool)\n"
        "        roi[tuple(slice(b) for b in hi)] = True",
    ),
    "wrong_face_normal_area": ("np.prod(np.delete(spacing, axis))", "spacing[axis] * spacing[(axis + 1) % 3]"),
    "one_sided_transitions": (
        "transitions = np.count_nonzero(plane[1:] != plane[:-1])",
        "transitions = np.count_nonzero(plane[1:] & ~plane[:-1])",
    ),
    "euler_unmasked_bone": ("euler_26(high)", "euler_26(compare(scan, cutoff))"),
}


def build_scan_script(protocol_id, metrics, *, bugs=(), preview=False):
    """Build a reference or a deliberately broken starter for the requested analysis."""
    if protocol_id in {"archive", "archive_v6"} and set(metrics) <= {
        "TV",
        "BV",
        "BV/TV",
        "label_volume",
        "centroid_distance",
    }:
        return _build_archive_script(metrics, bugs, preview)
    protocol = PROTOCOLS[protocol_id]
    units = {name: protocol.unit(name) for name in metrics}
    setup = (
        "\n".join(
            [
                f"units = {units!r}",
                f"fraction_scale = {100 if protocol.fraction_unit == '%' else 1}",
                f"length_scale = {1000 if protocol.length_unit == 'um' else 1}",
                f"compare = np.{'greater_equal' if protocol.inclusive else 'greater'}",
            ]
        )
        + "\n"
    )
    threshold = _OTSUS if protocol.threshold_method == "otsu" else _FIXED
    imports = _IMPORTS
    if "Conn.D" not in metrics:
        imports = imports.replace("from itertools import product\n", "")
    if "centroid_distance" not in metrics:
        imports = imports.replace("from scipy import ndimage as ndi\n", "")
    if not {"Tb.Th", "Tb.N", "Tb.Sp"}.intersection(metrics):
        imports = imports.replace("from thickness import local_thickness\n", "")
    source = imports + "\n\n" + setup + "\n\n" + threshold
    if "BS" in metrics or "Conn.D" in metrics:
        geom = _GEOMETRY.split("def exposed_face_area", 1)[1]
        if "Conn.D" not in metrics:
            geom = geom.split("\n\ndef euler_26", 1)[0] + "\n"
        if "BS" not in metrics:
            source += "\n\ndef euler_26" + geom.split("def euler_26", 1)[1]
        else:
            source += "\n\ndef exposed_face_area" + geom
    tail = (
        'metadata = json.loads(Path("scan.json").read_text())\n'
        'scalars = measure(metadata, np.load("scan.npy"))\n'
        'record = {"values": {key: {"value": scalars[key], "unit": units[key]} for key in metadata["metrics"]}}\n'
        f"Path({'measurement.json' if preview else 'result.json'!r}).write_text(json.dumps(record))\n"
    )
    source += (
        "\n\ndef refuse(message):\n    print(message)\n    raise SystemExit(1)\n\n\n"
        "def measure(header, scan):\n" + indent(_build_body(metrics), "    ") + "\n\n\n" + tail
    )
    for bug in bugs:
        before, after = _EDITS[bug]
        if source.count(before) != 1:
            raise ValueError(f"Expected one source block for {bug}: {before}")
        source = source.replace(before, after)
    return source


def _build_archive_script(metrics, bugs, preview):
    fields = {name: PROTOCOLS["archive"].unit(name) for name in metrics}
    com_import = "import math\nfrom scipy.ndimage import center_of_mass\n" if "centroid_distance" in metrics else ""
    code = f"""import json
from pathlib import Path

import numpy as np
{com_import}
meta = json.loads(Path("scan.json").read_bytes())
axes = dict(zip(meta["spacing_order"], meta["spacing"]))
edges = np.array([axes[k] for k in "zyx"]) / (1000 if meta["spacing_unit"] == "um" else 1)
grey = np.load("scan.npy")
if Path("roi.npy").exists():
    region = np.load("roi.npy")
else:
    first, stop = meta["roi_bounds_zyx"]
    region = np.zeros_like(grey, dtype=bool)
    region[tuple(map(slice, first, stop))] = True
if not region.any():
    raise SystemExit("The ROI was empty.")
segment = (grey > meta["threshold_hu"]) & region
samples = region.sum()
mineral = segment.sum()
voxel = float(np.prod(edges))
summary = {{
    "TV": samples * voxel,
    "BV": mineral * voxel,
    "BV/TV": 100 * mineral / samples,
}}
"""
    if {"label_volume", "centroid_distance"}.intersection(metrics):
        code += 'marks = np.load("labels.npy")\n'
        if "label_volume" in metrics:
            code += 'if "label_volume" in meta["metrics"]:\n    summary["label_volume"] = np.count_nonzero(marks == meta["label_id"]) * voxel\n'
        if "centroid_distance" in metrics:
            code += (
                'if "centroid_distance" in meta["metrics"]:\n'
                '    centroids = center_of_mass(np.ones(grey.shape), marks, meta["centroid_labels"])\n'
                '    summary["centroid_distance"] = 1000 * math.dist(*(np.array(centroids) * edges))\n'
            )
    code += f"""requested = {fields!r}
rows = {{key: {{"value": summary[key], "unit": units}} for key, units in requested.items()}}
Path({"measurement.json" if preview else "result.json"!r}).write_text(json.dumps({{"values": rows}}))
"""
    edits = {
        "archive_extent": (
            'first, stop = meta["roi_bounds_zyx"]\n    region = np.zeros_like(grey, dtype=bool)\n'
            "    region[tuple(map(slice, first, stop))] = True",
            'stop = meta["roi_bounds_zyx"][1]\n    region = np.zeros_like(grey, dtype=bool)\n'
            "    region[tuple(map(slice, stop))] = True",
        ),
        "archive_centroid": ("np.array(centroids) * edges", "np.array(centroids) * edges[0]"),
        "archive_centroid_unscaled": ("1000 * math.dist(*(np.array(centroids) * edges))", "math.dist(*centroids)"),
        "archive_mm_centroid": (
            "1000 * math.dist(*(np.array(centroids) * edges))",
            "math.dist(*(np.array(centroids) * edges))",
        ),
        "archive_cubic_voxel": ("voxel = float(np.prod(edges))", "voxel = float(edges[0] ** 3)"),
        "archive_tv_whole_scan": ("samples = region.sum()", "samples = grey.size"),
        "archive_unmasked_bv": (
            'segment = (grey > meta["threshold_hu"]) & region',
            'segment = grey > meta["threshold_hu"]',
        ),
        "archive_fraction_bvtv": ('"BV/TV": 100 * mineral / samples', '"BV/TV": mineral / samples'),
        "archive_labels": ('marks == meta["label_id"]', '(marks == meta["label_id"]) & region'),
        "archive_labels_pooled": ('marks == meta["label_id"]', "marks > 0"),
        "archive_axis_order": (
            'edges = np.array([axes[k] for k in "zyx"])',
            'edges = np.array([axes[k] for k in "yxz"])',
        ),
        "archive_centroid_weighted": (
            'center_of_mass(np.ones(grey.shape), marks, meta["centroid_labels"])',
            'center_of_mass(grey, marks, meta["centroid_labels"])',
        ),
        "archive_bvtv_ratio": (
            '"BV/TV": 100 * mineral / samples',
            '"BV/TV": 100 * mineral / (samples - mineral)',
        ),
    }
    for bug in bugs:
        before, after = edits[bug]
        if code.count(before) != 1:
            raise ValueError(f"Expected one source block for {bug}: {before}")
        code = code.replace(before, after)
    return code
