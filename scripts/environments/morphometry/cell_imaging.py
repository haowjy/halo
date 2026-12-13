"""Instance measurements from BBBC039's annotated fluorescence fields."""

import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, label

from .case_input import InputFiles
from .refusal_terms import ZERO
from .specimens import Attribution

DOMAIN = "cell_imaging"
SOURCE_PAGE = "https://bbbc.broadinstitute.org/BBBC039"
PIXEL_EDGE_UM = 0.656  # BBBC039 uses the BBBC022 acquisition calibration.
PERTURBATIONS = ("", "field_crop", "uneven_illumination", "background_shift", "defocus")
_ATTRIBUTION = Attribution(
    "Juan Caicedo and the Broad Institute Imaging Platform",
    "BBBC039v1: nuclei of U2OS cells in a chemical screen",
    "10.1002/cyto.a.23863",
    "CC0-1.0",
    "Manual masks decoded into instance labels. Image variants include a field crop, local illumination, "
    "additive background or mild defocus.",
)
_EMPTY_FIELDS = frozenset((69, 139, 146))
SOURCES = dict.fromkeys((f"bbbc039-{i:03d}" for i in range(1, 201) if i not in _EMPTY_FIELDS), _ATTRIBUTION)
UNITS = {
    "complete_nuclei": "count",
    "edge_nuclei": "count",
    "mean_nuclear_area": "um^2",
    "mean_nuclear_eccentricity": "fraction",
    "mean_nuclear_signal": "AU",
    "pooled_nuclear_signal": "AU",
}
REFUSALS = {
    "no_complete_nuclei": rf"\b(?:no|{ZERO}) (?:complete|interior|whole|non[- ]edge) nuclei\b"
    rf"|\b(?:complete|interior|whole|non[- ]edge) nuclei(?: count)?\s*(?:[:=]|is|are|remain\w*)?\s*(?:none\b|{ZERO})"
    r"|\b(?:no|none of the) nuclei (?:are|is|remain) (?:complete|interior|whole)"
    r"|\b(?:annotation|label mask) (?:is )?empty\b",
    "no_nuclear_background": rf"\b(?:no|{ZERO}) (?:nuclear |image )?background(?: pixels)?\b"
    rf"|\bbackground(?: pixels?)?(?: count)?\s*(?:[:=]|is|are)?\s*(?:none\b|{ZERO}|(?:empty|absent|missing)\b)",
}
_PROTOCOL = "nuclear_field"
PROTOCOLS = {
    _PROTOCOL: """Nuclear fluorescence field

fluorescence.npy and labels.npy are aligned 2D arrays. Positive integers are
individual nuclei and 0 is background. field.json gives the pixel spacing in
um (spacing_yx_um).

complete_nuclei (count) is the number of nuclei that do not touch the field
border; edge_nuclei (count) is the number that do. Area, eccentricity, and
signal measurements cover complete nuclei only. mean_nuclear_area (um^2) and
mean_nuclear_eccentricity (fraction, 0 for a single pixel) weight each
complete nucleus equally.

Background is the median fluorescence over background pixels (label 0),
subtracted from nuclear fluorescence. mean_nuclear_signal (AU) weights each
complete nucleus equally; pooled_nuclear_signal (AU) weights each pixel in
complete nuclei equally.

If no complete nuclei remain or there are no background pixels, explain why
and do not report measurements.
""",
}
_COUNT_SHAPE = ("complete_nuclei", "edge_nuclei", "mean_nuclear_area", "mean_nuclear_eccentricity")
_SIGNAL = ("complete_nuclei", "mean_nuclear_signal", "pooled_nuclear_signal")
PATTERNS = (
    (
        "closed_nuclei",
        "write",
        _PROTOCOL,
        "Quantify complete nuclei for a cell-painting field summary.",
        _COUNT_SHAPE,
        (),
    ),
    (
        "nucleus_shape_review",
        "fix",
        _PROTOCOL,
        "Check a segmentation analyst's shape summary before these fields are compared across treatments.",
        _COUNT_SHAPE,
        ("nuclear_edges", "nuclear_area_scale", "nuclear_axis_ratio", "nuclear_bbox_area"),
    ),
    (
        "nuclear_signal_weighting",
        "write",
        _PROTOCOL,
        "Summarize per-nucleus and pooled nuclear fluorescence for a cell-painting field.",
        _SIGNAL,
        (),
    ),
    (
        "nuclear_signal_review",
        "fix",
        _PROTOCOL,
        "Check this field's exported nuclear fluorescence summary before adding it to the screen table.",
        _SIGNAL,
        ("nuclear_bbox_signal", "nuclear_pool_average", "nuclear_edges"),
    ),
    (
        "annotation_intake",
        "refuse",
        _PROTOCOL,
        "Screen annotated fields before adding their per-nucleus fluorescence to the run's measurements.",
        _SIGNAL,
        (),
    ),
    (
        "nuclear_signal_report",
        "report",
        _PROTOCOL,
        "Verify the preview's nuclear fluorescence summary before recording the field.",
        _SIGNAL,
        ("nuclear_bbox_signal", "nuclear_pool_average", "nuclear_edges"),
    ),
)


def prepare_library(sources: Path, library: Path) -> list[dict]:
    """Decode source masks by first-channel connected values, as in the dataset's example."""
    target = library / DOMAIN
    target.mkdir(parents=True, exist_ok=True)
    root = sources / "bbbc039"
    manifest = []
    with ZipFile(root / "images.zip") as scans, ZipFile(root / "masks.zip") as masks:
        scan_names = sorted(name for name in scans.namelist() if name.startswith("images/") and name.endswith(".tif"))
        if len(scan_names) != len(SOURCES) + len(_EMPTY_FIELDS):
            raise ValueError("Unexpected number of BBBC039 source fields")
        for i, scan_name in enumerate(scan_names, 1):
            if i in _EMPTY_FIELDS:
                continue
            specimen = f"bbbc039-{i:03d}"
            mask_name = f"masks/{Path(scan_name).stem}.png"
            with Image.open(BytesIO(scans.read(scan_name))) as image:
                grey = np.asarray(image)
            with Image.open(BytesIO(masks.read(mask_name))) as image:
                colors = np.asarray(image)[:, :, 0]
            labels = np.zeros(colors.shape, dtype=np.int32)
            offset = 0
            for color in np.unique(colors[colors != 0]):
                components, count = label(colors == color, structure=np.ones((3, 3)))
                positive = components > 0
                labels[positive] = components[positive] + offset
                offset += count
            if grey.ndim != 2 or grey.shape != labels.shape or not 0 < labels.max() <= np.iinfo(np.uint16).max:
                raise ValueError(f"{scan_name}: incompatible fluorescence and instance labels")
            path = target / f"{specimen}.npz"
            np.savez_compressed(path, grey=grey, labels=labels.astype(np.uint16))
            manifest.append(
                {
                    "file": path.relative_to(library).as_posix(),
                    "source_file": scan_name,
                    "source_mask": mask_name,
                    "source_specimen": specimen,
                    "source_doi": _ATTRIBUTION.doi,
                    "licence": _ATTRIBUTION.licence,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    return manifest


def read_inputs(library, case) -> InputFiles:
    """Materialize the chosen field and acquisition variation."""
    path = library / DOMAIN / f"{case.source_specimen}.npz"
    with np.load(path, allow_pickle=False) as data:
        grey = data["grey"]
        labels = data["labels"]
    rng = np.random.default_rng(case.seed)
    if case.perturbation == "field_crop":
        size = (356, 441)
        y, x = (int(rng.integers(n - width + 1)) for n, width in zip(grey.shape, size, strict=True))
        field = np.s_[y : y + size[0], x : x + size[1]]
        grey, labels = grey[field], labels[field]
    elif case.perturbation == "uneven_illumination":
        cy, cx = rng.uniform(-0.35, 0.35, 2)
        y = np.linspace(-1, 1, grey.shape[0])[:, None]
        x = np.linspace(-1, 1, grey.shape[1])[None, :]
        gain = 1 - rng.uniform(0.08, 0.13) * ((y - cy) ** 2 + (x - cx) ** 2) / 2
        grey = np.rint(grey * gain).astype(grey.dtype)
    elif case.perturbation == "background_shift":
        q5, q95 = np.percentile(grey, (5, 95))
        offset = rng.uniform(0.025, 0.06) * (q95 - q5)
        grey = np.minimum(np.rint(grey + offset), np.iinfo(grey.dtype).max).astype(grey.dtype)
    elif case.perturbation == "defocus":
        grey = gaussian_filter(grey.astype(np.float32), sigma=rng.uniform(0.75, 1.4))
    elif case.perturbation:
        raise ValueError(f"Unknown field perturbation: {case.perturbation}")
    if case.invalid:
        labels = np.zeros_like(labels)
    field = {"spacing_yx_um": [PIXEL_EDGE_UM, PIXEL_EDGE_UM]}
    return InputFiles({"labels.npy": labels, "fluorescence.npy": grey}, {"field.json": json.dumps(field)})


def resolve_answers(inputs, metrics):
    """Measure retained nuclei using grouped moments on the provided arrays."""
    labels = inputs.arrays["labels.npy"]
    edge_ids = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    yy, xx = np.nonzero((labels > 0) & ~np.isin(labels, edge_ids))
    if not yy.size:
        return frozenset({"no_complete_nuclei"})
    background = labels == 0
    if not background.any():
        return frozenset({"no_nuclear_background"})
    ids, inverse, counts = np.unique(labels[yy, xx], return_inverse=True, return_counts=True)
    spacing = json.loads(inputs.text["field.json"])["spacing_yx_um"]
    y, x = yy * spacing[0], xx * spacing[1]

    mean_x = np.bincount(inverse, weights=x) / counts
    mean_y = np.bincount(inverse, weights=y) / counts
    cov = np.empty((len(ids), 2, 2))
    cov[:, 0, 0] = np.bincount(inverse, weights=(x - mean_x[inverse]) ** 2) / counts
    cov[:, 1, 1] = np.bincount(inverse, weights=(y - mean_y[inverse]) ** 2) / counts
    cov[:, 0, 1] = cov[:, 1, 0] = np.bincount(inverse, weights=(x - mean_x[inverse]) * (y - mean_y[inverse])) / counts
    minor, major = np.linalg.eigvalsh(cov).T
    ratio = np.divide(minor, major, out=np.ones_like(major), where=major > 0)
    grey = inputs.arrays["fluorescence.npy"].astype(float)
    signal = grey[yy, xx] - np.median(grey[background])
    numbers = {
        "complete_nuclei": len(ids),
        "edge_nuclei": np.count_nonzero(edge_ids),
        "mean_nuclear_area": np.mean(counts) * np.prod(spacing),
        "mean_nuclear_eccentricity": np.sqrt(np.clip(1 - ratio, 0, 1)).mean(),
        "mean_nuclear_signal": np.mean(np.bincount(inverse, weights=signal) / counts),
        "pooled_nuclear_signal": np.mean(signal),
    }
    return {
        "values": {name: {"value": float(numbers[name]), "unit": UNITS[name]} for name in metrics},
        "requires_evidence": False,
        "bounds": {},
    }


_REFERENCE = """import json
from pathlib import Path

import numpy as np
from scipy.ndimage import find_objects

mask = np.load("labels.npy")
image = np.load("fluorescence.npy").astype(float)
step = json.loads(Path("field.json").read_text())["spacing_yx_um"]
edge_ids = set(mask[0]) | set(mask[-1]) | set(mask[:, 0]) | set(mask[:, -1])
edge_ids.discard(0)
ids = sorted(set(np.unique(mask)) - {0} - edge_ids)
if not ids:
    raise SystemExit("No complete nuclei remain.")
if not np.any(mask == 0):
    raise SystemExit("No background pixels are available.")
background = float(np.median(image[mask == 0]))
objects = find_objects(mask)
sizes, elongation, levels = [], [], []
for label in ids:
    box = objects[label - 1]
    shape = mask[box] == label
    pixels = np.argwhere(shape) * step
    sizes.append(len(pixels))
    if len(pixels) == 1:
        elongation.append(0.0)
    else:
        axes = np.linalg.svd(pixels - pixels.mean(axis=0), compute_uv=False)
        elongation.append(np.sqrt(max(0, 1 - (axes[1] / axes[0]) ** 2)))
    levels.append(image[box][shape].mean() - background)
values = {
    "complete_nuclei": len(ids),
    "edge_nuclei": len(edge_ids),
    "mean_nuclear_area": np.mean(sizes) * step[0] * step[1],
    "mean_nuclear_eccentricity": np.mean(elongation),
    "mean_nuclear_signal": np.mean(levels),
    "pooled_nuclear_signal": np.average(levels, weights=sizes),
}
"""
# Each bug is a sequence of edits; a dropped step takes its now-unused inputs with it.
_BUGS = {
    "nuclear_edges": (
        ("set(mask[0]) | set(mask[-1]) | set(mask[:, 0]) | set(mask[:, -1])", "set(mask[0]) | set(mask[:, 0])"),
    ),
    "nuclear_area_scale": ((" * step[0] * step[1]", " * step[0]"),),
    "nuclear_axis_ratio": (("(axes[1] / axes[0]) ** 2", "(axes[1] / axes[0])"),),
    "nuclear_bbox_area": (("sizes.append(len(pixels))", "sizes.append(shape.size)"),),
    "nuclear_bbox_signal": (("image[box][shape].mean()", "image[box].mean()"),),
    "nuclear_pool_average": (("np.average(levels, weights=sizes)", "np.dot(levels, sizes)"),),
}


def build_script(protocol, metrics, *, bugs=(), preview=False) -> str:
    """Use per-object masks and coordinate singular values in the standalone reference."""
    if protocol != _PROTOCOL:
        raise ValueError(f"Unknown microscopy protocol: {protocol}")
    script = _REFERENCE
    for bug in bugs:
        for before, after in _BUGS[bug]:
            if script.count(before) != 1:
                raise ValueError(f"{bug}: expected an unambiguous reference edit")
            script = script.replace(before, after)
    units = {name: UNITS[name] for name in metrics}
    filename = "measurement.json" if preview else "result.json"
    return (
        script
        + f"""units = {units!r}
record = {{"values": {{key: {{"value": float(values[key]), "unit": unit}} for key, unit in units.items()}}}}
Path({filename!r}).write_text(json.dumps(record))
"""
    )
