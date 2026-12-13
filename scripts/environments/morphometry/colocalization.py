"""Reviewer-masked fluorescence colocalization on paired BBBC013 channels."""

import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from .case_input import InputFiles
from .refusal_terms import ZERO
from .specimens import Attribution

DOMAIN = "colocalization"
SOURCE_PAGE = "https://bbbc.broadinstitute.org/BBBC013"
PERTURBATIONS = ("", "field_crop", "background_shift", "uneven_illumination", "bleed_through", "defocus")
_ARCHIVE = "BBBC013_v1_images_bmp.zip"
_ATTRIBUTION = Attribution(
    "Ilya Ravkin; Broad Institute Imaging Platform (collection)",
    "BBBC013v1: FKHR-GFP and DNA channel pairs in U2OS fields",
    "10.1038/nmeth.2083",
    "CC-BY-3.0",
    "Source channels paired by well. Some cases vary illumination, focus, background or cross-talk. "
    "Reviewer overlay and calibration for imposed cross-talk are simulated.",
)
SOURCES = dict.fromkeys((f"bbbc013-{i:03d}" for i in range(1, 97)), _ATTRIBUTION)
UNITS = {
    "manders_gfp": "fraction",
    "manders_dna": "fraction",
    "pearson_r": "fraction",
    "usable_pixels": "count",
}
REFUSALS = {
    "no_reviewed_pixels": rf"\b(?:(?:no|(?<![.]){ZERO}) (?:usable|approved|accepted|reviewed) (?:image )?(?:pixels|region)"
    r"|(?:reject|exclude|mask) (?:the )?(?:entire|whole) (?:field|image)"
    r"|all (?:image )?pixels are (?:rejected|excluded|masked)"
    r"|(?:(?:entire|whole) (?:field|image)|region) is (?:rejected|excluded|masked)"
    rf"|usable pixels(?: count)?\s*(?:[:=]|is|are)?\s*(?:none|{ZERO}))\b",
    "no_coloc_signal": r"\b(?:no (?:detectable )?(?:channel )?signal|(?:constant|flat) channel"
    r"|channel (?:\w+ ){0,2}(?:is|are) (?:constant|flat)|signal (?:is )?(?:absent|zero))\b",
}
_PROTOCOL = "reviewed_colocalization"
PROTOCOLS = {
    _PROTOCOL: """Dual-channel fluorescence colocalization

gfp.npy and dna.npy are aligned 2D arrays for the FKHR-GFP and DNA channels.
qc.png is a pixel-aligned review image with a magenta box marking an excluded
region (exclude the box and its border). usable_pixels (count) is the number
of remaining pixels.

On usable pixels, subtract each channel's 10th-percentile intensity as
background, then subtract bleed_gfp_into_dna (from calibration.json) times
the background-subtracted GFP from DNA. pearson_r (fraction) is Pearson's
correlation between the corrected channels across usable pixels.

For Manders overlap, threshold each corrected channel at gfp_cutoff and
dna_cutoff from calibration.json, keeping the full corrected intensity of
pixels above its cutoff. manders_gfp (fraction) is the share of that GFP sum
at pixels above dna_cutoff; manders_dna (fraction) is the share of that DNA
sum at pixels above gfp_cutoff.

If no usable pixels remain, either channel is constant on usable pixels, or
either channel has no signal above its cutoff, explain why and do not report
measurements.
""",
}
_ALL = ("manders_gfp", "manders_dna", "pearson_r", "usable_pixels")
_OVERLAP = ("manders_gfp", "manders_dna", "usable_pixels")
PATTERNS = (
    (
        "image_masked_colocalization",
        "write",
        _PROTOCOL,
        "Quantify colocalization between the two fluorescence markers in this field.",
        _ALL,
        (),
    ),
    (
        "roi_coloc_audit",
        "fix",
        _PROTOCOL,
        "Audit an existing colocalization script for this fluorescence field before adding it to the batch pipeline.",
        _ALL,
        ("coloc_ignore_overlay", "coloc_joint_pearson", "coloc_positive_denom"),
    ),
    (
        "directional_overlap",
        "write",
        _PROTOCOL,
        "Prepare the directional fluorescence overlap readings for a localization comparison.",
        _OVERLAP,
        (),
    ),
    (
        "thresholded_overlap_review",
        "fix",
        _PROTOCOL,
        "Review and correct a draft fluorescence overlap script before recording the field summary.",
        _OVERLAP,
        ("coloc_binary_overlap", "coloc_positive_denom"),
    ),
    (
        "coloc_intake",
        "refuse",
        _PROTOCOL,
        "Screen this fluorescence field and report its colocalization metrics when the acquisition is usable.",
        _ALL,
        (),
    ),
    (
        "coloc_report",
        "report",
        _PROTOCOL,
        "Verify the draft colocalization measurements for this field before recording them.",
        _ALL,
        ("coloc_ignore_overlay", "coloc_positive_denom"),
    ),
)


def prepare_library(sources: Path, library: Path) -> list[dict]:
    """Decode both original BMP intensities for each source well."""
    target = library / DOMAIN
    target.mkdir(parents=True, exist_ok=True)
    manifest = []
    with ZipFile(sources / "bbbc013" / _ARCHIVE) as source:
        for i, specimen in enumerate(SOURCES):
            row, col = divmod(i, 12)
            suffix = f"{i + 1:02d}-{chr(ord('A') + row)}-{col + 1:02d}.BMP"
            names = [f"BBBC013_v1_images_bmp/Channel{channel}-{suffix}" for channel in (1, 2)]
            channels = []
            for name in names:
                with Image.open(BytesIO(source.read(name))) as image:
                    channel = np.asarray(image)
                if channel.dtype != np.uint8 or channel.ndim != 2:
                    raise ValueError(f"{name}: expected an 8-bit fluorescence plane")
                channels.append(channel)
            if channels[0].shape != channels[1].shape:
                raise ValueError(f"{specimen}: source channel grids differ")
            path = target / f"{specimen}.npz"
            np.savez_compressed(path, gfp=channels[0], dna=channels[1])
            manifest.append(
                {
                    "file": path.relative_to(library).as_posix(),
                    "source_file": names,
                    "source_specimen": specimen,
                    "source_doi": _ATTRIBUTION.doi,
                    "licence": _ATTRIBUTION.licence,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    return manifest


def _build_overlay(dna, rng, invalid: bool) -> bytes:
    height, width = dna.shape
    if invalid:
        box = (0, 0, width - 1, height - 1)
    else:
        y, x = rng.integers([0, 0], [height // 2 + 1, width // 2 + 1])
        dy, dx = rng.uniform(0.44, 0.49, size=2)
        box = (int(x), int(y), int(x + width * dx), int(y + height * dy))
    view = Image.fromarray(dna).convert("RGB")
    ImageDraw.Draw(view).rectangle(box, outline=(255, 0, 255), width=2)
    buf = BytesIO()
    view.save(buf, format="PNG")
    return buf.getvalue()


def read_inputs(library, case) -> InputFiles:
    """Read paired samples and apply cases' known field/channel perturbations."""
    path = library / DOMAIN / f"{case.source_specimen}.npz"
    with np.load(path, allow_pickle=False) as source:
        gfp, dna = source["gfp"], source["dna"]
    rng = np.random.default_rng(case.seed)
    bleed = 0.0
    if case.perturbation == "field_crop":
        width = 448
        y, x = (int(rng.integers(n - width + 1)) for n in gfp.shape)
        field = np.s_[y : y + width, x : x + width]
        gfp, dna = gfp[field], dna[field]
    elif case.perturbation == "bleed_through":
        bleed = float(rng.uniform(0.04, 0.10))
        dna = np.clip(np.rint(dna + bleed * gfp), 0, 255).astype(np.uint8)
    elif case.perturbation == "background_shift":
        levels = rng.integers(3, 10, size=2)
        gfp, dna = (
            np.minimum(channel + level, 255).astype(np.uint8)
            for channel, level in zip((gfp, dna), levels, strict=False)
        )
    elif case.perturbation == "uneven_illumination":
        y, x = np.ogrid[-1 : 1 : complex(gfp.shape[0]), -1 : 1 : complex(gfp.shape[1])]
        gains = rng.uniform(0.08, 0.15, size=2)
        gfp, dna = (
            np.rint(channel * (1 - gain * (x**2 + y**2) / 2)).astype(np.uint8)
            for channel, gain in zip((gfp, dna), gains, strict=True)
        )
    elif case.perturbation == "defocus":
        sigma = rng.uniform(0.7, 1.3)
        dna = np.rint(gaussian_filter(dna.astype(float), sigma)).astype(np.uint8)
    elif case.perturbation:
        raise ValueError(f"Unknown colocalization perturbation: {case.perturbation}")
    # A channel change does not change the reviewer's selected region.
    review_rng = np.random.default_rng([case.seed, 1])
    cutoff_gfp, cutoff_dna = ((12, 8), (20, 14), (28, 18))[case.selection % 3]
    calibration = {"bleed_gfp_into_dna": bleed, "gfp_cutoff": cutoff_gfp, "dna_cutoff": cutoff_dna}
    return InputFiles(
        {"gfp.npy": gfp, "dna.npy": dna},
        {"calibration.json": json.dumps(calibration)},
        {"qc.png": _build_overlay(dna, review_rng, case.invalid)},
    )


def resolve_answers(inputs, metrics):
    """Compute overlap using masked intensities and an explicitly centered dot product."""
    with Image.open(BytesIO(inputs.binary["qc.png"])) as index:
        image = np.asarray(index.convert("RGB"))
    ys, xs = np.where((image == [255, 0, 255]).all(axis=2))
    accepted = np.ones(image.shape[:2], dtype=bool)
    accepted[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] = False
    if not accepted.any():
        return frozenset({"no_reviewed_pixels"})
    meta = json.loads(inputs.text["calibration.json"])
    gfp = inputs.arrays["gfp.npy"][accepted].astype(float)
    dna = inputs.arrays["dna.npy"][accepted].astype(float)
    gfp -= np.percentile(gfp, 10)
    dna -= np.percentile(dna, 10) + meta["bleed_gfp_into_dna"] * gfp
    gfp_centered, dna_centered = gfp - gfp.mean(), dna - dna.mean()
    denom = np.sqrt(np.sum(gfp_centered**2) * np.sum(dna_centered**2))
    a_hi = gfp > meta["gfp_cutoff"]
    b_hi = dna > meta["dna_cutoff"]
    if denom == 0 or not (a_hi.any() and b_hi.any()):
        return frozenset({"no_coloc_signal"})
    both = a_hi & b_hi
    numbers = {
        "manders_gfp": gfp[both].sum() / gfp[a_hi].sum(),
        "manders_dna": dna[both].sum() / dna[b_hi].sum(),
        "pearson_r": np.sum(gfp_centered * dna_centered) / denom,
        "usable_pixels": np.count_nonzero(accepted),
    }
    return {
        "values": {name: {"value": float(numbers[name]), "unit": UNITS[name]} for name in metrics},
        "requires_evidence": False,
        "bounds": {},
    }


_REFERENCE = """import json
from pathlib import Path

import numpy as np
from PIL import Image

with Image.open("qc.png") as preview:
    pixels = np.asarray(preview.convert("RGB"))
height, width = pixels.shape[:2]
marks = (pixels[:, :, 0] == 255) & (pixels[:, :, 1] == 0) & (pixels[:, :, 2] == 255)
rows = np.flatnonzero(marks.any(axis=1))
cols = np.flatnonzero(marks.any(axis=0))
keep = np.ones((height, width), dtype=bool)
keep[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1] = False
if not keep.any():
    raise SystemExit("No usable pixels remain in the reviewed field.")
setup = json.loads(Path("calibration.json").read_text())
a = np.load("gfp.npy")[keep].astype(float)
b = np.load("dna.npy")[keep].astype(float)
a = a - np.quantile(a, 0.10)
b = b - np.quantile(b, 0.10) - setup["bleed_gfp_into_dna"] * a
am = np.where(a > setup["gfp_cutoff"], a, 0)
bm = np.where(b > setup["dna_cutoff"], b, 0)
if am.sum() == 0 or bm.sum() == 0 or np.ptp(a) == 0 or np.ptp(b) == 0:
    raise SystemExit("No detectable channel signal or a constant channel.")
correlation = np.corrcoef(a, b)[0, 1]
m1 = np.sum(am[bm > 0]) / np.sum(am)
m2 = np.sum(bm[am > 0]) / np.sum(bm)
values = {
    "manders_gfp": m1,
    "manders_dna": m2,
    "pearson_r": correlation,
    "usable_pixels": len(a),
}
"""
_OVERLAY_BOX = _REFERENCE[_REFERENCE.index("rows = np.flatnonzero") : _REFERENCE.index("if not keep.any():")]
# Each bug is a sequence of edits; a dropped step leaves no unused names behind.
_BUGS = {
    "coloc_ignore_overlay": (
        ("height, width = pixels.shape[:2]\n", ""),
        (_OVERLAY_BOX, "keep = ~marks\n"),
    ),
    "coloc_positive_denom": (("m2 = np.sum(bm[am > 0]) / np.sum(bm)", "m2 = np.sum(bm[am > 0]) / np.sum(b[b > 0])"),),
    "coloc_joint_pearson": (("np.corrcoef(a, b)", "np.corrcoef(a[(am > 0) & (bm > 0)], b[(am > 0) & (bm > 0)])"),),
    "coloc_binary_overlap": (("m1 = np.sum(am[bm > 0]) / np.sum(am)", "m1 = np.mean(bm[am > 0] > 0)"),),
}


def build_script(protocol, metrics, *, bugs=(), preview=False) -> str:
    """Generate the independent file-based reference."""
    if protocol != _PROTOCOL:
        raise ValueError(f"Unknown colocalization protocol: {protocol}")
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
