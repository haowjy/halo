"""Metric names, units and refusal reasons in the task protocol."""

from dataclasses import dataclass, replace
from typing import Final

from .source_plugins import PLUGINS
from .whole_bone_anatomy import PLATE_CLEARANCE_MM, REGION_LENGTH_MM
from .whole_bone_sources import SOURCES

VOLUMES = ("TV", "BV", "BV/TV")
TRABECULAR = ("Tb.Th", "Tb.Sp", "Tb.N")
UNITS: Final = {
    "TV": "mm^3",
    "BV": "mm^3",
    "BV/TV": "%",
    "Tb.Th": "mm",
    "Tb.Sp": "mm",
    "Tb.N": "1/mm",
    "label_volume": "mm^3",
    "distance": "mm",
    "centroid_distance": "mm",
    "BS": "mm^2",
    "Conn.D": "1/mm^3",
    "n_nuclei": "count",
    "mean_nuclear_volume": "um^3",
    "nuclear_volume_cv": "fraction",
    "mean_nuclear_intensity": "AU",
    "mean_relative_auc": "fraction",
    "sd_relative_auc": "fraction",
    "mean_control_auc": "OD*h",
    "paired_p": "fraction",
    "growth_plateau": "OD",
    "growth_rate": "1/h",
    "growth_half_time": "h",
    "n_runs": "count",
    "audit_disagreements": "count",
    **{f"run{i}_ratio": "fraction" for i in range(1, 5)},
    **{name: unit for plugin in PLUGINS.values() for name, unit in plugin.UNITS.items()},
}
BONE_THICKNESS_METRICS = ("Tb.Th", "Tb.N")

LAB_PROTOCOL = """MICRO-CT BENCH | Measurement protocol

Inputs
The scan.npy, roi.npy (Boolean tissue mask), and optional labels.npy
(integer annotations) share a z,y,x array grid. Read voxel spacing,
axis order, unit, threshold_hu, and requested metrics from scan.json.
Intensities are on the stored scan scale (not calibrated HU).

Measurements
- TV (mm^3): total ROI volume.
- BV (mm^3): bone volume inside the ROI (voxels > threshold_hu).
- BV/TV (%): 100 * BV / TV.
- Tb.Th (mm), Tb.Sp (mm): mean maximal-sphere diameter in bone and marrow
  (thickness.py computes voxel diameters on an isotropic grid).
- Tb.N (1/mm): bone volume fraction divided by Tb.Th (mm).
- label_volume (mm^3): full-scan volume of label_id in labels.npy.
- distance (mm): Euclidean distance between the two voxel centers in points_zyx.

Quality gates
Decline with a reason and omit measurements on an empty ROI, or—for
Tb.Th, Tb.Sp, or Tb.N—if voxel spacing is unequal across axes or the
measured phase is absent.

Record
Write result.json with "values": {metric: {"value": number, "unit": string}}
and "evidence": {"spacing_zyx_mm": [dz, dy, dx], "roi_voxels": int, "bone_voxels": int}.
For script requests, measure.py runs with no arguments in the case directory.
For report-only requests, write result.json for this scan.
"""


@dataclass(frozen=True)
class Protocol:
    text: str
    threshold_method: str = "fixed"
    inclusive: bool = False
    length_unit: str = "mm"
    fraction_unit: str = "%"
    requires_evidence: bool = False

    def unit(self, name: str) -> str:
        unit = UNITS[name]
        if unit == "mm":
            return self.length_unit
        if unit == "%":
            return self.fraction_unit
        return unit


_GRID = (
    "Arrays are indexed in z, y, x order. Read voxel spacing, axis order, and unit from scan.json; "
    "intensities are on the stored scan scale (not calibrated HU). "
    "The tissue region is roi.npy when present, or the half-open z, y, x box [lower, upper) in roi_bounds_zyx."
)

_BONE_MEASURES = """
Measurements
- TV, BV (mm^3): total ROI volume and bone volume within the ROI; BV/TV uses the reporting scale above.
- Tb.Th, Tb.Sp: mean maximal-sphere diameter in bone and marrow (in the linear unit above); Tb.N (1/mm): bone volume fraction divided by Tb.Th in mm.
- BS (mm^2): area of exposed bone voxel faces (crop boundary included).
- Conn.D (1/mm^3): (1 - chi) / TV, where chi is the uncorrected 26-connected voxel-cube Euler characteristic of bone.
- label_volume (mm^3): full-scan volume of label_id in labels.npy.
- centroid_distance, distance: Euclidean distance between the centroids of centroid_labels in labels.npy, or between points_zyx.

Quality gates
Decline with a reason and omit measurements on an empty ROI, or—for Tb.Th, Tb.Sp, or Tb.N—when y or x voxel spacing differs from z by more than 0.1% or the required phase is absent.
""".strip()

PROTOCOLS = {
    "bench": Protocol(LAB_PROTOCOL, requires_evidence=True),
    "histogram": Protocol(
        "Trabecular morphometry — Otsu series\n\n"
        "Report linear dimensions in um and BV/TV as a fraction. "
        "Segment bone by global Otsu thresholding of the ROI integer intensities "
        "(lowest threshold on ties; bone is strictly above threshold).\n\n" + _GRID + "\n\n" + _BONE_MEASURES,
        threshold_method="otsu",
        length_unit="um",
        fraction_unit="fraction",
    ),
    "calibration": Protocol(
        "Trabecular morphometry — calibrated series\n\n"
        "Report linear dimensions in mm and BV/TV in percent. "
        "Bone voxels have intensity >= threshold_hu from scan.json.\n\n" + _GRID + "\n\n" + _BONE_MEASURES,
        inclusive=True,
    ),
    "archive": Protocol(
        "Trabecular morphometry — archive series\n\n"
        "Report linear dimensions in um and BV/TV in percent. "
        "Bone voxels have intensity > threshold_hu from scan.json.\n\n" + _GRID + "\n\n" + _BONE_MEASURES,
        length_unit="um",
    ),
}

PROTOCOLS.update(
    {
        "nuclei": Protocol(
            "3D nuclear segmentation\n\n"
            "labels.npy is a 3D instance segmentation aligned with fluorescence.npy in z,y,x order; positive "
            "integers are individual nuclei and 0 is background. scan.json gives the z,y,x voxel spacing in um "
            "(spacing_zyx_um).\n\n"
            "n_nuclei (count) is the number of labeled nuclei. mean_nuclear_volume (um^3) is the unweighted mean "
            "volume per nucleus. nuclear_volume_cv (fraction) is the sample coefficient of variation (sample SD "
            "divided by mean) of those volumes. mean_nuclear_intensity (AU) is the unweighted mean across nuclei "
            "of each nucleus's mean fluorescence.\n\n"
            "If there are no labeled nuclei, explain why and do not report measurements; nuclear_volume_cv also "
            "requires at least two nuclei."
        ),
        "plate": Protocol(
            "Yeast plate growth screen\n\n"
            "Input files are kinetics.csv (columns run, time_h in hours, well, od600 in OD) and "
            "plate_layout.csv (columns well, role: control or sample). "
            "The assay window is 0 to 60 h; net growth is baseline-corrected OD600 relative to each well's "
            "initial reading (floored at 0).\n\n"
            "Within each independent run, the control reference is the median AUC of the control wells (OD*h), "
            "and the run's relative AUC (fraction) is the mean across sample wells of (sample AUC / control median). "
            "Across runs, report mean_control_auc (OD*h, mean of per-run control medians), "
            "mean_relative_auc and sd_relative_auc (fractions, mean and sample SD of per-run relative AUCs), "
            "and paired_p (fraction, two-sided one-sample t-test p-value of per-run relative AUCs against 1). "
            "If any independent run has no usable controls, a control median of zero, or no usable samples, "
            "decline and state the reason without reporting values.\n\n"
            "For growth-curve parameters, take the pointwise median of the baseline-corrected control trajectories "
            "in each run, fit a three-parameter logistic growth curve bounded to growth_plateau in [0, 5] OD, "
            "growth_rate in [0, 5] 1/h, and growth_half_time in [0, 60] h, and average each parameter across runs."
        ),
    }
)


for _name in ("histogram", "calibration", "archive"):
    PROTOCOLS[f"{_name}_v6"] = PROTOCOLS[_name]

_PLATE_V6_QC = (
    "\n\nwell_qc.csv, when present, lists (run, well) pairs excluded by QC. "
    "Exclude any well with a non-finite reading in the window or listed in well_qc.csv."
)
PROTOCOLS["plate_v6"] = replace(
    PROTOCOLS["plate"],
    text=PROTOCOLS["plate"].text + _PLATE_V6_QC,
)
PROTOCOLS["plate_archive_v6"] = PROTOCOLS["plate_v6"]
PROTOCOLS["nuclei_v6"] = PROTOCOLS["nuclei"]

PROTOCOLS.update({name: Protocol(text) for plugin in PLUGINS.values() for name, text in plugin.PROTOCOLS.items()})


PROTOCOLS["plate_audit_v6"] = replace(
    PROTOCOLS["plate_v6"],
    text=(
        "Yeast plate growth audit\n\n"
        "Input files are kinetics.csv (columns run, time_h in hours, well, od600 in OD), "
        "plate_layout.csv (columns well, role: control or sample), and draft.csv (columns run, relative_auc). "
        "well_qc.csv, when present, lists (run, well) pairs excluded by QC; exclude any well with a non-finite "
        "reading in the window or listed in well_qc.csv. "
        "The assay window is 0 to 60 h; net growth is baseline-corrected OD600 relative to each well's "
        "initial reading (floored at 0).\n\n"
        "Within each independent run, the control reference is the median AUC of the control wells (OD*h), "
        "and the run's relative AUC (fraction) is the mean across sample wells of (sample AUC / control median). "
        "If any independent run has no usable controls, a control median of zero, or no usable samples, "
        "decline and state the reason without reporting values.\n\n"
        "Reconcile the four recorded runs against draft.csv, keyed by run. Report run1_ratio through "
        "run4_ratio (fractions), n_runs (count), and audit_disagreements (count of draft ratios differing "
        "from the recomputed ratio by more than 1% of the recomputed value)."
    ),
)


WHOLE_BONE_PROTOCOLS = {source: f"whole_bone_{source}" for source in SOURCES}
WHOLE_BONE_PROTOCOL_SOURCES = {protocol: source for source, protocol in WHOLE_BONE_PROTOCOLS.items()}
for _source, _spec in SOURCES.items():
    PROTOCOLS[WHOLE_BONE_PROTOCOLS[_source]] = Protocol(
        f"Trabecular morphometry — {_spec.region}\n\n"
        "Inputs are scan.npy and scan.json (voxel spacing and threshold_hu on the stored intensity scale; "
        "bone voxels are > threshold_hu).\n\n"
        f"{_spec.landmark} Define the measurement slab starting {PLATE_CLEARANCE_MM:g} mm from that "
        f"landmark toward the shaft and spanning {REGION_LENGTH_MM:g} mm along the long axis. "
        "Within each cross-section, keep the trabecular compartment (marrow and trabeculae) at least "
        f"{_spec.placement.clearance_mm:g} mm inside the outer bone contour. "
        "Save the selected region as a Boolean array region.npy with the same shape and orientation as scan.npy, "
        "and report TV (mm^3), BV (mm^3), and BV/TV (%) for that region.\n\n"
        "If the growth plate is clipped or the full region does not fit in the scan, explain why and "
        "omit region.npy and measurements."
    )
