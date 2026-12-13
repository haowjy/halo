"""Source-specific preparation and placement rules for whole-bone scans."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Placement:
    anatomy: str
    clearance_mm: float
    min_flare_ratio: float
    open_plate: bool = False
    require_complete_end: bool = False


@dataclass(frozen=True)
class WholeBoneSource:
    stride: int
    region: str
    landmark: str
    frame: str
    placement: Placement
    labels: str = "mask"
    align_femur: bool = False
    trim_holder: bool = False


_DISTAL_FEMUR = "distal femoral metaphysis"
_FEMORAL_PLATE = (
    "Find the shaft-facing edge of the distal femoral growth plate or its clearly visible mineralized scar."
)
SOURCES = {
    "hasi": WholeBoneSource(
        3,
        _DISTAL_FEMUR,
        _FEMORAL_PLATE,
        "Locate the distal femoral growth plate in these knees and measure the metaphyseal trabecular region.",
        Placement("knee", 0.17, 1.10),
        labels="bones_labels",
        align_femur=True,
    ),
    "ranzoni": WholeBoneSource(
        4,
        "proximal tibial metaphysis",
        "Find the cartilage gap at the proximal tibial growth plate.",
        "Quantify trabecular bone in the proximal tibial metaphysis, using the growth plate to position the region.",
        Placement("tibia", 0.17, 1.35, open_plate=True),
    ),
    "stephens": WholeBoneSource(
        2,
        _DISTAL_FEMUR,
        _FEMORAL_PLATE,
        "Use the physis at the distal end of the femur to place a trabecular sample in the adjacent metaphysis.",
        Placement("femur", 0.28, 1.35, require_complete_end=True),
        trim_holder=True,
    ),
}
