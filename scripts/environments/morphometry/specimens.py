"""Specimen holdout and attribution for the real-bone release."""

from dataclasses import dataclass

SPLIT_SPECIMENS = {
    "train": ("hasi-F9-3wk-01-L", "hasi-F9-3wk-02-R", "hasi-F9-8wk-02-L", "zenzes-P0105", "zenzes-P1402"),
    "eval": (
        "hasi-F9-8wk-01-R",
        "ormir-001_REF_17",
        "ormir-002_REF_17",
        "ormir-003_BML_17",
        "ormir-004_REF_17",
        "ormir-005_REF_17",
        "ormir-007_REF_17",
        "ormir-008_REF_17",
        "ormir-009_BML_17",
    ),
}


@dataclass(frozen=True)
class Attribution:
    creator: str
    title: str
    doi: str
    licence: str
    intensity_changes: str

    @property
    def licence_url(self):
        if self.licence == "CC0-1.0":
            return "https://creativecommons.org/publicdomain/zero/1.0/"
        family, version = self.licence.removeprefix("CC-").rsplit("-", 1)
        return f"https://creativecommons.org/licenses/{family.lower()}/{version}/"


_HASI = Attribution(
    "Eric Livingston, Dženan Zukić, Beatriz Paniagua, Matthew McCormick, Jacqueline Cole",
    "MicroCT Data of Mice for Osteoarthritis Biomarkers Project",
    "10.5281/zenodo.3909552",
    "CC-BY-4.0",
    "Affine intensity scaling with added noise, or simulated intensity from the bone label",
)
_ORMIR = Attribution(
    "Michael Kuczynski",
    "MicroCT Trabecular Bone Samples for Trabecular Thickness and Separation Measures",
    "10.5281/zenodo.11061947",
    "CC-BY-4.0",
    "Simulated intensity from the supplied segmentation",
)
ATTRIBUTION = {
    specimen: _HASI if specimen.startswith("hasi-") else _ORMIR
    for specimens in SPLIT_SPECIMENS.values()
    for specimen in specimens
    if not specimen.startswith("zenzes-")
}
for _specimen, _article in (("P0105", 13297973), ("P1402", 13298003)):
    ATTRIBUTION[f"zenzes-{_specimen}"] = Attribution(
        "Paul Zaslansky, Michael Zenzes",
        _specimen,
        f"10.6084/m9.figshare.{_article}.v1",
        "CC0-1.0",
        "Affine intensity scaling with added noise",
    )


MICROSCOPY_SPECIMENS = {
    "train": tuple(f"bbbc050-train-Emb{i:02d}" for i in range(1, 12)),
    "eval": tuple(f"bbbc050-test-Emb{i}" for i in range(1, 5)),
}
PLATE_SPECIMENS = {
    "train": tuple(f"yeast-{i:02d}" for i in range(2, 15)),
    "eval": ("yeast-15", "yeast-16", "yeast-17", "yeast-19"),
}
ATTRIBUTION.update(
    dict.fromkeys(
        (*MICROSCOPY_SPECIMENS["train"], *MICROSCOPY_SPECIMENS["eval"]),
        Attribution(
            "Funahashi Laboratory, Keio University",
            "BBBC050v2: nuclei of mouse embryonic cells",
            "10.1038/s41540-020-00152-8",
            "CC-BY-3.0",
            "Original fluorescence and QCANet labels, cropped without interpolating",
        ),
    )
)
ATTRIBUTION.update(
    dict.fromkeys(
        (*PLATE_SPECIMENS["train"], *PLATE_SPECIMENS["eval"]),
        Attribution(
            "Marcos Parras-Moltó and Estéfani García-Ríos",
            "Raw OD600 growth kinetics, Prestwick library screen",
            "10.5281/zenodo.21506548",
            "CC-BY-4.0",
            "Original OD and timestamps; plate reading order decoded as well IDs",
        ),
    )
)
