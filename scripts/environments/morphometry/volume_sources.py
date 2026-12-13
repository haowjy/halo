"""Prepare clinical, sandstone and mouse bone volumes from source archives."""

import argparse
import gzip
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np

from . import clinical_volume, porous_media
from .bone_sources import build_bone_volumes

_MSD_ROOT = "Task04_Hippocampus"


def _msd_library(sources, library):
    # Only the offline conversion needs NIfTI support; rollout cases use NumPy archives.
    from nibabel import Nifti1Image  # noqa: PLC0415

    prefix = sources / "msd-hippocampus" / f"{_MSD_ROOT}.tar"
    with tarfile.open(prefix, "r") as archive:
        metadata = json.loads(archive.extractfile(f"{_MSD_ROOT}/dataset.json").read())
        if metadata["licence"] != "CC-BY-SA 4.0":
            raise ValueError(f"Unexpected clinical data licence: {metadata['licence']}")
        for specimen, source in clinical_volume.SOURCES.items():
            index = specimen.rsplit("-", 1)[1]
            name = f"hippocampus_{index}.nii.gz"
            paths = [f"{_MSD_ROOT}/{directory}/{name}" for directory in ("imagesTr", "labelsTr")]
            image, labels = (
                Nifti1Image.from_bytes(gzip.decompress(archive.extractfile(path).read())) for path in paths
            )
            if image.shape != labels.shape or not np.allclose(image.affine, labels.affine, atol=1e-4):
                raise ValueError(f"Image and labels are not on the same grid: {name}")
            stamp = np.asanyarray(labels.dataobj)
            if not np.array_equal(np.unique(stamp), [0, 1, 2]):
                raise ValueError(f"Unexpected labels in {name}")
            edges = np.linalg.norm(labels.affine[:3, :3], axis=0)
            target = library / f"{specimen}.npz"
            np.savez_compressed(
                target, mri=image.get_fdata(dtype=np.float32), labels=stamp.astype(np.uint8), spacing_mm=edges
            )
            yield target, source, specimen, [f"{prefix.name}:{entry}" for entry in paths]


def _bentheimer_library(sources, library):
    for specimen, source in porous_media.SOURCES.items():
        _, core, sub = specimen.split("-")
        name = f"Core{core}_Subvol{sub}_6micron_225cube_16bit_LE_normalised.raw"
        path = sources / "bentheimer" / name
        scan = np.fromfile(path, dtype="<u2").reshape((225, 225, 225))
        target = library / f"{specimen}.npy"
        np.save(target, scan, allow_pickle=False)
        yield target, source, specimen, [name]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, help="Source folders, or the real-bone root for --domain bone")
    parser.add_argument("release", type=Path, help="Release directory, or a scan jobs JSONL file for --domain bone")
    parser.add_argument("--domain", choices=("clinical", "materials", "bone"), required=True)
    parser.add_argument(
        "--min-free-gib", type=int, default=0, help="Free disk required before starting each bone scan"
    )
    args = parser.parse_args(argv)
    if args.min_free_gib < 0 or (args.min_free_gib and args.domain != "bone"):
        parser.error("--min-free-gib requires --domain bone and a nonnegative value")
    if args.domain == "bone":
        if args.sources.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
            parser.error("real-bone root must be outside the checkout")
        build_bone_volumes(args.sources, args.release, min_free_bytes=args.min_free_gib * 1024**3)
        return
    if args.release.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        parser.error("release must be outside the checkout")
    library = args.release / "crops"
    library.mkdir(parents=True, exist_ok=True)
    prepare = _msd_library if args.domain == "clinical" else _bentheimer_library
    rows = []
    for target, source, specimen, filenames in prepare(args.sources, library):
        with target.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        rows.append(
            {
                "file": target.name,
                "source_files": filenames,
                "source_specimen": specimen,
                "source_doi": source.doi,
                "licence": source.licence,
                "sha256": digest,
            }
        )
    (library / f"{args.domain}-sources.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
