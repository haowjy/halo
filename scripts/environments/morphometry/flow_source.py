"""Extract the benchmark marker channels from the licensed Z3HK FCS files."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .flow_cytometry import CHANNELS, DOI, SOURCE, SOURCES

_ARCHIVE = "FlowRepository_FR-FCM-Z3HK_files.zip"


def _read_events(stream):
    header = stream.read(58)
    if header[:6] != b"FCS3.0":
        raise ValueError("The Z3HK export must have an FCS 3.0 header")
    text_start, text_end = (int(header[i : i + 8]) for i in (10, 18))
    stream.seek(text_start)
    text = stream.read(text_end - text_start + 1)

    def field(name):
        value = re.search(rb"\\\$" + name + rb"\\([^\\]+)", text)
        if value is None:
            raise ValueError(f"Missing FCS TEXT field: {name.decode()}")
        return value[1]

    if (field(b"MODE"), field(b"DATATYPE"), field(b"BYTEORD")) != (b"L", b"F", b"4,3,2,1"):
        raise ValueError("The Z3HK export must be big-endian float list mode")
    rows, cols, start, end = (int(field(key)) for key in (b"TOT", b"PAR", b"BEGINDATA", b"ENDDATA"))
    count = 4 * rows * cols
    if rows <= 0 or cols <= 0 or end - start not in (count, count - 1):
        raise ValueError("The FCS data extent does not match its event and channel counts")
    positions = {
        name.decode().split("_", 1)[-1]: int(number) - 1
        for number, name in re.findall(rb"\\\$P(\d+)S\\([^\\]+)", text)
    }
    stream.seek(start)
    cells = np.frombuffer(stream.read(count), dtype=">f4").reshape(rows, cols)
    return cells[:, [positions[marker] for marker in CHANNELS]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, help="Directory containing downloaded real-data source archives")
    parser.add_argument("release", type=Path, help="Directory that will hold crops")
    args = parser.parse_args(argv)
    if args.release.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        parser.error("release must be outside the checkout")
    library = args.release / "crops"
    library.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.sources / "flowrepository-z3hk" / _ARCHIVE) as archive:
        manifest = []
        for position, specimen in enumerate(SOURCES):
            case_id = specimen.rsplit("-", 1)[1].upper()
            member = f"FR-FCM-Z3HK - TcellPanel - glioma - {case_id} - Viable.fcs"
            with archive.open(member) as stream:
                events = _read_events(stream)
            rng = np.random.default_rng(position)
            indices = np.sort(rng.choice(len(events), size=min(len(events), 40_960), replace=False))
            kept = np.asarray(events[indices], dtype=np.float32)
            if len(kept) < 8192 or not np.isfinite(kept).all():
                raise ValueError(f"The FCS export does not supply sufficient finite events: {member}")
            target = library / f"{specimen}.npy"
            np.save(target, kept, allow_pickle=False)
            manifest.append(
                {
                    "file": target.name,
                    "source_file": f"{_ARCHIVE}:{member}",
                    "source_specimen": specimen,
                    "source_doi": DOI,
                    "licence": SOURCE.licence,
                    "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                }
            )
    (library / "flow-sources.jsonl").write_text("".join(json.dumps(row) + "\n" for row in manifest), encoding="utf-8")


if __name__ == "__main__":
    main()
