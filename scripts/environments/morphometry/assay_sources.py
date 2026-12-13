"""Extract marked dose and Cq readings from the original assay archives."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from . import dose_response

_PRISM_MEASUREMENTS = "secondary-screen-replicate-collapsed-logfold-change.csv"
_PRISM_TREATMENTS = "secondary-screen-replicate-collapsed-treatment-info.csv"
_N_CURVES = 12


def _screen_checks(doses, raw):
    if any(item in {"NA", ""} for item in raw):
        return None
    values = np.exp2(np.array(raw, dtype=float))
    if not (0.75 <= values[0] <= 1.22 and 0.025 <= values[-1] <= 0.25):
        return None
    if np.any(np.diff(values) > 0.12):
        return None
    x = np.log10(doses)
    full = np.ones(len(values), dtype=bool)
    for i in (None, *range(1, len(values) - 1)):
        keep = full.copy()
        if i is not None:
            keep[i] = False
        fitted, alternate = dose_response.fit_profiles(x[keep], values[keep])
        if not np.allclose(fitted, alternate, atol=0.004):
            return None
        bottom, top, slope, midpoint = fitted
        # The raw curve is usable even with an interior dose missing; require the two
        # potency definitions to be numerically distinguishable on the retained curves.
        if not (bottom < 0.4 and 0.35 < slope < 2.8 and x[0] + 0.35 < midpoint < x[-1] - 0.5):
            return None
        if abs((top - 0.5) / (0.5 - bottom) - 1) < 0.07:
            return None
    return values


def prepare_prism(source: Path, library: Path) -> None:
    """Select measured, complete PRISM dose series with a stable, bracketed response."""
    metadata = {}
    with (source / _PRISM_TREATMENTS).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            metadata[row["column_name"]] = (row["broad_id"], row["screen_id"], float(row["dose"]))
    remaining = set(dose_response.SOURCE_IDS)
    with (
        (source / _PRISM_MEASUREMENTS).open(newline="", encoding="utf-8") as stream,
        (library / dose_response.LIBRARY_FILE).open("w", newline="", encoding="utf-8") as out,
    ):
        reader = csv.reader(stream)
        by_curve = defaultdict(list)
        for index, column in enumerate(next(reader)):
            if column not in metadata:
                continue
            drug, screen, dose = metadata[column]
            if dose > 0:
                by_curve[(drug, screen)].append((dose, index))
        candidates = [
            ("::".join(pair), *zip(*sorted(points), strict=True))
            for pair, points in by_curve.items()
            if len(points) == 8 and len({dose for dose, _ in points}) == 8
        ]
        if not candidates:
            raise ValueError("No matching eight-dose PRISM curves in the source files")
        writer = csv.writer(out)
        writer.writerow(("cell_line", "curve", "dose_um", "viability"))
        for row in reader:
            cell = row[0]
            if cell not in remaining:
                continue
            count = 0
            for curve, doses, indexes in candidates:
                values = _screen_checks(doses, [row[index] for index in indexes])
                if values is None:
                    continue
                writer.writerows((cell, curve, dose, value) for dose, value in zip(doses, values, strict=True))
                count += 1
                if count == _N_CURVES:
                    break
            if not count:
                raise ValueError(f"No stable eight-dose 4PL series for {cell}")
            remaining.remove(cell)
            if not remaining:
                break
    if remaining:
        raise ValueError(f"PRISM export is missing {sorted(remaining)}")


def prepare_snail(source: Path, library: Path) -> None:
    """Convert the one-sheet Figshare primary dataset into long Cq rows."""
    workbook = load_workbook(source / "primary.xlsx", data_only=True, read_only=True)
    rows = iter(workbook.worksheets[0].values)
    _, _, *genes = next(rows)
    with (library / "snail_cq.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("specimen", "replicate", "target", "cq"))
        for tissue, replicate, *cqs in rows:
            if tissue is None or replicate is None:
                continue
            writer.writerows(
                (tissue.casefold(), int(replicate), gene, cq) for gene, cq in zip(genes, cqs, strict=True)
            )
    workbook.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, help="Directory containing prism/ and snail/ raw archives")
    parser.add_argument("library", type=Path, help="External release library directory")
    args = parser.parse_args()
    if args.library.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        parser.error("library must be outside the checkout")
    args.library.mkdir(parents=True, exist_ok=True)
    prepare_prism(args.sources / "prism", args.library)
    prepare_snail(args.sources / "snail", args.library)


if __name__ == "__main__":
    main()
