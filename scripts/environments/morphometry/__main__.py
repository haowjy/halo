"""Write the deterministic real-bone task release outside the checkout."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .candidate_release import build_candidates
from .curriculum import SPLIT_COUNTS, build_split
from .overlap import verify_overlap
from .release import build_release
from .tasks import SOURCE_ATTRIBUTION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument("--legacy", action="store_true", help="Reproduce the v4 task families.")
    versions.add_argument("--v6", action="store_true", help="Build the real-data candidate pool.")
    args = parser.parse_args()
    directory = args.output_dir.resolve()
    if directory.is_relative_to(Path(__file__).resolve().parents[3]):
        parser.error("output_dir must be outside the Halo checkout")
    if args.v6:
        train, evaluation = (list(build_candidates(split, args.seed)) for split in SPLIT_COUNTS)
    elif args.legacy:
        train, evaluation = (list(build_split(args.seed, split)) for split in SPLIT_COUNTS)
    else:
        train, evaluation = (list(build_release(split, args.seed)) for split in SPLIT_COUNTS)
    overlap = verify_overlap(train, evaluation)
    directory.mkdir(parents=True, exist_ok=True)
    for split, tasks in zip(SPLIT_COUNTS, (train, evaluation), strict=True):
        with (directory / f"{split}.jsonl").open("w", encoding="utf-8") as output:
            for task in tasks:
                output.write(json.dumps(asdict(task)) + "\n")
        print(f"Wrote {len(tasks)} {split} tasks to {directory}.")
    if args.v6:
        sources = dict.fromkeys(
            SOURCE_ATTRIBUTION[case.source_specimen]
            for task in (*train, *evaluation)
            for case in (task.visible_case, *task.hidden_cases)
        )
        rows = [
            "# Source attribution",
            "",
            "The clinical subset and its adapted assets remain CC BY-SA 4.0. Distribute them separately "
            "from sources under other licences.",
            "",
            "| Creator | Dataset | DOI | License | Changes |",
            "|---|---|---|---|---|",
            *(
                f"| {a.creator} | {a.title} | [{a.doi}](https://doi.org/{a.doi}) | "
                f"[{a.licence}]({a.licence_url}) | {a.intensity_changes} |"
                for a in sources
            ),
        ]
        (directory / "ATTRIBUTION.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(json.dumps(overlap, indent=2))


if __name__ == "__main__":
    main()
