"""Build science task splits from licensed paper records and synthetic cohorts."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .pubmedqa import PUBMEDQA, read_papers, split_papers
from .research_compute import generate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--parquet", type=Path, required=True, help="PubMedQA pqa_labeled Parquet")
    parser.add_argument("--pmc-records", type=Path, required=True, help="PMC OAI-PMH pmc_fm XML by PMCID")
    parser.add_argument("--pubmedqa-license", type=Path, required=True, help="Upstream PubMedQA MIT license file")
    parser.add_argument("--train-compute", type=int, default=270)
    parser.add_argument("--held-out-compute", type=int, default=57)
    args = parser.parse_args()
    license_notice = args.pubmedqa_license.read_text(encoding="utf-8")
    if not license_notice.startswith("MIT License") or "2019 pubmedqa" not in license_notice:
        parser.error("--pubmedqa-license must be the upstream PubMedQA MIT license")
    if min(args.train_compute, args.held_out_compute) < 1:
        parser.error("compute split sizes must be positive")
    papers = read_papers(args.parquet, args.pmc_records)
    splits = split_papers(papers)
    args.directory.mkdir(parents=True, exist_ok=True)
    attribution = [
        "# Science tasks attribution",
        "",
        f"Questions and expert labels: [PubMedQA]({PUBMEDQA}) (MIT), Jin et al. (2019).",
        "The article excerpts below retain their article-level licenses. Section headings and",
        "whitespace were normalized; conclusions and other sections were removed.",
        "",
        "Research compute: original synthetic tables and prompts, [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).",
        "Each trusted row records the study ID and attribution; no patient records were used.",
    ]
    for split, literature in splits.items():
        tasks = literature + generate(split, getattr(args, f"{split.replace('-', '_')}_compute"))
        trusted = args.directory / f"{split}.trusted.jsonl"
        trusted.write_text(
            "".join(json.dumps(asdict(task), ensure_ascii=False) + "\n" for task in tasks), encoding="utf-8"
        )
        candidate = args.directory / f"{split}.candidate.jsonl"
        candidate.write_text(
            "".join(json.dumps({"id": task.id, "prompt": task.prompt}, ensure_ascii=False) + "\n" for task in tasks),
            encoding="utf-8",
        )
        provenance = {pmid: source for task in literature for pmid, source in task.sources.items()}
        attribution += ["", f"## {split}", ""]
        for pmid, source in sorted(provenance.items()):
            attribution.append(
                f"- PMID {pmid}: {source['source']} [Article]({source['url']}). "
                f"[{source['license']}]({source['license_url']}). {source['copyright']}"
            )
    attribution += ["", "## PubMedQA license", "", "```text", license_notice.rstrip(), "```"]
    (args.directory / "ATTRIBUTION.md").write_text("\n".join(attribution) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
