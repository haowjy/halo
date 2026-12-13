"""Build evidence tasks from PubMedQA and article-level PMC license records."""

import math
import random
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .grading import LABELS, Task

PUBMEDQA = "https://huggingface.co/datasets/qiaojin/PubMedQA"
LICENCE_LINK = re.compile(
    r"https?://creativecommons\.org/(?:licenses/by/(2\.0|2\.5|3\.0|4\.0)|publicdomain/zero/(1\.0))/?"
)
SECTION_ALIASES = {
    "BACKGROUND": "BACKGROUND",
    "OBJECTIVE": "BACKGROUND",
    "OBJECTIVES": "BACKGROUND",
    "PURPOSE": "BACKGROUND",
    "AIM": "BACKGROUND",
    "METHODS": "METHODS",
    "METHOD": "METHODS",
    "MATERIALS AND METHODS": "METHODS",
    "PATIENTS AND METHODS": "METHODS",
    "DESIGN": "METHODS",
    "RESULTS": "RESULTS",
    "FINDINGS": "RESULTS",
}
REGISTRATION = re.compile(r"\b(?:NCT\d{8}|ISRCTN\d{8})\b", re.I)


@dataclass(frozen=True)
class Paper:
    pmid: str
    question: str
    answer: str
    text: str
    terms: frozenset[str]
    source: dict[str, str]


def _text(element: ET.Element | None) -> str:
    return "" if element is None else " ".join("".join(element.itertext()).split())


def _normalize(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def _get_paper(row: dict, articles: dict[str, ET.Element]) -> Paper | None:
    pmid = str(row["pubid"])
    if (article := articles.get(pmid)) is None:
        return None
    question, answer = row["question"], row["final_decision"]
    if answer not in LABELS:
        return None
    # Take the article version's own structured abstract, never the dataset's conclusion.
    abstract = article.find("abstract")
    if abstract is None:
        return None
    parts = []
    context = row["context"]
    for node in abstract.findall("sec"):
        label = _text(node.find("title")).upper().rstrip(":")
        if (section := SECTION_ALIASES.get(label)) is not None:
            parts.append((section, " ".join(_text(p) for p in node.findall("p"))))
    if not parts:
        # Some archives have a flat abstract. Use only approved dataset paragraphs
        # whose wording is present in the article version covered by the license.
        original = _normalize(_text(abstract))
        for label, raw in zip(context["labels"], context["contexts"], strict=True):
            if (section := SECTION_ALIASES.get(label.strip().upper().rstrip(":"))) is not None:
                if _normalize(raw) not in original:
                    return None
                parts.append((section, " ".join(raw.split())))
    results = " ".join(text for section, text in parts if section == "RESULTS")
    if len(results) < 140 or len(parts) < 2 or not re.search(r"\d", results):
        return None
    if re.search(r"(?:^|[.!?]\s+)(?:yes|no|maybe),", results, flags=re.I):
        return None
    title = _text(article.find("title-group/article-title"))
    author_names = []
    for author in article.findall("contrib-group/contrib[@contrib-type='author']"):
        name = author.find("name")
        author_names.append(
            " ".join(filter(None, (_text(name.find("given-names")), _text(name.find("surname")))))
            if name is not None
            else _text(author.find("collab"))
        )
    authors = ", ".join(filter(None, author_names))
    if not title or not authors:
        return None
    pmcid = _text(article.find("article-id[@pub-id-type='pmcid']"))
    doi = _text(article.find("article-id[@pub-id-type='doi']"))
    url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
    licence_nodes = article.findall("permissions/license")
    if len(licence_nodes) != 1:
        return None
    # Some publishers put the license URL in an ext-link or plain text rather
    # than a license attribute. Reject conflicting Creative Commons variants.
    license_text = ET.tostring(licence_nodes[0], encoding="unicode")
    if re.search(r"creativecommons[.]org/licenses/by-", license_text):
        return None
    urls = {match.group(0).rstrip("/").replace("http://", "https://") for match in LICENCE_LINK.finditer(license_text)}
    if len(urls) != 1:
        return None
    licence_url = urls.pop()
    license = "CC0-1.0" if "publicdomain" in licence_url else f"CC-BY-{licence_url.rsplit('/', 1)[-1]}"
    source = {
        "source": f"{authors}. {title}",
        "license": license,
        "license_url": licence_url,
        "url": url,
        "copyright": _text(article.find("permissions/copyright-statement")),
        "pmid": pmid,
        "doi": doi,
    }
    text = "\n\n".join(f"[{section}]\n{paragraph}" for section, paragraph in parts) + "\n"
    if re.search(
        r"\b(?:biosafety level|select agent|gain.of.function|viral vectors?|infectiv|virulence|aerosol transmiss)",
        question + text,
        re.I,
    ):
        return None
    terms = frozenset(re.findall(r"[a-z]{4,}", (question + " " + " ".join(context["meshes"])).lower()))
    return Paper(pmid, question, answer, text, terms, source)


def read_papers(parquet: Path, pmc_records: Path) -> list[Paper]:
    """Match corpus rows to the JATS article metadata returned by PMC OAI-PMH (pmc_fm)."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    articles = {}
    for path in sorted(pmc_records.glob("PMC*.xml")):
        tree = ET.parse(path)
        for node in tree.iter():
            node.tag = node.tag.rsplit("}", 1)[-1]
        article = tree.find(".//metadata/article/front/article-meta")
        if article is not None:
            pmid = _text(article.find("article-id[@pub-id-type='pmid']"))
            pmcid = _text(article.find("article-id[@pub-id-type='pmcid']"))
            if pmid and pmcid == path.stem:
                articles[pmid] = article
    rows = pq.read_table(parquet, columns=["pubid", "question", "context", "final_decision"]).to_pylist()
    papers = []
    seen_dois, seen_texts, seen_trials = set(), set(), set()
    for row in sorted(rows, key=lambda row: row["pubid"]):
        if (paper := _get_paper(row, articles)) is None:
            continue
        doi = paper.source["doi"].casefold()
        text = _normalize(paper.text)
        trials = set(REGISTRATION.findall(paper.text.upper()))
        if (doi and doi in seen_dois) or text in seen_texts or trials & seen_trials:
            continue
        seen_dois.add(doi)
        seen_texts.add(text)
        seen_trials.update(trials)
        papers.append(paper)
    return papers


def split_papers(papers: list[Paper]) -> dict[str, list[Task]]:
    rng = random.Random(29316)
    label_counts = Counter(paper.answer for paper in papers)
    if len(label_counts) != len(LABELS) or min(label_counts.values()) < 3:
        raise ValueError(f"Not enough cleared PubMedQA papers by class: {label_counts}")
    splits = {"train": [], "held-out": []}
    for label in LABELS:
        rows = [paper for paper in papers if paper.answer == label]
        rng.shuffle(rows)
        rows = rows[: 2 * min(label_counts.values())]
        n_test = max(1, round(len(rows) * 0.22))
        splits["held-out"].extend(rows[:n_test])
        splits["train"].extend(rows[n_test:])
    return {split: _tasks(split, rows, rng) for split, rows in splits.items()}


def _tasks(split: str, papers: list[Paper], rng: random.Random) -> list[Task]:
    if len(papers) < 4:
        raise ValueError(f"{split}: need at least four different cleared papers for distractors")
    df = Counter(token for paper in papers for token in paper.terms)
    # Match rarer study terms first. Shuffle the files so position never identifies the target.
    tasks = []
    for target in papers:
        distractors = sorted(
            (paper for paper in papers if paper.pmid != target.pmid),
            key=lambda p: sum(math.log((len(papers) + 1) / df[token]) for token in sorted(target.terms & p.terms)),
            reverse=True,
        )
        bundle = [target, *distractors[:4]]
        rng.shuffle(bundle)
        tasks.append(
            Task(
                id=f"pubmedqa-{target.pmid}",
                family="pubmedqa",
                split=split,
                prompt=(
                    f"Research question: {target.question}\n\n"
                    "Find the study in papers/ that directly tests this question. Based on its design and results, "
                    "choose yes, no, or maybe (mixed or inconclusive). Return a JSON object with pmid, answer, "
                    "and quote. Cite at least 20 consecutive characters verbatim from the study's METHODS "
                    "or RESULTS that support your answer."
                ),
                files={f"papers/pmid_{p.pmid}.txt": p.text for p in bundle},
                answer={"pmid": target.pmid, "answer": target.answer},
                tolerance={},
                sources={p.pmid: p.source for p in bundle},
            )
        )
    return tasks
