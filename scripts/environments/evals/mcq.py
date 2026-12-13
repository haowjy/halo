"""Exact-choice BixBench zero-shot and LAB-Bench public split evaluation."""

from __future__ import annotations

import base64
import io
import json
import random
import re
import string
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

import pyarrow.parquet as pq
from PIL import Image

from .runtime import Run, download_pinned

if TYPE_CHECKING:
    from tesserocr import PyTessBaseAPI

BIX = "bixbench-mcq"
PROTOCOL = "labbench-protocolqa"
TABLE = "labbench-tableqa"
BIX_REV = "f8cc3bdcc6357c88b8c3648306522b9c422dc95a"
LAB_REV = "5c77cec648430f30611808808861eb86f81d5eaa"
VERSIONS = {BIX: BIX_REV, PROTOCOL: LAB_REV, TABLE: LAB_REV}
SOURCES = {
    BIX: ("BixBench", "BixBench.jsonl", "0d1204dcdae7193a9132ced5a3502008f6b3b163debc1b65b2aa2d86cb132dc9"),
    PROTOCOL: (
        "lab-bench",
        "ProtocolQA/train-00000-of-00001.parquet",
        "d48d455638ff49b0c02ae96135703f239ea865a5936233045ee010a5d819239a",
    ),
    TABLE: (
        "lab-bench",
        "TableQA/train-00000-of-00001.parquet",
        "6af76a6a16fa460809f84dceb906c1be0a904ac49dbd760fa8998f16ad2b5a04",
    ),
}
TESSDATA_URL = "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/eng.traineddata"
TESSDATA_SHA256 = "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2"
ANSWER = re.compile(r"\s*<answer>\s*([A-Z])\s*</answer>\s*", re.IGNORECASE)
# Restrict the biological QA sets to analysis and routine methods, not engineering or work with pathogens.
OUT_OF_SCOPE = re.compile(
    r"\b(?:\w*vir(?:us|uses|al|ion|idae|ology)\w*|virolog\w*|pathogen\w*|\w*toxin\w*|"
    r"plasmid\w*|transfect\w*|transduc\w*|cloning|clone[ds]?|CRISPR\w*|gene driv\w*|"
    r"gain.of.function|synthetic DNA|DNA synthesis|gene synthesis|"
    r"Bordetella|antimicrobial resistance|influenza|HIV|SARS\w*|MERS\w*|AAV\d*|HEK293\w*|\w*pox\w*)\b",
    re.IGNORECASE,
)


def _read_rows(benchmark: str, cache: Path) -> list[dict]:
    dataset, file, sha256 = SOURCES[benchmark]
    revision = VERSIONS[benchmark]
    source = download_pinned(
        f"https://huggingface.co/datasets/futurehouse/{dataset}/resolve/{revision}/{file}",
        cache / dataset / revision / file,
        sha256,
    )
    if benchmark == BIX:
        with source.open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream]
    return pq.read_table(source).to_pylist()


def _is_in_scope(row: dict) -> bool:
    text = (row["question"], row["ideal"], *row["distractors"], row.get("protocol", ""), row.get("categories", ""))
    return not OUT_OF_SCOPE.search(" ".join(text))


def _build_question(row: dict, seed: int) -> tuple[str, str, str]:
    options = [row["ideal"], *row["distractors"]]
    if not 2 <= len(options) <= len(string.ascii_uppercase) or len(set(options)) != len(options):
        raise ValueError(f"ambiguous choices for {row['id']}")
    ranking = list(range(len(options)))
    random.Random(f"{seed}:{row['id']}").shuffle(ranking)
    letters = string.ascii_uppercase[: len(options)]
    labeled = "\n".join(f"({letter}) {options[index]}" for letter, index in zip(letters, ranking, strict=True))
    protocol = row.get("protocol")
    question = (f"{protocol}\n\n" if protocol else "") + row["question"]
    return (
        f"{question}\n\n{labeled}\n\nChoose one option. Reply only with <answer>X</answer>, "
        "where X is the option letter.",
        letters[ranking.index(0)],
        letters,
    )


def _table_message(row: dict, prompt: str, ocr: PyTessBaseAPI | None) -> str | list[dict]:
    if not row["tables"]:
        raise ValueError(f"missing figures for {row['id']}")
    if ocr is not None:
        tables = []
        for index, table in enumerate(row["tables"], 1):
            with Image.open(io.BytesIO(table["bytes"])) as image:
                ocr.SetImage(image.convert("RGB"))
            tables.append(f"Table {index}:\n{ocr.GetUTF8Text().strip()}")
        return "\n\n".join([*tables, prompt])
    blocks = [{"type": "text", "text": prompt}]
    for table in row["tables"]:
        image = table["bytes"]
        with Image.open(io.BytesIO(image)) as decoded:
            mime = Image.MIME[decoded.format]
        blocks.append(
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(image).decode()}"}}
        )
    return blocks


def run(run: Run) -> None:
    benchmark = run.benchmark
    rows = _read_rows(benchmark, run.args.cache)
    eligible = [row for row in rows if _is_in_scope(row)]
    run.details.update(
        source_rows=len(rows),
        excluded_ids=sorted(row["id"] for row in rows if not _is_in_scope(row)),
        mode="closed_book_zero_shot_mcq" if benchmark == BIX else "reference_material_mcq",
    )
    context = nullcontext()
    if benchmark == TABLE:
        run.details["table_input"] = run.args.table_input
        if run.args.table_input == "ocr":
            from tesserocr import PSM, PyTessBaseAPI, tesseract_version  # noqa: PLC0415

            traineddata = download_pinned(
                TESSDATA_URL, run.args.cache / "tessdata" / "eng.traineddata", TESSDATA_SHA256
            )
            run.details.update(tesseract=tesseract_version().splitlines()[0], tessdata_sha256=TESSDATA_SHA256)
            context = PyTessBaseAPI(path=str(traineddata.parent), lang="eng", psm=PSM.AUTO)
    ocr_lock = Lock()

    def score(row: dict) -> dict:
        prompt, target, letters = _build_question(row, run.args.seed)
        if ocr is not None:
            # Tesseract's handle stores the current image; use it for one table question at a time.
            with ocr_lock:
                content = _table_message(row, prompt, ocr)
        elif benchmark == TABLE:
            content = _table_message(row, prompt, None)
        else:
            content = prompt
        user_message = {"role": "user", "content": content}
        response = run.complete([user_message])
        choice = response["choices"][0]
        message = choice["message"]
        match = ANSWER.fullmatch(message.get("content") or "")
        answer = match[1].upper() if match and match[1].upper() in letters else None
        return {
            "id": row.get("question_id", row["id"]),
            "passed": answer == target,
            "answer": answer,
            "target": target,
            "messages": [user_message, message],
            "health": {
                "turns": 1,
                "tool_calls": len(message.get("tool_calls") or []),
                "malformed_tool_calls": len(message.get("tool_calls") or []),
                "unparsed_answers": int(answer is None),
                "hit_limits": int(choice.get("finish_reason") == "length"),
            },
        }

    with context as ocr, ThreadPoolExecutor(max_workers=run.max_workers) as pool:
        for item in pool.map(score, eligible[: run.args.limit]):
            run.record(item)
