#!/usr/bin/env python3
"""Evaluate a base model against its adapted model on public bio/med multiple-choice benchmarks.

Both model names must be served by one OpenAI-compatible server (for example vLLM with
--enable-lora), so both sides see the same prompts and greedy decoding.
"""

from __future__ import annotations

import argparse
import ast
import base64
import concurrent.futures
import io
import json
import os
import random
import re
import time
import urllib.request
from pathlib import Path

from datasets import load_dataset

MMMU_BIO_SUBJECTS = [
    "Basic_Medical_Science",
    "Biology",
    "Clinical_Medicine",
    "Diagnostics_and_Laboratory_Medicine",
    "Pharmacy",
    "Public_Health",
]

LETTERS = "ABCDEFGHIJ"


def pil_to_data_url(img, max_side: int = 1280) -> str:
    img = img.convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def build_items(seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    items: list[dict] = []

    # 1. LAB-Bench: FigQA (181), ProtocolQA (108), LitQA2 (199)
    for cfg in ("FigQA", "ProtocolQA", "LitQA2"):
        ds = load_dataset("futurehouse/lab-bench", cfg, split="train")
        for idx, row in enumerate(ds):
            ideal = str(row["ideal"]).strip()
            distractors = [str(d).strip() for d in (row.get("distractors") or [])]
            choices = [ideal] + distractors
            rng.shuffle(choices)
            gold_idx = choices.index(ideal)
            gold_letter = LETTERS[gold_idx]

            q_parts = []
            if cfg == "ProtocolQA" and row.get("protocol"):
                q_parts.append(f"Protocol:\n{row['protocol']}\n")
            q_parts.append(f"Question:\n{row['question']}\n")
            q_parts.append("Options:")
            for li, ch in enumerate(choices):
                q_parts.append(f"{LETTERS[li]}. {ch}")
            q_parts.append("\nThink step by step, then end your final response with a single line: ANSWER: <LETTER>")
            text_prompt = "\n".join(q_parts)

            content: list[dict] | str
            if cfg == "FigQA" and row.get("figure") is not None:
                data_url = pil_to_data_url(row["figure"])
                content = [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": text_prompt},
                ]
            else:
                content = text_prompt

            items.append(
                {
                    "id": f"labbench/{cfg}/{row.get('id', idx)}",
                    "benchmark": f"LAB-Bench/{cfg}",
                    "multimodal": cfg == "FigQA",
                    "gold": gold_letter,
                    "num_choices": len(choices),
                    "content": content,
                }
            )

    # 2. MMMU Medical & Bio validation (6 subjects x 30 = 180)
    for subj in MMMU_BIO_SUBJECTS:
        ds = load_dataset("MMMU/MMMU", subj, split="validation")
        for idx, row in enumerate(ds):
            ans = str(row.get("answer", "")).strip().upper()
            if ans not in LETTERS:
                continue  # skip open-ended non-MCQ if any
            raw_opts = row.get("options", "[]")
            opts = ast.literal_eval(raw_opts) if isinstance(raw_opts, str) else list(raw_opts)
            if not opts:
                continue
            q_lines = [f"Question:\n{row['question']}\n", "Options:"]
            for li, ch in enumerate(opts):
                q_lines.append(f"{LETTERS[li]}. {ch}")
            q_lines.append("\nThink step by step, then end your final response with a single line: ANSWER: <LETTER>")
            text_prompt = "\n".join(q_lines)
            img_blocks = []
            for k in range(1, 8):
                im = row.get(f"image_{k}")
                if im is not None:
                    img_blocks.append({"type": "image_url", "image_url": {"url": pil_to_data_url(im)}})
            content = img_blocks + [{"type": "text", "text": text_prompt}] if img_blocks else text_prompt
            items.append(
                {
                    "id": f"mmmu/{subj}/{row.get('id', idx)}",
                    "benchmark": "MMMU-BioMed",
                    "subtask": subj,
                    "multimodal": bool(img_blocks),
                    "gold": ans,
                    "num_choices": len(opts),
                    "content": content,
                }
            )

    return items


def extract_answer(text: str, num_choices: int) -> str | None:
    valid = set(LETTERS[:num_choices])
    # 1. Explicit ANSWER: X
    m = re.findall(r"ANSWER\s*[:\-]\s*\**([A-J])\b", text, flags=re.IGNORECASE)
    if m and m[-1].upper() in valid:
        return m[-1].upper()
    # 2. Fallback: final bold/boxed/standalone option letter near end
    tail = text[-400:]
    for pat in (
        r"\\boxed\{\s*([A-J])\s*\}",
        r"(?:final answer|correct answer|answer is|option)\s*(?:is\s*)?[:\-]?\s*\**([A-J])\b",
        r"(?:^|\n)\s*\**([A-J])\**[\.\)]\s*$",
    ):
        m = re.findall(pat, tail, flags=re.IGNORECASE)
        if m and m[-1].upper() in valid:
            return m[-1].upper()
    return None


def query_one(url: str, token: str, model_name: str, item: dict, max_tokens: int = 12288) -> dict:
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": item["content"]}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        msg = body["choices"][0]["message"]
        text = msg.get("content") or ""
        pred = extract_answer(text, item["num_choices"])
        correct = pred == item["gold"]
        usage = body.get("usage") or {}
        return {
            "id": item["id"],
            "benchmark": item["benchmark"],
            "subtask": item.get("subtask"),
            "gold": item["gold"],
            "pred": pred,
            "correct": correct,
            "error": None,
            "elapsed_s": round(time.time() - t0, 2),
            "completion_tokens": usage.get("completion_tokens", 0),
            "tail": text[-200:],
        }
    except Exception as exc:
        return {
            "id": item["id"],
            "benchmark": item["benchmark"],
            "subtask": item.get("subtask"),
            "gold": item["gold"],
            "pred": None,
            "correct": False,
            "error": str(exc)[:200],
            "elapsed_s": round(time.time() - t0, 2),
            "completion_tokens": 0,
            "tail": "",
        }


def run_model(
    url: str,
    token: str,
    model_name: str,
    items: list[dict],
    out_path: Path,
    max_workers: int = 48,
    max_tokens: int = 12288,
) -> list[dict]:
    t0 = time.time()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(query_one, url, token, model_name, it, max_tokens) for it in items]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            results.append(fut.result())
            if i % 100 == 0 or i == len(items):
                acc = sum(r["correct"] for r in results) / len(results)
                errs = sum(1 for r in results if r["error"])
                print(
                    f"[{model_name}] {i}/{len(items)} done ({time.time() - t0:.1f}s) acc={acc:.4f} errs={errs}",
                    flush=True,
                )
    results.sort(key=lambda r: r["id"])
    with out_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-url", required=True, help="OpenAI-compatible server URL without the /v1 suffix")
    ap.add_argument("--token-env", default="OPENAI_API_KEY", help="Environment variable containing the server token")
    ap.add_argument("--base-model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--adapted-model", required=True, help="Served adapter name or merged model ID")
    ap.add_argument("--max-tokens", type=int, default=12288)
    ap.add_argument("--out-dir", type=Path, default=Path("public-benchmark-results"))
    ap.add_argument("--base-out-file", default="base_predictions.jsonl")
    ap.add_argument("--adapted-out-file", default="adapted_predictions.jsonl")
    ap.add_argument("--summary-file", default="summary.json")
    ap.add_argument("--skip-base", action="store_true")
    args = ap.parse_args()

    token = os.environ.get(args.token_env, "")
    if not token:
        raise RuntimeError(f"{args.token_env} is not set")
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Building public benchmark items...", flush=True)
    items = build_items(seed=42)
    print(f"Loaded {len(items)} total items.", flush=True)

    url = args.server_url.rstrip("/")
    if args.skip_base and (out_dir / args.base_out_file).exists():
        base_res = [json.loads(line) for line in (out_dir / args.base_out_file).open(encoding="utf-8") if line.strip()]
    else:
        base_res = run_model(
            url,
            token,
            args.base_model,
            items,
            out_dir / args.base_out_file,
            max_workers=48,
            max_tokens=args.max_tokens,
        )
    adapted_res = run_model(
        url,
        token,
        args.adapted_model,
        items,
        out_dir / args.adapted_out_file,
        max_workers=48,
        max_tokens=args.max_tokens,
    )

    # Summarize head-to-head
    bmap = {r["id"]: r for r in base_res}
    rmap = {r["id"]: r for r in adapted_res}
    benches = sorted({r["benchmark"] for r in base_res})
    summary = {}
    print(f"\n=== PUBLIC BENCHMARK SUMMARY (Base vs {args.adapted_model}) ===", flush=True)
    for b in benches + ["ALL"]:
        ids = [i for i in bmap if b == "ALL" or bmap[i]["benchmark"] == b]
        n = len(ids)
        ba = sum(bmap[i]["correct"] for i in ids)
        ra = sum(rmap[i]["correct"] for i in ids)
        be = sum(1 for i in ids if bmap[i]["error"])
        re_ = sum(1 for i in ids if rmap[i]["error"])
        w = sum(1 for i in ids if rmap[i]["correct"] and not bmap[i]["correct"])
        losses = sum(1 for i in ids if bmap[i]["correct"] and not rmap[i]["correct"])
        summary[b] = {
            "n": n,
            "base_correct": ba,
            "base_acc": round(ba / n, 4),
            "adapted_correct": ra,
            "adapted_acc": round(ra / n, 4),
            "delta_pp": round(100 * (ra - ba) / n, 2),
            "wins": w,
            "losses": losses,
            "base_errors": be,
            "adapted_errors": re_,
        }
        print(
            f"  {b:22s} n={n:3d}  Base={ba:3d}/{n} ({100 * ba / n:5.2f}%)  {args.adapted_model}={ra:3d}/{n} ({100 * ra / n:5.2f}%)  "
            f"delta={100 * (ra - ba) / n:+5.2f}pp  W/L={w}/{losses} ({w - losses:+d})  errs={be}/{re_}",
            flush=True,
        )
    (out_dir / args.summary_file).write_text(json.dumps(summary, indent=2))
    print(f"Saved summary -> {out_dir / args.summary_file}", flush=True)


if __name__ == "__main__":
    main()
