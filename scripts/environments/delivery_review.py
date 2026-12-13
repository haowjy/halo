"""Review, assign and report the phrasing of each split's delivery shapes."""

import random
from collections import Counter, defaultdict

from .delivery_contract import delivery_structure
from .framing_drafts import RESEARCHER_VARIANTS, delivery_voices


def delivery_key(job):
    return job.split, job.request.delivery.shape


def delivery_jobs(jobs):
    """Select one representative per split and contract shape."""
    representatives = {}
    for job in jobs:
        if job.request:
            first = representatives.setdefault(delivery_key(job), job)
            if first.request.delivery.facts.keys() != job.request.delivery.facts.keys():
                raise ValueError(f"{job.id}: delivery facts vary within a shape")
    return representatives


def review_delivery_row(job, variant):
    contract = job.request.delivery
    delivery = contract.render(variant["delivery_template"])
    return {
        "kind": "delivery",
        "split": job.split,
        "template": contract.shape,
        "domain": job.domain,
        "framing_source": contract.fallback,
        "protocol_excerpt": job.protocol_excerpt,
        "representative_id": job.id,
        "original_prompt": job.original_prompt,
        "prompt": job.request.prompt(job.request.original_request, request_only=False, delivery=delivery),
        "framing": delivery,
        "delivery_facts": contract.facts,
        **variant,
        "faithful": None,
    }


def split_review_rows(rows):
    requests, delivery = [], []
    for row in rows:
        (delivery if row.get("kind") == "delivery" else requests).append(row)
    return requests, delivery


def approved_delivery_pools(jobs, rows):
    originals = delivery_jobs(jobs)
    variants = defaultdict(list)
    signatures = defaultdict(set)
    for row in rows:
        key = row["split"], row["template"]
        job = originals.get(key)
        if job is None or type(row["faithful"]) is not bool:
            raise ValueError("Every delivery decision needs a known split/shape and a true or false faithful field")
        variant = {field: row[field] for field in ("voice", "delivery_template", "meld")}
        draft = variant["delivery_template"]
        if variant["voice"] not in delivery_voices() or job.request.delivery.rejection(draft):
            raise ValueError(f"{job.id}: invalid delivery variant")
        if not isinstance(row.get("review_note", ""), str):
            raise ValueError(f"{job.id}: review_note must be text")
        metadata = {field: value for field, value in row.items() if field != "review_note"}
        if {**metadata, "faithful": None} != review_delivery_row(job, variant):
            raise ValueError(f"{job.id}: delivery decision changed source metadata")
        if not row["faithful"]:
            continue
        signature = delivery_structure(draft)
        if signature in signatures[key]:
            raise ValueError(f"{job.id}: duplicate approved delivery structure")
        signatures[key].add(signature)
        variants[key].append(variant)
    return {
        key: {
            "split": job.split,
            "template": job.request.delivery.shape,
            "representative_id": job.id,
            "variants": variants[key],
        }
        for key, job in originals.items()
    }


def task_delivery(job, pools, seed, *, request_only):
    """Return the chosen delivery text, placement and fallback status for a task."""
    contract = job.request.delivery
    variants = pools[delivery_key(job)]["variants"]
    fallback = len(variants) < RESEARCHER_VARIANTS
    rng = random.Random(f"{seed}:{job.id}:delivery")
    delivery = contract.fallback if fallback else contract.render(rng.choice(variants)["delivery_template"])
    placement = "separate" if request_only else "after" if fallback else rng.choice(("before", "after", "woven"))
    return {
        "id": job.id,
        "split": job.split,
        "shape": contract.shape,
        "delivery_contract": delivery,
        "placement": placement,
        "fallback": fallback,
    }


def delivery_coverage(jobs, pools):
    """Count tasks on fixed fallback text, with shortfalls per split and shape."""
    counts = Counter(delivery_key(job) for job in jobs if job.request)
    return [
        {
            "split": split,
            "shape": shape,
            "tasks": counts[split, shape],
            "approved_phrasings": len(pool["variants"]),
            "fallback_tasks": counts[split, shape] if len(pool["variants"]) < RESEARCHER_VARIANTS else 0,
        }
        for (split, shape), pool in pools.items()
    ]
