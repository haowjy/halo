"""Build or verify a key-free rewrite of the morphometry and science releases."""

import argparse
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from filecmp import cmp
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from time import perf_counter

import numpy as np

from ..delivery_contract import DeliveryContract
from ..delivery_review import (
    approved_delivery_pools,
    delivery_coverage,
    delivery_jobs,
    delivery_key,
    review_delivery_row,
    split_review_rows,
    task_delivery,
)
from ..framing_drafts import (
    MAX_OUTPUT_TOKENS,
    RESEARCHER_VARIANTS,
    VARIANTS_PER_TASK,
    CompletionClient,
    draft_delivery,
    draft_variants,
    select_variant,
    voices_for,
)
from ..framing_meld import Meld
from ..framing_rules import FramingScope, protected_terms, term_pattern, variant_rejection
from ..prompt_contract import PromptContract
from .briefs import build_requirements, framing_scope, verify_prompt
from .overlap import framing_key, framing_ngrams, has_framing_overlap, verify_framing_overlap, verify_overlap
from .protocol import UNITS
from .reports import REPORT_FILES
from .tasks import SplitTask, load_tasks
from .volumes import LIBRARY_DIR

_DOMAIN_NAMES = {
    "cohort": "cohort bone morphometry",
    "bone": "bone morphometry",
    "plate": "plate reader analysis",
    "dose_response": "dose response",
    "qpcr": "quantitative PCR",
    "cell_imaging": "cell imaging",
    "colocalization": "fluorescence colocalization",
    "materials": "materials analysis",
    "flow": "flow cytometry",
    "microscopy": "microscopy",
    "clinical": "clinical imaging",
    "pubmedqa": "published study evidence",
    "pk": "pharmacokinetics",
    "diagnostic": "diagnostic accuracy",
    "kinetics": "enzyme kinetics",
    "expression": "differential expression",
}
_COS_LIMIT = 0.99
_VARIANTS_FILE = "prompt-variants.jsonl"
_POOLS_FILE = "framing-pools.jsonl"
_REJECTED_FILE = "rejected-drafts.jsonl"
_REVIEW_FILE = "framing-review.jsonl"
_REPORT_FILE = "framing-report.json"
_CONTRACTS_FILE = "delivery-contracts.jsonl"
_DELIVERY_POOLS_FILE = "delivery-pools.jsonl"
_REQUEST_SCOPE = "measurement-request"
_INPUT_FILE = re.compile(r"\b[\w-]+\.(?:csv|json|md|npy|npz|png|py|txt)\b")


@dataclass(frozen=True)
class RewriteTask:
    id: str
    split: str
    domain: str
    original: str
    original_prompt: str
    contract: str
    keep: tuple[str, ...]
    scope: FramingScope
    protocol_excerpt: str
    request: PromptContract | None = None

    @property
    def pool_key(self):
        return self.split, self.request.template if self.request else self.scope.source

    @property
    def context(self):
        return _DOMAIN_NAMES[self.domain]


@dataclass(frozen=True)
class RewriteSettings:
    endpoint: str
    model: str
    seed: int = 0
    attempts: int = 2
    meld_best_of: int = 2
    workers: int = 1
    mode: str = "per-task"
    framing_variants: int = 5


class Diversity:
    def __init__(self, tasks, reviewed=()):
        self.lock = RLock()
        self.keys = set()
        self.grams = defaultdict(set)
        self.vectors = None
        self.n_vectors = 0
        for task in tasks:
            if task.original:
                self._add(task.split, frame=task.original)
            elif task.scope.source:
                # A literal copy of a protocol lead is not a new voice.
                self.keys.add(framing_key(task.scope.source))

        for row in reviewed:
            if row["faithful"]:
                self._add(row["split"], frame=row.get("request_template", row["framing"]))
            else:
                self.keys.add(framing_key(row.get("request_template", row["framing"])))

    def rejection(self, split, frame):
        with self.lock:
            if framing_key(frame) in self.keys:
                return "duplicate framing"
            grams = framing_ngrams(frame)
            if any(
                has_framing_overlap(grams, other)
                for name, entries in self.grams.items()
                if name != split
                for other in entries
            ):
                return "cross-split near duplicate"
        return None

    def semantic_rejection(self, vector):
        with self.lock:
            if self.n_vectors and float((self.vectors[: self.n_vectors] @ vector).max()) >= _COS_LIMIT:
                return "embedding near duplicate"
        return None

    def reserve(self, split, frame, vector=None):
        with self.lock:
            reason = self.rejection(split, frame) or (self.semantic_rejection(vector) if vector is not None else None)
            if not reason:
                self._add(split, frame=frame, vector=vector)
            return reason

    def _add(self, split, *, frame, vector=None):
        self.keys.add(framing_key(frame))
        self.grams[split].add(frozenset(framing_ngrams(frame)))
        if vector is not None:
            if self.vectors is None:
                self.vectors = np.empty((64, vector.size), dtype=vector.dtype)
            elif self.n_vectors == len(self.vectors):
                self.vectors = np.concatenate((self.vectors, np.empty_like(self.vectors)))
            self.vectors[self.n_vectors] = vector
            self.n_vectors += 1


def _read_rows(path, *, allow_empty=False):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not rows and not allow_empty:
        raise ValueError(f"No task records in {path}")
    return rows


def _write_rows(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _verify_release(source, rewritten, *, shared=False, requests=False, library=None):
    splits, frames, seen = {}, {}, {}
    original_keys = {framing_key(row["prompt"].partition("\n\n")[0]) for rows, _ in source.values() for row in rows}
    for split, (originals, tasks) in source.items():
        new_rows = rewritten[split]
        if len(originals) != len(new_rows):
            raise ValueError(f"{split}: task count changed")
        splits[split], frames[split] = [], []
        for original, task, row in zip(originals, tasks, new_rows, strict=True):
            if row != {**original, "prompt": row["prompt"]}:
                raise ValueError(f"{task.id}: original records failed validation")
            if requests:
                # The approved request pools have their own cross-split wording check.
                splits[split].append(task)
                frames[split].append(task.template_prompt.partition("\n\n")[0])
                continue
            frame, _, contract = row["prompt"].partition("\n\n")
            if shared and row["prompt"] != original["prompt"]:
                if contract != build_requirements(task) or variant_rejection(framing_scope(task), frame, review=True):
                    raise ValueError(f"{task.id}: invalid variant or changed fixed requirements")
            else:
                verify_prompt(task, row["prompt"])
            if row["prompt"] != original["prompt"]:
                key = framing_key(frame)
                origin = split, task.template_prompt.partition("\n\n")[0]
                if key in original_keys or (key in seen and (not shared or seen[key] != origin)):
                    raise ValueError(f"{split}: duplicate framing")
                seen[key] = origin
            splits[split].append(replace(task, prompt=row["prompt"]))
            frames[split].append(frame)
    return verify_overlap(splits["train"], splits["eval"], framing=(frames["train"], frames["eval"]), library=library)


def _protocol_excerpt(protocol):
    words = protocol.split()
    return " ".join(words[:100]) + (" …" if len(words) > 100 else "")


def _delivery_with_inputs(delivery, inputs):
    if not inputs:
        return delivery
    return f"{delivery} Case files, where supplied: {', '.join(sorted(inputs))}."


def _morphometry_contract(task, scope, delivery):
    requested = f"Requested: {', '.join(task.metrics)}."
    if requested not in delivery:
        raise ValueError(f"{task.id}: original request does not list the task metrics")
    # Include files referenced by the protocol, not filenames from citations.
    protocol = re.sub(r"https?://\S+", "", task.workspace_files["PROTOCOL.txt"])
    inputs = set(_INPUT_FILE.findall(protocol)) - {
        "PROTOCOL.txt",
        "measure.py",
        "measurement.json",
        *REPORT_FILES,
    }
    domain = getattr(task.visible_case, "domain", "bone")
    if domain == "bone":
        inputs.update(("scan.npy", "thickness.py"))
    elif domain == "microscopy":
        inputs.add("scan.json")
    delivery = delivery.replace(requested, "", 1).strip()
    if task.family == "report" and "measurement.json" not in delivery:
        delivery += " The supplied measure.py writes a measurement.json preview. Report on this case only."
    if task.family != "report" and "fresh cases" not in delivery:
        delivery += " The same script must work on fresh cases."
    if task.family == "refuse":
        delivery += " Refuse invalid inputs as described in PROTOCOL.txt."
    suffix = task.report_file.partition(".")[2]
    output = (
        f"write {task.report_file} for this case if it is valid"
        if task.family == "report"
        else f"have the script write {task.report_file} for valid inputs"
    )
    facts = {"PROTOCOL": "follow PROTOCOL.txt", "OUTPUT": output}
    if inputs:
        facts["INPUTS"] = f"use the case files where supplied: {', '.join(sorted(inputs))}"
    facts["UNITS"] = (
        "give the requested measurements and their units, using metric, value and unit columns "
        "or units in the column headings"
        if suffix == "csv"
        else "give the requested measurements with their units"
    )
    if task.family == "report":
        facts["PREVIEW"] = "verify the measurement.json preview from the supplied measure.py"
        facts["SCOPE"] = "report on this case only"
    else:
        facts["SCRIPT"] = "repair the supplied measure.py" if task.family == "fix" else "supply measure.py"
        facts["EXECUTION"] = "ensure the script runs without arguments on fresh cases from the case directory"
    if task.family == "refuse":
        facts["REFUSAL"] = "refuse invalid inputs as described in PROTOCOL.txt"
    contract = DeliveryContract(f"morphometry:{task.family}:{suffix}", facts, _delivery_with_inputs(delivery, inputs))
    return PromptContract(task.split_family, task.metrics, contract, scope)


def _morphometry_job(task, split, *, requests=False):
    if task.protocol == "bench":
        raise ValueError(f"{task.id}: expected an original scientific-analysis template")
    frame, _, _ = task.template_prompt.partition("\n\n")
    domain = getattr(task.visible_case, "domain", "bone")
    scope, delivery = framing_scope(task), build_requirements(task)
    return RewriteTask(
        task.id,
        split,
        domain,
        frame,
        task.template_prompt,
        delivery,
        protected_terms(frame, UNITS, domain=domain),
        scope,
        _protocol_excerpt(task.workspace_files["PROTOCOL.txt"]),
        _morphometry_contract(task, scope, delivery) if requests else None,
    )


def _load_morphometry(source):
    splits = {}
    jobs = []
    for split in ("train", "eval"):
        path = source / f"{split}.jsonl"
        rows, tasks = _read_rows(path), list(load_tasks(path))
        for task in tasks:
            if task.prompt != task.template_prompt:
                raise ValueError(f"{task.id}: expected an original scientific-analysis template")
            jobs.append(_morphometry_job(task, split))
        splits[split] = (rows, tasks)
    return splits, jobs


def _candidate_rows(trusted):
    return [{key: row[key] for key in ("id", "prompt")} for row in trusted]


def _science_contract(row, domain, scope):
    match = re.search(r"Return one JSON object with numeric keys ([\w, ]+)\.", row["prompt"])
    if not match:
        raise ValueError(f"{row['id']}: science request lacks numeric JSON keys")
    delivery = row["prompt"].replace(
        match[0], "Return one JSON object with the requested metric names as keys and numeric values."
    )
    names = row["files"].keys() - {"protocol.md"}
    metrics = tuple(match[1].split(", "))
    if set(metrics) != row["answer"].keys():
        raise ValueError(f"{row['id']}: science prompt and grading keys do not match")
    source = scope.source.replace("analysis.csv", "the analysis table")
    request_scope = FramingScope.from_visible_text(source, domain, scope.metrics)
    facts = {
        "PROTOCOL": "do the analysis in protocol.md",
        "INPUTS": f"use the workspace tables: {', '.join(sorted(names))}",
        "JSON_KEYS": "return one JSON object with the requested metric names as keys and numeric values",
        "PRECISION": "report at least five significant digits where applicable",
    }
    contract = DeliveryContract("science:compute:json", facts, _delivery_with_inputs(delivery, names))
    return PromptContract(domain, metrics, contract, request_scope)


def _science_jobs(splits, *, requests=False):
    metric_names = set(UNITS)
    if requests:
        metric_names.update(
            key
            for rows in splits.values()
            for row in rows
            if row["family"] == "research_compute"
            for key in row["answer"]
        )
    metrics = term_pattern(metric_names)
    jobs = []
    for split, rows in splits.items():
        for row in rows:
            domain = row["family"] if row["family"] == "pubmedqa" else row["id"].split("-")[1]
            protocol = opening = ""
            if domain != "pubmedqa":
                protocol = " ".join(row["files"]["protocol.md"].split())
                # A period inside analysis.csv is not the end of the lead sentence.
                if protocol:
                    opening = protocol.partition(". ")[0].removesuffix(".") + "."
            scope = FramingScope.from_visible_text(opening, domain, metrics, row["prompt"], protocol, *row["files"])
            jobs.append(
                RewriteTask(
                    row["id"],
                    split,
                    domain,
                    "",
                    row["prompt"],
                    row["prompt"],
                    protected_terms(opening, UNITS, domain=domain),
                    scope,
                    _protocol_excerpt(protocol),
                    _science_contract(row, domain, scope) if requests and opening else None,
                )
            )
    return jobs


def _load_science(source):
    splits = {split: _read_rows(source / f"{split}.trusted.jsonl") for split in ("train", "held-out")}
    for split, rows in splits.items():
        if _read_rows(source / f"{split}.candidate.jsonl") != _candidate_rows(rows):
            raise ValueError(f"{split}: science trusted and candidate records do not match")
    return splits, _science_jobs(splits)


def _verify_science(source, rewritten, jobs, *, shared=False, requests=False):
    by_id = {job.id: job for job in jobs}
    frames, seen = defaultdict(list), {}
    for split, originals in source.items():
        if len(originals) != len(rewritten[split]):
            raise ValueError(f"{split}: task count changed")
        for original, row in zip(originals, rewritten[split], strict=True):
            if row == original:
                continue
            job = by_id[original["id"]]
            if requests:
                if not job.request or row != {**original, "prompt": row["prompt"]}:
                    raise ValueError(f"{job.id}: original science records changed")
                continue
            frame, _, contract = row["prompt"].partition("\n\n")
            if (
                row != {**original, "prompt": row["prompt"]}
                or contract != job.contract
                or variant_rejection(job.scope, frame, review=shared)
            ):
                raise ValueError(f"{job.id}: framing, fixed requirements or original records failed validation")
            key = framing_key(frame)
            origin = split, job.scope.source
            if key in seen and (not shared or seen[key] != origin):
                raise ValueError(f"{split}: duplicate framing")
            seen[key] = origin
            frames[split].append((job.id, frame))
    return verify_framing_overlap(frames["train"], frames["held-out"])


def _sample(jobs, limit, seed):
    jobs = [job for job in jobs if job.scope.source]
    if limit is None:
        return jobs
    buckets = defaultdict(list)
    for job in jobs:
        buckets[job.split, job.domain].append(job)
    rng = random.Random(seed)
    # Interleave splits, taking examples from different domains before repeating one.
    by_split = defaultdict(list)
    for (split, _), group in buckets.items():
        by_split[split].append(iter(rng.sample(group, len(group))))
    ordered = [group for groups in zip_longest(*by_split.values()) for group in groups if group is not None]
    selected = []
    while len(selected) < min(limit, len(jobs)):
        for group in ordered:
            if (job := next(group, None)) is not None:
                selected.append(job)
                if len(selected) == limit:
                    break
    return selected


def _framing_jobs(jobs):
    by_source = {}
    for job in jobs:
        if job.scope.source:
            representative = by_source.setdefault(job.pool_key, job)
            if job.request and (
                representative.domain != job.domain or representative.request.scope.source != job.request.scope.source
            ):
                raise ValueError(f"{job.id}: inconsistent source for template {job.request.template}")
    return by_source


def _task_record(job, variants, seed, *, include_original=False, request_only=False, delivery=None):
    if job.request:
        variants = [{**variant, "framing": job.request.request(variant["request_template"])} for variant in variants]
        if include_original:
            variants.append({"voice": "original", "framing": job.request.original_request, "meld": None})
        variants = [
            {
                **variant,
                "prompt": job.request.prompt(
                    variant["framing"],
                    request_only=request_only,
                    delivery=delivery["delivery_contract"],
                    placement=delivery["placement"],
                ),
            }
            for variant in variants
        ]
    else:
        variants = [{**variant, "prompt": f"{variant['framing']}\n\n{job.contract}"} for variant in variants]
        if include_original:
            variants.append(
                {"voice": "original", "framing": job.original, "prompt": job.original_prompt, "meld": None}
            )
    return {
        **({"template": job.request.template} if job.request else {}),
        "id": job.id,
        "split": job.split,
        "domain": job.domain,
        "original_prompt": job.original_prompt,
        "original_framing": job.original,
        "framing_source": job.scope.source,
        "prompt_variants": variants,
        "selected_variant": select_variant(variants, seed, job.id),
        "endpoint": None,
        "model": None,
    }


def _reviewed_record(job, pools, seed, *, request_only=False, delivery=None):
    pool = pools.get(job.pool_key)
    if pool is None:
        return _task_record(job, [], seed)
    rng = random.Random(f"{seed}:{job.id}:framing-pool")
    variants = pool["variants"]
    picked = rng.sample(variants, min(RESEARCHER_VARIANTS, len(variants)))
    return _task_record(
        job,
        picked,
        seed,
        include_original=len(picked) < RESEARCHER_VARIANTS,
        request_only=request_only,
        delivery=delivery,
    )


def _verify_variants(output, jobs, prompts, report):
    records = _read_rows(output / _VARIANTS_FILE)
    if len(records) != len(jobs):
        raise ValueError("Variant records do not match the number of source tasks")
    seed = report["seed"]
    shared = report["mode"] == "per-framing"
    request_only = report.get("request_only", False)
    diversity = Diversity(jobs)
    pools, contracts = {}, {}
    if shared:
        if report.get("kind") != "reviewed release":
            raise ValueError(f"{output}: per-framing output is not a reviewed release")
        request_rows, delivery_rows = split_review_rows(_read_rows(output / _REVIEW_FILE, allow_empty=True))
        pools = _approved_pools(jobs, request_rows)
        if list(pools.values()) != _read_rows(output / _POOLS_FILE, allow_empty=True):
            raise ValueError("Framing pools do not match approved variants")
        if _uses_requests(report):
            delivery = approved_delivery_pools(jobs, delivery_rows)
            if list(delivery.values()) != _read_rows(output / _DELIVERY_POOLS_FILE, allow_empty=True):
                raise ValueError("Delivery pools do not match approved variants")
            contracts = _task_contracts(jobs, delivery, seed, request_only=request_only)
            if (
                type(request_only) is not bool
                or _read_rows(output / _CONTRACTS_FILE, allow_empty=True) != list(contracts.values())
                or report["delivery_coverage"] != (coverage := delivery_coverage(jobs, delivery))
                or report["delivery_fallback_tasks"] != sum(row["fallback_tasks"] for row in coverage)
            ):
                raise ValueError("Delivery contracts do not match the source task records")
        elif delivery_rows:
            raise ValueError("Opening-only approvals cannot contain delivery rows")

    for job, record in zip(jobs, records, strict=True):
        variants = record["prompt_variants"]
        if shared:
            expected = _reviewed_record(job, pools, seed, request_only=request_only, delivery=contracts.get(job.id))
        else:
            _verify_pool(job, variants, diversity, VARIANTS_PER_TASK, shared=False)
            expected = _task_record(job, variants, seed)
        for field in expected.keys() - {"endpoint", "model"}:
            if record[field] != expected[field]:
                raise ValueError(f"{job.id}: invalid variant or changed fixed request ({field})")
        choice = expected["selected_variant"]
        prompt = variants[choice]["prompt"] if choice is not None else job.original_prompt
        if prompts[job.id] != prompt:
            raise ValueError(f"{job.id}: selected prompt does not match the variants")


def _verify_pool(job, variants, diversity, target, *, shared):
    *regular, rambling = voices_for(job.split)
    allowed = {profile for profile, _, _ in (*regular, rambling)}
    voices = [variant["voice"] for variant in variants]
    if target is not None and (len(variants) > target or (len(variants) == target and rambling[0] not in voices)):
        raise ValueError(f"{job.id}: variant count exceeds the working-mode slots")
    if set(voices) - allowed or (not shared and len(voices) != len(set(voices))):
        raise ValueError(f"{job.id}: repeated or wrong-split working mode")
    for variant in variants:
        frame = variant["request_template"] if job.request else variant["framing"]
        reason = job.request.rejection(frame) if job.request else variant_rejection(job.scope, frame, review=shared)
        if reason:
            raise ValueError(f"{job.id}: invalid variant: {reason}")
        if reason := diversity.reserve(job.split, frame):
            raise ValueError(f"{job.id}: variant rejected: {reason}")


def _review_row(job, variant):
    row = {
        "split": job.split,
        "domain": job.domain,
        "framing_source": job.scope.source,
        "protocol_excerpt": job.protocol_excerpt,
        "representative_id": job.id,
        **{field: variant[field] for field in ("voice", "framing", "meld")},
        "faithful": None,
    }
    if job.request:
        draft = variant["request_template"]
        request = job.request.request(draft)
        row.update(
            template=job.request.template,
            request_template=draft,
            framing=request,
            original_prompt=job.original_prompt,
            prompt=job.request.prompt(request, request_only=False),
            delivery_contract=job.request.delivery.fallback,
        )
    return row


def _reviewed_variants(originals, decisions):
    variants = defaultdict(list)
    for row in decisions:
        key = row["split"], row.get("template", row["framing_source"])
        job = originals.get(key)
        if job is None or type(row["faithful"]) is not bool:
            raise ValueError("Every review decision needs a known split/source and a true or false faithful field")
        variant = {field: row[field] for field in ("voice", "framing", "meld")}
        if job.request:
            variant["request_template"] = row["request_template"]
        note = row.get("review_note", "")
        if not isinstance(note, str):
            raise ValueError(f"{job.id}: review_note must be text")
        metadata = {key: value for key, value in row.items() if key != "review_note"}
        if {**metadata, "faithful": None} != _review_row(job, variant):
            raise ValueError(f"{job.id}: review decision changed source metadata")
        if row["faithful"]:
            variants[key].append(variant)
    return variants


def _approved_pools(jobs, decisions):
    originals = _framing_jobs(jobs)
    variants = _reviewed_variants(originals, decisions)
    diversity = Diversity(jobs)
    pools = {}
    for key, job in originals.items():
        _verify_pool(job, variants[key], diversity, None, shared=True)
        pools[key] = {
            **({"template": job.request.template} if job.request else {}),
            "split": job.split,
            "framing_source": job.scope.source,
            "representative_id": job.id,
            "variants": variants[key],
        }
    return pools


def _uses_requests(report):
    scope = report.get("prompt_scope")
    if scope not in (None, _REQUEST_SCOPE) or scope and report["mode"] != "per-framing":
        raise ValueError(f"Unknown prompt scope for this rewrite: {scope!r}")
    return scope == _REQUEST_SCOPE


def _task_contracts(jobs, delivery, seed, *, request_only):
    return {job.id: task_delivery(job, delivery, seed, request_only=request_only) for job in jobs if job.request}


def verify_morphometry_framings(directory: Path, splits: dict[str, list[SplitTask]]) -> bool:
    """Verify approved prompts or apply the strict template gate; return whether requests were verified."""
    report_path = directory / _REPORT_FILE
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report["mode"] == "per-framing":
            requests = _uses_requests(report)
            jobs = [
                _morphometry_job(task, split, requests=requests) for split, tasks in splits.items() for task in tasks
            ]
            prompts = {task.id: task.prompt for tasks in splits.values() for task in tasks}
            _verify_variants(directory, jobs, prompts, report)
            return requests
        if report["mode"] != "per-task":
            raise ValueError(f"{report_path}: unknown framing mode {report['mode']!r}")
    elif (directory / _VARIANTS_FILE).exists():
        raise ValueError(f"{report_path}: missing framing report for release with prompt variants")
    if any((directory / name).exists() for name in (_POOLS_FILE, _REVIEW_FILE)):
        raise ValueError(f"{report_path}: review artifacts require a per-framing report")
    for tasks in splits.values():
        for task in tasks:
            verify_prompt(task, task.prompt)
    return False


def _distribution(values):
    if not values:
        return {"n": 0}
    quantiles = np.percentile(values, (0, 25, 50, 75, 100)).tolist()
    return dict(zip(("min", "p25", "median", "p75", "max"), quantiles, strict=True)) | {"n": len(values)}


def _report(generated, records, jobs, overlap, settings, seconds):
    rejections, samples, counts = Counter(), {}, Counter()
    eligible = sum(bool(job.scope.source) for job in jobs)
    shared = settings.mode == "per-framing"
    target = RESEARCHER_VARIANTS if shared else VARIANTS_PER_TASK

    for record in generated:
        rejections.update(record["rejections"])
    for record in records:
        count = len(record["prompt_variants"])
        counts[count] += 1
        group = record["split"], record["domain"]
        if group not in samples or len(samples[group]["prompt_variants"]) < count:
            samples[group] = record
    accepted = sum(len(r["prompt_variants"]) for r in generated)
    calls = sum(r["attempts"] for r in generated)
    missing_usage = sum(r["responses_without_usage"] for r in generated)
    input_tokens = sum(r["input_tokens"] for r in generated)
    output_tokens = sum(r["output_tokens"] for r in generated)
    active_scores = []
    rewritten = 0
    for record in records:
        choice = record["selected_variant"]
        variant = record["prompt_variants"][choice] if choice is not None else None
        if variant is not None and variant["voice"] != "original" and variant["prompt"] != record["original_prompt"]:
            rewritten += 1
        active = variant["meld"] if variant is not None else record.get("original_meld")
        if active is not None:
            active_scores.append(active)
    return {
        "total": len(jobs),
        "eligible": eligible,
        "attempted": len(records),
        "no_separate_framing": len(jobs) - eligible,
        "seed": settings.seed,
        "mode": settings.mode,
        "variants_per_task_target": target,
        "variants_per_framing_target": settings.framing_variants if shared else None,
        "generation_units_attempted": len(generated),
        "assigned_variants": sum(count * rows for count, rows in counts.items()),
        "accepted_variants": accepted,
        "rows_by_variant_count": dict(counts),
        "variant_shortfall_rows": sum(rows for count, rows in counts.items() if count < target),
        "rewritten": rewritten,
        "template_fallback": len(records) - rewritten,
        "not_sampled": eligible - len(records),
        "rejections": dict(rejections),
        "meld_before": _distribution([r["original_meld"] for r in generated if r["original_meld"] is not None]),
        "meld_after": _distribution(active_scores),
        "meld_variants": _distribution([v["meld"] for r in generated for v in r["prompt_variants"]]),
        "overlap": overlap,
        "samples": list(samples.values()),
        "generation": {
            "concurrency": settings.workers,
            "completion_calls": calls,
            "calls_per_accepted_variant": calls / accepted if accepted else None,
            "output_token_cap_per_call": MAX_OUTPUT_TOKENS,
            "output_tokens_per_call": output_tokens / calls if calls and not missing_usage else None,
            "responses_with_reasoning": sum(r["responses_with_reasoning"] for r in generated),
            "responses_without_usage": missing_usage,
            "input_tokens_per_accepted_variant": input_tokens / accepted if accepted and not missing_usage else None,
            "output_tokens_per_accepted_variant": output_tokens / accepted if accepted and not missing_usage else None,
            "client_request_seconds_per_accepted_variant": (
                sum(r["endpoint_seconds"] for r in generated) / accepted if accepted else None
            ),
            "wall_seconds": seconds,
            "note": "Generation only; request latency includes queueing. A domain-balanced sample "
            "may have a different mix and acceptance rate from the full release.",
            "wall_seconds_per_accepted_variant": seconds / accepted if accepted else None,
            "projected_build_hours_at_sample_unit_rate": (
                seconds / len(generated) * (len(_framing_jobs(jobs)) if shared else eligible) / 3600
                if generated
                else None
            ),
        },
        "prompt_variants_schema": {
            "id/split/domain": "Identity of the corresponding task row.",
            "original_prompt/original_framing": "Verbatim source prompt and opening; science has no separate opening.",
            "framing_source": "Text used for the rewrite: original opening or protocol lead; empty for PubMedQA.",
            "template": "Pool template ID (measurement-request releases only).",
            "prompt_variants": "Array of {voice, framing, prompt, meld}. For measurement requests, framing is the "
            "filled measurement request and request_template holds the approved wording before filling its metrics. "
            "The original choice has voice 'original' and no MELD score.",
            "selected_variant": "Zero-based array index used by the runtime prompt; null uses the original.",
            "endpoint/model": "Completion server and model; null for unsampled tasks or those without an opening.",
            "original_meld": "CPU MELD score for an original nonempty opening, where scored.",
            "attempts/rejections": "Completion-call count and counts by reason.",
            "endpoint_seconds/input_tokens/output_tokens/responses_without_usage": "Request cost for all drafts.",
            "responses_with_reasoning": "Requests for which the server returned a nonempty reasoning field.",
        },
    }


class Release:
    def __init__(self, source):
        self.source = source
        self.science = (source / "train.trusted.jsonl").is_file()
        self.splits, self.jobs = _load_science(source) if self.science else _load_morphometry(source)
        if len({job.id for job in self.jobs}) != len(self.jobs):
            raise ValueError("Source has duplicate task IDs")
        self.verify(source)

    def _request_jobs(self):
        if self.science:
            return _science_jobs(self.splits, requests=True)
        return [
            _morphometry_job(task, split, requests=True) for split, (_, tasks) in self.splits.items() for task in tasks
        ]

    def verify(self, output, *, report=None):
        if output != self.source:
            if report is None:
                report = json.loads((output / _REPORT_FILE).read_text(encoding="utf-8"))
            names = (
                {f"{split}.{kind}.jsonl" for split in self.splits for kind in ("trusted", "candidate")}
                if self.science
                else {f"{split}.jsonl" for split in self.splits}
            )
            for path in self.source.rglob("*"):
                relative = path.relative_to(self.source)
                if (
                    path.is_file()
                    and str(relative) not in names
                    and (not (output / relative).is_file() or not cmp(path, output / relative, shallow=False))
                ):
                    raise ValueError(f"Source asset changed: {relative}")
        shared = report is not None and report["mode"] == "per-framing"
        requests = report is not None and _uses_requests(report)
        jobs = self._request_jobs() if requests else self.jobs
        if self.science:
            rewritten = {split: _read_rows(output / f"{split}.trusted.jsonl") for split in self.splits}
            for split, rows in rewritten.items():
                if _read_rows(output / f"{split}.candidate.jsonl") != _candidate_rows(rows):
                    raise ValueError(f"{split}: science trusted and candidate records do not match")
            overlap = _verify_science(self.splits, rewritten, jobs, shared=shared, requests=requests)
        else:
            rewritten = {split: _read_rows(output / f"{split}.jsonl") for split in self.splits}
            overlap = _verify_release(
                self.splits, rewritten, shared=shared, requests=requests, library=self.source / LIBRARY_DIR
            )
        if output != self.source:
            prompts = {row["id"]: row["prompt"] for rows in rewritten.values() for row in rows}
            _verify_variants(output, jobs, prompts, report)
        return overlap

    def _check_output(self, output):
        if (
            output.exists()
            or output.is_relative_to(self.source)
            or output.is_relative_to(Path(__file__).resolve().parents[3])
        ):
            raise ValueError("Output must be a new directory outside the original release and checkout")
        output.parent.mkdir(parents=True, exist_ok=True)

    def build(self, output, client, meld, settings, *, sample=None, top_up=None):
        self._check_output(output)
        shared = settings.mode == "per-framing"
        jobs = self._request_jobs() if shared else self.jobs
        originals = _framing_jobs(jobs) if shared else None
        review, prior_deliveries = [], []
        prior_review_count = None
        if top_up is not None:
            if not shared or sample is not None:
                raise ValueError("Top-up requires per-framing mode without sampling")
            review, prior_deliveries = split_review_rows(_read_rows(top_up, allow_empty=True))
            prior_review_count = len(review)
            approved = _reviewed_variants(originals, review)
            selected = [job for key, job in originals.items() if len(approved[key]) < RESEARCHER_VARIANTS]
        else:
            selected = _sample(originals.values() if shared else jobs, sample, settings.seed)
        delivery_units = []
        prior_delivery = defaultdict(list)
        if shared:
            representatives = delivery_jobs(jobs)
            if top_up is None:
                delivery_units = _sample(representatives.values(), sample, settings.seed)
            else:
                approved = approved_delivery_pools(jobs, prior_deliveries)
                delivery_units = [
                    job for key, job in representatives.items() if len(approved[key]["variants"]) < RESEARCHER_VARIANTS
                ]
                for row in prior_deliveries:
                    prior_delivery[row["split"], row["template"]].append(row)
        diversity = Diversity(jobs, reviewed=review)
        generated, rejected = {}, []
        start = perf_counter()
        delivery_calls = 0
        pool = ThreadPoolExecutor(max_workers=settings.workers)
        try:
            reports = pool.map(
                lambda job: draft_variants(
                    client, meld, job, settings, diversity, prior_review_count=prior_review_count
                ),
                selected,
            )
            for job, (record, rejected_drafts) in zip(selected, reports, strict=True):
                task_id = record["id"]
                generated[task_id] = record
                source = record["framing_source"]
                if shared:
                    review.extend(_review_row(job, variant) for variant in record["prompt_variants"])
                rejected.extend(
                    {
                        "id": task_id,
                        "split": record["split"],
                        "domain": record["domain"],
                        "framing_source": source,
                        **entry,
                    }
                    for entry in rejected_drafts
                )
                if len(generated) % 25 == 0:
                    print(f"Checked {len(generated)}/{len(selected)} rewrite units", flush=True)
            request_seconds = perf_counter() - start
            delivery_start = perf_counter()
            deliveries = pool.map(
                lambda job: draft_delivery(
                    client, meld, job, settings, prior_delivery[delivery_key(job)], settings.framing_variants
                ),
                delivery_units,
            )
            for job, (variants, rejected_delivery, calls) in zip(delivery_units, deliveries, strict=True):
                delivery_calls += calls
                prior_deliveries.extend(review_delivery_row(job, variant) for variant in variants)
                rejected.extend(
                    {
                        "id": job.id,
                        "split": job.split,
                        "template": job.request.delivery.shape,
                        "kind": "delivery",
                        **entry,
                    }
                    for entry in rejected_delivery
                )
        finally:
            pool.shutdown(cancel_futures=True)
        if shared:
            report = _report(list(generated.values()), [], jobs, None, settings, request_seconds)
            report["delivery_generation"] = {
                "completion_calls": delivery_calls,
                "wall_seconds": perf_counter() - delivery_start,
            }
            report["prompt_scope"] = _REQUEST_SCOPE
            report["generation_pools"] = len(originals)
            report["delivery_shapes"] = len({shape for _, shape in representatives})
            report["delivery_pools"] = len(representatives)
            report["delivery_units_attempted"] = len(delivery_units)
            report["delivery_review_rows"] = len(prior_deliveries)
            report["kind"] = "review top-up" if top_up is not None else "review capture"
            if top_up is not None:
                report["prior_review_rows"] = prior_review_count
            report["pools_by_candidate_count"] = dict(
                Counter(len(record["prompt_variants"]) for record in generated.values())
            )
            with TemporaryDirectory(prefix=".framing-", dir=output.parent) as temporary:
                stage = Path(temporary) / "capture"
                stage.mkdir()
                _write_rows(stage / _REVIEW_FILE, (*review, *prior_deliveries))
                _write_rows(stage / _REJECTED_FILE, rejected)
                (stage / _REPORT_FILE).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                stage.rename(output)
            return report
        records = list(generated.values())
        report = _report(records, records, self.jobs, None, settings, request_seconds)
        return self._publish(output, generated, report, rejected)

    def build_reviewed(self, output, approvals, settings, *, request_only=False):
        self._check_output(output)
        decisions = _read_rows(approvals, allow_empty=True)
        request_rows, delivery_rows = split_review_rows(decisions)
        requests = not request_rows or any("request_template" in row for row in request_rows)
        if request_only and not requests:
            raise ValueError("Request-only releases require approvals for measurement requests, not openings")
        jobs = self._request_jobs() if requests else self.jobs
        pools = _approved_pools(jobs, request_rows)
        if delivery_rows and not requests:
            raise ValueError("Opening-only approvals cannot contain delivery rows")
        delivery = approved_delivery_pools(jobs, delivery_rows) if requests else {}
        contracts = _task_contracts(jobs, delivery, settings.seed, request_only=request_only) if requests else {}
        records = {
            job.id: _reviewed_record(
                job, pools, settings.seed, request_only=request_only, delivery=contracts.get(job.id)
            )
            for job in jobs
            if job.scope.source
        }
        report = _report([], list(records.values()), jobs, None, settings, 0)
        if requests:
            coverage = delivery_coverage(jobs, delivery)
            report.update(
                prompt_scope=_REQUEST_SCOPE,
                request_only=request_only,
                delivery_coverage=coverage,
                delivery_fallback_tasks=sum(row["fallback_tasks"] for row in coverage),
                delivery_unapproved_phrasings=sum(not row["faithful"] for row in delivery_rows),
            )
        report["kind"] = "reviewed release"
        report["approved_variants"] = sum(len(pool["variants"]) for pool in pools.values())
        report["unapproved_variants"] = sum(not row["faithful"] for row in request_rows)
        report["reviewed_pools"] = len(pools)
        report["pools_below_approval_target"] = [
            {
                "split": pool["split"],
                "representative_id": pool["representative_id"],
                "approved_variants": len(pool["variants"]),
            }
            for pool in pools.values()
            if len(pool["variants"]) < RESEARCHER_VARIANTS
        ]
        rejected_log = approvals.with_name(_REJECTED_FILE)
        rejected = (
            [json.loads(line) for line in rejected_log.read_text(encoding="utf-8").splitlines()]
            if rejected_log.is_file()
            else []
        )
        return self._publish(
            output,
            records,
            report,
            rejected,
            pools=pools,
            decisions=decisions,
            jobs=jobs,
            delivery=delivery,
            contracts=contracts,
        )

    def _publish(
        self,
        output,
        records,
        report,
        rejected,
        *,
        pools=None,
        decisions=None,
        jobs=None,
        delivery=None,
        contracts=None,
    ):
        jobs = self.jobs if jobs is None else jobs
        prompts = {
            task_id: record["prompt_variants"][choice]["prompt"]
            for task_id, record in records.items()
            if (choice := record["selected_variant"]) is not None
        }
        # Publish only after checking the complete artifact, preserving all non-JSONL assets.
        with TemporaryDirectory(prefix=".framing-", dir=output.parent) as temporary:
            stage = Path(temporary) / "release"
            shutil.copytree(self.source, stage)
            for split, data in self.splits.items():
                source = data if self.science else data[0]
                rows = [{**row, "prompt": prompts.get(row["id"], row["prompt"])} for row in source]
                if self.science:
                    _write_rows(stage / f"{split}.trusted.jsonl", rows)
                    _write_rows(stage / f"{split}.candidate.jsonl", _candidate_rows(rows))
                else:
                    _write_rows(stage / f"{split}.jsonl", rows)
            _write_rows(
                stage / _VARIANTS_FILE,
                (records.get(job.id) or _task_record(job, [], report["seed"]) for job in jobs),
            )
            if _uses_requests(report):
                _write_rows(stage / _CONTRACTS_FILE, contracts.values())
                _write_rows(stage / _DELIVERY_POOLS_FILE, delivery.values())
            _write_rows(stage / _REJECTED_FILE, rejected)
            if pools is not None:
                _write_rows(stage / _POOLS_FILE, pools.values())
                _write_rows(stage / _REVIEW_FILE, decisions)
            report["overlap"] = self.verify(stage, report=report)
            (stage / _REPORT_FILE).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            stage.rename(output)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--endpoint", help="OpenAI-compatible base URL, including /v1")
    parser.add_argument("--model", help="Served name of the open-weight model")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", choices=("per-task", "per-framing"), default=RewriteSettings.mode)
    parser.add_argument(
        "--framing-variants",
        type=int,
        default=RewriteSettings.framing_variants,
        help="Number of drafts to accept per source in per-framing mode",
    )
    parser.add_argument(
        "--attempts", type=int, default=RewriteSettings.attempts, help="Maximum completion calls per working mode"
    )
    parser.add_argument(
        "--meld-best-of",
        type=int,
        default=RewriteSettings.meld_best_of,
        help="Maximum passing drafts ranked per working mode",
    )
    parser.add_argument("--sample", type=int, help="Rewrite at most N tasks or distinct framings (by mode)")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1, help="Concurrent task rewrites")
    parser.add_argument(
        "--request-only", action="store_true", help="Keep the delivery contract out of runtime prompts"
    )
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--verify", action="store_true", help="Verify existing output without the model or MELD cache"
    )
    actions.add_argument(
        "--approvals", type=Path, help="Build per-framing release offline from marked framing-review.jsonl"
    )
    actions.add_argument(
        "--top-up", type=Path, help="Append new drafts only for pools with fewer than three approvals"
    )
    args = parser.parse_args()
    if min(args.attempts, args.meld_best_of) < 1 or (args.sample is not None and (args.sample < 1 or not args.output)):
        parser.error("--attempts, --meld-best-of and --sample must be positive; --sample also needs an output path")
    if args.framing_variants < RESEARCHER_VARIANTS:
        parser.error(f"--framing-variants must be at least {RESEARCHER_VARIANTS}")
    if args.request_only and not args.approvals:
        parser.error("--request-only requires --approvals")
    if args.approvals and (args.mode != "per-framing" or args.sample is not None or args.endpoint or args.model):
        parser.error("--approvals requires --mode per-framing without --sample, --endpoint or --model")
    if args.top_up and (args.mode != "per-framing" or args.sample is not None):
        parser.error("--top-up requires --mode per-framing without --sample")
    if not (args.verify or args.approvals) and not (args.endpoint and args.model):
        parser.error("--endpoint and --model are required to generate framings")
    source = args.source.resolve()
    default_name = "tasks-v7-human" if source.name == "tasks-v6" else source.name + "-human"
    if args.mode == "per-framing" and not (args.approvals or args.verify) and not args.output:
        parser.error("per-framing capture needs an explicit output directory")
    output = args.output.resolve() if args.output else source.with_name(default_name)
    try:
        release = Release(source)
        if args.verify:
            result = release.verify(output)
        else:
            settings = RewriteSettings(
                args.endpoint,
                args.model,
                args.seed,
                args.attempts,
                args.meld_best_of,
                args.workers,
                args.mode,
                args.framing_variants,
            )
            if args.approvals:
                result = release.build_reviewed(output, args.approvals, settings, request_only=args.request_only)
            else:
                result = release.build(
                    output,
                    CompletionClient(args.endpoint, args.model),
                    Meld(),
                    settings,
                    sample=args.sample,
                    top_up=args.top_up,
                )
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
