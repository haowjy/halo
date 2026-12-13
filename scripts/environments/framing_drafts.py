"""Draft, validate and rank researcher notes without sending hidden task records."""

import json
import math
import random
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .delivery_contract import DELIVERY_CONNECTORS, delivery_structure
from .framing_rules import protected_terms, variant_rejection
from .prompt_contract import METRICS_SLOT

RESEARCHER_VARIANTS = 3
VARIANTS_PER_TASK = RESEARCHER_VARIANTS + 1
MAX_OUTPUT_TOKENS = 96

_TRAIN_VOICES = (
    ("PI to analyst", "a PI asking directly with “Please”", 25),
    ("methods email", "a collaborator asking with “I’d like you to”", 25),
    ("analysis ticket", "a ticket asking with “For this pass, please”", 20),
    ("facility request", "a facility researcher asking with “Can you”", 20),
    ("direct follow-up", "a follow-up asking with “I need you to”", 10),
    (
        "context-heavy collaborator",
        "a colleague asking with “I’d appreciate it if you could”",
        19,
    ),
)
_EVAL_VOICES = (
    ("review reanalysis", "a reviewer asking with “Would you”", 30),
    ("SOP handoff", "a researcher asking with “For this handoff, could you”", 25),
    ("archive liaison", "an archive liaison asking with “I’m asking you to”", 25),
    ("study coordination", "a study coordinator asking with “For this review, I’d like you to”", 20),
    (
        "context-heavy reviewer",
        "a reviewer asking with “Could I ask you to”",
        19,
    ),
)
_DIRECTIONS = """Write a short request from the researcher to the analyst. Return just the request in one paragraph.
The analyst will do the work. Ask them directly; do not say that you or your team will do it.
Lowercase a verb after a lead-in unless it starts a new sentence. If a source sentence gives background,
pass it on as context; don't turn it into an extra action. Keep the listed literals as written.
Keep each action, what it applies to, and its conditions. Add no details, reasons, findings or instructions.
Do not use labels or notes about writing."""
_REQUEST_DIRECTIONS = f"""Write just the measurement request a researcher would send to an analyst. Use the source's
purpose and limits, but reword the request rather than adding a salutation to it. Work {METRICS_SLOT} into what the
analyst should measure. Write that placeholder exactly once as a natural part of the sentence. Do not preface it
with “the following” and do not spell out metric identifiers. The delivery
instructions are supplied separately: don't ask for scripts, filenames, output formats, or tools. Don't add any
numbers, units, scientific methods, findings, or study context. Ask the analyst to do the work, not the
researcher. You can use short paragraphs or a list."""
_REVIEW = """Follow the working mode's suggested structure. Do more than add a lead-in: rewrite the request in your
own words, or put context already in the source in a different place without changing what it limits."""
_LEXICAL = """Keep the content words and action verbs in order. Keep each listed scope clause as written.
Change how you ask, not what you ask."""


_REVIEW_STYLES = {
    "PI to analyst": "Lead with what you want measured, then give the source's qualifying details.",
    "methods email": "Lead with an existing detail that determines which inputs to analyze, then ask for the analysis.",
    "analysis ticket": "Use a short question that asks for the same outcome, replacing source phrases with equivalents.",
    "facility request": "Use the source's inputs or cohort to frame the request; use a short list if it reads naturally.",
    "direct follow-up": "Put the scope at the end of the request, unambiguously tied to the original action.",
    "context-heavy collaborator": "Write as a colleague thinking aloud about the source's context before getting to the ask.",
    "review reanalysis": (
        "As a reviewer, ask the analyst to carry out the source action, then give its scope. If the source asks for "
        "a calculation or report, request that work directly rather than asking whether a result is correct."
    ),
    "SOP handoff": "Put an existing limit or condition first, then request the action it limits.",
    "archive liaison": "Ask for the same analysis in a complete, formal sentence using different phrasing.",
    "study coordination": "Put any independent actions in separate sentences without changing their order.",
    "context-heavy reviewer": "Let the question emerge after a longer, conversational explanation of the source's context.",
}


def voices_for(split):
    """Return the weighted working modes reserved for the split."""
    return _TRAIN_VOICES if split == "train" else _EVAL_VOICES


@dataclass(frozen=True)
class MeldRank:
    score: float
    flagged: bool


@dataclass(frozen=True)
class Draft:
    frame: str
    rank: MeldRank


@dataclass(frozen=True)
class Completion:
    text: str | None
    input_tokens: int | None = None
    output_tokens: int | None = None
    has_reasoning: bool = False
    finish_reason: str = "stop"


@dataclass
class DraftTrace:
    client: object
    attempts: int = 0
    endpoint_seconds: float = 0.0
    tokens_missing: int = 0
    reasoning_responses: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    rejected: list = field(default_factory=list)

    def reject(self, *, voice, draft, reason, attempt, finish_reason="stop"):
        self.rejected.append(
            {"voice": voice, "draft": draft, "reason": reason, "attempt": attempt, "finish_reason": finish_reason}
        )

    def complete(self, messages, seed):
        start = perf_counter()
        reply = self.client.complete(messages, seed)
        self.endpoint_seconds += perf_counter() - start
        self.attempts += 1
        self.reasoning_responses += reply.has_reasoning
        if any(type(n) is not int or n < 0 for n in (reply.input_tokens, reply.output_tokens)):
            self.tokens_missing += 1
        else:
            self.input_tokens += reply.input_tokens
            self.output_tokens += reply.output_tokens
        return reply


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise HTTPError(req.full_url, code, "Completion endpoint redirected", headers, fp)


class CompletionClient:
    def __init__(self, endpoint: str, model: str):
        parts = urlsplit(endpoint)
        if (
            parts.scheme not in ("http", "https")
            or not parts.hostname
            or any((parts.username, parts.password, parts.query, parts.fragment))
        ):
            raise ValueError("Pass a key-free OpenAI-compatible base URL ending in /v1")
        if not parts.path.rstrip("/").endswith("/v1"):
            raise ValueError("Pass the OpenAI-compatible base URL ending in /v1")
        if not model.strip() or re.search(r"claude|gpt|anthropic|openai", model, re.I):
            raise ValueError("Pass the served name of the approved open-weight rewrite model")
        self.url = endpoint.rstrip("/") + "/chat/completions"
        self.model = model
        self.opener = build_opener(ProxyHandler({}), _NoRedirect())

    def complete(self, messages, seed, *, max_tokens=MAX_OUTPUT_TOKENS):
        request = Request(
            self.url,
            data=json.dumps(
                {
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0.45,
                    "max_tokens": max_tokens,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "seed": seed,
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with self.opener.open(request, timeout=120) as response:
                data = json.load(response)
        except HTTPError as exc:
            raise ValueError(f"Completion endpoint refused the request (HTTP {exc.code})") from None
        choice, usage = data["choices"][0], data.get("usage") or {}
        message = choice["message"]
        text = message.get("content")
        return Completion(
            text if isinstance(text, str) else None,
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
            bool(message.get("reasoning_content") or message.get("reasoning")),
            choice["finish_reason"],
        )


def _score(score: Callable[[str], MeldRank], frame: str) -> MeldRank:
    rank = score(frame)
    if not math.isfinite(rank.score):
        raise ValueError("MELD did not return a finite score")
    return rank


def _draft_voice(trace, meld, task, settings, diversity, rng, voice, style):
    review = settings.mode == "per-framing"
    request = task.request
    scope = request.scope if request else task.scope
    source = scope.source
    keep = protected_terms(source, domain=task.domain) if request else task.keep
    messages = [
        {
            "role": "system",
            "content": _REQUEST_DIRECTIONS if request else _DIRECTIONS + "\n" + (_REVIEW if review else _LEXICAL),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "working mode": _REVIEW_STYLES[voice] if review else style,
                    "discipline (for context only, do not copy)": task.context,
                    "source framing": source,
                    "protected literals": keep,
                    "scope sentences": scope.condition_sentences,
                },
                ensure_ascii=False,
            ),
        },
    ]
    candidates = []
    for _ in range(settings.attempts):
        reply = trace.complete(messages, rng.randrange(2**31))
        attempt = trace.attempts
        frame = reply.text.strip() if reply.text else ""
        if not frame or reply.finish_reason != "stop":
            reason = "invalid or incomplete response"
        elif request:
            reason = request.rejection(frame)
        else:
            reason = variant_rejection(scope, frame, review=review)
        if not reason:
            reason = diversity.rejection(task.split, frame)
        if not reason and any(frame == draft.frame for draft, _, _, _ in candidates):
            reason = "unchanged candidate"
        vector = None
        if not reason and settings.mode == "per-task":
            vector = meld.embed(frame)
            reason = diversity.semantic_rejection(vector)
        if reason:
            trace.reject(
                voice=voice, draft=reply.text, reason=reason, attempt=attempt, finish_reason=reply.finish_reason
            )
            continue
        draft = Draft(frame, _score(meld.rank, request.request(frame) if request else frame))
        candidates.append((draft, vector, reply.text, attempt))
        if not draft.rank.flagged or len(candidates) >= settings.meld_best_of:
            break

    winner = None
    for draft, vector, raw, attempt in sorted(candidates, key=lambda entry: entry[0].rank.score):
        reason = "MELD not selected" if winner else diversity.reserve(task.split, draft.frame, vector)
        if reason:
            trace.reject(voice=voice, draft=raw, reason=reason, attempt=attempt)
        else:
            winner = draft
    return winner


def select_variant(variants, seed, task_id):
    return random.Random(f"{seed}:{task_id}:variant").randrange(len(variants)) if variants else None


def draft_variants(client, meld, task, settings, diversity, *, prior_review_count=None):
    """Choose one passing draft per working mode, retaining the lowest MELD candidate."""
    request = task.request
    unit = task.pool_key[1] if settings.mode == "per-framing" else task.id
    seed = f"{settings.seed}:{task.split}:{unit}"
    if prior_review_count is not None:
        seed += f":top-up:{prior_review_count}"
    rng = random.Random(seed)
    trace = DraftTrace(client)
    variants = []
    if task.scope.source:
        *voices, rambling = voices_for(task.split)
        chosen = []
        target = settings.framing_variants if settings.mode == "per-framing" else VARIANTS_PER_TASK
        while len(chosen) < target - 1:
            if not voices:
                *voices, _ = voices_for(task.split)
            (voice,) = rng.choices(voices, weights=[entry[2] for entry in voices])
            voices.remove(voice)
            chosen.append(voice)
        for voice, style, _ in (*chosen, rambling):
            if draft := _draft_voice(trace, meld, task, settings, diversity, rng, voice, style):
                framing = request.request(draft.frame) if request else draft.frame
                variants.append(
                    {
                        **({"request_template": draft.frame} if request else {}),
                        "voice": voice,
                        "framing": framing,
                        "prompt": request.prompt(framing, request_only=False)
                        if request
                        else f"{framing}\n\n{task.contract}",
                        "meld": draft.rank.score,
                    }
                )
    return {
        "id": task.id,
        "split": task.split,
        "domain": task.domain,
        "original_framing": task.original,
        "framing_source": task.scope.source,
        "original_prompt": task.original_prompt,
        "prompt_variants": variants,
        "selected_variant": select_variant(variants, settings.seed, task.id),
        "endpoint": settings.endpoint if task.scope.source else None,
        "model": settings.model if task.scope.source else None,
        "attempts": trace.attempts,
        "rejections": dict(Counter(entry["reason"] for entry in trace.rejected)),
        "original_meld": _score(meld.rank, task.original).score if task.original else None,
        "endpoint_seconds": trace.endpoint_seconds,
        "input_tokens": trace.input_tokens,
        "output_tokens": trace.output_tokens,
        "responses_without_usage": trace.tokens_missing,
        "responses_with_reasoning": trace.reasoning_responses,
    }, trace.rejected


_DELIVERY_DIRECTIONS = """Write only connective prose and the supplied fact placeholders, each exactly once. The
placeholders already contain the entire requested actions, filenames, formats and rules. Do not write any of those
facts yourself, including numbers, units, file extensions, tools or methods. Order the facts as a researcher would.
Use sentence breaks, short paragraphs or bullets to make that order clear. Each placeholder expands to an instruction
clause, so connect whole clauses rather than inserting them into noun phrases. Return only the delivery text."""
_DELIVERY_STYLES = (
    ("deliverable first", "Lead with what should be delivered and put the relevant checks afterward."),
    ("workflow", "Put the inputs and protocol up front and move from intake to the result in one paragraph."),
    ("handoff list", "Give each of the major steps its own line; use a short lead-in if it helps."),
    ("practical follow-up", "Address the analyst directly. Group the filename and format facts together."),
    (
        "context-heavy collaborator",
        "As a colleague, connect the facts in a conversational order over several sentences.",
    ),
)


def draft_delivery(client, meld, job, settings, prior, count):
    """Draft distinct structural alternatives for one split and delivery shape."""
    contract = job.request.delivery
    rng = random.Random(f"{settings.seed}:{job.split}:{contract.shape}:delivery:{len(prior)}")
    trace = DraftTrace(client)
    variants = []
    texts = {row["delivery_template"] for row in prior}
    structures = {delivery_structure(text) for text in texts}
    for index in range(count):
        voice, structure = _DELIVERY_STYLES[index % len(_DELIVERY_STYLES)]
        messages = [
            {"role": "system", "content": _DELIVERY_DIRECTIONS},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "delivery style": structure,
                        "delivery placeholders": {f"[[{key}]]": fact for key, fact in contract.facts.items()},
                        "allowed connective words": sorted(DELIVERY_CONNECTORS),
                    }
                ),
            },
        ]
        for _ in range(settings.attempts):
            reply = trace.complete(messages, rng.randrange(2**31))
            text = reply.text.strip() if reply.text else ""
            reason = (
                contract.rejection(text)
                if text and reply.finish_reason == "stop"
                else "invalid or incomplete response"
            )
            signature = delivery_structure(text) if not reason else None
            if not reason and signature in structures:
                reason = "duplicate delivery structure"
            if reason:
                trace.reject(
                    voice=voice,
                    draft=reply.text,
                    reason=reason,
                    attempt=trace.attempts,
                    finish_reason=reply.finish_reason,
                )
                continue
            structures.add(signature)
            variants.append(
                {"voice": voice, "delivery_template": text, "meld": _score(meld.rank, contract.render(text)).score}
            )
            break
    return variants, trace.rejected, trace.attempts


def delivery_voices():
    return {voice for voice, _ in _DELIVERY_STYLES}
