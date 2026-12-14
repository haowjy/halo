"""Serve text rollouts and local PEFT adapters over HTTP on a trusted network."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import re
import time
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from threading import TIMEOUT_MAX, Condition, Lock, Thread
from typing import Any, Literal
from uuid import uuid4

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from jinja2 import TemplateError
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from pydantic import BaseModel, Field
from safetensors import SafetensorError
from safetensors.torch import load_file
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    LogitsProcessorList,
    MinPLogitsWarper,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    RepetitionPenaltyLogitsProcessor,
    TopKLogitsWarper,
    TopPLogitsWarper,
)
from transformers.core_model_loading import rename_source_key
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.checkpoint.hub_layout import export_conversions, reversed_export_transforms
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.parallelize import apply_ep_layers, ep_claimed_blocks
from halo.hardware import supports_grouped_mm
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, warm_inkling2_relative_flex_kernels
from halo.models.attention.selection import resolve_attn_implementation
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.introspection.config_access import get_config_field
from scripts.inference.inkling2_decode_graph import (
    ACTIVE_ADAPTER,
    DEFAULT_DECODE_BUCKETS,
    BucketedDecode,
    DecodeAdapter,
)
from scripts.inference.inkling2_rollout_cache import StaticDecodeCache, merge_rows, select_rows, supports_row_resize

logger = logging.getLogger(__name__)

_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
_INSTANCE_ID = str(uuid4())
_BATCH_SUMMARY_STEPS = 256
_BATCHED_MM_MAX_TOKENS = 16
_PEFT_PREFIX = "base_model.model."
_INKLING_MESSAGE = "<|message_model|>"
_INKLING_END = "<|end_message|>"
_INKLING_STOP = "<|content_model_end_sampling|>"
_INKLING_THINKING = "<|content_thinking|>"
_INKLING_TEXT = "<|content_text|>"
_INKLING_TOOL = "<|content_invoke_tool_json|>"
_INKLING_BLOCK = re.compile(
    rf"{re.escape(_INKLING_MESSAGE)}([^<]*)"
    rf"({re.escape(_INKLING_THINKING)}|{re.escape(_INKLING_TEXT)}|{re.escape(_INKLING_TOOL)})"
    rf"(.*?)(?={re.escape(_INKLING_END)}|{re.escape(_INKLING_MESSAGE)}|{re.escape(_INKLING_STOP)}|\Z)",
    re.DOTALL,
)


@dataclass(frozen=True, slots=True)
class ServerSettings:
    model: str
    served_model_name: str | None = None
    dtype: str = "bfloat16"
    device: str = "auto"
    attn_implementation: str | None = None
    max_model_len: int = 32768
    max_lora_rank: int = 64
    max_loras: int = 4
    max_cpu_loras: int = 8
    tool_call_parser: Literal["inkling", "none"] = "inkling"
    reasoning_parser: Literal["inkling", "none"] = "inkling"
    pad_token: str | None = None
    use_grouped_gemm: bool = True
    experts_implementation: Literal["auto", "batched_mm"] = "auto"
    max_batch_size: int = 8
    max_refill_per_step: int = 4
    batch_wait_ms: float = 25.0
    compile_decode: bool = False
    compile_decode_buckets: tuple[int, ...] = DEFAULT_DECODE_BUCKETS
    require_compile_decode: bool = False

    def __post_init__(self) -> None:
        if self.max_batch_size < 1:
            raise ValueError("--max-batch-size must be at least 1")
        if self.max_refill_per_step < 1:
            raise ValueError("--max-refill-per-step must be at least 1")
        if not 0 <= self.batch_wait_ms / 1000 <= TIMEOUT_MAX:
            raise ValueError("--batch-wait-ms must be nonnegative and fit a thread timeout")

        if self.compile_decode and (not self.compile_decode_buckets or min(self.compile_decode_buckets) < 1):
            raise ValueError("--compile-decode-buckets requires positive sizes.")
        if self.compile_decode and self.max_model_len < 2:
            raise ValueError("--compile-decode requires --max-model-len of at least 2.")


class TokenizeRequest(BaseModel):
    prompt: str


class DetokenizeRequest(BaseModel):
    model: str | None = None
    tokens: list[int]


class AdapterRequest(BaseModel):
    lora_name: str = Field(min_length=1, pattern=r"^[^.]+$")


class LoadAdapterRequest(AdapterRequest):
    lora_path: str = Field(min_length=1)


class SleepRequest(BaseModel):
    level: Literal[1] = 1
    abort_inflight: bool = False


class SamplingRequest(BaseModel):
    model: str | None = None
    temperature: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    top_p: float = Field(default=1.0, gt=0, le=1)
    top_k: int = Field(default=-1, ge=-1)
    min_p: float = Field(default=0.0, ge=0, le=1)
    repetition_penalty: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    max_tokens: int = Field(default=2048, ge=0)
    stop_token_ids: list[int] | None = None
    ignore_eos: bool = False
    seed: int | None = Field(default=None, ge=-(1 << 63), lt=1 << 64)
    stream: Literal[False] = False
    return_token_ids: bool = False


class ChatRequest(SamplingRequest):
    messages: list[dict[str, Any]] = Field(min_length=1)
    tools: list[dict[str, Any]] | None = None
    reasoning_effort: str | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    thinking_token_budget: None = None
    logprobs: bool = False
    top_logprobs: int = Field(default=0, ge=0)


class CompletionRequest(SamplingRequest):
    prompt: str | list[str] | list[int] | list[list[int]]
    prompt_logprobs: int | None = Field(default=None, ge=0)
    logprobs: int | None = Field(default=None, ge=0)
    n: int = Field(default=1, ge=1)
    structured_outputs: None = None


@dataclass(slots=True)
class Generation:
    ids: list[int]
    finish_reason: str
    logprobs: list[float]
    candidates: list[dict[int, float]]


@dataclass(slots=True)
class DecodeRow:
    prompt: list[int]
    request: SamplingRequest
    top_logprobs: int | None
    result: Future[Generation] = field(default_factory=Future)


class RolloutSampler:
    """Filter only the sampler's logits; keep the trainer's temperature-scaled distribution for scoring."""

    def __init__(self, request: SamplingRequest, top_logprobs: int | None, device: torch.device):
        self._samples = request.temperature > 0
        self._temperature = max(request.temperature, 1e-6) if request.temperature else 1.0
        self._top_logprobs = top_logprobs
        self._selected: list[torch.Tensor] = []
        self._candidates: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._filters = LogitsProcessorList()
        if request.repetition_penalty != 1:
            self._filters.append(RepetitionPenaltyLogitsProcessor(request.repetition_penalty))
        if request.temperature:
            if request.top_k > 0:
                self._filters.append(TopKLogitsWarper(request.top_k))
            if request.min_p > 0:
                self._filters.append(MinPLogitsWarper(request.min_p))
            if request.top_p < 1:
                self._filters.append(TopPLogitsWarper(request.top_p))
        self._generator = None
        if request.seed is not None and request.temperature:
            self._generator = torch.Generator(device=device).manual_seed(request.seed)

    @staticmethod
    def sample(scores: torch.Tensor, states: list[_DecodeState | None], pad: torch.Tensor) -> torch.Tensor:
        """Sample a batch without changing the draw order or scoring the filtered distribution."""
        active = [(i, state) for i, state in enumerate(states) if state is not None]
        scaled = scores.float()
        if any(state.sampler._temperature != 1 for _, state in active):
            scales = {i: state.sampler._temperature for i, state in active if state.sampler._temperature != 1}
            scaled = torch.cat(
                [scaled[i : i + 1] / scales[i] if i in scales else scaled[i : i + 1] for i in range(len(states))]
            )

        logits = scaled
        if any(state.sampler._filters for _, state in active):
            filtered = {
                i: state.sampler._filters(
                    state.history[:, : state.length] if state.history is not None else None, scaled[i : i + 1]
                )
                for i, state in active
                if state.sampler._filters
            }
            logits = torch.cat([filtered[i] if i in filtered else scaled[i : i + 1] for i in range(len(states))])

        def rows(values: torch.Tensor, indices: list[int]) -> torch.Tensor:
            return values if len(indices) == len(states) else torch.cat([values[i : i + 1] for i in indices])

        sampled = [(i, state.sampler) for i, state in active if state.sampler._samples]
        greedy = [i for i, state in active if not state.sampler._samples]
        if len(greedy) == len(states):
            tokens = logits.argmax(dim=-1, keepdim=True)
        else:
            picked = [pad] * len(states)
            if sampled:
                probabilities = rows(logits, [i for i, _ in sampled]).softmax(dim=-1).split(1)
                # A batched multinomial cannot take one generator per row, and changing
                # the shape of a draw changes the RNG stream even for unseeded requests.
                for (i, sampler), probability in zip(sampled, probabilities, strict=True):
                    picked[i] = torch.multinomial(probability, 1, generator=sampler._generator)
            if greedy:
                greedy_tokens = rows(logits, greedy).argmax(dim=-1, keepdim=True)
                for i, token in zip(greedy, greedy_tokens.split(1), strict=True):
                    picked[i] = token
            tokens = torch.cat(picked)

        scored = [(i, state.sampler) for i, state in active if state.sampler._top_logprobs is not None]
        if scored:
            indices = [i for i, _ in scored]
            logprobs = rows(scaled, indices).log_softmax(dim=-1)
            selected = logprobs.gather(-1, rows(tokens, indices))
            for (_, sampler), logprob, chosen in zip(scored, logprobs, selected, strict=True):
                sampler._selected.append(chosen)
                if sampler._top_logprobs:
                    sampler._candidates.append(logprob.topk(min(sampler._top_logprobs, scaled.size(-1))))
        return tokens

    def finish(self, tokens: list[int], finish_reason: str) -> Generation:
        logprobs = torch.cat(self._selected).tolist() if self._selected else []
        candidates = []
        if self._candidates:
            values, ids = zip(*self._candidates, strict=True)
            candidates = [
                dict(zip(token_row, logp_row, strict=True))
                for token_row, logp_row in zip(torch.stack(ids).tolist(), torch.stack(values).tolist(), strict=True)
            ]
        return Generation(tokens, finish_reason, logprobs, candidates)


@dataclass(slots=True)
class _DecodeState:
    row: DecodeRow
    budget: int
    stops: set[int]
    sampler: RolloutSampler
    history: torch.Tensor | None
    generated: list[int] = field(default_factory=list)

    @property
    def length(self) -> int:
        return len(self.row.prompt) + len(self.generated)

    @property
    def remaining(self) -> int:
        return self.budget - len(self.generated)


_LOOP_BREAKER_ENABLED = os.environ.get("ROLLOUT_LOOP_BREAKER", "").strip().lower() in {"1", "true", "yes"}


def _has_tail_loop(tokens: list[int]) -> bool:
    """Detect genuine stuck repetition loops at the tail of generated tokens.

    Checked every 64 tokens. Fires only when an exact token block of length p in [1, 256]
    repeats consecutively at the tail at least max(4, ceil(512 / p)) times: >= 512 repeated
    tokens, so a short run of identical blank table rows or JSON objects in a file write is not
    cut, while a real stuck loop (which runs to the cap) is still caught early.
    """
    n = len(tokens)
    if n < 64 or (n & 63) != 0:
        return False
    max_p = min(256, n // 4)
    for p in range(1, max_p + 1):
        reps = max(4, (512 + p - 1) // p)
        if n < p * reps:
            continue
        block = tokens[n - p : n]
        if all(tokens[n - k * p : n - (k - 1) * p] == block for k in range(2, reps + 1)):
            return True
    return False


class _DecodeBatch:
    def __init__(self, states: list[_DecodeState], device: torch.device, pad: int):
        self.states: list[_DecodeState | None] = list(states)
        self.end = max(state.length for state in states)
        self.mask = self._build_mask(states, self.end, device)
        self.input_ids = torch.tensor(
            [[pad] * (self.end - state.length) + state.row.prompt for state in states], device=device
        )
        prompt_mask = self.mask[:, : self.end]
        self.position_ids = (prompt_mask.cumsum(-1) - 1).masked_fill_(prompt_mask == 0, 1)
        self.cache = None
        self.pad = self.input_ids.new_full((1, 1), pad)
        self.resizable = False

    def advance(
        self,
        model: PreTrainedModel | PeftModel,
        logits_kwargs: dict[str, int],
        *,
        allow_resize: bool,
        decoder: BucketedDecode | None = None,
    ) -> tuple[int, int]:
        if decoder is not None:
            if not isinstance(self.cache, StaticDecodeCache):
                decoder.cache.load_rows(self.cache, 0, self.end - 1, self.end - 1)
                self.cache = decoder.cache
                self.left_pads = (self.mask == 0).sum(-1)
            logits = decoder(self.input_ids, self.position_ids, self.left_pads, self.end - 1)
        else:
            outputs = model(
                input_ids=self.input_ids,
                attention_mask=self.mask[:, : self.end],
                position_ids=self.position_ids,
                cache=self.cache,
                use_cache=True,
                return_dict=True,
                **logits_kwargs,
            )
            if outputs.cache is None:
                raise RuntimeError("Rollout model did not return a cache with use_cache=True.")
            if self.cache is None and allow_resize:
                self.resizable = supports_row_resize(outputs.cache)
                if not self.resizable:
                    logger.warning(
                        "Using a static rollout batch: unsupported %s layout.", type(outputs.cache).__name__
                    )
            self.cache = outputs.cache

            logits = outputs.logits
        self.input_ids = RolloutSampler.sample(logits[:, -1], self.states, self.pad)
        keep = []
        survivors = []
        completed = generated = 0
        for i, (state, token) in enumerate(zip(self.states, self.input_ids.squeeze(-1).tolist(), strict=True)):
            if state is None:
                continue
            generated += 1
            state.generated.append(token)
            stopped = token in state.stops
            looped = _LOOP_BREAKER_ENABLED and not stopped and _has_tail_loop(state.generated)
            if looped:
                logger.warning("Loop breaker triggered after %d generated tokens; ending generation.", len(state.generated))
            if stopped or looped or not state.remaining:
                state.row.result.set_result(state.sampler.finish(state.generated, "stop" if stopped else "length"))
                self.states[i] = None
                completed += 1
            else:
                if state.history is not None:
                    state.history[:, state.length - 1 : state.length] = self.input_ids[i : i + 1]
                keep.append(i)
                survivors.append(state)

        # The mask includes the sampled token for the next forward; the cache does not yet.
        self.end += 1
        self.position_ids = self.position_ids[:, -1:] + 1
        if not keep:
            self.states.clear()
        elif self.resizable and completed:
            self.states = survivors
            old_end, self.end = self.end, max(state.length for state in survivors)
            indices = self.input_ids.new_tensor(keep)
            if isinstance(self.cache, StaticDecodeCache):
                self.cache.move_rows(indices, old_end - 1, self.end - 1)
            else:
                select_rows(self.cache, indices, self.end - 1)
            self.input_ids = self.input_ids.index_select(0, indices)
            self.position_ids = self.position_ids.index_select(0, indices)
            self.mask = self._build_mask(survivors, self.end, self.input_ids.device)
            if isinstance(self.cache, StaticDecodeCache):
                self.left_pads = (self.mask == 0).sum(-1)
        return completed, generated

    def merge(self, incoming: _DecodeBatch) -> None:
        new_end = max(self.end, incoming.end)
        states = self.states + incoming.states
        input_ids = torch.cat((self.input_ids, incoming.input_ids))
        position_ids = torch.cat((self.position_ids, incoming.position_ids))
        mask = self._build_mask(states, new_end, input_ids.device)
        if isinstance(self.cache, StaticDecodeCache):
            if new_end != self.end:
                indices = torch.arange(len(self.states), device=input_ids.device)
                self.cache.move_rows(indices, self.end - 1, new_end - 1)
            self.cache.load_rows(incoming.cache, len(self.states), new_end - 1, incoming.end - 1)
            self.left_pads = (mask == 0).sum(-1)
        else:
            merge_rows(self.cache, incoming.cache, new_end - 1)
        self.end, self.states, self.input_ids, self.position_ids, self.mask = (
            new_end,
            states,
            input_ids,
            position_ids,
            mask,
        )

    @staticmethod
    def _build_mask(states: list[_DecodeState | None], end: int, device: torch.device) -> torch.Tensor:
        active = [state for state in states if state is not None]
        remaining = max(state.remaining for state in active)
        left_pads = torch.tensor([end - state.length for state in active], device=device)
        return (torch.arange(end + remaining, device=device) >= left_pads[:, None]).long()


@dataclass(slots=True)
class _BatchTelemetry:
    adapter: str
    pending_count: Callable[[], int]
    start: float = field(default_factory=time.time)
    rows_served: int = 0
    total_gen_tokens: int = 0
    decode_steps: int = 0
    prefill_steps: int = 0
    active_rows: int = 0
    queue_waits_s: list[float] = field(default_factory=list)

    def log(self) -> None:
        print(  # noqa: T201
            json.dumps(
                {
                    "event": "batch",
                    "t_start": round(self.start, 3),
                    "t_end": round(time.time(), 3),
                    "rows_served": self.rows_served,
                    "total_gen_tokens": self.total_gen_tokens,
                    "decode_steps": self.decode_steps,
                    "prefill_steps": self.prefill_steps,
                    "mean_active_batch": self.active_rows / self.decode_steps if self.decode_steps else 0.0,
                    "queue_waits_s": self.queue_waits_s,
                    "adapter": self.adapter,
                    "pending_left": self.pending_count(),
                }
            ),
            flush=True,
        )
        self.start = time.time()
        self.rows_served = self.total_gen_tokens = self.decode_steps = self.prefill_steps = self.active_rows = 0
        self.queue_waits_s.clear()


def parse_inkling_message(text: str, *, parse_tools: bool = True, parse_reasoning: bool = True) -> dict[str, Any]:
    """Parse Inkling message blocks, omitting tool calls whose JSON did not finish."""
    content, reasoning, calls = [], [], []
    for block in _INKLING_BLOCK.finditer(text):
        recipient, marker, value = block.groups()
        if marker == _INKLING_THINKING and parse_reasoning:
            reasoning.append(value)
        elif marker == _INKLING_TOOL and parse_tools:
            try:
                payload = json.loads(value)
            except ValueError:
                continue
            if not isinstance(payload, dict) or not isinstance(payload.get("args"), dict):
                continue
            name = payload.get("name") or recipient.strip()
            if not isinstance(name, str) or not name:
                continue
            calls.append(
                {
                    "id": f"call_{len(calls)}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(payload["args"])},
                }
            )
        elif marker == _INKLING_TEXT:
            content.append(value)
        else:
            content.append(block.group())
    return {
        "role": "assistant",
        "content": "".join(content),
        "reasoning_content": "".join(reasoning),
        "tool_calls": calls,
    }


def _validate_text_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copy messages, joining text parts and decoding OpenAI tool arguments for HF chat templates."""
    messages = deepcopy(messages)
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            if not all(isinstance(part, dict) and part.get("type") == "text" for part in content):
                raise ValueError("Only text message parts are supported.")
            message["content"] = "".join(part["text"] for part in content)
        for call in message.get("tool_calls") or ():
            function = call["function"]
            arguments = function["arguments"]
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(arguments, dict):
                raise ValueError("Tool arguments must be a JSON object.")
            function["arguments"] = arguments
    return messages


def _resolve_adapter_layout(
    model: PreTrainedModel, config: LoraConfig, state: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    live_paths = dict(model.named_modules())
    paths = {key.partition(".lora_")[0].removeprefix(_PEFT_PREFIX) for key in state if ".lora_" in key}
    missing = paths - live_paths.keys()
    if not missing:
        # Halo's wire config has no base_model_name_or_path and names only module suffixes.
        if paths and not config.base_model_name_or_path:
            config.target_modules = paths
        return state
    renames, converters = reversed_export_transforms(export_conversions(model))
    hub_to_live = {}
    for live in live_paths:
        hub, claimed_by = rename_source_key(f"{live}.weight", renames, converters, reverse=True)
        if claimed_by is None and hub.removesuffix(".weight") in missing:
            hub_to_live.setdefault(hub.removesuffix(".weight"), []).append(live)
    unresolved = {path for path in missing if len(hub_to_live.get(path, ())) != 1}
    if unresolved:
        keys = [key for key in state if key.partition(".lora_")[0].removeprefix(_PEFT_PREFIX) in unresolved]
        raise ValueError(f"Adapter tensors do not match unambiguous live module paths: {sorted(keys)}")
    remapped = {}
    targets = set()
    for key, tensor in state.items():
        module, marker, leaf = key.partition(".lora_")
        if not marker:
            raise ValueError(f"Cannot remap non-LoRA tensor {key!r} in a hub-spelled adapter.")
        path = module.removeprefix(_PEFT_PREFIX)
        live = hub_to_live[path][0] if path in missing else path
        targets.add(live)
        new_key = f"{_PEFT_PREFIX}{live}{marker}{leaf}"
        if new_key in remapped:
            raise ValueError(f"Multiple adapter tensors map to {new_key!r}.")
        remapped[new_key] = tensor
    config.target_modules = targets
    return remapped


def _token_usage(prompt_tokens: int, completion_tokens: int) -> dict[str, int]:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


class RolloutServer:
    def __init__(self, settings: ServerSettings, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase):
        self.settings = settings
        self.base = model.eval()
        eos = model.generation_config.eos_token_id
        self._eos_token_ids = {eos} if isinstance(eos, int) else set(eos or ())
        if tokenizer.eos_token_id is not None:
            self._eos_token_ids.add(tokenizer.eos_token_id)
        self.tokenizer = tokenizer
        self.served_name = settings.served_model_name or settings.model
        self._lock = Lock()
        self._power_lock = Lock()
        self._power_state: Literal["awake", "paused", "asleep"] = "awake"
        self._abort_inflight = False
        self._home_device = model.device
        self._tokenizer_lock = Lock()
        self._batch_ready = Condition()
        self._pending: defaultdict[str, deque[tuple[DecodeRow, float]]] = defaultdict(deque)
        self._in_use: Counter[str] = Counter()
        self._retiring: set[str] = set()
        self._batch_running = False
        self._peft: PeftModel | None = None
        self._adapters: dict[str, Path] = {}
        self._decode_adapter: DecodeAdapter | None = None
        self._decoder: BucketedDecode | None = None
        self._decode_lock = Lock() if settings.compile_decode else nullcontext()
        if settings.compile_decode and not isinstance(
            model.config.get_text_config(decoder=True), Inkling2LoopTextConfig
        ):
            raise ValueError("--compile-decode requires Inkling-2-Mini.")
        num_embeddings = model.get_input_embeddings().num_embeddings
        self._vocab_size = min(num_embeddings, get_config_field(model.config, "unpadded_vocab_size", num_embeddings))

    def model_cards(self) -> list[dict[str, Any]]:
        with self._lock:
            names = [(self.served_name, None), *((name, self.served_name) for name in self._adapters)]
        return [
            {"id": name, "object": "model", "parent": parent, "max_model_len": self.settings.max_model_len}
            for name, parent in names
        ]

    def server_info(self) -> dict[str, Any]:
        settings = self.settings
        return {
            "backend": "transformers",
            "model_path": settings.model,
            "served_model_name": self.served_name,
            "model_type": self.base.config.model_type,
            "dtype": settings.dtype,
            "max_model_len": settings.max_model_len,
            "enable_lora": True,
            "max_lora_rank": settings.max_lora_rank,
            "max_loras": settings.max_loras,
            "max_cpu_loras": settings.max_cpu_loras,
            "runtime_lora_updating": True,
            "tool_call_parser": settings.tool_call_parser,
            "reasoning_parser": settings.reasoning_parser,
            "instance_id": _INSTANCE_ID,
        }

    def sleep(self, *, abort_inflight: bool = False) -> None:
        """Refuse new generations, drain or abort admitted work, then offload the model and its adapters."""
        with self._power_lock:
            with self._batch_ready:
                if self._power_state == "asleep":
                    return
                self._power_state = "paused"
                self._abort_inflight = abort_inflight
                if abort_inflight:
                    # Fail queued rows immediately so /sleep never stalls behind abandoned requests.
                    sleep_err = HTTPException(503, "Rollout server is sleeping; call POST /wake before retrying.")
                    for queue in self._pending.values():
                        while queue:
                            queued_row, _ = queue.popleft()
                            if not queued_row.result.done():
                                queued_row.result.set_exception(sleep_err)
                    self._pending.clear()
                self._batch_ready.notify_all()
                # Never hold the model lock while a worker still needs to forward.
                self._batch_ready.wait_for(lambda: not self._batch_running and not self._in_use)
                self._abort_inflight = False
            with self._lock:
                model = self.base if self._peft is None else self._peft
                self._decoder = None
                model.to("cpu")
                if self._home_device.type == "cuda":
                    gc.collect()
                    with torch.cuda.device(self._home_device):
                        torch.cuda.empty_cache()
                        alloc_gb = torch.cuda.memory_allocated(self._home_device) / (1024**3)
                        res_gb = torch.cuda.memory_reserved(self._home_device) / (1024**3)
                    logger.info("Rollout server asleep: cuda allocated=%.2f GiB reserved=%.2f GiB", alloc_gb, res_gb)
                with self._batch_ready:
                    self._power_state = "asleep"

    def wake(self) -> None:
        """Restore the model and adapters to their serving device before reopening admission."""
        with self._power_lock, self._lock:
            with self._batch_ready:
                if self._power_state == "awake":
                    return
                # On a failed move, sleep must offload any weights that reached CUDA.
                self._power_state = "paused"
            model = self.base if self._peft is None else self._peft
            model.to(self._home_device)
            self.warm_decode()
            with self._batch_ready:
                self._power_state = "awake"

    def load_adapter(self, request: LoadAdapterRequest) -> None:
        name, path = request.lora_name, Path(request.lora_path)
        with self._rebuild_lock(), self._lock:
            if (
                name == self.served_name
                or (self.settings.compile_decode and name == ACTIVE_ADAPTER)
                or name in self._adapters
            ):
                raise HTTPException(400, f"Model {name!r} already exists; unload it before reloading.")
            if len(self._adapters) >= self.settings.max_cpu_loras:
                raise HTTPException(400, "Adapter registry is full; unload an adapter before loading another.")
            if not path.is_dir():
                raise HTTPException(404, f"Adapter directory {str(path)!r} does not exist.")
            try:
                config = LoraConfig.from_pretrained(str(path))
                if config.bias != "none" or config.layer_replication:
                    raise ValueError("LoRA must leave the base model's biases and layer layout unchanged.")
                config.inference_mode = True
                config.init_lora_weights = False
                if max(config.r, *config.rank_pattern.values(), 0) > self.settings.max_lora_rank:
                    raise ValueError(f"Adapter rank exceeds max_lora_rank={self.settings.max_lora_rank}.")
                state = _resolve_adapter_layout(self.base, config, load_file(path / "adapter_model.safetensors"))
                self._install_adapter(name, config, state)
            except (OSError, ValueError, TypeError, KeyError, SafetensorError) as exc:
                raise HTTPException(400, f"Cannot load adapter {name!r}: {exc}") from exc
            self._adapters[name] = path
            logger.info("Loaded adapter %s from %s", name, path)

    def unload_adapter(self, name: str) -> None:
        with self._lock:
            if name not in self._adapters:
                raise HTTPException(404, f"Unknown adapter {name!r}.")
            with self._batch_ready:
                if name in self._retiring:
                    raise HTTPException(409, f"Adapter {name!r} is already unloading.")
                self._retiring.add(name)
        try:
            with self._batch_ready:
                self._batch_ready.wait_for(lambda: not self._pending.get(name) and not self._in_use[name])
            with self._rebuild_lock(), self._lock:
                if len(self._adapters) == 1 and self._decode_adapter is None:
                    self._peft.unload()
                    self._peft = None
                    if self._power_state == "awake":
                        self.warm_decode()
                else:
                    self._peft.delete_adapter(name)
                del self._adapters[name]
                if self._decode_adapter is not None:
                    with torch.no_grad():
                        self._decode_adapter.forget(name)
                logger.info("Unloaded adapter %s", name)
                with self._batch_ready:
                    self._retiring.discard(name)
        except BaseException:
            with self._batch_ready:
                self._retiring.discard(name)
            raise

    def _rebuild_lock(self) -> Lock | nullcontext:
        """Wait out the running batch only when this change may replace the decoder it holds."""
        # Until the LoRA slot exists, an adapter load or the last unload rebuilds the decoder. Once it exists (it is
        # never removed), loads and unloads only touch weights and the batch refreshes the slot under _lock each step.
        # Waiting for the whole batch there would outlast the trainer's 120 s adapter-update timeout.
        return self._decode_lock if self._decode_adapter is None else nullcontext()

    @torch.no_grad()
    def warm_decode(self) -> None:
        """Allocate cache storage and warm each decode bucket before serving."""
        if not self.settings.compile_decode:
            return
        config = self.base.config.get_text_config(decoder=True)
        max_batch_size = self.settings.max_batch_size
        sizes = (*self.settings.compile_decode_buckets, max_batch_size)
        if self.settings.experts_implementation == "batched_mm":
            sizes += (_BATCHED_MM_MAX_TOKENS,)
        buckets = sorted({min(size, max_batch_size) for size in sizes})
        default_experts = config._experts_implementation

        def experts_for_bucket(size: int) -> str:
            if (
                self.base.device.type == "cpu"
                or self.settings.experts_implementation == "batched_mm"
                or default_experts == "eager"
            ):
                return "batched_mm"
            return default_experts

        if self._decode_adapter is not None:
            self._peft.set_adapter(ACTIVE_ADAPTER, inference_mode=True)
        elif self._peft is not None:
            # No compatible slot on the PEFT model.
            return

        # Unconditionally release any previous static cache + CUDA graph pool before allocating the replacement
        # (e.g. _install_adapter clears self._decoder before calling warm_decode).
        self._decoder = None
        if self.base.device.type == "cuda":
            gc.collect()
            with torch.cuda.device(self.base.device):
                torch.cuda.empty_cache()

        ids = torch.zeros((1, 1), device=self.base.device, dtype=torch.long)
        try:
            example = self.base(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True, logits_to_keep=1)
            self._decoder = BucketedDecode(
                self.base, example.cache, buckets, self.settings.max_model_len, experts_for_bucket=experts_for_bucket
            )
        except (RuntimeError, ValueError):
            self._decoder = None
            if self.settings.require_compile_decode:
                logger.error("Compiled decode warmup failed with --require-compile-decode enabled.", exc_info=True)
                raise
            logger.warning("Could not warm compiled decode; using eager decode.", exc_info=True)
        else:
            logger.info("Warmed decode buckets %s", buckets)

    def tokenize(self, prompt: str) -> list[int]:
        with self._tokenizer_lock:
            return self.tokenizer.encode(prompt)

    def detokenize(self, request: DetokenizeRequest) -> str:
        with self._lock:
            self._require_model_name(request.model)
        return self._decode(request.tokens)

    def chat(self, request: ChatRequest) -> dict[str, Any]:
        try:
            messages = _validate_text_messages(request.messages)
            if self.tokenizer.chat_template is None:
                prompt_ids = self.tokenize("\n".join(message.get("content") or "" for message in messages))
            else:
                kwargs = dict(request.chat_template_kwargs or {})
                if reserved := kwargs.keys() & {"return_tensors", "return_dict", "padding", "truncation"}:
                    raise ValueError(
                        f"These chat_template_kwargs would change the token ID response: {sorted(reserved)}."
                    )
                if request.reasoning_effort is not None:
                    kwargs["reasoning_effort"] = request.reasoning_effort
                with self._tokenizer_lock:
                    chat = self.tokenizer.apply_chat_template(
                        messages, tools=request.tools, tokenize=True, add_generation_prompt=True, **kwargs
                    )
                prompt_ids = chat["input_ids"] if not isinstance(chat, list) else chat
        except (KeyError, TypeError, ValueError, TemplateError) as exc:
            raise HTTPException(400, f"Cannot render chat messages: {exc}") from exc
        self._validate_prompt(prompt_ids)
        name = request.model if request.model is not None else self.served_name
        top = request.top_logprobs if request.logprobs or request.return_token_ids else None
        result = self._generate_chat(name, DecodeRow(prompt_ids, request, top))
        message = self._chat_message(prompt_ids, result.ids)
        reason = "tool_calls" if result.finish_reason != "length" and message["tool_calls"] else result.finish_reason
        choice = {"index": 0, "finish_reason": reason, "message": message, "logprobs": None}
        if top is not None:
            choice["logprobs"] = {
                "content": [
                    {
                        "token": f"token_id:{token}",
                        "logprob": lp,
                        "top_logprobs": [
                            {"token": f"token_id:{candidate}", "logprob": score}
                            for candidate, score in (result.candidates[i].items() if top else ())
                        ],
                    }
                    for i, (token, lp) in enumerate(zip(result.ids, result.logprobs, strict=True))
                ]
            }
        if request.return_token_ids:
            choice["token_ids"] = result.ids
        return {
            "id": f"chatcmpl-{uuid4().hex}",
            "object": "chat.completion",
            "model": name,
            "prompt_token_ids": prompt_ids,
            "choices": [choice],
            "usage": _token_usage(len(prompt_ids), len(result.ids)),
        }

    def complete(self, request: CompletionRequest) -> dict[str, Any]:
        prompts = request.prompt
        if isinstance(prompts, str) or (prompts and isinstance(prompts[0], int)):
            prompts = [prompts]
        rows = [self.tokenize(row) if isinstance(row, str) else row for row in prompts]
        if not rows:
            raise HTTPException(400, "At least one prompt is required.")
        for ids in rows:
            self._validate_prompt(ids)
        name = request.model if request.model is not None else self.served_name
        choices, results = [], []
        with self._pin_model(name):
            if request.prompt_logprobs is not None:
                if len(rows) != 1 or request.n != 1 or request.max_tokens > 1:
                    raise HTTPException(400, "Prompt rescoring needs one prompt, n=1 and max_tokens <= 1.")
                with self._using_model(name) as model:
                    choices.append({"index": 0, "prompt_logprobs": self._score_prompt(model, rows[0])})
            else:
                with self._lock:
                    self._require_model_name(name)
                for ids in rows:
                    for _ in range(request.n):
                        # A seed identifies the request, not a single draw shared by every returned sequence.
                        sampling = (
                            request.model_copy(update={"seed": (request.seed + len(results)) % (1 << 64)})
                            if request.seed is not None
                            else request
                        )
                        row = DecodeRow(ids, sampling, sampling.logprobs)
                        self._generate(name, [row])
                        results.append(row.result.result())
        choices.extend(
            self._completion_choice(result, i, request.logprobs is not None) for i, result in enumerate(results)
        )
        return {
            "id": f"cmpl-{uuid4().hex}",
            "object": "text_completion",
            "model": name,
            "choices": choices,
            "usage": _token_usage(sum(map(len, rows)), sum(len(result.ids) for result in results)),
        }

    def _install_adapter(self, name: str, config: LoraConfig, state: dict[str, torch.Tensor]) -> None:
        first = self._peft is None
        peft_model = self._peft
        try:
            if first:
                peft_model = get_peft_model(self.base, config, adapter_name=name)
            else:
                peft_model.add_adapter(name, config)
            expected = get_peft_model_state_dict(peft_model, adapter_name=name, save_embedding_layers=False)
            missing = expected.keys() - state.keys()
            unexpected = state.keys() - expected.keys()
            wrong_shape = sorted(k for k in expected.keys() & state.keys() if expected[k].shape != state[k].shape)
            if missing or unexpected or wrong_shape:
                raise ValueError(
                    f"Adapter tensors do not match {type(self.base).__name__}: missing={sorted(missing)}, "
                    f"unexpected={sorted(unexpected)}, wrong shapes={wrong_shape}."
                )
            set_peft_model_state_dict(peft_model, state, adapter_name=name)
            peft_model.eval()
        except Exception:
            if first and peft_model is not None:
                peft_model.unload()
            elif peft_model is not None and name in peft_model.peft_config:
                peft_model.delete_adapter(name)
            raise
        self._peft = peft_model
        if self.settings.compile_decode and self._decode_adapter is None:
            self._decoder = None
            if DecodeAdapter.linear_layers(self.base, name, state):
                try:
                    peft_model.add_adapter(ACTIVE_ADAPTER, config)
                except (RuntimeError, ValueError):
                    if ACTIVE_ADAPTER in peft_model.peft_config:
                        peft_model.delete_adapter(ACTIVE_ADAPTER)
                    logger.warning(
                        "Could not install the compiled decode LoRA slot; using eager decode.", exc_info=True
                    )
                else:
                    peft_model.eval()
                    self._decode_adapter = DecodeAdapter(self.base)
                    with torch.no_grad():
                        self._decode_adapter.refresh(None)
                    if self._power_state == "awake":
                        self.warm_decode()
        if self._decode_adapter is not None:
            self._decode_adapter.register(name, state)
        if self.settings.compile_decode and (self._decode_adapter is None or not self._decode_adapter.supports(name)):
            logger.warning("Adapter %s does not match the compiled decode layout; using eager decode.", name)

    def _require_model_name(self, name: str | None) -> str:
        if name is None or name == self.served_name:
            return self.served_name
        if name not in self._adapters:
            raise HTTPException(404, f"Unknown model {name!r}.")
        return name

    @contextmanager
    def _using_model(self, name: str, *, batched_mm: bool = False) -> Iterator[PreTrainedModel | PeftModel]:
        # Match the forward-only graph compiled during attention warm-up.
        with self._lock, torch.no_grad():
            self._require_model_name(name)
            if batched_mm:
                text = self.base.config.get_text_config(decoder=True)
                prefill_impl = text._experts_implementation
                text._experts_implementation = "batched_mm"
            try:
                if self._peft is None:
                    yield self.base
                elif name == self.served_name:
                    with self._peft.disable_adapter():
                        yield self._peft
                    if self._decode_adapter is not None:
                        self._peft.set_adapter(ACTIVE_ADAPTER, inference_mode=True)
                else:
                    if self.settings.compile_decode:
                        self._peft.set_adapter(name, inference_mode=True)
                    else:
                        self._peft.set_adapter(name)
                    yield self._peft
            finally:
                if batched_mm:
                    text._experts_implementation = prefill_impl

    def _require_awake(self) -> None:
        if self._power_state != "awake":
            raise HTTPException(503, "Rollout server is sleeping; call POST /wake before retrying.")

    @contextmanager
    def _pin_model(self, name: str) -> Iterator[None]:
        with self._batch_ready:
            self._require_awake()
            if name in self._retiring:
                raise HTTPException(404, f"Unknown model {name!r}.")
            self._in_use[name] += 1
        try:
            yield
        finally:
            with self._batch_ready:
                self._in_use[name] -= 1
                if not self._in_use[name]:
                    del self._in_use[name]
                    self._batch_ready.notify_all()

    def _validate_prompt(self, ids: list[int]) -> None:
        if not ids:
            raise HTTPException(400, f"Prompt must contain 1 to {self.settings.max_model_len} tokens.")
        if len(ids) > self.settings.max_model_len:
            raise HTTPException(
                400,
                f"Prompt length ({len(ids)}) exceeds the maximum model length ({self.settings.max_model_len}); "
                f"must contain 1 to {self.settings.max_model_len} tokens.",
            )
        if any(not 0 <= token < self._vocab_size for token in ids):
            raise HTTPException(400, f"Prompt token IDs must be in [0, {self._vocab_size}).")

    def _generate_chat(self, name: str, row: DecodeRow) -> Generation:
        enqueued_at = time.monotonic()
        with self._batch_ready:
            self._require_awake()
            if name in self._retiring:
                raise HTTPException(404, f"Unknown model {name!r}.")
            if not self._batch_running:
                Thread(target=self._drain_chat_batches, daemon=True).start()
                self._batch_running = True
            self._pending[name].append((row, enqueued_at))
            self._batch_ready.notify_all()
        return row.result.result()

    def _drain_chat_batches(self) -> None:
        size = self.settings.max_batch_size
        wait = self.settings.batch_wait_ms / 1000
        in_flight: set[Future[Generation]] = set()

        def pending_count() -> int:
            with self._batch_ready:
                return sum(len(queue) for queue in self._pending.values())

        def take_rows(count: int, *, refill: bool = False) -> list[DecodeRow]:
            rows = []
            with self._batch_ready:
                if refill and any(adapter != target and queue for adapter, queue in self._pending.items()):
                    return rows
                if queue := self._pending.get(target):
                    now = time.monotonic()
                    for _ in range(min(count, len(queue))):
                        row, enqueued_at = queue.popleft()
                        in_flight.add(row.result)
                        row.result.add_done_callback(in_flight.discard)
                        telemetry.queue_waits_s.append(round(now - enqueued_at, 4))
                        rows.append(row)
                    if not queue:
                        del self._pending[target]
            return rows

        def refill_rows(count: int) -> list[DecodeRow]:
            return take_rows(count, refill=True)

        try:
            while True:
                with self._batch_ready:
                    if not self._pending:
                        # Retire the worker atomically with observing an empty queue.
                        self._batch_running = False
                        self._batch_ready.notify_all()
                        return
                    target = next(iter(self._pending))
                    queue = self._pending[target]
                    if wait:
                        self._batch_ready.wait_for(lambda queue=queue: len(queue) >= size, timeout=wait)
                    self._in_use[target] += 1

                try:
                    telemetry = _BatchTelemetry(target, pending_count)
                    rows = take_rows(size)
                    try:
                        with self._lock:
                            self._require_model_name(target)
                        self._generate(target, rows, refill_rows, telemetry)
                        if telemetry.queue_waits_s or telemetry.rows_served:
                            telemetry.log()
                    except Exception as exc:
                        for future in tuple(in_flight):
                            if not future.done():
                                future.set_exception(exc)
                finally:
                    with self._batch_ready:
                        self._in_use[target] -= 1
                        if not self._in_use[target]:
                            del self._in_use[target]
                        if target in self._pending:
                            self._pending[target] = self._pending.pop(target)
                        self._batch_ready.notify_all()
        except BaseException as exc:
            with self._batch_ready:
                pending, self._pending = self._pending, defaultdict(deque)
                self._batch_running = False
                self._batch_ready.notify_all()
            for future in tuple(in_flight):
                if not future.done():
                    future.set_exception(exc)
            for queue in pending.values():
                for row, _ in queue:
                    if not row.result.done():
                        row.result.set_exception(exc)
            raise

    def _generate(
        self,
        name: str,
        rows: list[DecodeRow],
        refill: Callable[[int], list[DecodeRow]] | None = None,
        telemetry: _BatchTelemetry | None = None,
    ) -> None:
        with self._decode_lock:
            self._generate_batch(name, rows, refill, telemetry)

    def _generate_batch(
        self,
        name: str,
        rows: list[DecodeRow],
        refill: Callable[[int], list[DecodeRow]] | None,
        telemetry: _BatchTelemetry | None,
    ) -> None:
        decoder = self._decoder
        adapter_name = None if name == self.served_name else name
        if (
            decoder is not None
            and adapter_name is not None
            and (self._decode_adapter is None or not self._decode_adapter.supports(adapter_name))
        ):
            decoder = None
        device = self.base.device
        pad = self.tokenizer.pad_token_id or 0
        logits_kwargs = {"logits_to_keep": 1} if self.base._supports_logits_to_keep() else {}
        # The cache shapes alone do not guarantee that a model's attention survives shifting KV offsets.
        allow_resize = (
            refill is not None
            and self.settings.max_batch_size > 1
            and isinstance(self.base.config.get_text_config(decoder=True), Inkling2LoopTextConfig)
        )

        def advance(batch: _DecodeBatch) -> None:
            prefill = batch.cache is None
            batched_mm = (
                self.settings.experts_implementation == "batched_mm"
                and not prefill
                and batch.input_ids.numel() <= _BATCHED_MM_MAX_TOKENS
            )
            if decoder is not None and not prefill:
                with self._lock, torch.no_grad():
                    if self._decode_adapter is not None:
                        self._decode_adapter.refresh(adapter_name)
                    finished, generated = batch.advance(
                        self.base, logits_kwargs, allow_resize=allow_resize, decoder=decoder
                    )
            else:
                with self._using_model(name, batched_mm=batched_mm) as model:
                    finished, generated = batch.advance(model, logits_kwargs, allow_resize=allow_resize)
            if telemetry is not None:
                telemetry.rows_served += finished
                telemetry.total_gen_tokens += generated
                if prefill:
                    telemetry.prefill_steps += 1
                else:
                    telemetry.decode_steps += 1
                    telemetry.active_rows += generated

        def prefill(rows: list[DecodeRow]) -> _DecodeBatch | None:
            states = []
            for row in rows:
                budget = min(row.request.max_tokens, self.settings.max_model_len - len(row.prompt))
                if not budget:
                    row.result.set_result(Generation([], "length", [], []))
                    if telemetry is not None:
                        telemetry.rows_served += 1
                    continue
                stops = set(row.request.stop_token_ids or ())
                if not row.request.ignore_eos:
                    stops |= self._eos_token_ids
                history = None
                if row.request.repetition_penalty != 1:
                    history = torch.empty((1, len(row.prompt) + budget), device=device, dtype=torch.long)
                    history[0, : len(row.prompt)] = torch.tensor(row.prompt, device=device)
                sampler = RolloutSampler(row.request, row.top_logprobs, device)
                states.append(_DecodeState(row, budget, stops, sampler, history))
            if states:
                batch = _DecodeBatch(states, device, pad)
                advance(batch)
                if batch.states:
                    return batch
            return None

        batch = prefill(rows)
        while batch is not None:
            if self._abort_inflight:
                sleep_err = HTTPException(503, "Rollout server is sleeping; call POST /wake before retrying.")
                for state in batch.states:
                    if not state.row.result.done():
                        state.row.result.set_exception(sleep_err)
                batch.states.clear()
                break
            free_slots = self.settings.max_batch_size - len(batch.states)
            if (
                refill is not None
                and batch.resizable
                and free_slots > 0
                and (waiting := refill(min(self.settings.max_refill_per_step, free_slots)))
            ):
                try:
                    incoming = prefill(waiting)
                    if incoming is not None and not isinstance(batch.cache, StaticDecodeCache):
                        batch.merge(incoming)
                except Exception as exc:
                    logger.warning("Refill of %d rows failed; keeping the live batch.", len(waiting), exc_info=True)
                    # A future holding the original traceback would keep the failed CUDA allocations alive.
                    for row in waiting:
                        if not row.result.done():
                            row.result.set_exception(exc.with_traceback(None))
                else:
                    # Static cache writes cannot be rolled back on device failure. Fail the batch rather than
                    # continuing with potentially shifted KV rows.
                    if incoming is not None and isinstance(batch.cache, StaticDecodeCache):
                        batch.merge(incoming)
                finally:
                    incoming = None
            advance(batch)
            if telemetry is not None and telemetry.prefill_steps + telemetry.decode_steps >= _BATCH_SUMMARY_STEPS:
                telemetry.log()
            if not batch.states:
                batch = None

    def _score_prompt(self, model: PreTrainedModel | PeftModel, prompt: list[int]) -> list[dict | None]:
        ids = torch.tensor([prompt], device=self.base.device)
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, :-1]
        # Keep the fp32 normalization workspace bounded even when scoring a long prompt.
        selected = [
            chunk.float().log_softmax(-1).gather(-1, tokens[:, None]).squeeze(-1)
            for chunk, tokens in zip(logits.split(256), ids[0, 1:].split(256), strict=True)
        ]
        scores = torch.cat(selected).tolist()
        return [
            None,
            *(
                {str(token): {"logprob": score, "rank": 1, "decoded_token": ""}}
                for token, score in zip(prompt[1:], scores, strict=True)
            ),
        ]

    def _decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        with self._tokenizer_lock:
            return self.tokenizer.decode(
                ids, skip_special_tokens=skip_special_tokens, clean_up_tokenization_spaces=False
            )

    def _chat_message(self, prompt: list[int], completion: list[int]) -> dict[str, Any]:
        tools = self.settings.tool_call_parser == "inkling"
        reasoning = self.settings.reasoning_parser == "inkling"
        if tools or reasoning:
            raw = self._decode(completion)
            if completion:
                suffix = self._decode(prompt[-16:])
                for prefix in (
                    _INKLING_MESSAGE + _INKLING_THINKING,
                    _INKLING_MESSAGE + _INKLING_TEXT,
                    _INKLING_MESSAGE,
                ):
                    if suffix.endswith(prefix):
                        raw = prefix + raw
                        break
            if _INKLING_BLOCK.search(raw):
                return parse_inkling_message(raw, parse_tools=tools, parse_reasoning=reasoning)
        return {
            "role": "assistant",
            "content": self._decode(completion, skip_special_tokens=True),
            "reasoning_content": "",
            "tool_calls": [],
        }

    def _completion_choice(self, result: Generation, index: int, logprobs: bool) -> dict[str, Any]:
        return {
            "index": index,
            "text": self._decode(result.ids, skip_special_tokens=True),
            "token_ids": result.ids,
            "finish_reason": result.finish_reason,
            "logprobs": {
                "token_logprobs": result.logprobs,
                "tokens": [f"token_id:{token}" for token in result.ids],
                "top_logprobs": [
                    {f"token_id:{token}": lp for token, lp in candidates.items()} for candidates in result.candidates
                ],
            }
            if logprobs
            else None,
        }


def build_app(server: RolloutServer) -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        return {"object": "list", "data": server.model_cards()}

    app.get("/server_info")(server.server_info)
    app.post("/v1/chat/completions")(server.chat)
    app.post("/v1/completions")(server.complete)

    @app.post("/sleep")
    def sleep(request: SleepRequest | None = None) -> dict[str, str]:
        server.sleep(abort_inflight=bool(request and request.abort_inflight))
        return {"status": "ok"}

    @app.post("/wake")
    def wake() -> dict[str, str]:
        server.wake()
        return {"status": "ok"}

    @app.post("/tokenize")
    def tokenize(request: TokenizeRequest) -> dict[str, list[int]]:
        return {"tokens": server.tokenize(request.prompt)}

    @app.post("/detokenize")
    def detokenize(request: DetokenizeRequest) -> dict[str, str]:
        return {"prompt": server.detokenize(request)}

    @app.post("/v1/load_lora_adapter")
    def load_adapter(request: LoadAdapterRequest) -> dict[str, str]:
        server.load_adapter(request)
        return {"status": "ok"}

    @app.post("/v1/unload_lora_adapter")
    def unload_adapter(request: AdapterRequest) -> dict[str, str]:
        server.unload_adapter(request.lora_name)
        return {"status": "ok"}

    return app


def load_server(settings: ServerSettings) -> RolloutServer:
    config = AutoConfig.from_pretrained(settings.model)
    if settings.experts_implementation == "batched_mm" and not isinstance(
        config.get_text_config(decoder=True), Inkling2LoopTextConfig
    ):
        raise ValueError("--experts-implementation batched_mm requires Inkling-2-Mini.")
    apply_inkling2_patches()
    loader = (
        AutoModelForImageTextToText
        if type(config) in AutoModelForImageTextToText._model_mapping
        or getattr(config, "text_config", None) is not None
        else AutoModelForCausalLM
    )
    device = settings.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    dtype = _DTYPES[settings.dtype]
    configure_float32_matmul_precision()
    attn_implementation = resolve_attn_implementation(
        config,
        settings.attn_implementation if device.type == "cuda" else "eager",
        dtype,
        sinks_policy=SinksPolicy.LIVE,
    )
    model = loader.from_pretrained(
        settings.model,
        config=config,
        dtype=dtype,
        device_map={"": device},
        attn_implementation=attn_implementation,
    )
    wrapped = False
    if settings.experts_implementation == "batched_mm":
        # Transformers 5.26 has the kernel but no shape-based "auto" dispatcher.
        model.get_correct_experts_implementation("batched_mm")
    elif settings.use_grouped_gemm and device.type == "cuda" and (block_count := len(ep_claimed_blocks(model))):
        with torch.cuda.device(device):
            if supports_grouped_mm():
                model = apply_ep_layers(
                    model,
                    EPConfig(
                        ep_size=1,
                        stage_world_size=1,
                        nvlink_domain_size=1,
                        experts_fsdp_managed=False,
                        use_grouped_gemm=True,
                    ),
                )
                wrapped = True
                logger.info("Enabled grouped GEMM for %d MoE blocks without expert sharding", block_count)
    finalize_loaded_model(model)
    if wrapped:
        # EP layers warm their expert kernels on their first forward.
        model.eval().requires_grad_(False)
        with torch.no_grad():
            ids = torch.zeros((1, 1), device=model.device, dtype=torch.long)
            model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    if device.type == "cuda" and attn_implementation == INKLING2_RELATIVE_FLEX:
        warm_inkling2_relative_flex_kernels(model, dtype=dtype, device=device)
    tokenizer = AutoTokenizer.from_pretrained(settings.model)
    if settings.pad_token is not None:
        if settings.pad_token not in tokenizer.get_vocab():
            raise ValueError(f"Pad token {settings.pad_token!r} is not in the tokenizer vocabulary.")
        tokenizer.pad_token = settings.pad_token
    elif tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.bos_token or tokenizer.unk_token
    server = RolloutServer(settings, model, tokenizer)
    server.warm_decode()
    return server


def main() -> None:
    defaults = ServerSettings(model="")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--served-model-name")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--dtype", choices=_DTYPES, default=defaults.dtype)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--attn-implementation")
    parser.add_argument("--max-model-len", type=int, default=defaults.max_model_len)
    parser.add_argument("--max-lora-rank", type=int, default=defaults.max_lora_rank)
    parser.add_argument(
        "--max-loras",
        type=int,
        default=defaults.max_loras,
        help="Batch capacity flag; requests use one adapter at a time.",
    )
    parser.add_argument(
        "--max-cpu-loras",
        type=int,
        default=defaults.max_cpu_loras,
        help="Loaded adapter limit; PEFT keeps them on the model device.",
    )
    parser.add_argument("--tool-call-parser", choices=("inkling", "none"), default=defaults.tool_call_parser)
    parser.add_argument("--reasoning-parser", choices=("inkling", "none"), default=defaults.reasoning_parser)
    parser.add_argument("--pad-token")
    parser.add_argument(
        "--no-grouped-gemm",
        dest="use_grouped_gemm",
        action="store_false",
        default=defaults.use_grouped_gemm,
        help="Keep the original MoE blocks on SM90+ CUDA devices.",
    )
    parser.add_argument(
        "--experts-implementation",
        choices=("auto", "batched_mm"),
        default=defaults.experts_implementation,
        help="auto keeps the default MoE backend; batched_mm uses native Inkling-2-Mini MoE with batched_mm "
        f"for cached decode of up to {_BATCHED_MM_MAX_TOKENS} tokens per forward.",
    )
    parser.add_argument("--max-batch-size", type=int, default=defaults.max_batch_size)
    parser.add_argument("--max-refill-per-step", type=int, default=defaults.max_refill_per_step)
    parser.add_argument("--batch-wait-ms", type=float, default=defaults.batch_wait_ms)
    parser.add_argument("--compile-decode", action="store_true", help="Capture bucketed Inkling-2-Mini decode.")
    parser.add_argument("--compile-decode-buckets", nargs="+", type=int, default=defaults.compile_decode_buckets)
    parser.add_argument(
        "--require-compile-decode",
        action="store_true",
        help="Fail instead of falling back to eager decode if compiled decode warmup fails.",
    )
    args = vars(parser.parse_args())
    host, port = args.pop("host"), args.pop("port")
    for bound in ("max_model_len", "max_lora_rank", "max_loras", "max_cpu_loras"):
        if args[bound] <= 0:
            parser.error(f"--{bound.replace('_', '-')} must be positive")
    if args["max_loras"] > args["max_cpu_loras"]:
        parser.error("--max-loras must not exceed --max-cpu-loras")
    try:
        settings = ServerSettings(**args)
    except ValueError as exc:
        parser.error(str(exc))
    uvicorn.run(build_app(load_server(settings)), host=host, port=port)


if __name__ == "__main__":
    main()
