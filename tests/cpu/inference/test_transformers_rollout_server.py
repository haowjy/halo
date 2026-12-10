"""HTTP and log-probability checks for the Transformers rollout server."""

import json
import math
import socket
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import replace
from queue import Queue
from threading import Barrier, Condition, Event, Thread
from time import monotonic, sleep

import httpx
import pytest
import torch
import uvicorn
from fastapi import HTTPException
from fastapi.testclient import TestClient
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch.nn.attention import flex_attention as flex_attention_module
from transformers import (
    AutoModelForImageTextToText,
    MinPLogitsWarper,
    PreTrainedTokenizerFast,
    RepetitionPenaltyLogitsProcessor,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from halo.models.attention import inkling2_relative_flex, selection
from scripts.inference import inkling2_rollout_cache, transformers_rollout_server
from scripts.inference.inkling2_rollout_cache import merge_rows
from scripts.inference.transformers_rollout_server import (
    ChatRequest,
    DecodeRow,
    Generation,
    LoadAdapterRequest,
    RolloutSampler,
    RolloutServer,
    ServerSettings,
    _DecodeState,
    build_app,
    load_server,
    parse_inkling_message,
)
from tests.common.flex_sliding import no_device_check
from tests.common.inkling2 import excite_messages
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(13)
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["inkling2_loop"]).eval()
    model.save_pretrained(tmp_path)
    vocab = {"<pad>": 0, "<unk>": 1, "The": 2, "capital": 3, "of": 4, "France": 5, "is": 6, "Paris": 7}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>")
    tokenizer.save_pretrained(tmp_path)
    return tmp_path, model


@pytest.fixture
def rollout(checkpoint):
    path, model = checkpoint
    server = load_server(ServerSettings(model=str(path), served_model_name="mini", dtype="float32", device="cpu"))
    assert selection.effective_attn_implementation(server.base.config) == "eager"
    with TestClient(build_app(server)) as client:
        yield client, model


@pytest.mark.parametrize("requested", [None, "eager", "inkling2_relative_flex"])
def test_cuda_attention_selection_on_load(checkpoint, monkeypatch, requested):
    path, _ = checkpoint
    from_pretrained = AutoModelForImageTextToText.from_pretrained
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(selection, "_detect_attention_impl", lambda: "sdpa")
    monkeypatch.delenv("HALO_FP32_MATMUL_PRECISION", raising=False)
    monkeypatch.setattr(transformers_rollout_server, "warm_inkling2_relative_flex_kernels", lambda *a, **kw: None)

    def load_on_cpu(*args, **kwargs):
        assert torch.get_float32_matmul_precision() == "highest"
        with monkeypatch.context() as cpu:
            cpu.setattr(torch.cuda, "is_available", lambda: False)
            return from_pretrained(*args, **{**kwargs, "device_map": {"": "cpu"}})

    monkeypatch.setattr(AutoModelForImageTextToText, "from_pretrained", load_on_cpu)
    previous = torch.get_float32_matmul_precision()
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", torch.backends.cudnn.allow_tf32)
    try:
        torch.set_float32_matmul_precision("high")
        server = load_server(
            ServerSettings(model=str(path), dtype="float32", attn_implementation=requested, use_grouped_gemm=False)
        )
    finally:
        torch.set_float32_matmul_precision(previous)
    expected = "eager" if requested == "eager" else "inkling2_relative_flex"
    assert selection.effective_attn_implementation(server.base.config) == expected


def test_completion_rejects_padded_vocab_ids(checkpoint):
    path, model = checkpoint
    padded_id = model.get_input_embeddings().num_embeddings - 1
    model.config.text_config.unpadded_vocab_size = padded_id
    model.config.save_pretrained(path)
    server = load_server(ServerSettings(model=str(path), dtype="float32", device="cpu"))
    with TestClient(build_app(server)) as client:
        bad = client.post("/v1/completions", json={"prompt": [padded_id], "max_tokens": 1})
        assert bad.status_code == 400
        valid = client.post("/v1/completions", json={"prompt": [padded_id - 1], "max_tokens": 1})
        assert valid.status_code == 200, valid.text


def _score(client, name, tokens):
    response = client.post(
        "/v1/completions", json={"model": name, "prompt": tokens, "prompt_logprobs": 0, "max_tokens": 1}
    )
    assert response.status_code == 200, response.text
    return response.json()["choices"][0]["prompt_logprobs"]


def _direct_logprobs(model, tokens, temperature=1.0):
    ids = torch.tensor([tokens])
    with torch.inference_mode():
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, :-1]
        return (logits.float() / (temperature or 1)).log_softmax(-1)


def _direct(model, tokens):
    return _direct_logprobs(model, tokens).gather(1, torch.tensor(tokens[1:])[:, None]).squeeze(-1).tolist()


def _echoed_logs(scores, tokens):
    assert len(scores) == len(tokens)
    assert scores[0] is None
    return [score[str(token)]["logprob"] for score, token in zip(scores[1:], tokens[1:], strict=True)]


def _save_adapter(model, path):
    adapter = get_peft_model(
        deepcopy(model), LoraConfig(r=2, lora_alpha=3, target_modules=["q_proj.linear", "o_proj.linear"])
    ).eval()
    with torch.no_grad():
        for name, tensor in adapter.named_parameters():
            if ".lora_B." in name:
                tensor.normal_(std=0.75)
    adapter.save_pretrained(path)
    return adapter


@pytest.mark.parametrize(
    ("device", "enabled", "supported", "wraps"),
    [
        ("cuda:1", True, True, True),
        ("cuda:1", False, True, False),
        ("cuda:1", True, False, False),
        ("cpu", True, True, False),
    ],
)
def test_grouped_gemm_on_load(checkpoint, monkeypatch, device, enabled, supported, wraps):
    path, model = checkpoint
    calls = []

    def apply_layers(base, config):
        assert base is model
        calls.append(config)
        return base

    monkeypatch.setattr(AutoModelForImageTextToText, "from_pretrained", lambda *a, **kw: model)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(transformers_rollout_server, "supports_grouped_mm", lambda: supported)
    monkeypatch.setattr(transformers_rollout_server, "apply_ep_layers", apply_layers)
    load_server(
        ServerSettings(
            model=str(path), device=device, dtype="float32", attn_implementation="eager", use_grouped_gemm=enabled
        )
    )
    if wraps:
        (config,) = calls
        assert config.ep_size == config.stage_world_size == 1
        assert config.use_grouped_gemm
        assert config.process_group is None
    else:
        assert not calls


@torch.no_grad()
def _reference_generation(model, prompt, request):
    """Sample one unpadded row by forwarding its entire prefix at each step."""
    filters = []
    if request.repetition_penalty != 1:
        filters.append(RepetitionPenaltyLogitsProcessor(request.repetition_penalty))
    if request.temperature:
        if request.top_k > 0:
            filters.append(TopKLogitsWarper(request.top_k))
        if request.min_p:
            filters.append(MinPLogitsWarper(request.min_p))
        if request.top_p < 1:
            filters.append(TopPLogitsWarper(request.top_p))

    generator = torch.Generator().manual_seed(request.seed)
    tokens = []
    stops = set(request.stop_token_ids or ())
    if not request.ignore_eos:
        stops.add(model.generation_config.eos_token_id)
    for _ in range(request.max_tokens):
        ids = torch.tensor([prompt + tokens])
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[:, -1].float()
        scores = logits / (request.temperature or 1.0)
        for processor in filters:
            scores = processor(ids, scores)
        token = (
            torch.multinomial(scores.softmax(-1), 1, generator=generator).item()
            if request.temperature
            else scores.argmax().item()
        )
        tokens.append(token)
        if token in stops:
            return tokens, "stop"
    return tokens, "length"


@pytest.mark.parametrize("attention", ["eager", inkling2_relative_flex.INKLING2_RELATIVE_FLEX])
def test_concurrent_chat_batches_match_unpadded_forwards(checkpoint, tmp_path, monkeypatch, attention):
    path, model = checkpoint
    adapter_path = tmp_path / "adapter"
    adapter = _save_adapter(model, adapter_path)
    rollout = load_server(
        ServerSettings(
            model=str(path),
            served_model_name="mini",
            dtype="float32",
            device="cpu",
            max_batch_size=5,
            batch_wait_ms=100,
        )
    )
    if attention != "eager":
        # Exercise the CPU FlexAttention path without compiling in the short-lived batch worker.
        inkling2_relative_flex.register_inkling2_relative_flex()
        monkeypatch.setattr(flex_attention_module, "_validate_device", no_device_check)
        monkeypatch.setattr(flex_attention_module, "_FLEX_ATTENTION_DISABLE_COMPILE_DEBUG", True)
        monkeypatch.setattr(inkling2_relative_flex, "_compiled_flex", flex_attention_module.flex_attention)
        monkeypatch.setattr(inkling2_relative_flex, "_compiled_block_mask", flex_attention_module.create_block_mask)
    rollout.base.config._attn_implementation = attention
    sizes = []

    def track_prefill(_model, _args, kwargs):
        if kwargs["cache"] is None:
            sizes.append(len(kwargs["input_ids"]))

    rollout.base.register_forward_pre_hook(track_prefill, with_kwargs=True)
    server = uvicorn.Server(uvicorn.Config(build_app(rollout), access_log=False, log_level="warning"))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 10
            while not server.started and monotonic() < deadline:
                sleep(0.01)
            assert server.started
            with httpx.Client(base_url=url, timeout=30) as client:
                rows = [
                    ("The capital of", 0.0, {"repetition_penalty": 1.5}),
                    ("The capital of France is Paris Paris", 0.7, {"top_k": 8}),
                    ("Paris is France", 1.5, {"min_p": 0.2, "ignore_eos": False}),
                    ("France is", 1.0, {"top_p": 0.7}),
                    ("is", 0.0, {"max_tokens": 0}),
                ]
                bodies = [
                    {
                        "model": "mini",
                        "messages": [{"role": "user", "content": prompt}],
                        "seed": i + 3,
                        "temperature": temperature,
                        "max_tokens": i + 1,
                        "ignore_eos": True,
                        "top_logprobs": 2,
                        "return_token_ids": True,
                        **filters,
                    }
                    for i, (prompt, temperature, filters) in enumerate(rows)
                ]
                expected_ids = [rollout.tokenize(prompt) for prompt, _, _ in rows]

                def chat(body):
                    return client.post("/v1/chat/completions", json=body).raise_for_status().json()

                stop, _ = _reference_generation(model, expected_ids[0], ChatRequest(**bodies[0]))
                bodies[0].update(max_tokens=4, stop_token_ids=stop)

                def burst():
                    barrier = Barrier(len(bodies))

                    def request(body):
                        barrier.wait(timeout=5)
                        return chat(body)

                    sizes.clear()
                    with ThreadPoolExecutor(max_workers=len(bodies)) as executor:
                        responses = list(executor.map(request, bodies))
                    assert len({response["id"] for response in responses}) == len(bodies)
                    for body, response, prompt in zip(bodies, responses, expected_ids, strict=True):
                        choice = response["choices"][0]
                        tokens = choice["token_ids"]
                        entries = choice["logprobs"]["content"]
                        assert response["model"] == body["model"]
                        assert response["prompt_token_ids"] == prompt
                        reference = adapter if body["model"] == "policy" else model
                        expected, reason = _reference_generation(reference, prompt, ChatRequest(**body))
                        assert tokens == expected
                        assert choice["finish_reason"] == reason
                        assert len(entries) == len(tokens)
                        if not tokens:
                            continue
                        logits = _direct_logprobs(reference, prompt + tokens, body["temperature"])[len(prompt) - 1 :]
                        for entry, token, logprobs in zip(entries, tokens, logits, strict=True):
                            assert entry["token"] == f"token_id:{token}"
                            assert entry["logprob"] == pytest.approx(logprobs[token].item(), abs=1e-5, rel=0)
                            values, ids = logprobs.topk(2)
                            assert [candidate["token"] for candidate in entry["top_logprobs"]] == [
                                f"token_id:{t}" for t in ids.tolist()
                            ]
                            assert [candidate["logprob"] for candidate in entry["top_logprobs"]] == pytest.approx(
                                values.tolist(), abs=1e-5, rel=0
                            )

                burst()
                assert sizes == [4]

                client.post(
                    "/v1/load_lora_adapter", json={"lora_name": "policy", "lora_path": str(adapter_path)}
                ).raise_for_status()
                bodies[1]["model"] = bodies[3]["model"] = "policy"
                burst()
                assert sizes == [2, 2]
        finally:
            server.should_exit = True
            thread.join(timeout=10)
            assert not thread.is_alive()


@pytest.mark.parametrize("fail_decode", [False, True])
def test_chat_returns_short_batch_leader_before_long_row(checkpoint, monkeypatch, fail_decode):
    path, _ = checkpoint
    rollout = load_server(
        ServerSettings(model=str(path), dtype="float32", device="cpu", max_batch_size=2, batch_wait_ms=5000)
    )
    admitted, decoding, release_decode = Event(), Event(), Event()

    class AdmissionSignal(Condition):
        def notify(self, n=1):
            super().notify(n)
            admitted.set()

    def block_third_step(_model, _args, kwargs):
        if kwargs["attention_mask"].shape[1] == 5:
            assert kwargs["input_ids"].shape == (1, 1)
            decoding.set()
            assert release_decode.wait(timeout=15)
            if fail_decode:
                raise RuntimeError("decode failed")

    monkeypatch.setattr(rollout, "_batch_ready", AdmissionSignal())
    rollout.base.register_forward_pre_hook(block_third_step, with_kwargs=True)

    with TestClient(build_app(rollout)) as client, ThreadPoolExecutor(max_workers=2) as executor:

        def chat(prompt, budget):
            response = client.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": budget,
                    "temperature": 0,
                    "ignore_eos": True,
                    "return_token_ids": True,
                },
            )
            return response.raise_for_status().json()["choices"][0]["token_ids"]

        short = executor.submit(chat, "The", 2)
        try:
            assert admitted.wait(timeout=5)
            long = executor.submit(chat, "The capital of", 8)
            assert decoding.wait(timeout=10)
            assert len(short.result(timeout=5)) == 2
            assert not long.done()
        finally:
            release_decode.set()
        if fail_decode:
            with pytest.raises(RuntimeError, match="decode failed"):
                long.result(timeout=5)
        else:
            assert len(long.result(timeout=5)) == 8


@pytest.mark.parametrize(
    ("attention", "long_width", "late_width"),
    [("eager", 3, 20), (inkling2_relative_flex.INKLING2_RELATIVE_FLEX, 20, 2)],
)
@pytest.mark.parametrize(("dtype", "tolerance"), [("float32", 1e-4), ("bfloat16", 1e-2)])
def test_inkling_continuous_batch_matches_single_row(
    checkpoint, monkeypatch, attention, long_width, late_width, dtype, tolerance
):
    path, _ = checkpoint
    settings = ServerSettings(model=str(path), dtype=dtype, device="cpu", max_batch_size=2, batch_wait_ms=1000)
    rollout = load_server(settings)
    excite_messages(rollout.base)
    if attention != "eager":
        inkling2_relative_flex.register_inkling2_relative_flex()
        monkeypatch.setattr(flex_attention_module, "_validate_device", no_device_check)
        monkeypatch.setattr(flex_attention_module, "_FLEX_ATTENTION_DISABLE_COMPILE_DEBUG", True)
        monkeypatch.setattr(inkling2_relative_flex, "_compiled_flex", flex_attention_module.flex_attention)
        monkeypatch.setattr(inkling2_relative_flex, "_compiled_block_mask", flex_attention_module.create_block_mask)
    rollout.base.config._attn_implementation = attention
    for module in rollout.base.modules():
        if hasattr(module, "log_scaling_n_floor"):
            module.log_scaling_n_floor = 1  # Make a physical-for-logical position swap observable.

    def request(word, width, budget):
        return ChatRequest(
            messages=[{"role": "user", "content": " ".join([word] * width)}],
            max_tokens=budget,
            temperature=0,
            repetition_penalty=1.3,
            ignore_eos=True,
            return_token_ids=True,
        )

    short, long, late = (
        request("The", long_width + 1, 1),
        request("France", long_width, 7),
        request("Paris", late_width, 9),
    )
    single = RolloutServer(replace(settings, max_batch_size=1), rollout.base, rollout.tokenizer)
    expected = [single.chat(row)["choices"][0] for row in (short, long, late)]

    admitted = Queue()
    decoding, release_decode = Event(), Event()
    forwards = []

    class AdmissionSignal(Condition):
        def notify(self, n=1):
            super().notify(n)
            admitted.put(None)

    def trace_forward(_model, _args, kwargs):
        forwards.append((kwargs["cache"] is not None, *kwargs["input_ids"].shape, kwargs["attention_mask"].size(-1)))
        if len(forwards) == 2:
            decoding.set()
            assert release_decode.wait(timeout=10)

    monkeypatch.setattr(rollout, "_batch_ready", AdmissionSignal())
    rollout.base.register_forward_pre_hook(trace_forward, with_kwargs=True)
    with ThreadPoolExecutor(max_workers=3) as executor:
        short_result = executor.submit(rollout.chat, short)
        try:
            admitted.get(timeout=5)
            long_result = executor.submit(rollout.chat, long)
            admitted.get(timeout=5)
            assert decoding.wait(timeout=5)
            assert short_result.result(timeout=5)["choices"][0]["token_ids"] == expected[0]["token_ids"]
            late_result = executor.submit(rollout.chat, late)
            admitted.get(timeout=5)
        finally:
            release_decode.set()
        actual = [future.result(timeout=10)["choices"][0] for future in (short_result, long_result, late_result)]

    assert forwards[:4] == [
        (False, 2, long_width + 1, long_width + 1),
        (True, 1, 1, long_width + 1),  # Evict the widest row and trim its left padding.
        (False, 1, late_width, late_width),
        (True, 2, 1, max(long_width + 2, late_width + 1)),
    ]
    assert forwards[-1] == (True, 1, 1, late_width + 8)
    for got, want in zip(actual, expected, strict=True):
        assert got["token_ids"] == want["token_ids"]
        assert got["finish_reason"] == want["finish_reason"]
        actual_scores = [entry["logprob"] for entry in got["logprobs"]["content"]]
        expected_scores = [entry["logprob"] for entry in want["logprobs"]["content"]]
        assert max(abs(a - b) for a, b in zip(actual_scores, expected_scores, strict=True)) < tolerance


def test_load_and_unload_adapter_during_continuous_refill(checkpoint, tmp_path, monkeypatch):
    path, model = checkpoint
    adapter_path = tmp_path / "adapter"
    _save_adapter(model, adapter_path)
    settings = ServerSettings(
        model=str(path), served_model_name="mini", dtype="float32", device="cpu", max_batch_size=2, batch_wait_ms=10
    )
    rollout = load_server(settings)
    single = RolloutServer(replace(settings, max_batch_size=1), rollout.base, rollout.tokenizer)

    def make_req(name, prompt, budget):
        return ChatRequest(
            model=name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=budget,
            temperature=0,
            ignore_eos=True,
            return_token_ids=True,
        )

    base_req = make_req("mini", "The capital of", 6)
    refill_req = make_req("mini", "Paris", 4)
    expected_base = single.chat(base_req)["choices"][0]["token_ids"]
    expected_refill = single.chat(refill_req)["choices"][0]["token_ids"]

    between_steps, resume_decode = Event(), Event()
    steps = 0
    orig_using_model = rollout._using_model

    @contextmanager
    def pause_after_step_two(name, **kwargs):
        nonlocal steps
        with orig_using_model(name, **kwargs) as m:
            yield m
        steps += 1
        if steps == 2:
            between_steps.set()
            assert resume_decode.wait(timeout=10)

    monkeypatch.setattr(rollout, "_using_model", pause_after_step_two)
    with ThreadPoolExecutor(max_workers=4) as executor:
        first = executor.submit(rollout.chat, base_req)
        try:
            assert between_steps.wait(timeout=5)
            # Queue a refill row AND call load_adapter between decode steps while the base batch is still running.
            second = executor.submit(rollout.chat, refill_req)
            while not rollout._pending.get("mini"):
                sleep(0.005)
            rollout.load_adapter(LoadAdapterRequest(lora_name="policy", lora_path=str(adapter_path)))
            assert not first.done()
        finally:
            resume_decode.set()
        assert first.result(timeout=10)["choices"][0]["token_ids"] == expected_base
        assert second.result(timeout=10)["choices"][0]["token_ids"] == expected_refill

    # Now verify unload_adapter waits for an active batch on that adapter instead of breaking it mid-decode.
    policy_req = make_req("policy", "France is", 6)
    monkeypatch.setattr(rollout, "_using_model", orig_using_model)
    expected_policy = rollout.chat(policy_req)["choices"][0]["token_ids"]
    between_steps.clear()
    resume_decode.clear()
    steps = 0
    monkeypatch.setattr(rollout, "_using_model", pause_after_step_two)
    with ThreadPoolExecutor(max_workers=3) as executor:
        active = executor.submit(rollout.chat, policy_req)
        try:
            assert between_steps.wait(timeout=5)
            unload = executor.submit(rollout.unload_adapter, "policy")
            while "policy" not in rollout._retiring:
                sleep(0.005)
            assert not unload.done()
            with pytest.raises(HTTPException) as rejected:
                rollout.chat(policy_req)
            assert rejected.value.status_code == 404
        finally:
            resume_decode.set()
        assert active.result(timeout=10)["choices"][0]["token_ids"] == expected_policy
        unload.result(timeout=5)
    assert "policy" not in rollout._adapters


def test_continuous_refill_stops_when_other_adapter_is_queued(checkpoint, tmp_path, monkeypatch):
    path, model = checkpoint
    adapter_path = tmp_path / "adapter"
    _save_adapter(model, adapter_path)
    rollout = load_server(
        ServerSettings(
            model=str(path),
            served_model_name="mini",
            dtype="float32",
            device="cpu",
            max_batch_size=3,
            batch_wait_ms=10,
        )
    )
    rollout.load_adapter(LoadAdapterRequest(lora_name="policy", lora_path=str(adapter_path)))

    admitted = Queue()
    decoding, release_decode = Event(), Event()
    prefill_order: list[tuple[int, int]] = []
    completion_order: list[str] = []

    class AdmissionSignal(Condition):
        def notify_all(self):
            super().notify_all()
            admitted.put(None)

    def trace_forward(_model, _args, kwargs):
        if kwargs["cache"] is None:
            prefill_order.append(tuple(kwargs["input_ids"].shape))
        if len(prefill_order) == 1 and kwargs["cache"] is not None and not decoding.is_set():
            decoding.set()
            assert release_decode.wait(timeout=10)

    def run_chat(tag, adapter, prompt, budget):
        req = ChatRequest(
            model=adapter,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=budget,
            temperature=0,
            ignore_eos=True,
            return_token_ids=True,
        )
        res = rollout.chat(req)["choices"][0]["token_ids"]
        completion_order.append(tag)
        return res

    monkeypatch.setattr(rollout, "_batch_ready", AdmissionSignal())
    rollout.base.register_forward_pre_hook(trace_forward, with_kwargs=True)
    with ThreadPoolExecutor(max_workers=4) as executor:
        first_mini = executor.submit(run_chat, "mini-1", "mini", "The capital", 5)
        try:
            assert decoding.wait(timeout=5)
            # Queue another 'mini' request BEFORE 'policy' so 'mini' is ahead in _pending, then queue 'policy'.
            second_mini = executor.submit(run_chat, "mini-2", "mini", "Paris", 2)
            while not rollout._pending.get("mini"):
                sleep(0.005)
            policy = executor.submit(run_chat, "policy", "policy", "France is", 2)
            while not rollout._pending.get("policy"):
                sleep(0.005)
        finally:
            release_decode.set()
        assert len(first_mini.result(timeout=10)) == 5
        assert len(policy.result(timeout=10)) == 2
        assert len(second_mini.result(timeout=10)) == 2

    # mini-1 must NOT refill mini-2 while policy is waiting, and policy must run BEFORE mini-2.
    assert completion_order == ["mini-1", "policy", "mini-2"]
    assert prefill_order == [(1, 2), (1, 2), (1, 1)]


@pytest.mark.parametrize("limit", [1, 2, 4])
def test_refill_prefill_failure_isolates_incoming_rows(checkpoint, monkeypatch, limit):
    path, _ = checkpoint
    settings = ServerSettings(
        model=str(path),
        served_model_name="mini",
        dtype="float32",
        device="cpu",
        max_batch_size=3,
        max_refill_per_step=limit,
        batch_wait_ms=10,
    )
    rollout = load_server(settings)
    single = RolloutServer(replace(settings, max_batch_size=1), rollout.base, rollout.tokenizer)

    def make_req(prompt, budget):
        return ChatRequest(
            model="mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=budget,
            temperature=0,
            ignore_eos=True,
            return_token_ids=True,
        )

    live_req = make_req("The capital of", 6)
    bad_req = make_req("France is", 4)
    good_req = make_req("Paris", 4)
    expected_live = single.chat(live_req)["choices"][0]["token_ids"]
    expected_good = single.chat(good_req)["choices"][0]["token_ids"]

    decoding, release_decode = Event(), Event()
    refill_prefill_shapes: list[tuple[int, int]] = []
    prefills = 0

    def hook(_model, _args, kwargs):
        nonlocal prefills
        if kwargs["cache"] is None:
            prefills += 1
            if prefills > 1:
                refill_prefill_shapes.append(tuple(kwargs["input_ids"].shape))
            if prefills == 2:
                raise RuntimeError("refill prefill OOM")
        elif prefills == 1 and not decoding.is_set():
            decoding.set()
            assert release_decode.wait(timeout=10)

    rollout.base.register_forward_pre_hook(hook, with_kwargs=True)
    with ThreadPoolExecutor(max_workers=4) as executor:
        live = executor.submit(rollout.chat, live_req)
        try:
            assert decoding.wait(timeout=5)
            # Queue two waiting rows while two slots are open.
            bad = executor.submit(rollout.chat, bad_req)
            while len(rollout._pending.get("mini", ())) < 1:
                sleep(0.005)
            good = executor.submit(rollout.chat, good_req)
            while len(rollout._pending.get("mini", ())) < 2:
                sleep(0.005)
        finally:
            release_decode.set()

        with pytest.raises(RuntimeError, match="refill prefill OOM"):
            bad.result(timeout=10)
        assert live.result(timeout=10)["choices"][0]["token_ids"] == expected_live
        if limit == 1:
            assert good.result(timeout=10)["choices"][0]["token_ids"] == expected_good
        else:
            with pytest.raises(RuntimeError, match="refill prefill OOM"):
                good.result(timeout=10)

    assert refill_prefill_shapes == ([(1, 2), (1, 1)] if limit == 1 else [(2, 2)])


def test_merge_rows_rejects_mismatched_none_state(checkpoint):
    _, model = checkpoint
    ids = torch.tensor([[2, 3]])
    mask = torch.ones_like(ids)
    with torch.no_grad():
        left = model(input_ids=ids, attention_mask=mask, use_cache=True, return_dict=True).cache
        right = model(input_ids=ids, attention_mask=mask, use_cache=True, return_dict=True).cache
    layer_idx = next(
        i for i, layer in enumerate(left.layers) if any(v is not None for v in layer.conv_states.values())
    )
    state_key = next(k for k, v in left.layers[layer_idx].conv_states.items() if v is not None)
    saved = left.layers[layer_idx].conv_states[state_key]
    left.layers[layer_idx].conv_states[state_key] = None
    with pytest.raises(ValueError, match="Mismatched cache state"):
        merge_rows(left, right, width=2)
    left.layers[layer_idx].conv_states[state_key] = saved
    right.layers[layer_idx].conv_states[state_key] = None
    with pytest.raises(ValueError, match="Mismatched cache state"):
        merge_rows(left, right, width=2)


def test_failed_cache_merge_keeps_live_rows(checkpoint, monkeypatch):
    _, model = checkpoint
    ids = torch.tensor([[2, 3]])
    with torch.no_grad():
        left = model(input_ids=ids, use_cache=True).cache
        right = model(input_ids=ids, use_cache=True).cache
    live_shapes = [layer.keys.shape for layer in left.layers]
    join_kv = inkling2_rollout_cache._join_kv

    def fail_later_layer(keys, added, width):
        if keys is left.layers[1].keys:
            raise torch.OutOfMemoryError("refill merge OOM")
        return join_kv(keys, added, width)

    monkeypatch.setattr(inkling2_rollout_cache, "_join_kv", fail_later_layer)
    with pytest.raises(torch.OutOfMemoryError, match="refill merge OOM"):
        merge_rows(left, right, width=2)
    assert [layer.keys.shape for layer in left.layers] == live_shapes


def test_chat_batches_coalesce_during_decode(checkpoint, tmp_path, monkeypatch):
    path, model = checkpoint
    adapter_path = tmp_path / "adapter"
    _save_adapter(model, adapter_path)
    rollout = load_server(
        ServerSettings(
            model=str(path),
            served_model_name="mini",
            dtype="float32",
            device="cpu",
            max_batch_size=3,
            batch_wait_ms=10,
        )
    )
    rollout.load_adapter(LoadAdapterRequest(lora_name="policy", lora_path=str(adapter_path)))

    admitted = Queue()
    decoding, release_decode = Event(), Event()
    batches = []

    class AdmissionSignal(Condition):
        def notify(self, n=1):
            super().notify(n)
            admitted.put(None)

    def generate(_name, rows, refill, telemetry):
        prompts = [row.prompt for row in rows]
        batches.append(prompts)
        if len(batches) == 1:
            decoding.set()
            assert release_decode.wait(timeout=5)
        for row in rows:
            row.result.set_result(Generation(row.prompt, "length", [-1.0] * len(row.prompt), []))

    def submit(adapter, prompt):
        result = Future()
        request = ChatRequest(model=adapter, messages=[{"role": "user", "content": prompt}], return_token_ids=True)

        def chat():
            try:
                result.set_result(rollout.chat(request)["choices"][0]["token_ids"])
            except Exception as exc:
                result.set_exception(exc)

        Thread(target=chat, daemon=True).start()
        return result

    monkeypatch.setattr(rollout, "_batch_ready", AdmissionSignal())
    monkeypatch.setattr(rollout, "_generate", generate)
    initial = submit("mini", "The")
    arrivals = [
        ("policy", "capital"),
        ("missing", "of"),
        ("mini", "France"),
        ("missing", "is"),
        ("policy", "Paris"),
        ("policy", "The capital"),
    ]
    try:
        assert decoding.wait(timeout=5)
        admitted.get(timeout=5)
        requests = []
        for adapter, prompt in arrivals:
            requests.append(submit(adapter, prompt))
            # Give each admitted request more than a full admission window before the next arrives.
            admitted.get(timeout=5)
            sleep(0.03)
    finally:
        release_decode.set()

    assert initial.result(timeout=5) == [2]
    for (adapter, prompt), request in zip(arrivals, requests, strict=True):
        if adapter == "missing":
            with pytest.raises(HTTPException, match="Unknown model 'missing'") as error:
                request.result(timeout=5)
            assert error.value.status_code == 404
        else:
            assert request.result(timeout=5) == rollout.tokenize(prompt)

    assert batches == [[[2]], [[3], [7], [2, 3]], [[5]]]
    assert submit("mini", "is").result(timeout=5) == [6]


def test_inkling_loop_rollout_and_adapter_parity(rollout, tmp_path):
    client, model = rollout
    assert client.get("/health").json() == {"status": "ok"}
    base_card = {"id": "mini", "object": "model", "parent": None, "max_model_len": 32768}
    assert client.get("/v1/models").json() == {"object": "list", "data": [base_card]}
    info = client.get("/server_info").json()
    assert info["backend"] == "transformers"
    assert info["model_type"] == "inkling2_loop"
    assert info["runtime_lora_updating"] is True
    assert info["instance_id"] == client.get("/server_info").json()["instance_id"]

    prompt = "The capital of France is"
    tokens = client.post("/tokenize", json={"prompt": prompt}).json()["tokens"]
    assert client.post("/detokenize", json={"model": "mini", "tokens": tokens}).json() == {"prompt": prompt}
    base = _echoed_logs(_score(client, "mini", tokens), tokens)
    assert base == pytest.approx(_direct(model, tokens), abs=1e-4, rel=0)

    body = {
        "model": "mini",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 3,
        "seed": 3,
        "logprobs": True,
        "top_logprobs": 2,
        "return_token_ids": True,
    }
    chat = client.post("/v1/chat/completions", json=body)
    assert chat.status_code == 200, chat.text
    chat = chat.json()
    assert chat["prompt_token_ids"] == tokens
    choice = chat["choices"][0]
    entries = choice["logprobs"]["content"]
    assert len(entries) == len(choice["token_ids"]) == chat["usage"]["completion_tokens"] == 3
    for entry, token in zip(entries, choice["token_ids"], strict=True):
        assert entry["token"] == f"token_id:{token}"
        assert math.isfinite(entry["logprob"])
    assert choice["finish_reason"] == "length"
    assert [entry["logprob"] for entry in entries] == pytest.approx(
        _direct(model, tokens + choice["token_ids"])[len(tokens) - 1 :], abs=1e-4, rel=0
    )

    adapter_path = tmp_path / "adapter"
    adapter = _save_adapter(model, adapter_path)
    load = {"lora_name": "policy", "lora_path": str(adapter_path)}
    response = client.post("/v1/load_lora_adapter", json=load)
    assert response.status_code == 200, response.text
    assert response.json() == {"status": "ok"}
    assert client.get("/v1/models").json()["data"] == [base_card, {**base_card, "id": "policy", "parent": "mini"}]
    adapted = _echoed_logs(_score(client, "policy", [tokens]), tokens)
    assert adapted == pytest.approx(_direct(adapter, tokens), abs=1e-4, rel=0)
    assert max(abs(a - b) for a, b in zip(base, adapted, strict=True)) > 1e-4
    assert _echoed_logs(_score(client, "mini", tokens), tokens) == base
    weights = adapter_path / "adapter_model.safetensors"
    state = load_file(weights)
    # This is the checkpoint layout used by Halo's directory sync, rather than PEFT's module layout.
    hub_state = {
        key.replace(".language_model.", ".llm.")
        .replace(".self_attn.q_proj.linear.", ".attn.wq_du.")
        .replace(".self_attn.o_proj.linear.", ".attn.wo_ud."): value
        for key, value in state.items()
    }
    bad_key = next(iter(hub_state)).replace(".layers.", ".bogus_layers.")
    save_file({**hub_state, bad_key: next(iter(hub_state.values())).clone()}, weights)
    rejected = client.post("/v1/load_lora_adapter", json={**load, "lora_name": "next-policy"})
    assert rejected.status_code == 400
    assert bad_key in rejected.json()["detail"]
    save_file(hub_state, weights)
    response = client.post("/v1/load_lora_adapter", json={**load, "lora_name": "next-policy"})
    assert response.status_code == 200, response.text
    assert client.post("/v1/unload_lora_adapter", json={"lora_name": "policy"}).json() == {"status": "ok"}
    assert _echoed_logs(_score(client, "next-policy", tokens), tokens) == adapted
    assert client.post("/v1/unload_lora_adapter", json={"lora_name": "next-policy"}).json() == {"status": "ok"}
    assert client.get("/v1/models").json()["data"] == [base_card]
    assert (
        client.post(
            "/v1/completions", json={"model": "policy", "prompt": tokens, "prompt_logprobs": 0, "max_tokens": 1}
        ).status_code
        == 404
    )
    assert _echoed_logs(_score(client, "mini", tokens), tokens) == base


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_batched_sampler_matches_rowwise_draws_and_scores(dtype):
    options = [
        {"seed": 17},
        {"seed": 17, "temperature": 0.73, "top_k": 32, "top_p": 0.9, "min_p": 0.02, "repetition_penalty": 1.2},
        {},
        {"seed": 19, "temperature": 0.4, "top_p": 0.8},
        {"temperature": 0, "repetition_penalty": 2.0},
    ]
    scores = torch.randn((4, len(options), 1009), generator=torch.Generator().manual_seed(3), dtype=dtype)
    states, oracle = [], []
    for i, option in enumerate(options):
        if i == 2:
            states.append(None)
            continue
        prompt = [3, 2, 17, i]
        top = [2, 3, None, 0, None][i]
        request = ChatRequest(messages=[{"role": "user", "content": "test"}], **option)
        history = torch.tensor([prompt]) if request.repetition_penalty != 1 else None
        states.append(
            _DecodeState(
                DecodeRow(prompt, request, top), 4, set(), RolloutSampler(request, top, scores.device), history
            )
        )
        generator = None if request.seed is None else torch.Generator().manual_seed(request.seed)
        ids = torch.tensor([prompt])
        tokens, logprobs, candidates = [], [], []
        for scores_i in scores[:, i : i + 1]:
            scaled = scores_i.float() / (request.temperature or 1.0)
            logits = scaled
            if request.repetition_penalty != 1:
                logits = RepetitionPenaltyLogitsProcessor(request.repetition_penalty)(ids, logits)
            if request.temperature:
                if request.top_k > 0:
                    logits = TopKLogitsWarper(request.top_k)(ids, logits)
                if request.min_p:
                    logits = MinPLogitsWarper(request.min_p)(ids, logits)
                if request.top_p < 1:
                    logits = TopPLogitsWarper(request.top_p)(ids, logits)
                token = torch.multinomial(logits.softmax(-1), 1, generator=generator)
            else:
                token = logits.argmax(-1, keepdim=True)
            ids = torch.cat((ids, token), dim=-1)
            tokens.append(token.item())
            if top is not None:
                logs = scaled.log_softmax(-1)[0]
                logprobs.append(logs[token.item()].item())
                if top:
                    values, indices = logs.topk(top)
                    candidates.append(dict(zip(indices.tolist(), values.tolist(), strict=True)))
        oracle.append(Generation(tokens, "length", logprobs, candidates))

    for scores_at_t in scores:
        tokens = RolloutSampler.sample(scores_at_t, states, torch.tensor([[0]]))
        for state, token in zip(states, tokens, strict=True):
            if state is None:
                assert token.item() == 0
                continue
            if state.history is not None:
                state.history = torch.cat((state.history, token[None]), dim=-1)
            state.generated.append(token.item())

    assert [state.sampler.finish(state.generated, "length") for state in states if state is not None] == oracle


@pytest.mark.parametrize(("dtype", "tolerance"), [("float32", 1e-4), ("bfloat16", 1e-2)])
def test_small_inkling_decodes_use_batched_mm(checkpoint, monkeypatch, dtype, tolerance):
    path, _ = checkpoint
    original = transformers_rollout_server.load_server
    servers = []

    def load(settings):
        server = original(settings)
        servers.append(server)
        return server

    monkeypatch.setattr(
        "sys.argv",
        [
            "rollout",
            "--model",
            str(path),
            "--device",
            "cpu",
            "--dtype",
            dtype,
            "--experts-implementation",
            "batched_mm",
        ],
    )
    monkeypatch.setattr(transformers_rollout_server, "load_server", load)
    monkeypatch.setattr(uvicorn, "run", lambda *_a, **_kw: None)
    transformers_rollout_server.main()
    (server,) = servers
    config = server.base.config.get_text_config(decoder=True)
    prefill_impl = config._experts_implementation
    forwards = []

    def record(_model, _args, _kwargs):
        forwards.append(config._experts_implementation)

    server.base.register_forward_pre_hook(record, with_kwargs=True)
    body = {"prompt": [2, 3, 4], "temperature": 0, "max_tokens": 3, "ignore_eos": True, "logprobs": 1}
    with TestClient(build_app(server)) as client:
        result = client.post("/v1/completions", json=body)
        assert result.status_code == 200, result.text
    assert prefill_impl != "batched_mm"
    assert forwards == [prefill_impl, "batched_mm", "batched_mm"]
    assert config._experts_implementation == prefill_impl
    baseline = original(replace(server.settings, experts_implementation="auto"))
    with TestClient(build_app(baseline)) as client:
        expected = client.post("/v1/completions", json=body).json()["choices"][0]
    actual = result.json()["choices"][0]
    assert actual["token_ids"] == expected["token_ids"]
    assert actual["logprobs"]["token_logprobs"] == pytest.approx(expected["logprobs"]["token_logprobs"], abs=tolerance)

    forwards.clear()
    request = ChatRequest(messages=[{"role": "user", "content": "test"}], max_tokens=2, temperature=0, ignore_eos=True)
    rows = [DecodeRow([2, 3, 4], request, None) for _ in range(17)]
    server._generate(server.served_name, rows)
    assert forwards == [prefill_impl, prefill_impl]
    assert all(len(row.result.result().ids) == 2 for row in rows)


def test_sleep_drains_decode_and_preserves_adapter_after_wake(checkpoint, tmp_path, monkeypatch):
    path, model = checkpoint
    adapter = tmp_path / "policy"
    adapter.mkdir()
    _save_adapter(model, adapter)
    server = load_server(ServerSettings(model=str(path), dtype="float32", device="cpu"))
    decoding, release = Event(), Event()
    body = {
        "model": "policy",
        "messages": [{"role": "user", "content": "The capital of France is"}],
        "seed": 17,
        "max_tokens": 3,
        "ignore_eos": True,
        "return_token_ids": True,
    }

    def hold_decode(_model, _args, kwargs):
        if kwargs["cache"] is not None and not decoding.is_set():
            decoding.set()
            assert release.wait(timeout=10)

    with TestClient(build_app(server)) as client:
        assert client.post("/v1/load_lora_adapter", json={"lora_name": "policy", "lora_path": str(adapter)}).is_success
        expected = client.post("/v1/chat/completions", json=body).json()["choices"]
        hook = server.base.register_forward_pre_hook(hold_decode, with_kwargs=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            active = pool.submit(client.post, "/v1/chat/completions", json=body)
            try:
                assert decoding.wait(timeout=5)
                sleeping = pool.submit(client.post, "/sleep", json={"level": 1})
                with server._batch_ready:
                    assert server._batch_ready.wait_for(lambda: server._power_state == "paused", timeout=5)
                assert not sleeping.done()
                assert client.post("/v1/chat/completions", json=body).status_code == 503
            finally:
                release.set()
            assert active.result(timeout=10).json()["choices"] == expected
            assert sleeping.result(timeout=10).is_success
        hook.remove()

        assert client.post("/sleep", json={"level": 2}).status_code == 422
        assert client.post("/sleep").is_success
        assert client.post("/v1/chat/completions", json=body).status_code == 503
        assert client.post("/v1/completions", json={"prompt": [2], "prompt_logprobs": 0}).status_code == 503

        def fail_move(device):
            raise torch.OutOfMemoryError("offload did not fit" if device == "cpu" else "wake did not fit")

        with monkeypatch.context() as fault:
            fault.setattr(server._peft, "to", fail_move)
            with pytest.raises(torch.OutOfMemoryError, match="wake did not fit"):
                client.post("/wake")
            assert client.post("/v1/chat/completions", json=body).status_code == 503
            with pytest.raises(torch.OutOfMemoryError, match="offload did not fit"):
                client.post("/sleep")
        assert client.post("/sleep").is_success
        assert client.post("/wake").is_success
        assert client.post("/wake").is_success
        assert client.post("/v1/chat/completions", json=body).json()["choices"] == expected


def test_sampler_preflight_and_online_completion(rollout):
    client, _ = rollout
    prompt = "The capital of France is"

    def top_for(route, body, **sampling):
        response = client.post(route, json={"model": "mini", "max_tokens": 1, "seed": 0, **body, **sampling})
        assert response.status_code == 200, response.text
        logprobs = response.json()["choices"][0]["logprobs"]
        if route == "/v1/completions":
            return sorted(logprobs["top_logprobs"][0].values(), reverse=True)
        return [entry["logprob"] for entry in logprobs["content"][0]["top_logprobs"]]

    for route, body in (
        ("/v1/completions", {"prompt": prompt, "logprobs": 2}),
        (
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": prompt}], "logprobs": True, "top_logprobs": 2},
        ),
    ):
        base, hot, nucleus = (
            top_for(route, body, temperature=1),
            top_for(route, body, temperature=2),
            top_for(route, body, temperature=1, top_p=0.5),
        )
        gap = base[0] - base[1]
        assert gap > 0
        assert hot[0] - hot[1] == pytest.approx(gap / 2, abs=1e-6)
        assert nucleus == base

    result = client.post(
        "/v1/completions",
        json={"prompt": [prompt, "Paris"], "max_tokens": 1, "logprobs": 1, "temperature": 0, "n": 2},
    )
    assert result.status_code == 200, result.text
    result = result.json()
    assert result["usage"] == {"prompt_tokens": 6, "completion_tokens": 4, "total_tokens": 10}
    choices = result["choices"]
    assert [choice["index"] for choice in choices] == [0, 1, 2, 3]
    for choice in choices:
        (token,) = choice["token_ids"]
        assert choice["logprobs"]["tokens"] == [f"token_id:{token}"]
        assert math.isfinite(choice["logprobs"]["token_logprobs"][0])
    stopped = client.post(
        "/v1/completions",
        json={"prompt": prompt, "max_tokens": 4, "temperature": 0, "stop_token_ids": choices[0]["token_ids"]},
    ).json()["choices"][0]
    assert stopped["token_ids"] == choices[0]["token_ids"]
    assert stopped["finish_reason"] == "stop"


@pytest.mark.parametrize(
    ("blocks", "reasoning", "content", "names"),
    [
        (
            [
                "<|content_thinking|>Need the first chapter",
                "<|content_text|>I'll read it.",
                'read_file<|content_invoke_tool_json|>{"name":"read_file","args":{"path":"ch1.md"}}',
            ],
            "Need the first chapter",
            "I'll read it.",
            ["read_file"],
        ),
        (
            [
                'read_file<|content_invoke_tool_json|>{"name":"read_file","args":{"path":"ch1.md"}}',
                'list_files<|content_invoke_tool_json|>{"name":"list_files","args":{}}',
            ],
            "",
            "",
            ["read_file", "list_files"],
        ),
        (["<|content_thinking|>Not done"], "Not done", "", []),
        (
            ["<|content_text|>Opening it.", 'read_file<|content_invoke_tool_json|>{"name":"read_file","args":{'],
            "",
            "Opening it.",
            [],
        ),
    ],
)
def test_parse_inkling_message(blocks, reasoning, content, names):
    raw = "<|end_message|>".join(f"<|message_model|>{block}" for block in blocks)
    if not raw.endswith("{"):
        raw += "<|end_message|><|content_model_end_sampling|>"
    message = parse_inkling_message(raw)
    assert message["reasoning_content"] == reasoning
    assert message["content"] == content
    assert [call["function"]["name"] for call in message["tool_calls"]] == names
    for index, call in enumerate(message["tool_calls"]):
        assert call["id"] == f"call_{index}"
        assert call["type"] == "function"
        assert json.loads(call["function"]["arguments"]) == ({"path": "ch1.md"} if index == 0 else {})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
