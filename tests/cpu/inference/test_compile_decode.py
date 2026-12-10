"""Bucketed Inkling decode parity and graph lifetime checks on CPU."""

import threading
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear

from scripts.inference.inkling2_decode_graph import ACTIVE_ADAPTER, BucketedDecode, DecodeAdapter
from scripts.inference.probe_compile_decode import build_probe_model
from scripts.inference.transformers_rollout_server import (
    DecodeRow,
    LoadAdapterRequest,
    RolloutServer,
    SamplingRequest,
    ServerSettings,
)


@pytest.fixture
def model():
    torch.manual_seed(7)
    return build_probe_model(torch.device("cpu"), torch.float32)


@torch.no_grad()
def test_padding_preserves_logits_and_logprobs(model):
    def prefill(ids, mask, positions):
        return model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=True).cache

    example = prefill(torch.ones((1, 1), dtype=torch.long), torch.ones((1, 1), dtype=torch.long), None)
    capacity = 24
    decoder = BucketedDecode(model, example, (4, 16), capacity, experts_for_bucket=lambda _: "batched_mm")
    for active in (3, 10):
        ids = torch.randint(1, 64, (active, capacity))
        pads = torch.arange(active) % 4
        columns = torch.arange(capacity)
        mask = columns >= pads[:, None]
        positions = (columns - pads[:, None]).masked_fill(~mask, 1)
        first = 15
        cache = prefill(ids[:, :first], mask[:, :first], positions[:, :first])
        decoder.cache.load_rows(cache, 0, first, first)
        for step in range(first, capacity):
            inputs = ids[:, step : step + 1]
            position_ids = positions[:, step : step + 1]
            eager = model(
                input_ids=inputs,
                attention_mask=mask[:, : step + 1],
                position_ids=position_ids,
                cache=cache,
                use_cache=True,
            ).logits
            captured = decoder(inputs, position_ids, pads, step)
            assert captured.shape == eager.shape
            torch.testing.assert_close(captured, eager, atol=2e-5, rtol=0)
            torch.testing.assert_close(captured.log_softmax(-1), eager.log_softmax(-1), atol=2e-5, rtol=0)
            torch.testing.assert_close(captured.argmax(-1), eager.argmax(-1), atol=0, rtol=0)


def test_compaction_eviction_refill_and_wake(model):
    settings = ServerSettings(
        model="mini", max_batch_size=4, max_model_len=32, compile_decode=True, compile_decode_buckets=(1, 4)
    )
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=None)
    server = RolloutServer(settings, model, tokenizer)
    eager = RolloutServer(replace(settings, compile_decode=False), model, tokenizer)
    server.warm_decode()
    assert server._decoder is not None

    def run(rollout):
        request = SamplingRequest(temperature=0, ignore_eos=True, logprobs=2)
        initial = [
            DecodeRow([4] * 18, request.model_copy(update={"max_tokens": 3}), 2),
            DecodeRow([6] * 8, request.model_copy(update={"max_tokens": 9}), 2),
            DecodeRow([7] * 13, request.model_copy(update={"max_tokens": 5}), 2),
        ]
        extra = [
            DecodeRow([8] * 20, request.model_copy(update={"max_tokens": 6}), 2),
            DecodeRow([9] * 4, request.model_copy(update={"max_tokens": 3}), 2),
        ]
        # Force several decode steps before the first refill so the existing static cache must shift.
        pending = iter(([], [], extra[:1], extra[1:]))
        rollout._generate("mini", initial, lambda _: next(pending, []))
        return [row.result.result() for row in initial + extra]

    expected = run(eager)

    def assert_parity():
        for actual, reference in zip(run(server), expected, strict=True):
            assert actual.ids == reference.ids and actual.finish_reason == reference.finish_reason
            torch.testing.assert_close(
                torch.tensor(actual.logprobs), torch.tensor(reference.logprobs), atol=2e-5, rtol=0
            )

    first_decoder = server._decoder
    assert_parity()
    server.sleep()
    assert server._decoder is None
    server.wake()
    assert server._decoder is not None and server._decoder is not first_decoder
    assert_parity()


@torch.no_grad()
def test_in_place_lora_switch_does_not_recompile(model):
    config = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj.linear"], inference_mode=True)
    peft = get_peft_model(model, config, adapter_name=ACTIVE_ADAPTER)
    peft.add_adapter("v1", config)
    peft.add_adapter("v2", config)
    peft.eval()
    adapter = DecodeAdapter(model)
    for layer in model.modules():
        if isinstance(layer, Linear):
            layer.lora_B["v1"].weight.normal_(std=0.1)
            layer.lora_B["v2"].weight.normal_(std=0.1)

    prompt = torch.tensor([[3, 5, 8, 13]])
    token = torch.tensor([[21]])
    position = torch.tensor([[4]])
    pads = torch.zeros(1, dtype=torch.long)

    def prefill():
        return model(input_ids=prompt, use_cache=True).cache

    def reference():
        return model(input_ids=token, position_ids=position, cache=prefill(), use_cache=True).logits

    with peft.disable_adapter():
        base = reference()
    expected = {None: base}
    for name in ("v1", "v2"):
        peft.set_adapter(name, inference_mode=True)
        expected[name] = reference()

    traces = []

    def backend(graph, _):
        traces.append(graph)
        return graph.forward

    peft.set_adapter(ACTIVE_ADAPTER, inference_mode=True)
    decoder = BucketedDecode(
        model, prefill(), (1,), 12, experts_for_bucket=lambda _: "batched_mm", cpu_backend=backend
    )
    assert len(traces) == 1
    outputs = []
    for name in (None, "v1", "v2", None):
        adapter.refresh(name)
        decoder.cache.load_rows(prefill(), 0, 4, 4)
        outputs.append(decoder(token, position, pads, 4))
        torch.testing.assert_close(outputs[-1], expected[name], atol=2e-5, rtol=0)
    assert len(traces) == 1
    assert not torch.allclose(outputs[0], outputs[1])
    assert not torch.allclose(outputs[1], outputs[2])
    assert torch.equal(outputs[0], outputs[3])


def test_adapter_load_does_not_wait_for_running_batch(model, tmp_path):
    for name in ("a1", "a2"):
        adapter = get_peft_model(deepcopy(model), LoraConfig(r=2, lora_alpha=3, target_modules=["q_proj.linear"]))
        adapter.save_pretrained(tmp_path / name)
    settings = ServerSettings(model="mini", max_batch_size=4, max_model_len=32, compile_decode=True)
    server = RolloutServer(settings, model, SimpleNamespace(pad_token_id=0, eos_token_id=None))
    server.load_adapter(LoadAdapterRequest(lora_name="a1", lora_path=str(tmp_path / "a1")))
    loaded = threading.Event()

    def load_next():
        server.load_adapter(LoadAdapterRequest(lora_name="a2", lora_path=str(tmp_path / "a2")))
        loaded.set()

    # A decode batch holds this lock until its last row finishes, which can outlast the trainer's sync timeout.
    with server._decode_lock:
        thread = threading.Thread(target=load_next, daemon=True)
        thread.start()
        assert loaded.wait(30)
    server.unload_adapter("a1")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
