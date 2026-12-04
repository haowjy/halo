"""Environmental GRPO's adapter and token wire against a local Transformers rollout server."""

import json
import logging
import socket
from threading import Thread

import pytest
import requests
import torch
import uvicorn
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.environments.rollout_config import TRANSFORMERS_BACKEND, RolloutConfig
from halo.environments.rollouts.engine_wire import build_payload, turn_from_chat_completion
from halo.models.moe.family_specs import INKLING2_LOOP
from halo.trainers.grpo.rollout.adapter_sync import (
    build_engine_adapter,
    reject_unadaptable_config,
    resolve_adapter_serving,
    serves_launch_base,
)
from halo.trainers.grpo.rollout.engine_preflight import (
    AdapterRequirements,
    ServerRequirements,
    verify_adapter_servers,
    verify_engine_prompt_logprobs,
    verify_sampler_logprob_reference,
    verify_server_flags,
    verify_turn_deadline,
)
from halo.trainers.grpo.rollout.weight_push import pushes_base, reject_unsyncable_config
from halo.weight_sync.adapter_directory import publish_adapter_directory
from halo.weight_sync.adapter_servers import AdapterServers
from halo.weight_sync.clients.base import ServedBase
from halo.weight_sync.clients.transformers import TransformersWeightSyncClient
from halo.weight_sync.registry import resolve_weight_sync_client
from scripts.inference.transformers_rollout_server import ServerSettings, build_app, load_server
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model

_TOOL_CALL = '<|message_model|>read<|content_invoke_tool_json|>{"name":"read","args":{"chapter":1}}'
_TOOLS = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]


def test_transformers_only_takes_directory_adapters(tmp_path):
    assert resolve_weight_sync_client(TRANSFORMERS_BACKEND) is TransformersWeightSyncClient
    assert INKLING2_LOOP.adapter_sync_backends == (TRANSFORMERS_BACKEND,)
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["inkling2_loop"])
    cfg = AsyncRolloutConfig(rollout_backend=TRANSFORMERS_BACKEND, rollout_adapter_sync=True, model_name="mini")

    with pytest.raises(ValueError, match="set rollout_adapter_dir"):
        reject_unadaptable_config(cfg, model.config)
    cfg.rollout_adapter_dir = str(tmp_path)
    reject_unadaptable_config(cfg, model.config)
    reject_unsyncable_config(model.config, cfg.rollout_backend, adapter_sync=True)
    assert not pushes_base(model, adapter_sync=True)

    with pytest.raises(ValueError, match="requires rollout_adapter_sync: true"):
        AsyncRolloutConfig(rollout_backend=TRANSFORMERS_BACKEND)
    with pytest.raises(ValueError, match="only vLLM enforces thinking_token_budget"):
        AsyncRolloutConfig(
            rollout_backend=TRANSFORMERS_BACKEND, rollout_adapter_sync=True, rollout_max_thinking_tokens=16
        )


@pytest.fixture
def live_rollout(tmp_path):
    vocab = {
        word: i
        for i, word in enumerate(("<pad>", "<unk>", "ping", "The", "capital", "of", "France", "is", _TOOL_CALL))
    }
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>")
    tokenizer.chat_template = "{% for message in messages %}{{ message.content }} {% endfor %}"
    torch.manual_seed(13)
    # The counting probe needs a competent predictor; a small vocabulary puts even random logits under its NLL bound.
    trainer = tiny_family_model(
        TINY_MOE_VLM_FAMILIES["inkling2_loop"],
        overrides={
            "vocab_size": len(vocab),
            "eos_token_id": tokenizer.unk_token_id,
            "pad_token_id": tokenizer.pad_token_id,
        },
    ).eval()
    checkpoint = tmp_path / "model"
    trainer.save_pretrained(checkpoint)
    tokenizer.save_pretrained(checkpoint)
    rollout = load_server(
        ServerSettings(model=str(checkpoint), served_model_name="mini", dtype="float32", device="cpu")
    )
    app = build_app(rollout)
    server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="warning"))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            yield url, checkpoint, tokenizer, trainer, rollout
        finally:
            server.should_exit = True
            thread.join(timeout=10)
            assert not thread.is_alive()


def test_transformers_preflight_and_lora_round_trip(live_rollout, tmp_path, caplog):
    url, checkpoint, tokenizer, trainer, rollout = live_rollout
    client = TransformersWeightSyncClient(url, connection_timeout=5)
    servers = AdapterServers([url], client_cls=type(client), connection_timeout=5)
    startup = {"backend": TRANSFORMERS_BACKEND, "connection_timeout": 5}
    try:
        # The preflights warn and skip some unread probes; none may be skipped by this fixture.
        with caplog.at_level(logging.INFO, logger="halo.trainers.grpo.rollout.engine_preflight"):
            verify_server_flags(
                [url],
                ServerRequirements(
                    is_moe=True,
                    sends_tools=True,
                    reasoning_consumers=("reasoning_price",),
                    sampled_token_ids=True,
                    pushes_base=False,
                    model_types=INKLING2_LOOP.model_types,
                ),
                **startup,
            )
            verify_adapter_servers([url], AdapterRequirements(2, ("q_proj.linear", "o_proj.linear"), 2), **startup)
            verify_sampler_logprob_reference(
                [url],
                temperature=0.7,
                top_p=0.9,
                top_k=-1,
                min_p=0.0,
                repetition_penalty=1.0,
                sequence_ratio_active=True,
                **startup,
            )
            verify_engine_prompt_logprobs([url], tokenizer, **startup)

            def force_eos(_module, _inputs, logits):
                logits[..., tokenizer.unk_token_id] = logits.amax(dim=-1) + 1
                return logits

            handle = rollout.base.get_output_embeddings().register_forward_hook(force_eos)
            try:
                body = {"prompt": "ping", "max_tokens": 4, "temperature": 0}
                for sampling in ({}, {"ignore_eos": True, "stop_token_ids": [tokenizer.unk_token_id]}):
                    stopped = client.request(
                        "POST", "/v1/completions", retry=False, timeout=5, json={**body, **sampling}
                    ).json()
                    assert stopped["choices"][0]["token_ids"] == [tokenizer.unk_token_id]
                    assert stopped["choices"][0]["finish_reason"] == "stop"
                verify_turn_deadline([url], max_tokens=4, request_timeout=60, **startup)
            finally:
                handle.remove()
        assert not [record.message for record in caplog.records if record.levelno >= logging.WARNING]
        assert "tokens/s on one idle sequence" in caplog.text
        assert "prompt log-probs follow from the tokens" in caplog.text
        assert "serves adapters" in caplog.text
        assert "launch flags ServerFlags" in caplog.text
        assert serves_launch_base(servers.served_base(url), ServedBase("mini", str(checkpoint), None))

        with pytest.raises(ValueError, match="does not support full-weight NCCL push"):
            client.init_communicator()
        assert not client.has_transport

        tokens = tokenizer.encode("The capital of France is")
        prompt, completion = tokens[:2], tokens[2:]
        base_scores = client.score_completion_logprobs(prompt, completion)
        policy = get_peft_model(
            trainer, LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj.linear", "o_proj.linear"])
        ).eval()
        with torch.no_grad():
            for name, tensor in policy.named_parameters():
                if ".lora_" in name:
                    # Exact wire-dtype entries and scaling isolate serving parity from adapter quantization error.
                    tensor.copy_(torch.randint(-4, 5, tensor.shape) / 8)
        state, config = build_engine_adapter(
            policy, resolve_adapter_serving(policy), get_peft_model_state_dict(policy), {}
        )
        assert any(".llm.layers." in key and ".attn.wq_du.lora_A." in key for key in state)
        adapter = "halo-adapter-1"
        path = publish_adapter_directory(tmp_path / "adapters", adapter, state, config)
        servers.load(adapter, config, path)
        assert servers.loaded() == [[adapter]]
        client.adapter_source = lambda: client.adapter_request_model("mini", adapter)
        ids = torch.tensor([tokens])
        with torch.inference_mode():
            logits = policy(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0]
            expected = logits[len(prompt) - 1 : -1].log_softmax(-1).gather(-1, ids[0, len(prompt) :, None])
        assert client.score_completion_logprobs(prompt, completion) == pytest.approx(
            expected.flatten().tolist(), abs=1e-4, rel=0
        )
        assert max(abs(a - b) for a, b in zip(base_scores, expected.flatten().tolist(), strict=True)) > 1e-4

        servers.unload([adapter])
        assert servers.loaded() == [[]]
        with pytest.raises(requests.HTTPError, match="404") as caught:
            client.score_completion_logprobs(prompt, completion)
        assert client.is_adapter_missing(str(caught.value), adapter)
        client.adapter_source = None
        assert client.score_completion_logprobs(prompt, completion) == base_scores

        # Force only the choice of token; the live server still generates, decodes and parses the call.
        tool_id = tokenizer.convert_tokens_to_ids(_TOOL_CALL)

        def force_tool_token(_module, _inputs, logits):
            logits[..., tool_id] = logits.amax(dim=-1) + 1
            return logits

        messages = [{"role": "user", "content": "ping"}]
        config = RolloutConfig(
            backend=TRANSFORMERS_BACKEND,
            model_name="mini",
            max_tokens=2,
            temperature=0.0,
            stop_token_ids=[tool_id],
            capture_token_ids=True,
        )
        payload = build_payload(messages, config, tools=_TOOLS)
        assert payload["return_token_ids"] is True
        assert "return_meta_info" not in payload
        handle = rollout.base.get_output_embeddings().register_forward_hook(force_tool_token)
        try:
            reply = client.request("POST", "/v1/chat/completions", retry=False, timeout=5, json=payload).json()
        finally:
            handle.remove()
        turn = turn_from_chat_completion(reply, config)
        assert turn.token_ids == [tool_id]
        assert turn.prompt_token_ids == tokenizer.encode("ping")
        assert turn.token_logprobs == [reply["choices"][0]["logprobs"]["content"][0]["logprob"]]
        assert turn.finish_reason == "tool_calls"
        function = turn.tool_calls[0]["function"]
        assert function["name"] == "read"
        assert json.loads(function["arguments"]) == {"chapter": 1}
    finally:
        servers.close()
        client.close_http_session()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
