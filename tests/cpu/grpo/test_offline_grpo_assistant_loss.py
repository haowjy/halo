#!/usr/bin/env python
"""Only assistant tokens contribute to offline policy gradient, live PEFT KL and sign metrics."""

from pathlib import Path

import pytest
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.grpo.offline.group_rows import render_offline_grpo_row
from halo.trainers.grpo.offline.offline_rules import reject_parallel_assistant_only_loss
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.models import TINY_QWEN3_CONFIG

_TEMPLATE = Path(__file__).resolve().parents[3] / "jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja"
_MARKER = "<|im_start|>assistant\n"


def _tokenizer():
    words = (
        "[PAD]",
        "[UNK]",
        "<|im_start|>",
        "<|im_end|>",
        "user",
        "assistant",
        "prompt",
        "call",
        "result",
        "follow",
        "yes",
        "no",
        "maybe",
        "<tool_response>",
        "</tool_response>",
    )
    backend = Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token="<|im_end|>",
        extra_special_tokens=["<|im_start|>"],
        chat_template=_TEMPLATE.read_text(),
    )


@pytest.mark.parametrize("chunked,loss_type", [(False, "grpo"), (True, "dapo")])
def test_assistant_turns_only_with_live_peft_kl(tmp_path, chunked, loss_type):
    tokenizer = _tokenizer()
    row = render_offline_grpo_row(
        {
            "prompt": [{"role": "user", "content": "prompt"}],
            "completions": [
                [
                    {"role": "assistant", "content": "call"},
                    {"role": "tool", "content": "result"},
                    {"role": "user", "content": "follow"},
                    {"role": "assistant", "content": answer},
                ]
                for answer in ("yes", "no maybe")
            ],
            "rewards": [1.0, 0.0],
        },
        tokenizer,
        None,
        None,
    )
    args = OfflineGRPOConfig(
        output_dir=str(tmp_path),
        use_cpu=True,
        bf16=False,
        use_liger_kernel=False,
        report_to="none",
        dataset_num_proc=1,
        remove_unused_columns=False,
        assistant_only_loss=True,
        assistant_message_template=_MARKER,
        use_chunked_grpo_logprobs=chunked,
        loss_type=loss_type,
        policy_gradient_formulation="reinforce",
        min_log_prob=None,
        kl_beta=0.1,
    )
    torch.manual_seed(17)
    eos = tokenizer.eos_token_id
    model = Qwen3ForCausalLM(
        Qwen3Config(
            **(TINY_QWEN3_CONFIG | {"num_hidden_layers": 1, "vocab_size": len(tokenizer), "eos_token_id": eos})
        )
    )
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8, target_modules=["v_proj"]))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(0, 0.1)
    trainer = OfflineGRPOTrainer(
        model=model,
        args=args,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list([row]),
        parallelism_config=ParallelismConfig(),
    )
    batch = trainer.data_collator(list(trainer.train_dataset))
    prompt_ids, targets = batch["prompt_input_ids"], batch["completion_input_ids"]
    prompt_attention, completion_attention = batch["prompt_attention_mask"], batch["completion_attention_mask"]
    joined = torch.cat((prompt_ids, targets), dim=1)
    attention = torch.cat((prompt_attention, completion_attention), dim=1)

    expected = torch.zeros_like(targets, dtype=torch.bool)
    for index in range(targets.size(0)):
        tokens = tokenizer.convert_ids_to_tokens(targets[index].tolist())
        for word in ("result", "follow", "<tool_response>"):
            assert completion_attention[index, tokens.index(word)] == 1
        headers = [pos for pos, token in enumerate(tokens) if token == "assistant"]
        assert len(headers) == 2
        for head in headers:
            expected[index, head + 1 : tokens.index("<|im_end|>", head) + 1] = True

    assert torch.equal(batch["completion_loss_mask"], expected)
    torch.testing.assert_close(trainer._row_loss_token_counts(batch), expected.sum(dim=1).float())

    with torch.no_grad():
        logits = model(input_ids=joined, attention_mask=attention).logits[:, -targets.size(1) - 1 : -1]
        policy = logits.log_softmax(-1).gather(-1, targets[..., None]).squeeze(-1)
        with model.disable_adapter():
            logits = model(input_ids=joined, attention_mask=attention).logits[:, -targets.size(1) - 1 : -1]
            base = logits.log_softmax(-1).gather(-1, targets[..., None]).squeeze(-1)
    ratio = base - policy
    kl = ratio.expm1() - ratio
    assert kl[expected].max() > 1e-5
    per_token = -policy * batch["advantage"][:, None] + args.kl_beta * kl
    if loss_type == "dapo":
        oracle = per_token[expected].mean()
    else:
        oracle = torch.stack([p[m].mean() for p, m in zip(per_token, expected, strict=True)]).mean()
    loss = trainer.compute_loss(model, batch)
    torch.testing.assert_close(loss, oracle, atol=1e-5, rtol=1e-5)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in model.parameters())
    metrics = trainer._sign_metrics["train"].flush()
    assert metrics["positive/logps_mean"] == pytest.approx(policy[0, expected[0]].mean().item())
    assert metrics["negative/kl_mean"] == pytest.approx(kl[1, expected[1]].mean().item(), abs=1e-6)


@pytest.mark.parametrize("sizes", [{"cp_size": 2}, {"pp_size": 2}])
def test_assistant_only_loss_refuses_parallel_loss_adapters(sizes):
    parallelism = ParallelismConfig(world_size=4, gpus_per_node=2, **sizes)
    reject_parallel_assistant_only_loss(False, parallelism)
    with pytest.raises(ValueError, match="assistant_only_loss is not supported"):
        reject_parallel_assistant_only_loss(True, parallelism)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
