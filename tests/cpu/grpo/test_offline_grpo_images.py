"""Image tool replies stay visible to a Qwen composite while offline GRPO trains its language adapters."""

import json

import pytest
import torch
from peft import LoraConfig
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2VLImageProcessor,
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)

from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.data.sources.loading import load_dataset_from_source
from halo.data.vlm_render import apply_image_pixel_bounds
from halo.distributed.parallelism_config import ParallelismConfig
from halo.environments.episodes.content import build_image_part
from halo.trainers.grpo.offline.group_rows import render_offline_grpo_row, tokenize_offline_splits
from halo.trainers.grpo.offline.image_rows import has_offline_images_across_ranks
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.models import TINY_QWEN35_CONFIG
from tests.common.repo import REPO_ROOT

_TEMPLATE = REPO_ROOT / "jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja"
_MARKER = "<|im_start|>assistant\n"


def _processor():
    words = (
        "[PAD]",
        "[UNK]",
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
        "<|video_pad|>",
        "<tool_response>",
        "</tool_response>",
        "user",
        "assistant",
        "prompt",
        "call",
        "result",
        "yes",
        "no",
    )
    backend = Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token="<|im_end|>",
        extra_special_tokens=list(words[2:10]),
        chat_template=_TEMPLATE.read_text(),
    )
    return Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(patch_size=4, temporal_patch_size=2, merge_size=2, do_resize=False),
        tokenizer=tokenizer,
        video_processor=Qwen3VLVideoProcessor(),
        chat_template=tokenizer.chat_template,
    )


def _config(tmp_path, **overrides):
    return OfflineGRPOConfig(
        **(
            {
                "output_dir": str(tmp_path),
                "use_cpu": True,
                "bf16": False,
                "use_liger_kernel": False,
                "report_to": "none",
                "dataset_num_proc": 1,
                "remove_unused_columns": False,
                "per_device_train_batch_size": 1,
                "per_device_eval_batch_size": 1,
                "assistant_only_loss": True,
                "assistant_message_template": _MARKER,
                "use_chunked_grpo_logprobs": True,
                "kl_beta": 0.01,
            }
            | overrides
        )
    )


def _model(processor):
    tokenizer = processor.tokenizer
    return Qwen3_5ForConditionalGeneration(
        Qwen3_5Config(
            text_config=TINY_QWEN35_CONFIG
            | {
                "vocab_size": len(tokenizer),
                "num_hidden_layers": 1,
                "layer_types": ["full_attention"],
                "eos_token_id": tokenizer.eos_token_id,
            },
            vision_config={
                "depth": 1,
                "hidden_size": 16,
                "intermediate_size": 16,
                "num_heads": 2,
                "patch_size": 4,
                "num_position_embeddings": 16,
                "out_hidden_size": TINY_QWEN35_CONFIG["hidden_size"],
            },
            image_token_id=processor.image_token_id,
            vision_start_token_id=processor.vision_start_token_id,
            vision_end_token_id=processor.vision_end_token_id,
        )
    )


def test_mixed_jsonl_trains_vision_conditioned_language_lora(tmp_path):
    path = tmp_path / "observation.png"
    Image.new("RGB", (16, 16), color=(120, 150, 17)).save(path)
    source = tmp_path / "rollouts.jsonl"
    rows = [
        {
            "prompt": [{"role": "user", "content": "prompt"}],
            "completions": [
                [
                    {"role": "assistant", "content": "call"},
                    {"role": "tool", "content": observation},
                    {"role": "assistant", "content": answer},
                ]
                for answer in ("yes", "no")
            ],
            "rewards": [1, 0],
        }
        for observation in ("result", [{"type": "text", "text": "result"}, build_image_part(path)])
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    splits = load_dataset_from_source(str(source))
    assert has_offline_images_across_ranks(splits)
    assert not has_offline_images_across_ranks({"train": splits["train"].select([0])})
    processor = _processor()
    torch.manual_seed(7)
    trainer = OfflineGRPOTrainer(
        model=_model(processor),
        args=_config(tmp_path),
        processing_class=processor.tokenizer,
        image_processor=processor,
        train_dataset=splits["train"],
        peft_config=LoraConfig(task_type="CAUSAL_LM", r=2, target_modules=["v_proj"]),
        parallelism_config=ParallelismConfig(),
    )

    text, image = trainer.train_dataset[0], trainer.train_dataset[2]
    rendered_text = render_offline_grpo_row(rows[0].copy(), processor.tokenizer, None, None)
    assert text["image_inputs"] is None
    assert processor.tokenizer(rendered_text["prompt"], add_special_tokens=False).input_ids == text["prompt_input_ids"]

    batch = trainer.data_collator([image])
    (ids,), (attention,), (loss_mask,) = (
        batch["completion_input_ids"],
        batch["completion_attention_mask"],
        batch["completion_loss_mask"],
    )
    image_tokens = ids == processor.image_token_id
    assert int(image_tokens.sum()) == 4
    tokens = processor.tokenizer.convert_ids_to_tokens(ids.tolist())
    tool_tokens = torch.tensor([token in {"result", "<tool_response>", "</tool_response>"} for token in tokens])
    assert "result" in tokens
    assert attention[image_tokens | tool_tokens].all()
    assert not loss_mask[image_tokens | tool_tokens].any()
    assert loss_mask[tokens.index("call")] and loss_mask[tokens.index("yes")]

    # Make the reference measurably distinct before checking the live adapter-disabled pass.
    vision = trainer.model.get_base_model().model.visual
    snapshot = [parameter.detach().clone() for parameter in vision.parameters()]
    assert all(not parameter.requires_grad for parameter in vision.parameters())
    trainer.create_optimizer()
    lora = next(parameter for name, parameter in trainer.model.named_parameters() if "lora_B" in name)
    with torch.no_grad():
        lora.normal_(0, 0.1)
    before = lora.detach().clone()
    loss = trainer.compute_loss(trainer.model, batch)
    assert torch.isfinite(loss)
    metrics = trainer._sign_metrics["train"].flush()
    assert 0 < metrics["positive/kl_mean"] < float("inf")
    input_ids, attention_mask, width, _ = trainer._joined_rows(batch)
    vision_inputs = batch["image_inputs"]
    with torch.no_grad():
        policy_logits = trainer.model(
            input_ids, attention_mask=attention_mask, use_cache=False, **vision_inputs
        ).logits
        with trainer.model.disable_adapter():
            ref_logits = trainer.model(
                input_ids, attention_mask=attention_mask, use_cache=False, **vision_inputs
            ).logits
    for name, logits in [("logps", policy_logits), ("ref_logps", ref_logits)]:
        scored = logits[0, -width - 1 : -1].log_softmax(-1).gather(-1, ids[:, None]).squeeze(-1)
        assert metrics[f"positive/{name}_mean"] == pytest.approx(float(scored[loss_mask].mean()), abs=1e-5)
    loss.backward()
    assert all(parameter.grad is None for parameter in vision.parameters())
    trainer.optimizer.step()
    assert not torch.equal(lora, before)
    for parameter, original in zip(vision.parameters(), snapshot, strict=True):
        torch.testing.assert_close(parameter, original, rtol=0, atol=0)
    assert torch.isfinite(trainer.compute_loss(trainer.model, trainer.data_collator([text])))


def test_completion_image_cache_keys_the_pixel_bounds(tmp_path):
    path = tmp_path / "observation.png"
    Image.new("RGB", (64, 64)).save(path)
    source = tmp_path / "rows.jsonl"
    group = {
        "prompt": [{"role": "user", "content": "prompt"}],
        "completions": [
            [{"role": "tool", "content": [build_image_part(path)]}, {"role": "assistant", "content": answer}]
            for answer in ("yes", "no")
        ],
        "rewards": [1, 0],
    }
    source.write_text(json.dumps(group) + "\n")
    dataset = load_dataset_from_source(str(source))["train"]
    processor = _processor()
    processor.image_processor.do_resize = True
    config = _model(processor).config
    widths = []
    for cap in (4096, 1024):
        apply_image_pixel_bounds(processor, 64, cap)
        rows, _ = tokenize_offline_splits(
            dataset,
            None,
            _config(tmp_path),
            processor.tokenizer,
            config,
            None,
            image_processor=processor,
            template_columns={"tools_field": None, "reasoning_effort_field": None},
        )
        widths.append(rows[0]["completion_input_ids"].count(processor.image_token_id))
    assert widths == [64, 16]


@pytest.mark.parametrize(
    ("axes", "config", "expected"),
    [
        ({"cp_size": 2}, {}, "context_parallel_size"),
        ({"pp_size": 2}, {}, "pipeline_parallel_size"),
        ({}, {"use_chunked_grpo_logprobs": False}, "use_chunked_grpo_logprobs"),
        ({}, {"per_device_train_batch_size": 2}, "per_device_train_batch_size"),
        ({}, {"per_device_eval_batch_size": 2}, "per_device_eval_batch_size"),
    ],
)
def test_image_run_refuses_incompatible_settings(tmp_path, axes, config, expected):
    with pytest.raises(ValueError, match=expected):
        OfflineGRPOTrainer(
            args=_config(tmp_path, **config), image_processor=object(), parallelism_config=ParallelismConfig(**axes)
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
