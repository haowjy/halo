#!/usr/bin/env python
"""Image prompt IDs are verified, and ragged image rows score through the composite after reordering."""

from io import BytesIO
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from PIL import Image

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.data.vlm_render import run_vlm_processor
from halo.environments.episodes.messages import Message, Trajectory, engine_view
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.models.introspection.module_tree import media_module_names
from halo.trainers.grpo.environmental.image_rows import IMAGE_ROWS_KEY
from halo.trainers.grpo.environmental.step_batch import BatchBuildFence
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer as Trainer
from halo.trainers.grpo.environmental.trajectory_tokenize import TurnRow, single_trajectory_row
from halo.trainers.grpo.rounds.row_order import permute_rows
from tests.common.composite_rows import composite_model_and_rows
from tests.common.gloo import run_gloo_ranks
from tests.common.length_deal import loss_host, single_process_accelerator
from tests.common.tiny_processors import tiny_processor


def _image_trajectory(host, processor, *, mismatch=False):
    png = BytesIO()
    image = Image.new("RGB", (64, 64), color="red")
    image.save(png, format="PNG")
    traj = Trajectory()
    tool_call = {"id": "one", "type": "function", "function": {"name": "read", "arguments": "{}"}}
    for message in (
        Message.user("Describe the image ."),
        Message.assistant("", tool_calls=[tool_call], prompt_token_ids=[6, 7], token_ids=[8]),
        Message.tool([{"type": "image", "image": png.getvalue()}], "one", "read"),
    ):
        traj.add_message(message)
    # Independently render the engine's prefix, with its image placeholder and parsed function arguments.
    prefix = [message.to_dict() for message in traj.messages]
    prefix[0]["content"] = [{"type": "text", "text": prefix[0]["content"]}]
    prefix[1]["tool_calls"] = [{**tool_call, "function": {"name": "read", "arguments": {}}}]
    prefix[2]["content"] = [{"type": "image"}]
    rendered = processor.apply_chat_template(prefix, tokenize=False, add_generation_prompt=True, tools=[])
    captured = run_vlm_processor(processor, [rendered], [[image]])["input_ids"][0].tolist()
    if mismatch:
        captured[0] += 1
    normal = processor.tokenizer.convert_tokens_to_ids("Describe")
    delimiter = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    traj.add_message(Message.assistant("Describe", prompt_token_ids=captured, token_ids=[delimiter, normal]))
    result = RolloutResult(prompt="Describe the image .", trajectory=traj, total_reward=1.0)
    return host._tokenize_trajectory_turns(result), captured


@pytest.mark.parametrize("batch_size", [1, 3])
def test_image_turn_scores_through_frozen_composite_and_keeps_text_ids(batch_size):
    processor = tiny_processor("qwen3_5_moe")
    policy, _, _ = composite_model_and_rows("qwen3_5_moe")
    model = get_peft_model(policy, LoraConfig(r=2, target_modules=["q_proj", "v_proj"]))
    host = loss_host(model, chunks=1, accelerator=single_process_accelerator())
    host.use_liger_kernel = False
    host.async_config = AsyncRolloutConfig(use_chunked_grpo_logprobs=True)
    host.args.use_liger_kernel = False
    host.args.per_device_train_batch_size = batch_size
    host.parallelism_config = SimpleNamespace(tp_size=1, cp_size=1, expert_tp_size=1)
    host._image_processor = processor
    host._rollout_backend = "vllm"
    host._rollout_env = SimpleNamespace(observation_view=lambda messages: engine_view(messages, False))
    host._tools_schema = []
    host._tokenizer = processor.tokenizer
    host._tokenizer.model_max_length = 1024
    host.pad_token_id = host._tokenizer.pad_token_id
    host.eos_token_id = host._tokenizer.eos_token_id
    host._batch_errors = BatchBuildFence()
    rows, captured = _image_trajectory(host, processor)
    host._batch_errors.reject()
    text, visual = rows
    assert (text.prompt_ids.tolist(), text.completion_ids.tolist(), text.loss_mask.tolist()) == ([6, 7], [8], [1])
    assert text.image_inputs is None
    assert visual.prompt_ids.tolist() == captured
    assert visual.loss_mask.tolist() == [0, 1]

    step = host._stack_rows(
        [text, visual, *single_trajectory_row(host._masked_trajectory_tensors())],
        torch.device("cpu"),
        image_round=True,
    )
    batch = permute_rows(
        {"ids": step.prompt_completion_ids, "mask": step.attention_mask, "images": step.image_rows},
        torch.tensor([2, 0, 1]),
    )
    dummy, plain, media = batch["images"]
    assert dummy is None and plain is None
    assert media["mm_token_type_ids"].shape == batch["ids"][2:3].shape
    assert int(media["mm_token_type_ids"].sum()) == captured.count(processor.image_token_id)
    vision = {
        name: [p.detach().clone() for p in model.get_submodule(name).parameters()]
        for name in media_module_names(model)
    }
    with host._scoring_with_image_rows(batch["images"]):
        logps, _, _ = host._get_per_token_logps_and_entropies(model, batch["ids"], batch["mask"], step.logits_to_keep)
    ids = batch["ids"][2:3]
    logits = model(input_ids=ids, attention_mask=batch["mask"][2:3], use_cache=False, **media).logits
    expected = logits[:, -3:-1].log_softmax(dim=-1).gather(-1, ids[:, -2:].unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(logps[2], expected[0], rtol=1e-4, atol=1e-5)
    result = {
        "prompt_ids": step.prompt_ids,
        "prompt_mask": step.prompt_mask,
        "completion_ids": step.completion_ids,
        "completion_mask": step.completion_mask,
        "tool_mask": step.tool_mask,
        "advantages": torch.tensor([0.0, 1.0, 0.0]),
        "importance_sampling_ratio": torch.ones_like(step.tool_mask, dtype=torch.float32),
        "num_items_in_batch": step.tool_mask.sum(),
        IMAGE_ROWS_KEY: step.image_rows,
    }
    host._generate_and_score_completions = lambda _: result
    trainable = [p for p in model.parameters() if p.requires_grad]
    before_trainable = [p.detach().clone() for p in trainable]
    opt = torch.optim.SGD(trainable, lr=0.5)
    loss = host.compute_loss(model, host._prepare_inputs({}))
    loss.backward()
    opt.step()
    assert torch.isfinite(loss) and torch.isfinite(logps).all()
    assert any(not torch.equal(p, before) for p, before in zip(trainable, before_trainable, strict=True))
    for name, before in vision.items():
        for original, current in zip(before, model.get_submodule(name).parameters(), strict=True):
            assert not current.requires_grad
            assert torch.equal(original, current)

    _image_trajectory(host, processor, mismatch=True)
    with pytest.raises(ValueError, match="prompt_token_ids mismatch"):
        host._batch_errors.reject()


def _image_consensus_worker(rank):
    host = object.__new__(Trainer)
    host.pad_token_id = 0
    host.eos_token_id = 1
    host._is_correction = False
    host.args = SimpleNamespace(steps_per_generation=2)
    host.async_config = AsyncRolloutConfig(train_on_sampled_tokens=True)
    row = TurnRow(torch.tensor([3, 4]), torch.tensor([6]), torch.tensor([1]), None, None)
    if rank == 0:
        row = row._replace(
            image_inputs={
                "pixel_values": torch.ones(1, 2),
                "image_grid_thw": torch.tensor([[1, 1, 1]]),
                "mm_token_type_ids": torch.tensor([[0, 1]]),
            }
        )
    rows = [row]
    added, image_round = host._pad_rows_across_ranks(rows, None, torch.device("cpu"))
    assert added == 1
    step = host._stack_rows(rows, torch.device("cpu"), image_round=image_round)
    real, dummy = step.image_rows
    assert dummy is None
    if rank == 0:
        assert real["mm_token_type_ids"].tolist() == [[0, 1, 0]]
    else:
        assert real is None


def test_text_peer_enters_the_same_image_round():
    run_gloo_ranks(_image_consensus_worker, 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
