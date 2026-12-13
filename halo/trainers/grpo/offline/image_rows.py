"""Processor token grids and frozen-vision inputs for offline GRPO image rows."""

import torch
from datasets import Features, Sequence, Value
from peft import PeftModel

from halo.data.chat_render import lacks_emitted_bos
from halo.data.collators.offline_grpo import COMPLETION_LOSS_MASK_COLUMN, OfflineGRPODataCollatorWithPadding
from halo.data.conversation import resolve_json_value
from halo.data.turn_markers import lacks_terminator
from halo.data.vlm_render import resolve_image_token_ids
from halo.environments.episodes.content import has_image_parts
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.introspection.context_window import is_bounded_length
from halo.models.introspection.module_tree import media_module_names
from halo.runtime.consensus import DeferredRankFailure, rank_max
from halo.trainers.grpo.image_inputs import encode_image_conversation, pad_image_row, require_image_inputs
from halo.trainers.hidden_state_forward import reject_backbone_without_image_inputs

IMAGE_INPUTS_COLUMN = "image_inputs"
IMAGE_ROW_FEATURES = Features(
    {
        "prompt_input_ids": Sequence(Value("int64")),
        "completion_input_ids": Sequence(Value("int64")),
        "group_id": Value("int64"),
        "group_size": Value("int64"),
        "advantage": Value("float64"),
        COMPLETION_LOSS_MASK_COLUMN: Sequence(Value("bool")),
        IMAGE_INPUTS_COLUMN: {
            "pixel_values": Value("binary"),
            "pixel_values_shape": Sequence(Value("int64")),
            "image_grid_thw": Sequence(Sequence(Value("int64"))),
            "mm_token_type_ids": Sequence(Value("int64")),
        },
    }
)


def _carries_images(conversation) -> bool:
    return isinstance(conversation, list) and any(
        isinstance(message, dict) and has_image_parts(message.get("content")) for message in conversation
    )


def completions_carry_images(completions) -> bool:
    return any(_carries_images(resolve_json_value(completion)) for completion in resolve_json_value(completions))


def group_carries_images(prompt, completions) -> bool:
    return _carries_images(resolve_json_value(prompt)) or completions_carry_images(completions)


def has_offline_images_across_ranks(splits) -> bool:
    """COLLECTIVE. Completions are nested and may be stored as JSON, so the first row/schema is not conclusive."""
    guard = DeferredRankFailure("Inspecting offline GRPO rows for embedded images", exc_type=ValueError)
    local = guard.run(
        lambda: any(
            group_carries_images(row["prompt"], row["completions"])
            for split in splits.values()
            if split is not None
            for row in split.select_columns(["prompt", "completions"])
        )
    )
    guard.reject()
    return bool(rank_max([int(local)])[0])


def has_offline_completion_images_across_ranks(splits) -> bool:
    """COLLECTIVE. True when any completion carries embedded image parts (tool-result image rows)."""
    guard = DeferredRankFailure("Inspecting offline GRPO completions for embedded images", exc_type=ValueError)
    local = guard.run(
        lambda: any(
            completions_carry_images(row["completions"])
            for split in splits.values()
            if split is not None
            for row in split.select_columns(["completions"])
        )
    )
    guard.reject()
    return bool(rank_max([int(local)])[0])


def _reject_image_over_cap(ids, cap, field, row_index):
    if is_bounded_length(cap) and len(ids) > cap:
        raise ValueError(
            f"Offline GRPO row {row_index} has {len(ids)} expanded {field} tokens. "
            f"Raise max_{field}_length={cap} or drop the row; truncation can cut the image grid."
        )


def tokenize_image_group(
    processor, prompt, completions, template_kwargs, *, prompt_cap, completion_cap, eos_token_ids, row_index
):
    """Split every processor-expanded sequence at the expanded prompt boundary."""
    tokenizer = resolve_tokenizer(processor)
    prompt_ids = encode_image_conversation(processor, prompt, **template_kwargs)["input_ids"][0].tolist()
    if not prompt_ids:
        raise ValueError(f"Offline GRPO row {row_index} has an empty image-group prompt.")
    bos = [tokenizer.bos_token_id] if lacks_emitted_bos(prompt_ids, tokenizer) else []
    _reject_image_over_cap(bos + prompt_ids, prompt_cap, "prompt", row_index)
    prefix = len(prompt_ids)
    image_ids = resolve_image_token_ids(tokenizer, processor)
    rows = []
    for completion in completions:
        encoded = encode_image_conversation(processor, prompt + completion, **template_kwargs)
        ids = encoded["input_ids"][0].tolist()
        if ids[:prefix] != prompt_ids:
            raise ValueError(
                f"Offline GRPO row {row_index}: processor-expanded full row does not start with its prompt."
            )
        completion_ids = ids[prefix:]
        close = lacks_terminator(completion_ids, tokenizer, eos_token_ids)
        if close:
            completion_ids.append(tokenizer.eos_token_id)
        _reject_image_over_cap(completion_ids, completion_cap, "completion", row_index)

        image_inputs = None
        if _carries_images(prompt) or _carries_images(completion):
            image = pad_image_row(require_image_inputs(encoded), len(bos), int(close))
            pixels, grid = image["pixel_values"], image["image_grid_thw"]
            if (
                ids.count(processor.image_token_id)
                != int(grid.prod(dim=-1).sum()) // processor.image_processor.merge_size**2
            ):
                raise ValueError("Offline GRPO image placeholders do not match the processor's expanded patch grid.")
            # Nullable Arrow storage keeps mixed shards typed without converting pixels into Python float lists.
            image_inputs = {
                "pixel_values": pixels.float().numpy().tobytes(),
                "pixel_values_shape": list(pixels.shape),
                "image_grid_thw": grid.tolist(),
                "mm_token_type_ids": image["mm_token_type_ids"][0].tolist(),
            }
        rows.append((completion_ids, image_inputs, image_ids))
    return bos + prompt_ids, rows


def verify_frozen_vision(model) -> None:
    reject_backbone_without_image_inputs(
        model,
        remedy="Train it on text rows: drop the image parts from the dataset, or load the text model alone "
        "(text_only_model: true).",
    )
    media = media_module_names(model)
    if not media or not isinstance(model, PeftModel):
        raise ValueError("Offline GRPO image rows need a composite model and PEFT LoRA on its language modules.")
    for name in media:
        tower = model.get_submodule(name)
        if any(param.requires_grad for param in tower.parameters()):
            raise ValueError("Offline GRPO image rows require frozen vision modules; target only language LoRA.")


class OfflineGRPOImageCollator(OfflineGRPODataCollatorWithPadding):
    """One processor-expanded row, with text padding and image tensors on separate paths."""

    def __call__(self, features):
        batch = super().__call__(features)
        image = features[0][IMAGE_INPUTS_COLUMN]
        batch[IMAGE_INPUTS_COLUMN] = (
            {
                "pixel_values": torch.frombuffer(bytearray(image["pixel_values"]), dtype=torch.float32).reshape(
                    image["pixel_values_shape"]
                ),
                "image_grid_thw": torch.tensor(image["image_grid_thw"], dtype=torch.long),
                "mm_token_type_ids": torch.tensor([image["mm_token_type_ids"]], dtype=torch.long),
            }
            if image is not None
            else None
        )
        return batch
