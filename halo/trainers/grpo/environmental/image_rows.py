"""Processor inputs for an image-bearing turn, aligned to the engine's prompt IDs."""

from collections.abc import Sequence

import torch

from halo.environments.episodes.messages import Message
from halo.trainers.grpo.image_inputs import encode_image_conversation, require_image_inputs

IMAGE_ROWS_KEY = "image_rows"


def build_image_prompt(
    processor, messages: Sequence[Message], prompt_ids: list[int] | None, template_kwargs: dict
) -> dict[str, torch.Tensor]:
    if not prompt_ids:
        raise ValueError("An image-bearing turn needs the vLLM response's prompt_token_ids to verify image expansion.")
    encoded = encode_image_conversation(
        processor,
        [message.to_dict(include_thinking=True) for message in messages],
        add_generation_prompt=True,
        **template_kwargs,
    )
    rendered = encoded["input_ids"][0].tolist()
    if rendered != prompt_ids:
        first = next(
            (i for i, (a, b) in enumerate(zip(rendered, prompt_ids, strict=False)) if a != b),
            min(len(rendered), len(prompt_ids)),
        )
        raise ValueError(
            f"Image prompt_token_ids mismatch at token {first} "
            f"(processor {len(rendered)} tokens, vLLM {len(prompt_ids)}). Serve with the same processor, "
            "chat template, and chat template kwargs on both sides."
        )
    return require_image_inputs(encoded)
