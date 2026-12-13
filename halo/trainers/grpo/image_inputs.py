"""The processor inputs of a GRPO image row: OpenAI image parts to processor input, and the vision fields the backbone
reads, validated, padded, joined and cropped in one place."""

import torch
import torch.nn.functional as F

from halo.data.vlm_render import extract_conversation_images, render_vlm_text, run_vlm_processor

# The processor fields an image row hands the backbone; the token types run along the token row (M-RoPE).
IMAGE_INPUT_KEYS = ("pixel_values", "image_grid_thw", "mm_token_type_ids")
_TOKEN_TYPES = "mm_token_type_ids"


def _processor_part(part):
    if not isinstance(part, dict) or part.get("type") != "image_url":
        return part
    url = part.get("image_url")
    return {"type": "image", "url": url.get("url") if isinstance(url, dict) else url}


def encode_image_conversation(processor, messages: list[dict], **template_kwargs):
    """Render and process ``messages`` as one row. Their image parts may be OpenAI ``image_url`` parts, as the engine
    and the file-task eval record them."""
    conversation = [
        {**message, "content": [_processor_part(part) for part in content]}
        if isinstance(content := message.get("content"), list)
        else message
        for message in messages
    ]
    history, images = extract_conversation_images(conversation)
    pixels = [image.pixels for image in images]
    return run_vlm_processor(processor, [render_vlm_text(processor, history, **template_kwargs)], [pixels])


def require_image_inputs(encoded) -> dict[str, torch.Tensor]:
    """Return one processor-encoded row's vision fields; raise unless the pixels and grid are nonempty and the token
    types align with its ``input_ids``."""
    if any(encoded.get(key) is None or not encoded[key].numel() for key in IMAGE_INPUT_KEYS):
        raise ValueError(f"Image rows need a processor returning nonempty {', '.join(IMAGE_INPUT_KEYS)}.")
    if encoded[_TOKEN_TYPES].shape != encoded["input_ids"].shape:
        raise ValueError("The processor's mm_token_type_ids do not align with its expanded input_ids.")
    return {key: encoded[key] for key in IMAGE_INPUT_KEYS}


def pad_image_row(image: dict[str, torch.Tensor], left: int, right: int) -> dict[str, torch.Tensor]:
    """The row's vision fields with text (type 0) added to the token types: ``left`` before, ``right`` after."""
    return {**image, _TOKEN_TYPES: F.pad(image[_TOKEN_TYPES], (left, right))}


def crop_image_row(image: dict[str, torch.Tensor], lo: int, hi: int) -> dict[str, torch.Tensor]:
    """The row's vision fields for its tokens ``[lo, hi)``."""
    return {**image, _TOKEN_TYPES: image[_TOKEN_TYPES][:, lo:hi]}


def join_image_rows(
    images: list[dict[str, torch.Tensor] | None], input_ids: torch.Tensor
) -> dict[str, torch.Tensor] | None:
    """The vision fields of a batch whose row ``i`` is ``input_ids[i]``, a text row (``None``) all type 0; ``None``
    when no row holds an image."""
    active = [image for image in images if image is not None]
    if not active:
        return None
    fields = {key: torch.cat([image[key] for image in active]) for key in IMAGE_INPUT_KEYS if key != _TOKEN_TYPES}
    fields[_TOKEN_TYPES] = torch.cat(
        [
            image[_TOKEN_TYPES] if image is not None else torch.zeros_like(input_ids[i : i + 1])
            for i, image in enumerate(images)
        ]
    )
    return fields
