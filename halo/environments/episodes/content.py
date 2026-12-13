"""Image-bearing message content and its JSON wire representation."""

import base64
from pathlib import Path
from typing import Any

MessageContent = str | list[dict[str, Any]]

_IMAGE_PART_TYPES = ("image", "image_url")
_IMAGE_DATA_PREFIXES = ("data:image/png;base64,", "data:image/jpeg;base64,")


def has_image_parts(content: MessageContent) -> bool:
    return isinstance(content, list) and any(
        isinstance(part, dict) and part.get("type") in _IMAGE_PART_TYPES for part in content
    )


def build_image_part(source: str | Path | bytes) -> dict[str, Any]:
    """Snapshot a local PNG/JPEG as a data URL; no path or network request reaches the engine."""
    if isinstance(source, str):
        if source.startswith(_IMAGE_DATA_PREFIXES):
            return {"type": "image_url", "image_url": {"url": source}}
        if "://" in source or source.startswith("data:"):
            raise ValueError("Image parts require a local file, PNG/JPEG bytes, or a PNG/JPEG base64 data URL")
    data = Path(source).read_bytes() if isinstance(source, str | Path) else source
    if not isinstance(data, bytes):
        raise ValueError("An image part has no local file, bytes, or data URL")
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    else:
        raise ValueError("Image parts require a PNG or JPEG")
    encoded = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}


def resolve_image_content(content: MessageContent) -> MessageContent:
    """Normalize image-bearing parts once, leaving text content unchanged."""
    if not has_image_parts(content):
        return content
    parts = []
    for part in content:
        if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
            parts.append(part)
        elif isinstance(part, dict) and part.get("type") == "image":
            parts.append(build_image_part(part.get("image", part.get("path"))))
        elif isinstance(part, dict) and part.get("type") == "image_url":
            url = part.get("image_url")
            parts.append(build_image_part(url.get("url") if isinstance(url, dict) else url))
        else:
            raise ValueError("An image-bearing message accepts only text and image parts")
    return parts
