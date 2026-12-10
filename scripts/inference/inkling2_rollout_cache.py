"""Resize the Transformers 5.26 Inkling-2-Mini cache without moving logical token positions."""

import torch
from transformers.cache_utils import (
    DynamicCache,
    LinearAttentionAndFullAttentionLayer,
    LinearAttentionAndSlidingWindowAttentionLayer,
)

_HYBRID_LAYERS = (LinearAttentionAndFullAttentionLayer, LinearAttentionAndSlidingWindowAttentionLayer)


def supports_row_resize(cache: object) -> bool:
    """Accept only ordinary, initialized Inkling hybrid layers, including the extra loop passes."""
    return (
        type(cache) is DynamicCache
        and not cache.offloading
        and bool(cache.layers)
        and all(
            type(layer) in _HYBRID_LAYERS
            and layer.is_initialized
            and not layer.record_past
            and all(
                state is None or isinstance(state, torch.Tensor)
                for states in (layer.conv_states, layer.recurrent_states)
                for state in states.values()
            )
            for layer in cache.layers
        )
    )


def _kv_width(layer, width: int) -> int:
    return min(width, layer.sliding_window - 1) if layer.is_sliding else width


def _set_width(layer, width: int) -> None:
    if layer.is_sliding:
        layer.cumulative_length = width
    layer.cumulative_length_linear.fill_(width)


def select_rows(cache: DynamicCache, indices: torch.Tensor, width: int) -> None:
    """Drop finished rows and any left padding common to the survivors."""
    for layer in cache.layers:
        keep = _kv_width(layer, width)
        layer.keys = layer.keys.narrow(-2, layer.keys.size(-2) - keep, keep)
        layer.values = layer.values.narrow(-2, layer.values.size(-2) - keep, keep)
        _set_width(layer, width)
    # Unlike batch_select_indices, the hybrid layers' reorder_cache also selects the conv/recurrent rows.
    cache.reorder_cache(indices)


def _join_kv(left: torch.Tensor, right: torch.Tensor, width: int) -> torch.Tensor:
    if left.size(-2) == right.size(-2):
        return torch.cat((left, right))
    joined = left.new_empty((left.size(0) + right.size(0), left.size(1), width, left.size(-1)))
    for dest, src in zip(joined.split((left.size(0), right.size(0))), (left, right), strict=True):
        pad = width - src.size(-2)
        dest[..., :pad, :].zero_()
        dest[..., pad:, :].copy_(src)
    return joined


def _join_states(
    left: dict[int, torch.Tensor | None], right: dict[int, torch.Tensor | None]
) -> dict[int, torch.Tensor | None]:
    if left.keys() != right.keys():
        raise ValueError(f"Mismatched cache state keys: {sorted(left)} vs {sorted(right)}.")
    joined = {}
    for key, state in left.items():
        added = right[key]
        if (state is None) != (added is None):
            raise ValueError(f"Mismatched cache state at key {key!r}: one cache is None and the other is set.")
        joined[key] = None if state is None else torch.cat((state, added))
    return joined


def merge_rows(cache: DynamicCache, incoming: DynamicCache, width: int) -> None:
    """Append prefilled rows, padding only KV. The caller aligns the attention mask to the same right edge."""
    # Stage allocations so a failed refill leaves the live cache at its original shape.
    joined = []
    for layer, new in zip(cache.layers, incoming.layers, strict=True):
        keep = _kv_width(layer, width)
        joined.append(
            (
                _join_kv(layer.keys, new.keys, keep),
                _join_kv(layer.values, new.values, keep),
                _join_states(layer.conv_states, new.conv_states),
                _join_states(layer.recurrent_states, new.recurrent_states),
            )
        )
    for layer, (keys, values, conv_states, recurrent_states) in zip(cache.layers, joined, strict=True):
        layer.keys, layer.values = keys, values
        layer.conv_states, layer.recurrent_states = conv_states, recurrent_states
        # Eager attention measures q-k distances in physical positions, which share the same left shift.
        _set_width(layer, width)
