"""Resize the Transformers 5.26 Inkling-2-Mini cache without moving logical token positions."""

from copy import copy

import torch
from transformers.cache_utils import (
    Cache,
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


class StaticDecodeCache(Cache):
    """A fixed-size view of shared Inkling cache buffers for single-token decode."""

    def __init__(self, layers, position: torch.Tensor):
        super().__init__(layers=layers)
        self.cache_position = position
        self.columns = tuple(torch.arange(layer.keys.size(-2), device=position.device) for layer in layers)

    @classmethod
    def from_prefill(cls, cache: DynamicCache, batch_size: int, capacity: int):
        if not supports_row_resize(cache):
            raise ValueError("Compiled decode requires initialized Inkling-2-Mini hybrid cache layers.")
        layers = []
        for source in cache.layers:
            layer = copy(source)
            width = min(capacity, layer.sliding_window) if layer.is_sliding else capacity
            layer.keys = source.keys.new_zeros((batch_size, source.keys.size(1), width, source.keys.size(-1)))
            layer.values = source.values.new_zeros((batch_size, source.values.size(1), width, source.values.size(-1)))
            for attr in ("conv_states", "recurrent_states"):
                setattr(
                    layer,
                    attr,
                    {
                        k: v.new_zeros((batch_size, *v.shape[1:])) if v is not None else None
                        for k, v in getattr(source, attr).items()
                    },
                )
            layer.cumulative_length_linear = source.cumulative_length_linear.new_zeros(())
            layers.append(layer)
        return cls(layers, layers[0].keys.new_zeros((1,), dtype=torch.long))

    def bucket(self, size: int):
        layers = []
        for source in self.layers:
            layer = copy(source)
            layer.keys, layer.values = source.keys[:size], source.values[:size]
            for attr in ("conv_states", "recurrent_states"):
                setattr(
                    layer, attr, {k: v[:size] if v is not None else None for k, v in getattr(source, attr).items()}
                )
            layers.append(layer)
        return type(self)(layers, self.cache_position)

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        return self.columns[layer_idx].numel(), 0

    def get_query_offset(self, layer_idx: int = 0) -> int | torch.Tensor:
        if self.layers[layer_idx].is_sliding:
            return self.columns[layer_idx].numel() - 1
        return self.cache_position

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        layer = self.layers[layer_idx]
        width = self.columns[layer_idx].numel()
        index = self.cache_position.remainder(width) if layer.is_sliding else self.cache_position
        layer.keys.index_copy_(-2, index, key_states)
        layer.values.index_copy_(-2, index, value_states)
        if layer.is_sliding:
            # Keep the attention reduction in the same chronological order as the eager cache.
            order = (self.columns[layer_idx] + index + 1).remainder(width)
            return layer.keys.index_select(-2, order), layer.values.index_select(-2, order)
        return layer.keys, layer.values

    def attention_masks(self, left_pads: torch.Tensor) -> dict[str, torch.Tensor | None]:
        masks = {"linear_attention": None}
        for index, layer in enumerate(self.layers):
            name = "sliding_attention" if layer.is_sliding else "full_attention"
            if name not in masks:
                columns = self.columns[index]
                if layer.is_sliding:
                    columns = columns + (self.cache_position - columns.numel() + 1)
                valid = (columns >= left_pads[:, None]) & (columns <= self.cache_position)
                masks[name] = layer.keys.new_zeros(valid.shape).masked_fill_(~valid, -torch.inf)[:, None, None]
        return masks

    def load_rows(self, cache: DynamicCache, start: int, width: int, source_width: int) -> None:
        """Insert eager prefill rows aligned at the right edge of the live history."""
        for layer, source, columns in zip(self.layers, cache.layers, self.columns, strict=True):
            end = start + source.keys.size(0)
            keep = _kv_width(layer, width)
            count = _kv_width(layer, source_width)
            target = columns[:keep] + width - keep
            if layer.is_sliding:
                target = target.remainder(columns.numel())
            for dest, src in ((layer.keys, source.keys), (layer.values, source.values)):
                dest[start:end].index_fill_(-2, target[: keep - count], 0)
                dest[start:end].index_copy_(-2, target[keep - count :], src)
            for attr in ("conv_states", "recurrent_states"):
                for k, dest in getattr(layer, attr).items():
                    if dest is not None:
                        dest[start:end].copy_(getattr(source, attr)[k])

    def move_rows(self, indices: torch.Tensor, old_width: int, width: int) -> None:
        """Compact or right-align live rows without replacing any captured storage."""
        rows = indices.numel()
        for layer, columns in zip(self.layers, self.columns, strict=True):
            keep = _kv_width(layer, width)
            count = min(keep, _kv_width(layer, old_width))
            source = columns[:count] + old_width - count
            target = columns[:keep] + width - keep
            if layer.is_sliding:
                source = source.remainder(columns.numel())
                target = target.remainder(columns.numel())
            for states in (layer.keys, layer.values):
                selected = states[indices[:, None], :, source].transpose(1, 2)
                states[:rows].index_fill_(-2, target[: keep - count], 0)
                states[:rows].index_copy_(-2, target[keep - count :], selected)
            for states in (layer.conv_states, layer.recurrent_states):
                for state in states.values():
                    if state is not None:
                        state[:rows].copy_(state.index_select(0, indices))
