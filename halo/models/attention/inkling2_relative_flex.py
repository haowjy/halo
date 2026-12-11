"""The ``inkling2_relative_flex`` attention: Inkling 2's attention layers on compiled FlexAttention, the relative
logits read per score at their compact ``[batch, heads, q_len, rel_extent]`` size, the sinks applied from the softmax
normalizer, and causality, the sliding window, padding and packed documents in one block mask per row and forward. A
KV-cache decode step runs the eager attention."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import NamedTuple

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, create_block_mask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.models.attention.flex_tiles import FlexTiles, resolve_flex_tiles

logger = logging.getLogger(__name__)

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and they are freed
# with the forward.
_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_block_masks"

# Inkling-2-Mini's are transformers' copies of Inkling 2's, classes of their own.
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)

# Backward tiles of the 16-bit head_dim-128 kernels: the defaults, with a score_mod reading a captured tensor, exceed
# SM100's 227 KiB of shared memory per block.
_KERNEL_OPTIONS = {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}
# At 99 KiB of shared memory per block the forward's defaults on 8.6 and 8.9 (three stages) do not fit; the tile 12.x
# defaults to (two stages) does.
_COMPACT_KERNEL_OPTIONS = {
    "fwd_BLOCK_M": 128,
    "fwd_BLOCK_N": 64,
    "fwd_num_warps": 8,
    "fwd_num_stages": 2,
    **_KERNEL_OPTIONS,
}
# fp32 inputs keep the backward's defaults, whose fp32 accumulation the 16-bit tiles drop.
_FP32_KERNEL_OPTIONS = {"fwd_BLOCK_M": 64, "fwd_BLOCK_N": 32, "fwd_num_warps": 4, "fwd_num_stages": 2}
_TILES = FlexTiles(sm100=_KERNEL_OPTIONS, above_compact=_KERNEL_OPTIONS, compact=_COMPACT_KERNEL_OPTIONS)
# With this score_mod the fp32 forward's defaults need up to 180,992 B of shared memory per block (SM8x's tile;
# 172,672 B on 9.0 and 10.x), more than SM80 and the 99 KiB GPUs allow; the 64x32 tile needs 82,304 B.
_FP32_TILES = FlexTiles(sm100=None, above_compact=None, compact=_FP32_KERNEL_OPTIONS, above_compact_needs=180_992)

# FlexAttention's block-sparsity tile.
_TILE = 128
# Dynamo specializes an axis of size 1, so every call is one row of more than one tile: a batch runs row by row, and a
# shorter row is padded to this length.
_MIN_ROW_LENGTH = _TILE + 1

# Every call has one shape family per attention signature (heads, widths, relative extent and scaling of the layer; all
# inputs requiring grad or none), so it compiles twice per signature, a training and a forward-only graph, both at
# warm-up. Dynamic, so each micro-batch's length reuses the graph.
_compiled_flex = torch.compile(flex_attention, dynamic=True, fullgraph=True)
# Compiled, the mask function fuses into the block reduction, so no dense ``[q_len, kv_len]`` mask is built.
_compiled_block_mask = torch.compile(create_block_mask, dynamic=True, fullgraph=True)


class _WarmupCall(NamedTuple):
    """What the compiled kernel's guards key on."""

    heads: int
    kv_heads: int
    head_dim: int
    extent: int
    scaling: float


def _first_keys(position_ids: torch.Tensor, window: int | None, batch: int, length: int) -> torch.Tensor:
    """``[batch, seq]`` int32, the first key each query reaches: the start of its document (the last token at or before
    it whose position is 0), or the edge of the sliding window where that is later."""
    index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
    first = torch.where(position_ids.expand(batch, -1) == 0, index, 0).cummax(dim=-1).values
    if window is not None:
        first = torch.maximum(first, index - (window - 1))
    return first


def _row_block_mask(first: torch.Tensor, valid: torch.Tensor, *, q_len: int, q_offset: int = 0) -> BlockMask:
    """``first`` and ``valid`` are int32 ``[kv_len]``. One mask function for every call, so the window and an absent
    padding mask are no guard of either compiled graph. ``valid`` is no bool tensor: with one captured, the fp32
    kernel's products round to about 1e-3 on a row of several tiles."""
    kv_len = first.shape[0]

    def mask_mod(b, h, q_idx, kv_idx):
        q_global = q_idx + q_offset
        return (kv_idx <= q_global) & (kv_idx >= first[q_global]) & (valid[kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        return _compiled_block_mask(mask_mod, B=1, H=None, Q_LEN=q_len, KV_LEN=kv_len, device=first.device)


def _row_block_masks(
    position_ids: torch.Tensor,
    padding_mask: torch.Tensor | None,
    window: int | None,
    batch: int,
    length: int,
    *,
    q_len: int | None = None,
    q_offset: int = 0,
) -> list[BlockMask]:
    """One mask per batch row, each over ``max(length, _MIN_ROW_LENGTH)`` keys and ``max(q_len, _MIN_ROW_LENGTH)``
    queries: a padding token past ``length`` reaches itself alone. ``position_ids`` is ``[batch, kv_seq]`` or one
    ``[1, kv_seq]`` row every batch row shares."""
    q_eff = length if q_len is None else q_len
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    key = (window, batch, length, q_eff, q_offset)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]

    first = _first_keys(position_ids, window, batch, length)
    if padding_mask is None:
        valid = torch.ones(batch, length, dtype=torch.int32, device=first.device)
    else:
        valid = padding_mask.bool().to(torch.int32)
    kv_target = max(length, _MIN_ROW_LENGTH, q_offset + max(q_eff, _MIN_ROW_LENGTH))
    if kv_target > length:
        tail = torch.arange(length, kv_target, device=first.device, dtype=first.dtype)
        first = torch.cat([first, tail.expand(batch, -1)], dim=-1)
        valid = torch.nn.functional.pad(valid, (0, kv_target - length), value=1)
    q_target = max(q_eff, _MIN_ROW_LENGTH)
    # Each row's bounds as tensors of their own: the compiled graph guards on the batch size of a view's base.
    block_masks = [
        _row_block_mask(row_first.clone(), row_valid.clone(), q_len=q_target, q_offset=q_offset)
        for row_first, row_valid in zip(first, valid, strict=True)
    ]
    cache[key] = (padding_mask, block_masks)
    return block_masks


def _relative_score_mod(position_bias: torch.Tensor, *, q_offset: int = 0):
    """Adds the ``[1, heads, q_len, rel_extent]`` logits' entry at each score's distance, none at or past
    ``rel_extent``."""
    extent = position_bias.shape[-1]

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = (q_idx + q_offset) - kv_idx
        relative = position_bias[b, h, q_idx, torch.clamp(distance, 0, extent - 1)]
        return torch.where((distance >= 0) & (distance < extent), score + relative, score)

    return score_mod


def _resolve_kernel_options(query: torch.Tensor) -> dict | None:
    """The tiles of a call on this process's GPU, ``None`` for FlexAttention's defaults. Raises ``RuntimeError`` on a
    GPU with less than 99 KiB of shared memory per block."""
    return resolve_flex_tiles(
        _FP32_TILES if query.dtype == torch.float32 else _TILES,
        kernel=INKLING2_RELATIVE_FLEX,
        remedy="Set attn_implementation: eager to run Inkling 2's attention on the eager path.",
    )


def _eager_cp_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
    full_position_ids: torch.Tensor,
    full_attention_mask: torch.Tensor | None,
    sliding_window: int | None,
    scaling: float,
    q_offset: int,
) -> torch.Tensor:
    """Exact CPU/eager reference for local-Q against gathered-KV with compact relative logits and sinks."""
    batch, num_heads, q_len, _ = query.shape
    kv_heads = key.shape[1]
    kv_len = key.shape[2]
    if kv_heads != num_heads:
        repeat = num_heads // kv_heads
        key = key.repeat_interleave(repeat, dim=1)
        value = value.repeat_interleave(repeat, dim=1)

    scores = torch.matmul(query.float(), key.float().transpose(-2, -1)) * scaling
    q_idx = torch.arange(q_len, device=query.device, dtype=torch.int64) + q_offset
    kv_idx = torch.arange(kv_len, device=query.device, dtype=torch.int64)
    dist_mat = q_idx.unsqueeze(1) - kv_idx.unsqueeze(0)  # [Q, KV]
    extent = position_bias.shape[-1]
    in_rel = (dist_mat >= 0) & (dist_mat < extent)
    clamped = dist_mat.clamp(0, extent - 1)
    rel_vals = position_bias.float().gather(
        -1, clamped.unsqueeze(0).unsqueeze(0).expand(batch, num_heads, q_len, kv_len)
    )
    scores = scores + torch.where(in_rel.unsqueeze(0).unsqueeze(0), rel_vals, torch.zeros_like(rel_vals))

    first = _first_keys(full_position_ids, sliding_window, batch, kv_len).long()  # [B, KV]
    first_q = first[:, q_offset : q_offset + q_len].unsqueeze(-1)  # [B, Q, 1]
    allowed = (kv_idx.view(1, 1, kv_len) <= q_idx.view(1, q_len, 1)) & (kv_idx.view(1, 1, kv_len) >= first_q)
    if full_attention_mask is not None:
        allowed = allowed & full_attention_mask.bool().unsqueeze(1)
    scores = scores.masked_fill(~allowed.unsqueeze(1), float("-inf"))

    sink_col = sinks.float()  # [B, H, Q, 1]
    combined = torch.cat([scores, sink_col], dim=-1)
    probs = torch.softmax(combined, dim=-1)[..., :-1]
    out = torch.matmul(probs, value.float()).to(query.dtype)
    return out.transpose(1, 2).contiguous()


def inkling2_relative_flex_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | None:
    """The 2D padding mask the kernel reads on a full-sequence forward, as a varlen flash kernel takes it (the documents
    come off ``position_ids``); the eager mask on a KV-cache decode step, which the eager attention runs."""
    mask = flash_attention_mask if q_length == kv_length else eager_mask
    return mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)


def inkling2_relative_flex_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    cp_context=None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """``query`` ``[B, H, Q, D]``, ``key``/``value`` ``[B, KV, Q, D]``, ``position_bias`` the compact
    ``[B, H, Q, rel_extent]`` logits, ``sinks`` ``[B, H, Q, 1]``, ``attention_mask`` the 2D padding mask or None.

    The ``score_mod`` adds the bias entry at each score's distance, none at or past ``rel_extent``, so no
    ``[q_len, kv_len]`` bias or score plane is built. The sink column, logit ``sink`` and value zero, takes the share
    ``exp(sink) / (exp(lse) + exp(sink))`` of the softmax mass, so the output is the sink-free attention scaled by
    ``sigmoid(lse - sink)``.

    A KV-cache decode step (fewer queries than keys) arrives with the eager mask and the dense relative bias, and runs
    the eager attention. So does the composite's vision tower, whose config carries the same implementation name and
    whose attention passes neither a relative bias nor sinks."""
    if position_bias is None and sinks is None:
        return inkling2_modeling.eager_attention_forward(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
        )
    batch, _, q_length, _ = query.shape
    kv_length = key.shape[2]
    if cp_context is None and kv_length != q_length:
        return inkling2_modeling.eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
        )
    if dropout:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes no attention dropout, got {dropout}.")
    if position_bias is None or sinks is None:
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} serves Inkling 2's text attention layers, which pass both a relative bias and "
            f"sinks; this call passes one of them."
        )
    extent = position_bias.shape[-1]
    if position_bias.shape != (batch, query.shape[1], q_length, extent):
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} reads the compact [batch, heads, q_len, rel_extent] relative logits, got "
            f"{tuple(position_bias.shape)}: the relative-logits patch is not active on this layer."
        )
    q_offset = cp_context.q_offset if cp_context is not None else 0
    full_pos_ids = (
        cp_context.full_position_ids
        if cp_context is not None
        else (position_ids if position_ids is not None else torch.arange(kv_length, device=query.device).unsqueeze(0))
    )
    full_attn_mask = cp_context.full_attention_mask if cp_context is not None else attention_mask
    if full_attn_mask is not None and full_attn_mask.dim() != 2:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask, got shape {tuple(full_attn_mask.shape)}.")
    if cp_context is not None and not query.is_cuda:
        return (
            _eager_cp_attention(
                query,
                key,
                value,
                position_bias,
                sinks,
                full_pos_ids,
                full_attn_mask,
                sliding_window,
                scaling,
                q_offset,
            ),
            None,
        )
    block_masks = _row_block_masks(
        full_pos_ids, full_attn_mask, sliding_window, batch, kv_length, q_len=q_length, q_offset=q_offset
    )
    q_pad = max(_MIN_ROW_LENGTH - q_length, 0)
    kv_target = max(kv_length, _MIN_ROW_LENGTH, q_offset + q_length + q_pad)
    kv_pad = max(kv_target - kv_length, 0)
    if q_pad:
        query = torch.nn.functional.pad(query, (0, 0, 0, q_pad))
        # Padded in the layout the relative-logits patch emits, a transposed [batch, q_len, heads, rel_extent].
        position_bias = torch.nn.functional.pad(position_bias.transpose(1, 2), (0, 0, 0, 0, 0, q_pad)).transpose(1, 2)
    else:
        query = query.contiguous()
    if kv_pad:
        key, value = (torch.nn.functional.pad(t, (0, 0, 0, kv_pad)) for t in (key, value))
    else:
        # The compiled graph guards on strides, and the layers hand over transposed views and copies alike.
        key, value = key.contiguous(), value.contiguous()
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value, position_bias = (
            t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value, position_bias)
        )
    kernel_options = _resolve_kernel_options(query)
    outputs, normalizers = [], []
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        for row, block_mask in enumerate(block_masks):
            out, aux = _compiled_flex(
                query[row : row + 1],
                key[row : row + 1],
                value[row : row + 1],
                score_mod=_relative_score_mod(position_bias[row : row + 1], q_offset=q_offset),
                block_mask=block_mask,
                scale=scaling,
                enable_gqa=key.shape[1] != query.shape[1],
                return_aux=AuxRequest(lse=True),
                kernel_options=kernel_options,
            )
            outputs.append(out)
            normalizers.append(aux.lse)
    out = torch.cat(outputs)[:, :, :q_length]
    lse = torch.cat(normalizers)[:, :, :q_length]
    # A query with no key in reach has lse -inf, so a zero share: it attends to the sink alone, as on the eager path.
    sink_share = torch.sigmoid(lse - sinks.squeeze(-1).float())
    out = (out.float() * sink_share.unsqueeze(-1)).to(query.dtype)
    return out.transpose(1, 2).contiguous(), None


def register_inkling2_relative_flex() -> str:
    if INKLING2_RELATIVE_FLEX not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_mask)
        logger.info(
            f"Registered attention '{INKLING2_RELATIVE_FLEX}': Inkling 2's relative logits and sinks on compiled "
            "block-sparse FlexAttention."
        )
    return INKLING2_RELATIVE_FLEX


def _warmup_calls(model: torch.nn.Module) -> set[_WarmupCall]:
    return {
        _WarmupCall(
            module.num_heads,
            module.num_key_value_heads,
            module.head_dim,
            module.rel_extent,
            module.scaling,
        )
        for module in model.modules()
        if isinstance(module, _ATTENTION_CLASSES) and module.config._attn_implementation == INKLING2_RELATIVE_FLEX
    }


def warm_inkling2_relative_flex_kernels(
    model: torch.nn.Module,
    *,
    dtype: torch.dtype,
    device: torch.device | None = None,
    cp_size: int = 1,
    cp_rank: int = 0,
) -> None:
    """Compile the block-mask graph and, per attention signature of the model, the training and forward-only graphs,
    so no rank compiles one mid-run. Rank-local; the caller fences it."""
    calls = _warmup_calls(model)
    if not calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    for call in sorted(calls, key=str):
        span = max(call.extent, _TILE)
        q_len = 2 * span + 3  # past the relative extent and off the tile edge
        kv_len = q_len * cp_size
        position_ids = torch.cat([torch.arange(span), torch.arange(kv_len - span)]).to(device).unsqueeze(0)
        cp_context = (
            SimpleNamespace(q_offset=cp_rank * q_len, full_position_ids=position_ids, full_attention_mask=None)
            if cp_size > 1
            else None
        )
        for records_grad in (True, False):

            def zeros(*shape, records_grad=records_grad) -> torch.Tensor:
                return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

            out, _ = inkling2_relative_flex_attention(
                None,
                zeros(1, call.heads, q_len, call.head_dim),
                zeros(1, call.kv_heads, kv_len, call.head_dim),
                zeros(1, call.kv_heads, kv_len, call.head_dim),
                None,
                call.scaling,
                # Laid out as the relative-logits patch emits it: the compiled graph guards on the strides.
                position_bias=zeros(1, q_len, call.heads, call.extent).transpose(1, 2),
                sinks=zeros(1, call.heads, q_len, 1),
                position_ids=position_ids,
                cp_context=cp_context,
            )
            if records_grad:
                out.sum().backward()
    logger.info(
        f"Compiled the {INKLING2_RELATIVE_FLEX} FlexAttention kernels of {len(calls)} call(s) (training and "
        "forward-only)"
    )
