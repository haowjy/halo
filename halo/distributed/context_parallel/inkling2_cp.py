"""Context parallelism for Inkling 2 / Inkling-2-Mini on Halo's contiguous sequence chunks.

Ports Megatron Bridge's Inkling-2 CP algorithm (all-gather K/V into global order with local queries,
and ``W - 1`` left-halo exchange for the depthwise causal short convolutions) onto Halo's contiguous
``UlyssesModel`` sequence chunks so chunked GRPO log-probs and FSDP work without changing chunk bounds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

INKLING2_CP_CTX_ATTR = "_halo_inkling2_cp_context"


@dataclass(frozen=True)
class Inkling2CPContext:
    """Per-forward CP metadata attached to ``local_position_ids`` (survives reentrant checkpointing)."""

    cp_rank: int
    cp_size: int
    cp_group: dist.ProcessGroup | None
    full_position_ids: torch.Tensor
    full_attention_mask: torch.Tensor | None
    q_offset: int


def attach_inkling2_cp_context(
    local_position_ids: torch.Tensor,
    *,
    cp_rank: int,
    cp_size: int,
    cp_group: dist.ProcessGroup | None,
    full_position_ids: torch.Tensor,
    full_attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    q_offset = cp_rank * local_position_ids.shape[1]
    setattr(
        local_position_ids,
        INKLING2_CP_CTX_ATTR,
        Inkling2CPContext(
            cp_rank=cp_rank,
            cp_size=cp_size,
            cp_group=cp_group,
            full_position_ids=full_position_ids,
            full_attention_mask=full_attention_mask,
            q_offset=q_offset,
        ),
    )
    return local_position_ids


def get_inkling2_cp_context(position_ids: torch.Tensor | None) -> Inkling2CPContext | None:
    if position_ids is None:
        return None
    return getattr(position_ids, INKLING2_CP_CTX_ATTR, None)


class _AllGatherSeq(torch.autograd.Function):
    """Differentiable all-gather along ``dim`` across ``group``; backward reduce-scatters."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, group: dist.ProcessGroup, dim: int) -> torch.Tensor:
        ctx.group = group
        ctx.dim = dim
        ctx.cp_size = dist.get_world_size(group)
        if ctx.cp_size == 1:
            return x
        x_contig = x.contiguous()
        gathered = [torch.empty_like(x_contig) for _ in range(ctx.cp_size)]
        dist.all_gather(gathered, x_contig, group=group)
        return torch.cat(gathered, dim=dim)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.cp_size == 1:
            return grad_output, None, None
        chunks = [c.contiguous() for c in grad_output.chunk(ctx.cp_size, dim=ctx.dim)]
        local_grad = torch.empty_like(chunks[0])
        dist.reduce_scatter(local_grad, chunks, op=dist.ReduceOp.SUM, group=ctx.group)
        return local_grad, None, None


class _HaloLeft(torch.autograd.Function):
    """Differentiable left-halo exchange of the last ``halo_len`` tokens from rank ``r - 1`` on ``[B, C, S]``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, halo_len: int, group: dist.ProcessGroup) -> torch.Tensor:
        ctx.group = group
        ctx.halo_len = halo_len
        ctx.cp_size = dist.get_world_size(group)
        ctx.cp_rank = dist.get_rank(group)
        ctx.x_shape = x.shape
        if halo_len <= 0 or ctx.cp_size == 1:
            return x.new_zeros((x.shape[0], x.shape[1], halo_len))
        if x.shape[-1] < halo_len:
            raise ValueError(f"CP local chunk length ({x.shape[-1]}) must be >= conv halo ({halo_len}).")
        tail = x[:, :, -halo_len:].contiguous()
        gathered = [torch.empty_like(tail) for _ in range(ctx.cp_size)]
        dist.all_gather(gathered, tail, group=group)
        if ctx.cp_rank == 0:
            return torch.zeros_like(tail)
        return gathered[ctx.cp_rank - 1]

    @staticmethod
    def backward(ctx, grad_halo: torch.Tensor):
        grad_x = grad_halo.new_zeros(ctx.x_shape)
        if ctx.halo_len <= 0 or ctx.cp_size == 1:
            return grad_x, None, None
        grad_contig = grad_halo.contiguous()
        gathered = [torch.empty_like(grad_contig) for _ in range(ctx.cp_size)]
        dist.all_gather(gathered, grad_contig, group=ctx.group)
        if ctx.cp_rank < ctx.cp_size - 1:
            grad_x[:, :, -ctx.halo_len :] = gathered[ctx.cp_rank + 1]
        return grad_x, None, None


def cp_all_gather_seq(x: torch.Tensor, group: dist.ProcessGroup | None, dim: int) -> torch.Tensor:
    if group is None or dist.get_world_size(group) == 1:
        return x
    return _AllGatherSeq.apply(x, group, dim)


def cp_halo_left(x: torch.Tensor, halo_len: int, group: dist.ProcessGroup | None) -> torch.Tensor:
    if group is None or dist.get_world_size(group) == 1:
        return x.new_zeros((x.shape[0], x.shape[1], halo_len))
    return _HaloLeft.apply(x, halo_len, group)


class _AllReduceSumScaled(torch.autograd.Function):
    """Differentiable all-reduce sum across a CP group; backward scales by ``scale_grad`` (e.g. ``cp_size`` for FSDP)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, group: dist.ProcessGroup, scale_grad: float) -> torch.Tensor:
        ctx.scale_grad = scale_grad
        out = x.contiguous().clone()
        dist.all_reduce(out, op=dist.ReduceOp.SUM, group=group)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.scale_grad == 1.0:
            return grad_output, None, None
        return grad_output * ctx.scale_grad, None, None


def cp_all_reduce_sum(x: torch.Tensor, group: dist.ProcessGroup | None, *, scale_grad: float = 1.0) -> torch.Tensor:
    if group is None or dist.get_world_size(group) == 1:
        return x
    return _AllReduceSumScaled.apply(x, group, scale_grad)


def _extended_seq_idx(
    cp_ctx: Inkling2CPContext,
    batch_size: int,
    local_seq_len: int,
    halo_len: int,
    device: torch.device,
    seq_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return ``[B, halo_len + local_seq_len]`` int32 document IDs for the halo + local chunk."""
    if seq_idx is not None:
        full_seq_idx = seq_idx.to(device=device, dtype=torch.int32)
        if full_seq_idx.shape[1] == local_seq_len and cp_ctx.cp_group is not None:
            gathered = [torch.empty_like(full_seq_idx) for _ in range(cp_ctx.cp_size)]
            dist.all_gather(gathered, full_seq_idx.contiguous(), group=cp_ctx.cp_group)
            full_seq_idx = torch.cat(gathered, dim=1)
    else:
        pos = cp_ctx.full_position_ids.to(device=device)
        if pos.shape[0] == 1 and batch_size > 1:
            pos = pos.expand(batch_size, -1)
        full_seq_idx = (pos == 0).to(torch.int32).cumsum(dim=-1)
    start = cp_ctx.q_offset
    end = start + local_seq_len
    if start >= halo_len:
        return full_seq_idx[:, start - halo_len : end].contiguous()
    pad_len = halo_len - start
    pad = torch.full((batch_size, pad_len), -1, dtype=torch.int32, device=device)
    return torch.cat([pad, full_seq_idx[:, :end]], dim=1).contiguous()


def _causal_conv1d_fallback(
    extended: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    seq_idx: torch.Tensor,
    kernel_size: int,
) -> torch.Tensor:
    """Exact depthwise causal conv1d on ``extended`` ``[B, C, halo + S]`` respecting ``seq_idx``."""
    # windows: [B, C, S, W] where index 0 is oldest (t - (W-1)), index W-1 is current (t)
    windows = extended.unfold(-1, kernel_size, 1)
    win_seq = seq_idx.unfold(-1, kernel_size, 1)
    cur_seq = seq_idx[:, kernel_size - 1 :].unsqueeze(-1)
    mask = (win_seq == cur_seq).to(windows.dtype).unsqueeze(1)
    out = (windows * mask * weight.unsqueeze(0).unsqueeze(2)).sum(dim=-1)
    if bias is not None:
        out = out + bias.view(1, -1, 1)
    return out


class Inkling2ShortConvCP(nn.Module):
    """Halo-exchanging wrapper for Inkling 2's static and dynamic causal short convolutions."""

    HF_MODULE_NAMES = (
        "Inkling2ShortConvolution",
        "Inkling2DynamicShortConvolution",
        "Inkling2LoopShortConvolution",
        "Inkling2LoopDynamicShortConvolution",
    )

    def __init__(self, original_conv: nn.Module, cp_group: dist.ProcessGroup, cp_size: int):
        super().__init__()
        # Kept under `original_attention` so Halo's `strip_cp_attention_level` strips it identically on save/load.
        self.original_attention = original_conv
        self.cp_group = cp_group
        self.cp_size = cp_size
        self._is_dynamic = hasattr(original_conv, "weight_proj")

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "original_attention" or "original_attention" not in self.__dict__.get("_modules", {}):
                raise
            return getattr(self.original_attention, name)

    def extra_repr(self) -> str:
        return f"cp_size={self.cp_size}, dynamic={self._is_dynamic}, kernel={self.original_attention.conv_kernel_size}"

    def forward(
        self,
        hidden_states: torch.Tensor,
        dynamic_input: torch.Tensor | None = None,
        cache=None,
        conv_mask: torch.Tensor | None = None,
        cache_offset: int = 0,
        **kwargs,
    ):
        cp_ctx = get_inkling2_cp_context(kwargs.get("position_ids"))
        if cache is not None or cp_ctx is None or cp_ctx.cp_size == 1:
            return self.original_attention(
                hidden_states,
                dynamic_input=dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )

        conv = self.original_attention
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        kernel_size = conv.conv_kernel_size
        halo_len = kernel_size - 1

        masked = inkling2_loop_modeling.apply_mask_to_padding_states(hidden_states.float(), conv_mask)
        x = masked.transpose(1, 2)  # [B, C, S_local]
        halo = cp_halo_left(x, halo_len, cp_ctx.cp_group)
        extended = torch.cat([halo, x], dim=-1)  # [B, C, halo_len + S_local]
        ext_seq_idx = _extended_seq_idx(
            cp_ctx, batch_size, seq_len, halo_len, hidden_states.device, kwargs.get("seq_idx")
        )

        if self._is_dynamic:
            dynamic_weights = conv.weight_proj(dynamic_input).float()
            dynamic_weights = dynamic_weights.view(batch_size, seq_len, conv.num_heads, 1, kernel_size)
            weights = conv.static_weight.float().T.view(conv.num_heads, -1, kernel_size) + dynamic_weights
            windows = extended.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
            windows = windows.reshape(batch_size, seq_len, conv.num_heads, -1, kernel_size)
            win_seq = ext_seq_idx.unfold(-1, kernel_size, 1).flip(-1)
            local_seq = ext_seq_idx[:, halo_len:]
            windows = windows * (win_seq == local_seq[..., None])[:, :, None, None, :]
            out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
            out = (out + hidden_states.float()) / math.sqrt(2 * kernel_size + 1)
            return out.to(input_dtype)

        weight = conv.conv1d.weight.squeeze(1).float()
        bias = conv.conv1d.bias.float() if conv.conv1d.bias is not None else None
        if extended.is_cuda and getattr(inkling2_loop_modeling, "causal_conv1d_fn", None) is not None:
            conv_out = inkling2_loop_modeling.causal_conv1d_fn(
                extended, weight, bias, seq_idx=ext_seq_idx
            )[:, :, -seq_len:]
        else:
            conv_out = _causal_conv1d_fallback(extended, weight, bias, ext_seq_idx, kernel_size)
        out = (conv_out.transpose(1, 2) + hidden_states.float()) / math.sqrt(kernel_size + 1)
        return out.to(dtype=input_dtype)


class Inkling2AllGatherAttentionCP(nn.Module):
    """All-gather-K/V context-parallel wrapper for Inkling 2 / Inkling-2-Mini attention layers."""

    HF_MODULE_NAMES = (
        "Inkling2SlidingAttention",
        "Inkling2FullAttention",
        "Inkling2LoopSlidingAttention",
        "Inkling2LoopFullAttention",
    )
    REQUIRES_FLASH_ATTN_LABEL = False
    REQUIRES_HEAD_DIVISIBILITY = False

    def __init__(self, original_attention: nn.Module, cp_group: dist.ProcessGroup, cp_size: int):
        super().__init__()
        self.original_attention = original_attention
        self.cp_group = cp_group
        self.cp_size = cp_size

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "original_attention" or "original_attention" not in self.__dict__.get("_modules", {}):
                raise
            return getattr(self.original_attention, name)

    @staticmethod
    def _resolve_num_kv_heads(attention_module: nn.Module) -> int:
        config = attention_module.config
        return int(getattr(config, "num_key_value_heads", config.num_attention_heads))

    def extra_repr(self) -> str:
        return f"cp_size={self.cp_size}, sliding_window={getattr(self.original_attention, 'sliding_window', None)}"

    def forward(
        self,
        hidden_states: torch.Tensor,
        *args,
        attention_mask: torch.Tensor | None = None,
        relative_distance: torch.Tensor | None = None,
        conv_mask: torch.Tensor | None = None,
        cache=None,
        cache_offset: int = 0,
        key_hidden_states: torch.Tensor | None = None,
        value_hidden_states: torch.Tensor | None = None,
        **kwargs,
    ):
        cp_ctx = get_inkling2_cp_context(kwargs.get("position_ids"))
        if cache is not None or cp_ctx is None or cp_ctx.cp_size == 1:
            if key_hidden_states is not None or value_hidden_states is not None:
                return self.original_attention(
                    hidden_states,
                    key_hidden_states=key_hidden_states,
                    value_hidden_states=value_hidden_states,
                    attention_mask=attention_mask,
                    relative_distance=relative_distance,
                    conv_mask=conv_mask,
                    cache=cache,
                    cache_offset=cache_offset,
                    **kwargs,
                )
            return self.original_attention(
                hidden_states,
                *args,
                attention_mask=attention_mask,
                relative_distance=relative_distance,
                conv_mask=conv_mask,
                cache=cache,
                cache_offset=cache_offset,
                **kwargs,
            )

        orig = self.original_attention
        key_in = hidden_states if key_hidden_states is None else key_hidden_states
        val_in = hidden_states if value_hidden_states is None else value_hidden_states
        input_shape = hidden_states.shape[:-1]

        query_states = orig.q_proj(hidden_states, kwargs["position_ids"])
        key_states = orig.k_proj(key_in, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
        value_states = orig.v_proj(val_in, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)

        # All-gather K and V along sequence axis (dim=2) into global order; backward reduce-scatters.
        key_states = cp_all_gather_seq(key_states, cp_ctx.cp_group, dim=2)
        value_states = cp_all_gather_seq(value_states, cp_ctx.cp_group, dim=2)

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            orig.config._attn_implementation, inkling2_modeling.eager_attention_forward
        )
        position_bias = orig.relative_position_bias(hidden_states, relative_distance, kwargs["position_ids"])
        sinks = orig.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)
        attn_output, attn_weights = attention_interface(
            orig,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else orig.attention_dropout,
            scaling=orig.scaling,
            sliding_window=orig.sliding_window,
            position_bias=position_bias,
            sinks=sinks,
            cp_context=cp_ctx,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = orig.o_proj(attn_output, hidden_states)
        return attn_output, attn_weights
