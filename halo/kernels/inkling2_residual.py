"""Fused attention residual and message gate kernels for Inkling 2."""

from __future__ import annotations

import math
from functools import cache

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

from halo.env import env_flag

# ``HALO_INKLING2_FUSED_RESIDUAL=0`` falls back to eager matmuls / ops on CUDA too.
_FUSED_RESIDUAL_ENABLED = env_flag("HALO_INKLING2_FUSED_RESIDUAL", True)

_NORM_H_BLOCK = 256
_MIX_BLOCK = 1024


@cache
def supports_fused_inkling2_residual(device: torch.device) -> bool:
    return _FUSED_RESIDUAL_ENABLED and device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8


def _as_contiguous_last(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def block_attention_residual_eager(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    query: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """``[B, T, Q, H]`` fp32 attention over ``[block_states, partial_block_states]`` after unweighted RMSNorm."""
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    hidden_size = stacked_states.shape[-1]
    stacked_states = stacked_states * torch.rsqrt(stacked_states.square().mean(-1, keepdim=True) + eps)
    weights = (stacked_states @ query.float().T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


@triton.jit(do_not_specialize=["n_tokens", "save_state"])
def _block_attn_res_fwd_q1_kernel(
    block_ptr,
    partial_ptr,
    query_ptr,
    out_ptr,
    inv_rms_ptr,
    weights_ptr,
    n_tokens,
    width,
    stride_bt,
    stride_bk,
    stride_pt,
    eps,
    inv_sqrt_h,
    save_state,
    K: tl.constexpr,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    H_BLOCK: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= n_tokens:
        return
    n_idx = tl.arange(0, N_PAD)
    in_n = n_idx < N
    sq = tl.zeros((N_PAD,), dtype=tl.float32)
    dot = tl.zeros((N_PAD,), dtype=tl.float32)
    b_base = block_ptr + t * stride_bt
    p_base = partial_ptr + t * stride_pt
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        q_v = tl.load(query_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
        for k in tl.static_range(K):
            x = tl.load(b_base + k * stride_bk + cols, mask=in_col, other=0.0).to(tl.float32)
            sq = tl.where(n_idx == k, sq + tl.sum(x * x, axis=0), sq)
            dot = tl.where(n_idx == k, dot + tl.sum(x * q_v, axis=0), dot)
        xp = tl.load(p_base + cols, mask=in_col, other=0.0).to(tl.float32)
        sq = tl.where(n_idx == K, sq + tl.sum(xp * xp, axis=0), sq)
        dot = tl.where(n_idx == K, dot + tl.sum(xp * q_v, axis=0), dot)

    r = tl.where(in_n, tl.rsqrt(sq / width + eps), 0.0)
    logits = tl.where(in_n, dot * (r * inv_sqrt_h), -float("inf"))
    max_l = tl.max(logits, axis=0)
    exp_l = tl.where(in_n, tl.exp(logits - max_l), 0.0)
    w = exp_l / tl.sum(exp_l, axis=0)
    wr = w * r
    if save_state != 0:
        tl.store(inv_rms_ptr + t * N + n_idx, r, mask=in_n)
        tl.store(weights_ptr + t * N + n_idx, w, mask=in_n)

    out_base = out_ptr + t * width
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        acc = tl.zeros((H_BLOCK,), dtype=tl.float32)
        for k in tl.static_range(K):
            wr_k = tl.sum(tl.where(n_idx == k, wr, 0.0), axis=0)
            x = tl.load(b_base + k * stride_bk + cols, mask=in_col, other=0.0).to(tl.float32)
            acc += wr_k * x
        wr_p = tl.sum(tl.where(n_idx == K, wr, 0.0), axis=0)
        xp = tl.load(p_base + cols, mask=in_col, other=0.0).to(tl.float32)
        acc += wr_p * xp
        tl.store(out_base + cols, acc, mask=in_col)


@triton.jit(do_not_specialize=["n_tokens", "need_block", "need_partial", "save_beta"])
def _block_attn_res_bwd_q1_kernel(
    grad_out_ptr,
    block_ptr,
    partial_ptr,
    query_ptr,
    inv_rms_ptr,
    weights_ptr,
    dblock_ptr,
    dpartial_ptr,
    beta_r_ptr,
    n_tokens,
    width,
    stride_bt,
    stride_bk,
    stride_pt,
    inv_sqrt_h,
    need_block,
    need_partial,
    save_beta,
    K: tl.constexpr,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    H_BLOCK: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= n_tokens:
        return
    n_idx = tl.arange(0, N_PAD)
    in_n = n_idx < N
    r = tl.load(inv_rms_ptr + t * N + n_idx, mask=in_n, other=0.0)
    w = tl.load(weights_ptr + t * N + n_idx, mask=in_n, other=0.0)
    dot_gx = tl.zeros((N_PAD,), dtype=tl.float32)
    dot_qx = tl.zeros((N_PAD,), dtype=tl.float32)
    b_base = block_ptr + t * stride_bt
    p_base = partial_ptr + t * stride_pt
    g_base = grad_out_ptr + t * width
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        g_v = tl.load(g_base + cols, mask=in_col, other=0.0).to(tl.float32)
        q_v = tl.load(query_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
        for k in tl.static_range(K):
            x = tl.load(b_base + k * stride_bk + cols, mask=in_col, other=0.0).to(tl.float32)
            dot_gx = tl.where(n_idx == k, dot_gx + tl.sum(x * g_v, axis=0), dot_gx)
            dot_qx = tl.where(n_idx == k, dot_qx + tl.sum(x * q_v, axis=0), dot_qx)
        xp = tl.load(p_base + cols, mask=in_col, other=0.0).to(tl.float32)
        dot_gx = tl.where(n_idx == K, dot_gx + tl.sum(xp * g_v, axis=0), dot_gx)
        dot_qx = tl.where(n_idx == K, dot_qx + tl.sum(xp * q_v, axis=0), dot_qx)

    dw = r * dot_gx
    c = tl.sum(w * dw, axis=0)
    beta = tl.where(in_n, w * (dw - c) * inv_sqrt_h, 0.0)
    if save_beta != 0:
        tl.store(beta_r_ptr + t * N + n_idx, beta * r, mask=in_n)
    if (need_block == 0) & (need_partial == 0):
        return

    norm_coeff = (r * r / width) * (w * dw + beta * (r * dot_qx))
    rw = r * w
    rb = r * beta
    db_base = dblock_ptr + t * (K * width)
    dp_base = dpartial_ptr + t * width
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        g_v = tl.load(g_base + cols, mask=in_col, other=0.0).to(tl.float32)
        q_v = tl.load(query_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
        if need_block != 0:
            for k in tl.static_range(K):
                rw_k = tl.sum(tl.where(n_idx == k, rw, 0.0), axis=0)
                rb_k = tl.sum(tl.where(n_idx == k, rb, 0.0), axis=0)
                nc_k = tl.sum(tl.where(n_idx == k, norm_coeff, 0.0), axis=0)
                x = tl.load(b_base + k * stride_bk + cols, mask=in_col, other=0.0).to(tl.float32)
                tl.store(db_base + k * width + cols, rw_k * g_v + rb_k * q_v - nc_k * x, mask=in_col)
        if need_partial != 0:
            rw_p = tl.sum(tl.where(n_idx == K, rw, 0.0), axis=0)
            rb_p = tl.sum(tl.where(n_idx == K, rb, 0.0), axis=0)
            nc_p = tl.sum(tl.where(n_idx == K, norm_coeff, 0.0), axis=0)
            xp = tl.load(p_base + cols, mask=in_col, other=0.0).to(tl.float32)
            tl.store(dp_base + cols, rw_p * g_v + rb_p * q_v - nc_p * xp, mask=in_col)


@triton.jit(do_not_specialize=["n_tokens", "save_state"])
def _block_attn_res_fwd_kernel(
    block_ptr,
    partial_ptr,
    query_ptr,
    out_ptr,
    inv_rms_ptr,
    weights_ptr,
    n_tokens,
    width,
    stride_bt,
    stride_bk,
    stride_pt,
    eps,
    inv_sqrt_h,
    save_state,
    K: tl.constexpr,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    H_BLOCK: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= n_tokens:
        return
    n = tl.arange(0, N_PAD)
    q = tl.arange(0, Q_PAD)
    in_n = n < N
    in_q = q < Q
    sq = tl.zeros((N_PAD,), dtype=tl.float32)
    dot_xq = tl.zeros((N_PAD, Q_PAD), dtype=tl.float32)
    b_base = block_ptr + t * stride_bt
    p_base = partial_ptr + t * stride_pt
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        for k in tl.static_range(K):
            x = tl.load(b_base + k * stride_bk + cols, mask=in_col, other=0.0).to(tl.float32)
            sq = tl.where(n == k, sq + tl.sum(x * x, axis=0), sq)
            for qi in tl.static_range(Q):
                q_row = tl.load(query_ptr + qi * width + cols, mask=in_col, other=0.0).to(tl.float32)
                d_kq = tl.sum(x * q_row, axis=0)
                dot_xq = tl.where((n[:, None] == k) & (q[None, :] == qi), dot_xq + d_kq, dot_xq)
        xp = tl.load(p_base + cols, mask=in_col, other=0.0).to(tl.float32)
        sq = tl.where(n == K, sq + tl.sum(xp * xp, axis=0), sq)
        for qi in tl.static_range(Q):
            q_row = tl.load(query_ptr + qi * width + cols, mask=in_col, other=0.0).to(tl.float32)
            d_pq = tl.sum(xp * q_row, axis=0)
            dot_xq = tl.where((n[:, None] == K) & (q[None, :] == qi), dot_xq + d_pq, dot_xq)

    r = tl.where(in_n, tl.rsqrt(sq / width + eps), 0.0)
    logits = tl.where(in_n[:, None], dot_xq * (r[:, None] * inv_sqrt_h), -float("inf"))
    max_l = tl.max(logits, axis=0)
    exp_l = tl.where(in_n[:, None], tl.exp(logits - max_l[None, :]), 0.0)
    w = tl.where(in_n[:, None] & in_q[None, :], exp_l / tl.sum(exp_l, axis=0)[None, :], 0.0)
    wr = w * r[:, None]

    if save_state != 0:
        tl.store(inv_rms_ptr + t * N + n, r, mask=in_n)
        tl.store(weights_ptr + t * (N * Q) + n[:, None] * Q + q[None, :], w, mask=in_n[:, None] & in_q[None, :])

    out_base = out_ptr + t * (Q * width)
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        for qi in tl.static_range(Q):
            wr_q = tl.sum(tl.where(q[None, :] == qi, wr, 0.0), axis=1)
            acc = tl.zeros((H_BLOCK,), dtype=tl.float32)
            for k in tl.static_range(K):
                wr_kq = tl.sum(tl.where(n == k, wr_q, 0.0), axis=0)
                x = tl.load(b_base + k * stride_bk + cols, mask=in_col, other=0.0).to(tl.float32)
                acc += wr_kq * x
            wr_pq = tl.sum(tl.where(n == K, wr_q, 0.0), axis=0)
            xp = tl.load(p_base + cols, mask=in_col, other=0.0).to(tl.float32)
            acc += wr_pq * xp
            tl.store(out_base + qi * width + cols, acc, mask=in_col)


@triton.jit(do_not_specialize=["n_tokens", "need_block", "need_partial", "save_beta"])
def _block_attn_res_bwd_x_kernel(
    grad_out_ptr,
    block_ptr,
    partial_ptr,
    query_ptr,
    inv_rms_ptr,
    weights_ptr,
    dblock_ptr,
    dpartial_ptr,
    beta_r_ptr,
    n_tokens,
    width,
    stride_bt,
    stride_bk,
    stride_pt,
    inv_sqrt_h,
    need_block,
    need_partial,
    save_beta,
    K: tl.constexpr,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    H_BLOCK: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= n_tokens:
        return
    n = tl.arange(0, N_PAD)
    q = tl.arange(0, Q_PAD)
    in_n = n < N
    in_q = q < Q
    r = tl.load(inv_rms_ptr + t * N + n, mask=in_n, other=0.0)
    w = tl.load(
        weights_ptr + t * (N * Q) + n[:, None] * Q + q[None, :],
        mask=in_n[:, None] & in_q[None, :],
        other=0.0,
    )

    dot_gx = tl.zeros((N_PAD, Q_PAD), dtype=tl.float32)
    dot_qx = tl.zeros((N_PAD, Q_PAD), dtype=tl.float32)
    b_base = block_ptr + t * stride_bt
    p_base = partial_ptr + t * stride_pt
    g_base = grad_out_ptr + t * (Q * width)
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        for k in tl.static_range(K):
            x = tl.load(b_base + k * stride_bk + cols, mask=in_col, other=0.0).to(tl.float32)
            for qi in tl.static_range(Q):
                g_row = tl.load(g_base + qi * width + cols, mask=in_col, other=0.0).to(tl.float32)
                q_row = tl.load(query_ptr + qi * width + cols, mask=in_col, other=0.0).to(tl.float32)
                mask_kq = (n[:, None] == k) & (q[None, :] == qi)
                dot_gx = tl.where(mask_kq, dot_gx + tl.sum(x * g_row, axis=0), dot_gx)
                dot_qx = tl.where(mask_kq, dot_qx + tl.sum(x * q_row, axis=0), dot_qx)
        xp = tl.load(p_base + cols, mask=in_col, other=0.0).to(tl.float32)
        for qi in tl.static_range(Q):
            g_row = tl.load(g_base + qi * width + cols, mask=in_col, other=0.0).to(tl.float32)
            q_row = tl.load(query_ptr + qi * width + cols, mask=in_col, other=0.0).to(tl.float32)
            mask_pq = (n[:, None] == K) & (q[None, :] == qi)
            dot_gx = tl.where(mask_pq, dot_gx + tl.sum(xp * g_row, axis=0), dot_gx)
            dot_qx = tl.where(mask_pq, dot_qx + tl.sum(xp * q_row, axis=0), dot_qx)

    dw = r[:, None] * dot_gx
    c = tl.sum(w * dw, axis=0)
    beta = tl.where(in_n[:, None] & in_q[None, :], w * (dw - c[None, :]) * inv_sqrt_h, 0.0)
    if save_beta != 0:
        tl.store(
            beta_r_ptr + t * (N * Q) + n[:, None] * Q + q[None, :],
            beta * r[:, None],
            mask=in_n[:, None] & in_q[None, :],
        )
    if (need_block == 0) & (need_partial == 0):
        return

    dot_ds_s = tl.sum(w * dw + beta * (r[:, None] * dot_qx), axis=1)
    norm_coeff = (r * r / width) * dot_ds_s
    db_base = dblock_ptr + t * (K * width)
    dp_base = dpartial_ptr + t * width
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        if need_block != 0:
            for k in tl.static_range(K):
                w_k = tl.sum(tl.where(n[:, None] == k, w, 0.0), axis=0)
                b_k = tl.sum(tl.where(n[:, None] == k, beta, 0.0), axis=0)
                ds_k = tl.zeros((H_BLOCK,), dtype=tl.float32)
                for qi in tl.static_range(Q):
                    w_kq = tl.sum(tl.where(q == qi, w_k, 0.0), axis=0)
                    b_kq = tl.sum(tl.where(q == qi, b_k, 0.0), axis=0)
                    g_row = tl.load(g_base + qi * width + cols, mask=in_col, other=0.0).to(tl.float32)
                    q_row = tl.load(query_ptr + qi * width + cols, mask=in_col, other=0.0).to(tl.float32)
                    ds_k += w_kq * g_row + b_kq * q_row
                r_k = tl.sum(tl.where(n == k, r, 0.0), axis=0)
                nc_k = tl.sum(tl.where(n == k, norm_coeff, 0.0), axis=0)
                x = tl.load(b_base + k * stride_bk + cols, mask=in_col, other=0.0).to(tl.float32)
                tl.store(db_base + k * width + cols, r_k * ds_k - nc_k * x, mask=in_col)
        if need_partial != 0:
            w_p = tl.sum(tl.where(n[:, None] == K, w, 0.0), axis=0)
            b_p = tl.sum(tl.where(n[:, None] == K, beta, 0.0), axis=0)
            ds_p = tl.zeros((H_BLOCK,), dtype=tl.float32)
            for qi in tl.static_range(Q):
                w_pq = tl.sum(tl.where(q == qi, w_p, 0.0), axis=0)
                b_pq = tl.sum(tl.where(q == qi, b_p, 0.0), axis=0)
                g_row = tl.load(g_base + qi * width + cols, mask=in_col, other=0.0).to(tl.float32)
                q_row = tl.load(query_ptr + qi * width + cols, mask=in_col, other=0.0).to(tl.float32)
                ds_p += w_pq * g_row + b_pq * q_row
            r_p = tl.sum(tl.where(n == K, r, 0.0), axis=0)
            nc_p = tl.sum(tl.where(n == K, norm_coeff, 0.0), axis=0)
            xp = tl.load(p_base + cols, mask=in_col, other=0.0).to(tl.float32)
            tl.store(dp_base + cols, r_p * ds_p - nc_p * xp, mask=in_col)


def _res_tile(k_blocks: int, n_queries: int, width: int) -> dict:
    n_states = k_blocks + 1
    n_pad = max(triton.next_power_of_2(n_states), 2)
    if n_queries == 1:
        h_block = 2048 if width > 1024 else max(64, triton.next_power_of_2(width))
        return {"K": k_blocks, "N": n_states, "N_PAD": n_pad, "H_BLOCK": h_block, "num_warps": 8}
    q_pad = max(triton.next_power_of_2(n_queries), 2)
    h_block = 1024 if width > 512 else max(64, triton.next_power_of_2(width))
    return {
        "K": k_blocks,
        "N": n_states,
        "N_PAD": n_pad,
        "Q": n_queries,
        "Q_PAD": q_pad,
        "H_BLOCK": h_block,
        "num_warps": 8,
    }


class _BlockAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        query: torch.Tensor,
        eps: float,
        save_state: bool,
    ) -> torch.Tensor:
        block_c = _as_contiguous_last(block_states)
        partial_c = _as_contiguous_last(partial_block_states)
        query_c = query.contiguous()
        lead_shape = partial_c.shape[:-1]
        hidden_size = partial_c.shape[-1]
        k_blocks = block_c.shape[-2]
        n_states = k_blocks + 1
        n_queries = query_c.shape[0]
        n_tokens = partial_c.numel() // hidden_size
        block_3d = block_c.reshape(n_tokens, k_blocks, hidden_size)
        partial_2d = partial_c.reshape(n_tokens, hidden_size)
        out = torch.empty((n_tokens, n_queries, hidden_size), device=partial_c.device, dtype=torch.float32)
        inv_rms = (
            torch.empty((n_tokens, n_states), device=partial_c.device, dtype=torch.float32) if save_state else out
        )
        weights = (
            torch.empty((n_tokens, n_states, n_queries), device=partial_c.device, dtype=torch.float32)
            if save_state
            else out
        )
        if n_tokens > 0:
            tile = _res_tile(k_blocks, n_queries, hidden_size)
            kernel = _block_attn_res_fwd_q1_kernel if n_queries == 1 else _block_attn_res_fwd_kernel
            kernel[(n_tokens,)](
                block_3d,
                partial_2d,
                query_c,
                out,
                inv_rms,
                weights,
                n_tokens,
                hidden_size,
                block_3d.stride(0),
                block_3d.stride(1),
                partial_2d.stride(0),
                eps,
                1.0 / math.sqrt(hidden_size),
                save_state=int(save_state),
                **tile,
            )
        ctx.save_for_backward(block_3d, partial_2d, query_c, inv_rms, weights)
        ctx.lead_shape = lead_shape
        ctx.block_shape = block_states.shape
        ctx.partial_shape = partial_block_states.shape
        ctx.query_dtype = query.dtype
        return out.view(*lead_shape, n_queries, hidden_size)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        block_3d, partial_2d, query_c, inv_rms, weights = ctx.saved_tensors
        need_block, need_partial, need_query, _, _ = ctx.needs_input_grad
        n_tokens, k_blocks, hidden_size = block_3d.shape
        n_states = k_blocks + 1
        n_queries = query_c.shape[0]
        grad_3d = grad_out.contiguous().reshape(n_tokens, n_queries, hidden_size)
        dblock = (
            torch.empty((n_tokens, k_blocks, hidden_size), device=block_3d.device, dtype=block_3d.dtype)
            if need_block
            else block_3d
        )
        dpartial = (
            torch.empty((n_tokens, hidden_size), device=partial_2d.device, dtype=partial_2d.dtype)
            if need_partial
            else partial_2d
        )
        beta_r = (
            torch.empty((n_tokens, n_states, n_queries), device=partial_2d.device, dtype=torch.float32)
            if need_query
            else inv_rms
        )
        tile = _res_tile(k_blocks, n_queries, hidden_size)
        if n_tokens > 0 and (need_block or need_partial or need_query):
            kernel = _block_attn_res_bwd_q1_kernel if n_queries == 1 else _block_attn_res_bwd_x_kernel
            kernel[(n_tokens,)](
                grad_3d,
                block_3d,
                partial_2d,
                query_c,
                inv_rms,
                weights,
                dblock,
                dpartial,
                beta_r,
                n_tokens,
                hidden_size,
                block_3d.stride(0),
                block_3d.stride(1),
                partial_2d.stride(0),
                1.0 / math.sqrt(hidden_size),
                need_block=int(need_block),
                need_partial=int(need_partial),
                save_beta=int(need_query),
                **tile,
            )
        dquery = None
        if need_query:
            if n_tokens > 0:
                dq_f32 = beta_r[:, k_blocks, :].transpose(0, 1) @ partial_2d.float()
                for k in range(k_blocks):
                    dq_f32.addmm_(beta_r[:, k, :].transpose(0, 1), block_3d[:, k, :].float())
            else:
                dq_f32 = torch.zeros((n_queries, hidden_size), device=query_c.device, dtype=torch.float32)
            dquery = dq_f32.to(ctx.query_dtype)
        return (
            dblock.view(ctx.block_shape) if need_block else None,
            dpartial.view(ctx.partial_shape) if need_partial else None,
            dquery,
            None,
            None,
        )


@torch.compiler.disable
def block_attention_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    query: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """``[..., Q, H]`` fp32 block/message attention residual, fused in Triton on CUDA."""
    if not (
        supports_fused_inkling2_residual(partial_block_states.device)
        # The replayed matmuls below must honor autocast's lower-precision matmul semantics.
        and not torch.is_autocast_enabled(partial_block_states.device.type)
        and 0 < block_states.shape[-2] <= 16
        and query.shape[0] in (1, 3, 4)
    ):
        return block_attention_residual_eager(block_states, partial_block_states, query, eps)
    save_state = torch.is_grad_enabled() and any(t.requires_grad for t in (block_states, partial_block_states, query))
    return _BlockAttentionResidual.apply(block_states, partial_block_states, query, eps, save_state)


@triton.jit(do_not_specialize=["n_tokens", "save_state"])
def _dual_rms_norm_cat_fwd_kernel(
    h_ptr,
    m_ptr,
    out_ptr,
    inv_rms_h_ptr,
    inv_rms_m_ptr,
    n_tokens,
    width,
    eps,
    save_state,
    H_BLOCK: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= n_tokens:
        return
    sq_h = tl.zeros((H_BLOCK,), dtype=tl.float32)
    sq_m = tl.zeros((H_BLOCK,), dtype=tl.float32)
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        h = tl.load(h_ptr + t * width + cols, mask=in_col, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + t * width + cols, mask=in_col, other=0.0).to(tl.float32)
        sq_h += h * h
        sq_m += m * m
    rh = tl.rsqrt(tl.sum(sq_h, axis=0) / width + eps)
    rm = tl.rsqrt(tl.sum(sq_m, axis=0) / width + eps)
    if save_state != 0:
        tl.store(inv_rms_h_ptr + t, rh)
        tl.store(inv_rms_m_ptr + t, rm)
    out_row = t * (2 * width)
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        h = tl.load(h_ptr + t * width + cols, mask=in_col, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + t * width + cols, mask=in_col, other=0.0).to(tl.float32)
        tl.store(out_ptr + out_row + cols, h * rh, mask=in_col)
        tl.store(out_ptr + out_row + width + cols, m * rm, mask=in_col)


@triton.jit(do_not_specialize=["n_tokens", "need_h", "need_m"])
def _dual_rms_norm_cat_bwd_kernel(
    dout_ptr,
    h_ptr,
    m_ptr,
    inv_rms_h_ptr,
    inv_rms_m_ptr,
    dh_ptr,
    dm_ptr,
    n_tokens,
    width,
    need_h,
    need_m,
    H_BLOCK: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= n_tokens:
        return
    rh = tl.load(inv_rms_h_ptr + t)
    rm = tl.load(inv_rms_m_ptr + t)
    out_row = t * (2 * width)
    dot_h = tl.zeros((H_BLOCK,), dtype=tl.float32)
    dot_m = tl.zeros((H_BLOCK,), dtype=tl.float32)
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        if need_h != 0:
            dh_out = tl.load(dout_ptr + out_row + cols, mask=in_col, other=0.0).to(tl.float32)
            h = tl.load(h_ptr + t * width + cols, mask=in_col, other=0.0).to(tl.float32)
            dot_h += dh_out * h
        if need_m != 0:
            dm_out = tl.load(dout_ptr + out_row + width + cols, mask=in_col, other=0.0).to(tl.float32)
            m = tl.load(m_ptr + t * width + cols, mask=in_col, other=0.0).to(tl.float32)
            dot_m += dm_out * m
    ch = (rh * rh * rh / width) * tl.sum(dot_h, axis=0)
    cm = (rm * rm * rm / width) * tl.sum(dot_m, axis=0)
    for start in range(0, width, H_BLOCK):
        cols = start + tl.arange(0, H_BLOCK)
        in_col = cols < width
        if need_h != 0:
            dh_out = tl.load(dout_ptr + out_row + cols, mask=in_col, other=0.0).to(tl.float32)
            h = tl.load(h_ptr + t * width + cols, mask=in_col, other=0.0).to(tl.float32)
            tl.store(dh_ptr + t * width + cols, rh * dh_out - ch * h, mask=in_col)
        if need_m != 0:
            dm_out = tl.load(dout_ptr + out_row + width + cols, mask=in_col, other=0.0).to(tl.float32)
            m = tl.load(m_ptr + t * width + cols, mask=in_col, other=0.0).to(tl.float32)
            tl.store(dm_ptr + t * width + cols, rm * dm_out - cm * m, mask=in_col)


class _DualRMSNormCat(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
        save_state: bool,
    ) -> torch.Tensor:
        h = hidden_states.contiguous()
        m = message.contiguous()
        width = h.shape[-1]
        n_tokens = h.numel() // width
        out = torch.empty((*h.shape[:-1], 2 * width), device=h.device, dtype=out_dtype)
        inv_rms_h = torch.empty(n_tokens if save_state else 1, device=h.device, dtype=torch.float32)
        inv_rms_m = torch.empty(n_tokens if save_state else 1, device=h.device, dtype=torch.float32)
        if n_tokens > 0:
            _dual_rms_norm_cat_fwd_kernel[(n_tokens,)](
                h,
                m,
                out,
                inv_rms_h,
                inv_rms_m,
                n_tokens,
                width,
                eps,
                H_BLOCK=_NORM_H_BLOCK,
                save_state=int(save_state),
            )
        ctx.save_for_backward(h, m, inv_rms_h, inv_rms_m)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        h, m, inv_rms_h, inv_rms_m = ctx.saved_tensors
        need_h, need_m, _, _, _ = ctx.needs_input_grad
        width = h.shape[-1]
        n_tokens = h.numel() // width
        dh = torch.empty_like(h, memory_format=torch.contiguous_format) if need_h else h
        dm = torch.empty_like(m, memory_format=torch.contiguous_format) if need_m else m
        if n_tokens > 0 and (need_h or need_m):
            _dual_rms_norm_cat_bwd_kernel[(n_tokens,)](
                grad_out.contiguous(),
                h,
                m,
                inv_rms_h,
                inv_rms_m,
                dh,
                dm,
                n_tokens,
                width,
                H_BLOCK=_NORM_H_BLOCK,
                need_h=int(need_h),
                need_m=int(need_m),
            )
        return dh if need_h else None, dm if need_m else None, None, None, None


@torch.compiler.disable
def dual_rms_norm_cat(
    hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """``torch.cat([rms_norm(hidden_states), rms_norm(message)], dim=-1).to(out_dtype)`` in one CUDA kernel."""
    save_state = torch.is_grad_enabled() and (hidden_states.requires_grad or message.requires_grad)
    return _DualRMSNormCat.apply(hidden_states, message, eps, out_dtype, save_state)


@triton.jit(do_not_specialize=["n_elements"])
def _tanh_gate_mix_fwd_kernel(
    h_ptr,
    m_ptr,
    f_ptr,
    g_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    fg = tanh(tl.load(f_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    mg = tanh(tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    tl.store(out_ptr + offs, (1.0 - fg) * h + mg * m, mask=mask)


@triton.jit(do_not_specialize=["n_elements", "need_h", "need_m", "need_f", "need_g"])
def _tanh_gate_mix_bwd_kernel(
    dout_ptr,
    h_ptr,
    m_ptr,
    f_ptr,
    g_ptr,
    dh_ptr,
    dm_ptr,
    df_ptr,
    dg_ptr,
    n_elements,
    need_h,
    need_m,
    need_f,
    need_g,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    fg = tanh(tl.load(f_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    mg = tanh(tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    if need_h != 0:
        tl.store(dh_ptr + offs, dout * (1.0 - fg), mask=mask)
    if need_m != 0:
        tl.store(dm_ptr + offs, dout * mg, mask=mask)
    if need_f != 0:
        h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(df_ptr + offs, -dout * h * tl.fma(-fg, fg, 1.0), mask=mask)
    if need_g != 0:
        m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(dg_ptr + offs, dout * m * tl.fma(-mg, mg, 1.0), mask=mask)


class _TanhGateMix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        forget_logits: torch.Tensor,
        message_logits: torch.Tensor,
    ) -> torch.Tensor:
        h = hidden_states.contiguous()
        m = message.contiguous()
        f = forget_logits.contiguous()
        g = message_logits.contiguous()
        out = torch.empty(h.shape, device=h.device, dtype=torch.float32)
        n_elements = h.numel()
        if n_elements > 0:
            _tanh_gate_mix_fwd_kernel[(triton.cdiv(n_elements, _MIX_BLOCK),)](
                h, m, f, g, out, n_elements, BLOCK=_MIX_BLOCK, enable_fp_fusion=False
            )
        ctx.save_for_backward(h, m, f, g)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        h, m, f, g = ctx.saved_tensors
        need_h, need_m, need_f, need_g = ctx.needs_input_grad
        n_elements = h.numel()
        dh = torch.empty_like(h, memory_format=torch.contiguous_format) if need_h else h
        dm = torch.empty_like(m, memory_format=torch.contiguous_format) if need_m else m
        df = torch.empty_like(f, memory_format=torch.contiguous_format) if need_f else f
        dg = torch.empty_like(g, memory_format=torch.contiguous_format) if need_g else g
        if n_elements > 0 and (need_h or need_m or need_f or need_g):
            _tanh_gate_mix_bwd_kernel[(triton.cdiv(n_elements, _MIX_BLOCK),)](
                grad_out.contiguous(),
                h,
                m,
                f,
                g,
                dh,
                dm,
                df,
                dg,
                n_elements,
                BLOCK=_MIX_BLOCK,
                need_h=int(need_h),
                need_m=int(need_m),
                need_f=int(need_f),
                need_g=int(need_g),
                enable_fp_fusion=False,
            )
        return (
            dh if need_h else None,
            dm if need_m else None,
            df if need_f else None,
            dg if need_g else None,
        )


@torch.compiler.disable
def tanh_gate_mix(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    forget_logits: torch.Tensor,
    message_logits: torch.Tensor,
) -> torch.Tensor:
    """``(1 - tanh(forget_logits)) * hidden_states + tanh(message_logits) * message`` in fp32 in one CUDA kernel."""
    return _TanhGateMix.apply(hidden_states, message, forget_logits, message_logits)
