"""Capture bucketed Inkling-2-Mini decode against persistent model and cache tensors."""

import torch
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear
from torch.fx.experimental.proxy_tensor import make_fx
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from scripts.inference.inkling2_rollout_cache import StaticDecodeCache

DEFAULT_DECODE_BUCKETS = (1, 4, 8, 16, 24, 32)
ACTIVE_ADAPTER = "__rollout_decode__"
GQA_DECODE_ATTN = "inkling2_gqa_decode"


def _gqa_decode_attention_forward(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    **kwargs,
):
    """Zero-copy GQA decode attention: views query heads as [B, H_kv, G*Q, D] to avoid repeat_kv KV copies."""
    groups = getattr(module, "num_key_value_groups", 1)
    if groups > 1:
        b, h_kv, k_len, head_dim = key.shape
        q_len = query.shape[2]
        q_grouped = query.reshape(b, h_kv, groups * q_len, head_dim)
        attn_weights = torch.matmul(q_grouped, key.transpose(-2, -1)) * scaling
        attn_weights = attn_weights.reshape(b, h_kv * groups, q_len, k_len)
    else:
        attn_weights = torch.matmul(query, key.transpose(-2, -1)) * scaling

    if position_bias is not None:
        attn_weights = attn_weights + position_bias
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    if sinks is not None:
        combined_logits = torch.cat([attn_weights, sinks], dim=-1).float()
        attn_weights = F.softmax(combined_logits, dim=-1)[..., :-1].to(query.dtype)
    else:
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)

    if groups > 1:
        b, h_kv, k_len, head_dim = key.shape
        q_len = query.shape[2]
        attn_weights_grouped = attn_weights.reshape(b, h_kv, groups * q_len, k_len)
        attn_output = torch.matmul(attn_weights_grouped, value)
        attn_output = attn_output.reshape(b, h_kv * groups, q_len, head_dim).transpose(1, 2).contiguous()
    else:
        attn_output = torch.matmul(attn_weights, value).transpose(1, 2).contiguous()
    return attn_output, attn_weights


ALL_ATTENTION_FUNCTIONS.register(GQA_DECODE_ATTN, _gqa_decode_attention_forward)


class DecodeAdapter:
    """A fixed PEFT layout. Refresh tensor contents, never the captured parameter addresses."""

    def __init__(self, model):
        self.destinations = tuple(
            layer for layer in model.modules() if isinstance(layer, Linear) and ACTIVE_ADAPTER in layer.lora_A
        )
        self.current = ACTIVE_ADAPTER
        self.model = model
        self.compatible = set()

    @staticmethod
    def linear_layers(model, name: str, state) -> tuple[Linear, ...]:
        layers = tuple(layer for layer in model.modules() if isinstance(layer, Linear) and name in layer.lora_A)
        if (
            not layers
            or len(state) != 2 * len(layers)
            or any(name in layer.lora_variant for layer in layers)
            or not all(k.endswith((".lora_A.weight", ".lora_B.weight")) for k in state)
        ):
            return ()
        return layers

    def register(self, name: str, state) -> None:
        self.compatible.discard(name)
        layers = self.linear_layers(self.model, name, state)
        if layers == self.destinations and all(
            layer.lora_A[name].weight.shape == layer.lora_A[ACTIVE_ADAPTER].weight.shape
            and layer.lora_B[name].weight.shape == layer.lora_B[ACTIVE_ADAPTER].weight.shape
            and layer.scaling[name] == layer.scaling[ACTIVE_ADAPTER]
            for layer in layers
        ):
            self.compatible.add(name)

    def forget(self, name: str) -> None:
        self.compatible.discard(name)
        if self.current == name:
            self.refresh(None)

    def supports(self, name: str) -> bool:
        return name in self.compatible

    def refresh(self, name: str | None) -> None:
        if name == self.current:
            return
        for layer in self.destinations:
            for weights in (layer.lora_A, layer.lora_B):
                dest = weights[ACTIVE_ADAPTER].weight
                if name is None:
                    dest.zero_()
                else:
                    dest.copy_(weights[name].weight)
        self.current = name


class _Bucket:
    def __init__(self, model, cache: StaticDecodeCache, size: int, cpu_backend, *, pool=None):
        self.cache = cache.bucket(size)
        self.ids = cache.cache_position.new_zeros((size, 1))
        self.positions = torch.zeros_like(self.ids)
        self.left_pads = cache.cache_position.new_zeros((size,))
        self.graph = None

        def forward():
            return model(
                input_ids=self.ids,
                attention_mask=self.cache.attention_masks(self.left_pads),
                position_ids=self.positions,
                cache=self.cache,
                use_cache=True,
                return_dict=True,
                logits_to_keep=1,
            ).logits

        if self.ids.is_cuda:
            with torch.cuda.device(self.ids.device):
                self.graph = torch.cuda.CUDAGraph()
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    forward()
                    forward()
                torch.cuda.current_stream().wait_stream(stream)
                with torch.cuda.graph(self.graph, pool=pool, stream=stream, capture_error_mode="thread_local"):
                    self.logits = forward()
        else:
            # Record the CPU ATen calls once as on CUDA, bypassing Python graph breaks in the model.
            self.forward = torch.compile(make_fx(forward)(), backend=cpu_backend, fullgraph=True, dynamic=False)
            self.forward()

    def __call__(self, ids, positions, left_pads):
        active = ids.size(0)
        self.ids[:active].copy_(ids)
        self.positions[:active].copy_(positions)
        self.left_pads[:active].copy_(left_pads)
        if active < self.ids.size(0):
            self.ids[active:].zero_()
            self.positions[active:].zero_()
            self.left_pads[active:].zero_()
        if self.graph is None:
            return self.forward()[:active]
        self.graph.replay()
        return self.logits[:active]


class BucketedDecode:
    """One cache backing all buckets; callers must serialize batches and consume logits before the next decode."""

    def __init__(self, model, prefilled_cache, buckets, capacity, *, experts_for_bucket, cpu_backend="eager"):
        self.cache = StaticDecodeCache.from_prefill(prefilled_cache, max(buckets), capacity)
        config = model.config.get_text_config(decoder=True)
        attention, experts = config._attn_implementation, config._experts_implementation
        ordered = sorted(buckets)
        pool = None
        if self.cache.cache_position.is_cuda:
            with torch.cuda.device(self.cache.cache_position.device):
                pool = torch.cuda.graph_pool_handle()
        captured: dict[int, _Bucket] = {}
        try:
            # Flex prefill stays on its usual path. Cached decode uses zero-copy GQA attention (no repeat_kv).
            config._attn_implementation = GQA_DECODE_ATTN
            # Capture largest bucket first into one shared CUDA graph pool so scratch allocations are reused.
            for size in reversed(ordered):
                config._experts_implementation = experts_for_bucket(size)
                captured[size] = _Bucket(model, self.cache, size, cpu_backend, pool=pool)
        finally:
            config._attn_implementation, config._experts_implementation = attention, experts
        self.buckets = {size: captured[size] for size in ordered}

    def __call__(self, ids, positions, left_pads, width):
        size = next(size for size in self.buckets if size >= ids.size(0))
        self.cache.cache_position.fill_(width)
        return self.buckets[size](ids, positions, left_pads)
