"""Check and time captured decode: python -m scripts.inference.probe_compile_decode."""

import argparse
import logging
from contextlib import nullcontext
from functools import partial
from time import perf_counter

import torch
from peft import LoraConfig, get_peft_model
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from halo.models.families.inkling2 import apply_inkling2_patches
from scripts.inference.inkling2_decode_graph import (
    ACTIVE_ADAPTER,
    DEFAULT_DECODE_BUCKETS,
    BucketedDecode,
    DecodeAdapter,
)
from scripts.inference.transformers_rollout_server import ServerSettings, load_server

logger = logging.getLogger(__name__)

_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def build_probe_model(device: torch.device, dtype: torch.dtype) -> Inkling2LoopForCausalLM:
    """Build a small model with sliding/full attention and a looped span of two residual blocks."""
    apply_inkling2_patches()
    config = Inkling2LoopTextConfig(
        vocab_size=512,
        eos_token_id=2,
        unpadded_vocab_size=512,
        hidden_size=64,
        num_hidden_layers=8,
        n_layers_per_attn_res_block=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        sliding_window_size=16,
        rel_extent=16,
        d_rel=4,
        loop_layer_index_start=2,
        loop_layer_index_end=6,
        loop_num_passes=2,
        loop_gate_rank=8,
        attn_implementation="eager",
    )
    model = Inkling2LoopForCausalLM(config).to(device=device)
    # The router and message gates are pinned to fp32 on a checkpoint load.
    pinned = (*model._keep_in_fp32_modules, *(model._keep_in_fp32_modules_strict or ()))
    for name, param in model.named_parameters():
        if not any(part in pinned for part in name.split(".")):
            param.data = param.data.to(dtype)
        if name.endswith("message_input.query") or ("_message_gate." in name and "_gate_proj." in name):
            param.data.normal_(std=0.2)
    finalize_loaded_model(model)
    return model.eval()


def _prefill(model, ids):
    return model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True, logits_to_keep=1).cache


@torch.no_grad()
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Load an Inkling-2-Mini checkpoint instead of the tiny model.")
    parser.add_argument("--device", default="cuda", help="Use cpu for parity checks without a GPU.")
    parser.add_argument("--dtype", choices=_DTYPES, default="bfloat16")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=(1, 8, 24))
    parser.add_argument("--prompt-len", type=int, default=24)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument(
        "--max-model-len",
        type=int,
        help="Static KV cache capacity for serving-realistic VRAM and timing (defaults to prompt_len + steps).",
    )
    parser.add_argument("--atol", type=float, help="Set 0 to require exactly equal fp32 logits and log-probs.")
    parser.add_argument(
        "--no-assert",
        action="store_true",
        help="Log parity metrics and timings for all batch sizes without aborting on atol.",
    )
    args = parser.parse_args()
    if min(args.prompt_len, args.steps, *args.batch_sizes) < 1:
        parser.error("Prompt length, steps and batch sizes must be positive.")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available. Use --device cpu to check parity without timings.")
    dtype = _DTYPES[args.dtype]
    atol = args.atol if args.atol is not None else (0.03 if dtype is torch.bfloat16 else 2e-5)
    seq_len = args.prompt_len + args.steps
    capacity = max(args.max_model_len, seq_len) if args.max_model_len is not None else seq_len
    torch.manual_seed(17)
    configure_float32_matmul_precision()
    if args.model:
        # load_server warms Inkling-2 relative FlexAttention kernels via a tiny backward pass.
        with torch.enable_grad():
            server = load_server(ServerSettings(model=args.model, device=args.device, dtype=args.dtype))
        model = server.base
    else:
        model = build_probe_model(device, dtype)

    config = model.config.get_text_config(decoder=True)
    if not isinstance(config, Inkling2LoopTextConfig):
        parser.error("--model must name an Inkling-2-Mini checkpoint.")
    # Eager MoE uses .nonzero()/torch.where() which breaks CUDA graph capture; batched_mm is static-shape.
    experts = (
        "batched_mm"
        if device.type == "cpu" or config._experts_implementation == "eager"
        else config._experts_implementation
    )
    lora = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj.linear"], inference_mode=True)
    peft = get_peft_model(model, lora, adapter_name=ACTIVE_ADAPTER).eval()
    for name in ("v1", "v2"):
        peft.add_adapter(name, lora)
    adapter = DecodeAdapter(model)
    for layer in adapter.destinations:
        for name in ("v1", "v2"):
            layer.lora_B[name].weight.normal_(std=0.03)
    adapter.refresh(None)
    peft.set_adapter(ACTIVE_ADAPTER, inference_mode=True)

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    sample = torch.zeros((1, 1), device=device, dtype=torch.long)
    example = _prefill(model, sample)
    buckets = sorted({next((b for b in DEFAULT_DECODE_BUCKETS if b >= size), size) for size in args.batch_sizes})
    synchronize()
    start = perf_counter()
    decode = BucketedDecode(model, example, buckets, capacity, experts_for_bucket=lambda _: experts)
    synchronize()
    logger.info("warmup: %.3fs, buckets=%s, capacity=%d, experts=%s", perf_counter() - start, buckets, capacity, experts)
    if device.type == "cuda":
        alloc_gb = torch.cuda.memory_allocated(device) / (1024**3)
        res_gb = torch.cuda.memory_reserved(device) / (1024**3)
        logger.info("cuda memory after warmup: allocated=%.2f GiB reserved=%.2f GiB", alloc_gb, res_gb)

    for size in args.batch_sizes:
        ids = torch.randint(min(config.unpadded_vocab_size, 128), (size, seq_len), device=device)
        position = torch.arange(seq_len, device=device).expand(size, -1)
        pads = torch.zeros(size, dtype=torch.long, device=device)
        mask = torch.ones_like(ids)
        for name in (None, "v1", "v2", None):
            if name is not None:
                peft.set_adapter(name, inference_mode=True)
            # Prepare two independently prefilled copies to include the usual PEFT prefill.
            context = peft.disable_adapter() if name is None else nullcontext()
            with context:
                eager_cache = _prefill(model, ids[:, : args.prompt_len])
                capture_cache = _prefill(model, ids[:, : args.prompt_len])
                decode.cache.load_rows(capture_cache, 0, args.prompt_len, args.prompt_len)
                adapter.refresh(name)

                def eager(step, ids=ids, position=position, mask=mask, cache=eager_cache):
                    return model(
                        input_ids=ids[:, step : step + 1],
                        position_ids=position[:, step : step + 1],
                        attention_mask=mask[:, : step + 1],
                        cache=cache,
                        use_cache=True,
                        logits_to_keep=1,
                    ).logits

                def captured(step, ids=ids, position=position, pads=pads):
                    return decode(ids[:, step : step + 1], position[:, step : step + 1], pads, step)

                first, last = args.prompt_len, seq_len
                # Compare the same token inputs even if a numerical deviation changes the top prediction.
                actual = torch.stack([captured(step).clone() for step in range(first, last)])
                expected = torch.stack([eager(step) for step in range(first, last)])
                logit_diff = (actual - expected).abs()
                logprob_diff = (actual.log_softmax(-1) - expected.log_softmax(-1)).abs()
                argmax_eq = actual.argmax(-1) == expected.argmax(-1)
                logger.info(
                    "B=%d adapter=%s step0_max=%.4g max |Δlogit|=%.6g mean=%.4g max |Δlogprob|=%.6g argmax=%d/%d",
                    size,
                    name or "base",
                    logit_diff[0].max().item(),
                    logit_diff.max().item(),
                    logit_diff.mean().item(),
                    logprob_diff.max().item(),
                    int(argmax_eq.sum().item()),
                    argmax_eq.numel(),
                )
                if device.type == "cuda" and name == "v2":
                    eager_cache = _prefill(model, ids[:, :first])
                    decode.cache.load_rows(capture_cache, 0, first, first)
                    timings = []
                    for run in (partial(eager, cache=eager_cache), captured):
                        synchronize()
                        start = perf_counter()
                        for step in range(first, last):
                            run(step)
                        synchronize()
                        timings.append((perf_counter() - start) / args.steps)
                    eager_time, captured_time = timings
                    logger.info(
                        "B=%d eager %.2f ms/step (%0.1f tok/s); captured %.2f ms/step (%0.1f tok/s); %.2fx",
                        size,
                        eager_time * 1000,
                        size / eager_time,
                        captured_time * 1000,
                        size / captured_time,
                        eager_time / captured_time,
                    )
                if not args.no_assert:
                    torch.testing.assert_close(actual, expected, atol=atol, rtol=0)
                    torch.testing.assert_close(logprob_diff.max(), torch.zeros((), device=device, dtype=logprob_diff.dtype), atol=atol, rtol=0)
                    torch.testing.assert_close(actual.argmax(-1), expected.argmax(-1), atol=0, rtol=0)


if __name__ == "__main__":
    main()
