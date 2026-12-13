#!/usr/bin/env python3
"""Compose two sequential linear PEFT LoRA adapters (r1 on base, r2 on base+r1) into one LoRA adapter.

For each target linear layer:
    W_final = W_base + s1 * (B1 @ A1) + s2 * (B2 @ A2)
            = W_base + s_out * ([B1 * (s1/s_out), B2 * (s2/s_out)] @ [A1; A2])
with r_out = r1 + r2 and lora_alpha_out = s_out * r_out.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def compose_adapters(
    adapter1_dir: Path,
    adapter2_dir: Path,
    out_dir: Path,
    *,
    base_model_id: str = "Qwen/Qwen4-35B-A3B",
) -> dict:
    import torch
    from safetensors.torch import load_file, save_file

    cfg1 = json.loads((adapter1_dir / "adapter_config.json").read_text())
    cfg2 = json.loads((adapter2_dir / "adapter_config.json").read_text())

    for name, cfg in (("adapter1", cfg1), ("adapter2", cfg2)):
        if cfg.get("peft_type") != "LORA":
            raise ValueError(f"{name}: expected peft_type=LORA, got {cfg.get('peft_type')}")
        if cfg.get("use_rslora") or cfg.get("use_dora") or cfg.get("modules_to_save"):
            raise ValueError(f"{name}: rslora/dora/modules_to_save not supported by linear rank concat")
        if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
            raise ValueError(f"{name}: per-layer rank/alpha patterns not supported")
        if cfg.get("bias", "none") != "none":
            raise ValueError(f"{name}: LoRA bias={cfg.get('bias')!r} not supported")
    if sorted(cfg1.get("target_modules") or []) != sorted(cfg2.get("target_modules") or []):
        raise ValueError("target_modules mismatch between adapter1 and adapter2")

    r1, a1 = int(cfg1["r"]), float(cfg1["lora_alpha"])
    r2, a2 = int(cfg2["r"]), float(cfg2["lora_alpha"])
    s1, s2 = a1 / r1, a2 / r2
    r_out = r1 + r2
    s_out = s1 if abs(s1 - s2) < 1e-12 else 1.0
    a_out = int(round(s_out * r_out)) if abs(s_out * r_out - round(s_out * r_out)) < 1e-9 else s_out * r_out

    w1 = load_file(str(adapter1_dir / "adapter_model.safetensors"))
    w2 = load_file(str(adapter2_dir / "adapter_model.safetensors"))
    if set(w1.keys()) != set(w2.keys()):
        raise ValueError(f"Adapter key mismatch: {len(w1)} vs {len(w2)} keys")

    a_prefixes = {k.split(".lora_A.")[0] for k in w1 if ".lora_A." in k}
    b_prefixes = {k.split(".lora_B.")[0] for k in w1 if ".lora_B." in k}
    if a_prefixes != b_prefixes or len(a_prefixes) * 2 != len(w1):
        raise ValueError("Adapters must contain matched lora_A / lora_B pairs only")

    composed: dict[str, torch.Tensor] = {}
    for key in sorted(w1.keys()):
        t1, t2 = w1[key], w2[key]
        if t1.dtype != t2.dtype:
            raise ValueError(f"Dtype mismatch on {key}: {t1.dtype} vs {t2.dtype}")
        if ".lora_A." in key:
            if t1.ndim != 2 or t2.ndim != 2 or t1.shape[0] != r1 or t2.shape[0] != r2 or t1.shape[1] != t2.shape[1]:
                raise ValueError(f"Shape mismatch on {key}: {tuple(t1.shape)} vs {tuple(t2.shape)} (r1={r1}, r2={r2})")
            composed[key] = torch.cat([t1, t2], dim=0).contiguous()
        elif ".lora_B." in key:
            if t1.ndim != 2 or t2.ndim != 2 or t1.shape[1] != r1 or t2.shape[1] != r2 or t1.shape[0] != t2.shape[0]:
                raise ValueError(f"Shape mismatch on {key}: {tuple(t1.shape)} vs {tuple(t2.shape)} (r1={r1}, r2={r2})")
            b1 = t1 if abs(s1 - s_out) < 1e-12 else (t1.float() * (s1 / s_out)).to(t1.dtype)
            b2 = t2 if abs(s2 - s_out) < 1e-12 else (t2.float() * (s2 / s_out)).to(t2.dtype)
            composed[key] = torch.cat([b1, b2], dim=1).contiguous()
        else:
            raise ValueError(f"Unexpected non-LoRA-A/B key in adapter: {key}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for item in adapter2_dir.iterdir():
        if item.name in {"adapter_model.safetensors", "adapter_config.json", "optimizer.pt", "scheduler.pt", "trainer_state.json"}:
            continue
        if item.is_file() and not item.name.startswith("optimizer_") and not item.name.startswith("rng_state"):
            shutil.copy2(item, out_dir / item.name)

    out_cfg = dict(cfg1)
    out_cfg["r"] = r_out
    out_cfg["lora_alpha"] = a_out
    out_cfg["base_model_name_or_path"] = base_model_id
    (out_dir / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2) + "\n")
    save_file(composed, str(out_dir / "adapter_model.safetensors"))

    return {
        "r1": r1,
        "r2": r2,
        "r_out": r_out,
        "lora_alpha_out": a_out,
        "base_model_name_or_path": base_model_id,
        "num_tensors": len(composed),
        "out_dir": str(out_dir),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--adapter1", type=Path, required=True)
    p.add_argument("--adapter2", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--base-model-id", type=str, default="Qwen/Qwen4-35B-A3B")
    args = p.parse_args()
    summary = compose_adapters(args.adapter1, args.adapter2, args.output, base_model_id=args.base_model_id)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
