#!/usr/bin/env bash
# End-to-end two-round Offline GRPO reproduction for Voluma's White Circle Halo Competition (ft-hf) submission.
# Usage (from repository root inside the Halo Docker image, 2x B200/H200 GPUs):
#   bash scripts/voluma/reproduce_train.sh
#
# Optional environment overrides:
#   DATASET_REPO=haowjy/halo-medical-agent-dataset
#   OUT_DIR=/tmp/halo-voluma-repro
#   BASE_MODEL=Qwen/Qwen4-35B-A3B
#   SEED=42
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

DATASET_REPO="${DATASET_REPO:-haowjy/halo-medical-agent-dataset}"
OUT_DIR="${OUT_DIR:-/tmp/halo-voluma-repro}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen4-35B-A3B}"
SEED="${SEED:-42}"
BASE_CONFIG="${REPO_ROOT}/examples/grpo/offline/qwen4/offline-grpo-qwen4-35b-a3b-candidate15-lora-ep2.yaml"

DATA_DIR="${OUT_DIR}/data"
R1_DIR="${OUT_DIR}/r1"
R1_MERGED_DIR="${OUT_DIR}/r1_merged"
R2_CONFIG="${OUT_DIR}/r2_config.yaml"
R2_DIR="${OUT_DIR}/r2"
COMPOSED_DIR="${OUT_DIR}/composed_r64"

mkdir -p "${DATA_DIR}" "${OUT_DIR}"

echo "[reproduce_train] Hydrating offline_grpo splits (round1, round2) from ${DATASET_REPO} -> ${DATA_DIR}"
python3 - "${DATASET_REPO}" "${DATA_DIR}" <<'PY'
import json
import sys
from pathlib import Path
from datasets import load_dataset

repo_id = sys.argv[1]
data_dir = Path(sys.argv[2])

for split in ("round1", "round2"):
    ds = load_dataset(repo_id, "offline_grpo", split=split)
    out_path = data_dir / f"{split}.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for row in ds:
            record = {
                "prompt": json.loads(row["prompt_json"]),
                "tools": json.loads(row["tools_json"]),
                "completions": json.loads(row["completions_json"]),
                "rewards": list(row["rewards"]),
                "reasoning_effort": row["reasoning_effort"],
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"[reproduce_train] Wrote {len(ds)} groups to {out_path}")
PY

echo "[reproduce_train] Round 1 Offline GRPO (2 GPUs, EP=2, LoRA r=32 alpha=64)"
HALO_QSA_KERNEL="${HALO_QSA_KERNEL:-auto}" \
HALO_GATED_RESIDUAL_KERNELS="${HALO_GATED_RESIDUAL_KERNELS:-1}" \
torchrun --nproc_per_node=2 scripts/training/grpo/offline.py \
    "${BASE_CONFIG}" \
    --model_name_or_path="${BASE_MODEL}" \
    --dataset="[\"${DATA_DIR}/round1.jsonl\"]" \
    --output_dir="${R1_DIR}" \
    --report_to=none \
    --seed="${SEED}"

echo "[reproduce_train] Streaming-merging Round 1 LoRA into base -> ${R1_MERGED_DIR}"
python3 scripts/after_training/merge_peft_adapters.py \
    --adapter_dir "${R1_DIR}" \
    --output_dir "${R1_MERGED_DIR}" \
    --streaming

# Round 2 trains on the merged local checkpoint whose tokenizer sits at the root (no tokenizer-compat subfolder).
python3 - "${BASE_CONFIG}" "${R2_CONFIG}" "${R1_MERGED_DIR}" <<'PY'
import sys
from pathlib import Path
import yaml

base_cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
base_cfg["model_name_or_path"] = sys.argv[3]
base_cfg.pop("tokenizer_subfolder", None)
Path(sys.argv[2]).write_text(yaml.safe_dump(base_cfg, sort_keys=False), encoding="utf-8")
PY

echo "[reproduce_train] Round 2 Offline GRPO on merged Round 1 checkpoint (2 GPUs, EP=2, LoRA r=32 alpha=64)"
HALO_QSA_KERNEL="${HALO_QSA_KERNEL:-auto}" \
HALO_GATED_RESIDUAL_KERNELS="${HALO_GATED_RESIDUAL_KERNELS:-1}" \
torchrun --nproc_per_node=2 scripts/training/grpo/offline.py \
    "${R2_CONFIG}" \
    --dataset="[\"${DATA_DIR}/round2.jsonl\"]" \
    --output_dir="${R2_DIR}" \
    --report_to=none \
    --seed="${SEED}"

echo "[reproduce_train] Composing exact r=64, alpha=128 LoRA -> ${COMPOSED_DIR}"
python3 scripts/after_training/compose_lora_adapters.py \
    --adapter1 "${R1_DIR}" \
    --adapter2 "${R2_DIR}" \
    --output "${COMPOSED_DIR}" \
    --base-model-id "${BASE_MODEL}"

echo "[reproduce_train] Done. Final composed LoRA adapter: ${COMPOSED_DIR}"
