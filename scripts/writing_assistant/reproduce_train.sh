#!/usr/bin/env bash
# Clean-checkout training reproduction for Inkling-2-Mini multi-turn env-GRPO.
# Downloads the public training datasets from haowjy/writing-assistant-halo-dataset
# and launches Stage 1 (1x H200) or Stage 2 (2x H200 EP=2, CP=2) with --report_to=none.
#
# Usage:
#   STAGE=1 bash scripts/writing_assistant/reproduce_train.sh   # 1x H200, 15 steps
#   STAGE=2 bash scripts/writing_assistant/reproduce_train.sh   # 2x H200, EP=2 CP=2
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

STAGE="${STAGE:-2}"
DATASET_REPO="${DATASET_REPO:-haowjy/writing-assistant-halo-dataset}"
OUTPUT_DIR="${OUTPUT_DIR:-/tmp/writing-assistant-train-out}"

mkdir -p "$OUTPUT_DIR"

python3 - "$DATASET_REPO" <<'PY'
import shutil, sys
from huggingface_hub import hf_hub_download

repo = sys.argv[1]
s1 = hf_hub_download(repo_id=repo, repo_type="dataset", filename="train_stage1.jsonl")
s2 = hf_hub_download(repo_id=repo, repo_type="dataset", filename="train_stage2.jsonl")
shutil.copyfile(s1, "/tmp/writing-assistant-train.jsonl")
shutil.copyfile(s2, "/tmp/writing-assistant-stage2-train.jsonl")
print("Staged /tmp/writing-assistant-train.jsonl and /tmp/writing-assistant-stage2-train.jsonl")
PY

if [[ "$STAGE" == "1" ]]; then
  exec python3 -m recipes.writing_assistant.run_hf_job \
    --config recipes/writing_assistant/grpo-inkling2-mini.yaml \
    --compile-decode \
    --compile-decode-buckets 1 2 4 8 16 24 \
    --max-model-len 32768 \
    --output-dir "$OUTPUT_DIR/stage1" \
    -- --report_to=none
else
  exec python3 -m recipes.writing_assistant.run_hf_job \
    --config recipes/writing_assistant/grpo-inkling2-mini-stage2-2xh200.yaml \
    --rollout-gpus 0,1 \
    --compile-decode \
    --compile-decode-buckets 1 2 4 8 \
    --max-model-len 49152 \
    --output-dir "$OUTPUT_DIR/stage2" \
    -- --report_to=none
fi
