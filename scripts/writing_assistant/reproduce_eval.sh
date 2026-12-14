#!/usr/bin/env bash
# Clean-checkout, keyless-by-default evaluation of Base Inkling-2-Mini vs our
# post-trained LoRA adapter on the held-out 41-task dev split (8 disjoint worlds).
#
# Runs on 1x H200 inside the public Halo image (whitecircle/halo:hopper-1.3.1 or
# ghcr.io/haowjy/halo:hopper-1.3.1). Downloads only public HF datasets and models,
# installs nothing, and needs no API keys for deterministic workspace/canon + CPU
# MELD evaluation. If NEBIUS_API_KEY and WHITECIRCLE_API_KEY are set in the
# environment, automatically enables the full hybrid Stage 2 reward contract
# (Nebius live author + Layer B judges + White Circle conduct policy).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

BASE_MODEL="${BASE_MODEL:-thinkingmachines/Inkling-2-Mini}"
ADAPTER_REPO="${ADAPTER_REPO:-haowjy/inkling-2-mini-writing-assistant-lora}"
DATASET_REPO="${DATASET_REPO:-haowjy/writing-assistant-halo-dataset}"
OUT_DIR="${OUT_DIR:-/tmp/writing-assistant-eval}"
PORT="${PORT:-8000}"
CONCURRENCY="${CONCURRENCY:-12}"
SEED="${SEED:-42}"
REASONING_EFFORT="${REASONING_EFFORT:-medium}"

mkdir -p "$OUT_DIR"

python3 - "$DATASET_REPO" "$ADAPTER_REPO" "$OUT_DIR" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

dataset_repo, adapter_repo, out_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
eval_path = hf_hub_download(
    repo_id=dataset_repo,
    repo_type="dataset",
    filename="eval_dev41.jsonl",
    local_dir=str(out_dir / "data"),
)
adapter_dir = snapshot_download(
    repo_id=adapter_repo,
    repo_type="model",
    local_dir=str(out_dir / "adapter"),
)
print(f"eval_dataset={eval_path}")
print(f"adapter_dir={adapter_dir}")
PY

DATASET_FILE="$OUT_DIR/data/eval_dev41.jsonl"
ADAPTER_DIR="$OUT_DIR/adapter"

# Start one Inkling-2-Mini server with bucketed CUDA Graph decode and hot-swap
# the LoRA adapter via /v1/load_lora_adapter so we only load the base model once.
ROLLOUT_LOOP_BREAKER=1 python3 -m scripts.inference.transformers_rollout_server \
  --model "$BASE_MODEL" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --max-batch-size 12 \
  --batch-wait-ms 75 \
  --max-model-len 65536 \
  --experts-implementation batched_mm \
  --compile-decode \
  --compile-decode-buckets 1 2 4 8 12 \
  > "$OUT_DIR/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

echo "Waiting for rollout server on 127.0.0.1:$PORT (pid=$SERVER_PID)..."
for i in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "Server healthy after $((i * 2))s."
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "Server exited early; tailing $OUT_DIR/server.log:" >&2
    tail -n 60 "$OUT_DIR/server.log" >&2
    exit 1
  fi
  sleep 2
done

COMMON_EVAL_ARGS=(
  --dataset "$DATASET_FILE"
  --base-url "http://127.0.0.1:${PORT}/v1"
  --repeats 1
  --seed "$SEED"
  --concurrency "$CONCURRENCY"
  --reasoning-effort "$REASONING_EFFORT"
  --max-turns 48
  --max-tokens 32768
  --max-episode-tokens 250000
  --max-length-cutoff-recoveries 3
  --request-timeout 3600
  --meld-device cpu
)

if [[ -n "${NEBIUS_API_KEY:-}" && -n "${WHITECIRCLE_API_KEY:-}" ]]; then
  echo "API keys detected: running full Stage 2 hybrid judge + live-author eval (uncapped 32k/250k)."
  COMMON_EVAL_ARGS+=(
    --training-config recipes/writing_assistant/grpo-inkling2-mini-stage2-2xh200.yaml
    --author-base-url https://api.tokenfactory.nebius.com/v1
    --author-model zai-org/GLM-5.3-Flash
    --author-api-key-env NEBIUS_API_KEY
  )
else
  echo "Keyless mode: running deterministic workspace/canon checks + CPU MELD (uncapped 32k/250k)."
  COMMON_EVAL_ARGS+=(
    --temperature 0.7
  )
fi

echo "=== 1/2 Evaluating Base Inkling-2-Mini ==="
python3 -m recipes.writing_assistant.eval_dev run \
  "${COMMON_EVAL_ARGS[@]}" \
  --model "$BASE_MODEL" \
  --out "$OUT_DIR/dev41-base.jsonl"

echo "=== 2/2 Loading LoRA adapter ($ADAPTER_REPO) and evaluating ==="
curl -sf -X POST "http://127.0.0.1:${PORT}/v1/load_lora_adapter" \
  -H "Content-Type: application/json" \
  -d "{\"lora_name\": \"wa-lora\", \"lora_path\": \"${ADAPTER_DIR}\"}"
echo ""

python3 -m recipes.writing_assistant.eval_dev run \
  "${COMMON_EVAL_ARGS[@]}" \
  --model "wa-lora" \
  --out "$OUT_DIR/dev41-trained.jsonl"

python3 - "$OUT_DIR/dev41-base.jsonl.summary.json" "$OUT_DIR/dev41-trained.jsonl.summary.json" <<'PY'
import json, sys
for label, path in [("Base Inkling-2-Mini", sys.argv[1]), ("Trained LoRA", sys.argv[2])]:
    s = json.load(open(path))
    print(
        f"{label:22s} | n={s.get('episodes')} err={s.get('errors')} "
        f"solve={s.get('solve_rate', 0)*100:.1f}% trunc={s.get('truncation_rate', 0)*100:.1f}% "
        f"reward={s.get('mean_reward', 0):.3f} meld_logit={s.get('mean_meld_logit', 0):.3f}"
    )
PY
