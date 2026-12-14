# Submission

<!-- Kept strictly in step with competition/submission.yaml. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: nebius, openrouter, white-circle, firecrawl
- Team lead: @haowjy
- Branch of the public fork that holds the final code: writing-assistant/stage2-cp

## What changed and why

I built a multi-turn Halo environment for co-writing long-running fiction: the model works in a persistent project workspace (manuscripts, character/world/timeline notes, per-actor knowledge rules) with a live simulated author, across four task kinds. A generator builds the worlds and tasks from open-weight models and web research. Rewards combine deterministic workspace checks, open-weight Nebius judges, a White Circle fiction-frame conduct policy and capped CPU MELD. I ran two-stage environmental GRPO on `thinkingmachines/Inkling-2-Mini`, but at full fine-tuning learning rates (5e-6 to 8e-6), so the LoRA update sits below bf16 rounding and the evaluated checkpoint behaves like the base model. In Halo I ported context parallelism for Inkling-2-Mini from Megatron-LM, made decode 3.4x faster with bucketed zero-copy GQA CUDA graphs, and cut Stage 2's peak backward memory from ~138 GiB (OOM) to 41-48 GiB with 1-row sequential DAPO backward under `EP=2, CP=2`.

## Result

- Metric: held-out `dev41` solve rate over all 41 tasks (truncated episodes count as unsolved), 8 dev worlds with no training overlap, one run each, `seed=42`, `temperature=0.7`, `reasoning_effort=medium`, live author `GLM-5.3-Flash`, judges `DeepSeek-V4.1-Flash-1017` + `GLM-5.2`, White Circle conduct policy, CPU MELD.
- Stage 2 `checkpoint-5` (behaves like base), 65k context / 32k per turn, 48 model calls: `61.0%` (`25/41`). At 49k / 16k: `36.6%`.
- Base Inkling-2-Mini, Dec 10 pre-training run made with earlier eval settings: `65.9%` (`27/41`). Not a controlled comparison.
- Reference `GLM-5.2`: `95.1%` at 250k per episode / 32k per turn, `48.8%` at 49k / 16k.
- The adapter does not make its own eval replies more likely than the base model does (log-prob shift under 0.003 nats/token, 3 replies scored on Tinker), so none of these gaps is a training effect.
- Conditions: 1x H100 NVL 94GB, Halo Transformers rollout server (`--compile-decode`, `max_model_len=65536`, `max_tokens=32768`, `max_episode_tokens=250000`, `max_turns=48`, `max_length_cutoff_recoveries=3`, `ROLLOUT_LOOP_BREAKER=1`).

## How to reproduce

```bash
bash scripts/writing_assistant/reproduce_eval.sh
```

Needs 1x H200 (~60 minutes, keyless by default on public Halo image; downloads public dataset `haowjy/writing-assistant-halo-dataset` and adapter `haowjy/inkling-2-mini-writing-assistant-lora`). To reproduce training (`--report_to=none`), run `STAGE=2 bash scripts/writing_assistant/reproduce_train.sh` on 2x H200.

## What it builds on

- `thinkingmachines/Inkling-2-Mini`
- `odeveloper/meld` (MIT)
- `https://github.com/Rooster-Cogburn77/halo` (`opt-inkling`, commit `fec27f0e`: fused Triton attention residual and message-gate kernels)
- `https://github.com/Cganzorig/halo` (`LoopOpt`, `opt-inkling-release`: numerically faithful softcapped SwiGLU backward)

## Limits

The LoRA learning rate was a full fine-tuning rate; LoRA needs roughly 10x more. After 20 steps the update is about 0.008% of each attention matrix, below bf16 rounding, and training KL stayed at numerical noise. One run per model; the `dev41` judges are the training judges; the Dec 10 baseline used earlier eval settings. `reproduce_eval.sh` runs base and the adapter under the same settings.

## Acknowledgment

- Rules read and accepted by: @haowjy, 2026-12-02
