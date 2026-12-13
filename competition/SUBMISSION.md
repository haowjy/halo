# Submission

Track `ft-hf`, model `Qwen/Qwen4-35B-A3B`, partner tracks `modal`, `openrouter`, `white-circle`. Team lead: @haowjy. Final code: public fork `haowjy/halo`, branch `voluma/measure-agent` (https://github.com/haowjy/halo/tree/voluma/measure-agent). Writeup at https://huggingface.co/spaces/haowjy/halo-medical-agent-writeup.

## What changed and why

I post-trained `Qwen/Qwen4-35B-A3B` inside an offline coding shell with two rounds of multimodal Offline GRPO in Halo 1.3.1 on 1,197 verifiable biomedical imaging and assay tasks plus 79 fallback training tasks. The goal was to improve multi-turn analysis coding and biological grounding rather than static multiple-choice scores. Round 1 and Round 2 combine into one exact rank-64, alpha-128 LoRA adapter, 124.04 MiB across 380 tensors.

Profiling Halo on 2× B200 turned up a one-line fix at line 199 of `halo/kernels/block_sparse_attention.py`: casting `probs` to BF16 before `tl.dot` sped up QSA forward 2.23–2.29× and forward plus backward 1.29–1.30× within BF16 tolerance. For serving, CPU streaming-merge replaced vLLM `--enable-lora` and lifted decode 1.64× from 1,250 to 2,052 tokens/s. An export-only soft penalty on bloated reasoning chains and VRAM preflight kept long trajectories inside 2× B200 memory.

## Result

Evaluated once per model at `seed=42` on matching Modal 1× B200 vLLM servers across 309 held-out `candidate15b3` tasks from 25 disjoint study families, with 302 graded per side and all 309 in the denominator:

- Held-out `success@1` rose modestly from 49.84% to 53.07%, +3.24 pp or +10 net tasks with 33W/23L binary flips; mean reward moved from 0.6601 to 0.6746.
- Gains came from `write` at 39.16% to 44.76%, zero-shot `report` at 83.33% to 91.67%, and `fix` at 68.75% to 71.88%.
- On 662 single-turn public biomedical QA items with 0% train overlap and greedy `temp=0.0`, the 12,288-token budget stayed flat overall at 59.67% to 60.42%, both-parsed 65.81% to 67.01% or 383/582 to 390/582, `MMMU-BioMed` 79.89% to 82.76%, and `ProtocolQA` tied at 59.26% after a 4,096-token cap mirage of 51.85% to 62.04%.
- White Circle shadow lab-process audit across 11,648 events at $0: 132/164 clean passing runs for Round 2 vs 126/154 for Base.
- Three follow-up runs, Round 3 at `r=96`, Round 3b at `r=96` with real-repo debugging, and a TIES + WiSE-FT `r=64` merge, did not beat Round 2 and were not promoted.

All points and partner usage, Modal `$257.92`, OpenRouter `~$14.82`, and White Circle `$0`, are recorded in `competition/submission.yaml` and the writeup.

## Reproduce

Training, both rounds and the composed adapter, from the released rollout groups:

```bash
bash scripts/voluma/reproduce_train.sh
```

About 80 minutes on 2× B200: W&B logs 32.8 and 32.4 minutes of training for the two rounds, and the rest is model loading, the Round 1 merge and composing the adapter. This doesn't fit the 30-minute rerun; to score a model without training, use the eval below.

Agentic eval on the 309 held-out tasks: merge the adapter, serve it on 1× B200 in the `halo:vllm-0.32.0-1.3.1` image, then run the evaluator against it.

```bash
hf download haowjy/qwen4-35b-a3b-halo-medical-agent-lora --local-dir /tmp/lora
python scripts/after_training/merge_peft_adapters.py --adapter_dir /tmp/lora --output_dir /tmp/merged --streaming
vllm serve /tmp/merged --served-model-name haowjy/qwen4-35b-a3b-halo-medical-agent-lora \
  --dtype bfloat16 --mamba-ssm-cache-dtype float32 --max-model-len 131072 \
  --limit-mm-per-prompt '{"image": 64, "video": 0}' --chat-template-content-format openai \
  --enable-prefix-caching --moe-backend triton --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml
python scripts/voluma/reproduce_eval.py --model haowjy/qwen4-35b-a3b-halo-medical-agent-lora \
  --dataset-repo haowjy/halo-medical-agent-dataset --seed 42 --output-path /tmp/halo-voluma-eval/results.json
```

For the baseline, serve `Qwen/Qwen4-35B-A3B` with the files of its `tokenizer-compat/` folder placed over its root, and pass that name to `--model`. The task, rollout, dataset and public-QA scripts are listed under [Competition pipeline](../agent-docs/training-methods/async-grpo/environments/tasks/scientific-analysis.md#competition-pipeline), with what the public checkout can and cannot rebuild; the rollout exporter is in [Offline GRPO](../agent-docs/training-methods/grpo/offline.md).

## Builds on

Halo 1.3.1, `Qwen/Qwen4-35B-A3B`, `futurehouse/lab-bench` for eval only, `MMMU/MMMU` for eval only, Nemotron-Cascade (`arXiv:2512.13607`), the 16 public source datasets credited on the [dataset card](https://huggingface.co/datasets/haowjy/halo-medical-agent-dataset), BoneJ (its thickness method, reimplemented in `thickness.py`) and MELD (scored the prompt paraphrasing).

## Limits

- Trace audit after training showed that on pre-cropped imaging tasks where workspace specs gave ROI bounds and thresholds in text, both Base and Round 2 skipped rendering images and solved the arrays in NumPy; where anatomy required visual inspection (`whole_bone_stephens`), both models scored 0/20.
- Regressions: `refuse` across 66 tasks dropped from 36.36% to 31.82% (-4.55 pp), `cohort_ovx` across 18 tasks slipped from 94.44% to 88.89% or 17/18 to 16/18, `FigQA` slipped from 72.38% to 71.82% at 12,288 tokens and 69.06% to 66.85% at 4,096 tokens, and `LitQA2` slipped from 18.59% to 17.59% at 4,096 tokens.
- Capped with no parsed answer at 12,288 tokens: 42 Base, 61 Round 2.
- The 309-task Modal evaluation ran one repeat per side (`repeats: 1`).

## Acknowledgment

- Rules read and accepted by: @haowjy, 2026-12-02
