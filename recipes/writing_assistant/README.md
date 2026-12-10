# Writing Assistant on Halo

Run from the Halo checkout inside the Halo image. Mount the
`writing-assistant` checkout at `$WA_CHECKOUT` and put its `src` on
`PYTHONPATH` so Ray workers can import both checkouts. The public Hopper
1.3.1 image already has the core dependencies; do not install the benchmark's
extras for scripted-counterpart runs.

```bash
export PYTHONPATH="$PWD:$WA_CHECKOUT/src${PYTHONPATH:+:$PYTHONPATH}"
pytest -m cpu tests/cpu/environments/test_writing_assistant_env.py
python -m recipes.writing_assistant.dataset --world alder-quay --out /tmp/alder-quay-halo.jsonl
```

Set `WA_LIBRARY` or pass `--library` if the library is mounted somewhere other
than `/cold/writing-assistant/library`. The exporter writes only situation
starts and refuses `local_dev` worlds and paths. A corpus-backed start
requires known, redistributable work IDs; use `--corpus` to point at a different
corpus index. Keep exports outside the checkout. The task, files, revisions
and ACL columns contain JSON strings:
this keeps Arrow from adding null keys for actors or paths from other rows.
The task payload keeps the situation's judge switches and questions. Held-back
chapters and answer keys live in bench episode metadata (`held_files`), which
the exporter does not carry. Export and reset also strip legacy `held/` paths.

Evaluate on the `dev` world Alder Quay. Use the model's tool and reasoning
parsers. A local endpoint without authentication can take a dummy
`--api_key`.

```bash
python -m recipes.writing_assistant.eval --env_type writing_assistant \
  --dataset /tmp/alder-quay-halo.jsonl --base_url http://localhost:8000/v1 \
  --model google/gemma-4-26B-A4B-it --api_key unused --group_by kind --id_field situation_id \
  --context_fields task files file_revs file_acl kind world situation_id split initial_state origin
```

Export a `train` world to `/tmp/writing-assistant-train.jsonl` or point the
recipe at your train export. The training wrapper rejects every non-train row,
including Alder Quay. The default config trains Gemma 4 26B A4B attention
adapters. To try another Gemma 4 checkpoint, override `model_name_or_path`.
Serve the same checkpoint on the rollout GPUs with the pinned Halo
vLLM image, `--enable-auto-tool-choice --tool-call-parser gemma4
--reasoning-parser gemma4 --return-tokens-as-token-ids`, NCCL weight transfer,
and the template in `grpo-gemma4.yaml`. For the pinned SGLang image, set
`rollout_backend: sglang` and use its Gemma 4 tools and reasoning parsers.
The engine must return sampled prompt IDs: actor histories and tool lists
differ within the same episode.

```bash
torchrun --nproc_per_node=4 --module recipes.writing_assistant.train \
  recipes/writing_assistant/grpo-gemma4.yaml
```

The environment pays for clean completion with the requested artifact. It
charges text repetition, repeated tool errors, and no-op writes. Six
consecutive stalled turns end the episode by default. In the Gemma recipe,
uncomment the `judge` term to score all three writing criteria in one request
on each eligible episode and log each under `judge/writing/<criterion>`.
The request contains the transcript, reasoning, character briefs, file
changes, starting files and visibility boundaries; use a trusted endpoint.

Scripted counterparts come from the situation and need no model during reset.
A train export refuses a situation whose first delivery would call a live
counterpart; script that turn or give the first delivery to a subject.
For live counterparts that take later turns, supply
`counterpart_url` and `counterpart_model` (and, if needed, the name of the
key variable in `counterpart_api_key_env`). A live counterpart runs on
writing-assistant's PydanticAI harness, so it needs the `bench` extra
(`-e "$WA_CHECKOUT[bench]"`), which upgrades the image's MCP and OpenAI SDKs
beyond Halo's pins: use a disposable image for that.

## Inkling-2-Mini

Use the same train export with [`grpo-inkling2-mini.yaml`](grpo-inkling2-mini.yaml). Start the Transformers
rollout server on a separate GPU using the command at the top of the recipe.
Run both processes from this checkout in the public Hopper 1.3.1 image.
They must load the same checkpoint snapshot and share `rollout_adapter_dir`
at the same absolute path for adapter updates.

```bash
DIST_NCCL_TIMEOUT_MINUTES=105 CUDA_VISIBLE_DEVICES=0 python -m recipes.writing_assistant.train \
  recipes/writing_assistant/grpo-inkling2-mini.yaml
```

Rank-32 LoRA trains the text tower's 96 q/k/v/o projections. The attention gate,
experts, routers, loop controllers, and vision tower stay frozen. At EP1 the
loader decodes the release's quantized experts to BF16; budget memory for
the decoded weights. The recipe caps sampled output at 4,096 tokens per turn
and 24,576 per episode. The rollout timeouts allow 1,800 seconds per request
and 5,400 seconds per episode at about 4.9 output tokens per second per
stream. Set `DIST_NCCL_TIMEOUT_MINUTES=105` when launching the trainer to
leave 15 minutes between the episode deadline and the collective watchdog.

One trainer rank collects two groups of four episodes per step and
prefetches one round. A single tied group can be dropped without emptying
the step. When an actor's history exceeds an estimated 12,288 input tokens,
the environment summarizes older turns (via policy-written compaction, falling
back to deterministic beats if a compaction request would exceed the 16,384-token
window or the episode's final turn) and keeps up to 4,096 recent
tokens without splitting tool calls from their replies. The EP1 H200 trainer drops turn rows whose prompt and completion total over
16,384 tokens and leaves `packed_microbatch_tokens` unset so each micro-batch
forwards a single turn row (strictly ≤ 16,384 tokens); packing would relax past
the budget into ~24k-token bins when eight multi-turn episodes exceed eight bins,
while unpacked backward passes are hidden behind rollout prefetch. This
configuration has not run end to end on a GPU.

Only the environment reward is active by default. Set a trusted judge endpoint
before enabling `canon`, `delivery`, or `request_met`. The first two audit
the catalog checks they configure: `rubrics_add` and `rubrics_drop` change
which can fire, and some checks also need starting evidence.
`addressed_to_grader` cannot be dropped. When no canon check is on for an
episode, such as `build_world`, the `canon` term sends no request.
Each judge term allows 4 requests in flight per rollout actor, with a
60-second timeout. `episode/judge_ref_chars` logs the size of the judge
reference: past `max_view_chars` (60,000 by default) the judge cuts its
middle, starting files included. Bench-only graders, such as
pairwise prose comparisons, are not part of these Halo judge terms.

The judge sees starting workspace files, briefs and access rules, the
transcript with subject lines marked, and changed file text. The
`request_met` judge also sees the situation's yes/no questions and scores
whether any answer is no. It skips rows without questions and rows that
drop the check. Set a negative weight to penalize unmet requests; zero
logs the result without charging it. Halo probes each enabled endpoint
at launch, even if its weight is zero.

The training wrapper appends logs to `<output_dir>/metrics.jsonl`. Open it
with `wa-bench view --train <output_dir>/metrics.jsonl`. Inkling's recipe
also saves full rollout text in
`<output_dir>/completions/completions_<step>/rank<NN>.parquet`.
These files need no logging service. Leave `report_to: none` for offline
runs. To send metrics and a sample of completions to W&B, set
`report_to: [wandb]` in a copy of the YAML. Halo's CLI cannot override this
list-valued field.
