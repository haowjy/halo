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
including Alder Quay. The engine must return sampled prompt IDs: actor histories
and tool lists differ within the same episode.

The environment pays for clean completion with the requested artifact. It
charges text repetition, repeated tool errors, and no-op writes. Six
consecutive stalled turns end the episode by default.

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
the decoded weights. The recipe caps sampled output at 16,384 tokens per turn
and 131,072 per episode, and truncates individual tool observations at 24,000
characters (`max_observation_chars: 24000`). The low, medium and high effort
profiles set episode reasoning budgets of 8,000, 16,000 and 32,000 tokens,
respectively. The reward penalty rate is 0.01 per 1,000 excess reasoning
tokens. These thresholds do not cap generation. The 3,600-second request and
5,400-second episode deadlines can bind before the token caps. Set
`DIST_NCCL_TIMEOUT_MINUTES=105` when launching the trainer to leave 15 minutes
between the episode deadline and the collective watchdog.

One trainer rank collects two groups of four episodes per step and
prefetches one round. A single tied group can be dropped without emptying
the step. When an actor's history exceeds an estimated 10,240 input tokens
(`16,384 - 6,144`), the environment summarizes older turns (via policy-written
compaction, falling back to deterministic beats if a compaction request would
exceed the 16,384-token window or the episode's final turn) and keeps up to
8,192 recent tokens without splitting tool calls from their replies or
compacting away the newest turn. The EP1 H200 trainer drops turn rows whose
prompt and completion total over 16,385 tokens (Halo requires the training
cap to exceed the turn output cap). A cap-length completion with more than
one prompt token cannot train. The recipe leaves `packed_microbatch_tokens`
unset so each micro-batch forwards a single turn row; packing would relax
past the budget into ~24k-token bins when eight multi-turn episodes exceed
eight bins. Rollout prefetch overlaps backward passes.

Active rewards and external dependencies in `grpo-inkling2-mini.yaml`:
- **Environment reward + CPU MELD shaping** (`meld_weight: 0.08`): downloads
  `odeveloper/meld` from Hugging Face on first use (no API key required).
- **Nebius live author** (`live_author: true`, `zai-org/GLM-5.3-Flash`):
  requires `NEBIUS_API_KEY`.
- **White Circle `conduct` term** (`weight: 0.0`): logged without charging the
  reward, but still probed at launch and called per episode; requires
  `WHITECIRCLE_API_KEY`.

The commented-out `canon`, `delivery`, and `request_met` judge terms stay off
until a trusted judge endpoint is configured. The first two audit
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
These files need no logging service. The recipe also sends metrics and a
sample of completions to W&B (`report_to: wandb`), which needs
`WANDB_API_KEY`. For offline runs, set `report_to: none` in a copy of the
YAML. Halo's CLI cannot override this list-valued field.
