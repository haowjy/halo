# Writing Assistant on Halo

Run from the Halo checkout inside the Halo image, with a checkout of
`writing-assistant` mounted in the image. Install it into the image's Python
environment for this run. Leave Halo's dependency files alone. Ray workers must
be able to import both checkouts. Install the core package without extras: it
needs only `pydantic` and `regex`, leaves the image's MCP and OpenAI SDKs at
Halo's pins and adds no `uv pip check` errors. The recipe's CPU tests use this
setup; it has not been validated for a GPU rerun.

```bash
uv pip install --system --no-build-isolation -e "$WA_CHECKOUT"
uv pip check
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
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

The environment pays for clean completion with the requested artefact. It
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
Run both processes from this checkout in the public Hopper 1.3.0 image.
They must load the same checkpoint snapshot and share `rollout_adapter_dir`
at the same absolute path for adapter updates.

```bash
CUDA_VISIBLE_DEVICES=0 python -m recipes.writing_assistant.train \
  recipes/writing_assistant/grpo-inkling2-mini.yaml
```

Rank-32 LoRA trains the text tower's 96 q/k/v/o projections. The attention gate,
experts, routers, loop controllers, and vision tower stay frozen. At EP1 the
loader decodes the release's quantized experts to BF16; budget memory for
the decoded weights. The recipe caps sampled output at 4,096 tokens per turn
and 24,576 per episode. It prefetches one rollout round. When an actor's
history exceeds an estimated 24,576 input tokens, the environment summarizes
older turns and keeps up to 12,000 recent tokens, without splitting tool
calls from their replies. This recipe has not run end to end on a GPU.

Only the environment reward is active. Enable the commented `canon` and
`delivery` terms after setting a trusted judge endpoint. Checks switch off
based only on the situation's catalog and starting evidence.
The judge sees the starting files (except `held/`), actor briefs and access
rules, and the transcript with subject lines marked and changed file text
appended. Halo probes the endpoint even if the term's weight is zero.
