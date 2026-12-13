# Science exercises

The `science_tasks` environment gives an agent a disposable Bubblewrap workspace with pi tools.
PubMedQA tasks ask the agent to identify a study among distractors, give its PMID and answer
yes, no or maybe, and quote at least 20 consecutive characters from its methods or results.
The quote must also appear in a successful tool reply, including a shell reply. The dataset
excludes conclusions and uses article-level permissive licenses for all abstracts.

Research compute tasks join synthetic study tables and apply the workspace protocol. They cover
pharmacokinetics, diagnostic accuracy, enzyme kinetics, and differential expression. The grader
requires workspace tool use and checks every named endpoint within its absolute tolerance.
Both families accept JSON in a Markdown fence or surrounded by prose.

Inside the Halo image, build a dataset from the PubMedQA `pqa_labeled` Parquet file and a directory
of PMC OAI-PMH `pmc_fm` records named `PMC<id>.xml`. Save the [upstream PubMedQA license](https://github.com/pubmedqa/pubmedqa/blob/master/LICENSE)
alongside the Parquet file for attribution. Then verify the split, recompute the numeric
answers, and replay the reports through pi:

```bash
python -m scripts.environments.science_tasks.build --directory <output-dir> \
  --parquet <pqa_labeled.parquet> --pmc-records <xml-dir> --pubmedqa-license <license-file>
python -m scripts.environments.science_tasks.self_check --directory <output-dir>
```

The candidate JSONL has `prompt` and `id`. Pass `id` in `context_fields` and use the matching
trusted JSONL as `environment_kwargs.tasks_path`. Launch with
`python -m scripts.environments.science_tasks.train <config>` and set `environment_type: science_tasks`.
The environment copies only workspace inputs into the jail, not the trusted answers or tolerances.
Check overlap with any other eval before mixing in the candidate rows.

Evaluate a trusted split with `python -m scripts.environments.science_tasks.eval --dataset <trusted.jsonl> --model <served-name>`.
The science and morphometry evals run every row unless you set `--num_examples` to a positive limit.

Use the [framing builder](scientific-analysis.md#researcher-framings) on an existing science
release to add an opening drawn from each research-compute protocol. PubMedQA already
opens with the exact research question, so the builder leaves those prompts alone and
makes no completion calls for them. It updates the trusted and candidate prompts together.

## Mixed training

Launch `scripts.environments.measure_mix.train` with
[the EP4 recipe](../../../../../examples/grpo/environmental/morphometry/qwen3.6-35b-a3b-mix-lora-ep4.yaml)
to train on both task files. Halo carries the `id` column through training, and `measure_mix` routes each
episode to the task file that owns the ID, so morphometry episodes log the same per-case metrics as a
morphometry-only run. The two files must not share IDs.

Use `python -m scripts.environments.measure_mix.eval --training_config <mix.yaml>` to reuse the mixed run's
rollout settings. Pass `--dataset` for the rows to score and override `morphometry_tasks_path` and
`science_tasks_path` in `--env_kwargs` when their trusted task records are outside the training files.

See [Pi tools over a sandbox session](../protocols/native-tool-use.md#pi-tools-over-a-sandbox-session) for
search and [Code Execution Sandboxes](../sandbox.md) for namespace and mount requirements.
