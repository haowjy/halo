# Scientific analysis tasks

The `morphometry` environment runs local scientific analyses in Bubblewrap. A task provides a lab
protocol and either a volume, a labeled fluorescence stack, or a set of plate-reader recordings.
The model writes or repairs `measure.py`, or files a record for the visible case without changing
the script. Use the [native tool protocol](../protocols/native-tool-use.md).

A release directory holds `train.jsonl`, `eval.jsonl` and the input library `crops/`. Point
`environment_kwargs.tasks_path` at one JSONL file and carry its `id` column into the environment.
Mount the same library on each actor. Do not put the generated case recipes into model prompts:
the environment exposes only the visible inputs.

## Protocols and grading

The v5 release assigns each task one protocol, including the segmentation rule, the units the lab
asks for and when the method cannot produce a valid number. Bone tasks measure volume, local sphere
widths, connectivity, surface or annotations. Plate tasks use actual run timestamps, controls and
plate layouts. Microscopy tasks quantify reviewed nucleus labels; they do not assess segmentation.
Eval has separate bone specimens and plate layouts, an unseen bone protocol, and an unseen
microscopy domain.

The grader recomputes the science. It reads named quantities with units from the requested record
or an equivalent JSON, CSV, Markdown or text record. A heading or key may join a metric's words
with any separator and carry its unit as a suffix (`hippocampus_volume_mL`, `TV (mm^3)`). Prose names
a metric by its exact spelling, which may carry a joined unit suffix (`ec50_um: 0.35`). On a
concentration, a case-folded `nm`, `um` or `mm` reads as molar. A reading
without a unit counts in the unit the request names for that metric, in any spelling the grader reads
(`percent`, `hours`, `mm⁻³`); when the request only asks for units, it fails. Columns that name no
metric are ignored. It does not score table layout or require an
evidence block on v5. For a script task it runs the submitted `measure.py` without arguments in a
fresh jail for each hidden input, with 10 seconds per input. A refusal needs a true reason and no
measurement; an always-refuse script earns nothing.

Each graded episode stores its cases' perturbation and score under `case_grades` in the trajectory
info; a case without a perturbation reads `none`. Valid zero-score failures (such as a missing
script, truncation before submission, or a sandbox fault the agent caused) record `0.0` for each of
the task's cases, while invalid episodes (an infrastructure fault included) and generation errors leave
`case_grades` unset. Cases with `none` or
`reconstruction` count as unaltered and every other perturbation as perturbed. Training logs each
episode's mean over each group as `morphometry/unaltered_case_score` and
`morphometry/perturbed_case_score`, leaving out a group the episode did not grade.
`python -m scripts.environments.morphometry.eval` ends by logging case count and mean score for both
groups and for each perturbation.

## Release checks

Generate task records in the Halo image and place them beside the prepared library:

```bash
python -m scripts.environments.morphometry <release>
python -m scripts.environments.morphometry.self_check --directory <release> --workers 8
```

Prepare real bone volumes with `python -m scripts.environments.morphometry.volume_sources <real-bone-root> <scan-jobs.jsonl> --domain bone`.
Each job names a `source`, `id`, `animal_id`, `archive` under the source's raw folder, and `format`.
DICOM jobs supply expected `spacing_um`. Raster jobs select numbered reconstructed slices with
`slice_pattern` and supply `sections` and `spacing_um` unless a reconstruction log provides them. Use
`reconstruction_log_pattern` if that log is not an `_rec.log` beside the slices, and `scout_indices` if localizer images share the
reconstruction numbering. Scouts must have different dimensions and sit at the ends of the numbered range.

For aligned reference TIFFs in a raster ZIP, set `label_slice_pattern`,
`first_index`, and `bone_label_ids`. Both stacks must have the same ordered slice indices and grid; the
combined mask excludes any labels not listed as bone, and the original classes stay in `labels`. Indexed reference TIFFs keep the class IDs, not their display colors.

The `tiff_stack` format reads the spacing from a multipage TIFF's calibration, or uses a supplied `spacing_um` when
the TIFF lacks it. A TIFF stack can be uncompressed or compressed with bzip2. DICOM jobs can name the two aligned HASI
NRRD label files in `labels`. DICOM and NRRD reading require pydicom and pynrrd; RAR reading
requires libarchive and its Python package. The converter preserves stored gray levels and
writes the scan, mask, physical spacing, source metadata, and crop anchor to the volume library.

`spacing_zyx_mm` stores each axis in millimeters; `voxel_size_um` gives the largest edge in micrometers.
Masks are supplied labels or exploratory intensity thresholds, not anatomical marrow masks.
Set `mask_xy_radius_fraction` to fit and apply the threshold only inside a centered cylinder when
a bright sample holder surrounds the specimen.
Middle-slice previews show the scan and mask side by side. Set `--min-free-gib` to stop before starting
a scan when the disk has less free space than your reserve plus scratch allowance.

The bone-first builder (`python -m scripts.environments.morphometry.bone_release`) splits Lee scans
by the pair in `animal_id` and otter scans by specimen. Both permit sphere measurements. It keeps the
converter's mask method in the specimen manifest and each axis of voxel spacing in the crops. A
real-intensity dataset needs a source policy; use `--source-policies` to add one or `--exclude-source`
to leave that dataset out deliberately.

The bone crop library is built by `scripts/environments/morphometry/crop_library.py`.
For v5, prepare the assay and microscopy files with `scripts/environments/morphometry/dataset_library.py`
using the original source archives. TIFF decoding is only needed when preparing that library,
not when running the environment. The generated source manifests record the files and checksums.
Use `--legacy` when generating the v4 bone-only task bank.


## Whole-bone placement

A whole-bone case gives the analyst a downsampled micro-CT scan, its spacing, a fixed
intensity cutoff and a methods note. It does not provide a region mask. The note places
the start of a 1 mm trabecular slab 0.1 mm from the growth plate toward the shaft.
The region includes marrow. The task uses a margin from the outer bone contour
to exclude cortex: 0.17 mm for HASI and Ranzoni, and 0.28 mm for Stephens.
This follows the landmark-based sampling approach in the [rodent micro-CT guidelines](https://doi.org/10.1002/jbmr.141);
the distances are the task's definition. The long axis can occupy any array axis in
either direction. Each hidden scan is from another animal. The scan array is at most 50 MB.

The script writes a Boolean `region.npy` on the input grid and a JSON report with TV,
BV and BV/TV. Placement earns half the score if both slab endpoints and its length
are within 0.15 mm of the reference, at least 90% of the submitted mask is inside the
reference compartment, and the mask covers at least 70% of the reference region.
A mask that fails any placement check earns zero. Once placement passes, the
other half uses the usual metric tolerances against measurements recomputed on
the submitted mask. A clipped landmark calls for a refusal with neither a mask
nor measurements. These tasks require pointer mode.

Prepare the whole scans, then add the tasks to a frozen flexible release:

```bash
python -m scripts.environments.morphometry.whole_bone_prepare <converted-volumes> <frozen-release> <prepared> <qc>
python -m scripts.environments.morphometry.whole_bone_release build <frozen-release> <prepared> <candidate>
python -m scripts.environments.morphometry.whole_bone_release verify <frozen-release> <prepared> <candidate>
python -m scripts.environments.morphometry.self_check --directory <candidate> --pointer-mode
```

The preparation ledger records exclusions and the QC folder shows each candidate
placement. Review the overlays before building. If a landmark is ambiguous or
a region crosses the cortex, record the exclusion in the ledger and omit that
specimen's prepared archive. The builder locks animals to their original
splits and uses Stephens scans only for evaluation. It updates the source
attribution and keeps the original task rows byte for byte except write rows
with an empty starter. In those rows it removes the starter file entry and
clears its layout path. Add `--whole-bone-only` to self-check to run the added
tasks without rerunning the original ones.

Generate the explorer QC index from the latest placement ledger. Supply the
reviewed overlays with `--render-dir`; repeat it if the newly accepted scans
are in a separate directory. Exclusions without a reviewed reference show
the long-axis scan without a physis line or mask.

```bash
python -m scripts.environments.morphometry.whole_bone_qc <candidate> <converted-volumes> <atlas> \
  --render-dir <reviewed-overlays>
```

## Researcher framings

A reviewed task has two parts. The measurement request tells the analyst what to measure.
A key-free open-weight chat endpoint rewords it; the builder fills the exact metric names
after review. A separate pass drafts delivery wording around slots for the filenames,
script behavior, and report rules. The builder fills these slots from the source records.
The draft must use every slot once; only connective words can appear outside slots.

Request pools are keyed by split and template: 46 train and 21 eval for morphometry v6,
and four compute templates in each science split. Delivery pools are keyed by split and
shape: 12 train and 16 eval for v6 (task family and output format), and one numeric JSON
contract in each science split. For science compute, the measurement request starts
from the public protocol's lead. The numeric JSON instructions go in the delivery contract. PubMedQA keeps its
source question and evidence instructions verbatim.

MELD ranks passing requests on CPU from the local Hugging Face cache. The builder sends at most
two requests at once, disables thinking, and caps each completion at 96 tokens. The default is
five drafts per pool, including a slot for the more conversational voice. Set `--framing-variants`
to raise the target. With `--sample N`, the capture takes up to N pools of each kind.

```bash
python -m scripts.environments.morphometry.rewrite <source-release> <capture-dir> \
  --mode per-framing --endpoint <base-url-ending-in-v1> --model <served-name> --workers 2
```

Capture does not build a release. Mark each row of `framing-review.jsonl` with
`"faithful": true` or `"faithful": false`. Compare the whole `original_prompt` and `prompt`
for the representative task. Use the protocol excerpt to check the study scope; do not
approve a draft that changes what should be measured or how. The automatic checks catch
missing metric placeholders, changed literals and known unsafe wording. They cannot
prove that a paraphrase means the same thing. For a delivery row, check the rendered
contract too: the phrasing should make each action clear in its new position. New
connective words alone do not count as a new structure. Add a text `review_note` if needed.

Use `--top-up` with a fully marked sheet from the same kind of capture. It drafts only for
pools with fewer than three approvals, including pools absent from the sheet.
`--framing-variants` sets the target number of new drafts per short pool. The rewriter
does not see the previous drafts or review notes.

```bash
python -m scripts.environments.morphometry.rewrite <source-release> <new-capture-dir> \
  --mode per-framing --top-up <reviewed-sheet> --framing-variants 8 --attempts 4 \
  --endpoint <base-url-ending-in-v1> --model <served-name> --workers 2
```

Mark the appended rows, initially `"faithful": null`, before building. The offline builder
assigns up to three approved drafts per task. A short pool gets one fallback using the
original lead and the exact metric list. The seed controls assignment and which wording
becomes the runtime prompt. The report lists short pools under `pools_below_approval_target`.

The seed also picks a delivery phrasing and puts it before, after or inside the measurement
request. A shape with fewer than three approved structures keeps its fixed delivery
contract; `delivery_coverage` in the report lists how many tasks fall back in each shape.

With `--request-only`, the runtime prompt contains just the measurement request. This
option prepares a release for a separate delivery step; the current environment does not
automatically read or present that contract. In both modes, `delivery-contracts.jsonl` carries
the delivery text and its placement by task ID. Keep it with the review sheet, request and
delivery pools, variants and report. Verification and the morphometry self-check reconstruct
the release from those records.

```bash
python -m scripts.environments.morphometry.rewrite <source-release> <new-release> \
  --mode per-framing --approvals <capture-dir>/framing-review.jsonl
python -m scripts.environments.morphometry.rewrite <source-release> <new-release> --verify
```

For the explorer, `template` names the pool within a split. A request row keeps its old
opening or protocol lead in `framing_source`, its filled request in `framing`, and the
pre-fill form in `request_template`. Delivery rows have `kind: delivery`, the filled delivery
in `framing`, and its slots in `delivery_template`. Both kinds carry the whole
`original_prompt` and the representative `prompt`. In `prompt-variants.jsonl`, use the variant's `prompt` as displayed at
runtime; do not append the old fixed block. Opening-only releases can still be verified.

For an unreviewed canary, use `--mode per-task` with the endpoint, model and
`--sample <task-count>`. This mode uses the stricter wording checks and keeps the original
prompt on a task with no passing draft. Both modes log rejected completions in
`rejected-drafts.jsonl`. In a release, `prompt-variants.jsonl` records the alternatives and
which one is active. The runtime reads only the usual `prompt` field.

## Flexible workspaces

The flexible release varies the protocol's location and presentation, the case input paths,
and the starter's path if supplied. The protocol still sets the scientific rules.
Every case for a task uses the same input layout. Held-out tasks reserve protocol paths,
input directories and starter paths that training does not use.

The request names the measurements, units and report form. With `pointer_mode: true`,
the environment asks where to find the result after the model finishes. An output that holds
report text instead of a path (a newline, `:`, `{` or `}`) is asked for once more. For script tasks, the
grader runs the submitted command on fresh hidden inputs. It copies text helper files at their
submitted paths without replacing case inputs. It reads the named file if the command produces one
holding a reading, and otherwise grades the command's captured output. An explicit `stdout` pointer selects
only the captured output. For a single-case report the grader reads the named file from the
visible workspace, falling back to the model's last work message, or reads that message directly
if the pointer says `reply`.

The grader reads every supported format whatever the request asked for. A whole JSON record, a
printed Python dict (NumPy scalars such as `np.float64(0.35)` included) or else the last JSON
code fence that parses is authoritative over any table or prose around it. Otherwise it tries the
requested format strictly, then the file's own extension, then the other formats. On a task with
`strict_report_format`, each measured case records `format_matched` and loses 0.05 when its
record came in another format; the numbers are graded the same either way. A refusal must not
give measurements in any supported format. External judges see the episode only up to that last
work message, which is also their final answer: the pointer exchange is cut.
Science compute keeps numeric JSON as its final answer, and PubMedQA is unchanged.

Start from the original task release and the reviewed opening sheet. Capture produces
a sheet for review without writing task records. Mark the passing requests before building.
The builder skips invalid candidates with a reason. It assigns approved requests jointly
across pools (split, task template and output format), without near-duplicate requests across
splits. For a full measurement build, the delivery wording cap defaults to ten percent of a
split, with a minimum of eight tasks.
A draft can serve at most four tasks in a pool with enough distinct drafts. The builder
reports how many more drafts undersupplied pools would need at that limit and refuses to
publish when it cannot assign every task under the applicable limits.

Use a fresh capture path and `--top-up <reviewed-request-sheet>` for pools the assignment
could not cover. Science also tops up pools short of the four-use quota and defaults to
64 attempts per pool; measurement defaults to eight. To size each top-up pool by its draft
shortfall, pass `--top-up-pass-rate` with the expected fraction of attempts that earn approval.
To plan a top-up while review is pending, use `--top-up-unreviewed` instead. Valid pending drafts count toward coverage, but their
review marks do not change.

```bash
python -m scripts.environments.flexible_release capture <original-release> <new-review.jsonl> \
  --openings <reviewed-opening-sheet> --endpoint <base-url-ending-in-v1> --model <served-Gemma-name>
python -m scripts.environments.flexible_release build <original-release> <new-release> \
  --approvals <reviewed-request-sheet>
python -m scripts.environments.flexible_release verify <original-release> <new-release>
python -m scripts.environments.morphometry.self_check --directory <new-release> --pointer-mode
```

For a whole-bone candidate, add `--additive` instead of `--openings` when capturing
requests. This reads only rows whose request still matches its template and
writes a review sheet. It does not rewrite any candidate row. A top-up sets aside earlier rows
whose source opening or protocol changed. Capture asks for wording that avoids
phrases already at their split cap and rejects drafts that repeat them.

```bash
python -m scripts.environments.flexible_release capture <candidate> <new-review.jsonl> \
  --additive --endpoint <base-url-ending-in-v1> --model <served-Gemma-name>
```

Apply the joint Neon and Opus reviews to a new directory with `build --additive`.
Only prompts that still match their templates change. The builder keeps the source's
recorded phrase caps and counts inherited and added prompts together. A phrase
already at its cap cannot appear in an added prompt. The additive release records
the policy and caps for verification. A pool with fewer approved drafts than it
needs at four uses per draft stops the build. Repeat `--approvals` for merged
sheets and send every source capture to `--capture`.

```bash
python -m scripts.environments.flexible_release build <candidate> <reviewed-release> \
  --additive --approvals <reviewed-sheet.jsonl> --capture <capture.jsonl> <top-up.jsonl>
python -m scripts.environments.flexible_release verify <candidate> <reviewed-release> \
  --additive --capture <capture.jsonl> <top-up.jsonl>
python -m scripts.environments.morphometry.self_check --directory <reviewed-release> --pointer-mode --whole-bone-only
```

## Competition pipeline

The competition pipeline lives under `scripts/voluma/pipeline/`. It does not publish data or
checkpoints. Every output path is an argument or a path relative to the current checkout.

| Artifact | Command | Inputs |
|---|---|---|
| Task split | `python scripts/voluma/pipeline/candidate_stages/build_prelayout.py <crops> <prelayout>`; the lane builders `build_assays.py`, `build_bone.py` and `build_imaging.py` each take `<prior-release> <target>`, `build_structural.py <prior-release> <target>` builds the merged stage, and `check_assays.py` and `check_bone.py` self-check a built release | The task builders and source libraries in this checkout are public. The reviewed candidate release, review sheets and intermediate curation ledger are unpublished, so the exact `candidate15b3` bytes cannot be rebuilt from the public checkout alone. |
| Round 1 groups | `python scripts/voluma/pipeline/build_round1_slice.py --release-dir <candidate15b3> --out-jsonl <round1.jsonl> --starter-floor <floors.jsonl>` | `candidate15b3/train.jsonl`, exclusion lists and starter-floor results. The starter-floor results and exclusion lists are unpublished intermediate files. |
| Round 2 groups | `python scripts/voluma/pipeline/build_round2_slice.py --release-dir <candidate15b3> --r1-slice-jsonl <round1.jsonl> --starter-floor <floors.jsonl> --collapsed-zero-ids <ids.txt> --out-jsonl <round2.jsonl>` | The public task release plus Round 1 results and the collapsed-zero ID list. Round 1 results and the ID list are unpublished intermediate files. |
| Trained adapter | `bash scripts/voluma/reproduce_train.sh` followed by the existing `scripts/after_training/compose_lora_adapters.py` path in that script | Public `offline_grpo` Round 1 and Round 2 groups from the dataset repository, the public Halo recipe and the base model. The helper composes the two rank-32 adapters into the released rank-64 adapter. |
| 309-task eval | `python scripts/voluma/reproduce_eval.py --model <served-name> --dataset-repo <dataset> --output-path <results.json>` | Public `tasks/eval` and `assets/crops.tar.zst` from the dataset repository, plus a running OpenAI-compatible vLLM server. |
| Public-QA eval | `python scripts/voluma/pipeline/run_public_benchmarks.py --server-url <url> --adapted-model <served-name> --out-dir <results>` | Public `futurehouse/lab-bench` and `MMMU/MMMU` validation data, and one server that exposes the base and adapted model names. The server token is read from `OPENAI_API_KEY` (`--token-env` names another variable). |
| Published dataset | `python scripts/voluma/pipeline/build_unified_hf_dataset.py --out-dir <dataset> ...` with the task, SciSWE and Offline GRPO input flags | Task JSONL, SciSWE JSONL and rollout-group JSONL. The builder writes Parquet, a dataset manifest, a Dataset Card and overlap audits; it does not push to Hugging Face. |

The SciSWE-Bio follow-up uses `sciswe_bio_miner.py`, `sciswe_bio_v2_bundler.py`,
`sciswe_bio_v2_imaging_pass.py` and `sciswe_rollout.py`. It checks out public upstream repositories at
the revisions supplied by each script, verifies candidate tests in a network-disabled container, and
exports trajectories with the same offline exporter used for GRPO. These files describe the Round 3b
ablation and do not determine the released Round 2 adapter.
`build_round3b_dataset.py` builds that ablation's morphometry slice. `daytona_rollout.py` runs the
morphometry rollouts and eval in Daytona CPU sandboxes against a served model; it reads `DAYTONA_API_KEY`
from the environment.

The exact `request-review.jsonl` and language-model paraphrasing outputs used in curation are not
published inputs. Publishing those review sheets with the dataset would make the task-split build
reproducible; publishing them is a release decision, not a code change.
