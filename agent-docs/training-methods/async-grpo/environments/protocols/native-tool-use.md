# Native Tool-Use Environments

`NativeToolUseEnvironment` (`halo/environments/protocols/native_tool_use.py`) runs the OpenAI/vLLM function-calling protocol: the environment advertises tool schemas, the server's `--tool-call-parser` extracts the calls, and each result returns as a `tool` message.

Serve the model with its family's parser: the trainer refuses a server with none and raises on a wrong one ([Tool calls](../../episodes.md#tool-calls)).

Presets: `native_math` (`calculate`, `python`), `native_coding` (`python_repl`), `native_combined` (math, python, search, simulated files; `search_backend` names the search backend as on [`qa_search`](../tasks/qa-benchmarks.md#configuration)). `qa_search`, `exam_qa`, `swe`, `code_contests`, `codeforces` and `mcp` build on the same protocol, so this page applies to them.

## Configuration

```yaml
environment_type: native_math

environment_kwargs:
  max_tool_calls_per_turn: 5
  turn_overflow_penalty: 0.1
```

| Knob | Default | Effect |
|---|---|---|
| `max_tool_calls_per_turn` | `5` | Calls executed per turn, at least 1; extras are dropped from the stored message |
| `no_tool_use_penalty` | `0` | Charged once on an episode that made no tool call |
| `turn_overflow_penalty` | `0` | Charged once on a truncated episode |
| `length_cutoff_penalty` | `0` | Charged per recovered unproductive turn (engine-cut, or neither a tool call nor visible content). The turn that exhausts the recovery cap, or lands on the last turn, pays `turn_overflow_penalty` instead |
| `tool_budgets` | `{}` | Per-tool episode caps, `{tool: cap}`; `0` disables a tool ([Tool budgets](#tool-budgets)). Refused on code contests, which set their tools' budgets with `max_submissions` and `max_test_calls` |
| `system_prompt` | `None` | Prepended as the episode's system turn |

The [common knobs](../README.md#common-knobs) apply too.

## Tools

- `calculate` evaluates one `expression` of restricted arithmetic and math functions.
- `python` and `python_repl` run a Python REPL, in-process and import-free by default.
- `web_search` takes a `query` and an optional `max_results` (default 5).
- `read_file`, `write_file` and `list_files` work on a simulated per-episode file store.

The builders in `halo/environments/tools/toolsets.py` return registries: `build_math_tools`, `build_code_tools`, `build_python_tools`, `build_search_tools`, `build_simulated_file_tools` and `build_combined_tools` with no sandbox session, `build_session_{code,bash,file}_tools` bound to the episode's persistent [sandbox session](../sandbox.md). `NativeToolRegistry.combine(a, b)` composes two. Pass `sandbox=` a `SandboxExecutor` to run code in a real interpreter with imports ([Choosing a backend](../sandbox.md#choosing-a-backend)).

### Pi tools over a sandbox session

`build_pi_tools(session_getter)` in `halo/environments/tools/pi.py` binds pi's default `read`, `bash`, `edit` and
`write` to a Bubblewrap session. Set `include_search=True` on the tool and prompt builders to add `grep`, `find` and
`ls` and list them in the system prompt. The prompt omits pi's host docs and session
metadata. Both builders take the visible workspace path (`/sandbox` for Bubblewrap). Set `max_observation_chars=0`
on the environment to keep Halo from truncating the tools' own replies.

`read` keeps the first 2,000 lines or 50 KiB. It shows text without line numbers and counts offsets from 1.
`edit` matches every replacement against the original file and writes nothing if a match is missing, ambiguous
or overlaps another edit. `grep` searches file contents, `find` matches paths by glob, and `ls` lists one
directory including its dotfiles. Their default limits are 100 matches, 1,000 results and 500 entries
respectively, all capped at 50 KiB.

Search is one standard-library Python program (`halo/environments/tools/pi_search.py`) run inside Bubblewrap
with a 15-second limit, so it behaves the same in every image and needs neither ripgrep nor fd installed.
`grep` and `find` include dotfiles, skip `.git`, and honor common patterns in workspace ignore files
(`.gitignore` and `.ignore`, plus `.rgignore` for `grep` and `.fdignore` for `find`). `grep` takes Python
regular expressions and skips files containing a NUL byte. Globs support `*`, `?`, character classes and
`**` for crossing directory levels. Both walk paths case-insensitively sorted, and `find` sorts its results
the same way before applying the limit.

`bash` keeps the last 2,000 lines or 50 KiB and retains the workspace log when it cuts the output.
Its optional `timeout` sets a wall-clock limit; there is no default wall-clock limit.

Morphometry enables the search tools and sets `managed_bash=True` on both builders. This replaces stock `bash`
with Meridian's managed Bash interface and adds `bash_manage`. Use `bash(command, background=true)` to start
in the background. Otherwise a command still running after `timeout_min` (1–59, default 4) moves to the
background without stopping. Use its `bash_id` with `bash_manage` to check output, wait, kill, or detach;
`list` shows running background jobs. Set `include_completed=true` to include background jobs that have
finished. Detaching or killing a job clears its pending notice. A detached job still stops when the episode
ends. Unread completions appear in the next tool observation.
Managed Bash keeps a combined stdout/stderr log inside the jail rather than separate streams. It has no
Meridian wait hold, terminal panel, or cross-agent management. The tool jail stops before grading or
workspace cleanup; grading uses separate runs with their own limits.
Both Bash variants report the [shell jail CPU time limit](../sandbox.md#episode-shell-jails) when the command
returns a `SIGXCPU` status. Managed Bash also names it in the background job's completion notice. A bare
`SIGKILL` status does not identify the cause.

File tools accept workspace paths only and do not follow symlinks. For a PNG or JPEG filename, `read` returns an
image and a short note instead of UTF-8 text. It refuses files over 16 MiB or 16,777,216 source pixels, and scales
the image to fit within 1,024 pixels on each axis, without enlarging smaller images. Set `image_max_edge` on `build_pi_tools` to change
that cap. The directory listing uses case-insensitive Python sorting. Halo adds `Error:` to failures.

### Image replies

A native tool can return a list of text and image parts instead of a string. For example:

```python
[
    {"type": "text", "text": "Rendered preview"},
    {"type": "image", "image": png_bytes},
]
```

Use PNG/JPEG bytes, a local path the tool is allowed to read, or an inline base64 image data URL. Halo snapshots
paths as data URLs before the request and refuses remote URLs. Observation truncation caps only the text. Images
stay attached to their original tool call in later turns and in saved trajectories; don't save trajectories that
contain images you cannot share. See [Image turns](../../episodes.md#image-turns) for training and serving limits.

## Reward

The grade, first rule that applies:

1. An episode that never completed grades 0.
2. A `validator` callable in the row's context decides, 1 or 0.
3. Else the row's `answer`, all-or-nothing (exact match, then numeric). A null `answer` cell grades 0 and marks the episode `episode_invalid`, so it leaves the group baseline.
4. Else completing the episode grades 1 (not under [`swe`](../tasks/swe.md#reward), which has no completion fallback).

The reward's `environment` term prices the grade as `reward/objective` ([Reward Terms](../../../grpo/rewards/README.md#environment-arm)). Shaping adds on top:

- Per call (`reward/turn_shaping`): `+tool_success_reward` / `-tool_error_penalty`, up to `tool_reward_cap`.
- Per episode (`reward/tool_shaping`): the three penalties in [Configuration](#configuration). Overflow is charged on any truncated episode, including one killed mid-flight, but not on one its driver lost.
- A call that ends on a sandbox fault is booked by its class and ends the episode ([Sandbox faults](../sandbox.md#sandbox-faults)).

### Tool budgets

- A call over its `tool_budgets` cap is refused as a tool error and spends no budget. The reply, `Error: Not executed: this task's budget for <tool> is spent.` (a tool's own `budget_message` replaces the text after `Error:`), names neither the cap nor the calls left.
- A call to a tool capped at `0` gets the same reply; it is a tool error but not a refusal (`ToolDisabled`).

### Argument binding

Every call is checked against the tool's schema before it runs or spends budget (`halo/environments/tools/definitions.py`). A call that fails is refused as a tool error and never ends the episode:

- `Error: <tool>: unknown argument '<name>'; its arguments are …`
- `Error: <tool>: missing a required argument: '<name>'`
- `Error: <tool>: code must be a string, got list` answers a list or object for a `string` parameter. A number or boolean there reads as its Python string (`5` as `5`, `true` as `True`), and a null as the argument left out.
- Use JSON numbers for `number` and JSON booleans (`true` or `false`) for `boolean`. A null for an optional number or boolean leaves the argument out.
- `Error: <tool>: <name> must be one of …, got …` answers a value outside the parameter's `enum`.
- ``Error: <tool>: not run — the stdin argument ends with a stray `</stdin>` tag, …`` answers a `string` value that ends, past trailing whitespace, in its own parameter's closing tag. The check runs only on a parameter declared with `refuse_closing_tag` (code contests' `code` and `stdin`), where such a tag is the call's own markup leaked into the value. The tag elsewhere in a value, another parameter's tag, or any value of a parameter that does not opt in (an MCP tool's) binds.

Unparseable `arguments` (neither JSON nor a Python literal) bind as none. An MCP property with no top-level `type` takes any value. A call to a tool that does not exist gets an observation listing the real tools.

### Untrainable turns

Three kinds of turn earn nothing and train only on a negative advantage ([Untrainable turns](../../objective.md#untrainable-turns)):

- a turn the engine cut at its token cap;
- a turn with neither a tool call nor visible content (a stop inside its reasoning);
- a turn whose every call was unknown or refused unrun: arguments that do not bind, a spent `tool_budgets` cap, or its handler's `ToolCallRefused`.

A cut or empty turn is nudged and retried within one shared cap ([Unproductive turns](../../episodes.md#unproductive-turns)). A tool call salvaged from a cut turn is never executed; it stays on the turn for a judge's view ([What a judge reads](../../../grpo/rewards/judge.md#what-a-judge-reads)). When the engine's parser returns the unfinished call (vLLM's `qwen3_xml` does), the nudge says the call ran past the length limit.

## Dataset

`{"prompt": str | list[dict], "answer": Any}`.

- For the native presets `answer` is optional: without one, every completed episode grades 1. Subclasses that grade only against it require it ([`requires_answer`](../README.md#common-knobs)).
- Extra columns reach the environment only when the training script's `context_fields` names them.

## Evaluation

```bash
python scripts/environments/inference/eval_env.py \
    --env_type native_math --dataset <hf-id-or-dir> --split test \
    --prompt_field prompt --answer_field answer \
    --base_url http://localhost:8000/v1 --model <served-model> --num_examples 20
```

The endpoint needs tool calling enabled. Flags and the `--training_config` contract: [Evaluation](../../evaluation.md).

## From Python

A custom tool set goes through the constructor ([A custom tool](../custom.md#a-custom-tool)):

```python
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.toolsets import build_combined_tools

env = NativeToolUseEnvironment(tool_registry=build_combined_tools(), max_turns=10)
```

`AsyncNativeToolUseEnvironment` runs a turn's tool calls concurrently; use it for I/O-bound tools.
