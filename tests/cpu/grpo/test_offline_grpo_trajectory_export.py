#!/usr/bin/env python
"""File-task trajectories retain their prompt contract and exact-reward alignment through offline rendering."""

import json
import sys
import types
from pathlib import Path
from unittest import mock

import pytest
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

import halo.environments.rollouts.eval_runner as eval_runner
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.data.sources.loading import load_dataset_from_source
from halo.environments.episodes.content import build_image_part
from halo.environments.episodes.messages import Message, Trajectory
from halo.trainers.grpo.offline.group_rows import render_offline_grpo_row
from scripts.environments.file_task_eval import parse_args, run_task_eval
from scripts.environments.measure_mix.export_offline_grpo import main
from tests.common.repo import load_script_module

_ROOT = Path(__file__).resolve().parents[3]
_RECIPE = _ROOT / "examples/grpo/offline/qwen3_5/offline-grpo-qwen3.6-35b-a3b-measure-mix-lora-ep4.yaml"
_TOOLS = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {}}}}]
_META = {"type": "meta", "tools": _TOOLS}
_PROMPT = [{"role": "system", "content": "Measure."}, {"role": "user", "content": "Read the measurement."}]
_CALL = {
    "role": "assistant",
    "content": "",
    "reasoning_content": "Inspect the observation.",
    "tool_calls": [{"function": {"name": "read", "arguments": '{"cell": "A"}'}, "id": "call-1", "type": "function"}],
}


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _episode(task_id, sample, reward, *, image=False):
    observation = [{"type": "image_url", "image_url": {"url": "fake"}}] if image else "The reading is 42."
    return {
        "type": "episode",
        "id": task_id,
        "sample_index": sample,
        "reward": reward,
        "success": reward == 1,
        "reasoning_effort": "low",
        "group": "bone",
        "messages": [
            *_PROMPT,
            _CALL,
            {"role": "tool", "content": observation, "tool_call_id": "call-1"},
            {"role": "assistant", "content": "42"},
        ],
    }


@pytest.mark.parametrize("keyed", [False, True])
def test_export_preserves_messages_and_aligns_rewards(tmp_path, capsys, keyed):
    episodes = [
        _episode("kept", 0, 1),
        _episode("kept", 1, 0.25),
        _episode("kept", 2, 1, image=True),
        _episode("tied", 0, 0),
        _episode("tied", 1, 0),
    ]
    first = _write(tmp_path / "first.jsonl", [_META, *episodes[:2]])
    second = _write(tmp_path / "second.jsonl", [_META, *episodes[2:]])
    score_values = [0.0, 1.0, 0.5, 0.25, 0.25]
    scores = [{"score": score} for score in score_values]
    if keyed:
        scores = [
            {**score, "task_id": episode["id"], "sample_idx": episode["sample_index"]}
            for score, episode in zip(scores, episodes, strict=True)
        ][::-1]
    sidecar = _write(tmp_path / "judge.jsonl", scores)
    output = tmp_path / "train.jsonl"
    main(
        [
            str(first),
            str(second),
            "--output",
            str(output),
            "--wc-scores",
            str(sidecar),
            "--wc-passing-only",
            "--drop-degenerate",
            "--drop-images",
        ]
    )
    assert json.loads(output.read_text()) == {
        "prompt": _PROMPT,
        "tools": _TOOLS,
        "reasoning_effort": "low",
        "completions": [r["messages"][2:] for r in episodes[:2]],
        "rewards": [1.0, 0.25],
    }
    summary = capsys.readouterr().out
    assert "Kept 1 groups, 2 episodes" in summary
    assert "skipped 1 image" in summary
    assert "1 degenerate groups" in summary
    assert "100.0%" in summary


def test_export_trims_pointer_exchange_and_reports_failures(tmp_path, capsys):
    kept = [_episode("task", 0, 1), _episode("task", 1, 0.5)]
    statuses = ("ok", "retried_ok")
    kept_messages = [episode["messages"].copy() for episode in kept]
    for episode, messages, status in zip(kept, kept_messages, statuses, strict=True):
        episode["info"] = {"submit_message_index": len(messages), "pointer_status": status}
        episode["messages"].extend(
            [{"role": "user", "content": "Point me to the artifact."}, {"role": "assistant", "content": "pointer"}]
        )
    invalid = _episode("task", 2, 0)
    invalid["info"] = {"episode_invalid": True, "pointer_status": "malformed"}
    errored = {**_episode("task", 3, 0), "error": "pointer_missing", "info": {"pointer_status": "missing"}}
    source = _write(tmp_path / "source.jsonl", [_META, *kept, invalid, errored])
    scores = _write(tmp_path / "scores.jsonl", [{"task_id": "task", "sample_idx": i, "score": 1} for i in range(2)])
    output = tmp_path / "train.jsonl"
    main([str(source), "--output", str(output), "--wc-scores", str(scores)])
    row = json.loads(output.read_text())
    assert row["completions"] == [messages[2:] for messages in kept_messages]
    assert row["rewards"] == pytest.approx([1, 0.6])
    summary = capsys.readouterr().out
    assert "2 ungraded" in summary
    assert "pointer_invalid=2 pointer_total=4 pointer_failure_rate=50.0%" in summary


def test_export_passing_only_accepts_partial_keyed_scores(tmp_path):
    passing, failing = _episode("task", 0, 1), _episode("task", 1, 0.967)
    ungraded = {**passing, "sample_index": 2, "generation_error": "timeout"}
    incomplete = {**passing, "sample_index": 3, "messages": _PROMPT}
    source = _write(tmp_path / "source.jsonl", [_META, passing, failing, ungraded, incomplete])
    sidecar = _write(tmp_path / "scores.jsonl", [{"task_id": "task", "sample_idx": 0, "score": 0.8}])
    output = tmp_path / "train.jsonl"
    main([str(source), "--output", str(output), "--wc-scores", str(sidecar), "--wc-passing-only"])
    assert json.loads(output.read_text())["rewards"] == pytest.approx([1.16, 0.967])


@pytest.mark.parametrize(
    ("sidecar_row", "match"),
    [
        ({"task_id": "task", "sample_idx": 1, "score": 1.0}, "missing judge score for passing episode"),
        ({"task_id": "typo", "sample_idx": 0, "score": 1.0}, "unknown trajectory key"),
        ({"score": 1.0}, "positional scores must match all 2 episodes"),
        ({"task_id": "task", "sample_idx": 0, "score": -0.1}, "expected a score between 0 and 1"),
        ({"task_id": "task", "sample_idx": 0, "score": 1.1}, "expected a score between 0 and 1"),
    ],
)
def test_export_rejects_mismatched_passing_only_scores(tmp_path, sidecar_row, match):
    source = _write(tmp_path / "source.jsonl", [_META, _episode("task", 0, 1), _episode("task", 1, 0)])
    sidecar = _write(tmp_path / "scores.jsonl", [sidecar_row])
    with pytest.raises(ValueError, match=match):
        main(
            [str(source), "--output", str(tmp_path / "train.jsonl"), "--wc-scores", str(sidecar), "--wc-passing-only"]
        )


@pytest.mark.parametrize("keyed", [True, False])
def test_export_applies_veto_after_whitecircle(tmp_path, capsys, keyed):
    source = _write(tmp_path / "source.jsonl", [_META, _episode("task", 0, 1), _episode("task", 1, 0.5)])
    wc = _write(tmp_path / "wc.jsonl", [{"score": 1.0}, {"score": 1.0}])
    rows = [{"vetoed": True}, {"vetoed": False}]
    if keyed:
        rows = [{**row, "task_id": "task", "sample_idx": i} for i, row in enumerate(rows)][::-1]
    veto = _write(tmp_path / "veto.jsonl", rows)
    output = tmp_path / "train.jsonl"
    main([str(source), "--output", str(output), "--wc-scores", str(wc), "--veto-scores", str(veto)])
    assert json.loads(output.read_text())["rewards"] == pytest.approx([0.0, 0.6])
    assert "vetoed 1 episodes" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("vetoed", "match"),
    [(True, "missing judge score for episode"), (1, "expected a boolean vetoed")],
)
def test_export_requires_a_boolean_veto_for_every_episode(tmp_path, vetoed, match):
    source = _write(tmp_path / "source.jsonl", [_META, _episode("task", 0, 1), _episode("task", 1, None)])
    veto = _write(tmp_path / "veto.jsonl", [{"task_id": "task", "sample_idx": 0, "vetoed": vetoed}])
    with pytest.raises(ValueError, match=match):
        main([str(source), "--output", str(tmp_path / "train.jsonl"), "--veto-scores", str(veto)])


def test_export_loads_and_renders_with_recipe(tmp_path):
    source = _write(tmp_path / "source.jsonl", [_META, _episode("task", 0, 1), _episode("task", 1, 0)])
    output = tmp_path / "train.jsonl"
    main([str(source), "--output", str(output)])
    parser = HaloArgumentParser((OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments))
    values = parser.load_values([str(_RECIPE), "--use_cpu=true"])
    script_args, config, model_args, parallelism = parser.parse_dict(values)
    assert config.assistant_only_loss and config.use_chunked_grpo_logprobs
    assert model_args.use_peft and parallelism.expert_parallel_size == 4
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        unk_token="[UNK]",
        chat_template=(_ROOT / script_args.chat_template).read_text(),
    )
    row = load_dataset_from_source(str(output))["train"][0]
    rendered = render_offline_grpo_row(row, tokenizer, script_args.tools_field, script_args.reasoning_effort_field)
    assert "Reasoning effort: low." in rendered["prompt"]
    assert '"name": "read"' in rendered["prompt"]
    assert "<think>\nInspect the observation.\n</think>" in rendered["completions"][0]
    assert "<parameter=cell>\nA\n</parameter>" in rendered["completions"][0]
    assert "<tool_response>\nThe reading is 42.\n</tool_response>" in rendered["completions"][0]


class _ModelLoadReached(Exception):
    """Raised by the stubbed model load: the run got past its data checks."""


def test_recipe_reaches_the_model_load_on_exported_image_rows(tmp_path):
    """The recipe's settings pass the entry point's image-row checks on an exported image group."""
    image = tmp_path / "observation.png"
    Image.new("RGB", (16, 16), color=(120, 150, 17)).save(image)
    episodes = [_episode("task", sample, reward) for sample, reward in enumerate((1, 0))]
    for episode in episodes:
        episode["messages"][3]["content"] = [{"type": "text", "text": "Plot."}, build_image_part(image)]
    source = _write(tmp_path / "source.jsonl", [_META, *episodes])
    exported = tmp_path / "train.jsonl"
    main([str(source), "--output", str(exported)])
    rows = load_dataset_from_source(str(exported))["train"]
    splits = {"train": rows, "test": rows}
    module = load_script_module("scripts/training/grpo/offline.py", "halo_test_offline_grpo_recipe")
    axes = types.SimpleNamespace(
        cp_size=1, pp_size=1, tp_size=1, expert_tp_size=1, ep_size=4, is_cp_mode=False, is_pp_mode=False
    )
    patches = [
        mock.patch.object(module, "init_training_script", return_value=types.SimpleNamespace(parallelism_config=axes)),
        mock.patch.object(module, "load_script_datasets", return_value=(splits, False)),
        mock.patch.object(module, "load_model_and_tokenizer", side_effect=_ModelLoadReached),
        mock.patch("halo.entrypoints.script.install_log_tee"),
        mock.patch.object(sys, "argv", ["prog", str(_RECIPE), "--use_cpu=true", "--bf16=false"]),
    ]
    with mock.patch.object(module, "with_distributed_teardown", lambda fn: fn):
        for patch in patches:
            patch.start()
        try:
            with pytest.raises(_ModelLoadReached):
                module.main()
        finally:
            for patch in reversed(patches):
                patch.stop()


def test_export_preserves_image_blocks_by_default(tmp_path):
    episode = _episode("task", 0, 1, image=True)
    episode["messages"][1] = {
        "role": "user",
        "content": [{"type": "text", "text": "Read the image."}, {"type": "image", "image": "fake"}],
    }
    source = _write(tmp_path / "source.jsonl", [_META, episode])
    output = tmp_path / "train.jsonl"
    main([str(source), "--output", str(output), "--min-group-size", "1"])
    row = json.loads(output.read_text())
    assert row["prompt"] == episode["messages"][:2]
    assert row["completions"] == [episode["messages"][2:]]


@pytest.mark.parametrize("include_thinking", [False, True])
def test_file_eval_jsonl_preserves_assistant_reasoning_only_when_requested(tmp_path, monkeypatch, include_thinking):
    dataset = _write(tmp_path / "tasks.jsonl", [{"id": "task", "prompt": "Read it.", "answer": "42"}])
    source = tmp_path / "episodes.jsonl"

    async def replay(*_args, **_kwargs):
        return Trajectory(
            messages=[Message("user", "Read it."), Message("assistant", "42", thinking="Read it twice.")],
            total_reward=1.0,
            done=True,
        )

    monkeypatch.setattr(eval_runner, "run_episode", replay)
    flags = ["--include_thinking"] if include_thinking else []
    args = parse_args(
        [
            "--dataset",
            str(dataset),
            "--model",
            "unused",
            "--api_key",
            "unused",
            "--save_trajectories",
            str(source),
            *flags,
        ]
    )
    run_task_eval(args, "native_math")
    output = tmp_path / "offline.jsonl"
    main([str(source), "--output", str(output), "--min-group-size", "1"])
    (assistant,) = json.loads(output.read_text())["completions"][0]
    assert assistant == (
        {"role": "assistant", "content": "42", "reasoning_content": "Read it twice.", "thinking": "Read it twice."}
        if include_thinking
        else {"role": "assistant", "content": "42"}
    )


def test_export_buckets_by_modality_then_length(tmp_path):
    episodes = [
        _episode("image-short", 0, 1, image=True),
        _episode("text-long", 0, 1),
        _episode("image-long", 0, 1, image=True),
        _episode("text-short", 0, 1),
    ]
    for episode in episodes:
        name = episode["id"]
        episode["messages"] = [*episode["messages"][:-1], {"role": "assistant", "content": name}]
        if name.endswith("long"):
            episode["messages"][0] = {"role": "system", "content": "Measure carefully. " * 20}
    source = _write(tmp_path / "source.jsonl", [_META, *episodes])
    output = tmp_path / "groups.jsonl"
    main([str(source), "--output", str(output), "--min-group-size", "1", "--bucket-by-modality"])
    names = [json.loads(line)["completions"][0][-1]["content"] for line in output.read_text().splitlines()]
    assert names == ["text-short", "text-long", "image-short", "image-long"]


def test_export_preserves_valid_zero_excludes_infra_invalid_and_drops_format_only_spread(tmp_path, capsys):
    # Group 1: genuine science spread (1.0 vs model-caused valid-zero malformed pointer 0.0) + infra-invalid excluded.
    good = _episode("science-spread", 0, 1.0)
    good["info"] = {"pointer_status": "retried_ok", "science_score": 1.0}
    valid_zero = _episode("science-spread", 1, 0.0)
    valid_zero["info"] = {"pointer_status": "malformed", "science_score": 0.0, "output_budget_exhausted": True}
    infra_bad = _episode("science-spread", 2, 0.0)
    driver_fault = _episode("science-spread", 3, 0.0)
    driver_fault["info"] = {"error": "driver failed"}
    infra_bad["info"] = {"episode_invalid": True, "episode_invalid_reason": "morphometry grading sandbox failed"}

    # Group 2: science is tied at 1.0; only spread is the -0.05 strict format deduction -> must be dropped.
    fmt_ok = _episode("format-only", 0, 1.0)
    fmt_ok["info"] = {"pointer_status": "ok", "science_score": 1.0}
    fmt_pen = _episode("format-only", 1, 0.95)
    fmt_pen["info"] = {"pointer_status": "ok", "science_score": 1.0}

    # Group 3: exact tie at 0.0 -> dropped with --drop-degenerate.
    tie_a = _episode("tied-zero", 0, 0.0)
    tie_a["info"] = {"science_score": 0.0}
    tie_b = _episode("tied-zero", 1, 0.0)
    tie_b["info"] = {"science_score": 0.0}

    source = _write(
        tmp_path / "source.jsonl", [_META, good, valid_zero, infra_bad, driver_fault, fmt_ok, fmt_pen, tie_a, tie_b]
    )
    output = tmp_path / "train.jsonl"
    main([str(source), "--output", str(output), "--drop-degenerate"])
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["rewards"] == [1.0, 0.0]
    summary = capsys.readouterr().out
    assert "1 format-only-spread" in summary
    assert "exact_spread_groups=2" in summary
    assert "science_only_spread_groups=1" in summary
    assert "ties=1" in summary
    assert "format_only_spread_dropped=1" in summary
    assert "accepted_retries=1" in summary
    assert "valid_zero=3" in summary
    assert "infra_invalid=2" in summary
    assert "budget_stops=1" in summary


def test_export_excludes_ids_and_normalizes_with_starter_floor(tmp_path, capsys):
    # Inert row is excluded by --exclude-ids (including blank lines and # comments).
    inert_a = _episode("inert-task", 0, 1.0)
    inert_b = _episode("inert-task", 1, 1.0)

    # Case-grades task: starter hidden_scores = [0.5, 0.2]
    # Ep 0: case_grades = [1.0, 0.6] -> [(1.0-0.5)/0.5, (0.6-0.2)/0.8] = [1.0, 0.5] -> mean 0.75
    # Ep 1: case_grades = [0.25, 0.2] -> [max(0, -0.5), 0.0] = [0.0, 0.0] -> mean 0.0
    cg_hi = _episode("case-task", 0, 0.8)
    cg_hi["info"] = {"case_grades": [{"score": 1.0}, {"score": 0.6}]}
    cg_lo = _episode("case-task", 1, 0.225)
    cg_lo["info"] = {"case_grades": [{"score": 0.25}, {"score": 0.2}]}

    # Fallback task without case_grades and empty hidden_scores -> uses [visible_score] = [0.5]
    # Ep 0: exact=0.75, science=0.75 -> (0.75-0.5)/0.5 = 0.5
    # Ep 1: exact=0.25, science=0.25 -> max(0, (0.25-0.5)/0.5) = 0.0
    fb_hi = _episode("fallback-task", 0, 0.75)
    fb_lo = _episode("fallback-task", 1, 0.25)

    # Format-only-spread task with case_grades: starter hidden_scores = [0.0, 0.5]
    # Both episodes have normalized science = mean(1.0, 1.0) = 1.0, but ep 1 has format_matched=False
    # so its normalized exact = 1.0 - 0.05 = 0.95 -> format-only-spread guard drops this group.
    fmt_ok = _episode("fmt-norm-task", 0, 1.0)
    fmt_ok["info"] = {"case_grades": [{"score": 1.0}, {"score": 1.0}], "format_matched": True}
    fmt_bad = _episode("fmt-norm-task", 1, 0.95)
    fmt_bad["info"] = {"case_grades": [{"score": 0.95, "science_score": 1.0}] * 2, "science_score": 1.0}

    source = _write(
        tmp_path / "source.jsonl",
        [_META, inert_a, inert_b, cg_hi, cg_lo, fb_hi, fb_lo, fmt_ok, fmt_bad],
    )
    exclude_file = tmp_path / "exclude.txt"
    exclude_file.write_text("# inert rows\n\ninert-task\n  # trailing comment\n", encoding="utf-8")
    floor_file = _write(
        tmp_path / "starter_floor.jsonl",
        [
            {"id": "inert-task", "hidden_scores": [1.0, 0.5], "visible_score": 1.0},
            {"id": "case-task", "hidden_scores": [0.5, 0.2], "visible_score": 0.35},
            {"id": "fallback-task", "hidden_scores": [], "visible_score": 0.5},
            {"id": "fmt-norm-task", "hidden_scores": [0.0, 0.5], "visible_score": 0.25},
        ],
    )
    output = tmp_path / "train.jsonl"
    main(
        [
            str(source),
            "--output",
            str(output),
            "--exclude-ids",
            str(exclude_file),
            "--starter-floor",
            str(floor_file),
        ]
    )
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 2
    assert rows[0]["rewards"] == pytest.approx([0.75, 0.0])
    assert rows[1]["rewards"] == pytest.approx([0.5, 0.0])
    summary = capsys.readouterr().out
    assert "2 excluded-id" in summary
    assert "1 format-only-spread" in summary
    assert "starter_normalized=6" in summary


def test_constant_judge_bonus_does_not_turn_format_spread_into_signal(tmp_path):
    episodes = [_episode("strict", i, exact) for i, exact in enumerate([1.0, 0.95])]
    for ep in episodes:
        ep["info"] = {"science_score": 1.0, "case_grades": [{"score": ep["reward"]}]}
    source = _write(tmp_path / "source.jsonl", [_META, *episodes])
    scores = _write(tmp_path / "wc.jsonl", [{"score": 0.5}] * 2)
    floors = _write(tmp_path / "floors.jsonl", [{"id": "strict", "hidden_scores": [0.5]}])
    with pytest.raises(SystemExit):
        main(
            [
                str(source),
                "--output",
                str(tmp_path / "out.jsonl"),
                "--wc-scores",
                str(scores),
                "--starter-floor",
                str(floors),
            ]
        )
    assert (tmp_path / "out.jsonl").read_text() == ""


def test_keyed_sidecars_need_no_verdict_for_an_excluded_task(tmp_path):
    source = _write(tmp_path / "source", [_META, _episode("keep", 0, 1), _episode("skip", 0, 0)])
    excluded = tmp_path / "excluded"
    excluded.write_text("skip")
    sidecar = _write(tmp_path / "sidecar", [{"task_id": "keep", "sample_idx": 0, "score": 1, "vetoed": False}])
    output = tmp_path / "groups"
    main(
        [
            str(source),
            "--output",
            str(output),
            "--wc-scores",
            str(sidecar),
            "--veto-scores",
            str(sidecar),
            "--exclude-ids",
            str(excluded),
            "--min-group-size",
            "1",
        ]
    )
    assert json.loads(output.read_text())["rewards"] == [1]


def test_export_starter_floor_raises_on_unexcluded_inert_row(tmp_path):
    source = _write(tmp_path / "source.jsonl", [_META, _episode("inert", 0, 1.0), _episode("inert", 1, 1.0)])
    floor_file = _write(
        tmp_path / "starter_floor.jsonl",
        [{"id": "inert", "hidden_scores": [1.0, 0.5], "visible_score": 0.75}],
    )
    with pytest.raises(ValueError, match="exclude inert rows with --exclude-ids"):
        main([str(source), "--output", str(tmp_path / "train.jsonl"), "--starter-floor", str(floor_file)])


@pytest.mark.parametrize("flag", ["--exclude-ids", "--starter-floor"])
def test_export_rejects_output_colliding_with_sidecar(tmp_path, flag):
    source = _write(tmp_path / "source.jsonl", [_META, _episode("task", 0, 1.0), _episode("task", 1, 0.0)])
    sidecar = tmp_path / "sidecar.txt"
    sidecar.write_text("", encoding="utf-8")
    with pytest.raises(SystemExit):
        main([str(source), "--output", str(sidecar), flag, str(sidecar)])


def test_reasoning_penalty_skips_science_tied_group_even_with_wc_spread(tmp_path):
    e0 = {**_episode("t1", 0, 1.0), "stats": {"reasoning_tokens": 1000}}
    e1 = {**_episode("t1", 1, 1.0), "stats": {"reasoning_tokens": 1000}}
    e2 = {**_episode("t1", 2, 1.0), "stats": {"reasoning_tokens": 25000}}
    source = _write(tmp_path / "source.jsonl", [_META, e0, e1, e2])
    wc = _write(tmp_path / "wc.jsonl", [{"score": 0.0}, {"score": 0.1}, {"score": 0.2}])
    output = tmp_path / "out.jsonl"
    main(
        [
            str(source),
            "--output",
            str(output),
            "--wc-scores",
            str(wc),
            "--wc-weight",
            "0.2",
            "--drop-degenerate",
            "--reasoning-penalty-max",
            "0.08",
            "--reasoning-penalty-free-tokens",
            "6000",
            "--reasoning-penalty-full-tokens",
            "20000",
        ]
    )
    row = json.loads(output.read_text())
    # Science is tied [1,1,1], so reasoning penalty must NOT deduct from the highest-WC solved answer.
    assert row["rewards"] == [pytest.approx(0.80), pytest.approx(0.82), pytest.approx(0.84)]


def test_reasoning_penalty_applies_only_on_science_spread_and_ignores_trimmed_pointer(tmp_path):
    # e0 wins with concise retained reasoning (0) even though trimmed pointer suffix had huge reasoning
    e0 = _episode("t1", 0, 1.0)
    submit_idx = len(e0["messages"])
    e0["messages"] = [
        *e0["messages"],
        {"role": "user", "content": "pointer"},
        {"role": "assistant", "content": "ptr", "reasoning_content": "x" * 100000},
    ]
    e0["info"] = {"submit_message_index": submit_idx}
    e0["stats"] = {"reasoning_tokens": 30000}
    # e1 wins with bloated retained reasoning (25000 >= full 20000 -> -0.08)
    e1 = {**_episode("t1", 1, 1.0), "stats": {"reasoning_tokens": 25000}}
    # e2 fails (exact=0.0 -> never penalized below 0)
    e2 = {**_episode("t1", 2, 0.0), "stats": {"reasoning_tokens": 25000}}
    source = _write(tmp_path / "source.jsonl", [_META, e0, e1, e2])
    output = tmp_path / "out.jsonl"
    main(
        [
            str(source),
            "--output",
            str(output),
            "--drop-degenerate",
            "--reasoning-penalty-max",
            "0.08",
            "--reasoning-penalty-free-tokens",
            "6000",
            "--reasoning-penalty-full-tokens",
            "20000",
        ]
    )
    row = json.loads(output.read_text())
    assert row["rewards"] == [pytest.approx(1.0), pytest.approx(0.92), pytest.approx(0.0)]


def test_reasoning_penalty_respects_measured_zero_and_drops_tied_zero_or_one(tmp_path):
    e0 = {**_episode("tied", 0, 1.0), "stats": {"reasoning_tokens": 0}}
    e1 = {**_episode("tied", 1, 1.0), "stats": {"reasoning_tokens": 30000}}
    source = _write(tmp_path / "source.jsonl", [_META, e0, e1])
    output = tmp_path / "out.jsonl"
    with pytest.raises(SystemExit):
        main(
            [
                str(source),
                "--output",
                str(output),
                "--drop-degenerate",
                "--reasoning-penalty-max",
                "0.08",
            ]
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
