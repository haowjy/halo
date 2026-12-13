#!/usr/bin/env python
"""Check the morphometry training recipe and the live eval command line."""

import json
import logging
import os
import sys
from contextlib import contextmanager, nullcontext

import pytest
from trl import GRPOConfig

from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.entrypoints.eval_contract import load_training_contract
from halo.environments.registry import resolve_environment
from scripts.environments import file_task_eval
from scripts.environments.morphometry import eval as morphometry_eval
from scripts.environments.science_tasks import eval as science_eval
from tests.common.repo import REPO_ROOT

RECIPE = REPO_ROOT / "examples/grpo/environmental/morphometry/qwen3.6-35b-a3b-v7-lora-ep4.yaml"
QWEN4_OFFLINE_RECIPE = (
    REPO_ROOT / "examples/grpo/offline/qwen4/offline-grpo-qwen4-35b-a3b-candidate15-lora-ep2.yaml"
)


def test_grpo_recipe_parses():
    parser = HaloArgumentParser(
        (
            EnvironmentalGRPOScriptArguments,
            EnvironmentConfig,
            AsyncRolloutConfig,
            GRPOConfig,
            ModelArguments,
            ParallelismArguments,
        )
    )
    # Only disable BF16's hardware check; all YAML keys still go through the training parser.
    values = parser.load_values([str(RECIPE), "--bf16=false"])
    script, environment, rollout, grpo, model, parallelism = parser.parse_dict(values)

    assert model.model_name_or_path == "Qwen/Qwen3.6-35B-A3B"
    assert script.force_chat_template
    assert script.chat_template == "jinja-templates/qwen3/qwen3.6-reasoning-effort.jinja"
    assert model.attn_implementation == "flash_attention_2"
    assert parallelism.expert_parallel_size == 4
    assert parallelism.ep_buffer_backend == "legacy"
    assert not parallelism.fsdp_reshard_after_forward
    assert model.use_peft
    assert (model.lora_r, model.lora_alpha) == (64, 128)
    assert model.lora_target_modules == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert environment.environment_type == "morphometry"
    assert environment.max_turns == 100
    assert environment.rewards == [{"source": "environment"}]
    assert environment.environment_kwargs["carry_reasoning"] is True
    assert environment.environment_kwargs["pointer_mode"] is True
    assert environment.environment_kwargs["system_prompt_mode"] == "varied"
    assert script.context_fields == ["id"]
    assert script.dataset == [environment.environment_kwargs["tasks_path"]]
    assert environment.environment_kwargs["tasks_path"].endswith("/candidate15/train.jsonl")
    assert rollout.use_chunked_grpo_logprobs and rollout.train_on_sampled_tokens
    assert rollout.rollout_thinking
    assert grpo.vllm_importance_sampling_correction
    assert (grpo.num_generations, grpo.loss_type, grpo.beta) == (8, "dapo", 0.01)


def test_qwen4_offline_grpo_candidate15_recipe_parses():
    parser = HaloArgumentParser((OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments))
    values = parser.load_values([str(QWEN4_OFFLINE_RECIPE), "--use_cpu=true", "--bf16=false"])
    script, config, model, parallelism = parser.parse_dict(values)

    assert model.model_name_or_path == "Qwen/Qwen4-35B-A3B"
    assert model.tokenizer_subfolder == "tokenizer-compat"
    assert "eos_token" not in values and script.eos_token is None
    assert model.attn_implementation == "sdpa"
    assert script.moe_balancing == "none"
    assert script.freeze_vision_tower is True
    assert script.max_pixels == 1003520
    assert parallelism.expert_parallel_size == 2
    assert parallelism.fp32_grad_reduce is True
    assert model.use_peft is True
    assert (model.lora_r, model.lora_alpha) == (32, 64)
    assert model.lora_target_modules == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_a",
        "in_proj_b",
        "out_proj",
    ]
    assert config.assistant_only_loss is True
    assert config.assistant_message_template == "<|im_start|>assistant\n"
    assert config.use_chunked_grpo_logprobs is True
    assert config.loss_type == "dapo"
    assert config.kl_beta == 0.01
    assert config.drop_degenerate_groups is True
    assert script.generate_eval_examples is False
    assert (config.max_prompt_length, config.max_completion_length) == (4096, 65536)
    assert script.tools_field == "tools"
    assert script.reasoning_effort_field == "reasoning_effort"


def test_mix_recipe_matches_dataset_and_environment():
    recipe = RECIPE.with_name(RECIPE.name.replace("-v7-", "-mix-"))
    contract = load_training_contract(str(recipe))
    parser = HaloArgumentParser((EnvironmentalGRPOScriptArguments,))
    values = parser.load_values([str(recipe)])
    env = contract.env_config
    assert env.environment_type == "measure_mix"
    assert values["context_fields"] == ["id"]
    assert values["dataset"] == [
        env.environment_kwargs["morphometry_tasks_path"],
        env.environment_kwargs["science_tasks_path"],
    ]
    assert env.environment_kwargs["carry_reasoning"]
    assert env.environment_kwargs["pointer_mode"] is True
    assert env.environment_kwargs["reasoning_effort_profiles"]["high"]["reasoning_budget"] == 16000


@pytest.mark.parametrize(
    ("env_url", "flags", "expected"),
    [
        (None, [], "http://localhost:8000/v1"),
        ("http://injected:8000", [], "http://injected:8000/v1"),
        ("http://injected:8000/v1/", [], "http://injected:8000/v1"),
        ("http://injected:8000", ["--server-url", "http://explicit:8000"], "http://explicit:8000/v1"),
        ("http://injected:8000", ["--base_url", "http://legacy:8000/custom"], "http://legacy:8000/custom"),
    ],
)
def test_live_eval_endpoint(monkeypatch, env_url, flags, expected):
    if env_url is None:
        monkeypatch.delenv("VLLM_SERVER_URL", raising=False)
    else:
        monkeypatch.setenv("VLLM_SERVER_URL", env_url)

    args = file_task_eval.parse_args(["--dataset", "eval.jsonl", "--model", "served", "--seed", "0", *flags])
    assert args.model == "served"
    assert args.seed == 0
    assert args.num_examples == 0
    assert (
        file_task_eval.parse_args(["--dataset", "eval.jsonl", "--model", "served", "--num_examples", "3"]).num_examples
        == 3
    )
    assert args.base_url == expected


@pytest.mark.parametrize(
    ("eval_module", "env_type", "register"),
    [
        (morphometry_eval, "morphometry", "register_case_grade_recorder"),
        (science_eval, "science_tasks", "register_science_tasks"),
    ],
)
def test_live_eval_passes_seed_to_halo(monkeypatch, eval_module, env_type, register):
    monkeypatch.setenv("HALO_EVAL_EXTRA_BODY", '{"custom_option": true}')
    monkeypatch.setenv("VLLM_SERVER_URL", "http://injected:8000")
    monkeypatch.setattr(sys, "argv", ["eval", "--dataset", "eval.jsonl", "--model", "trained", "--seed", "17"])
    monkeypatch.setattr(
        eval_module, register, (lambda *args: nullcontext()) if env_type == "morphometry" else (lambda *args: None)
    )
    calls = []

    def capture_run(args):
        calls.append((args, json.loads(os.environ["HALO_EVAL_EXTRA_BODY"])))

    monkeypatch.setattr(file_task_eval, "run_generic_env_eval", capture_run)
    eval_module.main()

    [(args, body)] = calls
    assert args.model == "trained"
    assert args.base_url == "http://injected:8000/v1"
    assert args.env_type == env_type
    assert args.context_fields == ["id"]
    assert json.loads(args.env_kwargs)["tasks_path"] == "eval.jsonl"
    assert args.seed == 17
    assert body == {"custom_option": True}
    assert json.loads(os.environ["HALO_EVAL_EXTRA_BODY"]) == {"custom_option": True}


def test_morphometry_eval_logs_perturbation_summary_and_restores_registry(monkeypatch, caplog):
    monkeypatch.setattr(sys, "argv", ["eval", "--dataset", "eval.jsonl", "--model", "trained"])
    original = morphometry_eval.register_case_grade_recorder
    captured: list[list[dict]] = []

    @contextmanager
    def spy_register(case_grades):
        captured.append(case_grades)
        with original(case_grades):
            yield

    def fake_run(args, env_type, **env_overrides):
        assert resolve_environment(env_type).factory is not morphometry_eval.build_morphometry
        captured[0].extend(
            [
                {"perturbation": "none", "score": 1.0},
                {"perturbation": "ring_artifact", "score": 0.25},
                {"perturbation": "reconstruction", "score": 0.5},
            ]
        )

    monkeypatch.setattr(morphometry_eval, "register_case_grade_recorder", spy_register)
    monkeypatch.setattr(morphometry_eval, "run_task_eval", fake_run)
    with caplog.at_level(logging.INFO, logger=morphometry_eval.__name__):
        morphometry_eval.main()

    assert resolve_environment("morphometry").factory is morphometry_eval.build_morphometry
    text = caplog.text
    assert "unaltered: cases=2  mean_score=0.750" in text
    assert "perturbed: cases=1  mean_score=0.250" in text
    assert text.index("unaltered:") < text.index("perturbed:")
    assert "ring_artifact: cases=1  mean_score=0.250" in text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
