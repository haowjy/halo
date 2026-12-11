"""Register Writing Assistant and launch Halo's environmental GRPO trainer."""

import json
import math
import os
from pathlib import Path

# Avoid datasets.map forking after CUDA init on multi-core hosts (grpo/environmental.py has no
# dataset_num_proc YAML field and reads HALO_DATASET_NUM_PROC at import time).
os.environ.setdefault("HALO_DATASET_NUM_PROC", "1")

from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from halo.checkpoint.parallel.adapters import restore_adapters
from halo.entrypoints.script import with_distributed_teardown
from recipes.writing_assistant.env import register_writing_assistant
from scripts.training.grpo.environmental import main


class WarmStartAdapterCallback(TrainerCallback):
    """Warm-start LoRA adapter weights from a prior stage checkpoint when WA_INIT_ADAPTER_DIR is set."""

    def __init__(self) -> None:
        self._loaded = False

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model=None,
        **kwargs,
    ) -> None:
        init_dir = os.environ.get("WA_INIT_ADAPTER_DIR", "").strip()
        if not init_dir or self._loaded:
            return
        if state.global_step > 0:
            self._loaded = True
            return
        if model is None:
            raise RuntimeError(f"WA_INIT_ADAPTER_DIR={init_dir!r} is set but trainer passed model=None")
        loaded = restore_adapters(init_dir, model, is_cp_mode=True)
        if loaded is None:
            raise FileNotFoundError(
                f"WA_INIT_ADAPTER_DIR={init_dir!r} contains no adapter_model.safetensors or adapter_model.bin"
            )
        self._loaded = True
        if state.is_world_process_zero:
            print(f"[WarmStartAdapterCallback] Loaded Stage-1 LoRA adapter from {loaded}", flush=True)


class MetricsJsonlCallback(TrainerCallback):
    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict | None = None,
        **kwargs,
    ) -> None:
        if not state.is_world_process_zero or not logs:
            return
        path = Path(args.output_dir) / "metrics.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            key: None if isinstance(value, float) and not math.isfinite(value) else value
            for key, value in logs.items()
        }
        row["step"] = state.global_step
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    register_writing_assistant(training=True)
    with_distributed_teardown(main)(extra_callbacks=(WarmStartAdapterCallback(), MetricsJsonlCallback()))
