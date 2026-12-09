"""Register Writing Assistant and launch Halo's environmental GRPO trainer."""

import json
import math
import os
from pathlib import Path

# Avoid datasets.map forking after CUDA init on multi-core hosts (grpo/environmental.py has no
# dataset_num_proc YAML field and reads HALO_DATASET_NUM_PROC at import time).
os.environ.setdefault("HALO_DATASET_NUM_PROC", "1")

from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from halo.entrypoints.script import with_distributed_teardown
from recipes.writing_assistant.env import register_writing_assistant
from scripts.training.grpo.environmental import main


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
    with_distributed_teardown(main)(extra_callbacks=(MetricsJsonlCallback(),))
