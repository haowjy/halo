"""Register Writing Assistant and launch Halo's environmental GRPO trainer."""

from halo.entrypoints.script import with_distributed_teardown
from recipes.writing_assistant.env import register_writing_assistant
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    register_writing_assistant(training=True)
    with_distributed_teardown(main)()
