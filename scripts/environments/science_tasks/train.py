"""Register science tasks and launch Halo environmental GRPO."""

from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

from .environment import register_science_tasks

if __name__ == "__main__":
    register_science_tasks()
    with_distributed_teardown(main)()
