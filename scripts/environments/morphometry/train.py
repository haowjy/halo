"""Register morphometry and run Halo's environmental GRPO entry point."""

from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

from .environment import register_morphometry

if __name__ == "__main__":
    register_morphometry()
    with_distributed_teardown(main)()
