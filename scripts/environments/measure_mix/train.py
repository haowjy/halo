"""Register measure_mix and launch Halo environmental GRPO."""

from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

from .environment import register_measure_mix

if __name__ == "__main__":
    register_measure_mix()
    with_distributed_teardown(main)()
