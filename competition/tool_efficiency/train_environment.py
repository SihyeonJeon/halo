"""Register the records environment and run the pinned Halo entrypoint."""

import runpy

import environment  # noqa: F401 -- register the environment before parsing Halo's YAML.

if __name__ == "__main__":
    runpy.run_module("scripts.training.grpo.environmental", run_name="__main__")
