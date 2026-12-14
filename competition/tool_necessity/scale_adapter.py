"""Export a uniformly scaled copy of a LoRA adapter."""

import argparse
import json
import shutil
from pathlib import Path


def export(source, destination, alpha):
    config = json.loads((source / "adapter_config.json").read_text())
    if config["peft_type"] != "LORA" or config.get("alpha_pattern"):
        raise ValueError("Expected a uniform PEFT LoRA adapter")
    if not 0 < alpha <= config["lora_alpha"]:
        raise ValueError("Export alpha must be positive and at most the training alpha")
    config["lora_alpha"] = alpha
    shutil.copytree(source, destination)
    (destination / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--alpha", type=int, required=True)
    args = parser.parse_args()
    export(args.source, args.destination, args.alpha)


if __name__ == "__main__":
    main()
