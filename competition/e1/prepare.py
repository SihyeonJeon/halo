"""Verify committed inputs and render the three E1 training configs."""
import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import yaml

ENTRY = Path(__file__).resolve().parent
ROOT = ENTRY.parents[1]
sys.path[:0] = [str(ROOT / "competition" / name) for name in ("tool_efficiency", "tool_necessity")]
from records import generate  # noqa: E402


def checked_rows(directory, name, hashes):
    data = (directory / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != hashes[name]:
        raise ValueError(f"Unexpected digest for {name}")
    return [json.loads(line) for line in data.splitlines()]


def schedule(pool, direct, seed, updates):
    """Allocate eight prompts to each call-budget stratum in each 16-update block."""
    direct_kinds = {row["item_id"]: row["kind"] for row in direct}
    bank = {task.id: task for task in generate("train", 211, 768)}
    buckets = [defaultdict(list), defaultdict(list)]
    for row in pool:
        key = row["record_task_id"]
        task = bank.get(key)
        side, kind = (bool(task.budget), task.kind) if task else (False, direct_kinds[key])
        buckets[side][kind].append(row)
    rng = random.Random(seed)
    for bucket in buckets:
        for rows in bucket.values():
            rng.shuffle(rows)

    sizes = [{kind: len(rows) for kind, rows in bucket.items()} for bucket in buckets]
    totals = [sum(counts.values()) for counts in sizes]
    selected = [Counter(), Counter()]
    result = []
    for block in range(updates // 16):
        rows = []
        for side in (0, 1):
            for draw in range(8):
                count = block * 8 + draw + 1
                eligible = [kind for kind, rows in buckets[side].items() if rows]
                kind = max(
                    eligible,
                    key=lambda k: (Fraction(count * sizes[side][k], totals[side]) - selected[side][k], k),
                )
                rows.append(buckets[side][kind].pop())
                selected[side][kind] += 1
        rng.shuffle(rows)
        result.extend(rows)
    if len({row["record_task_id"] for row in result}) != updates:
        raise ValueError("Expected distinct scheduled prompts")
    return result


def prepare(output, seed, data_dir):
    recipe = json.loads((ENTRY / "recipe.json").read_text())
    hashes = recipe["data_sha256"]
    train = checked_rows(data_dir, "train.jsonl", hashes)
    pool = checked_rows(data_dir, "environment-pool.jsonl", hashes)
    direct = checked_rows(data_dir, "direct-tasks.jsonl", hashes)
    groups = checked_rows(data_dir, "offline-groups.jsonl", hashes)
    if tuple(map(len, (train, pool, direct, groups))) != (1536, 402, 144, 109):
        raise ValueError("Unexpected E1 dataset counts")
    rows = schedule(pool, direct, recipe["schedule_seed"], recipe["schedule_updates"])
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    digest = hashlib.sha256(data).hexdigest()
    if digest != recipe["schedule_sha256"]:
        raise ValueError("Generated prompt schedule differs from the measured E1 input")

    output.mkdir()
    (output / "environment-prompts.jsonl").write_bytes(data)
    for stage in ("sft", "environmental", "offline"):
        cfg = yaml.safe_load((ENTRY / "configs" / f"{stage}.yaml").read_text())
        dataset_root = output if stage == "environmental" else data_dir
        cfg["dataset"] = str(dataset_root / Path(cfg["dataset"]).name)
        cfg["output_dir"] = str(output / cfg["output_dir"])
        cfg["seed"] = seed
        if stage != "sft":
            cfg["model_name_or_path"] = str(output / cfg["model_name_or_path"])
        if stage == "environmental":
            kwargs = cfg["environment_kwargs"]
            kwargs["direct_tasks"] = str(data_dir / Path(kwargs["direct_tasks"]).name)
        (output / f"{stage}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    sys.stdout.write(json.dumps({"seed": seed, "schedule_sha256": digest, "rows": len(rows), "output": str(output)}) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--data-dir", type=Path, default=ENTRY / "data")
    args = parser.parse_args()
    prepare(args.output.resolve(), args.seed, args.data_dir.resolve())
