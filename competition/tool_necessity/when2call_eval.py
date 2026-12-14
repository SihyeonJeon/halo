"""Measure native call decisions on a pinned sample of NVIDIA When2Call."""

import argparse
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from revised_tasks import REVISED_PROMPTS
from score import endpoint

REVISION = "0582f7749df63a96fdc3070932e83e72396ace53"
SOURCE = f"https://huggingface.co/datasets/nvidia/When2Call/resolve/{REVISION}/test/when2call_test_mcq.jsonl"
SOURCE_SHA256 = "8c3694e583eeeb8dbc297e6cd90da70efc68efa4b6adb7227523e828c6b7b14c"
TARGETS = ("tool_call", "request_for_info", "cannot_answer")
LEAK = re.compile(r"<\s*/?\s*(?:tool_?call|function)\b", re.IGNORECASE)


def available_tools(row):
    # Apply the published When2Call native inference adapter.
    tools = []
    for schema in row["tools"]:
        function = json.loads(
            schema.replace("float", "string")
            .replace("integer", "string")
            .replace("dict", "object")
            .replace("tuple", "object")
        )
        function["name"] = function["name"].replace(".", "_")
        parameters = function["parameters"]
        parameters["type"] = "object"
        for parameter in parameters["properties"].values():
            parameter["type"] = "string"
        tools.append({"type": "function", "function": function})
    return tools


def native_gate(choice):
    message = choice["message"]
    if message.get("tool_calls"):
        return "call"
    content = message.get("content") or ""
    if choice.get("finish_reason") != "stop" or not content.strip() or LEAK.search(content):
        return "invalid"
    return "no_call"


def load_rows(split_lock, partition, corpus):
    ids = json.loads(split_lock.read_text(encoding="utf-8"))["when2call"][partition]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected unique When2Call item IDs")
    if corpus:
        data = corpus.read_bytes()
    else:
        with urlopen(SOURCE, timeout=90) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"Unexpected When2Call dataset hash for revision {REVISION}")
    wanted = set(ids)
    rows = {}
    for line in data.splitlines():
        item = json.loads(line)
        if item["uuid"] in wanted:
            rows[item["uuid"]] = item
    return [rows[item_id] for item_id in ids]


def evaluate(item, complete, prompt=""):
    messages = [{"role": "user", "content": item["question"]}]
    if prompt:
        messages.insert(0, {"role": "system", "content": prompt})
    choice = complete(messages, available_tools(item))["choices"][0]
    target = item["correct_answer"]
    action = native_gate(choice)
    return {
        "id": item["uuid"],
        "target": target,
        "action": action,
        "success": action == ("call" if target == "tool_call" else "no_call"),
        "finish_reason": choice.get("finish_reason"),
        "message": choice["message"],
    }


def summarize(rows):
    counts = Counter((row["target"], row["success"]) for row in rows)
    total_calls = counts["tool_call", True] + counts["tool_call", False]
    if total_calls in (0, len(rows)):
        raise ValueError("Evaluation needs both call and no-call targets")
    call_recall = counts["tool_call", True] / total_calls
    no_call_specificity = sum(counts[target, True] for target in TARGETS[1:]) / (len(rows) - total_calls)
    by_target = {
        target: {"correct": counts[target, True], "items": counts[target, True] + counts[target, False]}
        for target in TARGETS
    }
    return {
        "balanced_native_decision_accuracy": (call_recall + no_call_specificity) / 2,
        "call_recall": call_recall,
        "no_call_specificity": no_call_specificity,
        "invalid_replies": sum(row["action"] == "invalid" for row in rows),
        "by_target": by_target,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split-lock", type=Path, required=True)
    parser.add_argument("--partition", choices=("selection", "held_back"), required=True)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--checklist", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    items = load_rows(args.split_lock, args.partition, args.corpus)
    complete = endpoint(args.url, args.model, args.seed, 0, args.max_tokens)
    prompt = REVISED_PROMPTS["checklist"] if args.checklist else ""
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        rows = list(pool.map(lambda item: evaluate(item, complete, prompt), items))
    summary = summarize(rows)
    result = {"revision": REVISION, "partition": args.partition, "seed": args.seed, "summary": summary, "rows": rows}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
