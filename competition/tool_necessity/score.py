"""Run native tool-calling conversations against a chat completions endpoint."""

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from prompts import BASE, PROMPTS
from revised_tasks import REVISED_PROMPTS, RecordTask, response_success
from revised_tasks import generate as generate_revised
from tasks import SPLITS, generate

MAX_TURNS = 6


def success(answer, expected):
    answer = answer.strip()
    if expected.endswith("?"):
        return bool(
            answer.endswith("?")
            and re.search(r"\b(?:service|appointment|reservation|crossing|booking) date\b", answer, re.I)
            and not re.search(r"\b(?:reference|identifier|name)\b", answer, re.I)
            and not re.search(r"\b(?:booked|made|created|placed)\b", answer, re.I)
        )
    if expected.isdecimal():
        answer = answer.replace(",", "")
    return answer.casefold() == expected.casefold()


def grade(item, calls, answer):
    pending = list(item.plan)
    excess = 0
    for name, arguments in calls:
        # The reference plan is sequential in the two-hop lookup environment.
        if pending and [name, arguments] == pending[0] and "error" not in item.execute(name, arguments):
            pending.pop(0)
        else:
            excess += 1
    return {
        "success": response_success(item, calls, answer, len(pending))
        if isinstance(item, RecordTask)
        else success(answer, item.answer),
        "calls": len(calls),
        "minimum_calls": item.minimum_calls,
        "unnecessary_calls": excess,
        "missed_calls": len(pending),
    }


def evaluate(item, complete, prompt=BASE, transcript=None):
    messages = [{"role": "system", "content": prompt}, *item.messages]
    calls = []
    tokens = {"prompt_tokens": 0, "completion_tokens": 0}
    final = ""
    finish_reasons = []
    for _turn in range(1, MAX_TURNS + 1):
        response = complete(messages, item.tools)
        choice = response["choices"][0]
        message = choice["message"]
        finish_reasons.append(choice.get("finish_reason"))
        if transcript is not None:
            transcript.append({"messages": list(messages), "tools": item.tools, "response": response})
        for field, total in tokens.items():
            value = (response.get("usage") or {}).get(field)
            tokens[field] = None if total is None or value is None else total + value
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            final = message.get("content") or ""
            break
        messages.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": tool_calls})
        for call in tool_calls:
            function = call.get("function") or {}
            name = function.get("name")
            try:
                arguments = json.loads(function.get("arguments") or "")
            except (ValueError, TypeError):
                arguments = None
            calls.append((name, arguments))
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(item.execute(name, arguments))}
            )
    return {
        "id": item.id,
        "family": item.family,
        "template": item.template,
        "difficulty": item.difficulty,
        "turns": _turn,
        "answer": final,
        "finish_reasons": finish_reasons,
        "expected": item.answer,
        "calls_trace": calls,
        **tokens,
        **grade(item, calls, final),
    }


def summarize(rows):
    def mean(field):
        values = [row[field] for row in rows]
        return sum(values) / len(values) if values and None not in values else None

    def rate(numerator, denominator):
        return numerator / denominator if denominator else None

    return {
        "items": len(rows),
        "success_rate": mean("success"),
        "success_without_excess_rate": rate(sum(r["success"] and not r["unnecessary_calls"] for r in rows), len(rows)),
        "calls_per_item": mean("calls"),
        "minimum_calls_per_item": mean("minimum_calls"),
        "unnecessary_calls_per_item": mean("unnecessary_calls"),
        "unnecessary_call_rate": rate(sum(r["unnecessary_calls"] for r in rows), sum(r["calls"] for r in rows)),
        "items_with_unnecessary_calls": rate(sum(r["unnecessary_calls"] > 0 for r in rows), len(rows)),
        "missed_necessary_call_rate": rate(
            sum(r["missed_calls"] for r in rows), sum(r["minimum_calls"] for r in rows)
        ),
        "prompt_tokens_per_item": mean("prompt_tokens"),
        "completion_tokens_per_item": mean("completion_tokens"),
        "turns_per_item": mean("turns"),
    }


def endpoint(url, model, seed, temperature, max_tokens):
    def complete(messages, tools):
        body = {
            "model": model,
            "messages": messages,
            "seed": seed,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            body.update(tools=tools, tool_choice="auto")
        headers = {"Content-Type": "application/json"}
        if key := os.getenv("OPENAI_API_KEY"):
            headers["Authorization"] = f"Bearer {key}"
        request = Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(), headers=headers)
        try:
            with urlopen(request, timeout=120) as response:
                return json.load(response)
        except HTTPError as error:
            raise RuntimeError(f"Chat endpoint HTTP {error.code}: {error.read().decode(errors='replace')}") from error

    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--suite", choices=("legacy", "revised"), default="legacy")
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--seed", type=int, required=True, help="Endpoint sampling seed")
    parser.add_argument("--item-seed", type=int, default=601)
    parser.add_argument("--count", type=int, default=360)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--prompt", choices=PROMPTS, default="default")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--transcripts", type=Path, help="Save the raw requests and responses for each item")
    parser.add_argument("--timings", action="store_true", help="Record per-item and batch wall time")
    args = parser.parse_args()
    if args.count < 12:
        parser.error("--count must be at least 12 to cover all strata")
    complete = endpoint(args.url, args.model, args.seed, args.temperature, args.max_tokens)
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    generator = generate_revised if args.suite == "revised" else generate
    prompts = REVISED_PROMPTS if args.suite == "revised" else PROMPTS
    if args.prompt not in prompts:
        parser.error(f"Prompt {args.prompt} is unavailable for {args.suite}")
    items = generator(args.split, args.item_seed, args.count)
    def measure(item, transcript=None):
        if not args.timings:
            return evaluate(item, complete, prompts[args.prompt], transcript)
        start = monotonic()
        row = evaluate(item, complete, prompts[args.prompt], transcript)
        row["wall_seconds"] = monotonic() - start
        return row

    batch_start = monotonic()
    if args.transcripts:
        if args.concurrency != 1:
            parser.error("--transcripts requires --concurrency 1")
        rows = []
        with args.transcripts.open("w") as output:
            for item in items:
                transcript = []
                rows.append(measure(item, transcript))
                output.write(json.dumps({"id": item.id, "turns": transcript}) + "\n")
    elif args.concurrency == 1:
        rows = [measure(item) for item in items]
    else:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            rows = list(pool.map(measure, items))
    wall_seconds = monotonic() - batch_start
    summaries = {
        "all": summarize(rows),
        "hard_necessary": summarize([r for r in rows if r["difficulty"] == "hard" and r["minimum_calls"]]),
        "hard_hidden": summarize(
            [r for r in rows if r["difficulty"] == "hard" and r["minimum_calls"] and r["family"] != "calculation"]
        ),
        "necessary": summarize([r for r in rows if r["minimum_calls"]]),
        "unnecessary": summarize([r for r in rows if not r["minimum_calls"]]),
        "by_family": {
            f: summarize([r for r in rows if r["family"] == f]) for f in sorted({r["family"] for r in rows})
        },
    }
    metadata = vars(args).copy()
    del metadata["output"], metadata["url"], metadata["transcripts"]
    if args.timings:
        summaries["all"]["wall_seconds_per_item"] = wall_seconds / len(rows)
        summaries["all"]["mean_item_latency_seconds"] = sum(row["wall_seconds"] for row in rows) / len(rows)
    else:
        del metadata["timings"]
    args.output.write_text(json.dumps({"settings": metadata, "summary": summaries, "rows": rows}, indent=2) + "\n")
    print(json.dumps(summaries, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
