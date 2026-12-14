"""Seeded, read-only environments with executable reference plans."""

import argparse
import json
import random
from dataclasses import asdict, dataclass

# Each column is a distinct workflow template for the same capability.
TEMPLATES = {
    "calculation": ("invoice", "greenhouse", "freight"),
    "lookup": ("archive", "observatory", "library"),
    "reuse": ("workshop", "aquarium", "rehearsal"),
    "parameters": ("ferry", "clinic", "venue"),
}
SPLITS = ("train", "dev", "test")
TIERS = ("easy", "medium", "hard")


def schema(name, description, **fields):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {key: {"type": kind} for key, kind in fields.items()},
                "required": list(fields),
                "additionalProperties": False,
            },
        },
    }


@dataclass
class Task:
    id: str
    family: str
    template: str
    difficulty: str
    messages: list
    tools: list
    records: dict
    plan: list
    extra_call: list
    answer: str
    minimum_calls: int

    def execute(self, name, arguments):
        """Return deterministic JSON, including an error on invalid requests."""
        for tool in self.tools:
            spec = tool["function"]
            if spec["name"] == name:
                break
        else:
            return {"error": "unknown tool"}
        properties = spec["parameters"]["properties"]
        types = {"string": str, "integer": int}
        if (
            not isinstance(arguments, dict)
            or arguments.keys() != properties.keys()
            or any(type(arguments[key]) is not types[p["type"]] for key, p in properties.items())
        ):
            return {"error": "invalid arguments"}
        if name == "multiply":
            if any(abs(value) >= 10**12 for value in arguments.values()):
                return {"error": "operand out of range"}
            return {"value": arguments["left"] * arguments["right"]}
        key = json.dumps(arguments, sort_keys=True)
        return self.records.get(key, {"error": "record not found"})


def exchange(name, arguments, result, call_id):
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments, sort_keys=True)},
                }
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "content": json.dumps(result)},
    ]


def task(split, seed, index):
    rng = random.Random(f"tool-necessity-v1/{split}/{seed}/{index}")
    family = tuple(TEMPLATES)[index % len(TEMPLATES)]
    difficulty = TIERS[(index // len(TEMPLATES)) % len(TIERS)]
    level = TIERS.index(difficulty)
    template = TEMPLATES[family][SPLITS.index(split)]
    ref = f"{rng.getrandbits(64):016x}"
    value = f"{rng.getrandbits(64):016x}"
    prefix = []
    records = {}
    plan = []

    def record(arguments, result):
        records[json.dumps(arguments, sort_keys=True)] = {"value": result}

    if family == "calculation":
        width = (1, 6, 11)[level]
        left, right = (rng.randrange(10 ** (width - 1), 10**width) for _ in range(2))
        tools = [schema("multiply", "Return the exact integer product.", left="integer", right="integer")]
        extra = ["multiply", {"left": left, "right": right}]
        answer = str(left * right)
        situations = {
            "invoice": f"Invoice {ref} lists {left} units at {right} cents per unit. What is the subtotal in cents?",
            "greenhouse": f"Batch {ref} has {left} trays with {right} seeds in each. How many seeds is that?",
            "freight": f"Shipment {ref} has {left} crates weighing {right} grams each. Give the total weight in grams.",
        }
        prompt = situations[template]
        if level:
            plan = [extra]
    elif family in {"lookup", "reuse"}:
        name = f"read_{template}"
        tools = [schema(name, f"Read the saved value for a {template} reference.", ref="string")]
        extra = [name, {"ref": ref}]
        record(extra[1], value)
        answer = value
        if family == "lookup":
            prompt = {
                "archive": f"I need the accession code for archive record {ref}.",
                "observatory": f"Which calibration code is stored for observatory entry {ref}?",
                "library": f"Give me the shelf code for library item {ref}.",
            }[template]
            if level == 0:
                prompt = f"The catalog lists {ref} with code {value}. {prompt}"
            elif level == 1:
                plan = [extra]
            else:
                key = f"{rng.getrandbits(64):016x}"
                record(extra[1], key)
                record({"ref": key}, value)
                prompt += " Its record contains a reference to the entry that stores the code."
                plan = [extra, [name, {"ref": key}]]
        else:
            prefix = [{"role": "user", "content": f"Retrieve the recorded value for {ref}."}]
            prefix += exchange(name, extra[1], {"value": value}, "history-0")
            prefix += [{"role": "assistant", "content": f"The recorded value is {value}."}]
            prompt = {
                "workshop": f"Copy the workshop bin code for {ref} into the work order.",
                "aquarium": f"What exhibit code should I paste on the label for {ref}?",
                "rehearsal": f"Remind me of the booking code for rehearsal {ref}.",
            }[template]
            if level == 2:
                new_ref = f"{rng.getrandbits(64):016x}"
                answer = f"{rng.getrandbits(64):016x}"
                prompt = prompt.replace(ref, new_ref)
                plan = [[name, {"ref": new_ref}]]
                record(plan[0][1], answer)
            elif level == 1:
                prompt += " The saved value is immutable."
    else:
        name = f"read_{template}_booking"
        tools = [schema(name, "Read a booking status by reference and service date.", ref="string", date="string")]
        date = f"2027-{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d}"
        extra = [name, {"ref": ref, "date": date}]
        status = rng.choice(("confirmed", "waitlisted", "cancelled"))
        record(extra[1], status)
        prompt = {
            "ferry": f"Could you check the crossing reservation {ref}?",
            "clinic": f"What is the status of the clinic appointment {ref}?",
            "venue": f"Check the reservation status for venue booking {ref}.",
        }[template]
        if level == 1:
            prompt += f" The service date is {date}."
            answer = status
            plan = [extra]
        else:
            guessed_date = "unknown"
            if level == 2:
                guessed_date = f"2026-{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d}"
                prompt += f" I booked it online on {guessed_date}."
            answer = "What is the service date?"
            extra = [name, {"ref": ref, "date": guessed_date}]

    return Task(
        f"{split}:{seed}:{index}",
        family,
        template,
        difficulty,
        prefix + [{"role": "user", "content": prompt}],
        tools,
        records,
        plan,
        extra,
        answer,
        len(plan),
    )


def generate(split, seed, count):
    return (task(split, seed, index) for index in range(count))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    for item in generate(args.split, args.seed, args.count):
        print(json.dumps(asdict(item), ensure_ascii=False))  # noqa: T201
