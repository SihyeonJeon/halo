"""Training-only record variants and a success-first budget reward."""

import json
import random
from dataclasses import replace

from records import call_key, generate, native_call, tools_for
from tasks import schema

PILOT_SEED = 811
PILOT_TASK_COUNT = 384
PILOT_TEMPERATURE = 1.25

EXTRA = (
    schema("ops_relocate", "Read the new record location from an intake transfer token.", token="string"),
    schema(
        "ops_signoff",
        "Read the signed clearance status from the receipt returned by a current record.",
        receipt="string",
    ),
    schema(
        "ops_case_audit_ticket",
        "Find the exception ticket from the active location and its review group.",
        locator="string",
        group="string",
    ),
)

WORDING = {
    "direct": (
        "The signed dispatch notice lists {window}. What window should go in the handover?",
        "Enter the arrival window from the signed receipt. It shows {window}.",
        "What's the scheduled arrival? The paperwork in front of me gives {window}.",
        "I have an arrival window of {window} on this signed notice. Which time range should I record?",
    ),
    "clarify": (
        "Please check the queue priority for {reference}. The intake slip shows only the reference number.",
        "What queue priority did our entry get? The confirmation number is {reference}.",
        "I need the current priority for {reference}. Tell me if you need details from my receipt.",
    ),
    "parallel": (
        "For this handover, report the current arrival window and the access decision for {reference}.",
        "Please find the dispatch time range and clearance status for {reference}. The file is active.",
        "I need both the live slot and access decision for {reference} before I send the handover.",
    ),
}


def budget_tools():
    return [*tools_for("train"), *EXTRA]


def training_records(item_seed, count):
    rng = random.Random(f"budget-training-v1/{item_seed}")
    for t in generate("train", item_seed, count):
        reference = next(json.loads(k)[1]["reference"] for k in t.records if json.loads(k)[0] == "ops_intake")
        t = replace(t, id=t.id.replace("records:train", "budget:train"))
        family = t.kind
        if family in WORDING:
            message = rng.choice(WORDING[family]).format(reference=reference, window=t.answer[0])
            t.prompt[-1] = {"role": "user", "content": message}
        if family not in {"migrated", "reconcile", "audit"}:
            yield t
            continue
        records = dict(t.records)
        turns = t.oracle
        alternatives = t.alternatives
        answer = t.answer
        intake = turns[0][-1]
        original = records[call_key(*intake)]
        locator = original["locator"]
        if family == "migrated":
            token = f"Transfer {rng.randrange(10000, 99999)}"
            bridge = ("ops_relocate", {"token": token})
            records[call_key(*intake)] = {"transfer_token": token, "state": "forwarded"}
            records[call_key(*bridge)] = {"locator": locator}
            turns = (turns[0], (bridge,), *turns[1:])
            alternatives = tuple((path[0], bridge, *path[1:]) for path in alternatives)
        elif family == "reconcile":
            signoff = rng.choice(("shift lead signed", "site lead countersigned", "pending safety signoff"))
            receipt = f"Clearance {rng.randrange(10000, 99999)}"
            for tool in ("ops_overview", "ops_clearance"):
                key = call_key(tool, {"locator": locator})
                records[key] = {**records[key], "signoff_receipt": receipt}
            verify = ("ops_signoff", {"receipt": receipt})
            records[call_key(*verify)] = {"signed_status": signoff}
            turns = (*turns, (verify,))
            alternatives = tuple((*path, verify) for path in alternatives)
            answer = (*answer, signoff)
            t.prompt[-1] = {
                "role": "user",
                "content": (
                    f"For {reference}, compare the archived and active arrival windows. "
                    "Include the current clearance decision and the signed clearance status."
                ),
            }
        else:
            clearance = ("ops_clearance", {"locator": locator})
            group = f"Review group {rng.randrange(10000, 99999)}"
            records[call_key(*clearance)] = {"clearance": t.answer[1], "review_group": group}
            ticket = turns[-1][0][1]["ticket"]
            registry = ("ops_case_audit_ticket", {"locator": locator, "group": group})
            records[call_key(*registry)] = {"ticket": ticket}
            turns = (*turns[:-1], (registry,), turns[-1])
            alternatives = tuple((*part[:-1], registry, part[-1]) for part in alternatives)
        yield replace(
            t,
            records=records,
            oracle=turns,
            required=tuple(c for turn in turns for c in turn),
            alternatives=alternatives,
            answer=answer,
        )


def practice_records(tasks):
    """Supply an earlier locator as real history and grade the remaining work."""
    for t in tasks:
        if t.kind not in {"parallel", "reconcile", "audit"}:
            continue
        routing = t.oracle[0][-1]
        if routing[0] != "ops_intake":
            raise ValueError("Practice task lacks its intake operation")
        key = call_key(*routing)
        previous = native_call(routing, "practice-intake")
        prior = [
            {"role": "user", "content": f"Which location has the current record for {routing[1]['reference']}?"},
            {"role": "assistant", "content": "", "tool_calls": [previous]},
            {"role": "tool", "tool_call_id": previous["id"], "content": json.dumps(t.records[key])},
        ]
        oracle = tuple(tuple(c for c in group if c != routing) for group in t.oracle)
        oracle = tuple(group for group in oracle if group)
        alternatives = tuple(tuple(c for c in path if c != routing) for path in t.alternatives)
        yield replace(
            t,
            id=t.id.replace("budget:train", "practice:train"),
            prompt=[*t.prompt[:-1], *prior, t.prompt[-1]],
            oracle=oracle,
            required=tuple(c for group in oracle for c in group),
            alternatives=alternatives,
        )


def training_curriculum(item_seed, count):
    records = list(training_records(item_seed, count))
    return [*records, *practice_records(records)]


def priority_reward(stats, success):
    if not success:
        return 0.0
    fabricated = min(0.10, stats["fabricated"] * 0.04)
    if stats["excess"] == 0:
        return 1.0 - fabricated
    return max(0.20, 0.45 - 0.04 * (stats["excess"] - 1) - fabricated)
