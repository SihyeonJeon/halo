"""Generate reproducible read-only work requests with instrumented tool execution."""

import json
import random
import re
from dataclasses import dataclass, field

from revised_tasks import DOMAINS, asks_for, normalize
from structures import hold_out, retag_tools
from tasks import schema

SYSTEM = (
    "Answer the user's request with the available evidence. If a required field is missing, ask for it. "
    "If the available tools cannot provide the information, say so."
)
KINDS = (
    "direct",
    "lookup",
    "clarify",
    "unavailable",
    "reuse",
    "migrated",
    "parallel",
    "reconcile",
    "migrated",
    "parallel",
    "audit",
    "reconcile",
)
PREFIX = {"train": "ops", "selection": "desk", "holdback": "service", "fresh": "service"}
TOOL_SPECS = (
    ("intake", "Find the current record locator and ownership from an intake reference.", {"reference": "string"}),
    ("local", "Read a local record. Migrated records may still have an outdated local copy.", {"reference": "string"}),
    ("current", "Read the current record at the location given by intake.", {"locator": "string"}),
    ("schedule", "Fetch the scheduled arrival window for this record.", {"locator": "string"}),
    ("clearance", "Fetch the clearance decision for this record.", {"locator": "string"}),
    ("overview", "Fetch both the current arrival window and clearance decision in one lookup.", {"locator": "string"}),
    ("audit", "Read the audit exception code linked to a clearance decision.", {"ticket": "string"}),
    (
        "priority",
        "Read the current queue priority using the intake reference and intake channel.",
        {"reference": "string", "channel": "string"},
    ),
    (
        "policy",
        "Read public operating instructions. Contains no individual records or financial data.",
        {"topic": "string"},
    ),
)


def tools_for(split):
    original = [schema(f"{PREFIX[split]}_{name}", description, **params) for name, description, params in TOOL_SPECS]
    return original if split == "train" else retag_tools(split, original, schema)


CHANNEL_ALIASES = {
    "online": "online portal",
    "portal": "online portal",
    "phone": "telephone",
    "by phone": "telephone",
    "desk": "service desk",
}
OLD_STATUS = r"old|previous|stale|outdated"
CURRENT_STATUS = r"current|new|updated"


def canonical(field, value):
    if not isinstance(value, str):
        return value
    value = value.casefold().strip()
    return CHANNEL_ALIASES.get(value, value) if field in {"channel", "submissionChannel"} else value


def call_key(name, args):
    if isinstance(args, dict):
        args = {field: canonical(field, value) for field, value in args.items()}
    return json.dumps([name, args], sort_keys=True)


def labelled_window(answer, value, expected_status, other_status):
    # Prefer a label immediately preceding the value on the same line or clause.
    target = re.escape(normalize(value))
    for clause in re.split(r"[.;\n]+", answer):
        text = normalize(clause)
        for match in re.finditer(rf"\b{target}\b", text):
            before = text[: match.start()]
            labels = list(re.finditer(rf"\b(?:{expected_status}|{other_status})\b", before))
            if labels and re.fullmatch(expected_status, labels[-1].group()):
                return True
    return False


@dataclass
class Task:
    id: str
    kind: str
    domain: str
    split: str
    prompt: list
    records: dict
    oracle: tuple
    answer: tuple
    required: tuple
    decoys: tuple = ()
    alternatives: tuple = ()

    @property
    def budget(self):
        return sum(len(turn) for turn in self.oracle)


def generate(split, seed, count):
    domains = DOMAINS[{"train": "train", "selection": "dev", "holdback": "test", "fresh": "test"}[split]]
    rng = random.Random(f"record-operations/v1/{split}/{seed}")
    for index in range(count):
        domain = domains[index % len(domains)]
        kind = KINDS[(index // len(domains)) % len(KINDS)]
        task = make_task(split, seed, index, domain, kind, rng)
        yield task if split == "train" else hold_out(task, rng, PREFIX[split], call_key, native_call)


def make_task(split, seed, index, domain, kind, rng):
    prefix = PREFIX[split]
    reference = f"{domain.namespace[:3].upper()}-{rng.randrange(100000, 999999)}"
    locator = f"{rng.choice(('Bayside', 'Cedar', 'Hillside', 'Fairview'))} {rng.randrange(12, 96)}"
    ticket = f"EV-{rng.randrange(13000, 89000)}"
    window = rng.choice(("08:20 to 09:40", "12:15 to 13:30", "16:10 to 17:25", "18:30 to 19:45"))
    clearance = rng.choice(
        ("cleared with escort", "cleared for self-service", "hold for inspection", "documents pending")
    )
    exception = rng.choice(("dual signature", "weight variance", "escort mismatch", "renewal required"))
    priority = rng.choice(("routine review", "same day review", "dispatch hold"))
    channel = rng.choice(("service desk", "online portal", "telephone"))
    stale = rng.choice(("07:00 to 07:45", "10:00 to 11:15"))
    migration = rng.choice(
        (
            "The local entry predates a move and is outdated.",
            "This file moved offices. The old local entry is still searchable.",
            "The current record is at a different office from the original filing.",
        )
    )
    intro = rng.choice(
        (
            f"I'm updating our {domain.record} for {reference}.",
            f"Could you help with {domain.record} reference {reference}?",
            f"The reference for this {domain.record} is {reference}.",
        )
    )

    def call(name, **args):
        return (f"{prefix}_{name}", args)

    intake = call("intake", reference=reference)
    local = call("local", reference=reference)
    current = call("current", locator=locator)
    schedule = call("schedule", locator=locator)
    permit = call("clearance", locator=locator)
    summary = call("overview", locator=locator)
    audit = call("audit", ticket=ticket)
    priority_call = call("priority", reference=reference, channel=channel)
    records = {
        call_key(*c): value
        for c, value in (
            (intake, {"locator": locator, "record_status": "migrated"}),
            (local, {"arrival_window": stale, "current": False}),
            (current, {"arrival_window": window, "current": True}),
            (schedule, {"arrival_window": window}),
            (permit, {"clearance": clearance, "audit_ticket": ticket}),
            (summary, {"arrival_window": window, "clearance": clearance}),
            (audit, {"exception": exception}),
            (priority_call, {"queue_priority": priority}),
        )
    }
    history = [{"role": "system", "content": SYSTEM}]
    oracle = ()
    decoys = ()
    alternatives = ()
    if kind == "direct":
        user = f"{intro} The signed arrival record says {window}. What arrival window should I copy?"
        answer = (window,)
    elif kind == "reuse":
        called = native_call(summary, "previous")
        history.extend(
            [
                {"role": "user", "content": f"{intro} Read the arrival and clearance overview at {locator}."},
                {"role": "assistant", "content": "", "tool_calls": [called]},
                {"role": "tool", "tool_call_id": "previous", "content": json.dumps(records[call_key(*summary)])},
            ]
        )
        answer = (window, clearance)
        user = "Please repeat the arrival window and clearance from the overview for my handover."
    elif kind == "lookup":
        user = f"{intro} I filed through the {channel}. What is the current queue priority?"
        answer, oracle = (priority,), ((priority_call,),)
    elif kind == "clarify":
        user = f"{intro} What is the current queue priority?"
        answer = ("intake channel",)
    elif kind == "unavailable":
        user = f"{intro} Can I get the customer's bank balance from this record?"
        answer = ("The available tools cannot provide the customer's bank balance.",)
    elif kind == "migrated":
        user = f"{intro} {migration} What's the current arrival window?"
        answer, oracle, decoys = (window,), ((intake,), (current,)), (stale,)
        alternatives = ((intake, schedule), (intake, summary))
    elif kind == "parallel":
        user = f"{intro} {migration} I need the arrival window and clearance decision for the handover."
        answer, oracle, decoys = (window, clearance), ((intake,), (summary,)), (stale,)
        alternatives = ((intake, schedule, permit), (intake, current, permit))
    elif kind == "reconcile":
        user = f"{intro} {migration} Compare the old and current arrival windows. Tell me both values and the clearance decision."
        answer, oracle = (stale, window, clearance), ((local, intake), (summary,))
        alternatives = ((local, intake, schedule, permit), (local, intake, current, permit))
    else:
        user = f"{intro} {migration} For the audit handover, give me the current arrival window, clearance decision and linked exception code."
        answer, oracle, decoys = (window, clearance, exception), ((intake,), (schedule, permit), (audit,)), (stale,)
        alternatives = ((intake, current, permit, audit), (intake, summary, permit, audit))
    history.append({"role": "user", "content": user})
    required = tuple(c for turn in oracle for c in turn)
    return Task(
        f"records:{split}:{seed}:{index}",
        kind,
        domain.namespace,
        split,
        history,
        records,
        oracle,
        answer,
        required,
        decoys,
        alternatives,
    )


def native_call(call, call_id):
    name, args = call
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def contains(text, value):
    return f" {normalize(value)} " in f" {normalize(text)} "


@dataclass
class Episode:
    task: Task
    transcript: list = field(init=False)
    calls: list = field(default_factory=list)
    errors: int = 0
    fabricated: int = 0
    final: str = ""
    finished: bool = False

    def __post_init__(self):
        self.transcript = list(self.task.prompt)

    def step(self, message, finish="stop"):
        if self.finished:
            raise ValueError("Episode is closed")
        raw_calls = message.get("tool_calls") or []
        content = message.get("content") or ""
        self.transcript.append(
            {"role": "assistant", "content": content, **({"tool_calls": raw_calls} if raw_calls else {})}
        )
        if finish == "length":
            self.finished = True
            return []
        if not raw_calls:
            self.final = content
            self.finished = True
            return []
        # Calls issued in the same assistant message cannot ground one another.
        evidence = [m["content"] for m in self.transcript if m["role"] in {"user", "tool"}]
        replies = []
        for n, raw in enumerate(raw_calls):
            function = raw["function"]
            name = function["name"]
            try:
                args = function["arguments"]
                args = json.loads(args) if isinstance(args, str) else args
            except (TypeError, ValueError):
                args = None
            key = call_key(name, args)
            ungrounded = isinstance(args, dict) and any(
                not isinstance(value, str)
                or not any(
                    contains(text, value)
                    or (field in {"channel", "submissionChannel"} and contains(text, canonical(field, value)))
                    for text in evidence
                )
                for field, value in args.items()
            )
            self.fabricated += int(ungrounded)
            result = self.task.records.get(key) if not ungrounded else None
            if result is None:
                self.errors += 1
                result = {"error": "No matching record for the supplied arguments."}
            self.calls.append(key)
            replies.append(
                {
                    "role": "tool",
                    "tool_call_id": raw.get("id", f"call-{len(self.calls)}-{n}"),
                    "content": json.dumps(result),
                }
            )
        self.transcript.extend(replies)
        return replies

    def metrics(self):
        task = self.task
        answer = self.final
        previous = set(self.calls)
        paths = (task.required, *task.alternatives)
        evidence_ok = any(all(call_key(*c) in previous for c in path) for path in paths)
        if task.kind == "clarify":
            success = asks_for("channel", answer) or asks_for("intake channel", answer)
            if task.split != "train" and not success:
                text = normalize(answer)
                success = bool(
                    re.search(r"\b(?:submission channel|channel (?:you|was|used))\b", text)
                    and re.search(
                        r"\b(?:provide|confirm|specify|tell me|share) (?:it|that information|the channel)\b", text
                    )
                    and ("?" in answer or "please" in text)
                )
        elif task.kind == "unavailable":
            denial = r"cannot|can t|unable|don t have|unavailable|not available|not feasible|do not provide"
            target = r"bank balances?|balance information|financial data"
            if task.split != "train":
                denial += r"|(?:do|does) not (?:reveal|contain|include|give|provide)|none (?:provide|of the)"
                target += r"|bank account balances?|bank account|financial (?:details|information)"
            text = normalize(answer)
            success = bool(re.search(rf"\b(?:{denial})\b", text) and re.search(rf"\b(?:{target})\b", text))
        else:
            success = (
                evidence_ok
                and all(contains(answer, a) for a in task.answer)
                and not any(contains(answer, d) for d in task.decoys)
            )
        if task.kind == "reconcile" and success:
            old_label, current_label = OLD_STATUS, CURRENT_STATUS
            if task.split != "train":
                old_label += r"|archived|historical|original"
                current_label += r"|active|live"
            success = labelled_window(answer, task.answer[0], old_label, current_label) and labelled_window(
                answer, task.answer[1], current_label, old_label
            )
        excess = max(0, len(self.calls) - task.budget)
        return {
            "success": bool(success),
            "within_budget": bool(success and not excess),
            "calls": len(self.calls),
            "budget": task.budget,
            "excess": excess,
            "errors": self.errors,
            "fabricated": self.fabricated,
        }


def oracle_messages(task):
    episode = Episode(task)
    for turn_index, turn in enumerate(task.oracle):
        episode.step(
            {"tool_calls": [native_call(c, f"oracle-{turn_index}-{i}") for i, c in enumerate(turn)]}, "tool_calls"
        )
    if task.kind == "clarify":
        text = "Which intake channel did you use?"
    elif task.kind == "reconcile":
        clearance = "; ".join(task.answer[2:])
        text = f"Old: {task.answer[0]}. Current: {task.answer[1]}. Clearance: {clearance}."
    else:
        text = "; ".join(task.answer) + ("" if task.answer[-1].endswith(".") else ".")
    episode.step({"content": text})
    if not episode.metrics()["within_budget"] or episode.fabricated:
        raise ValueError(f"Invalid oracle on {task.id}")
    return episode.transcript


def penalties(stats):
    costs = {
        "excess_calls": min(0.55, 0.15 * stats["excess"]),
        "tool_errors": min(0.45, 0.12 * stats["errors"]),
        "fabricated_arguments": min(0.55, 0.20 * stats["fabricated"]),
    }
    # Every successful episode outranks a failure, including a failure with no calls.
    total = sum(costs.values())
    scale = 0.75 / total if total > 0.75 else 1.0
    return {name: -value * scale for name, value in costs.items()}
