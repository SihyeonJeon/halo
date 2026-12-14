"""Executed training graphs and independent confirmation graph families."""

import json
import random
from pathlib import Path

from records import SYSTEM, Task, call_key
from revised_tasks import DOMAINS
from tasks import schema

TRAIN_FAMILIES = ("handoff_join", "reconcile_receipt", "audit_ledger")
HOLD_FAMILIES = ("conditional_route", "two_office_join")
WINDOWS = ("08:20 to 09:40", "12:15 to 13:30", "16:10 to 17:25", "18:30 to 19:45")
ACCESS = ("cleared with escort", "documents pending", "hold for inspection")
EXCEPTIONS = ("dual signature", "weight variance", "escort mismatch", "renewal required")
TRAIN_SCHEMA = {
    "index": ("Find the active location and compliance key by case reference.", ("reference",)),
    "archive": ("Read the historical arrival window and archived receipt by case reference.", ("reference",)),
    "window": ("Read the live arrival window and dispatch receipt at the active location.", ("location",)),
    "access": ("Read the decision receipt and audit key for an active location.", ("location",)),
    "rule": ("Read the operating rule and ledger key using the compliance key.", ("key",)),
    "issue": ("Read the audit exception using the audit key returned by the access lookup.", ("key",)),
    "handoff": (
        "Retrieve the clearance decision matching both the dispatch receipt and decision receipt.",
        ("dispatch", "decision"),
    ),
    "reconcile": (
        "Retrieve clearance associated with a live dispatch receipt and its historical archive receipt.",
        ("dispatch", "archive"),
    ),
    "ledger": ("Get clearance for the audit key and compliance ledger key.", ("audit", "ledger")),
}
HOLD_SCHEMA = {
    "catalogue": ("Resolve a case reference into its active register name and card.", ("reference",)),
    "dockRegister": ("Read live arrival and the checks ticket for a dock register card.", ("card",)),
    "gateRegister": ("Read live arrival and the checks ticket for a gate register card.", ("card",)),
    "checks": ("Read clearance using the checks ticket issued by the active register.", ("ticket",)),
    "office": ("Get the record key for one office filing reference.", ("reference",)),
    "officeSlot": ("Read the arrival slot and pairing receipt at an office record key.", ("key",)),
    "officePair": (
        "Read the shared clearance for the two receipts, in the filing order requested.",
        ("first", "second"),
    ),
}


def hard_tools(split):
    catalog = TRAIN_SCHEMA if split == "train" else HOLD_SCHEMA
    prefix = "ops" if split == "train" else "case"
    return [
        schema(f"{prefix}_{name}", description, **dict.fromkeys(fields, "string"))
        for name, (description, fields) in catalog.items()
    ]


def graphs(split, seed, count):
    if split not in ("train", "confirmation"):
        raise ValueError("Use training or confirmation")
    rng = random.Random(f"record-graphs-v1/{split}/{seed}")
    domains = DOMAINS["train" if split == "train" else "test"]
    families = TRAIN_FAMILIES if split == "train" else HOLD_FAMILIES
    for i in range(count):
        domain = domains[i % len(domains)]
        family = families[(i // len(domains)) % len(families)]
        yield make_graph(split, seed, i, domain, family, rng)


def make_graph(split, seed, index, domain, family, rng):
    reference = f"{domain.namespace[:3].upper()}-{rng.randrange(100000, 999999)}"
    prefix = "ops" if split == "train" else "case"
    response = {}
    window, decision, exception = rng.choice(WINDOWS), rng.choice(ACCESS), rng.choice(EXCEPTIONS)
    older = rng.choice(("07:00 to 07:45", "10:00 to 11:15"))

    def value(label):
        return f"{label} {rng.randrange(10000, 99999)}"

    def record(name, args, **result):
        call = (f"{prefix}_{name}", args)
        response[call_key(*call)] = result
        return call

    def one(call):
        return (call,)

    start = rng.choice(
        (
            f"For {domain.record} {reference},",
            f"I'm preparing the handover for {domain.record} {reference}.",
            f"Work from filing {reference} for this {domain.record}.",
        )
    )
    if split == "train":
        location, compliance, dispatch, decision_key = (value(s) for s in ("Site", "Rule", "Dispatch", "Decision"))
        audit, ledger, archive = (value(s) for s in ("Audit", "Ledger", "Archive"))
        intake = record("index", {"reference": reference}, active_location=location, compliance_key=compliance)
        live = record("window", {"location": location}, arrival_window=window, dispatch_receipt=dispatch)
        access = record("access", {"location": location}, decision_receipt=decision_key, audit_key=audit)
        if family == "handoff_join":
            join = record("handoff", {"dispatch": dispatch, "decision": decision_key}, clearance=decision)
            path, answer, kind = (one(intake), (live, access), one(join)), (window, decision), "parallel"
            ask = rng.choice(
                (
                    "Tell me the live arrival window and agreed clearance. The handoff service matches the dispatch and decision receipts.",
                    "Give me the active slot and the clearance tied to that dispatch. Use the matched handoff entry.",
                    "The office forwarded the case. I need the active arrival window and its matching clearance for dispatch.",
                )
            )
        elif family == "reconcile_receipt":
            old = record("archive", {"reference": reference}, arrival_window=older, archive_receipt=archive)
            join = record("reconcile", {"dispatch": dispatch, "archive": archive}, clearance=decision)
            path, answer, kind = ((intake, old), one(live), one(join)), (older, window, decision), "reconcile"
            ask = rng.choice(
                (
                    "Compare the archived and live arrival windows, then give the clearance that links the old filing to the current dispatch.",
                    "Which arrival window was on the original record, which is active now, and what clearance connects those records?",
                    "Report the old and new slots. Include the clearance matched to both receipts.",
                )
            )
        else:
            policy = record("rule", {"key": compliance}, ledger_key=ledger, rule="review open")
            issue = record("issue", {"key": audit}, exception=exception)
            join = record("ledger", {"audit": audit, "ledger": ledger}, clearance=decision)
            path, answer, kind = (
                (one(intake), (live, access, policy), (issue, join)),
                (window, decision, exception),
                "audit",
            )
            ask = rng.choice(
                (
                    "For review, report the live slot, audit exception, and clearance entered in the compliance ledger.",
                    "I need today's arrival window, the linked issue, and the audit clearance from the ledger.",
                    "Please report the active arrival slot, its audit issue, and clearance matched against the compliance ledger.",
                )
            )
    elif family == "conditional_route":
        route = rng.choice(("dockRegister", "gateRegister"))
        card, ticket = value("Card"), value("Check")
        lookup = record("catalogue", {"reference": reference}, active_register=route, card=card)
        register = record(route, {"card": card}, arrival_window=window, ticket=ticket)
        final = record("checks", {"ticket": ticket}, clearance=decision)
        path, answer, kind = (one(lookup), one(register), one(final)), (window, decision), "parallel"
        ask = rng.choice(
            (
                "Read the arrival slot in the active register, then give its clearance from the checks ticket.",
                "Which arrival window is current, and what clearance goes with it? The catalogue tells you which register holds the card.",
            )
        )
    else:
        second = value("Filing")
        key1, key2, r1, r2 = (value(s) for s in ("Office", "Office", "Pair", "Pair"))
        offices = (
            record("office", {"reference": reference}, key=key1),
            record("office", {"reference": second}, key=key2),
        )
        slots = (
            record("officeSlot", {"key": key1}, arrival_window=window, receipt=r1),
            record("officeSlot", {"key": key2}, arrival_window=older, receipt=r2),
        )
        final = record("officePair", {"first": r1, "second": r2}, clearance=decision)
        path, answer, kind = (offices, slots, one(final)), (window, older, decision), "parallel"
        ask = rng.choice(
            (
                f"The linked filing is {second}. Give both offices' arrival windows and the shared clearance in filing order.",
                f"Compare this filing with {second}. I need both arrival windows and the clearance for the ordered pair.",
            )
        )
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"{start} {ask}"}]
    return Task(
        f"graphs:{split}:{seed}:{index}",
        kind,
        domain.namespace,
        "train" if split == "train" else "holdback",
        messages,
        response,
        path,
        answer,
        tuple(c for batch in path for c in batch),
    )


def load(path):
    rows = map(json.loads, Path(path).read_text().splitlines())
    return [Task(**row) for row in rows]
