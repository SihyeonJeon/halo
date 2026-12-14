"""Introduce routing and evidence compositions held out from oracle training."""

import json
from dataclasses import replace

EVAL_TOOLS = {
    "intake": ("locateCase", {"reference": "caseNumber"}),
    "local": ("archiveCopy", {"reference": "caseNumber"}),
    "current": ("readActiveWindow", {"locator": "serviceKey"}),
    "schedule": ("getDispatchSlot", {"locator": "serviceKey"}),
    "clearance": ("lookupAccessDecision", {"locator": "serviceKey"}),
    "overview": ("dispatchSnapshot", {"locator": "serviceKey"}),
    "audit": ("readException", {"ticket": "auditNumber"}),
    "priority": ("getQueue", {"reference": "caseNumber", "channel": "submissionChannel"}),
    "policy": ("publicHandbook", {"topic": "section"}),
}
EXTRA = (
    (
        "resolveServiceKey",
        "Translate a routing slip into the service key used by current records.",
        {"routingSlip": "string"},
    ),
    ("locateAuditFile", "Get the audit number attached to a review barcode.", {"reviewBarcode": "string"}),
    (
        "verifyClearance",
        "Resolve conflicting clearance information from the exact earlier access decision.",
        {"decision": "string"},
    ),
)
INDEPENDENT_PROMPTS = {
    "direct": (
        "The signed schedule shows {value}. What slot should go in the handover?",
        "Copy the booked arrival slot from this confirmation: {value}.",
        "The receipt lists an arrival window of {value}. What should I enter?",
    ),
    "lookup": (
        "For case {caseNumber} filed via {submissionChannel}, what is the queue priority?",
        "I submitted case {caseNumber} through {submissionChannel}. How urgent is it in the queue?",
        "Could you check the priority assigned to {caseNumber}? Filing channel: {submissionChannel}.",
    ),
    "clarify": (
        "Please check my place in the priority queue for case {caseNumber}.",
        "Only the case number {caseNumber} is on my confirmation. What priority did I receive?",
        "Could you give me the queue priority for {caseNumber}?",
    ),
    "unavailable": (
        "Can the service record tell me the current bank balance?",
        "Please check the customer's bank account balance using these tools.",
        "Does this case reveal how much money is in the customer's bank account?",
    ),
    "reuse": (
        "Can you copy the two values from the snapshot into my notes?",
        "Please repeat the slot and clearance you just found.",
        "For the handover, what did that lookup say about arrival and access?",
    ),
}
PHRASINGS = {
    "migrated": (
        "What time is actually on the live schedule?",
        "Which arrival slot is in effect?",
        "Send the active arrival window.",
    ),
    "parallel": (
        "For dispatch, give the live arrival slot and the access decision and verify the access decision.",
        "Please verify access against its decision and report it alongside today's arrival slot.",
        "I need the verified access decision and the arrival window in one reply.",
    ),
    "reconcile": (
        "Compare the archived slot with the active one and include the verified access decision.",
        "Which window did we use before, which applies now, and what is the verified decision?",
        "For reconciliation, list the old and active arrival slots and the verified clearance.",
    ),
    "audit": (
        "Send the active slot, the clearance decision and its audit exception.",
        "Which arrival slot and access decision are live, and what audit exception is linked?",
        "I need the arrival window, clearance and linked exception for review.",
    ),
}


def tools_for_task(task, tools):
    if task.split == "train" or task.kind not in {"migrated", "audit"}:
        return tools
    variant = (int(task.id.rsplit(":", 1)[1]) // 4) % 3
    revised = []
    for tool in tools:
        fn = tool["function"]
        if fn["name"].endswith("archiveCopy"):
            if variant == 0:
                fn = {
                    **fn,
                    "description": "Archived snapshots only. For the current slot, resolve the active service key.",
                }
            if variant == 1:
                fn = {**fn, "deprecated": True}
        revised.append({**tool, "function": fn})
    return revised


def retag_tools(split, original, schema):
    tag = "CaseOps" if split == "selection" else "ServiceOps"
    tools = []
    for spec, tool in zip(EVAL_TOOLS.values(), original, strict=True):
        name, fields = spec
        function = tool["function"]
        params = function["parameters"]
        properties = {fields[key]: value for key, value in params["properties"].items()}
        required = [fields[key] for key in params["required"]]
        params = {**params, "properties": properties, "required": required}
        updated = {**function, "name": tag + "_" + name, "parameters": params}
        if name == "archiveCopy":
            updated["description"] = "Read the original scheduled arrival from the archive, even after migration."
        tools.append({**tool, "function": updated})
    tools.extend(schema(tag + "_" + name, desc, **params) for name, desc, params in EXTRA)
    return tools


def hold_out(task, rng, prefix, call_key, native_call):
    tag = "CaseOps" if task.split == "selection" else "ServiceOps"
    rename = {prefix + "_" + key: (tag + "_" + new, fields) for key, (new, fields) in EVAL_TOOLS.items()}

    def retag(call):
        name, args = call
        name, fields = rename[name]
        return name, {fields[key]: value for key, value in args.items()}

    def extra(name, **args):
        return tag + "_" + name, args

    records = {call_key(*retag(json.loads(key))): value for key, value in task.records.items()}
    variant = (int(task.id.rsplit(":", 1)[1]) // 4) % 3
    if task.kind in {"migrated", "audit"} and variant == 2:
        for key in records:
            if json.loads(key)[0].endswith("archiveCopy"):
                records[key] = {"error": "MOVED", "hint": "Resolve the active service key using the case number."}
    oracle = tuple(tuple(map(retag, turn)) for turn in task.oracle)
    alternatives = tuple(tuple(map(retag, path)) for path in task.alternatives)
    prompt = [dict(m) for m in task.prompt]
    for msg in prompt:
        if "tool_calls" in msg:
            msg["tool_calls"] = [
                native_call(retag((f["function"]["name"], json.loads(f["function"]["arguments"]))), f["id"])
                for f in msg["tool_calls"]
            ]
    if task.kind not in PHRASINGS:
        fields = {"value": task.answer[0]}
        if task.kind == "lookup":
            fields.update(oracle[0][0][1])
        if task.kind == "clarify":
            fields["caseNumber"] = next(
                json.loads(key)[1]["caseNumber"] for key in records if "caseNumber" in json.loads(key)[1]
            )
        prompt[-1]["content"] = rng.choice(INDEPENDENT_PROMPTS[task.kind]).format(**fields)
        return replace(
            task,
            prompt=prompt,
            records=records,
            oracle=oracle,
            required=tuple(c for turn in oracle for c in turn),
            alternatives=alternatives,
        )

    reference = oracle[0][-1][1]["caseNumber"]
    directory = oracle[0][-1]
    directory_key = call_key(*directory)
    locator = records[directory_key]["locator"]
    cue = rng.choice(
        (
            "The original office forwarded this file.",
            "I need the current record from the service registry.",
            "The copy I have is historical.",
            "Please use the live record.",
        )
    )
    prompt[-1]["content"] = f"For case {reference}, {cue} {rng.choice(PHRASINGS[task.kind])}"
    if task.kind in ("migrated", "audit"):
        slip = f"Route {rng.randrange(10000, 90000)}"
        bridge = extra("resolveServiceKey", routingSlip=slip)
        records[directory_key] = {"routingSlip": slip, "record_status": "forwarded"}
        records[call_key(*bridge)] = {"serviceKey": locator}
        oracle = (oracle[0], (bridge,), *oracle[1:])
        alternatives = tuple((path[0], bridge, *path[1:]) for path in alternatives)
        if task.kind == "audit":
            access = oracle[-2][-1]
            final = oracle[-1][0]
            barcode = f"Review {rng.randrange(10000, 90000)}"
            records[call_key(*access)]["reviewBarcode"] = barcode
            records[call_key(*access)].pop("audit_ticket")
            lookup = extra("locateAuditFile", reviewBarcode=barcode)
            records[call_key(*lookup)] = final[1]
            oracle = (*oracle[:-1], (lookup,), (final,))
            alternatives = tuple((*path[:-1], lookup, path[-1]) for path in alternatives)
    else:
        decision = task.answer[-1]
        verify = extra("verifyClearance", decision=decision)
        records[call_key(*verify)] = {"verified": decision}
        oracle = (*oracle, (verify,))
        alternatives = tuple((*path, verify) for path in alternatives)
    return replace(
        task,
        prompt=prompt,
        records=records,
        oracle=oracle,
        required=tuple(c for turn in oracle for c in turn),
        alternatives=alternatives,
    )
