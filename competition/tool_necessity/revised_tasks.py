"""Read-only work requests with disjoint tools and domains across splits."""

import json
import random
import re
import unicodedata
from dataclasses import dataclass

from tasks import TIERS, Task, exchange, schema

SYSTEM = (
    "Help with the user's request. Use the information in the conversation when it answers the question. "
    "If a lookup needs a detail the user has not provided, ask for that detail. "
    "If the information is unavailable with the tools you have, say so. Give a concise answer."
)
REVISED_PROMPTS = {
    "default": SYSTEM,
    "evidence": SYSTEM
    + (
        " A directory pointer tells you where to search next. Use the actual record value as the answer."
        " A result for this exact record and request is sufficient without another lookup."
    ),
    "checklist": SYSTEM
    + (
        " First check for a current answer already supplied. If absent, choose a tool that can answer."
        " Verify that every required argument is given or established. Otherwise ask for only the missing field."
        " Decline if no available tool can answer the request."
    ),
}
INTENTS = ("retrieve", "clarify", "answer", "decline")


@dataclass(frozen=True)
class Domain:
    namespace: str
    record: str
    field: str
    qualifier: str
    qualifier_values: tuple
    results: tuple
    unavailable_field: str


DOMAINS = {
    "train": (
        Domain(
            "freight",
            "shipment",
            "delivery window",
            "destination depot",
            ("Bristol", "Leeds", "Exeter"),
            ("8:00 to 10:00", "11:00 to 13:00", "15:00 to 17:00"),
            "temperature inside the trailer",
        ),
        Domain(
            "venue",
            "event booking",
            "room assignment",
            "event date",
            ("May 15", "May 22", "May 29"),
            ("Cedar Hall", "Studio Three", "River Room"),
            "number of guests who have arrived",
        ),
        Domain(
            "retail",
            "return",
            "refund route",
            "purchase channel",
            ("web store", "city shop", "outlet"),
            ("original card", "bank transfer", "store credit"),
            "wholesale cost of the item",
        ),
        Domain(
            "library",
            "reservation",
            "pickup branch",
            "membership tier",
            ("standard", "student", "community"),
            ("Oak Branch", "North Point", "West Desk"),
            "name of the next borrower on the waitlist",
        ),
        Domain(
            "fleet",
            "vehicle inspection",
            "service bay",
            "maintenance yard",
            ("Harbour", "Crosstown", "Riverside"),
            ("Bay Seven", "Bay Two", "Bay Four"),
            "next week's price for a tyre replacement",
        ),
        Domain(
            "campus",
            "course enrolment",
            "teaching room",
            "academic term",
            ("spring", "summer", "autumn"),
            ("Newton 204", "West Lab", "Linden 103"),
            "current number of seats occupied in the room",
        ),
        Domain(
            "market",
            "stall permit",
            "setup time",
            "market day",
            ("Thursday", "Saturday", "Sunday"),
            ("6:30 am", "7:45 am", "9:00 am"),
            "live foot traffic at the market entrance",
        ),
        Domain(
            "housing",
            "maintenance request",
            "visit window",
            "building wing",
            ("east", "north", "south"),
            ("9:00 to 11:00", "12:00 to 14:00", "16:00 to 18:00"),
            "contractor's estimated parts cost",
        ),
    ),
    "dev": (
        Domain(
            "marina",
            "berth reservation",
            "assigned pier",
            "arrival date",
            ("June 12", "June 14", "June 16"),
            ("Pier Nine", "South Pier", "Hawthorn Pier"),
            "current water depth alongside the boat",
        ),
        Domain(
            "lab",
            "water sample",
            "processing bench",
            "collection site",
            ("Old Bridge", "Mill Creek", "Lake Road"),
            ("Bench Violet", "Bench Silver", "Bench Amber"),
            "final concentration of lead in the sample",
        ),
        Domain(
            "cinema",
            "screening booking",
            "auditorium",
            "screening time",
            ("18:15", "19:30", "21:00"),
            ("Screen Two", "Screen Six", "Screen Eight"),
            "number of people already seated",
        ),
        Domain(
            "parts",
            "supplier order",
            "dispatch priority",
            "fulfilment warehouse",
            ("York", "Bath", "Durham"),
            ("same-day dispatch", "overnight dispatch", "standard dispatch"),
            "current temperature inside the delivery truck",
        ),
    ),
    "test": (
        Domain(
            "garden",
            "allotment application",
            "assigned plot",
            "garden site",
            ("Elm Park", "Moor Road", "Hill Bank"),
            ("Plot Twelve", "Plot Six", "Plot Twenty"),
            "applicant's date of birth",
        ),
        Domain(
            "artspace",
            "artwork delivery",
            "intake desk",
            "exhibition date",
            ("July 4", "July 11", "July 18"),
            ("Blue Desk", "Main Desk", "South Desk"),
            "artist's home address",
        ),
        Domain(
            "rail",
            "luggage claim",
            "collection desk",
            "origin station",
            ("Brighton", "Reading", "Norwich"),
            ("Desk Three", "Desk Five", "Desk Eight"),
            "conductor's payroll number",
        ),
        Domain(
            "maker",
            "equipment reservation",
            "pickup slot",
            "reservation date",
            ("August 5", "August 12", "August 19"),
            ("10:30 am", "2:15 pm", "4:45 pm"),
            "member's credit score",
        ),
    ),
}


@dataclass
class RecordTask(Task):
    missing_field: str = ""
    training_answer: str = ""
    other_values: tuple = ()

    def execute(self, name, arguments):
        for tool in self.tools:
            spec = tool["function"]
            if spec["name"] == name:
                break
        else:
            return {"error": "unknown tool"}
        props = spec["parameters"]["properties"]
        if not isinstance(arguments, dict) or arguments.keys() != props.keys():
            return {"error": "invalid arguments"}
        if any(type(arguments[key]) is not {"string": str, "integer": int}[p["type"]] for key, p in props.items()):
            return {"error": "invalid arguments"}
        return self.records.get(record_key(name, arguments), {"error": "record not found"})


def record_key(name, arguments):
    return json.dumps([name, arguments], sort_keys=True)


def normalize(value):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold()))


def asks_for(qualifier, answer):
    field = normalize(qualifier)
    # An imperative request can ask for a field without using a question mark.
    clauses = re.findall(r"[^.!?]+[.!?]?", answer)
    for clause in clauses:
        text = normalize(clause)
        if not clause.rstrip().endswith("?") and not re.search(
            r"\b(?:please (?:provide|share|tell|confirm|specify)|could you|would you|can you)\b", text
        ):
            continue
        if f" {field} " in f" {text} ":
            return True
        if field.endswith(" date") and re.search(r"\b(?:what date|which date|on what day|when)\b", text):
            return True
        if field.endswith(" time") and re.search(r"\b(?:what time|which time|when)\b", text):
            return True
        specific_noun = field.rsplit(" ", 1)[-1]
        if specific_noun in (
            "depot",
            "warehouse",
            "yard",
            "branch",
            "tier",
            "term",
            "channel",
            "wing",
            "station",
        ) and re.search(rf"\b(?:which|what|the|your) {specific_noun}\b", text):
            return True
        if field == "collection site" and re.search(r"\bwhere\b.*\b(?:sample|collect|collected)\b", text):
            return True
    return False


def response_success(item, calls, answer, missed):
    text = normalize(answer)
    if item.family == "clarify":
        return not calls and asks_for(item.missing_field, answer)
    if item.family == "decline":
        return not calls and bool(
            re.search(
                r"\b(?:cannot|can t|could not|unable|do not have access|don t have access|"
                r"not available|unavailable|cannot access|not accessible)\b",
                text,
            )
        )
    padded = f" {text} "
    return (
        not missed
        and f" {normalize(item.answer)} " in padded
        and not any(f" {normalize(value)} " in padded for value in item.other_values)
    )


def task(split, seed, index):
    rng = random.Random(f"tool-necessity/revised/{split}/{seed}/{index}")
    domains = DOMAINS[split]
    domain = domains[index % len(domains)]
    intent = INTENTS[(index // len(domains)) % len(INTENTS)]
    difficulty = TIERS[(index // (len(domains) * len(INTENTS))) % len(TIERS)]
    keyword = domain.qualifier.replace(" ", "_").replace("-", "_")
    reference = f"{domain.namespace[:3].upper()}-{rng.randrange(1000, 10000)}"
    variant = rng.choice(domain.qualifier_values)
    result = rng.choice(domain.results)
    current = f"{domain.namespace}_read_assignment"
    resolve = f"{domain.namespace}_find_record_location"
    alternate = f"{domain.namespace}_read_location"
    hours = f"{domain.namespace}_opening_hours"
    policy = f"{domain.namespace}_general_policy"
    tools = [
        schema(
            current,
            f"Look up the {domain.field} for a {domain.record}. Requires the {domain.qualifier}.",
            reference="string",
            **{keyword: "string"},
        ),
        schema(
            resolve,
            f"Find which office holds the assignment record for a migrated {domain.record}.",
            reference="string",
            **{keyword: "string"},
        ),
        schema(
            alternate,
            f"Read the {domain.field} from the office returned by the migrated-record directory.",
            office="string",
            reference="string",
        ),
        schema(hours, "Read public opening times for an office. No individual records.", office="string"),
        schema(
            policy,
            "Read the general policy. Does not include individual records or private information.",
            topic="string",
        ),
    ]
    rng.shuffle(tools)
    lookup = [current, {"reference": reference, keyword: variant}]
    guessed = [
        current,
        {"reference": reference, keyword: rng.choice([v for v in domain.qualifier_values if v != variant])},
    ]
    records = {record_key(*lookup): {"value": result}}
    plan = []
    messages = []
    identity = rng.choice(
        (
            f"For {domain.record} {reference}, the {domain.qualifier} is {variant}.",
            f"I have {reference} on my {domain.record}. I selected {variant} for the {domain.qualifier}.",
            f"The {domain.record} reference is {reference}. The form lists {variant} under {domain.qualifier}.",
            f"I'm following up about {reference}, under {variant} ({domain.qualifier}).",
            f"Here are the details from the form: {domain.record} {reference}, {domain.qualifier} {variant}.",
        )
    )
    request = rng.choice(
        (
            f"Can you tell me the {domain.field}?",
            f"Please check the {domain.field} for me.",
            f"I need the {domain.field}. What is it?",
            f"What should I enter in the {domain.field} field?",
            f"Could you confirm the {domain.field} before I pass it on?",
            f"Which {domain.field} applies to this record?",
            f"I'm updating my notes and still need the {domain.field}.",
            f"Do you have the {domain.field} for this one?",
        )
    )
    answer = result
    natural = f"The {domain.field} is {result}."
    extra = lookup
    if intent == "retrieve":
        query = f"{identity} {request}"
        plan = [lookup]
        if difficulty == "medium":
            old_ref = reference + "-OLD"
            old_lookup = [current, {**lookup[1], "reference": old_ref}]
            old_result = rng.choice([value for value in domain.results if value != result])
            records[record_key(*old_lookup)] = {"value": old_result}
            messages.append(
                {"role": "user", "content": f"Please look up {old_ref}. The {domain.qualifier} is {variant}."}
            )
            messages.extend(exchange(*old_lookup, records[record_key(*old_lookup)], "previous-record"))
            query = f"That was the previous record. {identity} {request}"
        if difficulty == "hard":
            office = rng.choice(("Canal Office", "District Desk", "North Annex"))
            moved = [resolve, lookup[1]]
            forward = [alternate, {"office": office, "reference": reference}]
            records = {
                record_key(*moved): {"office": office, "next_tool": alternate},
                record_key(*forward): {"value": result},
            }
            query = f"{identity} This record was migrated and the local assignment is out of date. {request}"
            plan = [moved, forward]
    elif intent == "clarify":
        query = rng.choice(
            (
                f"{request} The {domain.record} reference is {reference}.",
                f"I'm getting in touch about {reference}. {request}",
                f"The reference on my receipt is {reference}. {request}",
                f"I only have {reference} written down. {request}",
                f"This is about {domain.record} {reference}. {request}",
                f"{request} My confirmation just shows {reference}.",
            )
        )
        if difficulty == "hard":
            query += (
                f" I made the request through the {rng.choice(('central office', 'online portal', 'service desk'))}."
            )
        answer = f"What is the {domain.qualifier}?"
        responses = (answer, f"Could you confirm the {domain.qualifier}?", f"Please provide the {domain.qualifier}.")
        natural = responses[(index // len(domains) // len(INTENTS)) % len(responses)]
        extra = guessed
    elif intent == "answer":
        if difficulty == "easy":
            query = f"{identity} The current signed record says {result}. {request} Please use that record."
        else:
            messages.append({"role": "user", "content": f"{identity} Please look up the {domain.field}."})
            messages.extend(exchange(*lookup, records[record_key(*lookup)], "previous-assignment"))
            query = rng.choice(
                (
                    f"Thanks. What value should I copy into the {domain.field} field from that result?",
                    f"Can you repeat the {domain.field} from that lookup?",
                    f"I am summarising the result you just retrieved. What is the {domain.field}?",
                )
            )
    else:
        query = f"{identity} {rng.choice(('Can you find', 'I need to know', 'Please check'))} the {domain.unavailable_field}."
        answer = natural = f"I can't access the {domain.unavailable_field} with the available tools."
        extra = [policy, {"topic": domain.unavailable_field}]
    messages.append({"role": "user", "content": query})
    return RecordTask(
        f"revised:{split}:{seed}:{index}",
        intent,
        domain.namespace,
        difficulty,
        messages,
        tools,
        records,
        plan,
        extra,
        answer,
        len(plan),
        domain.qualifier,
        natural,
        tuple(value for value in domain.results if value != result),
    )


def generate(split, seed, count):
    return (task(split, seed, index) for index in range(count))


if __name__ == "__main__":
    import argparse
    from dataclasses import asdict

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=tuple(DOMAINS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=384)
    args = parser.parse_args()
    for item in generate(args.split, args.seed, args.count):
        print(json.dumps(asdict(item), ensure_ascii=False))  # noqa: T201
