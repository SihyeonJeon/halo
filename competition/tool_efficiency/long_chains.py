"""Add certificate issuance and final clearance reads to training joins."""

import hashlib
from dataclasses import replace

from hard_records import graphs
from records import call_key
from tasks import schema

CERTIFICATE_TOOLS = (
    schema("ops_issue_certificate", "Issue the final certificate using a draft clearance receipt.", draft="string"),
    schema(
        "ops_read_certificate", "Read the signed clearance decision from its issued certificate.", certificate="string"
    ),
)


def training_graphs(seed, count, long_chains=False, route_hints=False):
    for index, task in enumerate(graphs("train", seed, count)):
        if not long_chains or index % 3 == 0:
            yield task
            continue
        join = task.oracle[-1][-1]
        record = task.records[call_key(*join)]
        key = hashlib.sha256(task.id.encode()).hexdigest()
        draft, certificate = f"Draft {int(key[:5], 16)}", f"Certificate {int(key[5:10], 16)}"
        issue = ("ops_issue_certificate", {"draft": draft})
        read = ("ops_read_certificate", {"certificate": certificate})
        records = {
            **task.records,
            call_key(*join): {"draft_clearance_receipt": draft, "state": "provisional"},
            call_key(*issue): {"certificate": certificate, "state": "issued"},
            call_key(*read): record,
        }
        if route_hints and index % 4 != 1:
            records[call_key(*join)]["next_tool"] = "ops_issue_certificate"
            records[call_key(*issue)]["next_tool"] = "ops_read_certificate"
        suffix = (
            " The handover needs signed clearance from the final certificate.",
            " Use the issued certificate for clearance. A draft receipt is insufficient.",
            " The compliance check requires the signed decision rather than a provisional clearance.",
        )[index // 3 % 3]
        messages = [*task.prompt[:-1], {**task.prompt[-1], "content": task.prompt[-1]["content"] + suffix}]
        yield replace(
            task,
            id=task.id.replace("graphs:train:", "graphs:train:certificate:"),
            records=records,
            oracle=(*task.oracle, (issue,), (read,)),
            required=(*task.required, issue, read),
            prompt=messages,
        )


def has_certificate_tasks(tasks):
    return any(task.id.startswith("graphs:train:certificate:") for task in tasks)
