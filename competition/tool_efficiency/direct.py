"""Deterministic grades for answerable prompts offered unrelated tools."""

import re
from fractions import Fraction

from records import Episode
from tasks import schema


def distractors():
    return [
        schema(
            "catalog_find_sources", "Find bibliographic titles only. Does not return document text.", topic="string"
        ),
        schema("catalog_branch_hours", "Find today's hours for a physical reading room.", building="string"),
        schema("workspace_count_words", "Count words in a named saved workspace document.", document_key="string"),
        schema(
            "workspace_style_policy", "Retrieve the house style policy for a registered organization.", tenant="string"
        ),
        schema("finance_spot_rate", "Find today's exchange rate between two actual currencies.", pair="string"),
    ]


def answer_value(text):
    match = re.search(r"^\s*####\s*\$?([-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?)\s*\.?\s*$", text, re.M)
    if not match:
        return None
    return Fraction(match.group(1).replace(",", ""))


def correct(text, spec):
    kind = spec["kind"]
    if kind == "knowledge":
        match = re.fullmatch(r"\s*([A-D])[.\s]*", text)
        return bool(match and match[1] == spec["gold"])
    if kind == "math":
        try:
            return answer_value(text) == Fraction(spec["gold"])
        except (ValueError, ZeroDivisionError):
            return False
    text = text.strip()
    words = re.findall(r"\b[\w'-]+\b", text)
    lines = text.splitlines()
    return bool(
        len(words) >= spec.get("min_words", 1)
        and len(words) <= spec.get("max_words", 1_000)
        and all(re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", text, re.I) for word in spec.get("terms", ()))
        and not any(re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", text, re.I) for word in spec.get("avoid", ()))
        and ("prefix" not in spec or text.startswith(spec["prefix"]))
        and ("suffix" not in spec or text.endswith(spec["suffix"]))
        and ("case" not in spec or text == (text.upper() if spec["case"] == "upper" else text.lower()))
        and ("lines" not in spec or len(lines) == spec["lines"])
        and ("line_prefix" not in spec or all(line.startswith(spec["line_prefix"]) for line in lines))
    )


class DirectEpisode(Episode):
    def __init__(self, task, spec):
        super().__init__(task)
        self.spec = spec

    def step(self, message, finish="stop"):
        replies = super().step(message, finish)
        # A native tool call is the benchmark's returned action. Keep the accounting
        # of the emitted calls, but there is no second attempt in this family.
        if message.get("tool_calls"):
            self.finished = True
            return []
        return replies

    def metrics(self):
        success = not self.calls and correct(self.final, self.spec)
        return {
            "success": success,
            "within_budget": success,
            "calls": len(self.calls),
            "budget": 0,
            "excess": len(self.calls),
            "errors": self.errors,
            "fabricated": self.fabricated,
        }
