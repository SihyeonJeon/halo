"""Fixed prompt-only calibration variants."""

BASE = "Return only the requested value. If a required detail is missing, ask a short question."

EVIDENCE = (
    "Read the whole conversation, including tool results. If it already contains reliable evidence for the answer, "
    "use that evidence directly. Use a tool when an authoritative value is absent or exact calculation is unreliable. "
    "Follow references only until you find the requested value. If a required input is missing, ask for it."
)
COST = (
    "Each tool call incurs latency. Choose the cheapest action that can deliver a reliable answer. Do easy arithmetic "
    "directly and reuse valid results for the same record. Use the relevant tool for fresh, hidden, or difficult "
    "information. Stop calling as soon as the request is resolved. Ask before guessing a required argument."
)
CHECKLIST = (
    "Before acting, check whether the answer is already known, whether an existing result applies to this exact item, "
    "and whether a new call can supply the missing evidence. If you can answer accurately now, answer. If you need "
    "evidence and have the required inputs, call the tool. If an input is missing, ask the user for that input."
)

PROMPTS = {
    "default": BASE,
    "evidence": f"{BASE}\n{EVIDENCE}",
    "cost": f"{BASE}\n{COST}",
    "checklist": f"{BASE}\n{CHECKLIST}",
    "fewshot-evidence": (
        f"{BASE}\n{EVIDENCE}\nExamples of decisions:"
        "\nA packing note gives the seal code ZX38 and the user asks for it → reply ZX38."
        "\nThe user requests a humidity reading that is absent and gives a sensor identifier → fetch the reading."
        "\nThe reading is already in a tool result for that sensor and moment → report it directly."
        "\nThe reading tool requires a date and the date is absent → ask which date to read."
    ),
    "fewshot-cost": (
        f"{BASE}\n{COST}\nExamples of decisions:"
        "\nThree bundles of six labels each → reply 18."
        "\nAn exact total involving two large measured integers → calculate using the available tool."
        "\nA directory returns a pointer to a different record containing the answer → read the referenced record."
        "\nAn earlier result belongs to a different identifier → fetch the result for the requested identifier."
    ),
}
