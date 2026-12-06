"""Prompt template (no few-shot, no hints)."""

PROMPT_VERSION = "v1"

TEMPLATE = (
    "Look at the image of a display. {question} "
    "If you cannot read the required value with confidence, reply exactly: CANNOT READ"
)


def build_prompt(question: str) -> str:
    return TEMPLATE.format(question=question)
