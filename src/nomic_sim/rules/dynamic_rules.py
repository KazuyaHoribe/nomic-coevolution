"""GenericRule — container for LLM-proposed rules without dedicated Python classes.

LLM-proposed rules (ADD proposals with number >= 301) are stored as GenericRule
instances. They carry no mechanical hooks — they exist as text context presented
to agents for future proposals and votes.
"""
from __future__ import annotations

from nomic_sim.engine.rule_base import RuleBase


class GenericRule(RuleBase):
    """A rule proposed by an LLM that has no dedicated Python class.

    Stored as text only — provides no mechanical hooks.
    The rule text is presented to LLMs as context for future proposals/votes.
    """

    immutable: bool = False
    active: bool = True

    def __init__(self, number: int, text: str, title: str = "") -> None:
        self.number = number
        self.text = text
        self.title = title or f"Rule {number}"
