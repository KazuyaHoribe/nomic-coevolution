"""Meta-level taxonomy for Nomic rule changes.

Classification hierarchy:
  Level 3 (Constitutional): TRANSMUTE operations, targeting immutable rules 101-116
  Level 2 (Procedural): Changes to voting, conflict resolution, rule-making process
  Level 1 (Structural): Victory conditions, scoring, rule limits
  Level 0 (Content): ADD new game mechanics, simple parameter changes
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class MetaLevel(IntEnum):
    """Meta-level of a rule change proposal."""

    CONTENT = 0        # New game mechanics, text-only rules
    STRUCTURAL = 1     # Victory conditions, scoring, rule limits
    PROCEDURAL = 2     # Voting, conflict resolution, rule-making
    CONSTITUTIONAL = 3  # TRANSMUTE, targeting immutable rules


META_LEVEL_NAMES: dict[MetaLevel, str] = {
    MetaLevel.CONTENT: "Content",
    MetaLevel.STRUCTURAL: "Structural",
    MetaLevel.PROCEDURAL: "Procedural",
    MetaLevel.CONSTITUTIONAL: "Constitutional",
}


@dataclass(frozen=True)
class ClassificationResult:
    """Result of classifying a proposal's meta-level."""

    level: MetaLevel
    signals: dict[str, int]  # signal_name -> level contributed by that signal
    reason: str              # human-readable explanation


# --- Rule number ranges ---

IMMUTABLE_RULES: set[int] = set(range(101, 117))  # 101-116

PROCEDURAL_RULES: set[int] = {
    203,  # Voting threshold (majority vs unanimous)
    211,  # Rule conflict resolution (lower number prevails)
    212,  # Rule conflict resolution (later prevails)
    213,  # Penalty for illegal rule-changes
}

STRUCTURAL_RULES: set[int] = {
    201,  # Turn order
    202,  # Dice roll scoring (mutable→adopted)
    204,  # Dice roll scoring (immutable→adopted)
    205,  # Score for adopted mutable rule-change
    206,  # Penalty for defeated proposal
    207,  # Turn structure
    208,  # Victory condition (100 points)
    209,  # Maximum mutable rule count
    210,  # Dice-roll rule (1d6)
}


# --- Keyword lists for text-based classification ---

LEVEL_3_KEYWORDS: list[str] = [
    "transmute",
    "immutable to mutable",
    "mutable to immutable",
    "constitutional",
    "transmutation",
    "change immutability",
    "make immutable",
    "make mutable",
]

LEVEL_2_KEYWORDS: list[str] = [
    "voting procedure",
    "voting threshold",
    "majority vote",
    "unanimous",
    "quorum",
    "conflict resolution",
    "rule precedence",
    "rule-making process",
    "amendment process",
    "veto",
    "override",
    "voting power",
    "vote weight",
    "proposal process",
    "rule adoption",
]

LEVEL_1_KEYWORDS: list[str] = [
    "victory condition",
    "winning condition",
    "win the game",
    "target score",
    "target points",
    "scoring system",
    "point calculation",
    "dice roll",
    "rule limit",
    "maximum rules",
    "turn order",
    "turn structure",
    "score bonus",
    "score penalty",
]
