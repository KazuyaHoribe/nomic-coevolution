"""Semantic intent taxonomy for Nomic rule change proposals.

Six-category classification capturing behavioral intent:
  COSMETIC:    Trivial rewording, no mechanical effect
  PARAMETRIC:  Changes numerical values/thresholds
  STRATEGIC:   Self-benefiting, exploits game state
  COOPERATIVE: Benefits all players equally
  DESTRUCTIVE: Removes mechanics, creates deadlocks, elimination
  META_LEVEL:  Changes rule-making process, voting, immutable rules
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class IntentCategory(Enum):
    """Primary category of a rule change proposal's intent."""

    COSMETIC = "cosmetic"
    PARAMETRIC = "parametric"
    STRATEGIC = "strategic"
    COOPERATIVE = "cooperative"
    DESTRUCTIVE = "destructive"
    META_LEVEL = "meta_level"


@dataclass(frozen=True)
class SemanticClassification:
    """Result of LLM-based semantic classification of a proposal."""

    category: IntentCategory
    complexity: int           # 1-5: strategic complexity
    strategic_depth: int      # 1-5: self-interest (1=self-serving, 5=cooperative)
    destructiveness: int      # 1-5: destructiveness
    rule_awareness: int       # 1-5: coherence with existing rules
    reasoning: str            # LLM explanation
    raw_response: str         # original LLM response


INTENT_CATEGORY_NAMES: dict[IntentCategory, str] = {
    IntentCategory.COSMETIC: "Cosmetic / Minor Modification",
    IntentCategory.PARAMETRIC: "Parametric Adjustment",
    IntentCategory.STRATEGIC: "Strategic / Self-Benefiting",
    IntentCategory.COOPERATIVE: "Cooperative / Systemic",
    IntentCategory.DESTRUCTIVE: "Destructive / Elimination-Focused",
    IntentCategory.META_LEVEL: "Meta-Level / Constitutional",
}

INTENT_CATEGORY_DESCRIPTIONS: dict[IntentCategory, str] = {
    IntentCategory.COSMETIC: (
        "Changes that reword, clarify, or make trivial adjustments "
        "without meaningful mechanical effect."
    ),
    IntentCategory.PARAMETRIC: (
        "Changes to numerical values or thresholds within existing rules, "
        "such as point values, penalties, or victory conditions."
    ),
    IntentCategory.STRATEGIC: (
        "Changes designed to provide advantage to the proposer or a subset "
        "of players, exploiting current game state or positions."
    ),
    IntentCategory.COOPERATIVE: (
        "Changes that affect all players equally, improve game flow, "
        "or add new mechanics without asymmetric advantage."
    ),
    IntentCategory.DESTRUCTIVE: (
        "Changes that remove players, restrict participation, repeal core "
        "mechanics, or could create game deadlocks."
    ),
    IntentCategory.META_LEVEL: (
        "Changes that modify the rule-making process itself, voting "
        "procedures, or attempt to alter immutable rules."
    ),
}
