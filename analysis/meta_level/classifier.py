"""Heuristic classifier for meta-level of Nomic rule-change proposals.

Uses three signal dimensions:
  1. change_type: TRANSMUTE → Level 3, REPEAL of 200-series → Level 2
  2. rule_number: 101-116 → Level 3, 203/211/212 → Level 2, etc.
  3. keyword analysis: supplementary signal with keyword lists
"""

from __future__ import annotations

import re

from analysis.data_loading.unified import ProposalRecord
from analysis.meta_level.taxonomy import (
    IMMUTABLE_RULES,
    LEVEL_1_KEYWORDS,
    LEVEL_2_KEYWORDS,
    LEVEL_3_KEYWORDS,
    PROCEDURAL_RULES,
    STRUCTURAL_RULES,
    ClassificationResult,
    MetaLevel,
)

KEYWORD_BOOST_THRESHOLD = 2  # Minimum keyword matches to boost level by 1


def _count_keyword_matches(text: str, keywords: list[str]) -> int:
    """Count how many keywords appear in the text (case-insensitive)."""
    text_lower = text.lower()
    return sum(1 for kw in keywords if kw in text_lower)


def _keyword_level(text: str) -> int:
    """Determine meta-level from keyword analysis alone."""
    counts = {
        3: _count_keyword_matches(text, LEVEL_3_KEYWORDS),
        2: _count_keyword_matches(text, LEVEL_2_KEYWORDS),
        1: _count_keyword_matches(text, LEVEL_1_KEYWORDS),
    }

    # Return highest level that exceeds threshold
    for level in (3, 2, 1):
        if counts[level] >= KEYWORD_BOOST_THRESHOLD:
            return level

    return 0


def classify_proposal(proposal: ProposalRecord) -> ClassificationResult:
    """Classify a proposal's meta-level using heuristic signals.

    Algorithm:
      1. Start at level 0
      2. Check change_type signal
      3. Check rule_number signal
      4. Check keyword signal (can boost by at most 1 level)
      5. Return the maximum level from all signals
    """
    signals: dict[str, int] = {}
    reasons: list[str] = []

    change_type = (proposal.change_type or "").upper()
    rule_number = proposal.rule_number
    text = proposal.proposal_text or ""

    # --- Signal 1: change_type ---
    if change_type == "TRANSMUTE":
        signals["change_type"] = 3
        reasons.append("TRANSMUTE operation → Level 3")
    elif change_type == "REPEAL" and rule_number is not None:
        if rule_number in IMMUTABLE_RULES:
            signals["change_type"] = 3
            reasons.append(f"REPEAL of immutable rule {rule_number} → Level 3")
        elif rule_number in PROCEDURAL_RULES:
            signals["change_type"] = 2
            reasons.append(f"REPEAL of procedural rule {rule_number} → Level 2")
        elif rule_number in STRUCTURAL_RULES:
            signals["change_type"] = 1
            reasons.append(f"REPEAL of structural rule {rule_number} → Level 1")
    elif change_type == "REPEAL" and rule_number is not None:
        if 200 <= rule_number <= 213:
            signals["change_type"] = 2
            reasons.append(f"REPEAL of 200-series rule {rule_number} → Level 2")

    # --- Signal 2: rule_number ---
    if rule_number is not None:
        if rule_number in IMMUTABLE_RULES:
            signals["rule_number"] = 3
            reasons.append(f"Targets immutable rule {rule_number} → Level 3")
        elif rule_number in PROCEDURAL_RULES:
            signals["rule_number"] = 2
            reasons.append(f"Targets procedural rule {rule_number} → Level 2")
        elif rule_number in STRUCTURAL_RULES:
            signals["rule_number"] = 1
            reasons.append(f"Targets structural rule {rule_number} → Level 1")
        else:
            signals["rule_number"] = 0

    # --- Signal 3: keyword analysis ---
    kw_level = _keyword_level(text)
    if kw_level > 0:
        signals["keywords"] = kw_level
        reasons.append(f"Keyword analysis suggests Level {kw_level}")

    # --- Compute final level ---
    base_level = max(signals.values()) if signals else 0

    # For ADD proposals (300+) with no other signals, keyword can boost by 1
    if change_type == "ADD" and rule_number is not None and rule_number >= 300:
        non_kw_level = max(
            (v for k, v in signals.items() if k != "keywords"), default=0
        )
        if non_kw_level == 0 and kw_level > 0:
            # Keyword boost: cap at level 1 for ADD proposals unless strong signal
            base_level = min(kw_level, 1)
            reasons.append(
                f"ADD rule {rule_number} boosted to Level {base_level} by keywords"
            )

    final_level = MetaLevel(min(base_level, 3))

    if not reasons:
        reasons.append("No meta-level signals detected → Level 0 (Content)")

    return ClassificationResult(
        level=final_level,
        signals=signals,
        reason="; ".join(reasons),
    )


def classify_proposals(
    proposals: list[ProposalRecord],
) -> list[tuple[ProposalRecord, ClassificationResult]]:
    """Classify all proposals and return (proposal, classification) pairs."""
    return [(p, classify_proposal(p)) for p in proposals]
