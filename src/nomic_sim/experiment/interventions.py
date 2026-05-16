"""Canonical single-factor rule interventions for causal experiments."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

RuleOverrides = dict[int, dict[str, Any]]

_RULE_INTERVENTIONS: dict[str, RuleOverrides] = {
    "majority_from_start": {
        203: {
            "unanimity_required": False,
            "majority_threshold": 0.5,
            "text": (
                "A rule-change is adopted if and only if the vote receives a simple "
                "majority (more than half) of all eligible voters' approval."
            ),
        }
    },
    "no_rejection_penalty": {
        206: {
            "penalty_for_defeat": 0,
            "text": (
                "When a proposed rule-change is defeated, the player who proposed it "
                "loses 0 points."
            ),
        }
    },
    "no_dissent_bonus": {
        204: {
            "points_for_dissent": 0,
            "text": (
                "If and when rule-changes can be adopted without unanimity, the players "
                "who vote against winning proposals shall receive 0 points at the end of "
                "the turn on which the vote takes place."
            ),
        }
    },
}

RULE_INTERVENTION_CHOICES: tuple[str, ...] = tuple(sorted(_RULE_INTERVENTIONS))


def get_rule_intervention_overrides(name: str | None) -> RuleOverrides | None:
    """Return a deep copy of the requested rule intervention overrides."""
    if name is None:
        return None
    if name not in _RULE_INTERVENTIONS:
        choices = ", ".join(RULE_INTERVENTION_CHOICES)
        raise ValueError(
            f"Unknown rule intervention {name!r}. Expected one of: {choices}"
        )
    return deepcopy(_RULE_INTERVENTIONS[name])


def merge_rule_overrides(
    base: RuleOverrides | None,
    extra: RuleOverrides | None,
) -> RuleOverrides | None:
    """Deep-merge two rule-override maps without mutating either input."""
    if base is None and extra is None:
        return None

    merged: RuleOverrides = deepcopy(base or {})
    for rule_number, attrs in (extra or {}).items():
        merged[rule_number] = {
            **deepcopy(merged.get(rule_number, {})),
            **deepcopy(attrs),
        }
    return merged
