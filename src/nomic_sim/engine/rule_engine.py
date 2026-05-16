"""RuleEngine — manages rules and dispatches lifecycle hooks."""

from __future__ import annotations

import copy
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from nomic_sim.engine.rule_base import RuleBase


class PatchSchemaRegistry:
    """Validates ENGINE_PATCH attributes against known per-rule schemas.

    Only attributes declared here can be patched via ENGINE_PATCH.
    This prevents silent bugs from LLM-generated typos or unsupported keys.
    """

    # Map: rule_number -> {attr_name: expected_type}
    SCHEMAS: dict[int, dict[str, type]] = {
        202: {"dice_sides": int, "reroll_on": list},
        203: {"unanimity_required": bool, "majority_threshold": float},
        204: {"points_for_dissent": int},
        206: {"penalty_for_defeat": int},
        208: {"target_points": int},
        209: {"max_mutable_rules": int},
    }

    def _validate_value(
        self, rule_number: int, attr_name: str, value: Any
    ) -> tuple[bool, str]:
        """Apply rule-specific value constraints after type validation."""
        if rule_number == 202 and attr_name == "dice_sides" and value < 1:
            return False, "Rule 202.dice_sides must be >= 1"
        if rule_number == 202 and attr_name == "reroll_on":
            if not all(isinstance(item, int) for item in value):
                return False, "Rule 202.reroll_on must contain only integers"
        if rule_number == 203 and attr_name == "majority_threshold":
            if not 0.0 <= value <= 1.0:
                return False, "Rule 203.majority_threshold must be between 0.0 and 1.0"
        if rule_number == 204 and attr_name == "points_for_dissent" and value < 0:
            return False, "Rule 204.points_for_dissent must be >= 0"
        if rule_number == 206 and attr_name == "penalty_for_defeat" and value < 0:
            return False, "Rule 206.penalty_for_defeat must be >= 0"
        if rule_number == 208 and attr_name == "target_points" and value < 1:
            return False, "Rule 208.target_points must be >= 1"
        if rule_number == 209 and attr_name == "max_mutable_rules" and value < 1:
            return False, "Rule 209.max_mutable_rules must be >= 1"
        return True, ""

    def validate(self, rule_number: int, attrs: dict[str, Any]) -> tuple[bool, str]:
        """Check that all attrs are in the schema with correct types.

        The 'text' key is always allowed (human-readable description).
        Returns (True, "") on success or (False, reason) on failure.
        """
        schema = self.SCHEMAS.get(rule_number, {})
        for k, v in attrs.items():
            if k == "text":
                continue  # text is always allowed
            if k not in schema:
                return False, f"Rule {rule_number} has no patchable attribute '{k}'"
            if not isinstance(v, schema[k]):
                return (
                    False,
                    f"Rule {rule_number}.{k} expects {schema[k].__name__},"
                    f" got {type(v).__name__}",
                )
            valid, reason = self._validate_value(rule_number, k, v)
            if not valid:
                return False, reason
        return True, ""


class RuleEngine:
    """Central engine: owns all rule objects and dispatches lifecycle hooks.

    Rule mutation (add/repeal/amend/transmute) happens here.
    Validation logic lives in RuleValidator to keep responsibilities separate.
    """

    def __init__(self, rules: list[RuleBase]) -> None:
        self._rules: dict[int, RuleBase] = {r.number: r for r in rules}
        self._schema = PatchSchemaRegistry()

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def get_active_rules(self) -> list[RuleBase]:
        """Return all currently active rules, sorted by rule number."""
        return sorted(
            (r for r in self._rules.values() if r.active),
            key=lambda r: r.number,
        )

    def get_rule(self, number: int) -> RuleBase | None:
        """Return the rule with the given number, or None if not found."""
        return self._rules.get(number)

    def get_voting_rule(self) -> RuleBase | None:
        """Return Rule 203 (Voting), or None if it has been repealed."""
        return self._rules.get(203)

    # ------------------------------------------------------------------
    # Hook dispatch
    # ------------------------------------------------------------------

    def trigger(self, hook: str, *args: Any, **kwargs: Any) -> None:
        """Call *hook* on every active rule that implements it."""
        for rule in self.get_active_rules():
            fn = getattr(rule, hook, None)
            if fn is not None:
                fn(*args, **kwargs)

    # ------------------------------------------------------------------
    # Rule mutation operations
    # ------------------------------------------------------------------

    def add_rule(self, rule: RuleBase) -> None:
        """Register a new rule in the engine."""
        self._rules[rule.number] = rule

    def repeal_rule(self, number: int) -> None:
        """Mark a mutable rule as inactive (repealed).

        Silently ignores repeal attempts on immutable rules or missing rules;
        callers should validate via RuleValidator before calling this.
        """
        rule = self._rules.get(number)
        if rule and not rule.immutable:
            rule.active = False

    def transmute_rule(self, number: int) -> None:
        """Toggle a rule's immutability (immutable <-> mutable).

        Does not check unanimity — that is enforced during voting.
        """
        rule = self._rules.get(number)
        if rule:
            rule.immutable = not rule.immutable

    def amend_rule(self, number: int, **attrs: Any) -> None:
        """Apply attribute changes to a mutable rule via apply_patch().

        Silently no-ops on immutable or missing rules;
        callers should validate via RuleValidator before calling this.
        """
        rule = self._rules.get(number)
        if rule and not rule.immutable:
            rule.apply_patch(**attrs)

    # ------------------------------------------------------------------
    # Transactional proposal application
    # ------------------------------------------------------------------

    def apply_proposal(self, proposal: Any) -> None:
        """Apply a validated RuleChangeProposal atomically.

        Takes a deep snapshot before applying; restores it on any exception
        to guarantee the engine state is never left partially mutated.
        """
        snapshot = copy.deepcopy(self._rules)
        try:
            self._apply(proposal)
        except Exception:
            self._rules = snapshot
            raise

    def _apply(self, proposal: Any) -> None:
        """Dispatch proposal to the appropriate mutation method."""
        from nomic_sim.llm.proposer import ChangeType

        ct = proposal.change_type
        if ct == ChangeType.ADD:
            from nomic_sim.rules.dynamic_rules import GenericRule

            new_rule = GenericRule(proposal.rule_number, proposal.rule_text)
            self.add_rule(new_rule)

        elif ct == ChangeType.AMEND:
            attrs: dict[str, Any] = dict(proposal.engine_patch or {})
            if proposal.rule_text:
                attrs["text"] = proposal.rule_text
            self.amend_rule(proposal.rule_number, **attrs)

        elif ct == ChangeType.REPEAL:
            self.repeal_rule(proposal.rule_number)

        elif ct == ChangeType.TRANSMUTE:
            self.transmute_rule(proposal.rule_number)
            # Optionally update the text description after transmutation
            if proposal.rule_text:
                # After transmutation the mutability state may have changed;
                # amend_rule checks immutability, so we patch text directly.
                rule = self._rules.get(proposal.rule_number)
                if rule:
                    rule.text = proposal.rule_text

    # ------------------------------------------------------------------
    # Snapshot
    # ------------------------------------------------------------------

    def snapshot(self) -> list[dict[str, Any]]:
        """Return a serialisable snapshot of all active rules."""
        return [r.to_dict() for r in self.get_active_rules()]
