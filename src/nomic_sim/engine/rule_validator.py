"""RuleValidator — pre-flight checks for Nomic rule change proposals."""
from __future__ import annotations

from typing import Any

from nomic_sim.engine.rule_engine import PatchSchemaRegistry, RuleEngine


class ValidationResult:
    """Result of a proposal validation check."""

    def __init__(self, valid: bool, reason: str = "") -> None:
        self.valid = valid
        self.reason = reason

    def __bool__(self) -> bool:
        return self.valid

    def __repr__(self) -> str:
        if self.valid:
            return "ValidationResult(valid=True)"
        return f"ValidationResult(valid=False, reason={self.reason!r})"


class RuleValidator:
    """Validates RuleChangeProposals against Nomic constitutional constraints.

    Enforces:
      Rule 110 — immutable rules cannot be amended or repealed
      Rule 114 — at least one mutable rule must always exist
      Rule 209 — mutable rule count must not exceed max_mutable_rules
      ENGINE_PATCH schema — attribute names and types must match registry
    """

    def __init__(self, engine: RuleEngine) -> None:
        self._engine = engine
        self._schema = PatchSchemaRegistry()

    def validate(self, proposal: Any) -> ValidationResult:
        """Run all applicable checks for *proposal*.

        Returns ValidationResult(True) if the proposal is legal,
        or ValidationResult(False, reason) describing the first violation.
        """
        from nomic_sim.llm.proposer import ChangeType

        ct = proposal.change_type

        # Rule 110: immutable rules cannot be amended or repealed
        if ct in (ChangeType.AMEND, ChangeType.REPEAL):
            rule = self._engine.get_rule(proposal.rule_number)
            if rule is None:
                return ValidationResult(
                    False,
                    f"Rule {proposal.rule_number} does not exist",
                )
            if rule.immutable:
                return ValidationResult(
                    False,
                    f"Rule {proposal.rule_number} is immutable and cannot be"
                    f" amended or repealed (Rule 110)",
                )

        # Rule 114: must always have at least one mutable rule
        if ct == ChangeType.REPEAL:
            mutable_after = sum(
                1
                for r in self._engine.get_active_rules()
                if not r.immutable and r.number != proposal.rule_number
            )
            if mutable_after < 1:
                return ValidationResult(
                    False,
                    "Cannot repeal: would leave no mutable rules (Rule 114)",
                )

        # Rule 209: mutable rule count limit
        if ct == ChangeType.ADD:
            rule_209 = self._engine.get_rule(209)
            max_rules: int = getattr(rule_209, "max_mutable_rules", 25)
            current_mutable = sum(
                1 for r in self._engine.get_active_rules() if not r.immutable
            )
            if current_mutable >= max_rules:
                return ValidationResult(
                    False,
                    f"Mutable rule limit ({max_rules}) reached (Rule 209)",
                )

        # ENGINE_PATCH schema validation
        if proposal.engine_patch and ct == ChangeType.AMEND:
            ok, msg = self._schema.validate(proposal.rule_number, proposal.engine_patch)
            if not ok:
                return ValidationResult(False, f"ENGINE_PATCH schema error: {msg}")

        return ValidationResult(True)
