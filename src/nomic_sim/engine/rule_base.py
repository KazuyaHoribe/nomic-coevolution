"""Core abstract base class for all Nomic rules."""
from __future__ import annotations

from typing import Any


class RuleBase:
    """Base class for all Nomic rule objects.

    Subclasses define domain-specific attributes (e.g., dice_sides, target_points)
    and override lifecycle hooks they need to participate in.
    """

    number: int
    title: str = ""
    immutable: bool = False
    active: bool = True
    text: str = ""

    def __init__(self) -> None:
        if not hasattr(self, "number"):
            raise ValueError("Rule subclass must define a class-level .number attribute")

    def apply_patch(self, **attrs: Any) -> None:
        """Mutate any known attribute — core of the dynamic rule system.

        Raises AttributeError for unknown attributes to prevent silent bugs
        from ENGINE_PATCH typos.
        """
        for k, v in attrs.items():
            if not hasattr(self, k):
                raise AttributeError(
                    f"Rule {self.number} has no attribute '{k}'"
                )
            setattr(self, k, v)

    # ------------------------------------------------------------------
    # Lifecycle hooks — override selectively in subclasses
    # ------------------------------------------------------------------

    def on_turn_start(self, state: dict[str, Any], player: int) -> None:
        """Called at the beginning of a player's turn."""
        pass

    def on_turn_end(self, state: dict[str, Any], player: int) -> None:
        """Called at the end of a player's turn."""
        pass

    def on_proposal_attempt(self, state: dict[str, Any], player: int) -> None:
        """Called when a player attempts to make a proposal."""
        pass

    def on_accept_proposal(self, state: dict[str, Any], proposal: Any) -> None:
        """Called when a proposal is accepted (after voting)."""
        pass

    def on_game_end_check(self, state: dict[str, Any]) -> None:
        """Called to check if the game should end (victory/impasse)."""
        pass

    def on_proposal_voted(
        self,
        state: dict[str, Any],
        proposal: Any,
        votes: dict[int, bool],
        adopted: bool,
        proponent: int,
    ) -> None:
        """Called after voting completes, regardless of outcome.

        Used for dissent bonus (Rule 204) and defeat penalty (Rule 206).
        """
        pass

    def voting_threshold(self, votes_for: int, total: int) -> bool:
        """Return True if the vote count meets the passing threshold.

        Default: unanimity required. Rule 203 overrides this.
        """
        return votes_for == total

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Return a snapshot suitable for logging."""
        return {
            "number": self.number,
            "title": self.title,
            "immutable": self.immutable,
            "active": self.active,
            "text": self.text,
        }

    def __repr__(self) -> str:
        mutability = "I" if self.immutable else "M"
        status = "active" if self.active else "repealed"
        return f"<Rule #{self.number} {mutability} {status}>"
