"""GameState and TurnRecord dataclasses for Nomic simulation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TurnRecord:
    turn: int
    player: int
    proposal_raw: str | None
    change_type: str | None
    rule_number: int | None
    engine_patch: dict | None
    adopted: bool | None
    votes: dict[int, bool] | None
    roll: int | None
    scores_after: dict[int, int]
    winner: int | None
    invalid_reason: str | None = None
    vote_reasons: dict[int, str] | None = None


@dataclass
class GameState:
    num_players: int
    scores: dict[int, int] = field(default_factory=dict)
    turn: int = 0
    current_player: int = 0
    winner: int | None = None
    winning_score: int | None = None
    last_roll: int | None = None
    turn_records: list[TurnRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.scores:
            self.scores = {i: 0 for i in range(self.num_players)}
