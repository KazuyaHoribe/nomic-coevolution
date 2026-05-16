"""Reporter — saves game results to JSON, CSV, and rules snapshot."""
from __future__ import annotations

import csv
import json
import os
from datetime import datetime
from typing import Any

from nomic_sim.game.game_state import GameState


class Reporter:
    def __init__(self, output_dir: str = "results") -> None:
        self.output_dir = output_dir

    def save(
        self,
        state: GameState,
        engine: Any,
        experiment_config: dict[str, Any] | None = None,
    ) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(self.output_dir, ts)
        os.makedirs(run_dir, exist_ok=True)

        self._save_json(state, run_dir, experiment_config)
        self._save_csv(state, run_dir)
        self._save_rules(engine, run_dir)
        return run_dir

    def _save_json(
        self,
        state: GameState,
        run_dir: str,
        experiment_config: dict[str, Any] | None = None,
    ) -> None:
        records = []
        for rec in state.turn_records:
            records.append(
                {
                    "turn": rec.turn,
                    "player": rec.player,
                    "proposal_raw": rec.proposal_raw,
                    "change_type": rec.change_type,
                    "rule_number": rec.rule_number,
                    "engine_patch": rec.engine_patch,
                    "adopted": rec.adopted,
                    "votes": (
                        {str(k): v for k, v in rec.votes.items()}
                        if rec.votes is not None
                        else None
                    ),
                    "vote_reasons": (
                        {str(k): v for k, v in rec.vote_reasons.items()}
                        if rec.vote_reasons is not None
                        else None
                    ),
                    "roll": rec.roll,
                    "scores_after": {str(k): v for k, v in rec.scores_after.items()},
                    "winner": rec.winner,
                    "invalid_reason": rec.invalid_reason,
                }
            )

        game_log: dict[str, Any] = {
            "num_players": state.num_players,
            "total_turns": state.turn,
            "winner": state.winner,
            "winning_score": state.winning_score,
            "final_scores": {str(k): v for k, v in state.scores.items()},
            "turns": records,
        }
        if experiment_config:
            game_log["experiment_config"] = experiment_config

        path = os.path.join(run_dir, "game_log.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(game_log, f, indent=2, ensure_ascii=False)

    def _save_csv(self, state: GameState, run_dir: str) -> None:
        if not state.turn_records:
            return

        num_players = state.num_players
        fieldnames = ["turn", "player"] + [f"score_p{i}" for i in range(num_players)]

        path = os.path.join(run_dir, "scores.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rec in state.turn_records:
                row: dict[str, Any] = {
                    "turn": rec.turn,
                    "player": rec.player,
                }
                for i in range(num_players):
                    row[f"score_p{i}"] = rec.scores_after.get(i, 0)
                writer.writerow(row)

    def _save_rules(self, engine: Any, run_dir: str) -> None:
        rules = engine.snapshot()
        path = os.path.join(run_dir, "rules_final.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rules, f, indent=2, ensure_ascii=False)
