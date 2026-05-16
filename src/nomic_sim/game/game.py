"""NomicGame — main game loop orchestrating engine, LLM agents, and voting."""

from __future__ import annotations

from typing import Any

from nomic_sim.engine.rule_engine import RuleEngine
from nomic_sim.engine.rule_validator import RuleValidator
from nomic_sim.game.game_state import GameState, TurnRecord
from nomic_sim.game.reporter import Reporter
from nomic_sim.llm.proposer import ChangeType, generate_proposal
from nomic_sim.llm.provider import LLMConfig
from nomic_sim.llm.voter import generate_vote
from nomic_sim.rules.initial_rules import load_initial_rules

# Next available rule number for ADD proposals (starts at 301 per Rule 108)
_INITIAL_NEXT_RULE_NUMBER = 301


class GameOver(Exception):
    def __init__(self, winner: int, score: int) -> None:
        self.winner = winner
        self.score = score


class NomicGame:
    def __init__(
        self,
        players: list[LLMConfig],
        num_turns: int = 50,
        output_dir: str = "results",
        experiment_config: dict[str, Any] | None = None,
        initial_rule_overrides: dict[int, dict[str, Any]] | None = None,
    ) -> None:
        self.players = players
        self.num_turns = num_turns
        self.engine = RuleEngine(load_initial_rules(initial_rule_overrides))
        self.state = GameState(num_players=len(players))
        self.reporter = Reporter(output_dir)
        self.validator = RuleValidator(self.engine)
        self._next_rule_number = _INITIAL_NEXT_RULE_NUMBER
        self._experiment_config = experiment_config

    def play(self) -> GameState:
        try:
            for turn in range(self.num_turns):
                self.state.turn = turn
                player_idx = turn % len(self.players)
                self.state.current_player = player_idx
                self._play_turn(player_idx)
        except GameOver as e:
            self.state.winner = e.winner
            self.state.winning_score = e.score
        finally:
            self.reporter.save(self.state, self.engine, self._experiment_config)
        return self.state

    def _play_turn(self, player_idx: int) -> None:
        config = self.players[player_idx]

        # Build shared state dict for hook calls
        state_dict: dict[str, Any] = {
            "scores": self.state.scores,
            "turn": self.state.turn,
            "current_player": player_idx,
            "_rule203": self.engine.get_rule(203),
        }

        # --- Phase 1: Proposal ---
        rules_snapshot = self.engine.snapshot()
        scores_list = [self.state.scores.get(i, 0) for i in range(len(self.players))]

        proposal = None
        invalid_reason: str | None = None
        adopted: bool | None = None
        votes: dict[int, bool] = {}
        vote_reasons: dict[int, str] = {}

        try:
            raw_proposal = generate_proposal(
                config=config,
                current_rules=rules_snapshot,
                scores=scores_list,
                turn=self.state.turn,
                next_rule_number=self._next_rule_number,
            )
        except RuntimeError as exc:
            invalid_reason = str(exc)
            raw_proposal = None

        # Rule 108: every proposal gets the next successive integer,
        # whether or not it is valid or adopted
        self._next_rule_number += 1

        if raw_proposal is not None:
            result = self.validator.validate(raw_proposal)
            if not result.valid:
                invalid_reason = result.reason
            else:
                proposal = raw_proposal

                # --- Phase 2: Voting ---
                for voter_idx, voter_config in enumerate(self.players):
                    vote, reason = generate_vote(
                        config=voter_config,
                        proposal=proposal,
                        current_rules=rules_snapshot,
                        voter_index=voter_idx,
                        proposer_index=player_idx,
                    )
                    votes[voter_idx] = vote
                    vote_reasons[voter_idx] = reason

                voting_rule = self.engine.get_voting_rule()
                votes_for = sum(1 for v in votes.values() if v)

                # Rule 109: transmuting immutable→mutable requires unanimity
                # mutable→immutable uses normal voting threshold (Rule 203)
                # Fallback to unanimity if Rule 203 has been repealed
                is_immutable_to_mutable = (
                    proposal.change_type == ChangeType.TRANSMUTE
                    and self.engine.get_rule(proposal.rule_number) is not None
                    and self.engine.get_rule(proposal.rule_number).immutable
                )
                if is_immutable_to_mutable or voting_rule is None:
                    adopted = votes_for == len(self.players)
                else:
                    adopted = voting_rule.voting_threshold(votes_for, len(self.players))

                # --- Phase 3: Apply if adopted (Rule 205: immediate effect) ---
                if adopted:
                    self.engine.apply_proposal(proposal)

                # --- Phase 4: Post-vote hooks (Rule 204 dissent, Rule 206 penalty) ---
                # Refresh _rule203 reference in case proposal changed it
                state_dict["_rule203"] = self.engine.get_rule(203)
                self.engine.trigger(
                    "on_proposal_voted",
                    state_dict,
                    proposal,
                    votes,
                    adopted,
                    player_idx,
                )
                self.state.scores.update(state_dict["scores"])

        # --- Phase 5: Dice roll (Rule 202: on_turn_start) ---
        self.engine.trigger("on_turn_start", state_dict, player_idx)
        self.state.scores.update(state_dict.get("scores", {}))
        self.state.last_roll = state_dict.get("last_roll")

        # --- Phase 6: Victory check (Rule 208: on_game_end_check) ---
        self.engine.trigger("on_game_end_check", state_dict)
        if "winner" in state_dict:
            self._record_turn(
                player_idx,
                proposal,
                adopted,
                votes,
                vote_reasons,
                state_dict,
                invalid_reason,
            )
            raise GameOver(state_dict["winner"], state_dict["winning_score"])

        # --- Phase 6.5: Rule 203 auto-relax after 2nd circuit ---
        voting_rule = self.engine.get_voting_rule()
        if voting_rule is not None and hasattr(voting_rule, "auto_relax"):
            voting_rule.auto_relax(self.state.turn, len(self.players))

        # --- Phase 7: Turn end ---
        self.engine.trigger("on_turn_end", state_dict, player_idx)

        self._record_turn(
            player_idx,
            proposal,
            adopted,
            votes,
            vote_reasons,
            state_dict,
            invalid_reason,
        )

    def _record_turn(
        self,
        player_idx: int,
        proposal: Any,
        adopted: bool | None,
        votes: dict[int, bool],
        vote_reasons: dict[int, str],
        state_dict: dict[str, Any],
        invalid_reason: str | None = None,
    ) -> None:
        record = TurnRecord(
            turn=self.state.turn,
            player=player_idx,
            proposal_raw=proposal.raw_response if proposal else None,
            change_type=proposal.change_type.value if proposal else None,
            rule_number=proposal.rule_number if proposal else None,
            engine_patch=proposal.engine_patch if proposal else None,
            adopted=adopted,
            votes=votes if votes else None,
            roll=self.state.last_roll,
            scores_after=dict(self.state.scores),
            winner=state_dict.get("winner"),
            invalid_reason=invalid_reason,
            vote_reasons=vote_reasons if vote_reasons else None,
        )
        self.state.turn_records.append(record)
