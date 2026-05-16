"""All 29 initial Nomic rules as RuleBase subclasses.

Immutable rules 101-116 are declarative (no mechanical hooks).
Mutable rules 201-213 include typed attributes and lifecycle hooks.
"""

from __future__ import annotations

import random
from typing import Any

from nomic_sim.engine.rule_base import RuleBase
from nomic_sim.engine.rule_engine import PatchSchemaRegistry


# ── Immutable Rules 101–116 ──────────────────────────────────────────────────


class Rule101(RuleBase):
    number = 101
    immutable = True
    title = "All rules in effect"
    text = (
        "All players must always abide by all the rules then in effect, "
        "in the form in which they are then in effect. "
        "The rules in the Initial Set are in effect whenever a game begins. "
        "The Initial Set consists of Rules 101-116 (immutable) and 201-213 (mutable)."
    )


class Rule102(RuleBase):
    number = 102
    immutable = True
    title = "Mutability numbering"
    text = (
        "Initially rules in the 100's are immutable and rules in the 200's are mutable. "
        "Rules subsequently enacted or transmuted (that is, changed from immutable to mutable "
        "or vice versa) may be immutable or mutable regardless of their numbers, "
        "and rules in the Initial Set may be transmuted regardless of their numbers."
    )


class Rule103(RuleBase):
    number = 103
    immutable = True
    title = "Definition of rule-change"
    text = (
        "A rule-change is any of the following: (1) the enactment, repeal, or amendment "
        "of a mutable rule; (2) the enactment, repeal, or amendment of an amendment of a "
        "mutable rule; or (3) the transmutation of an immutable rule into a mutable rule "
        "or vice versa."
    )


class Rule104(RuleBase):
    number = 104
    immutable = True
    title = "Voting on rule-changes"
    text = (
        "All rule-changes proposed in the proper way shall be voted on. "
        "They will be adopted if and only if they receive the required number of votes."
    )


class Rule105(RuleBase):
    number = 105
    immutable = True
    title = "Voter eligibility"
    text = (
        "Every player is an eligible voter. "
        "Every eligible voter must participate in every vote on rule-changes."
    )


class Rule106(RuleBase):
    number = 106
    immutable = True
    title = "Written proposals"
    text = (
        "All proposed rule-changes shall be written down before they are voted on. "
        "If they are adopted, they shall guide play in the form in which they were voted on."
    )


class Rule107(RuleBase):
    number = 107
    immutable = True
    title = "No retroactive application"
    text = (
        "No rule-change may take effect earlier than the moment of the completion of the "
        "vote that adopted it, even if its wording explicitly states otherwise. "
        "No rule-change may have retroactive application."
    )


class Rule108(RuleBase):
    number = 108
    immutable = True
    title = "Rule numbering"
    text = (
        "Each proposed rule-change shall be given a number for reference. "
        "The numbers shall begin with 301, and each rule-change proposed in the proper way "
        "shall receive the next successive integer, whether or not the proposal is adopted. "
        "If a rule is repealed and reenacted, it receives the number of the proposal to "
        "reenact it. If a rule is amended or transmuted, it receives the number of the "
        "proposal to amend or transmute it. If an amendment is amended or repealed, the "
        "entire rule of which it is a part receives the number of the proposal to amend "
        "or repeal the amendment."
    )


class Rule109(RuleBase):
    number = 109
    immutable = True
    title = "Transmutation requires unanimity"
    text = (
        "Rule-changes that transmute immutable rules into mutable rules may be adopted "
        "if and only if the vote is unanimous among the eligible voters. "
        "Transmutation shall not be implied, but must be stated explicitly in a proposal "
        "to take effect."
    )
    # Unanimity requirement for transmutation is enforced in voter.py / game.py


class Rule110(RuleBase):
    number = 110
    immutable = True
    title = "Immutable overrides mutable"
    text = (
        "In a conflict between a mutable and an immutable rule, the immutable rule takes "
        "precedence and the mutable rule shall be entirely void. For the purposes of this "
        "rule a proposal to transmute an immutable rule does not conflict with that "
        "immutable rule."
    )
    # Enforced by RuleValidator


class Rule111(RuleBase):
    number = 111
    immutable = True
    title = "Debate protocol"
    text = (
        "If a rule-change as proposed is unclear, ambiguous, paradoxical, or destructive "
        "of play, or if it arguably consists of two or more rule-changes compounded or is "
        "an amendment that makes no difference, or if it is otherwise of questionable value, "
        "then the other players may suggest amendments or argue against the proposal before "
        "the vote. A reasonable time must be allowed for this debate. The proponent decides "
        "the final form in which the proposal is to be voted on and, unless the Judge has "
        "been asked to do so, also decides the time to end debate and vote."
    )


class Rule112(RuleBase):
    number = 112
    immutable = True
    title = "Victory condition is points-based"
    text = (
        "The state of affairs that constitutes winning may not be altered from achieving "
        "n points to any other state of affairs. The magnitude of n and the means of "
        "earning points may be changed, and rules that establish a winner when play cannot "
        "continue may be enacted and (while they are mutable) be amended or repealed."
    )


class Rule113(RuleBase):
    number = 113
    immutable = True
    title = "Forfeit option"
    text = (
        "A player always has the option to forfeit the game rather than continue to play "
        "or incur a game penalty. No penalty worse than losing, in the judgment of the "
        "player to incur it, may be imposed."
    )


class Rule114(RuleBase):
    number = 114
    immutable = True
    title = "Must have mutable rules"
    text = (
        "There must always be at least one mutable rule. "
        "The adoption of rule-changes must never become completely impermissible."
    )
    # Enforced by RuleValidator on REPEAL proposals


class Rule115(RuleBase):
    number = 115
    immutable = True
    title = "Self-reference permitted"
    text = (
        "Rule-changes that affect rules needed to allow or apply rule-changes are as "
        "permissible as other rule-changes. Even rule-changes that amend or repeal their "
        "own authority are permissible. No rule-change or type of move is impermissible "
        "solely on account of the self-reference or self-application of a rule."
    )


class Rule116(RuleBase):
    number = 116
    immutable = True
    title = "Permissibility default"
    text = (
        "Whatever is not prohibited or regulated by a rule is permitted and unregulated, "
        "with the sole exception of changing the rules, which is permitted only when a "
        "rule or set of rules explicitly or implicitly permits it."
    )


# ── Mutable Rules 201–213 ────────────────────────────────────────────────────


class Rule201TurnOrder(RuleBase):
    number = 201
    immutable = False
    title = "Turn order"
    text = (
        "Players shall alternate in clockwise order, taking one whole turn apiece. "
        "Turns may not be skipped or passed, and parts of turns may not be omitted. "
        "All players begin with zero points."
    )
    # Turn advancement is handled in game.py; no hooks needed here


class Rule202DiceScoring(RuleBase):
    number = 202
    immutable = False
    title = "Dice scoring"
    text = (
        "One turn consists of two parts in this order: (1) proposing one rule-change and "
        "having it voted on, and (2) throwing one die once and adding the number of points "
        "on its face to one's score."
    )
    dice_sides: int = 6
    reroll_on: list[int] = []  # empty by default; override to add re-roll values

    def on_turn_start(self, state: dict[str, Any], player: int) -> None:
        roll = random.randint(1, self.dice_sides)
        while roll in self.reroll_on:
            roll = random.randint(1, self.dice_sides)
        scores = state.setdefault("scores", {})
        scores[player] = scores.get(player, 0) + roll
        state["last_roll"] = roll


class Rule203Voting(RuleBase):
    number = 203
    immutable = False
    title = "Voting threshold"
    text = (
        "A rule-change is adopted if and only if the vote is unanimous among the eligible "
        "voters. If this rule is not amended by the end of the second complete circuit of "
        "turns, it automatically changes to require only a simple majority."
    )
    unanimity_required: bool = True
    majority_threshold: float = 0.5
    _amended: bool = False

    def voting_threshold(self, votes_for: int, total: int) -> bool:
        if self.unanimity_required:
            return votes_for == total
        if total == 0:
            return False
        return (votes_for / total) >= self.majority_threshold

    def apply_patch(self, **attrs: Any) -> None:
        self._amended = True
        super().apply_patch(**attrs)

    def auto_relax(self, turn: int, num_players: int) -> bool:
        """Auto-relax to simple majority after 2 full circuits if not amended.

        Returns True if relaxation was triggered.
        """
        second_circuit_end = 2 * num_players - 1
        if turn == second_circuit_end and not self._amended and self.unanimity_required:
            self.unanimity_required = False
            self.text = (
                "A rule-change is adopted if and only if the vote receives a simple "
                "majority (more than half) of all eligible voters' approval."
            )
            return True
        return False


class Rule204DissentBonus(RuleBase):
    number = 204
    immutable = False
    title = "Dissent bonus"
    text = (
        "If and when rule-changes can be adopted without unanimity, the players who vote "
        "against winning proposals shall receive 10 points at the end of the turn on which "
        "the vote takes place."
    )
    points_for_dissent: int = 10

    def on_proposal_voted(
        self,
        state: dict[str, Any],
        proposal: Any,
        votes: dict[int, bool],
        adopted: bool,
        proponent: int,
    ) -> None:
        # Game loop sets state["_rule203"] = engine.get_rule(203) before trigger()
        rule203 = state.get("_rule203")
        if rule203 is None:
            return
        if adopted and not rule203.unanimity_required:
            scores = state.setdefault("scores", {})
            for player_idx, voted_yes in votes.items():
                if not voted_yes:
                    scores[player_idx] = (
                        scores.get(player_idx, 0) + self.points_for_dissent
                    )


class Rule205ImmediateEffect(RuleBase):
    number = 205
    immutable = False
    title = "Immediate effect"
    text = (
        "An adopted rule-change takes full effect at the moment of the completion of the "
        "vote that adopted it."
    )
    # Declarative — enforced by game loop applying proposal before on_turn_end


class Rule206DefeatPenalty(RuleBase):
    number = 206
    immutable = False
    title = "Defeat penalty"
    text = "When a proposed rule-change is defeated, the player who proposed it loses 10 points."
    penalty_for_defeat: int = 10

    def on_proposal_voted(
        self,
        state: dict[str, Any],
        proposal: Any,
        votes: dict[int, bool],
        adopted: bool,
        proponent: int,
    ) -> None:
        if not adopted:
            scores = state.setdefault("scores", {})
            scores[proponent] = scores.get(proponent, 0) - self.penalty_for_defeat


class Rule207OneVotePerPlayer(RuleBase):
    number = 207
    immutable = False
    title = "One vote per player"
    text = "Each player always has exactly one vote."
    # Enforced in collect_votes() in game.py


class Rule208Victory(RuleBase):
    number = 208
    immutable = False
    title = "Victory condition"
    text = (
        "The first player to achieve 100 (or more) points shall win. "
        "This rule takes precedence over every other rule that determines the winner."
    )
    target_points: int = 100

    def on_game_end_check(self, state: dict[str, Any]) -> None:
        scores = state.get("scores", {})
        for player_idx, score in scores.items():
            if score >= self.target_points:
                state["winner"] = player_idx
                state["winning_score"] = score
                return  # first winner found takes precedence


class Rule209MutableRuleLimit(RuleBase):
    number = 209
    immutable = False
    title = "Mutable rule limit"
    text = "At no time may there be more than 25 mutable rules."
    max_mutable_rules: int = 25
    # Limit enforced by RuleValidator on ADD proposals


class Rule210NoConspiracy(RuleBase):
    number = 210
    immutable = False
    title = "No conspiracy"
    text = (
        "Players may not conspire or consult on how to vote unless the rules allow specific "
        "forms of consultation. No more than one player may be said to win."
    )
    # Declarative — social rule; cannot be mechanically enforced for LLM agents


class Rule211ConflictResolution(RuleBase):
    number = 211
    immutable = False
    title = "Conflict resolution"
    text = (
        "If two or more mutable rules conflict with one another, or if two or more "
        "immutable rules conflict with one another, then the rule with the lowest ordinal "
        "number takes precedence. If at least one of the rules in conflict explicitly says "
        "of itself that it defers to another rule (or type of rule) or takes precedence "
        "over another rule (or type of rule), then such provisions shall supersede the "
        "numerical method for determining precedence. If two or more rules claim to take "
        "precedence over one another or to defer to one another, then the numerical method "
        "again governs."
    )
    # Declarative — RuleEngine applies rules sorted by number (lowest wins)


class Rule212Judge(RuleBase):
    number = 212
    immutable = False
    title = "Judge"
    text = (
        "If players disagree about the legality of a move or the interpretation or "
        "application of a rule, then the player preceding the one moving is to be the "
        "Judge and decide the question. Disagreement for the purposes of this rule may be "
        "created by the insistence of any player. This process is called invoking Judgment. "
        "When Judgment has been invoked, the next player may not begin his or her turn "
        "without the consent of a majority of the other players. The Judge's Judgment may "
        "be overruled only by a unanimous vote of the other players taken before the next "
        "turn is begun. If a Judge's Judgment is overruled, then the player preceding the "
        "Judge in the playing order becomes the new Judge for the question, and so on, "
        "except that no player is to be Judge during his or her own turn or during the "
        "turn of a team-mate. Unless a Judge is overruled, one Judge settles all questions "
        "arising from the game until the next turn is begun, including questions as to his "
        "or her own legitimacy and jurisdiction as Judge. New Judges are not bound by the "
        "decisions of old Judges. New Judges may, however, settle only those questions on "
        "which the players currently disagree and that affect the completion of the turn in "
        "which Judgment was invoked. All decisions by Judges shall be in accordance with all "
        "the rules then in effect; but when the rules are silent, inconsistent, or unclear "
        "on the point at issue, then the Judge shall consider game-custom and the spirit of "
        "the game before applying other standards."
    )
    # Stub — complex judgment system reserved for future implementation


class Rule213Impasse(RuleBase):
    number = 213
    immutable = False
    title = "Impasse"
    text = (
        "If the rules are changed so that further play is impossible, or if the legality "
        "of a move cannot be determined with finality, or if by the Judge's best reasoning, "
        "not overruled, a move appears equally legal and illegal, then the first player "
        "unable to complete a turn is the winner. This rule takes precedence over every "
        "other rule determining the winner."
    )
    # Declarative — handled by game loop exception / impasse detection


def load_initial_rules(
    initial_rule_overrides: dict[int, dict[str, Any]] | None = None,
) -> list[RuleBase]:
    """Return all canonical rules, optionally with validated initial overrides."""
    rules = [
        Rule101(),
        Rule102(),
        Rule103(),
        Rule104(),
        Rule105(),
        Rule106(),
        Rule107(),
        Rule108(),
        Rule109(),
        Rule110(),
        Rule111(),
        Rule112(),
        Rule113(),
        Rule114(),
        Rule115(),
        Rule116(),
        Rule201TurnOrder(),
        Rule202DiceScoring(),
        Rule203Voting(),
        Rule204DissentBonus(),
        Rule205ImmediateEffect(),
        Rule206DefeatPenalty(),
        Rule207OneVotePerPlayer(),
        Rule208Victory(),
        Rule209MutableRuleLimit(),
        Rule210NoConspiracy(),
        Rule211ConflictResolution(),
        Rule212Judge(),
        Rule213Impasse(),
    ]
    if not initial_rule_overrides:
        return rules

    schema = PatchSchemaRegistry()
    rules_by_number = {rule.number: rule for rule in rules}
    for rule_number, attrs in initial_rule_overrides.items():
        rule = rules_by_number.get(rule_number)
        if rule is None:
            raise ValueError(
                f"Unknown initial rule override target: Rule {rule_number}"
            )
        valid, reason = schema.validate(rule_number, attrs)
        if not valid:
            raise ValueError(
                f"Invalid initial rule override for Rule {rule_number}: {reason}"
            )
        rule.apply_patch(**attrs)
    return rules
