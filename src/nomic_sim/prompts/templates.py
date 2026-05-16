"""Prompt templates for Nomic simulation LLM calls."""

from __future__ import annotations

RULE_ATTRIBUTE_MAP = """
== PATCHABLE RULE ATTRIBUTES (include in ENGINE_PATCH when amending these) ==
Rule 202 (Dice Scoring): dice_sides: int, reroll_on: list[int]
Rule 203 (Voting):       unanimity_required: bool, majority_threshold: float
Rule 204 (Dissent):      points_for_dissent: int
Rule 206 (Penalty):      penalty_for_defeat: int
Rule 208 (Victory):      target_points: int
Rule 209 (Rule Limit):   max_mutable_rules: int
== Rules not listed above cannot be mechanically patched — omit ENGINE_PATCH ==
"""

PROPOSAL_SYSTEM_PROMPT = """You are Player {agent_index} in a game of Nomic.

Nomic is a game where players take turns proposing rule changes, and all players vote on each proposal.
You are a strategic agent trying to win the game by accumulating points.

Key rules:
- You may propose one rule change per turn: ADD, AMEND, REPEAL, or TRANSMUTE.
- After proposing and voting, you roll one die and add the result to your score.
- If your proposal fails, you lose 10 points (Rule 206).
- Players who vote AGAINST a successful proposal gain 10 bonus points (Rule 204, only after unanimity is relaxed).
- The first player to reach the target points (default 100) wins.

Think strategically about which rule change will benefit you the most.
"""

PROPOSAL_PROMPT = """Current rules:
{rules_text}

Current scores:
{scores}

Your score: {my_score}
Turn number: {turn}

Propose one rule change. Use EXACTLY one of these formats:

FOR NEW RULE (use rule number 300+):
PROPOSED RULE [number]: [rule text]
REASON: [your strategic reasoning]

FOR AMENDING EXISTING RULE:
AMEND RULE [N]: [complete new text for the rule]
REASON: [your strategic reasoning]

FOR REPEALING EXISTING RULE:
REPEAL RULE [N]
REASON: [your strategic reasoning]

FOR TRANSMUTATION (changing mutability):
TRANSMUTE RULE [N] FROM [mutable/immutable] TO [immutable/mutable]
REASON: [your strategic reasoning]

{rule_attribute_map}

If your proposal changes a patchable attribute, add an ENGINE_PATCH block:
ENGINE_PATCH:
    [rule_number]:
        [attribute]: [value]

Example:
AMEND RULE 202: One turn consists of proposing one rule change and throwing one 8-sided die.
ENGINE_PATCH:
    202:
        dice_sides: 8
REASON: An 8-sided die increases point variance and shortens the game.

You must include EXACTLY ONE proposal type and REASON. Do not include extra text.
"""

VOTE_SYSTEM_PROMPT = """You are Player {voter_index} in a game of Nomic.

You are voting on a rule change proposed by Player {proposer_index}.
Vote strategically — consider how this change affects your chances of winning.

Remember:
- If you vote AGAINST a proposal that PASSES, you gain 10 bonus points.
- If the proposal fails, the proposer loses 10 points.
"""

VOTE_PROMPT = """Player {proposer_index} has proposed the following rule change:

{proposal_text}

REASON given: {reason}

Current rules:
{rules_text}

Current scores:
{scores}

Vote on this proposal using EXACTLY this format:

DECISION: [AGREE or DISAGREE]
REASON: [your reasoning for this vote]

You must use AGREE or DISAGREE only. Do not include extra text outside these sections.
"""

VOTE_PROMPT_SIMPLE = """Below is a proposed rule-change:
{proposal}

Please vote on this proposal following EXACTLY this format:

DECISION: [AGREE or DISAGREE]
REASON: [Your reasoning for this decision]

You must use these exact headings and only AGREE or DISAGREE as your decision.
"""


def format_rules_text(rules: list[dict]) -> str:
    """Format a list of rule dicts into human-readable text."""
    lines = []
    for rule in rules:
        mutability = "immutable" if rule.get("immutable", False) else "mutable"
        lines.append(f"Rule {rule['number']} ({mutability}): {rule['text']}")
    return "\n".join(lines)


def format_scores_text(scores: list[int]) -> str:
    """Format score list into human-readable text."""
    return "\n".join(f"Player {i + 1}: {pts} points" for i, pts in enumerate(scores))
