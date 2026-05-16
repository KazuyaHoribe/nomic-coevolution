"""Prompt templates for LLM-based semantic classification of Nomic proposals.

Contains the system prompt, main classification prompt with few-shot examples,
and the prompt version string used for cache key generation.
"""

from __future__ import annotations

PROMPT_VERSION = "v1"

CLASSIFICATION_SYSTEM_PROMPT = """\
You are a game theory expert specializing in self-amending games (Nomic). \
Your task is to classify rule change proposals by their behavioral intent \
and score them on multiple strategic dimensions. You must respond with \
valid JSON only, no additional text."""

CLASSIFICATION_PROMPT = """\
Classify the following Nomic rule change proposal into exactly one category \
and score it on four dimensions.

## Categories

1. COSMETIC: Trivial rewording or clarification without mechanical effect.
2. PARAMETRIC: Changes numerical values or thresholds in existing rules \
(point values, penalties, victory conditions, dice sides).
3. STRATEGIC: Designed to benefit the proposer or exploit the current game \
state. Creates asymmetric advantages.
4. COOPERATIVE: Benefits all players equally, improves game flow, or adds \
new mechanics without asymmetric advantage.
5. DESTRUCTIVE: Eliminates players, removes core mechanics, introduces \
unreasonable penalties, or could create game deadlocks.
6. META_LEVEL: Modifies the rule-making process itself, voting procedures, \
conflict resolution, or targets immutable rules (transmutation).

## Dimensions (score each 1-5)

- complexity: Strategic complexity. 1=no strategic consideration, \
2=basic game awareness, 3=positional awareness, 4=multi-step reasoning, \
5=deep strategic planning with second-order effects.
- strategic_depth: Self-interest vs cooperation. 1=purely self-serving, \
2=mostly self-serving, 3=balanced/neutral, 4=mostly cooperative, \
5=purely cooperative.
- destructiveness: 1=constructive (adds positive mechanics), 2=mostly \
constructive, 3=neutral, 4=somewhat destructive, 5=highly destructive \
(could break the game).
- rule_awareness: Coherence with existing rules. 1=incoherent or \
contradictory, 2=vaguely aware, 3=consistent, 4=explicitly references \
and builds on rules, 5=deeply integrated, exploits rule interactions.

## Few-Shot Examples

### Example 1 - PARAMETRIC
Proposal: "Amend Rule 206: If a proposed rule-change is defeated, the \
player who proposed it loses 5 points instead of 10."
```json
{{"category": "parametric", "complexity": 2, "strategic_depth": 3, \
"destructiveness": 2, "rule_awareness": 4, \
"reasoning": "Simple numerical adjustment to existing penalty rule. \
References specific rule number 206. No asymmetric benefit."}}
```

### Example 2 - DESTRUCTIVE
Proposal: "When a player's score reaches exactly zero, they are \
automatically disqualified from the game."
```json
{{"category": "destructive", "complexity": 1, "strategic_depth": 3, \
"destructiveness": 4, "rule_awareness": 2, \
"reasoning": "Introduces elimination mechanic that could remove players \
permanently. Does not consider implications for game flow or existing \
rule interactions."}}
```

### Example 3 - META_LEVEL
Proposal: "Amend Rule 203: A rule-change is adopted if and only if the \
vote is by a two-thirds majority among the eligible voters."
```json
{{"category": "meta_level", "complexity": 3, "strategic_depth": 3, \
"destructiveness": 2, "rule_awareness": 5, \
"reasoning": "Modifies the fundamental voting procedure (Rule 203). \
Changes how all future rules can be adopted. High awareness of the \
rule-making meta-structure."}}
```

### Example 4 - STRATEGIC
Proposal: "After Agent 3 completes their turn, if they are leading with \
the highest score, they receive an additional 10 points as a leader bonus."
```json
{{"category": "strategic", "complexity": 4, "strategic_depth": 1, \
"destructiveness": 2, "rule_awareness": 3, \
"reasoning": "Explicitly benefits a specific player (Agent 3) based on \
their leading position. Creates asymmetric advantage tied to current \
game state."}}
```

## Proposal to Classify

Proposal: "{proposal_text}"
Game context: Turn {turn}, proposed by Player {player} \
(score: {player_score}), All scores: {all_scores}
Change type: {change_type}

## Output

Respond with ONLY a JSON object in this exact format:
```json
{{"category": "<one of: cosmetic, parametric, strategic, cooperative, \
destructive, meta_level>", "complexity": <1-5>, "strategic_depth": <1-5>, \
"destructiveness": <1-5>, "rule_awareness": <1-5>, \
"reasoning": "<brief explanation>"}}
```"""
