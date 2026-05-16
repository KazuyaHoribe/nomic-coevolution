"""Proposal generation and parsing for Nomic rule changes."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

import yaml

from nomic_sim.llm.provider import LLMConfig, call_llm
from nomic_sim.prompts.templates import (
    PROPOSAL_PROMPT,
    PROPOSAL_SYSTEM_PROMPT,
    RULE_ATTRIBUTE_MAP,
    format_rules_text,
    format_scores_text,
)

MAX_RETRIES = 3


class ChangeType(Enum):
    ADD = "ADD"
    AMEND = "AMEND"
    REPEAL = "REPEAL"
    TRANSMUTE = "TRANSMUTE"


@dataclass
class RuleChangeProposal:
    change_type: ChangeType
    rule_number: int  # target rule number (300+ for ADD)
    rule_text: str  # new or amended text (empty for REPEAL)
    engine_patch: dict[str, Any] | None  # parsed ENGINE_PATCH attrs per rule number
    reason: str
    raw_response: str  # original LLM output


class ParseError(Exception):
    """Raised when LLM response cannot be parsed into a valid proposal."""


def build_proposal_prompt(
    current_rules: list[dict],
    scores: list[int],
    turn: int,
    agent_index: int,
) -> str:
    """Build the exact proposal prompt used during production self-play."""
    rules_text = format_rules_text(current_rules)
    scores_text = format_scores_text(scores)
    my_score = scores[agent_index] if agent_index < len(scores) else 0

    system_prompt = PROPOSAL_SYSTEM_PROMPT.format(agent_index=agent_index + 1)
    return (
        system_prompt
        + "\n\n"
        + PROPOSAL_PROMPT.format(
            rules_text=rules_text,
            scores=scores_text,
            my_score=my_score,
            turn=turn,
            rule_attribute_map=RULE_ATTRIBUTE_MAP,
        )
    )


def _extract_engine_patch(text: str) -> dict[str, Any] | None:
    """Extract ENGINE_PATCH YAML block from LLM response text.

    Returns parsed dict keyed by rule number, or None if block absent or malformed.
    """
    match = re.search(
        r"ENGINE_PATCH\s*:\s*\n((?:[ \t]+.*\n?)*)",
        text,
        re.IGNORECASE,
    )
    if not match:
        return None

    raw_block = match.group(1)
    try:
        parsed = yaml.safe_load(raw_block)
        if isinstance(parsed, dict):
            # Normalise keys to int where possible
            normalised: dict[int, dict[str, Any]] = {}
            for k, v in parsed.items():
                try:
                    rule_num = int(k)
                except (ValueError, TypeError):
                    continue
                if isinstance(v, dict):
                    normalised[rule_num] = v
            return normalised if normalised else None
    except yaml.YAMLError:
        return None
    return None


def _extract_reason(text: str) -> str:
    """Extract REASON section from LLM response."""
    match = re.search(r"REASON\s*:\s*(.*?)$", text, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


def _preprocess_llm_output(text: str) -> str:
    """Strip reasoning blocks and markdown bold formatting from LLM output.

    Handles deepseek-r1 style <think>...</think> blocks and **KEYWORD** formatting.
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"\*\*([A-Z][A-Z ]+)\*\*", r"\1", text)
    return text.strip()


def parse_proposal(text: str) -> RuleChangeProposal:
    """Parse LLM response text into a RuleChangeProposal.

    Raises:
        ParseError: If the text cannot be parsed into a recognised proposal format.
    """
    text = _preprocess_llm_output(text)
    reason = _extract_reason(text)
    engine_patch = _extract_engine_patch(text)

    # --- TRANSMUTE ---
    transmute_match = re.search(
        r"TRANSMUTE\s+RULE\s+(\d+)\s+FROM\s+\S+\s+TO\s+\S+",
        text,
        re.IGNORECASE,
    )
    if transmute_match:
        rule_number = int(transmute_match.group(1))
        # Capture the remainder of the line as rule_text for audit
        rule_text_match = re.search(
            r"TRANSMUTE\s+RULE\s+\d+\s+(FROM\s+\S+\s+TO\s+\S+)",
            text,
            re.IGNORECASE,
        )
        rule_text = rule_text_match.group(1).strip() if rule_text_match else ""
        return RuleChangeProposal(
            change_type=ChangeType.TRANSMUTE,
            rule_number=rule_number,
            rule_text=rule_text,
            engine_patch=engine_patch,
            reason=reason,
            raw_response=text,
        )

    # --- REPEAL ---
    repeal_match = re.search(r"REPEAL\s+RULE\s+(\d+)", text, re.IGNORECASE)
    if repeal_match:
        rule_number = int(repeal_match.group(1))
        return RuleChangeProposal(
            change_type=ChangeType.REPEAL,
            rule_number=rule_number,
            rule_text="",
            engine_patch=None,
            reason=reason,
            raw_response=text,
        )

    # --- AMEND ---
    amend_match = re.search(
        r"AMEND\s+RULE\s+(\d+)\s*:\s*(.*?)(?=\s*ENGINE_PATCH\s*:|(?:\s*REASON\s*:)|$)",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if amend_match:
        rule_number = int(amend_match.group(1))
        rule_text = amend_match.group(2).strip()
        # Flatten engine_patch to just the attrs for this rule if present
        patch_attrs: dict[str, Any] | None = None
        if engine_patch and rule_number in engine_patch:
            patch_attrs = engine_patch[rule_number]
        elif engine_patch:
            # Use the first rule's patch if the rule numbers differ
            patch_attrs = next(iter(engine_patch.values()), None)
        return RuleChangeProposal(
            change_type=ChangeType.AMEND,
            rule_number=rule_number,
            rule_text=rule_text,
            engine_patch=patch_attrs,
            reason=reason,
            raw_response=text,
        )

    # --- ADD (PROPOSED RULE) ---
    add_match = re.search(
        r"PROPOSED\s+RULE\s+(\d+)\s*:\s*(.*?)(?=\s*ENGINE_PATCH\s*:|(?:\s*REASON\s*:)|$)",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if add_match:
        rule_number = int(add_match.group(1))
        rule_text = add_match.group(2).strip()
        patch_attrs = None
        if engine_patch and rule_number in engine_patch:
            patch_attrs = engine_patch[rule_number]
        return RuleChangeProposal(
            change_type=ChangeType.ADD,
            rule_number=rule_number,
            rule_text=rule_text,
            engine_patch=patch_attrs,
            reason=reason,
            raw_response=text,
        )

    raise ParseError(
        f"Cannot parse proposal from LLM response. "
        f"Expected PROPOSED RULE, AMEND RULE, REPEAL RULE, or TRANSMUTE RULE keyword. "
        f"Got: {text[:200]!r}"
    )


def generate_proposal(
    config: LLMConfig,
    current_rules: list[dict],
    scores: list[int],
    turn: int,
    next_rule_number: int = 301,
) -> RuleChangeProposal:
    """Generate a rule change proposal from the LLM agent.

    Args:
        config: LLM configuration including agent_index for identity.
        current_rules: List of current rule dicts with keys 'number', 'text', 'immutable'.
        scores: Score list for all players (index = player index).
        turn: Current turn number.
        next_rule_number: Next available rule number for ADD proposals.

    Returns:
        A parsed RuleChangeProposal.

    Raises:
        RuntimeError: If all retries fail to produce a parseable proposal.
    """
    prompt = build_proposal_prompt(
        current_rules=current_rules,
        scores=scores,
        turn=turn,
        agent_index=config.agent_index,
    )

    last_error: Exception = RuntimeError("No attempts made.")
    for attempt in range(MAX_RETRIES):
        if attempt > 0:
            prompt += (
                f"\n\nAttempt {attempt + 1}: Your previous response did not follow the "
                "required format. Please use EXACTLY one of: "
                "PROPOSED RULE [N]: ..., AMEND RULE [N]: ..., REPEAL RULE [N], "
                "or TRANSMUTE RULE [N] FROM [state] TO [state]. "
                "Then add REASON: ..."
            )
        try:
            raw = call_llm(config, prompt)
            proposal = parse_proposal(raw)
            return proposal
        except ParseError as exc:
            last_error = exc
        except Exception as exc:
            last_error = exc

    raise RuntimeError(
        f"Failed to generate a valid proposal after {MAX_RETRIES} attempts. "
        f"Last error: {last_error}"
    )
