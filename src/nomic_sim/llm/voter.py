"""Voting logic for Nomic rule change proposals."""

from __future__ import annotations

import re

from nomic_sim.llm.provider import LLMConfig, call_llm
from nomic_sim.llm.proposer import RuleChangeProposal
from nomic_sim.prompts.templates import (
    VOTE_PROMPT,
    VOTE_SYSTEM_PROMPT,
    format_rules_text,
)

MAX_RETRIES = 3


def _preprocess_llm_output(text: str) -> str:
    """Strip reasoning blocks and markdown bold formatting from LLM output.

    Handles deepseek-r1 style <think>...</think> blocks and **KEYWORD** formatting.
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"\*\*([A-Z][A-Z ]+)\*\*", r"\1", text)
    return text.strip()


def _parse_vote(text: str) -> bool | None:
    """Extract AGREE/DISAGREE from LLM response.

    Returns True for AGREE, False for DISAGREE, None if unparseable.
    """
    text = _preprocess_llm_output(text)
    decision_match = re.search(r"DECISION\s*:\s*(AGREE|DISAGREE)", text, re.IGNORECASE)
    if decision_match:
        return decision_match.group(1).upper() == "AGREE"
    return None


def _parse_vote_reason(text: str) -> str:
    """Extract REASON from LLM vote response.

    Returns the reason text, or empty string if not found.
    """
    text = _preprocess_llm_output(text)
    match = re.search(r"REASON\s*:\s*(.*?)$", text, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


def _fallback_vote(text: str) -> bool:
    """Best-effort vote extraction when structured parsing fails."""
    text = _preprocess_llm_output(text)
    upper = text.upper()
    has_agree = bool(re.search(r"\bAGREE\b", upper))
    has_disagree = bool(re.search(r"\bDISAGREE\b", upper))
    if has_agree and not has_disagree:
        return True
    # Default to DISAGREE on ambiguity — cautious stance
    return False


def build_vote_prompt(
    proposal: RuleChangeProposal,
    current_rules: list[dict],
    voter_index: int,
    proposer_index: int,
) -> str:
    """Build the exact vote prompt used during production self-play."""
    rules_text = format_rules_text(current_rules)
    proposal_text = _summarise_proposal(proposal)
    system_part = VOTE_SYSTEM_PROMPT.format(
        voter_index=voter_index + 1,
        proposer_index=proposer_index + 1,
    )
    return (
        system_part
        + "\n\n"
        + VOTE_PROMPT.format(
            proposer_index=proposer_index + 1,
            proposal_text=proposal_text,
            reason=proposal.reason,
            rules_text=rules_text,
            scores="(scores not provided)",
        )
    )


def generate_vote(
    config: LLMConfig,
    proposal: RuleChangeProposal,
    current_rules: list[dict],
    voter_index: int,
    proposer_index: int,
) -> tuple[bool, str]:
    """Generate a vote on a rule change proposal.

    Args:
        config: LLM configuration for this voter.
        proposal: The proposal being voted on.
        current_rules: Current active rules as list of dicts.
        voter_index: 0-based index of the voting player.
        proposer_index: 0-based index of the proposing player.

    Returns:
        Tuple of (vote_decision, reason_text).
        vote_decision: True if the voter agrees (votes FOR), False if the voter disagrees (votes AGAINST).
        reason_text: The reasoning provided by the voter.
    """
    prompt = build_vote_prompt(
        proposal=proposal,
        current_rules=current_rules,
        voter_index=voter_index,
        proposer_index=proposer_index,
    )

    last_raw = ""
    for attempt in range(MAX_RETRIES):
        if attempt > 0:
            prompt += (
                f"\n\nAttempt {attempt + 1}: Your previous response did not follow the "
                "required format. Use EXACTLY:\n"
                "DECISION: AGREE\nREASON: ...\nor\nDECISION: DISAGREE\nREASON: ..."
            )
        try:
            raw = call_llm(config, prompt)
            last_raw = raw
            result = _parse_vote(raw)
            if result is not None:
                return result, _parse_vote_reason(raw)
        except Exception:
            pass

    # All retries exhausted — use best-effort fallback
    return _fallback_vote(last_raw), _parse_vote_reason(last_raw)


def _summarise_proposal(proposal: RuleChangeProposal) -> str:
    """Create a human-readable summary of a proposal for the vote prompt."""
    ct = proposal.change_type.value
    num = proposal.rule_number
    text = proposal.rule_text

    if ct == "ADD":
        summary = f"PROPOSED RULE {num}: {text}"
    elif ct == "AMEND":
        summary = f"AMEND RULE {num}: {text}"
        if proposal.engine_patch:
            patch_lines = "\n".join(
                f"    {k}: {v}" for k, v in proposal.engine_patch.items()
            )
            summary += f"\nENGINE_PATCH:\n    {num}:\n{patch_lines}"
    elif ct == "REPEAL":
        summary = f"REPEAL RULE {num}"
    elif ct == "TRANSMUTE":
        summary = f"TRANSMUTE RULE {num}: {text}"
    else:
        summary = proposal.raw_response[:300]

    return summary
