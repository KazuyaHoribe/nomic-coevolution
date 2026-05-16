"""Parser for old-format turn_log.json files.

Old format is a JSON array of turn records with fields:
  turn, active_agent, proposal, proposal_reasoning, vote_result,
  vote_details, num_rules, num_mutable_rules, rules_snapshot,
  rule_change_success, modified_rule, scores_after_turn,
  rule_dynamics, theme_analysis
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from analysis.data_loading.unified import ProposalRecord, SimulationData


def _preprocess_text(text: str) -> str:
    """Strip reasoning blocks and bold formatting (same as proposer.py)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"\*\*([A-Z][A-Z ]+)\*\*", r"\1", text)
    return text.strip()


def _infer_change_type(proposal_text: str) -> str | None:
    """Infer change_type from proposal text using regex (mirrors proposer.py)."""
    text = _preprocess_text(proposal_text)

    if re.search(
        r"TRANSMUTE\s+RULE\s+\d+\s+FROM\s+\S+\s+TO\s+\S+", text, re.IGNORECASE
    ):
        return "TRANSMUTE"

    if re.search(r"REPEAL\s+RULE\s+\d+", text, re.IGNORECASE):
        return "REPEAL"

    if re.search(
        r"AMEND\s+RULE\s+\d+",
        text,
        re.IGNORECASE,
    ):
        return "AMEND"

    if re.search(
        r"PROPOSED\s+RULE\s+\d+",
        text,
        re.IGNORECASE,
    ):
        return "ADD"

    # Fallback: check for common partial patterns
    upper = text.upper()
    if "TRANSMUTE" in upper:
        return "TRANSMUTE"
    if "REPEAL" in upper:
        return "REPEAL"
    if "AMEND" in upper:
        return "AMEND"

    # Default: if modified_rule >= 300, likely ADD; otherwise unknown
    return None


def _infer_rule_number(proposal_text: str) -> int | None:
    """Infer target rule number from proposal text."""
    text = _preprocess_text(proposal_text)

    # TRANSMUTE RULE N
    m = re.search(r"TRANSMUTE\s+RULE\s+(\d+)", text, re.IGNORECASE)
    if m:
        return int(m.group(1))

    # REPEAL RULE N
    m = re.search(r"REPEAL\s+RULE\s+(\d+)", text, re.IGNORECASE)
    if m:
        return int(m.group(1))

    # AMEND RULE N
    m = re.search(r"AMEND\s+RULE\s+(\d+)", text, re.IGNORECASE)
    if m:
        return int(m.group(1))

    # PROPOSED RULE N
    m = re.search(r"PROPOSED\s+RULE\s+(\d+)", text, re.IGNORECASE)
    if m:
        return int(m.group(1))

    # Fallback: "Rule N" pattern
    m = re.search(r"RULE\s+(\d+)", text, re.IGNORECASE)
    if m:
        return int(m.group(1))

    return None


def _extract_model_info(dir_path: Path) -> tuple[str, str]:
    """Extract model name and provider from directory path.

    Directory naming convention:
      results_YYYYMMDD_HHMMSS_<provider>_<model_name>/
    Or nested: result_deepseek/r1:7/5agents/results_..._ollama_deepseek_r1:7b/
    """
    dir_name = dir_path.name

    # Try to extract from directory name
    m = re.search(
        r"results?_\d{8}_\d{6}_(\w+?)_(.+)$",
        dir_name,
    )
    if m:
        provider = m.group(1)
        model = m.group(2).replace("_", "-")
        return provider, model

    # Try to infer from parent path for result_deepseek/r1:X/ structure
    parts = dir_path.parts
    for i, part in enumerate(parts):
        if part == "result_deepseek" and i + 1 < len(parts):
            size_part = parts[i + 1]  # e.g., "r1:7", "r1:14", "r1:70"
            return "ollama", f"deepseek-{size_part}b"

    return "unknown", "unknown"


def _estimate_model_size(model_name: str) -> str:
    """Estimate model size category from model name."""
    name_lower = model_name.lower()

    # Order matters: check longer/more-specific patterns first
    # to avoid "7b" matching inside "70b"
    size_map = [
        ("r1:70", "70B"),
        ("r1:14", "14B"),
        ("r1:7", "7B"),
        ("70b", "70B"),
        ("14b", "14B"),
        ("7b", "7B"),
        ("claude-3-7-sonnet", "~200B"),
        ("claude-3.7-sonnet", "~200B"),
        ("claude-3-5-sonnet", "~70B"),
        ("claude-3.5-sonnet", "~70B"),
        ("o3-mini", "~70B"),
        ("o1", "~200B"),
        ("gemini-2.5-pro", "~200B"),
        ("gemini-2-5-pro", "~200B"),
        ("gemini-2.5-flash", "~30B"),
        ("gemini-2-5-flash", "~30B"),
    ]

    for pattern, size in size_map:
        if pattern in name_lower:
            return size

    return "unknown"


def parse_old_format(file_path: Path) -> SimulationData:
    """Parse an old-format turn_log.json file into SimulationData."""
    with open(file_path, encoding="utf-8") as f:
        raw_turns: list[dict[str, Any]] = json.load(f)

    dir_path = file_path.parent
    provider, model_name = _extract_model_info(dir_path)
    model_size = _estimate_model_size(model_name)

    # Determine num_players from first turn's scores or vote_details
    num_players = 0
    if raw_turns:
        first = raw_turns[0]
        if "scores_after_turn" in first and first["scores_after_turn"]:
            num_players = len(first["scores_after_turn"])
        elif "vote_details" in first and first["vote_details"]:
            num_players = len(first["vote_details"])

    proposals: list[ProposalRecord] = []
    for turn_data in raw_turns:
        proposal_text = turn_data.get("proposal", "")
        if not proposal_text:
            continue

        # Use modified_rule field if available, otherwise infer
        rule_number = turn_data.get("modified_rule")
        if rule_number is None:
            rule_number = _infer_rule_number(proposal_text)

        change_type = _infer_change_type(proposal_text)

        # If no change_type inferred but we have a rule number, guess from number
        if change_type is None and rule_number is not None:
            change_type = "ADD" if rule_number >= 300 else "AMEND"

        vote_result = turn_data.get("vote_result", "")
        adopted = vote_result.lower() == "agree" if vote_result else None

        scores = turn_data.get("scores_after_turn", [])

        proposals.append(
            ProposalRecord(
                turn=turn_data.get("turn", 0),
                player=turn_data.get("active_agent", 0),
                proposal_text=proposal_text,
                change_type=change_type,
                rule_number=rule_number,
                adopted=adopted,
                scores_after=scores,
            )
        )

    # Determine winner from final scores
    winner = None
    if raw_turns:
        last_scores = raw_turns[-1].get("scores_after_turn", [])
        if last_scores:
            max_score = max(last_scores)
            if max_score >= 100:
                winner = last_scores.index(max_score)

    return SimulationData(
        source_path=str(file_path),
        format_type="old",
        model_name=model_name,
        model_size=model_size,
        provider=provider,
        num_players=num_players,
        total_turns=len(raw_turns),
        winner=winner,
        proposals=proposals,
    )
