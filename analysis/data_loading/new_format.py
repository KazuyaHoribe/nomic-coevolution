"""Parser for new-format game_log.json files.

New format is a JSON object with structure:
  {
    "num_players": int,
    "total_turns": int,
    "winner": int | null,
    "winning_score": int | null,
    "final_scores": {"0": int, ...},
    "turns": [
      {
        "turn": int,
        "player": int,
        "proposal_raw": str | null,
        "change_type": str | null,  // "ADD", "AMEND", "REPEAL", "TRANSMUTE"
        "rule_number": int | null,
        "engine_patch": dict | null,
        "adopted": bool | null,
        "votes": {"0": bool, ...} | null,
        "vote_reasons": {"0": str, ...} | null,
        "roll": int | null,
        "scores_after": {"0": int, ...},
        "winner": int | null,
        "invalid_reason": str | null
      }, ...
    ]
  }
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from analysis.data_loading.unified import ProposalRecord, SimulationData


def _extract_model_info(dir_path: Path) -> tuple[str, str]:
    """Extract model name and provider from directory path."""
    dir_name = dir_path.name

    # Handle results_qwen35/{size}/trial_{N} directory structure
    parts = dir_path.parts
    for i, part in enumerate(parts):
        if part == "results_qwen35" and i + 1 < len(parts):
            size_part = parts[i + 1]  # e.g., "0.8b", "4b", "27b"
            return "ollama", f"qwen3.5:{size_part}"

    m = re.search(r"results?_\d{8}_\d{6}_(\w+?)_(.+)$", dir_name)
    if m:
        provider = m.group(1)
        model = m.group(2).replace("_", "-")
        return provider, model

    return "unknown", "unknown"


def _estimate_model_size(model_name: str) -> str:
    """Estimate model size category from model name."""
    name_lower = model_name.lower()

    # Order matters: check longer/more-specific patterns first
    size_map = [
        ("qwen3.5:122b", "122B"),
        ("qwen3.5:35b", "35B"),
        ("qwen3.5:27b", "27B"),
        ("qwen3.5:9b", "9B"),
        ("qwen3.5:4b", "4B"),
        ("qwen3.5:2b", "2B"),
        ("qwen3.5:0.8b", "0.8B"),
        ("122b", "122B"),
        ("35b", "35B"),
        ("27b", "27B"),
        ("9b", "9B"),
        ("4b", "4B"),
        ("0.8b", "0.8B"),
        ("2b", "2B"),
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


def parse_new_format(file_path: Path) -> SimulationData:
    """Parse a new-format game_log.json file into SimulationData."""
    with open(file_path, encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)

    dir_path = file_path.parent
    provider, model_name = _extract_model_info(dir_path)
    model_size = _estimate_model_size(model_name)

    num_players = data.get("num_players", 0)
    total_turns = data.get("total_turns", 0)
    winner = data.get("winner")

    proposals: list[ProposalRecord] = []
    for turn_data in data.get("turns", []):
        proposal_raw = turn_data.get("proposal_raw")
        if not proposal_raw:
            continue

        # Convert scores_after from {"0": int} to list
        scores_dict = turn_data.get("scores_after", {})
        scores_list = [
            scores_dict.get(str(i), 0) for i in range(num_players)
        ]

        proposals.append(
            ProposalRecord(
                turn=turn_data.get("turn", 0),
                player=turn_data.get("player", 0),
                proposal_text=proposal_raw,
                change_type=turn_data.get("change_type"),
                rule_number=turn_data.get("rule_number"),
                adopted=turn_data.get("adopted"),
                scores_after=scores_list,
            )
        )

    return SimulationData(
        source_path=str(file_path),
        format_type="new",
        model_name=model_name,
        model_size=model_size,
        provider=provider,
        num_players=num_players,
        total_turns=total_turns,
        winner=winner,
        proposals=proposals,
    )
