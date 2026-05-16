"""Unified data structures and auto-detecting loader for Nomic simulation results.

Supports both old-format (turn_log.json) and new-format (game_log.json).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class ProposalRecord:
    """A single rule-change proposal, normalised across formats."""

    turn: int
    player: int
    proposal_text: str
    change_type: str | None   # "ADD", "AMEND", "REPEAL", "TRANSMUTE", or None
    rule_number: int | None
    adopted: bool | None
    scores_after: list[int]   # score list indexed by player


@dataclass
class SimulationData:
    """Loaded and normalised data from one simulation run."""

    source_path: str
    format_type: str          # "old" or "new"
    model_name: str
    model_size: str           # e.g., "7B", "70B", "~200B"
    provider: str             # e.g., "ollama", "anthropic", "openai", "google"
    num_players: int
    total_turns: int
    winner: int | None
    proposals: list[ProposalRecord] = field(default_factory=list)


def _detect_format(file_path: Path) -> str:
    """Detect whether a JSON file is old or new format.

    Old format: top-level JSON array.
    New format: top-level JSON object with "turns" key.
    """
    with open(file_path, encoding="utf-8") as f:
        first_char = f.read(1).strip()
        if not first_char:
            # Try reading more
            f.seek(0)
            content = f.read(100).strip()
            first_char = content[0] if content else ""

    if first_char == "[":
        return "old"
    if first_char == "{":
        return "new"

    raise ValueError(f"Cannot detect format of {file_path}: starts with {first_char!r}")


def load_simulation(file_path: str | Path) -> SimulationData:
    """Load a simulation result file, auto-detecting format.

    Args:
        file_path: Path to turn_log.json or game_log.json.

    Returns:
        Normalised SimulationData.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    fmt = _detect_format(path)

    if fmt == "old":
        from analysis.data_loading.old_format import parse_old_format

        return parse_old_format(path)
    else:
        from analysis.data_loading.new_format import parse_new_format

        return parse_new_format(path)


def discover_simulations(data_dirs: list[str | Path]) -> list[Path]:
    """Discover all simulation result files in given directories.

    Searches recursively for turn_log.json and game_log.json files.

    Args:
        data_dirs: List of directory paths to search.

    Returns:
        List of paths to simulation result files.
    """
    result_files: list[Path] = []

    for data_dir in data_dirs:
        dir_path = Path(data_dir)
        if not dir_path.exists():
            logger.warning("Directory not found: %s", dir_path)
            continue

        if dir_path.is_file():
            if dir_path.name in ("turn_log.json", "game_log.json"):
                result_files.append(dir_path)
            continue

        # Search recursively
        for name in ("turn_log.json", "game_log.json"):
            result_files.extend(dir_path.rglob(name))

    # Deduplicate and sort
    seen: set[str] = set()
    unique: list[Path] = []
    for p in sorted(result_files):
        resolved = str(p.resolve())
        if resolved not in seen:
            seen.add(resolved)
            unique.append(p)

    return unique


def load_all_simulations(
    data_dirs: list[str | Path],
) -> list[SimulationData]:
    """Discover and load all simulations from given directories.

    Args:
        data_dirs: List of directory paths to search.

    Returns:
        List of loaded SimulationData objects.
    """
    files = discover_simulations(data_dirs)
    logger.info("Found %d simulation files", len(files))

    results: list[SimulationData] = []
    for file_path in files:
        try:
            sim = load_simulation(file_path)
            results.append(sim)
            logger.info(
                "Loaded: %s (%s, %s, %d proposals)",
                file_path,
                sim.model_name,
                sim.model_size,
                len(sim.proposals),
            )
        except Exception:
            logger.exception("Failed to load %s", file_path)

    return results
