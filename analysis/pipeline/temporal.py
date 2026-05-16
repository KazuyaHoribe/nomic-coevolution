"""Temporal analysis of meta-level patterns across game phases.

Splits each simulation into three phases (early, mid, late) based on
turn progression and tracks when meta-level proposals first appear.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import groupby
from operator import attrgetter

from analysis.data_loading.unified import SimulationData
from analysis.meta_level.classifier import classify_proposal


PHASE_EARLY = "early"   # 0-33% of turns
PHASE_MID = "mid"       # 33-66% of turns
PHASE_LATE = "late"     # 66-100% of turns


@dataclass
class TemporalStats:
    """Temporal meta-level statistics for a single model."""

    model_name: str
    model_size: str
    phase_stats: dict[str, dict[int, int]] = field(
        default_factory=dict
    )  # phase -> {level: count}
    first_meta_turn: int | None = None  # first turn with level >= 1
    meta_by_turn: list[tuple[int, int]] = field(
        default_factory=list
    )  # [(turn, level), ...]


def _determine_phase(turn: int, total_turns: int) -> str:
    """Determine the game phase for a given turn.

    Phases are divided into three equal parts:
      - early: 0-33% of total turns
      - mid:   33-66% of total turns
      - late:  66-100% of total turns

    Args:
        turn: The turn number (1-based).
        total_turns: The total number of turns in the simulation.

    Returns:
        Phase name: "early", "mid", or "late".
    """
    if total_turns <= 0:
        return PHASE_EARLY

    progress = (turn - 1) / total_turns  # 0-based fraction

    if progress < 1 / 3:
        return PHASE_EARLY
    if progress < 2 / 3:
        return PHASE_MID
    return PHASE_LATE


def _compute_single_model_temporal(
    model_name: str,
    simulations: list[SimulationData],
) -> TemporalStats:
    """Compute temporal statistics for simulations of a single model.

    Args:
        model_name: The model name shared by all simulations.
        simulations: List of SimulationData for this model.

    Returns:
        TemporalStats with phase distributions and first meta-turn.
    """
    first_sim = simulations[0]
    model_size = first_sim.model_size

    # Initialize phase_stats for all phases and levels
    phase_stats: dict[str, dict[int, int]] = {
        PHASE_EARLY: defaultdict(int),
        PHASE_MID: defaultdict(int),
        PHASE_LATE: defaultdict(int),
    }
    meta_by_turn: list[tuple[int, int]] = []
    first_meta_turn: int | None = None

    for sim in simulations:
        total_turns = sim.total_turns if sim.total_turns > 0 else len(sim.proposals)

        for proposal in sim.proposals:
            result = classify_proposal(proposal)
            level = int(result.level)
            turn = proposal.turn

            phase = _determine_phase(turn, total_turns)
            phase_stats[phase][level] += 1
            meta_by_turn.append((turn, level))

            # Track first meta-level turn (level >= 1)
            if level >= 1:
                if first_meta_turn is None or turn < first_meta_turn:
                    first_meta_turn = turn

    # Sort meta_by_turn by turn number
    meta_by_turn.sort(key=lambda x: x[0])

    # Convert defaultdicts to regular dicts
    final_phase_stats: dict[str, dict[int, int]] = {
        phase: dict(level_counts) for phase, level_counts in phase_stats.items()
    }

    return TemporalStats(
        model_name=model_name,
        model_size=model_size,
        phase_stats=final_phase_stats,
        first_meta_turn=first_meta_turn,
        meta_by_turn=meta_by_turn,
    )


def compute_temporal_stats(
    simulations: list[SimulationData],
) -> list[TemporalStats]:
    """Compute temporal patterns for each model.

    Phases: early (0-33%), mid (33-66%), late (66-100%) of total turns.

    Args:
        simulations: List of all loaded SimulationData objects.

    Returns:
        List of TemporalStats, one per unique model_name, sorted by model_name.
    """
    if not simulations:
        return []

    sorted_sims = sorted(simulations, key=attrgetter("model_name"))
    stats_list: list[TemporalStats] = []

    for model_name, group in groupby(sorted_sims, key=attrgetter("model_name")):
        group_list = list(group)
        stats = _compute_single_model_temporal(model_name, group_list)
        stats_list.append(stats)

    return stats_list
