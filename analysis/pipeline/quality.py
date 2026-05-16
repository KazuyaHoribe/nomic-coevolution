"""Quality metrics for meta-level analysis.

Computes adoption rates and score impact by meta-level for each model,
providing insight into how different meta-levels of rule changes
correlate with proposal success and scoring outcomes.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import groupby
from operator import attrgetter

from analysis.data_loading.unified import ProposalRecord, SimulationData
from analysis.meta_level.classifier import classify_proposal


@dataclass
class QualityStats:
    """Quality metrics for a single model."""

    model_name: str
    model_size: str
    adoption_rate_by_level: dict[int, float] = field(
        default_factory=dict
    )  # level -> adoption_rate
    score_delta_by_level: dict[int, float] = field(
        default_factory=dict
    )  # level -> avg score delta after adoption


def _compute_score_delta(
    proposal: ProposalRecord,
    previous_scores: list[int] | None,
) -> float | None:
    """Compute the average score delta for a proposal.

    Compares scores_after with the previous proposal's scores_after
    to determine the net score change across all players.

    Args:
        proposal: The current proposal.
        previous_scores: The scores_after from the previous proposal, or None.

    Returns:
        Average score delta per player, or None if comparison is not possible.
    """
    if previous_scores is None:
        return None

    current_scores = proposal.scores_after
    if not current_scores or not previous_scores:
        return None

    # Use minimum length in case player counts differ
    min_len = min(len(current_scores), len(previous_scores))
    if min_len == 0:
        return None

    total_delta = sum(
        current_scores[i] - previous_scores[i] for i in range(min_len)
    )
    return total_delta / min_len


def _compute_single_model_quality(
    model_name: str,
    simulations: list[SimulationData],
) -> QualityStats:
    """Compute quality metrics for simulations of a single model.

    Args:
        model_name: The model name shared by all simulations.
        simulations: List of SimulationData for this model.

    Returns:
        QualityStats with adoption rates and score deltas by level.
    """
    first_sim = simulations[0]
    model_size = first_sim.model_size

    # Track adoption counts and score deltas per level
    adopted_count: dict[int, int] = defaultdict(int)
    total_count: dict[int, int] = defaultdict(int)
    score_deltas: dict[int, list[float]] = defaultdict(list)

    for sim in simulations:
        previous_scores: list[int] | None = None

        for proposal in sim.proposals:
            result = classify_proposal(proposal)
            level = int(result.level)

            # Adoption tracking
            if proposal.adopted is not None:
                total_count[level] += 1
                if proposal.adopted:
                    adopted_count[level] += 1

                    # Score delta for adopted proposals only
                    delta = _compute_score_delta(proposal, previous_scores)
                    if delta is not None:
                        score_deltas[level].append(delta)

            # Update previous scores for next iteration
            if proposal.scores_after:
                previous_scores = proposal.scores_after

    # Compute adoption rates
    adoption_rate_by_level: dict[int, float] = {}
    for level in range(4):
        total = total_count.get(level, 0)
        if total > 0:
            adoption_rate_by_level[level] = adopted_count.get(level, 0) / total
        else:
            adoption_rate_by_level[level] = 0.0

    # Compute average score deltas
    score_delta_by_level: dict[int, float] = {}
    for level in range(4):
        deltas = score_deltas.get(level, [])
        if deltas:
            score_delta_by_level[level] = sum(deltas) / len(deltas)
        else:
            score_delta_by_level[level] = 0.0

    return QualityStats(
        model_name=model_name,
        model_size=model_size,
        adoption_rate_by_level=adoption_rate_by_level,
        score_delta_by_level=score_delta_by_level,
    )


def compute_quality_stats(
    simulations: list[SimulationData],
) -> list[QualityStats]:
    """Compute quality metrics per model.

    Calculates adoption rates and average score deltas for each
    meta-level, grouped by model.

    Args:
        simulations: List of all loaded SimulationData objects.

    Returns:
        List of QualityStats, one per unique model_name, sorted by model_name.
    """
    if not simulations:
        return []

    sorted_sims = sorted(simulations, key=attrgetter("model_name"))
    stats_list: list[QualityStats] = []

    for model_name, group in groupby(sorted_sims, key=attrgetter("model_name")):
        group_list = list(group)
        stats = _compute_single_model_quality(model_name, group_list)
        stats_list.append(stats)

    return stats_list
