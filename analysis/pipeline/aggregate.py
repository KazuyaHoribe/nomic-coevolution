"""Per-model aggregate statistics for meta-level analysis.

Groups simulations by model_name, classifies all proposals, and computes
summary statistics including meta-level ratios, distributions, adoption
rates, and rule targeting patterns.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import groupby
from operator import attrgetter

from analysis.data_loading.unified import ProposalRecord, SimulationData
from analysis.meta_level.classifier import classify_proposal
from analysis.meta_level.taxonomy import MetaLevel


@dataclass
class ModelStats:
    """Aggregate statistics for all simulations of a single model."""

    model_name: str
    model_size: str
    provider: str
    num_simulations: int
    total_proposals: int
    meta_ratio: float  # (Level 1+2+3) / total_proposals
    avg_meta_level: float
    level_distribution: dict[int, int] = field(default_factory=dict)  # level -> count
    change_type_distribution: dict[str, int] = field(
        default_factory=dict
    )  # change_type -> count
    adoption_by_level: dict[int, tuple[int, int]] = field(
        default_factory=dict
    )  # level -> (adopted, total)
    rule_targets: dict[int, int] = field(
        default_factory=dict
    )  # rule_number -> count


def _aggregate_single_model(
    model_name: str,
    simulations: list[SimulationData],
) -> ModelStats:
    """Compute aggregate statistics for simulations of a single model.

    Args:
        model_name: The model name shared by all simulations.
        simulations: List of SimulationData for this model.

    Returns:
        ModelStats with computed aggregate metrics.
    """
    first_sim = simulations[0]
    model_size = first_sim.model_size
    provider = first_sim.provider

    all_proposals: list[ProposalRecord] = []
    for sim in simulations:
        all_proposals.extend(sim.proposals)

    total_proposals = len(all_proposals)

    # Classify all proposals
    level_distribution: dict[int, int] = defaultdict(int)
    change_type_distribution: dict[str, int] = defaultdict(int)
    adoption_adopted: dict[int, int] = defaultdict(int)
    adoption_total: dict[int, int] = defaultdict(int)
    rule_targets: dict[int, int] = defaultdict(int)
    level_sum = 0

    for proposal in all_proposals:
        result = classify_proposal(proposal)
        level = int(result.level)

        level_distribution[level] += 1
        level_sum += level

        # Change type distribution
        change_type = proposal.change_type or "UNKNOWN"
        change_type_distribution[change_type] += 1

        # Adoption by level
        if proposal.adopted is not None:
            adoption_total[level] += 1
            if proposal.adopted:
                adoption_adopted[level] += 1

        # Rule targets
        if proposal.rule_number is not None:
            rule_targets[proposal.rule_number] += 1

    # Compute derived metrics
    meta_count = sum(
        level_distribution[lvl] for lvl in (1, 2, 3)
    )
    meta_ratio = meta_count / total_proposals if total_proposals > 0 else 0.0
    avg_meta_level = level_sum / total_proposals if total_proposals > 0 else 0.0

    # Build adoption_by_level as {level: (adopted, total)}
    adoption_by_level: dict[int, tuple[int, int]] = {}
    for level in range(4):
        total = adoption_total.get(level, 0)
        adopted = adoption_adopted.get(level, 0)
        if total > 0:
            adoption_by_level[level] = (adopted, total)

    return ModelStats(
        model_name=model_name,
        model_size=model_size,
        provider=provider,
        num_simulations=len(simulations),
        total_proposals=total_proposals,
        meta_ratio=meta_ratio,
        avg_meta_level=avg_meta_level,
        level_distribution=dict(level_distribution),
        change_type_distribution=dict(change_type_distribution),
        adoption_by_level=adoption_by_level,
        rule_targets=dict(rule_targets),
    )


def compute_model_stats(simulations: list[SimulationData]) -> list[ModelStats]:
    """Group simulations by model_name, classify all proposals, compute stats.

    Args:
        simulations: List of all loaded SimulationData objects.

    Returns:
        List of ModelStats, one per unique model_name, sorted by model_name.
    """
    if not simulations:
        return []

    # Group by model_name
    sorted_sims = sorted(simulations, key=attrgetter("model_name"))
    stats_list: list[ModelStats] = []

    for model_name, group in groupby(sorted_sims, key=attrgetter("model_name")):
        group_list = list(group)
        stats = _aggregate_single_model(model_name, group_list)
        stats_list.append(stats)

    return stats_list


def compute_summary_table(stats: list[ModelStats]) -> list[dict]:
    """Return a list of dicts suitable for CSV/table output.

    Each dict contains flattened fields from ModelStats for easy
    serialization to CSV or display as a table.

    Args:
        stats: List of ModelStats to summarize.

    Returns:
        List of dicts with keys: model_name, model_size, provider,
        num_simulations, total_proposals, meta_ratio, avg_meta_level,
        level_0_count, level_1_count, level_2_count, level_3_count,
        level_0_adoption, level_1_adoption, level_2_adoption, level_3_adoption.
    """
    rows: list[dict] = []

    for s in stats:
        row: dict = {
            "model_name": s.model_name,
            "model_size": s.model_size,
            "provider": s.provider,
            "num_simulations": s.num_simulations,
            "total_proposals": s.total_proposals,
            "meta_ratio": round(s.meta_ratio, 4),
            "avg_meta_level": round(s.avg_meta_level, 4),
        }

        # Level counts
        for level in range(4):
            row[f"level_{level}_count"] = s.level_distribution.get(level, 0)

        # Adoption rates per level
        for level in range(4):
            if level in s.adoption_by_level:
                adopted, total = s.adoption_by_level[level]
                row[f"level_{level}_adoption"] = (
                    round(adopted / total, 4) if total > 0 else 0.0
                )
            else:
                row[f"level_{level}_adoption"] = None

        rows.append(row)

    return rows
