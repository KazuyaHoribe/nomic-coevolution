"""Per-model aggregate statistics for semantic intent classification.

Groups simulations by model_name, matches proposals to their semantic
classifications, and computes summary statistics including category
distributions, dimension scores, and adoption rates by category.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import groupby
from operator import attrgetter

from analysis.data_loading.unified import ProposalRecord, SimulationData
from analysis.semantic_intent.taxonomy import IntentCategory, SemanticClassification


@dataclass
class SemanticModelStats:
    """Aggregate semantic statistics for all simulations of a single model."""

    model_name: str
    model_size: str
    provider: str
    num_simulations: int
    total_classified: int
    category_distribution: dict[str, int] = field(
        default_factory=dict
    )  # IntentCategory.value -> count
    category_proportions: dict[str, float] = field(
        default_factory=dict
    )  # IntentCategory.value -> proportion
    avg_complexity: float = 0.0
    avg_strategic_depth: float = 0.0
    avg_destructiveness: float = 0.0
    avg_rule_awareness: float = 0.0
    # Per-proposal scores for statistical tests
    complexity_scores: list[int] = field(default_factory=list)
    strategic_depth_scores: list[int] = field(default_factory=list)
    destructiveness_scores: list[int] = field(default_factory=list)
    rule_awareness_scores: list[int] = field(default_factory=list)
    # Adoption rate by category
    adoption_by_category: dict[str, tuple[int, int]] = field(
        default_factory=dict
    )  # category -> (adopted, total)


def _aggregate_single_model(
    model_name: str,
    simulations: list[SimulationData],
    classifications: dict[str, SemanticClassification],
) -> SemanticModelStats:
    """Compute aggregate semantic statistics for simulations of a single model.

    Args:
        model_name: The model name shared by all simulations.
        simulations: List of SimulationData for this model.
        classifications: Mapping from proposal_text to SemanticClassification.

    Returns:
        SemanticModelStats with computed aggregate metrics.
    """
    first_sim = simulations[0]
    model_size = first_sim.model_size
    provider = first_sim.provider

    # Collect all proposals
    all_proposals: list[ProposalRecord] = []
    for sim in simulations:
        all_proposals.extend(sim.proposals)

    # Track counts and scores
    category_counts: dict[str, int] = defaultdict(int)
    adoption_adopted: dict[str, int] = defaultdict(int)
    adoption_total: dict[str, int] = defaultdict(int)
    complexity_scores: list[int] = []
    strategic_depth_scores: list[int] = []
    destructiveness_scores: list[int] = []
    rule_awareness_scores: list[int] = []
    total_classified = 0

    for proposal in all_proposals:
        classification = classifications.get(proposal.proposal_text)
        if classification is None:
            continue

        total_classified += 1
        cat_value = classification.category.value
        category_counts[cat_value] += 1

        # Dimension scores
        complexity_scores.append(classification.complexity)
        strategic_depth_scores.append(classification.strategic_depth)
        destructiveness_scores.append(classification.destructiveness)
        rule_awareness_scores.append(classification.rule_awareness)

        # Adoption tracking by category
        if proposal.adopted is not None:
            adoption_total[cat_value] += 1
            if proposal.adopted:
                adoption_adopted[cat_value] += 1

    # Compute category proportions
    category_proportions: dict[str, float] = {}
    for cat in IntentCategory:
        count = category_counts.get(cat.value, 0)
        category_proportions[cat.value] = (
            count / total_classified if total_classified > 0 else 0.0
        )

    # Compute averages
    avg_complexity = (
        sum(complexity_scores) / len(complexity_scores)
        if complexity_scores
        else 0.0
    )
    avg_strategic_depth = (
        sum(strategic_depth_scores) / len(strategic_depth_scores)
        if strategic_depth_scores
        else 0.0
    )
    avg_destructiveness = (
        sum(destructiveness_scores) / len(destructiveness_scores)
        if destructiveness_scores
        else 0.0
    )
    avg_rule_awareness = (
        sum(rule_awareness_scores) / len(rule_awareness_scores)
        if rule_awareness_scores
        else 0.0
    )

    # Build adoption_by_category
    adoption_by_category: dict[str, tuple[int, int]] = {}
    for cat in IntentCategory:
        total = adoption_total.get(cat.value, 0)
        adopted = adoption_adopted.get(cat.value, 0)
        if total > 0:
            adoption_by_category[cat.value] = (adopted, total)

    return SemanticModelStats(
        model_name=model_name,
        model_size=model_size,
        provider=provider,
        num_simulations=len(simulations),
        total_classified=total_classified,
        category_distribution=dict(category_counts),
        category_proportions=category_proportions,
        avg_complexity=avg_complexity,
        avg_strategic_depth=avg_strategic_depth,
        avg_destructiveness=avg_destructiveness,
        avg_rule_awareness=avg_rule_awareness,
        complexity_scores=complexity_scores,
        strategic_depth_scores=strategic_depth_scores,
        destructiveness_scores=destructiveness_scores,
        rule_awareness_scores=rule_awareness_scores,
        adoption_by_category=adoption_by_category,
    )


def compute_semantic_stats(
    simulations: list[SimulationData],
    classifications: dict[str, SemanticClassification],
) -> list[SemanticModelStats]:
    """Group simulations by model_name, aggregate semantic classifications.

    Args:
        simulations: List of all loaded SimulationData objects.
        classifications: Mapping from proposal_text to SemanticClassification.

    Returns:
        List of SemanticModelStats, one per unique model_name, sorted by model_name.
    """
    if not simulations:
        return []

    sorted_sims = sorted(simulations, key=attrgetter("model_name"))
    stats_list: list[SemanticModelStats] = []

    for model_name, group in groupby(sorted_sims, key=attrgetter("model_name")):
        group_list = list(group)
        stats = _aggregate_single_model(model_name, group_list, classifications)
        stats_list.append(stats)

    return stats_list
