"""Publication-quality visualizations for semantic intent classification.

Generates five plot types:
  1. Intent category distribution by model (stacked bar)
  2. Dimension score comparison (2x2 box plots)
  3. Model-category heatmap with annotations
  4. Score progression over turns (line plot with CI bands)
  5. Adoption rate by model and intent category (bar chart)
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from analysis.data_loading.unified import SimulationData
from analysis.pipeline.semantic_aggregate import SemanticModelStats
from analysis.visualization.plots import SIZE_ORDER, _save_figure, _sort_by_model_size, _truncate_model_name

matplotlib.use("Agg")

logger = logging.getLogger(__name__)

# --- Constants ---

SAVE_DPI = 150

INTENT_COLORS: dict[str, str] = {
    "cosmetic": "#9E9E9E",     # gray
    "parametric": "#2196F3",   # blue
    "strategic": "#FF9800",    # orange
    "cooperative": "#4CAF50",  # green
    "destructive": "#F44336",  # red
    "meta_level": "#9C27B0",   # purple
}

INTENT_LABELS: dict[str, str] = {
    "cosmetic": "Cosmetic",
    "parametric": "Parametric",
    "strategic": "Strategic",
    "cooperative": "Cooperative",
    "destructive": "Destructive",
    "meta_level": "Meta-Level",
}

INTENT_ORDER: list[str] = [
    "cosmetic",
    "parametric",
    "cooperative",
    "strategic",
    "destructive",
    "meta_level",
]


def plot_intent_distribution(
    stats: list[SemanticModelStats],
    output_dir: str,
) -> None:
    """Plot 1: Intent category distribution by model (stacked bar chart).

    X-axis: model names sorted by size.
    Y-axis: proposal count, stacked by intent categories.

    Args:
        stats: List of SemanticModelStats from compute_semantic_stats.
        output_dir: Directory to save the plot.
    """
    if not stats:
        logger.warning("No stats provided for intent_distribution plot.")
        return

    sorted_stats = _sort_by_model_size(stats)
    model_names = [_truncate_model_name(s.model_name) for s in sorted_stats]
    x = np.arange(len(model_names))
    bar_width = 0.6

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(max(8, len(model_names) * 1.2), 6))

    bottom = np.zeros(len(model_names))
    for cat in INTENT_ORDER:
        counts = np.array(
            [s.category_distribution.get(cat, 0) for s in sorted_stats],
            dtype=float,
        )
        ax.bar(
            x,
            counts,
            bar_width,
            bottom=bottom,
            label=INTENT_LABELS[cat],
            color=INTENT_COLORS[cat],
            edgecolor="white",
            linewidth=0.5,
        )
        bottom += counts

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Number of Proposals", fontsize=12)
    ax.set_title(
        "Semantic Intent Distribution by Model",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=45, ha="right", fontsize=9)
    ax.legend(title="Intent Category", fontsize=9, title_fontsize=10)
    ax.set_ylim(bottom=0)

    _save_figure(fig, output_dir, "intent_distribution.png")


def plot_dimension_scores(
    stats: list[SemanticModelStats],
    output_dir: str,
) -> None:
    """Plot 2: Dimension score comparison (2x2 box plots).

    Four subplots: complexity, strategic depth, destructiveness, rule awareness.
    Each subplot shows box plots per model.

    Args:
        stats: List of SemanticModelStats from compute_semantic_stats.
        output_dir: Directory to save the plot.
    """
    if not stats:
        logger.warning("No stats provided for dimension_scores plot.")
        return

    sorted_stats = _sort_by_model_size(stats)
    model_names = [_truncate_model_name(s.model_name, 15) for s in sorted_stats]

    dimensions = [
        ("Complexity", [s.complexity_scores for s in sorted_stats]),
        ("Strategic Depth", [s.strategic_depth_scores for s in sorted_stats]),
        ("Destructiveness", [s.destructiveness_scores for s in sorted_stats]),
        ("Rule Awareness", [s.rule_awareness_scores for s in sorted_stats]),
    ]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes_flat = axes.flatten()

    cmap = plt.cm.get_cmap("tab10", max(len(sorted_stats), 1))
    box_colors = [cmap(i) for i in range(len(sorted_stats))]

    for idx, (title, score_groups) in enumerate(dimensions):
        ax = axes_flat[idx]

        # Filter out empty score lists for box plot
        data_to_plot = []
        labels_to_plot = []
        colors_to_plot = []
        for i, scores in enumerate(score_groups):
            if scores:
                data_to_plot.append(scores)
                labels_to_plot.append(model_names[i])
                colors_to_plot.append(box_colors[i])

        if not data_to_plot:
            ax.set_title(title, fontsize=12, fontweight="bold")
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            continue

        bp = ax.boxplot(
            data_to_plot,
            labels=labels_to_plot,
            patch_artist=True,
            widths=0.6,
        )

        for patch, color in zip(bp["boxes"], colors_to_plot):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylabel("Score (1-5)", fontsize=10)
        ax.set_ylim(0.5, 5.5)
        ax.tick_params(axis="x", rotation=45, labelsize=8)

    fig.suptitle(
        "Semantic Dimension Scores by Model",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()

    _save_figure(fig, output_dir, "dimension_scores.png")


def plot_model_category_heatmap(
    stats: list[SemanticModelStats],
    output_dir: str,
) -> None:
    """Plot 3: Heatmap of category proportions per model with annotations.

    Rows: models sorted by size.
    Columns: intent categories in INTENT_ORDER.

    Args:
        stats: List of SemanticModelStats from compute_semantic_stats.
        output_dir: Directory to save the plot.
    """
    if not stats:
        logger.warning("No stats provided for model_category_heatmap plot.")
        return

    sorted_stats = _sort_by_model_size(stats)
    model_names = [_truncate_model_name(s.model_name) for s in sorted_stats]
    category_labels = [INTENT_LABELS[cat] for cat in INTENT_ORDER]

    # Build proportion matrix
    matrix = np.zeros((len(sorted_stats), len(INTENT_ORDER)), dtype=float)
    for i, s in enumerate(sorted_stats):
        for j, cat in enumerate(INTENT_ORDER):
            matrix[i, j] = s.category_proportions.get(cat, 0.0)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(
        figsize=(max(8, len(INTENT_ORDER) * 1.5), max(4, len(model_names) * 0.6))
    )

    im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd", interpolation="nearest")

    ax.set_xticks(range(len(category_labels)))
    ax.set_xticklabels(category_labels, rotation=45, ha="right", fontsize=10)
    ax.set_yticks(range(len(model_names)))
    ax.set_yticklabels(model_names, fontsize=9)

    ax.set_xlabel("Intent Category", fontsize=12)
    ax.set_ylabel("Model", fontsize=12)
    ax.set_title(
        "Intent Category Proportion by Model",
        fontsize=14,
        fontweight="bold",
    )

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Proportion", fontsize=10)

    # Annotate cells with proportions
    for i in range(len(model_names)):
        for j in range(len(INTENT_ORDER)):
            value = matrix[i, j]
            text_color = "white" if value > matrix.max() * 0.6 else "black"
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color=text_color,
            )

    _save_figure(fig, output_dir, "model_category_heatmap.png")


def plot_score_progression(
    simulations: list[SimulationData],
    output_dir: str,
) -> None:
    """Plot 4: Score progression over turns by model (line plot with CI bands).

    Shows average score across players over turns, grouped by model.

    Args:
        simulations: List of SimulationData objects.
        output_dir: Directory to save the plot.
    """
    if not simulations:
        logger.warning("No simulations provided for score_progression plot.")
        return

    # Group simulations by model_name
    model_scores: dict[str, dict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    model_sizes_map: dict[str, str] = {}

    for sim in simulations:
        model_sizes_map[sim.model_name] = sim.model_size
        for proposal in sim.proposals:
            if proposal.scores_after:
                avg_score = sum(proposal.scores_after) / len(proposal.scores_after)
                model_scores[sim.model_name][proposal.turn].append(avg_score)

    if not model_scores:
        logger.warning("No score data found for score_progression plot.")
        return

    # Sort models by size
    sorted_models = sorted(
        model_scores.keys(),
        key=lambda m: (
            SIZE_ORDER.get(model_sizes_map.get(m, "unknown"), 99),
            m,
        ),
    )

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(12, 6))

    cmap = plt.cm.get_cmap("tab10", max(len(sorted_models), 1))

    for idx, model_name in enumerate(sorted_models):
        turns_data = model_scores[model_name]
        turns = sorted(turns_data.keys())
        means = [np.mean(turns_data[t]) for t in turns]
        stds = [np.std(turns_data[t]) for t in turns]

        color = cmap(idx)
        label = _truncate_model_name(model_name, 20)

        ax.plot(turns, means, "-o", color=color, label=label, markersize=3, linewidth=1.5)
        ax.fill_between(
            turns,
            [m - s for m, s in zip(means, stds)],
            [m + s for m, s in zip(means, stds)],
            alpha=0.15,
            color=color,
        )

    ax.set_xlabel("Turn", fontsize=12)
    ax.set_ylabel("Average Score", fontsize=12)
    ax.set_title(
        "Score Progression Over Turns by Model",
        fontsize=14,
        fontweight="bold",
    )
    ax.legend(
        title="Model",
        fontsize=7,
        title_fontsize=9,
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    _save_figure(fig, output_dir, "score_progression.png")


def plot_adoption_rate_by_model(
    simulations: list[SimulationData],
    output_dir: str,
) -> None:
    """Plot 5: Overall adoption rate by model (bar chart).

    X-axis: models sorted by size.
    Y-axis: adoption rate (proportion of adopted proposals).

    Args:
        simulations: List of SimulationData objects.
        output_dir: Directory to save the plot.
    """
    if not simulations:
        logger.warning("No simulations provided for adoption_rate_by_model plot.")
        return

    # Group by model name and compute adoption rates
    model_adoption: dict[str, tuple[int, int]] = defaultdict(lambda: (0, 0))
    model_sizes_map: dict[str, str] = {}

    for sim in simulations:
        model_sizes_map[sim.model_name] = sim.model_size
        for proposal in sim.proposals:
            if proposal.adopted is not None:
                adopted_count, total_count = model_adoption[sim.model_name]
                total_count += 1
                if proposal.adopted:
                    adopted_count += 1
                model_adoption[sim.model_name] = (adopted_count, total_count)

    if not model_adoption:
        logger.warning("No adoption data found for adoption_rate_by_model plot.")
        return

    # Sort by model size
    sorted_models = sorted(
        model_adoption.keys(),
        key=lambda m: (
            SIZE_ORDER.get(model_sizes_map.get(m, "unknown"), 99),
            m,
        ),
    )

    model_names = [_truncate_model_name(m) for m in sorted_models]
    adoption_rates = []
    for m in sorted_models:
        adopted, total = model_adoption[m]
        adoption_rates.append(adopted / total if total > 0 else 0.0)

    x = np.arange(len(model_names))

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(max(8, len(model_names) * 1.2), 6))

    cmap = plt.cm.get_cmap("tab10", max(len(model_names), 1))
    colors = [cmap(i) for i in range(len(model_names))]

    bars = ax.bar(
        x,
        adoption_rates,
        0.6,
        color=colors,
        edgecolor="white",
        linewidth=0.5,
    )

    # Add value labels on bars
    for bar, rate in zip(bars, adoption_rates):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{rate:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Adoption Rate", fontsize=12)
    ax.set_title(
        "Proposal Adoption Rate by Model",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=45, ha="right", fontsize=9)
    ax.set_ylim(0, 1.1)

    _save_figure(fig, output_dir, "adoption_rate_by_model.png")


def generate_semantic_plots(
    stats: list[SemanticModelStats],
    simulations: list[SimulationData],
    output_dir: str,
) -> None:
    """Generate all five semantic analysis plots.

    Args:
        stats: List of SemanticModelStats from compute_semantic_stats.
        simulations: List of SimulationData objects.
        output_dir: Directory to save all plots.
    """
    logger.info("Generating semantic plots to: %s", output_dir)

    plot_intent_distribution(stats, output_dir)
    plot_dimension_scores(stats, output_dir)
    plot_model_category_heatmap(stats, output_dir)
    plot_score_progression(simulations, output_dir)
    plot_adoption_rate_by_model(simulations, output_dir)

    logger.info("All semantic plots generated successfully.")
