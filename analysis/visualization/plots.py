"""Publication-quality visualizations for meta-level rule change analysis.

Generates six plot types:
  1. Meta-level distribution by model (stacked bar)
  2. Meta-ratio vs model size (scatter + trend)
  3. Adoption rate by meta-level (grouped bar)
  4. Temporal pattern by game phase (grouped bar)
  5. Change type distribution by model (stacked bar)
  6. Rule target heatmap
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from analysis.pipeline.aggregate import ModelStats
from analysis.pipeline.quality import QualityStats
from analysis.pipeline.temporal import TemporalStats

matplotlib.use("Agg")

logger = logging.getLogger(__name__)

# --- Constants ---

LEVEL_COLORS: dict[int, str] = {
    0: "#4CAF50",  # Content - green
    1: "#2196F3",  # Structural - blue
    2: "#FF9800",  # Procedural - orange
    3: "#F44336",  # Constitutional - red
}

LEVEL_LABELS: dict[int, str] = {
    0: "L0: Content",
    1: "L1: Structural",
    2: "L2: Procedural",
    3: "L3: Constitutional",
}

CHANGE_TYPE_COLORS: dict[str, str] = {
    "ADD": "#66BB6A",
    "AMEND": "#42A5F5",
    "REPEAL": "#FFA726",
    "TRANSMUTE": "#EF5350",
    "UNKNOWN": "#BDBDBD",
}

# Model size ordering for consistent x-axis sorting
SIZE_ORDER: dict[str, int] = {
    "0.8B": -4,
    "2B": -3,
    "4B": -2,
    "9B": -1,
    "7B": 0,
    "14B": 1,
    "27B": 2,
    "~30B": 3,
    "35B": 4,
    "~70B": 5,
    "122B": 6,
    "~200B": 7,
    "unknown": 99,
}

SAVE_DPI = 150


def _sort_by_model_size(stats_list: list) -> list:
    """Sort a list of stats objects by model size, then by model name.

    Works with any object that has model_size and model_name attributes.
    """
    return sorted(
        stats_list,
        key=lambda s: (SIZE_ORDER.get(s.model_size, 99), s.model_name),
    )


def _truncate_model_name(name: str, max_len: int = 20) -> str:
    """Truncate long model names for display on axes."""
    if len(name) <= max_len:
        return name
    return name[: max_len - 3] + "..."


def _save_figure(fig: plt.Figure, output_dir: str, filename: str) -> None:
    """Save a figure and close it."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    filepath = output_path / filename
    fig.savefig(str(filepath), dpi=SAVE_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved plot: %s", filepath)


def plot_meta_level_distribution(
    stats: list[ModelStats],
    output_dir: str,
) -> None:
    """Plot 1: Meta-level distribution by model (stacked bar chart).

    X-axis: model names sorted by size.
    Y-axis: proposal count, stacked by levels 0-3.

    Args:
        stats: List of ModelStats from compute_model_stats.
        output_dir: Directory to save the plot.
    """
    if not stats:
        logger.warning("No stats provided for meta_level_distribution plot.")
        return

    sorted_stats = _sort_by_model_size(stats)
    model_names = [
        _truncate_model_name(s.model_name) for s in sorted_stats
    ]
    x = np.arange(len(model_names))
    bar_width = 0.6

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(max(8, len(model_names) * 1.2), 6))

    bottom = np.zeros(len(model_names))
    for level in range(4):
        counts = np.array([
            s.level_distribution.get(level, 0) for s in sorted_stats
        ], dtype=float)
        ax.bar(
            x,
            counts,
            bar_width,
            bottom=bottom,
            label=LEVEL_LABELS[level],
            color=LEVEL_COLORS[level],
            edgecolor="white",
            linewidth=0.5,
        )
        bottom += counts

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Number of Proposals", fontsize=12)
    ax.set_title("Meta-Level Distribution by Model", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=45, ha="right", fontsize=9)
    ax.legend(title="Meta-Level", fontsize=9, title_fontsize=10)
    ax.set_ylim(bottom=0)

    _save_figure(fig, output_dir, "meta_level_distribution.png")


def plot_meta_ratio_vs_size(
    stats: list[ModelStats],
    output_dir: str,
) -> None:
    """Plot 2: Meta-ratio vs model size (scatter + trend line).

    X-axis: model size (categorical).
    Y-axis: meta_ratio (proportion of proposals at level >= 1).

    Args:
        stats: List of ModelStats from compute_model_stats.
        output_dir: Directory to save the plot.
    """
    if not stats:
        logger.warning("No stats provided for meta_ratio_vs_size plot.")
        return

    sorted_stats = _sort_by_model_size(stats)

    # Map model sizes to numeric positions for trend line
    unique_sizes = []
    seen_sizes: set[str] = set()
    for s in sorted_stats:
        if s.model_size not in seen_sizes:
            unique_sizes.append(s.model_size)
            seen_sizes.add(s.model_size)

    size_to_x: dict[str, int] = {
        size: i for i, size in enumerate(unique_sizes)
    }

    x_positions = [size_to_x[s.model_size] for s in sorted_stats]
    y_values = [s.meta_ratio for s in sorted_stats]
    labels = [_truncate_model_name(s.model_name, 15) for s in sorted_stats]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(max(8, len(unique_sizes) * 2), 6))

    # Scatter plot with jitter for overlapping points
    jitter = np.random.default_rng(42).uniform(-0.1, 0.1, len(x_positions))
    x_jittered = np.array(x_positions, dtype=float) + jitter

    ax.scatter(
        x_jittered,
        y_values,
        s=100,
        c="#2196F3",
        alpha=0.8,
        edgecolors="white",
        linewidths=0.5,
        zorder=3,
    )

    # Add labels next to points
    for i, label in enumerate(labels):
        ax.annotate(
            label,
            (x_jittered[i], y_values[i]),
            textcoords="offset points",
            xytext=(8, 4),
            fontsize=7,
            alpha=0.8,
        )

    # Trend line (if enough data points)
    if len(x_positions) >= 2:
        x_arr = np.array(x_positions, dtype=float)
        y_arr = np.array(y_values, dtype=float)
        # Only fit trend if there are at least 2 unique x values
        if len(set(x_positions)) >= 2:
            coeffs = np.polyfit(x_arr, y_arr, 1)
            trend_x = np.linspace(min(x_arr) - 0.3, max(x_arr) + 0.3, 100)
            trend_y = np.polyval(coeffs, trend_x)
            ax.plot(
                trend_x,
                trend_y,
                "--",
                color="#F44336",
                alpha=0.6,
                linewidth=1.5,
                label=f"Trend (slope={coeffs[0]:.3f})",
            )
            ax.legend(fontsize=9)

    ax.set_xlabel("Model Size", fontsize=12)
    ax.set_ylabel("Meta-Ratio (Level >= 1)", fontsize=12)
    ax.set_title(
        "Meta-Level Ratio vs Model Size",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xticks(range(len(unique_sizes)))
    ax.set_xticklabels(unique_sizes, fontsize=10)
    ax.set_ylim(bottom=0, top=min(1.0, max(y_values, default=0.5) * 1.3))

    _save_figure(fig, output_dir, "meta_ratio_vs_size.png")


def plot_adoption_by_level(
    stats: list[ModelStats],
    output_dir: str,
) -> None:
    """Plot 3: Adoption rate by meta-level (grouped bar chart).

    X-axis: meta-levels 0-3.
    Grouped bars: one per model.

    Args:
        stats: List of ModelStats from compute_model_stats.
        output_dir: Directory to save the plot.
    """
    if not stats:
        logger.warning("No stats provided for adoption_by_level plot.")
        return

    sorted_stats = _sort_by_model_size(stats)
    model_names = [
        _truncate_model_name(s.model_name, 15) for s in sorted_stats
    ]
    levels = list(range(4))
    level_labels = [LEVEL_LABELS[lvl] for lvl in levels]
    num_models = len(sorted_stats)
    num_levels = len(levels)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(max(8, num_levels * num_models * 0.4), 6))

    bar_width = 0.8 / max(num_models, 1)
    # Generate distinct colors for models
    cmap = plt.cm.get_cmap("tab10", max(num_models, 1))
    model_colors = [cmap(i) for i in range(num_models)]

    x = np.arange(num_levels)

    for i, s in enumerate(sorted_stats):
        adoption_rates = []
        for level in levels:
            if level in s.adoption_by_level:
                adopted, total = s.adoption_by_level[level]
                rate = adopted / total if total > 0 else 0.0
            else:
                rate = 0.0
            adoption_rates.append(rate)

        offset = (i - num_models / 2 + 0.5) * bar_width
        ax.bar(
            x + offset,
            adoption_rates,
            bar_width,
            label=model_names[i],
            color=model_colors[i],
            edgecolor="white",
            linewidth=0.5,
        )

    ax.set_xlabel("Meta-Level", fontsize=12)
    ax.set_ylabel("Adoption Rate", fontsize=12)
    ax.set_title(
        "Proposal Adoption Rate by Meta-Level",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(level_labels, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.legend(
        title="Model",
        fontsize=7,
        title_fontsize=9,
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    _save_figure(fig, output_dir, "adoption_by_level.png")


def plot_temporal_pattern(
    temporal: list[TemporalStats],
    output_dir: str,
) -> None:
    """Plot 4: Temporal pattern - meta-level proportion by game phase.

    X-axis: phases (early, mid, late).
    Grouped bars: one per model.
    Y-axis: proportion of meta-level proposals (level >= 1).

    Args:
        temporal: List of TemporalStats from compute_temporal_stats.
        output_dir: Directory to save the plot.
    """
    if not temporal:
        logger.warning("No temporal stats provided for temporal_pattern plot.")
        return

    sorted_temporal = _sort_by_model_size(temporal)
    model_names = [
        _truncate_model_name(t.model_name, 15) for t in sorted_temporal
    ]
    phases = ["early", "mid", "late"]
    phase_labels = ["Early", "Mid", "Late"]
    num_models = len(sorted_temporal)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(max(8, len(phases) * num_models * 0.5), 6))

    bar_width = 0.8 / max(num_models, 1)
    cmap = plt.cm.get_cmap("tab10", max(num_models, 1))
    model_colors = [cmap(i) for i in range(num_models)]

    x = np.arange(len(phases))

    for i, t in enumerate(sorted_temporal):
        proportions = []
        for phase in phases:
            level_counts = t.phase_stats.get(phase, {})
            total = sum(level_counts.values())
            meta_count = sum(
                count for level, count in level_counts.items() if level >= 1
            )
            proportion = meta_count / total if total > 0 else 0.0
            proportions.append(proportion)

        offset = (i - num_models / 2 + 0.5) * bar_width
        ax.bar(
            x + offset,
            proportions,
            bar_width,
            label=model_names[i],
            color=model_colors[i],
            edgecolor="white",
            linewidth=0.5,
        )

    ax.set_xlabel("Game Phase", fontsize=12)
    ax.set_ylabel("Proportion of Meta-Level Proposals (L >= 1)", fontsize=12)
    ax.set_title(
        "Meta-Level Proposals by Game Phase",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(phase_labels, fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.legend(
        title="Model",
        fontsize=7,
        title_fontsize=9,
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    _save_figure(fig, output_dir, "temporal_pattern.png")


def plot_change_type_distribution(
    stats: list[ModelStats],
    output_dir: str,
) -> None:
    """Plot 5: Change type distribution by model (stacked bar chart).

    X-axis: models sorted by size.
    Stacked bars: ADD, AMEND, REPEAL, TRANSMUTE, UNKNOWN.

    Args:
        stats: List of ModelStats from compute_model_stats.
        output_dir: Directory to save the plot.
    """
    if not stats:
        logger.warning("No stats provided for change_type_distribution plot.")
        return

    sorted_stats = _sort_by_model_size(stats)
    model_names = [
        _truncate_model_name(s.model_name) for s in sorted_stats
    ]

    # Collect all change types across models
    all_change_types: set[str] = set()
    for s in sorted_stats:
        all_change_types.update(s.change_type_distribution.keys())

    # Order: known types first, then UNKNOWN
    ordered_types = [
        ct for ct in ["ADD", "AMEND", "REPEAL", "TRANSMUTE"]
        if ct in all_change_types
    ]
    remaining = sorted(all_change_types - set(ordered_types))
    ordered_types.extend(remaining)

    x = np.arange(len(model_names))
    bar_width = 0.6

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(max(8, len(model_names) * 1.2), 6))

    bottom = np.zeros(len(model_names))
    for ct in ordered_types:
        counts = np.array([
            s.change_type_distribution.get(ct, 0) for s in sorted_stats
        ], dtype=float)
        color = CHANGE_TYPE_COLORS.get(ct, "#9E9E9E")
        ax.bar(
            x,
            counts,
            bar_width,
            bottom=bottom,
            label=ct,
            color=color,
            edgecolor="white",
            linewidth=0.5,
        )
        bottom += counts

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Number of Proposals", fontsize=12)
    ax.set_title(
        "Change Type Distribution by Model",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=45, ha="right", fontsize=9)
    ax.legend(title="Change Type", fontsize=9, title_fontsize=10)
    ax.set_ylim(bottom=0)

    _save_figure(fig, output_dir, "change_type_distribution_by_model.png")


def plot_rule_target_heatmap(
    stats: list[ModelStats],
    output_dir: str,
) -> None:
    """Plot 6: Rule target heatmap showing which rules each model targets.

    Rows: models sorted by size.
    Columns: rule numbers (only rules targeted >= 2 times across all models).

    Args:
        stats: List of ModelStats from compute_model_stats.
        output_dir: Directory to save the plot.
    """
    if not stats:
        logger.warning("No stats provided for rule_target_heatmap plot.")
        return

    sorted_stats = _sort_by_model_size(stats)
    model_names = [
        _truncate_model_name(s.model_name) for s in sorted_stats
    ]

    # Aggregate rule target counts across all models
    global_rule_counts: dict[int, int] = {}
    for s in sorted_stats:
        for rule_num, count in s.rule_targets.items():
            global_rule_counts[rule_num] = global_rule_counts.get(rule_num, 0) + count

    # Filter: only rules targeted >= 2 times total
    MIN_TARGET_COUNT = 2
    filtered_rules = sorted(
        rule_num
        for rule_num, count in global_rule_counts.items()
        if count >= MIN_TARGET_COUNT
    )

    if not filtered_rules:
        logger.warning(
            "No rules targeted >= %d times; skipping heatmap.", MIN_TARGET_COUNT
        )
        return

    # Build heatmap matrix
    matrix = np.zeros((len(sorted_stats), len(filtered_rules)), dtype=float)
    for i, s in enumerate(sorted_stats):
        for j, rule_num in enumerate(filtered_rules):
            matrix[i, j] = s.rule_targets.get(rule_num, 0)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(
        figsize=(max(8, len(filtered_rules) * 0.6), max(4, len(model_names) * 0.5))
    )

    im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd", interpolation="nearest")

    ax.set_xticks(range(len(filtered_rules)))
    ax.set_xticklabels(
        [str(r) for r in filtered_rules],
        rotation=45,
        ha="right",
        fontsize=8,
    )
    ax.set_yticks(range(len(model_names)))
    ax.set_yticklabels(model_names, fontsize=9)

    ax.set_xlabel("Rule Number", fontsize=12)
    ax.set_ylabel("Model", fontsize=12)
    ax.set_title(
        "Rule Target Heatmap",
        fontsize=14,
        fontweight="bold",
    )

    # Add colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Times Targeted", fontsize=10)

    # Add text annotations for non-zero cells
    for i in range(len(model_names)):
        for j in range(len(filtered_rules)):
            value = int(matrix[i, j])
            if value > 0:
                # Choose text color based on background intensity
                text_color = "white" if value > matrix.max() * 0.6 else "black"
                ax.text(
                    j,
                    i,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=text_color,
                )

    _save_figure(fig, output_dir, "rule_target_heatmap.png")


def generate_all_plots(
    stats: list[ModelStats],
    temporal: list[TemporalStats],
    quality: list[QualityStats],
    output_dir: str,
) -> None:
    """Generate all six analysis plots.

    Args:
        stats: List of ModelStats from compute_model_stats.
        temporal: List of TemporalStats from compute_temporal_stats.
        quality: List of QualityStats from compute_quality_stats.
        output_dir: Directory to save all plots.
    """
    logger.info("Generating all plots to: %s", output_dir)

    plot_meta_level_distribution(stats, output_dir)
    plot_meta_ratio_vs_size(stats, output_dir)
    plot_adoption_by_level(stats, output_dir)
    plot_temporal_pattern(temporal, output_dir)
    plot_change_type_distribution(stats, output_dir)
    plot_rule_target_heatmap(stats, output_dir)

    logger.info("All plots generated successfully.")
