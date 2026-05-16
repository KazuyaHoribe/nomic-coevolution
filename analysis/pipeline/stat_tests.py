"""Statistical tests for comparing semantic classifications across model sizes.

Runs chi-squared tests on category distributions and Kruskal-Wallis tests
on each dimension score, with effect size calculations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from analysis.pipeline.semantic_aggregate import SemanticModelStats
from analysis.semantic_intent.taxonomy import IntentCategory

try:
    from scipy.stats import chi2_contingency, kruskal
except ImportError as e:
    raise ImportError(
        "scipy is required for statistical tests. "
        "Install it with: uv add scipy"
    ) from e


@dataclass
class StatTestResults:
    """Results of statistical tests comparing model sizes."""

    # Chi-squared test on category distributions
    chi2_statistic: float = math.nan
    chi2_p_value: float = math.nan
    chi2_dof: int = 0
    cramers_v: float = math.nan
    # Kruskal-Wallis on each dimension
    kruskal_complexity: tuple[float, float] = (math.nan, math.nan)
    kruskal_strategic: tuple[float, float] = (math.nan, math.nan)
    kruskal_destructiveness: tuple[float, float] = (math.nan, math.nan)
    kruskal_awareness: tuple[float, float] = (math.nan, math.nan)
    # Effect sizes (epsilon-squared)
    epsilon_sq_complexity: float = math.nan
    epsilon_sq_strategic: float = math.nan
    epsilon_sq_destructiveness: float = math.nan
    epsilon_sq_awareness: float = math.nan
    # Sample sizes
    model_sizes: list[str] = field(default_factory=list)
    sample_counts: list[int] = field(default_factory=list)


def _compute_cramers_v(chi2: float, n: int, k: int, r: int) -> float:
    """Compute Cramer's V effect size for chi-squared test.

    Args:
        chi2: Chi-squared statistic.
        n: Total sample size.
        k: Number of columns (categories).
        r: Number of rows (models).

    Returns:
        Cramer's V value, or NaN if computation is impossible.
    """
    if n == 0:
        return math.nan
    min_dim = min(k, r) - 1
    if min_dim <= 0:
        return math.nan
    return math.sqrt(chi2 / (n * min_dim))


def _compute_epsilon_squared(h_stat: float, n: int, k: int) -> float:
    """Compute epsilon-squared effect size for Kruskal-Wallis test.

    Args:
        h_stat: Kruskal-Wallis H statistic.
        n: Total sample size.
        k: Number of groups.

    Returns:
        Epsilon-squared value, or NaN if computation is impossible.
    """
    if n <= k:
        return math.nan
    return (h_stat - k + 1) / (n - k)


def _run_kruskal_test(
    groups: list[list[int]],
) -> tuple[float, float]:
    """Run Kruskal-Wallis test on groups of scores.

    Args:
        groups: List of score lists, one per model.

    Returns:
        Tuple of (H statistic, p-value), or (NaN, NaN) on failure.
    """
    # Filter out empty groups and groups with no variance
    valid_groups = [g for g in groups if len(g) >= 1]
    if len(valid_groups) < 2:
        return (math.nan, math.nan)

    try:
        h_stat, p_value = kruskal(*valid_groups)
        return (float(h_stat), float(p_value))
    except ValueError:
        return (math.nan, math.nan)


def run_stat_tests(semantic_stats: list[SemanticModelStats]) -> StatTestResults:
    """Run chi-squared and Kruskal-Wallis tests across model sizes.

    Args:
        semantic_stats: List of SemanticModelStats, one per model.

    Returns:
        StatTestResults with all test statistics and effect sizes.
    """
    if len(semantic_stats) < 2:
        return StatTestResults(
            model_sizes=[s.model_size for s in semantic_stats],
            sample_counts=[s.total_classified for s in semantic_stats],
        )

    model_sizes = [s.model_size for s in semantic_stats]
    sample_counts = [s.total_classified for s in semantic_stats]

    # --- Chi-squared test on category distributions ---
    categories = [cat.value for cat in IntentCategory]
    contingency_table = []
    for s in semantic_stats:
        row = [s.category_distribution.get(cat, 0) for cat in categories]
        contingency_table.append(row)

    chi2_statistic = math.nan
    chi2_p_value = math.nan
    chi2_dof = 0
    cramers_v = math.nan

    # Check if contingency table is valid (no all-zero columns)
    import numpy as np

    table_array = np.array(contingency_table)
    # Remove all-zero columns
    non_zero_cols = table_array.sum(axis=0) > 0
    filtered_table = table_array[:, non_zero_cols]

    if filtered_table.shape[1] >= 2 and filtered_table.sum() > 0:
        try:
            chi2_statistic, chi2_p_value, chi2_dof, _ = chi2_contingency(
                filtered_table
            )
            n_total = int(filtered_table.sum())
            cramers_v = _compute_cramers_v(
                chi2_statistic,
                n_total,
                int(filtered_table.shape[1]),
                int(filtered_table.shape[0]),
            )
        except ValueError:
            pass

    # --- Kruskal-Wallis tests on dimension scores ---
    complexity_groups = [s.complexity_scores for s in semantic_stats]
    strategic_groups = [s.strategic_depth_scores for s in semantic_stats]
    destructiveness_groups = [s.destructiveness_scores for s in semantic_stats]
    awareness_groups = [s.rule_awareness_scores for s in semantic_stats]

    kruskal_complexity = _run_kruskal_test(complexity_groups)
    kruskal_strategic = _run_kruskal_test(strategic_groups)
    kruskal_destructiveness = _run_kruskal_test(destructiveness_groups)
    kruskal_awareness = _run_kruskal_test(awareness_groups)

    # --- Effect sizes (epsilon-squared) ---
    n_total = sum(sample_counts)
    k = len(semantic_stats)

    epsilon_sq_complexity = _compute_epsilon_squared(
        kruskal_complexity[0], n_total, k
    )
    epsilon_sq_strategic = _compute_epsilon_squared(
        kruskal_strategic[0], n_total, k
    )
    epsilon_sq_destructiveness = _compute_epsilon_squared(
        kruskal_destructiveness[0], n_total, k
    )
    epsilon_sq_awareness = _compute_epsilon_squared(
        kruskal_awareness[0], n_total, k
    )

    return StatTestResults(
        chi2_statistic=chi2_statistic,
        chi2_p_value=chi2_p_value,
        chi2_dof=chi2_dof,
        cramers_v=cramers_v,
        kruskal_complexity=kruskal_complexity,
        kruskal_strategic=kruskal_strategic,
        kruskal_destructiveness=kruskal_destructiveness,
        kruskal_awareness=kruskal_awareness,
        epsilon_sq_complexity=epsilon_sq_complexity,
        epsilon_sq_strategic=epsilon_sq_strategic,
        epsilon_sq_destructiveness=epsilon_sq_destructiveness,
        epsilon_sq_awareness=epsilon_sq_awareness,
        model_sizes=model_sizes,
        sample_counts=sample_counts,
    )
