"""Statistical utilities for layerwise hidden-state analysis.

Provides bootstrap confidence intervals, effect-size measures, and
permutation-based hypothesis tests for comparing activation distances
across model layers between baseline and intervention conditions.

All routines depend only on numpy (no scipy).
"""

from __future__ import annotations

from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_BOOTSTRAP_ITERATIONS: int = 10_000
DEFAULT_CONFIDENCE_LEVEL: float = 0.95
DEFAULT_PERMUTATION_ITERATIONS: int = 10_000
DEFAULT_SEED: int = 42
DEFAULT_FDR_ALPHA: float = 0.05

# Minimum pooled standard deviation to avoid division-by-zero in Cohen's d.
_EPSILON_STD: float = 1e-12


# ---------------------------------------------------------------------------
# Bootstrap confidence interval
# ---------------------------------------------------------------------------


def bootstrap_ci(
    data: np.ndarray,
    *,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    ci: float = DEFAULT_CONFIDENCE_LEVEL,
    seed: int = DEFAULT_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bootstrap confidence interval for the mean along axis=0.

    Parameters
    ----------
    data:
        Array of shape ``[n_samples, n_layers]``.
    n_bootstrap:
        Number of bootstrap resamples.
    ci:
        Confidence level (e.g. 0.95 for a 95 % interval).
    seed:
        Random seed for reproducibility.

    Returns
    -------
    tuple of (mean, ci_lower, ci_upper)
        Each array has shape ``[n_layers]``.
    """
    if data.ndim != 2:
        raise ValueError(
            f"Expected 2-D array [n_samples, n_layers], got shape {data.shape}"
        )

    n_samples = data.shape[0]
    rng = np.random.default_rng(seed)

    # indices: [n_bootstrap, n_samples] – each row is one resample
    indices = rng.integers(0, n_samples, size=(n_bootstrap, n_samples))
    # bootstrap_means: [n_bootstrap, n_layers]
    bootstrap_means = np.array(
        [data[idx].mean(axis=0) for idx in indices],
        dtype=float,
    )

    alpha = 1.0 - ci
    lower_pct = 100.0 * (alpha / 2.0)
    upper_pct = 100.0 * (1.0 - alpha / 2.0)

    mean = data.mean(axis=0)
    ci_lower = np.percentile(bootstrap_means, lower_pct, axis=0)
    ci_upper = np.percentile(bootstrap_means, upper_pct, axis=0)

    return mean, ci_lower, ci_upper


# ---------------------------------------------------------------------------
# Effect size – Cohen's d
# ---------------------------------------------------------------------------


def cohens_d(group_a: np.ndarray, group_b: np.ndarray) -> np.ndarray:
    """Compute Cohen's d effect size per layer.

    Uses the pooled standard deviation (equal-variance formulation).

    Parameters
    ----------
    group_a:
        Array of shape ``[n_samples_a, n_layers]``.
    group_b:
        Array of shape ``[n_samples_b, n_layers]``.

    Returns
    -------
    np.ndarray
        Effect sizes with shape ``[n_layers]``.
    """
    if group_a.ndim != 2 or group_b.ndim != 2:
        raise ValueError(
            "Both inputs must be 2-D [n_samples, n_layers]. "
            f"Got shapes {group_a.shape} and {group_b.shape}"
        )
    if group_a.shape[1] != group_b.shape[1]:
        raise ValueError(
            f"Layer count mismatch: {group_a.shape[1]} != {group_b.shape[1]}"
        )

    n_a = group_a.shape[0]
    n_b = group_b.shape[0]
    mean_a = group_a.mean(axis=0)
    mean_b = group_b.mean(axis=0)
    var_a = group_a.var(axis=0, ddof=1)
    var_b = group_b.var(axis=0, ddof=1)

    pooled_std = np.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2))
    pooled_std = np.maximum(pooled_std, _EPSILON_STD)

    return (mean_a - mean_b) / pooled_std


# ---------------------------------------------------------------------------
# Permutation test
# ---------------------------------------------------------------------------


def permutation_test(
    group_a: np.ndarray,
    group_b: np.ndarray,
    *,
    n_permutations: int = DEFAULT_PERMUTATION_ITERATIONS,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Two-sided permutation test for difference in means per layer.

    Parameters
    ----------
    group_a:
        Array of shape ``[n_samples_a, n_layers]``.
    group_b:
        Array of shape ``[n_samples_b, n_layers]``.
    n_permutations:
        Number of random permutations.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        p-values with shape ``[n_layers]``.
    """
    if group_a.ndim != 2 or group_b.ndim != 2:
        raise ValueError(
            "Both inputs must be 2-D [n_samples, n_layers]. "
            f"Got shapes {group_a.shape} and {group_b.shape}"
        )
    if group_a.shape[1] != group_b.shape[1]:
        raise ValueError(
            f"Layer count mismatch: {group_a.shape[1]} != {group_b.shape[1]}"
        )

    n_a = group_a.shape[0]
    combined = np.concatenate([group_a, group_b], axis=0)
    n_total = combined.shape[0]
    n_layers = combined.shape[1]

    observed_diff = np.abs(group_a.mean(axis=0) - group_b.mean(axis=0))

    rng = np.random.default_rng(seed)
    count_extreme = np.zeros(n_layers, dtype=float)

    for _ in range(n_permutations):
        perm = rng.permutation(n_total)
        perm_a = combined[perm[:n_a]]
        perm_b = combined[perm[n_a:]]
        perm_diff = np.abs(perm_a.mean(axis=0) - perm_b.mean(axis=0))
        count_extreme += (perm_diff >= observed_diff).astype(float)

    # Add 1 to numerator and denominator to avoid p=0 (Phipson & Smyth, 2010)
    p_values = (count_extreme + 1.0) / (n_permutations + 1.0)
    return p_values


# ---------------------------------------------------------------------------
# FDR correction (Benjamini-Hochberg)
# ---------------------------------------------------------------------------


def fdr_correction(
    p_values: np.ndarray,
    *,
    alpha: float = DEFAULT_FDR_ALPHA,
) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg FDR correction.

    Parameters
    ----------
    p_values:
        1-D array of raw p-values.
    alpha:
        Family-wise error rate threshold.

    Returns
    -------
    tuple of (rejected, adjusted_p_values)
        ``rejected`` is a boolean array; ``adjusted_p_values`` contains
        the BH-adjusted p-values capped at 1.0.
    """
    if p_values.ndim != 1:
        raise ValueError(f"Expected 1-D p-value array, got shape {p_values.shape}")

    m = len(p_values)
    if m == 0:
        return np.array([], dtype=bool), np.array([], dtype=float)

    sorted_indices = np.argsort(p_values)
    sorted_p = p_values[sorted_indices]

    # BH adjusted p-values: p_adj[i] = p[i] * m / rank
    ranks = np.arange(1, m + 1, dtype=float)
    adjusted = sorted_p * m / ranks

    # Enforce monotonicity from the largest rank downward
    adjusted_monotone = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted_monotone = np.minimum(adjusted_monotone, 1.0)

    # Map back to original order
    adjusted_p_values = np.empty(m, dtype=float)
    adjusted_p_values[sorted_indices] = adjusted_monotone

    rejected = adjusted_p_values <= alpha
    return rejected, adjusted_p_values


# ---------------------------------------------------------------------------
# Aggregate per-trial layerwise distances
# ---------------------------------------------------------------------------


def aggregate_trial_distances(
    trial_distances: list[np.ndarray],
    *,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    seed: int = DEFAULT_SEED,
    ci: float = DEFAULT_CONFIDENCE_LEVEL,
) -> dict[str, Any]:
    """Aggregate per-trial layerwise distances with bootstrap CIs.

    For each trial the per-example distances are averaged to obtain a
    single layerwise mean.  Bootstrap confidence intervals and effect
    sizes (Cohen's d vs zero) are then computed across trial means.

    Parameters
    ----------
    trial_distances:
        List of arrays, each with shape ``[n_examples_in_trial, n_layers]``.
    n_bootstrap:
        Number of bootstrap resamples.
    seed:
        Random seed for reproducibility.
    ci:
        Confidence level for bootstrap interval.

    Returns
    -------
    dict
        Keys: ``mean``, ``ci_lower``, ``ci_upper`` (each ``[n_layers]``),
        ``trial_means`` (``[n_trials, n_layers]``), ``n_trials`` (int),
        ``effect_sizes`` (``[n_layers]`` -- Cohen's d vs zero).
    """
    if not trial_distances:
        raise ValueError("trial_distances must contain at least one trial")

    # Average within each trial -> [n_trials, n_layers]
    trial_means = np.array(
        [trial.mean(axis=0) for trial in trial_distances],
        dtype=float,
    )
    n_trials = trial_means.shape[0]

    mean, ci_lower, ci_upper = bootstrap_ci(
        trial_means, n_bootstrap=n_bootstrap, ci=ci, seed=seed
    )

    # Effect size vs zero: treat the null hypothesis as a group of zeros
    zeros = np.zeros_like(trial_means)
    effect_sizes = cohens_d(trial_means, zeros)

    return {
        "mean": mean,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "trial_means": trial_means,
        "n_trials": n_trials,
        "effect_sizes": effect_sizes,
    }
