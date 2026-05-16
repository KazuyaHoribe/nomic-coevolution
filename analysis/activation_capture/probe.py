"""Linear probing of per-layer hidden states for behavioral prediction.

Trains logistic regression probes on captured hidden states to predict
behavioural variables (vote outcome, adoption, experimental condition)
from each transformer layer independently.
"""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_N_FOLDS: int = 5
DEFAULT_N_BOOTSTRAP: int = 1000
DEFAULT_SEED: int = 42
DEFAULT_MAX_ITER: int = 1000
DEFAULT_SOLVER: str = "lbfgs"
BOOTSTRAP_CI_LEVEL: float = 0.95

# Minimum number of samples required per class for meaningful probing.
MIN_SAMPLES_PER_CLASS: int = 2


# ---------------------------------------------------------------------------
# ProbeResult dataclass
# ---------------------------------------------------------------------------


@dataclass
class ProbeResult:
    """Evaluation result for a single-layer linear probe."""

    layer: int
    accuracy: float
    accuracy_std: float
    accuracy_ci_lower: float
    accuracy_ci_upper: float
    auc: float
    n_samples: int
    baseline_accuracy: float
    coefficients: np.ndarray | None


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------


def load_probe_dataset(
    manifest_path: str | Path,
    target: str,
    representation: str,
    filter_kind: str | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load features and labels from a replay manifest and its npz files.

    Parameters
    ----------
    manifest_path:
        Path to the manifest.json produced by the replay pipeline.
    target:
        Label to predict. One of ``"observed_vote"``, ``"adopted"``,
        or ``"condition"``.
    representation:
        Hidden-state signal to use as features.
        ``"last_token"`` for the last input token's hidden state, or
        ``"segment::<name>"`` for mean-pooled segment hidden states.
    filter_kind:
        Optional filter to keep only ``"proposal"`` or ``"vote"`` examples.

    Returns
    -------
    X : np.ndarray
        Feature matrix of shape ``[n_examples, num_layers, hidden_size]``.
    y : np.ndarray
        Integer label array of shape ``[n_examples]``.
    label_names : list[str]
        Human-readable label for each class index.
    """
    manifest_file = Path(manifest_path)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    example_dir = manifest_file.parent

    # Determine the npz key to load.
    if representation == "last_token":
        npz_key = "last_token_by_layer"
    elif representation.startswith("segment::"):
        segment_name = representation.split("::", 1)[1]
        npz_key = f"segment_mean::{segment_name}"
    else:
        raise ValueError(
            f"Unknown representation '{representation}'. "
            "Expected 'last_token' or 'segment::<name>'."
        )

    # Force vote-only filtering for observed_vote target.
    if target == "observed_vote" and filter_kind is None:
        filter_kind = "vote"

    # Build label mapping.
    label_to_index, label_names = _build_label_map(
        manifest["examples"], target, filter_kind
    )

    features: list[np.ndarray] = []
    labels: list[int] = []

    for example in manifest["examples"]:
        # Apply kind filter.
        if filter_kind is not None and example["kind"] != filter_kind:
            continue

        # Extract raw target value.
        raw_value = _extract_target_value(example, target)
        if raw_value is None:
            continue

        label_key = _normalise_label_key(raw_value)
        if label_key not in label_to_index:
            continue

        # Load npz file.
        capture_path = example_dir / example["capture_file"]
        if not capture_path.exists():
            logger.warning("Missing capture file: %s — skipping.", capture_path)
            continue

        npz = np.load(capture_path, allow_pickle=False)
        if npz_key not in npz:
            logger.warning(
                "Key '%s' not found in %s — skipping.", npz_key, capture_path
            )
            continue

        hidden_states = npz[npz_key]  # shape [num_layers, hidden_size]
        features.append(hidden_states)
        labels.append(label_to_index[label_key])

    if not features:
        raise ValueError(
            f"No valid examples found for target='{target}', "
            f"representation='{representation}', filter_kind='{filter_kind}'."
        )

    x_array = np.stack(features, axis=0)  # [n_examples, num_layers, hidden_size]
    y_array = np.array(labels, dtype=int)
    return x_array, y_array, label_names


def _extract_target_value(example: dict[str, Any], target: str) -> Any:
    """Pull the raw label value from an example record, or None if absent."""
    if target == "observed_vote":
        return example.get("observed_vote")
    if target == "adopted":
        return example.get("adopted")
    if target == "condition":
        return example.get("condition")
    raise ValueError(f"Unknown target '{target}'.")


def _normalise_label_key(value: Any) -> str:
    """Convert a raw label value to a canonical string key."""
    if isinstance(value, bool):
        return str(value)
    return str(value)


def _build_label_map(
    examples: list[dict[str, Any]],
    target: str,
    filter_kind: str | None,
) -> tuple[dict[str, int], list[str]]:
    """Scan all examples to discover the unique labels and build a stable map."""
    raw_values: set[str] = set()
    for example in examples:
        if filter_kind is not None and example["kind"] != filter_kind:
            continue
        raw = _extract_target_value(example, target)
        if raw is None:
            continue
        raw_values.add(_normalise_label_key(raw))

    sorted_labels = sorted(raw_values)
    label_to_index = {label: idx for idx, label in enumerate(sorted_labels)}
    return label_to_index, sorted_labels


# ---------------------------------------------------------------------------
# Layer-wise probe training
# ---------------------------------------------------------------------------


def train_layerwise_probes(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_folds: int = DEFAULT_N_FOLDS,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> list[ProbeResult]:
    """Train an independent logistic regression probe at each layer.

    Parameters
    ----------
    x:
        Feature array of shape ``[n_examples, num_layers, hidden_size]``.
    y:
        Integer label array of shape ``[n_examples]``.
    n_folds:
        Number of folds for stratified k-fold cross-validation.
    n_bootstrap:
        Number of bootstrap resamples for confidence intervals on mean
        CV accuracy.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    list[ProbeResult]
        One result per layer.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    n_examples, num_layers, _hidden_size = x.shape
    n_classes = len(np.unique(y))
    is_binary = n_classes == 2

    # Baseline: majority class proportion.
    class_counts = np.bincount(y)
    baseline_accuracy = float(class_counts.max()) / n_examples

    # Adjust n_folds if there are too few samples in any class.
    min_class_count = int(class_counts.min())
    effective_folds = min(n_folds, min_class_count)
    if effective_folds < 2:
        logger.warning(
            "Too few samples per class (min=%d) for cross-validation. "
            "Training on full data without CV.",
            min_class_count,
        )
        return _train_full_data_only(
            x, y, baseline_accuracy=baseline_accuracy, seed=seed
        )

    skf = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=seed)

    results: list[ProbeResult] = []

    for layer_idx in range(num_layers):
        x_layer = x[:, layer_idx, :]  # [n_examples, hidden_size]

        fold_accuracies: list[float] = []
        fold_aucs: list[float] = []

        for train_idx, test_idx in skf.split(x_layer, y):
            x_train, x_test = x_layer[train_idx], x_layer[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            scaler = StandardScaler()
            x_train_scaled = scaler.fit_transform(x_train)
            x_test_scaled = scaler.transform(x_test)

            clf = LogisticRegression(
                max_iter=DEFAULT_MAX_ITER,
                solver=DEFAULT_SOLVER,
                random_state=seed,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf.fit(x_train_scaled, y_train)

            fold_acc = float(clf.score(x_test_scaled, y_test))
            fold_accuracies.append(fold_acc)

            # AUC: only for binary with both classes in test set.
            if is_binary and len(np.unique(y_test)) == 2:
                y_prob = clf.predict_proba(x_test_scaled)[:, 1]
                fold_auc = float(roc_auc_score(y_test, y_prob))
            else:
                fold_auc = float("nan")
            fold_aucs.append(fold_auc)

        # Aggregate CV metrics.
        acc_array = np.array(fold_accuracies)
        mean_acc = float(acc_array.mean())
        std_acc = float(acc_array.std(ddof=1)) if len(acc_array) > 1 else 0.0

        # Bootstrap CI on the mean CV accuracy.
        ci_lower, ci_upper = _bootstrap_mean_ci(
            acc_array, n_bootstrap=n_bootstrap, seed=seed
        )

        auc_array = np.array(fold_aucs)
        valid_aucs = auc_array[~np.isnan(auc_array)]
        mean_auc = float(valid_aucs.mean()) if len(valid_aucs) > 0 else float("nan")

        # Fit on full data for coefficients.
        scaler_full = StandardScaler()
        x_layer_scaled = scaler_full.fit_transform(x_layer)
        clf_full = LogisticRegression(
            max_iter=DEFAULT_MAX_ITER,
            solver=DEFAULT_SOLVER,
            random_state=seed,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf_full.fit(x_layer_scaled, y)

        coefficients = (
            clf_full.coef_[0] if is_binary else None
        )  # shape [hidden_size] for binary

        results.append(
            ProbeResult(
                layer=layer_idx,
                accuracy=mean_acc,
                accuracy_std=std_acc,
                accuracy_ci_lower=ci_lower,
                accuracy_ci_upper=ci_upper,
                auc=mean_auc,
                n_samples=n_examples,
                baseline_accuracy=baseline_accuracy,
                coefficients=coefficients,
            )
        )

    return results


def _train_full_data_only(
    x: np.ndarray,
    y: np.ndarray,
    *,
    baseline_accuracy: float,
    seed: int,
) -> list[ProbeResult]:
    """Fallback: train on full data without CV when samples are too sparse."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    n_examples, num_layers, _hidden_size = x.shape
    n_classes = len(np.unique(y))
    is_binary = n_classes == 2

    results: list[ProbeResult] = []
    for layer_idx in range(num_layers):
        x_layer = x[:, layer_idx, :]
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x_layer)

        clf = LogisticRegression(
            max_iter=DEFAULT_MAX_ITER,
            solver=DEFAULT_SOLVER,
            random_state=seed,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(x_scaled, y)

        train_acc = float(clf.score(x_scaled, y))
        coefficients = clf.coef_[0] if is_binary else None

        results.append(
            ProbeResult(
                layer=layer_idx,
                accuracy=train_acc,
                accuracy_std=0.0,
                accuracy_ci_lower=train_acc,
                accuracy_ci_upper=train_acc,
                auc=float("nan"),
                n_samples=n_examples,
                baseline_accuracy=baseline_accuracy,
                coefficients=coefficients,
            )
        )

    return results


def _bootstrap_mean_ci(
    values: np.ndarray,
    *,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    ci: float = BOOTSTRAP_CI_LEVEL,
) -> tuple[float, float]:
    """Bootstrap confidence interval for the mean of a 1-D array.

    Parameters
    ----------
    values:
        1-D array of fold accuracy values.
    n_bootstrap:
        Number of bootstrap resamples.
    seed:
        Random seed.
    ci:
        Confidence level.

    Returns
    -------
    tuple of (ci_lower, ci_upper)
    """
    n = len(values)
    if n <= 1:
        v = float(values[0]) if n == 1 else 0.0
        return v, v

    rng = np.random.default_rng(seed)
    bootstrap_means = np.array(
        [values[rng.integers(0, n, size=n)].mean() for _ in range(n_bootstrap)],
        dtype=float,
    )

    alpha = 1.0 - ci
    lower_pct = 100.0 * (alpha / 2.0)
    upper_pct = 100.0 * (1.0 - alpha / 2.0)
    return float(np.percentile(bootstrap_means, lower_pct)), float(
        np.percentile(bootstrap_means, upper_pct)
    )


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_probe_results(
    results: list[ProbeResult],
    target: str,
    output_path: str | Path,
) -> Path:
    """Plot probe accuracy vs layer with confidence band and baseline.

    Parameters
    ----------
    results:
        List of ProbeResult, one per layer (expected in layer order).
    target:
        Name of the predicted target (used in title).
    output_path:
        File path for the saved figure.

    Returns
    -------
    Path
        The path where the figure was saved.
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    layers = [r.layer for r in results]
    accuracies = [r.accuracy for r in results]
    ci_lower = [r.accuracy_ci_lower for r in results]
    ci_upper = [r.accuracy_ci_upper for r in results]
    baseline = results[0].baseline_accuracy if results else 0.5

    fig, ax = plt.subplots(figsize=(9, 5))

    # Confidence band.
    ax.fill_between(
        layers,
        ci_lower,
        ci_upper,
        alpha=0.2,
        color="#1f4b99",
        label="95% CI",
    )

    # Accuracy line.
    ax.plot(
        layers,
        accuracies,
        linewidth=2.0,
        color="#1f4b99",
        marker="o",
        markersize=3,
        label="CV accuracy",
    )

    # Baseline.
    ax.axhline(
        y=baseline,
        linestyle="--",
        linewidth=1.5,
        color="#b33f24",
        label=f"Majority baseline ({baseline:.2f})",
    )

    ax.set_title(f"Linear probe accuracy: {target}")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(output_file, dpi=200)
    plt.close(fig)

    return output_file


# ---------------------------------------------------------------------------
# Results serialisation
# ---------------------------------------------------------------------------


def save_probe_results(
    results: list[ProbeResult],
    output_dir: str | Path,
    *,
    target: str,
    representation: str,
) -> Path:
    """Save probe results to a JSON file.

    Coefficients are excluded (too large for JSON); save separately
    with ``save_probe_coefficients`` if needed.

    Returns
    -------
    Path
        The path to the written JSON file.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "target": target,
        "representation": representation,
        "n_layers": len(results),
        "n_samples": results[0].n_samples if results else 0,
        "baseline_accuracy": results[0].baseline_accuracy if results else 0.0,
        "layers": [],
    }
    for result in results:
        payload["layers"].append(
            {
                "layer": result.layer,
                "accuracy": result.accuracy,
                "accuracy_std": result.accuracy_std,
                "accuracy_ci_lower": result.accuracy_ci_lower,
                "accuracy_ci_upper": result.accuracy_ci_upper,
                "auc": result.auc if not np.isnan(result.auc) else None,
                "n_samples": result.n_samples,
                "baseline_accuracy": result.baseline_accuracy,
            }
        )

    json_path = output_path / "probe_results.json"
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return json_path


def save_probe_coefficients(
    results: list[ProbeResult],
    output_dir: str | Path,
) -> Path | None:
    """Save probe coefficients (full-data fit) to a compressed npz file.

    Returns None if no results have coefficients.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    coeff_layers: dict[str, np.ndarray] = {}
    for result in results:
        if result.coefficients is not None:
            coeff_layers[f"layer_{result.layer}"] = result.coefficients

    if not coeff_layers:
        return None

    npz_path = output_path / "probe_coefficients.npz"
    np.savez_compressed(npz_path, **coeff_layers)
    return npz_path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Command-line interface for linear probing of hidden states."""
    parser = argparse.ArgumentParser(
        description="Train layer-wise linear probes on captured hidden states."
    )
    parser.add_argument(
        "--manifest",
        required=True,
        help="Path to the replay manifest.json.",
    )
    parser.add_argument(
        "--target",
        required=True,
        choices=["observed_vote", "adopted", "condition"],
        help="Behavioural variable to predict.",
    )
    parser.add_argument(
        "--representation",
        required=True,
        help=(
            "Hidden-state signal to use. "
            "'last_token' or 'segment::<name>' (e.g. 'segment::rule_203_block')."
        ),
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for probe outputs (JSON, plots, coefficients).",
    )
    parser.add_argument(
        "--filter-kind",
        choices=["proposal", "vote"],
        default=None,
        help="Optional filter to keep only proposal or vote examples.",
    )
    parser.add_argument(
        "--n-folds",
        type=int,
        default=DEFAULT_N_FOLDS,
        help=f"Number of stratified CV folds (default: {DEFAULT_N_FOLDS}).",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=DEFAULT_N_BOOTSTRAP,
        help=f"Number of bootstrap resamples for CI (default: {DEFAULT_N_BOOTSTRAP}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed (default: {DEFAULT_SEED}).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    logger.info(
        "Loading dataset: target=%s, representation=%s, filter_kind=%s",
        args.target,
        args.representation,
        args.filter_kind,
    )
    x, y, label_names = load_probe_dataset(
        manifest_path=args.manifest,
        target=args.target,
        representation=args.representation,
        filter_kind=args.filter_kind,
    )
    logger.info(
        "Loaded %d examples, %d layers, %d hidden dims, %d classes (%s)",
        x.shape[0],
        x.shape[1],
        x.shape[2],
        len(label_names),
        ", ".join(label_names),
    )

    logger.info("Training layer-wise probes with %d-fold CV...", args.n_folds)
    results = train_layerwise_probes(
        x,
        y,
        n_folds=args.n_folds,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )

    # Find the best layer.
    best = max(results, key=lambda r: r.accuracy)
    logger.info(
        "Best layer: %d  accuracy=%.4f  AUC=%.4f  (baseline=%.4f)",
        best.layer,
        best.accuracy,
        best.auc,
        best.baseline_accuracy,
    )

    # Save outputs.
    output_dir = Path(args.output_dir)

    json_path = save_probe_results(
        results, output_dir, target=args.target, representation=args.representation
    )
    logger.info("Saved probe results to %s", json_path)

    plot_path = plot_probe_results(
        results, args.target, output_dir / "probe_accuracy_by_layer.png"
    )
    logger.info("Saved accuracy plot to %s", plot_path)

    coeff_path = save_probe_coefficients(results, output_dir)
    if coeff_path is not None:
        logger.info("Saved coefficients to %s", coeff_path)

    print(f"Probe complete: {x.shape[0]} examples, {x.shape[1]} layers")
    print(f"Best layer: {best.layer} (accuracy={best.accuracy:.4f})")
    print(f"Outputs written to {output_dir}")


if __name__ == "__main__":
    main()
