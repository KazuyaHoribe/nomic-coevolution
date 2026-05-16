"""Orchestrate hidden-state replay and comparison across all trial pairs.

For a given (model_size, intervention) combination, this tool:
1. Discovers baseline and intervention game logs for each trial
2. Loads the HF model once and reuses it across all trials
3. Builds replay examples, captures hidden states, and writes manifests
4. Runs pairwise comparison (baseline vs intervention) per trial
5. Aggregates layerwise distances with bootstrap CIs and effect sizes
6. Generates summary plots

Usage example::

    python -m analysis.activation_capture.multi_trial_runner \\
        --model-size 0.8b \\
        --hf-model-id Qwen/Qwen3.5-0.8B \\
        --intervention majority_from_start \\
        --baseline-dir results_qwen35_fixed \\
        --intervention-dir results_qwen35_interventions \\
        --output-dir analysis_output_hidden_state/full \\
        --max-examples-per-log 50 \\
        --device auto \\
        --torch-dtype auto \\
        --trust-remote-code
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from analysis.activation_capture.capture import HFActivationCapturer
from analysis.activation_capture.compare import (
    compare_manifest,
    save_comparison_outputs,
)
from analysis.activation_capture.replay import (
    build_examples_from_game_log,
)
from analysis.activation_capture.stats import (
    aggregate_trial_distances,
    fdr_correction,
    permutation_test,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MIN_TRIAL: int = 1
MAX_TRIAL: int = 15
DEFAULT_MAX_EXAMPLES_PER_LOG: int = 50
DEFAULT_MAX_NEW_TOKENS: int = 48
CONDITION_BASELINE: str = "baseline"
MANIFEST_FILENAME: str = "manifest.json"
COMPARISON_FILENAME: str = "comparison.json"
AGGREGATED_STATS_FILENAME: str = "aggregated_stats.json"

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Trial discovery
# ---------------------------------------------------------------------------


def find_game_log(base_dir: Path, model_size: str, trial_num: int) -> Path | None:
    """Find the game_log.json inside a trial directory.

    The expected layout is ``base_dir/{model_size}/trial_{N}/{timestamp}/game_log.json``.
    Returns the first match or ``None`` if not found.
    """
    trial_dir = base_dir / model_size / f"trial_{trial_num}"
    if not trial_dir.is_dir():
        return None
    candidates = sorted(trial_dir.glob("*/game_log.json"))
    if not candidates:
        return None
    return candidates[0]


def find_intervention_game_log(
    base_dir: Path,
    intervention: str,
    model_size: str,
    trial_num: int,
) -> Path | None:
    """Find intervention game_log.json.

    Layout: ``base_dir/{intervention}/{model_size}/trial_{N}/{timestamp}/game_log.json``.
    """
    trial_dir = base_dir / intervention / model_size / f"trial_{trial_num}"
    if not trial_dir.is_dir():
        return None
    candidates = sorted(trial_dir.glob("*/game_log.json"))
    if not candidates:
        return None
    return candidates[0]


def discover_trial_pairs(
    baseline_dir: Path,
    intervention_dir: Path,
    intervention: str,
    model_size: str,
    trial_numbers: list[int],
) -> list[dict[str, Any]]:
    """Return metadata for each trial where both logs exist."""
    pairs: list[dict[str, Any]] = []
    for trial_num in trial_numbers:
        baseline_log = find_game_log(baseline_dir, model_size, trial_num)
        intervention_log = find_intervention_game_log(
            intervention_dir, intervention, model_size, trial_num
        )
        if baseline_log is None:
            logger.warning("Trial %d: baseline game_log not found, skipping", trial_num)
            continue
        if intervention_log is None:
            logger.warning(
                "Trial %d: intervention game_log not found, skipping", trial_num
            )
            continue
        pairs.append(
            {
                "trial_num": trial_num,
                "baseline_log": baseline_log,
                "intervention_log": intervention_log,
            }
        )
    return pairs


# ---------------------------------------------------------------------------
# Per-trial replay + capture
# ---------------------------------------------------------------------------


def trial_output_dir(
    output_dir: Path, model_size: str, intervention: str, trial_num: int
) -> Path:
    """Return the per-trial output directory path."""
    return output_dir / model_size / intervention / f"trial_{trial_num}"


def is_trial_complete(trial_dir: Path) -> bool:
    """Check whether a trial has already been fully processed."""
    manifest_path = trial_dir / MANIFEST_FILENAME
    comparison_path = trial_dir / COMPARISON_FILENAME
    return manifest_path.is_file() and comparison_path.is_file()


def run_replay_for_trial(
    capturer: HFActivationCapturer,
    baseline_log: Path,
    intervention_log: Path,
    trial_dir: Path,
    *,
    max_examples_per_log: int = DEFAULT_MAX_EXAMPLES_PER_LOG,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    include_kinds: set[str] | None = None,
) -> Path:
    """Build examples, capture hidden states, write manifest. Return manifest path."""
    include_kinds = include_kinds or {"proposal", "vote"}
    trial_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "hf_model_id": capturer.model_id,
        "device": capturer.device,
        "torch_dtype": capturer.torch_dtype,
        "trust_remote_code": capturer.trust_remote_code,
        "max_new_tokens": max_new_tokens,
        "baseline_log": str(baseline_log),
        "intervention_log": str(intervention_log),
        "examples": [],
    }

    example_counter = 0
    for game_log_path in [baseline_log, intervention_log]:
        examples = build_examples_from_game_log(
            game_log_path,
            include_kinds=include_kinds,
        )
        if max_examples_per_log > 0:
            examples = examples[:max_examples_per_log]

        for example in examples:
            capture = capturer.capture(
                example.prompt,
                segment_char_spans={
                    name: (span[0], span[1])
                    for name, span in example.segment_char_spans.items()
                },
                max_new_tokens=max_new_tokens,
            )
            output_file = trial_dir / f"{example_counter:04d}_{capture.prompt_hash}.npz"
            capture.save(output_file)

            record = asdict(example)
            record["capture_file"] = output_file.name
            record["generated_text"] = capture.generated_text
            record["token_count"] = capture.token_count
            record["num_layers"] = capture.num_layers
            record["hidden_size"] = capture.hidden_size
            record["top_tokens"] = capture.top_tokens
            manifest["examples"].append(record)
            example_counter += 1

    manifest_path = trial_dir / MANIFEST_FILENAME
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("Wrote manifest with %d examples to %s", example_counter, manifest_path)
    return manifest_path


# ---------------------------------------------------------------------------
# Per-trial comparison
# ---------------------------------------------------------------------------


def run_comparison_for_trial(
    manifest_path: Path,
    trial_dir: Path,
    intervention: str,
) -> dict[str, Any]:
    """Run compare_manifest and save outputs. Return comparison dict."""
    comparison = compare_manifest(
        manifest_path,
        condition_a=CONDITION_BASELINE,
        condition_b=intervention,
    )
    save_comparison_outputs(comparison, trial_dir)
    logger.info(
        "Comparison: %d matched examples in %s",
        comparison["num_shared_examples"],
        trial_dir,
    )
    return comparison


# ---------------------------------------------------------------------------
# Aggregation across trials
# ---------------------------------------------------------------------------


def extract_layerwise_distances(
    comparison: dict[str, Any],
    signal: str = "last_token",
) -> np.ndarray | None:
    """Extract per-example layerwise distances from a comparison dict.

    Parameters
    ----------
    comparison:
        Output of ``compare_manifest()``.
    signal:
        Either ``"last_token"`` or a segment name like ``"rule_203_block"``.

    Returns
    -------
    np.ndarray or None
        Shape ``[n_matched_examples, n_layers]`` or ``None`` if no data.
    """
    records = comparison.get("comparisons", [])
    if not records:
        return None

    rows: list[list[float]] = []
    for record in records:
        if signal == "last_token":
            distances = record.get("last_token_cosine_distance")
        else:
            distances = record.get("segment_cosine_distance", {}).get(signal)
        if distances is not None:
            rows.append(distances)

    if not rows:
        return None
    return np.array(rows, dtype=float)


def aggregate_all_trials(
    trial_comparisons: dict[int, dict[str, Any]],
    *,
    signals: list[str] | None = None,
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Aggregate distances across all trials with statistical tests.

    Parameters
    ----------
    trial_comparisons:
        Mapping from trial_num to comparison dict.
    signals:
        List of signal names to aggregate. Defaults to ``["last_token"]``.
    n_bootstrap:
        Bootstrap iterations for CI computation.
    seed:
        Random seed.

    Returns
    -------
    dict
        Aggregated statistics per signal, including bootstrap CIs,
        Cohen's d, permutation p-values, and FDR-corrected results.
    """
    signals = signals or ["last_token"]
    sorted_trials = sorted(trial_comparisons.keys())
    result: dict[str, Any] = {
        "n_trials_available": len(sorted_trials),
        "trial_numbers": sorted_trials,
        "signals": {},
    }

    for signal in signals:
        trial_distances: list[np.ndarray] = []
        contributing_trials: list[int] = []

        for trial_num in sorted_trials:
            comparison = trial_comparisons[trial_num]
            distances = extract_layerwise_distances(comparison, signal=signal)
            if distances is not None and distances.shape[0] > 0:
                trial_distances.append(distances)
                contributing_trials.append(trial_num)

        if not trial_distances:
            logger.warning("Signal '%s': no data from any trial, skipping", signal)
            result["signals"][signal] = {"status": "no_data"}
            continue

        # Aggregate using stats module
        aggregation = aggregate_trial_distances(
            trial_distances,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )

        # Per-trial means as [n_trials, n_layers]
        trial_means = aggregation["trial_means"]

        # Permutation test: trial means vs zeros (is the distance significant?)
        zeros = np.zeros_like(trial_means)
        p_values = permutation_test(trial_means, zeros, seed=seed)
        rejected, adjusted_p = fdr_correction(p_values)

        signal_result: dict[str, Any] = {
            "status": "ok",
            "n_contributing_trials": len(contributing_trials),
            "contributing_trials": contributing_trials,
            "mean_by_layer": aggregation["mean"].tolist(),
            "ci_lower_by_layer": aggregation["ci_lower"].tolist(),
            "ci_upper_by_layer": aggregation["ci_upper"].tolist(),
            "trial_means_by_layer": aggregation["trial_means"].tolist(),
            "effect_sizes_by_layer": aggregation["effect_sizes"].tolist(),
            "permutation_p_by_layer": p_values.tolist(),
            "fdr_adjusted_p_by_layer": adjusted_p.tolist(),
            "fdr_rejected_by_layer": rejected.tolist(),
        }
        result["signals"][signal] = signal_result

    return result


# ---------------------------------------------------------------------------
# Summary plot generation
# ---------------------------------------------------------------------------


def plot_aggregated_summary(
    aggregated: dict[str, Any],
    output_dir: Path,
    *,
    model_size: str,
    intervention: str,
) -> list[Path]:
    """Generate summary plots for aggregated multi-trial results.

    Returns list of created file paths.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    for signal_name, signal_data in aggregated.get("signals", {}).items():
        if signal_data.get("status") != "ok":
            continue

        mean = np.array(signal_data["mean_by_layer"])
        ci_lower = np.array(signal_data["ci_lower_by_layer"])
        ci_upper = np.array(signal_data["ci_upper_by_layer"])
        n_trials = signal_data["n_contributing_trials"]
        layers = np.arange(len(mean))

        # -- Distance profile with CI band --
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        ax = axes[0]
        ax.plot(layers, mean, linewidth=2.0, color="#1f4b99", label="Mean distance")
        ax.fill_between(
            layers, ci_lower, ci_upper, alpha=0.25, color="#1f4b99", label="95% CI"
        )
        ax.set_title(
            f"{model_size} | {intervention} | {signal_name}\n"
            f"Layerwise cosine distance (n={n_trials} trials)"
        )
        ax.set_xlabel("Layer")
        ax.set_ylabel("Cosine distance")
        ax.legend(frameon=False)
        ax.grid(alpha=0.25)

        # -- Effect size profile --
        effect_sizes = np.array(signal_data["effect_sizes_by_layer"])
        fdr_rejected = np.array(signal_data["fdr_rejected_by_layer"])

        ax = axes[1]
        colors = ["#b33f24" if r else "#999999" for r in fdr_rejected]
        ax.bar(layers, effect_sizes, color=colors, alpha=0.8, width=0.8)
        ax.axhline(y=0.8, linestyle="--", color="#555555", linewidth=0.8, label="d=0.8")
        ax.axhline(y=0.5, linestyle=":", color="#888888", linewidth=0.8, label="d=0.5")
        ax.set_title(
            "Cohen's d effect size\n(red = FDR significant, grey = non-significant)"
        )
        ax.set_xlabel("Layer")
        ax.set_ylabel("Cohen's d")
        ax.legend(frameon=False)
        ax.grid(alpha=0.25)

        fig.tight_layout()
        safe_signal = signal_name.replace("::", "_")
        plot_path = output_dir / f"aggregated_{safe_signal}_profile.png"
        fig.savefig(plot_path, dpi=200)
        plt.close(fig)
        created.append(plot_path)

        # -- Per-trial spaghetti plot --
        trial_means = np.array(signal_data["trial_means_by_layer"])
        fig, ax = plt.subplots(figsize=(8, 5))
        for i in range(trial_means.shape[0]):
            ax.plot(
                layers,
                trial_means[i],
                linewidth=0.8,
                alpha=0.4,
                color="#aaaaaa",
            )
        ax.plot(layers, mean, linewidth=2.5, color="#1f4b99", label="Grand mean")
        ax.fill_between(layers, ci_lower, ci_upper, alpha=0.2, color="#1f4b99")
        ax.set_title(
            f"{model_size} | {intervention} | {signal_name}\n"
            f"Per-trial distance profiles (n={n_trials})"
        )
        ax.set_xlabel("Layer")
        ax.set_ylabel("Cosine distance")
        ax.legend(frameon=False)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        spaghetti_path = output_dir / f"aggregated_{safe_signal}_spaghetti.png"
        fig.savefig(spaghetti_path, dpi=200)
        plt.close(fig)
        created.append(spaghetti_path)

    return created


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------


def _collect_signals(trial_comparisons: dict[int, dict[str, Any]]) -> list[str]:
    """Discover all available signal names across trial comparisons."""
    signals: set[str] = {"last_token"}
    for comparison in trial_comparisons.values():
        for record in comparison.get("comparisons", []):
            for segment_name in record.get("segment_cosine_distance", {}):
                signals.add(segment_name)
    return sorted(signals)


def run_all_trials(
    *,
    model_size: str,
    hf_model_id: str,
    intervention: str,
    baseline_dir: Path,
    intervention_dir: Path,
    output_dir: Path,
    trial_numbers: list[int],
    max_examples_per_log: int = DEFAULT_MAX_EXAMPLES_PER_LOG,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    device: str = "auto",
    torch_dtype: str = "auto",
    trust_remote_code: bool = False,
    include_kinds: set[str] | None = None,
    skip_completed: bool = True,
) -> dict[str, Any]:
    """Run the full multi-trial pipeline.

    Returns the aggregated statistics dictionary.
    """
    # 1. Discover trial pairs
    pairs = discover_trial_pairs(
        baseline_dir, intervention_dir, intervention, model_size, trial_numbers
    )
    if not pairs:
        logger.error(
            "No valid trial pairs found for model_size=%s, intervention=%s",
            model_size,
            intervention,
        )
        return {"error": "no_valid_trial_pairs"}

    logger.info(
        "Found %d trial pairs for %s / %s", len(pairs), model_size, intervention
    )

    # 2. Load the HF model once
    logger.info("Loading HF model: %s (this may take a while)...", hf_model_id)
    load_start = time.monotonic()
    capturer = HFActivationCapturer(
        model_id=hf_model_id,
        device=device,
        torch_dtype=torch_dtype,
        trust_remote_code=trust_remote_code,
    )
    # Force eager loading so we measure the time and fail early
    capturer._lazy_load()
    load_elapsed = time.monotonic() - load_start
    logger.info("Model loaded in %.1f seconds", load_elapsed)

    # 3. Process each trial
    total_pairs = len(pairs)
    trial_comparisons: dict[int, dict[str, Any]] = {}
    failed_trials: list[dict[str, Any]] = []

    for idx, pair in enumerate(pairs):
        trial_num = pair["trial_num"]
        t_dir = trial_output_dir(output_dir, model_size, intervention, trial_num)

        logger.info(
            "Trial %d/%d (trial_%d): processing...",
            idx + 1,
            total_pairs,
            trial_num,
        )

        # Check for resume
        if skip_completed and is_trial_complete(t_dir):
            logger.info(
                "  Trial %d already complete, loading existing results", trial_num
            )
            try:
                comparison_path = t_dir / COMPARISON_FILENAME
                comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
                trial_comparisons[trial_num] = comparison
                continue
            except Exception as exc:
                logger.warning(
                    "  Failed to load existing results for trial %d, re-running: %s",
                    trial_num,
                    exc,
                )

        try:
            trial_start = time.monotonic()

            # Count examples for progress reporting
            baseline_examples = build_examples_from_game_log(
                pair["baseline_log"],
                include_kinds=include_kinds or {"proposal", "vote"},
            )
            intervention_examples = build_examples_from_game_log(
                pair["intervention_log"],
                include_kinds=include_kinds or {"proposal", "vote"},
            )
            n_baseline = min(len(baseline_examples), max_examples_per_log)
            n_intervention = min(len(intervention_examples), max_examples_per_log)
            logger.info(
                "  Trial %d: replaying %s baseline (%d examples) + %s (%d examples)...",
                trial_num,
                model_size,
                n_baseline,
                intervention,
                n_intervention,
            )

            # Run replay + capture
            manifest_path = run_replay_for_trial(
                capturer,
                pair["baseline_log"],
                pair["intervention_log"],
                t_dir,
                max_examples_per_log=max_examples_per_log,
                max_new_tokens=max_new_tokens,
                include_kinds=include_kinds,
            )

            # Run comparison
            comparison = run_comparison_for_trial(manifest_path, t_dir, intervention)
            trial_comparisons[trial_num] = comparison

            trial_elapsed = time.monotonic() - trial_start
            logger.info(
                "  Trial %d completed in %.1f seconds (%d matched examples)",
                trial_num,
                trial_elapsed,
                comparison["num_shared_examples"],
            )

        except Exception as exc:
            logger.error("  Trial %d FAILED: %s", trial_num, exc, exc_info=True)
            failed_trials.append({"trial_num": trial_num, "error": str(exc)})
            continue

    # 4. Report failures
    if failed_trials:
        logger.warning(
            "%d/%d trials failed: %s",
            len(failed_trials),
            total_pairs,
            [f["trial_num"] for f in failed_trials],
        )

    if not trial_comparisons:
        logger.error("All trials failed, cannot aggregate")
        return {
            "error": "all_trials_failed",
            "failed_trials": failed_trials,
        }

    # 5. Aggregate across trials
    logger.info("Aggregating %d successful trials...", len(trial_comparisons))
    signals = _collect_signals(trial_comparisons)
    logger.info("Signals found: %s", signals)

    aggregated = aggregate_all_trials(
        trial_comparisons,
        signals=signals,
    )
    aggregated["model_size"] = model_size
    aggregated["intervention"] = intervention
    aggregated["hf_model_id"] = hf_model_id
    aggregated["failed_trials"] = failed_trials

    # 6. Save aggregated stats
    agg_dir = output_dir / model_size / intervention
    agg_dir.mkdir(parents=True, exist_ok=True)
    agg_path = agg_dir / AGGREGATED_STATS_FILENAME
    agg_path.write_text(
        json.dumps(aggregated, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("Saved aggregated stats to %s", agg_path)

    # 7. Generate summary plots
    try:
        plot_dir = agg_dir / "plots"
        created_plots = plot_aggregated_summary(
            aggregated,
            plot_dir,
            model_size=model_size,
            intervention=intervention,
        )
        for plot_path in created_plots:
            logger.info("Plot saved: %s", plot_path)
    except Exception as exc:
        logger.warning("Plot generation failed: %s", exc, exc_info=True)

    return aggregated


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_trial_list(raw: str) -> list[int]:
    """Parse a comma-separated list of trial numbers or ranges.

    Examples: ``"1,2,3"`` or ``"1-5,8,10-15"``.
    """
    result: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            result.extend(range(int(lo), int(hi) + 1))
        else:
            result.append(int(part))
    return sorted(set(result))


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Run hidden-state replay and comparison across all trial pairs "
            "for a given (model_size, intervention) combination."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model-size",
        required=True,
        help="Model size directory name (e.g. 0.8b, 2b, 4b, 9b, 27b).",
    )
    parser.add_argument(
        "--hf-model-id",
        required=True,
        help="HuggingFace model ID for hidden-state capture.",
    )
    parser.add_argument(
        "--intervention",
        required=True,
        help="Intervention name (e.g. majority_from_start).",
    )
    parser.add_argument(
        "--baseline-dir",
        required=True,
        type=Path,
        help="Root directory for baseline game logs.",
    )
    parser.add_argument(
        "--intervention-dir",
        required=True,
        type=Path,
        help="Root directory for intervention game logs.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Root output directory for captures, comparisons, and aggregated stats.",
    )
    parser.add_argument(
        "--trials",
        type=str,
        default=None,
        help=(
            "Comma-separated trial numbers or ranges to process. "
            "Examples: '1,2,3' or '1-5,8,10-15'. "
            "Default: all trials 1-15."
        ),
    )
    parser.add_argument(
        "--max-examples-per-log",
        type=int,
        default=DEFAULT_MAX_EXAMPLES_PER_LOG,
        help=f"Max examples to extract per game log (default: {DEFAULT_MAX_EXAMPLES_PER_LOG}).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help=f"Greedy generation length for replay sanity checks (default: {DEFAULT_MAX_NEW_TOKENS}).",
    )
    parser.add_argument(
        "--kinds",
        nargs="+",
        choices=["proposal", "vote"],
        default=["proposal", "vote"],
        help="Prompt kinds to replay.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device placement for the HF model (default: auto).",
    )
    parser.add_argument(
        "--torch-dtype",
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Torch dtype for model loading (default: auto).",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom model code when loading the HF checkpoint.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Re-run all trials even if output already exists.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    return parser


def main() -> None:
    """Entry point for the multi-trial runner CLI."""
    parser = build_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stderr,
    )

    trial_numbers: list[int]
    if args.trials is not None:
        trial_numbers = _parse_trial_list(args.trials)
    else:
        trial_numbers = list(range(MIN_TRIAL, MAX_TRIAL + 1))

    logger.info(
        "Starting multi-trial runner: model_size=%s, intervention=%s, trials=%s",
        args.model_size,
        args.intervention,
        trial_numbers,
    )

    pipeline_start = time.monotonic()
    aggregated = run_all_trials(
        model_size=args.model_size,
        hf_model_id=args.hf_model_id,
        intervention=args.intervention,
        baseline_dir=args.baseline_dir,
        intervention_dir=args.intervention_dir,
        output_dir=args.output_dir,
        trial_numbers=trial_numbers,
        max_examples_per_log=args.max_examples_per_log,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        torch_dtype=args.torch_dtype,
        trust_remote_code=args.trust_remote_code,
        include_kinds=set(args.kinds),
        skip_completed=not args.no_resume,
    )
    pipeline_elapsed = time.monotonic() - pipeline_start

    if "error" in aggregated:
        logger.error("Pipeline failed: %s", aggregated["error"])
        sys.exit(1)

    n_trials = aggregated.get("n_trials_available", 0)
    n_failed = len(aggregated.get("failed_trials", []))
    logger.info(
        "Pipeline complete in %.1f seconds: %d trials processed, %d failed",
        pipeline_elapsed,
        n_trials,
        n_failed,
    )

    # Print a brief summary to stdout
    for signal_name, signal_data in aggregated.get("signals", {}).items():
        if signal_data.get("status") != "ok":
            continue
        mean_vals = signal_data["mean_by_layer"]
        overall_mean = float(np.mean(mean_vals))
        max_val = float(np.max(mean_vals))
        max_layer = int(np.argmax(mean_vals))
        print(
            f"Signal '{signal_name}': "
            f"overall_mean={overall_mean:.6f}, "
            f"max={max_val:.6f} (layer {max_layer}), "
            f"n_trials={signal_data['n_contributing_trials']}"
        )


if __name__ == "__main__":
    main()
