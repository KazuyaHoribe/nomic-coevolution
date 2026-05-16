"""CLI entry point for meta-level rule change analysis.

Usage:
    python -m analysis.run_analysis --data-dirs dir1/ dir2/ [--output-dir analysis_output/]

Loads simulation results from specified directories, computes aggregate,
temporal, and quality statistics, generates publication-quality plots,
and saves a detailed JSON report alongside a summary CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

from analysis.data_loading.unified import load_all_simulations
from analysis.pipeline.aggregate import ModelStats, compute_model_stats, compute_summary_table
from analysis.pipeline.quality import QualityStats, compute_quality_stats
from analysis.pipeline.temporal import TemporalStats, compute_temporal_stats
from analysis.visualization.plots import generate_all_plots

logger = logging.getLogger(__name__)


def _configure_logging(verbose: bool) -> None:
    """Configure root logger based on verbosity flag."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _print_summary_table(summary_rows: list[dict]) -> None:
    """Print a formatted summary table to stdout."""
    if not summary_rows:
        print("No data to display.")
        return

    # Define columns and widths
    columns = [
        ("model_name", "Model", 30),
        ("model_size", "Size", 8),
        ("provider", "Provider", 12),
        ("num_simulations", "Sims", 6),
        ("total_proposals", "Props", 7),
        ("meta_ratio", "Meta%", 8),
        ("avg_meta_level", "AvgLvl", 8),
        ("level_0_count", "L0", 5),
        ("level_1_count", "L1", 5),
        ("level_2_count", "L2", 5),
        ("level_3_count", "L3", 5),
    ]

    # Print header
    header = " | ".join(label.ljust(width) for _, label, width in columns)
    separator = "-+-".join("-" * width for _, _, width in columns)
    print(f"\n{header}")
    print(separator)

    # Print rows
    for row in summary_rows:
        parts = []
        for key, _, width in columns:
            value = row.get(key, "")
            if isinstance(value, float):
                formatted = f"{value:.4f}"
            elif value is None:
                formatted = "-"
            else:
                formatted = str(value)
            parts.append(formatted.ljust(width))
        print(" | ".join(parts))

    print()


def _save_summary_csv(
    summary_rows: list[dict],
    output_dir: Path,
) -> None:
    """Save summary table as CSV."""
    if not summary_rows:
        return

    csv_path = output_dir / "summary.csv"
    fieldnames = list(summary_rows[0].keys())

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    logger.info("Summary CSV saved: %s", csv_path)


def _build_detailed_report(
    model_stats: list[ModelStats],
    temporal_stats: list[TemporalStats],
    quality_stats: list[QualityStats],
) -> dict:
    """Build a detailed JSON-serializable report from all statistics.

    Returns:
        A dict containing the full analysis results.
    """
    report: dict = {
        "num_models": len(model_stats),
        "models": {},
    }

    # Index temporal and quality stats by model_name for lookup
    temporal_by_model: dict[str, TemporalStats] = {
        t.model_name: t for t in temporal_stats
    }
    quality_by_model: dict[str, QualityStats] = {
        q.model_name: q for q in quality_stats
    }

    for ms in model_stats:
        model_report: dict = {
            "model_size": ms.model_size,
            "provider": ms.provider,
            "num_simulations": ms.num_simulations,
            "total_proposals": ms.total_proposals,
            "meta_ratio": round(ms.meta_ratio, 4),
            "avg_meta_level": round(ms.avg_meta_level, 4),
            "level_distribution": {
                str(k): v for k, v in sorted(ms.level_distribution.items())
            },
            "change_type_distribution": dict(
                sorted(ms.change_type_distribution.items())
            ),
            "adoption_by_level": {
                str(k): {"adopted": v[0], "total": v[1]}
                for k, v in sorted(ms.adoption_by_level.items())
            },
            "top_rule_targets": dict(
                sorted(
                    ms.rule_targets.items(),
                    key=lambda item: item[1],
                    reverse=True,
                )[:10]
            ),
        }

        # Add temporal info if available
        ts = temporal_by_model.get(ms.model_name)
        if ts is not None:
            model_report["temporal"] = {
                "first_meta_turn": ts.first_meta_turn,
                "phase_stats": {
                    phase: {str(k): v for k, v in sorted(levels.items())}
                    for phase, levels in ts.phase_stats.items()
                },
            }

        # Add quality info if available
        qs = quality_by_model.get(ms.model_name)
        if qs is not None:
            model_report["quality"] = {
                "adoption_rate_by_level": {
                    str(k): round(v, 4)
                    for k, v in sorted(qs.adoption_rate_by_level.items())
                },
                "score_delta_by_level": {
                    str(k): round(v, 4)
                    for k, v in sorted(qs.score_delta_by_level.items())
                },
            }

        report["models"][ms.model_name] = model_report

    return report


def _save_detailed_report(
    report: dict,
    output_dir: Path,
) -> None:
    """Save detailed JSON report."""
    json_path = output_dir / "detailed_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    logger.info("Detailed JSON report saved: %s", json_path)


def main() -> None:
    """Run the meta-level rule change analysis pipeline."""
    parser = argparse.ArgumentParser(
        description="Meta-level rule change analysis for Nomic simulations",
    )
    parser.add_argument(
        "--data-dirs",
        nargs="+",
        required=True,
        help="Directories containing simulation results",
    )
    parser.add_argument(
        "--output-dir",
        default="analysis_output",
        help="Output directory for results (default: analysis_output)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose (DEBUG) logging",
    )
    parser.add_argument(
        "--enable-semantic",
        action="store_true",
        help="Enable LLM semantic classification",
    )
    parser.add_argument(
        "--semantic-provider",
        default="anthropic",
        choices=["anthropic", "openai"],
        help="Provider for semantic classification (default: anthropic)",
    )
    parser.add_argument(
        "--semantic-model",
        default=None,
        help="Model for semantic classification",
    )
    parser.add_argument(
        "--semantic-cache",
        default="analysis_output/semantic_cache.json",
        help="Cache path for semantic classifications",
    )
    args = parser.parse_args()

    _configure_logging(args.verbose)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Step 1: Load all simulations ---
    logger.info("Loading simulations from: %s", args.data_dirs)
    simulations = load_all_simulations(args.data_dirs)

    if not simulations:
        logger.error("No simulations found. Check --data-dirs paths.")
        sys.exit(1)

    logger.info(
        "Loaded %d simulations with %d total proposals",
        len(simulations),
        sum(len(s.proposals) for s in simulations),
    )

    # --- Step 2: Compute statistics ---
    logger.info("Computing model statistics...")
    model_stats = compute_model_stats(simulations)

    logger.info("Computing temporal statistics...")
    temporal_stats = compute_temporal_stats(simulations)

    logger.info("Computing quality statistics...")
    quality_stats = compute_quality_stats(simulations)

    # --- Step 3: Print summary table to stdout ---
    summary_rows = compute_summary_table(model_stats)
    _print_summary_table(summary_rows)

    # --- Step 4: Save summary CSV ---
    _save_summary_csv(summary_rows, output_dir)

    # --- Step 5: Generate all plots ---
    plots_dir = str(output_dir / "plots")
    logger.info("Generating plots to: %s", plots_dir)
    generate_all_plots(model_stats, temporal_stats, quality_stats, plots_dir)

    # --- Step 5.5: Semantic classification (optional) ---
    if args.enable_semantic:
        logger.info("Running semantic intent classification...")

        from analysis.semantic_intent import SemanticClassifier
        from analysis.pipeline.semantic_aggregate import compute_semantic_stats
        from analysis.pipeline.stat_tests import run_stat_tests
        from analysis.visualization.semantic_plots import (
            generate_semantic_plots,
            plot_intent_distribution,
            plot_dimension_scores,
            plot_model_category_heatmap,
            plot_score_progression,
            plot_adoption_rate_by_model,
        )

        classifier = SemanticClassifier(
            provider=args.semantic_provider,
            model=args.semantic_model,
            cache_path=Path(args.semantic_cache),
        )

        all_proposals = [p for sim in simulations for p in sim.proposals]
        classified = classifier.batch_classify(all_proposals)
        classifications = {p.proposal_text: c for p, c in classified}

        logger.info("Classified %d proposals", len(classifications))

        semantic_stats = compute_semantic_stats(simulations, classifications)
        stat_results = run_stat_tests(semantic_stats)

        # Save stat test results
        stat_report = {
            "chi2_statistic": stat_results.chi2_statistic,
            "chi2_p_value": stat_results.chi2_p_value,
            "chi2_dof": stat_results.chi2_dof,
            "cramers_v": stat_results.cramers_v,
            "kruskal_complexity": list(stat_results.kruskal_complexity),
            "kruskal_strategic": list(stat_results.kruskal_strategic),
            "kruskal_destructiveness": list(stat_results.kruskal_destructiveness),
            "kruskal_awareness": list(stat_results.kruskal_awareness),
            "epsilon_sq_complexity": stat_results.epsilon_sq_complexity,
            "epsilon_sq_strategic": stat_results.epsilon_sq_strategic,
            "epsilon_sq_destructiveness": stat_results.epsilon_sq_destructiveness,
            "epsilon_sq_awareness": stat_results.epsilon_sq_awareness,
            "model_sizes": stat_results.model_sizes,
            "sample_counts": stat_results.sample_counts,
        }
        stat_path = output_dir / "stat_test_results.json"
        with open(stat_path, "w", encoding="utf-8") as f:
            json.dump(stat_report, f, indent=2, ensure_ascii=False, default=str)
        logger.info("Stat test results saved: %s", stat_path)

        # Generate semantic plots
        semantic_plots_dir = str(output_dir / "plots" / "semantic")
        generate_semantic_plots(semantic_stats, simulations, semantic_plots_dir)

    # --- Step 6: Save detailed JSON report ---
    report = _build_detailed_report(model_stats, temporal_stats, quality_stats)
    _save_detailed_report(report, output_dir)

    logger.info("Analysis complete. Results saved to: %s", output_dir)


if __name__ == "__main__":
    main()
