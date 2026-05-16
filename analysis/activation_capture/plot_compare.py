"""Plot layerwise hidden-state comparison summaries."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt


@dataclass(frozen=True)
class ComparisonSummary:
    """Loaded comparison summary for one model/run."""

    label: str
    comparison_path: Path
    mean_last_token: list[float]
    mean_segments: dict[str, list[float]]
    num_shared_examples: int


def load_comparison_summary(
    comparison_path: str | Path,
    *,
    label: str | None = None,
) -> ComparisonSummary:
    """Load one comparison.json file into a plotting-friendly structure."""
    path = Path(comparison_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    return ComparisonSummary(
        label=label or path.parent.parent.name,
        comparison_path=path,
        mean_last_token=payload["summary"]["mean_last_token_distance_by_layer"],
        mean_segments=payload["summary"]["mean_segment_distance_by_layer"],
        num_shared_examples=int(payload["num_shared_examples"]),
    )


def plot_single_summary(
    summary: ComparisonSummary, output_dir: str | Path
) -> list[Path]:
    """Generate per-run plots for last-token and segment profiles."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    created: list[Path] = []

    fig, ax = plt.subplots(figsize=(8, 4.5))
    layers = range(len(summary.mean_last_token))
    ax.plot(layers, summary.mean_last_token, linewidth=2.0, color="#1f4b99")
    ax.set_title(f"{summary.label}: mean last-token cosine distance")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Cosine distance")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    last_token_path = output_path / "mean_last_token_profile.png"
    fig.savefig(last_token_path, dpi=200)
    plt.close(fig)
    created.append(last_token_path)

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    for segment, values in sorted(summary.mean_segments.items()):
        ax.plot(range(len(values)), values, linewidth=2.0, label=segment)
    ax.set_title(f"{summary.label}: mean segment cosine distance")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Cosine distance")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    segment_path = output_path / "mean_segment_profiles.png"
    fig.savefig(segment_path, dpi=200)
    plt.close(fig)
    created.append(segment_path)

    return created


def plot_multi_summary(
    summaries: list[ComparisonSummary],
    output_path: str | Path,
    *,
    segment_name: str = "rule_203_block",
) -> Path:
    """Generate a two-panel paper-ready comparison across multiple models."""
    if not summaries:
        raise ValueError("At least one comparison summary is required.")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharex=True)

    palette = ["#1f4b99", "#b33f24", "#1d7f5f", "#8a3ffc", "#7a4d11"]
    for idx, summary in enumerate(summaries):
        color = palette[idx % len(palette)]
        layers = range(len(summary.mean_last_token))
        axes[0].plot(
            layers,
            summary.mean_last_token,
            linewidth=2.2,
            color=color,
            label=f"{summary.label} (n={summary.num_shared_examples})",
        )
        segment_values = summary.mean_segments.get(segment_name)
        if segment_values is not None:
            axes[1].plot(
                range(len(segment_values)),
                segment_values,
                linewidth=2.2,
                color=color,
                label=f"{summary.label} (n={summary.num_shared_examples})",
            )

    axes[0].set_title("A. Last-token distance")
    axes[1].set_title(f"B. {segment_name} distance")
    for ax in axes:
        ax.set_xlabel("Layer")
        ax.set_ylabel("Cosine distance")
        ax.grid(alpha=0.25)
    axes[1].legend(frameon=False, loc="best")

    fig.tight_layout()
    final_path = Path(output_path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(final_path, dpi=220)
    plt.close(fig)
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--comparison",
        action="append",
        required=True,
        help="Path to comparison.json. Repeat for multiple runs.",
    )
    parser.add_argument(
        "--label",
        action="append",
        help="Optional label for each comparison, in the same order.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where plots will be written.",
    )
    parser.add_argument(
        "--segment-name",
        default="rule_203_block",
        help="Segment to use in the paper-ready multi-run figure.",
    )
    args = parser.parse_args()

    labels = args.label or []
    if labels and len(labels) != len(args.comparison):
        raise ValueError(
            "--label must be repeated the same number of times as --comparison"
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[ComparisonSummary] = []
    for idx, comparison in enumerate(args.comparison):
        summary = load_comparison_summary(
            comparison,
            label=labels[idx] if labels else None,
        )
        summaries.append(summary)

        if len(args.comparison) == 1:
            plot_single_summary(summary, output_dir)

    if len(summaries) >= 2:
        plot_multi_summary(
            summaries,
            output_dir / "paper_layerwise_profile.png",
            segment_name=args.segment_name,
        )


if __name__ == "__main__":
    main()
