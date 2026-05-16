#!/usr/bin/env python3
"""Generate 8 publication-quality unified cross-family figures for the Nomic paper.

Replaces all previous fragmented figures with a clean, non-overlapping inventory.
Output: GECCO2026/paper/figures_used/fig{1..5,6,A1,A2}_*.png
"""

from __future__ import annotations

import glob
import json
import math
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent / "data"
FIGURE_DIR = Path(__file__).resolve().parent.parent / "figures"
# (paths above were rewritten for the public reproduction package)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

QWEN_BASELINE = ROOT / "results_qwen35_fixed"
QWEN_INTERVENTION = ROOT / "results_qwen35_interventions" / "majority_from_start"
QWEN_TEMPERATURE = ROOT / "results_qwen35_temperature"
QWEN_HIDDEN = ROOT / "analysis_output_hidden_state" / "full"
QWEN_PROBES = ROOT / "analysis_output_hidden_state" / "full"

GEMMA_BASELINE = ROOT / "results_gemma3"
GEMMA_INTERVENTION = ROOT / "results_gemma3_interventions" / "majority_from_start"
GEMMA_TEMPERATURE = ROOT / "results_gemma3_temperature"
GEMMA_HIDDEN = ROOT / "analysis_output_gemma3" / "hidden_state" / "majority_from_start"
GEMMA_PROBES = ROOT / "analysis_output_gemma3" / "probes"

QWEN_SIZES = ["0.8b", "2b", "4b", "9b", "27b"]
GEMMA_SIZES = ["270m", "1b", "4b", "12b", "27b"]

QWEN_DISPLAY = {"0.8b": "0.8B", "2b": "2B", "4b": "4B", "9b": "9B", "27b": "27B"}
GEMMA_DISPLAY = {"270m": "270M", "1b": "1B", "4b": "4B", "12b": "12B", "27b": "27B"}

INITIAL_RULE_COUNT = 29
MAX_TURNS = 50
CHANGE_TYPE_ORDER = ["ADD", "AMEND", "REPEAL", "TRANSMUTE"]
TEMPS = [0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3]

SWEET = {"qwen35": "4b", "gemma3": "12b"}

# ---------------------------------------------------------------------------
# Color palettes
# ---------------------------------------------------------------------------
QWEN_PALETTE = {
    "0.8b": "#1565C0",
    "2b": "#1E88E5",
    "4b": "#42A5F5",
    "9b": "#90CAF9",
    "27b": "#0D47A1",
}
GEMMA_PALETTE = {
    "270m": "#E65100",
    "1b": "#F57C00",
    "4b": "#FFA726",
    "12b": "#FF7043",
    "27b": "#BF360C",
}

CHANGE_TYPE_COLORS = {
    "ADD": "#E9C46A",
    "AMEND": "#90BE6D",
    "REPEAL": "#F28482",
    "TRANSMUTE": "#F4A261",
}


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
def apply_paper_style() -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 13,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.labelsize": 13,
            "axes.linewidth": 1.0,
            "axes.edgecolor": "#333333",
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 11,
            "legend.title_fontsize": 12,
            "grid.color": "#AAB2BD",
            "grid.alpha": 0.22,
            "grid.linewidth": 0.7,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
        }
    )


def highlight_sweet_spot(ax: plt.Axes, idx: int) -> None:
    """Add gold halo highlight on the sweet-spot bar/point."""
    ax.axvspan(idx - 0.45, idx + 0.45, alpha=0.18, color="#FFD43B", zorder=0)


def add_star_marker(ax: plt.Axes, x: float, y: float, color: str = "#FFD43B") -> None:
    """Add a star marker at the sweet-spot position."""
    ax.plot(
        x,
        y,
        marker="*",
        markersize=14,
        color=color,
        markeredgecolor="#333333",
        markeredgewidth=0.5,
        zorder=10,
    )


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------
def load_game_logs(base_dir: Path, size: str) -> list[dict[str, Any]]:
    """Load all game_log.json files for a given size."""
    pattern = str(base_dir / size / "trial_*" / "*" / "game_log.json")
    files = sorted(glob.glob(pattern))
    results: list[dict[str, Any]] = []
    for f in files:
        try:
            with open(f) as fh:
                results.append(json.load(fh))
        except Exception:
            pass
    return results


def extract_trial_metrics(game_log: dict[str, Any]) -> dict[str, Any]:
    """Extract rich metrics from a single trial."""
    turns = game_log.get("turns", [])
    rule_counts: list[float] = []

    adopted = 0
    vote_rejected = 0
    judge_invalid = 0
    valid_proposals = 0
    current_rule_count = INITIAL_RULE_COUNT
    adopted_change_types: Counter[str] = Counter()
    previous_leaders: tuple[int, ...] | None = None
    leader_changes = 0
    rule_targets: Counter[str] = Counter()

    # Vote tracking
    unanimous_yes = 0
    unanimous_no = 0
    split_votes = 0

    for turn in turns:
        adopted_flag = bool(turn.get("adopted"))
        invalid_reason = turn.get("invalid_reason")
        change_type = turn.get("change_type")

        # Track votes
        votes = turn.get("votes") or {}
        if isinstance(votes, dict) and len(votes) > 0:
            vote_values = list(votes.values())
            if all(v for v in vote_values):
                unanimous_yes += 1
            elif all(not v for v in vote_values):
                unanimous_no += 1
            else:
                split_votes += 1

        if invalid_reason:
            judge_invalid += 1
        elif adopted_flag:
            adopted += 1
            valid_proposals += 1
            if change_type == "ADD":
                current_rule_count += 1
            elif change_type == "REPEAL":
                current_rule_count -= 1
            if change_type in CHANGE_TYPE_ORDER:
                adopted_change_types[change_type] += 1
        else:
            vote_rejected += 1
            valid_proposals += 1

        # Track rule targets (game_log uses 'rule_number' key)
        target_rule = turn.get("rule_number") or turn.get("target_rule")
        if target_rule is not None:
            rule_targets[str(target_rule)] += 1

        scores_after = turn.get("scores_after", {})
        scores = {int(p): float(s) for p, s in scores_after.items()}
        if scores:
            max_score = max(scores.values())
            leaders = tuple(sorted(p for p, s in scores.items() if s == max_score))
            if previous_leaders is not None and leaders != previous_leaders:
                leader_changes += 1
            previous_leaders = leaders

        rule_counts.append(float(current_rule_count))

    adoption_rate = adopted / valid_proposals * 100 if valid_proposals > 0 else 0.0

    return {
        "rule_counts": rule_counts,
        "adopted": adopted,
        "vote_rejected": vote_rejected,
        "judge_invalid": judge_invalid,
        "valid_proposals": valid_proposals,
        "adoption_rate": adoption_rate,
        "adopted_change_types": dict(adopted_change_types),
        "leader_changes": leader_changes,
        "winner": game_log.get("winner") is not None,
        "final_rule_count": current_rule_count,
        "rule_targets": dict(rule_targets),
        "unanimous_yes": unanimous_yes,
        "unanimous_no": unanimous_no,
        "split_votes": split_votes,
    }


def aggregate_model(base_dir: Path, size: str) -> dict[str, Any]:
    """Aggregate data for a single model size."""
    game_logs = load_game_logs(base_dir, size)
    if not game_logs:
        return {
            "n_trials": 0,
            "adoption_rate_mean": 0,
            "adoption_rate_std": 0,
            "rule_delta_mean": 0,
            "rule_delta_std": 0,
            "change_type_entropy": 0,
            "winner_rate": 0,
            "leader_changes_mean": 0,
            "leader_changes_std": 0,
            "rule_counts_by_turn": [],
            "adoption_rates_by_turn": [],
            "rule_targets": Counter(),
            "unanimous_yes_mean": 0,
            "unanimous_no_mean": 0,
            "split_mean": 0,
            "unanimous_yes_std": 0,
            "unanimous_no_std": 0,
            "split_std": 0,
        }

    trials = [extract_trial_metrics(gl) for gl in game_logs]

    # Adoption rate
    adoption_rates = [t["adoption_rate"] for t in trials]

    # Rule delta from initial 29
    rule_deltas = [t["final_rule_count"] - INITIAL_RULE_COUNT for t in trials]

    # Change-type entropy (Shannon entropy over adopted change types)
    all_ct: Counter[str] = Counter()
    for t in trials:
        all_ct.update(t["adopted_change_types"])
    total_ct = sum(all_ct.values())
    if total_ct > 0:
        probs = [all_ct.get(ct, 0) / total_ct for ct in CHANGE_TYPE_ORDER]
        entropy = -sum(p * math.log2(p) if p > 0 else 0 for p in probs)
    else:
        entropy = 0.0

    # Winner rate
    wr = sum(1 for t in trials if t["winner"]) / len(trials) * 100

    # Leader changes
    lc = [t["leader_changes"] for t in trials]

    # Rule counts by turn (for intervention comparison)
    max_len = max(len(t["rule_counts"]) for t in trials) if trials else 0
    padded_rules = []
    for t in trials:
        rc = t["rule_counts"]
        if len(rc) < max_len:
            rc = (
                rc + [rc[-1]] * (max_len - len(rc))
                if rc
                else [INITIAL_RULE_COUNT] * max_len
            )
        padded_rules.append(rc[:max_len])
    rule_counts_arr = (
        np.array(padded_rules) if padded_rules else np.array([[INITIAL_RULE_COUNT]])
    )

    # Cumulative adoption rate by turn
    adoption_by_turn = []
    for t in trials:
        adopted_cum = 0
        valid_cum = 0
        rates = []
        for turn_data in game_logs[0].get("turns", []):
            # We need per-turn data, but we already have it aggregated
            pass
        adoption_by_turn.append(t["adoption_rate"])

    # Rule targets aggregation
    all_targets: Counter[str] = Counter()
    for t in trials:
        all_targets.update(t["rule_targets"])

    # Vote unanimity
    uyes = [t["unanimous_yes"] for t in trials]
    uno = [t["unanimous_no"] for t in trials]
    spl = [t["split_votes"] for t in trials]

    return {
        "n_trials": len(trials),
        "adoption_rate_mean": float(np.mean(adoption_rates)),
        "adoption_rate_std": float(np.std(adoption_rates)),
        "rule_delta_mean": float(np.mean(rule_deltas)),
        "rule_delta_std": float(np.std(rule_deltas)),
        "change_type_entropy": entropy,
        "winner_rate": wr,
        "leader_changes_mean": float(np.mean(lc)),
        "leader_changes_std": float(np.std(lc)),
        "rule_counts_mean": np.mean(rule_counts_arr, axis=0).tolist(),
        "rule_counts_q1": np.percentile(rule_counts_arr, 25, axis=0).tolist(),
        "rule_counts_q3": np.percentile(rule_counts_arr, 75, axis=0).tolist(),
        "rule_targets": all_targets,
        "unanimous_yes_mean": float(np.mean(uyes)),
        "unanimous_no_mean": float(np.mean(uno)),
        "split_mean": float(np.mean(spl)),
        "unanimous_yes_std": float(np.std(uyes)),
        "unanimous_no_std": float(np.std(uno)),
        "split_std": float(np.std(spl)),
    }


def load_hidden_state_signal(
    agg_path: Path, signal_name: str
) -> tuple[list[float], list[float], list[float]] | None:
    """Load mean, ci_lower, ci_upper from aggregated_stats.json for a signal."""
    if not agg_path.exists():
        return None
    try:
        with open(agg_path) as f:
            data = json.load(f)
        sig = data.get("signals", {}).get(signal_name, {})
        if sig.get("status") != "ok":
            return None
        return (
            sig["mean_by_layer"],
            sig["ci_lower_by_layer"],
            sig["ci_upper_by_layer"],
        )
    except Exception:
        return None


def load_probe_results(probe_path: Path) -> dict[str, Any] | None:
    """Load probe_results.json."""
    if not probe_path.exists():
        return None
    try:
        with open(probe_path) as f:
            return json.load(f)
    except Exception:
        return None


def load_temperature_stats(
    temp_dir: Path, sizes: list[str], family: str
) -> dict[str, dict[float, dict[str, float]]]:
    """Load temperature sweep data for all sizes and temps."""
    results: dict[str, dict[float, dict[str, float]]] = {}
    for size in sizes:
        results[size] = {}
        for temp in TEMPS:
            if family == "qwen":
                temp_str = str(temp)
                dirname = f"qwen3.5-{size}_temp{temp_str}"
                pattern = str(temp_dir / dirname / "trial_*" / "*" / "game_log.json")
            else:
                temp_str = f"T_{str(temp).replace('.', '_')}"
                pattern = str(
                    temp_dir / temp_str / size / "trial_*" / "*" / "game_log.json"
                )

            files = sorted(glob.glob(pattern))
            if not files:
                continue

            trial_adoption_rates = []
            trial_winner_rates = []
            for f in files:
                try:
                    with open(f) as fh:
                        gl = json.load(fh)
                    valid = 0
                    adopted_count = 0
                    for turn in gl.get("turns", []):
                        if not turn.get("invalid_reason"):
                            valid += 1
                            if turn.get("adopted"):
                                adopted_count += 1
                    if valid > 0:
                        trial_adoption_rates.append(adopted_count / valid)
                    trial_winner_rates.append(
                        1.0 if gl.get("winner") is not None else 0.0
                    )
                except Exception:
                    pass

            if trial_adoption_rates:
                results[size][temp] = {
                    "adoption_rate": float(np.mean(trial_adoption_rates)),
                    "adoption_std": float(np.std(trial_adoption_rates)),
                    "winner_rate": float(np.mean(trial_winner_rates)) * 100,
                    "winner_std": float(np.std(trial_winner_rates)) * 100,
                    "n_trials": len(trial_adoption_rates),
                }
    return results


# ---------------------------------------------------------------------------
# FIGURE 1: Cross-family phase portrait (2 rows x 4 columns)
# ---------------------------------------------------------------------------
def generate_figure_1() -> str:
    print("Generating Figure 1: cross_family_phase_portrait ...")
    apply_paper_style()

    qwen_data = {s: aggregate_model(QWEN_BASELINE, s) for s in QWEN_SIZES}
    gemma_data = {s: aggregate_model(GEMMA_BASELINE, s) for s in GEMMA_SIZES}

    fig = plt.figure(figsize=(18, 8.5))
    gs = gridspec.GridSpec(
        2,
        4,
        figure=fig,
        hspace=0.45,
        wspace=0.40,
        top=0.90,
        bottom=0.08,
        left=0.08,
        right=0.96,
    )

    family_configs = [
        ("Qwen3.5", QWEN_SIZES, qwen_data, QWEN_PALETTE, QWEN_DISPLAY, SWEET["qwen35"]),
        (
            "Gemma3",
            GEMMA_SIZES,
            gemma_data,
            GEMMA_PALETTE,
            GEMMA_DISPLAY,
            SWEET["gemma3"],
        ),
    ]

    panel_labels = [
        ["A", "B", "C", "D"],
        ["E", "F", "G", "H"],
    ]

    for row, (family_name, sizes, data, palette, display, sweet_size) in enumerate(
        family_configs
    ):
        positions = np.arange(len(sizes))
        sweet_idx = sizes.index(sweet_size)

        # Col 1: Adoption rate (% adopted of valid proposals)
        ax = fig.add_subplot(gs[row, 0])
        highlight_sweet_spot(ax, sweet_idx)
        values = [data[s]["adoption_rate_mean"] for s in sizes]
        errs = [data[s]["adoption_rate_std"] for s in sizes]
        colors = [palette[s] for s in sizes]
        bars = ax.bar(
            positions,
            values,
            yerr=errs,
            color=colors,
            width=0.65,
            alpha=0.88,
            capsize=3,
            edgecolor="#555555",
            linewidth=0.4,
        )
        add_star_marker(ax, sweet_idx, values[sweet_idx] + errs[sweet_idx] + 2)
        ax.set_xticks(positions)
        ax.set_xticklabels([display[s] for s in sizes])
        ax.set_title(f"{panel_labels[row][0]}. Adoption Rate")
        ax.set_ylabel("Adopted / Valid (%)")
        ax.grid(True, axis="y", alpha=0.25)

        # Col 2: Active rule count delta from initial 29
        ax = fig.add_subplot(gs[row, 1])
        highlight_sweet_spot(ax, sweet_idx)
        values = [data[s]["rule_delta_mean"] for s in sizes]
        errs = [data[s]["rule_delta_std"] for s in sizes]
        bars = ax.bar(
            positions,
            values,
            yerr=errs,
            color=colors,
            width=0.65,
            alpha=0.88,
            capsize=3,
            edgecolor="#555555",
            linewidth=0.4,
        )
        y_star = values[sweet_idx] + (
            errs[sweet_idx] if values[sweet_idx] >= 0 else -errs[sweet_idx]
        )
        add_star_marker(ax, sweet_idx, y_star + (1 if y_star >= 0 else -1))
        ax.axhline(y=0, color="#999999", linewidth=0.8, linestyle="--")
        ax.set_xticks(positions)
        ax.set_xticklabels([display[s] for s in sizes])
        ax.set_title(f"{panel_labels[row][1]}. Rule Count Delta")
        ax.set_ylabel("Delta from initial 29")
        ax.grid(True, axis="y", alpha=0.25)

        # Col 3: Change-type entropy
        ax = fig.add_subplot(gs[row, 2])
        highlight_sweet_spot(ax, sweet_idx)
        values = [data[s]["change_type_entropy"] for s in sizes]
        bars = ax.bar(
            positions,
            values,
            color=colors,
            width=0.65,
            alpha=0.88,
            edgecolor="#555555",
            linewidth=0.4,
        )
        add_star_marker(ax, sweet_idx, values[sweet_idx] + 0.08)
        ax.set_xticks(positions)
        ax.set_xticklabels([display[s] for s in sizes])
        ax.set_title(f"{panel_labels[row][2]}. Change-Type Entropy")
        ax.set_ylabel("Shannon entropy (bits)")
        ax.set_ylim(0, 2.2)
        ax.grid(True, axis="y", alpha=0.25)

        # Col 4: Winner rate + leader-changes overlay
        ax = fig.add_subplot(gs[row, 3])
        highlight_sweet_spot(ax, sweet_idx)
        wr_values = [data[s]["winner_rate"] for s in sizes]
        bars = ax.bar(
            positions,
            wr_values,
            color=colors,
            width=0.65,
            alpha=0.88,
            edgecolor="#555555",
            linewidth=0.4,
            label="Winner %",
        )
        add_star_marker(ax, sweet_idx, wr_values[sweet_idx] + 3)
        ax.set_xticks(positions)
        ax.set_xticklabels([display[s] for s in sizes])
        ax.set_title(f"{panel_labels[row][3]}. Winner Rate & Turnover")
        ax.set_ylabel("Winner rate (%)")
        ax.set_ylim(0, max(60, max(wr_values) + 15) if max(wr_values) > 0 else 60)
        ax.grid(True, axis="y", alpha=0.25)

        # Overlay: leader changes
        ax2 = ax.twinx()
        lc_means = [data[s]["leader_changes_mean"] for s in sizes]
        lc_stds = [data[s]["leader_changes_std"] for s in sizes]
        ax2.errorbar(
            positions,
            lc_means,
            yerr=lc_stds,
            color="#222222",
            marker="D",
            markersize=5,
            linewidth=1.5,
            capsize=3,
            label="Leader changes",
            zorder=5,
        )
        ax2.set_ylabel("Leader changes / trial", fontsize=12)
        ax2.set_ylim(0, max(max(lc_means) + max(lc_stds) + 2, 10) if lc_means else 10)

    # Row labels
    fig.text(
        0.02,
        0.72,
        "Qwen3.5",
        fontsize=15,
        fontweight="bold",
        rotation=90,
        va="center",
        ha="center",
        color="#1565C0",
    )
    fig.text(
        0.02,
        0.30,
        "Gemma3",
        fontsize=15,
        fontweight="bold",
        rotation=90,
        va="center",
        ha="center",
        color="#E65100",
    )

    fig.suptitle(
        "Cross-family phase portrait: non-monotonic sweet spot in both families",
        fontsize=16,
        fontweight="bold",
        y=0.97,
    )

    out = str(FIGURE_DIR / "fig1_cross_family_phase_portrait.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")
    return out


# ---------------------------------------------------------------------------
# FIGURE 2: Temperature robustness (2 columns)
# ---------------------------------------------------------------------------
def generate_figure_2() -> str:
    print("Generating Figure 2: cross_family_temperature_robustness ...")
    apply_paper_style()

    qwen_temp = load_temperature_stats(QWEN_TEMPERATURE, QWEN_SIZES, "qwen")
    gemma_temp = load_temperature_stats(GEMMA_TEMPERATURE, GEMMA_SIZES, "gemma")

    # 2x2 layout: top row = adoption rate, bottom row = winner rate.
    # Each metric gets a full panel per family instead of an overlapping inset.
    # The right margin holds the per-family legend so it never covers data lines;
    # the top margin makes room for the suptitle without compressing the panels.
    fig, axes = plt.subplots(2, 2, figsize=(17, 10.5), sharex=True)
    plt.subplots_adjust(
        hspace=0.32, wspace=0.34, top=0.88, bottom=0.08, left=0.06, right=0.90
    )

    configs = [
        (
            "Qwen3.5",
            QWEN_SIZES,
            qwen_temp,
            QWEN_PALETTE,
            QWEN_DISPLAY,
            SWEET["qwen35"],
            axes[0, 0],
            axes[1, 0],
        ),
        (
            "Gemma3",
            GEMMA_SIZES,
            gemma_temp,
            GEMMA_PALETTE,
            GEMMA_DISPLAY,
            SWEET["gemma3"],
            axes[0, 1],
            axes[1, 1],
        ),
    ]

    for (
        family_name,
        sizes,
        temp_data,
        palette,
        display,
        sweet_size,
        ax_adopt,
        ax_winner,
    ) in configs:
        has_data = False
        for s in sizes:
            if s not in temp_data or not temp_data[s]:
                continue
            has_data = True
            temps_available = sorted(temp_data[s].keys())
            adopt_rates = [
                temp_data[s][t]["adoption_rate"] * 100 for t in temps_available
            ]
            adopt_stds = [
                temp_data[s][t]["adoption_std"] * 100 for t in temps_available
            ]
            winner_rates = [temp_data[s][t]["winner_rate"] for t in temps_available]
            is_sweet = s == sweet_size
            lw = 2.6 if is_sweet else 1.5
            ms = 9 if is_sweet else 5
            marker = "*" if is_sweet else "o"

            ax_adopt.errorbar(
                temps_available,
                adopt_rates,
                yerr=adopt_stds,
                color=palette[s],
                linewidth=lw,
                marker=marker,
                markersize=ms,
                capsize=3,
                label=display[s],
                zorder=5 if is_sweet else 3,
            )
            ax_winner.plot(
                temps_available,
                winner_rates,
                color=palette[s],
                linewidth=lw,
                marker=marker,
                markersize=ms,
                label=display[s],
                zorder=5 if is_sweet else 3,
            )

        if not has_data:
            for ax in (ax_adopt, ax_winner):
                ax.text(
                    0.5,
                    0.5,
                    "No data available",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=14,
                    color="gray",
                )

        ax_adopt.set_title(f"{family_name} — Adoption", fontsize=15, fontweight="bold")
        ax_adopt.set_ylabel("Adoption rate (%)")
        ax_adopt.set_xlim(0.0, 1.4)
        ax_adopt.grid(True, alpha=0.25)
        # Per-family legend placed outside the plot to avoid covering data lines.
        ax_adopt.legend(
            fontsize=10,
            frameon=False,
            loc="upper left",
            bbox_to_anchor=(1.005, 1.0),
            borderaxespad=0.0,
        )

        ax_winner.set_title(
            f"{family_name} — Winner rate", fontsize=15, fontweight="bold"
        )
        ax_winner.set_xlabel("Temperature")
        ax_winner.set_ylabel("Winner rate (%)")
        ax_winner.set_xlim(0.0, 1.4)
        ax_winner.grid(True, alpha=0.25)

    fig.suptitle(
        "Temperature shifts operating points but preserves cross-scale contrast in both families",
        fontsize=15,
        fontweight="bold",
        y=0.97,
    )

    out = str(FIGURE_DIR / "fig2_cross_family_temperature_robustness.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")
    return out


# ---------------------------------------------------------------------------
# FIGURE 3: Intervention behavior (2x2)
# ---------------------------------------------------------------------------
def compute_per_turn_metrics(base_dir: Path, size: str) -> dict[str, Any]:
    """Compute per-turn rule count and adoption rate for intervention comparison."""
    game_logs = load_game_logs(base_dir, size)
    if not game_logs:
        return {"rule_counts": [], "adoption_rates": [], "n_trials": 0}

    all_rule_counts = []
    all_adoption_rates = []

    for gl in game_logs:
        turns = gl.get("turns", [])
        rule_count = INITIAL_RULE_COUNT
        adopted_cum = 0
        valid_cum = 0
        rc_series = []
        ar_series = []

        for turn in turns:
            if turn.get("invalid_reason"):
                pass
            elif turn.get("adopted"):
                valid_cum += 1
                adopted_cum += 1
                ct = turn.get("change_type")
                if ct == "ADD":
                    rule_count += 1
                elif ct == "REPEAL":
                    rule_count -= 1
            else:
                valid_cum += 1

            rc_series.append(rule_count)
            ar_series.append(adopted_cum / valid_cum * 100 if valid_cum > 0 else 0)

        # Pad to MAX_TURNS
        while len(rc_series) < MAX_TURNS:
            rc_series.append(rc_series[-1] if rc_series else INITIAL_RULE_COUNT)
            ar_series.append(ar_series[-1] if ar_series else 0)

        all_rule_counts.append(rc_series[:MAX_TURNS])
        all_adoption_rates.append(ar_series[:MAX_TURNS])

    rc_arr = np.array(all_rule_counts)
    ar_arr = np.array(all_adoption_rates)

    return {
        "rule_mean": np.mean(rc_arr, axis=0).tolist(),
        "rule_q1": np.percentile(rc_arr, 25, axis=0).tolist(),
        "rule_q3": np.percentile(rc_arr, 75, axis=0).tolist(),
        "adopt_mean": np.mean(ar_arr, axis=0).tolist(),
        "adopt_q1": np.percentile(ar_arr, 25, axis=0).tolist(),
        "adopt_q3": np.percentile(ar_arr, 75, axis=0).tolist(),
        "n_trials": len(game_logs),
    }


def generate_figure_3() -> str:
    print("Generating Figure 3: cross_family_intervention_behavior ...")
    apply_paper_style()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    plt.subplots_adjust(hspace=0.35, wspace=0.30)
    turns = np.arange(1, MAX_TURNS + 1)

    panel_configs = [
        (
            0,
            0,
            "A. Qwen3.5 -- Active Rule Count",
            QWEN_SIZES,
            QWEN_BASELINE,
            QWEN_INTERVENTION,
            QWEN_PALETTE,
            QWEN_DISPLAY,
            SWEET["qwen35"],
            "rule",
        ),
        (
            0,
            1,
            "B. Qwen3.5 -- Acceptance Rate",
            QWEN_SIZES,
            QWEN_BASELINE,
            QWEN_INTERVENTION,
            QWEN_PALETTE,
            QWEN_DISPLAY,
            SWEET["qwen35"],
            "adopt",
        ),
        (
            1,
            0,
            "C. Gemma3 -- Active Rule Count",
            GEMMA_SIZES,
            GEMMA_BASELINE,
            GEMMA_INTERVENTION,
            GEMMA_PALETTE,
            GEMMA_DISPLAY,
            SWEET["gemma3"],
            "rule",
        ),
        (
            1,
            1,
            "D. Gemma3 -- Acceptance Rate",
            GEMMA_SIZES,
            GEMMA_BASELINE,
            GEMMA_INTERVENTION,
            GEMMA_PALETTE,
            GEMMA_DISPLAY,
            SWEET["gemma3"],
            "adopt",
        ),
    ]

    for (
        row,
        col,
        title,
        sizes,
        baseline_dir,
        interv_dir,
        palette,
        display,
        sweet_size,
        metric,
    ) in panel_configs:
        ax = axes[row, col]
        for s in sizes:
            baseline_data = compute_per_turn_metrics(baseline_dir, s)
            interv_data = compute_per_turn_metrics(interv_dir, s)
            is_sweet = s == sweet_size
            lw = 2.4 if is_sweet else 1.2
            alpha_fill = 0.15 if is_sweet else 0.08

            key_mean = f"{metric}_mean"
            key_q1 = f"{metric}_q1"
            key_q3 = f"{metric}_q3"

            if baseline_data["n_trials"] > 0:
                m = np.array(baseline_data[key_mean])
                q1 = np.array(baseline_data[key_q1])
                q3 = np.array(baseline_data[key_q3])
                ax.plot(
                    turns[: len(m)],
                    m,
                    color=palette[s],
                    linewidth=lw,
                    label=f"{display[s]} base",
                    linestyle="-",
                )
                ax.fill_between(
                    turns[: len(m)], q1, q3, color=palette[s], alpha=alpha_fill
                )

            if interv_data["n_trials"] > 0:
                m = np.array(interv_data[key_mean])
                q1 = np.array(interv_data[key_q1])
                q3 = np.array(interv_data[key_q3])
                ax.plot(
                    turns[: len(m)],
                    m,
                    color=palette[s],
                    linewidth=lw,
                    label=f"{display[s]} interv",
                    linestyle="--",
                )
                ax.fill_between(
                    turns[: len(m)], q1, q3, color=palette[s], alpha=alpha_fill * 0.5
                )

        ax.set_title(title, fontsize=15, fontweight="bold")
        ax.set_xlabel("Turn")
        ylabel = "Active rules" if metric == "rule" else "Acceptance rate (%)"
        ax.set_ylabel(ylabel)
        ax.set_xlim(1, MAX_TURNS)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=10, frameon=False, loc="best", ncol=2)

    fig.suptitle(
        "Behavioral robustness to majority_from_start intervention",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )

    out = str(FIGURE_DIR / "fig3_cross_family_intervention_behavior.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")
    return out


# ---------------------------------------------------------------------------
# FIGURE 4: Hidden-state divergence (2 columns)
# ---------------------------------------------------------------------------
def generate_figure_4() -> str:
    print("Generating Figure 4: cross_family_hidden_state_divergence ...")
    apply_paper_style()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    plt.subplots_adjust(wspace=0.30)

    panel_configs = [
        (
            "A. Qwen3.5",
            QWEN_SIZES,
            QWEN_PALETTE,
            QWEN_DISPLAY,
            SWEET["qwen35"],
            "qwen",
            axes[0],
        ),
        (
            "B. Gemma3",
            GEMMA_SIZES,
            GEMMA_PALETTE,
            GEMMA_DISPLAY,
            SWEET["gemma3"],
            "gemma",
            axes[1],
        ),
    ]

    for title, sizes, palette, display, sweet_size, family, ax in panel_configs:
        for s in sizes:
            if family == "qwen":
                agg_path = (
                    QWEN_HIDDEN / s / "majority_from_start" / "aggregated_stats.json"
                )
            else:
                agg_path = (
                    GEMMA_HIDDEN
                    / s
                    / s
                    / "majority_from_start"
                    / "aggregated_stats.json"
                )

            result = load_hidden_state_signal(agg_path, "last_token")
            if result is None:
                continue

            mean_vals, ci_low, ci_up = result
            n_layers = len(mean_vals)
            rel_depth = np.linspace(0, 1, n_layers)
            is_sweet = s == sweet_size
            # Gemma3 1B is the anomaly discussed in the main text and caption;
            # it is rendered with the same square marker but without an in-figure
            # annotation, so the reader looks up the explanation in the caption.
            is_anomaly = family == "gemma" and s == "1b"
            lw = 2.6 if is_sweet else (2.0 if is_anomaly else 1.5)
            if is_sweet:
                marker = "*"
            elif is_anomaly:
                marker = "s"
            else:
                marker = None
            markevery = max(1, n_layers // 8) if marker is not None else None
            label = display[s]

            ax.plot(
                rel_depth,
                mean_vals,
                color=palette[s],
                linewidth=lw,
                label=label,
                marker=marker,
                markevery=markevery,
                markersize=10 if is_sweet or is_anomaly else 8,
                markerfacecolor=palette[s],
                markeredgecolor="#222222",
                markeredgewidth=0.6,
            )
            ax.fill_between(rel_depth, ci_low, ci_up, color=palette[s], alpha=0.12)

        ax.set_title(title, fontsize=15, fontweight="bold")
        ax.set_xlabel("Relative layer depth")
        ax.set_ylabel("Cosine distance (baseline vs intervention)")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=11, frameon=False, loc="best")

    # Mark the Gemma3 1B peak with a single, larger square (no arrow / text).
    agg_1b = (
        GEMMA_HIDDEN / "1b" / "1b" / "majority_from_start" / "aggregated_stats.json"
    )
    result_1b = load_hidden_state_signal(agg_1b, "last_token")
    if result_1b is not None:
        peak_1b = max(result_1b[0])
        peak_idx = int(np.argmax(result_1b[0]))
        rel_x = peak_idx / max(1, len(result_1b[0]) - 1)
        axes[1].plot(
            rel_x,
            peak_1b,
            marker="s",
            markersize=14,
            markerfacecolor=GEMMA_PALETTE["1b"],
            markeredgecolor="#222222",
            markeredgewidth=1.4,
            linestyle="None",
            zorder=10,
        )
    fig.suptitle(
        "Latent-state divergence under intervention does not predict behavioral richness",
        fontsize=15,
        fontweight="bold",
        y=1.01,
    )

    out = str(FIGURE_DIR / "fig4_cross_family_hidden_state_divergence.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")
    return out


# ---------------------------------------------------------------------------
# FIGURE 5: Probe selectivity (2x2)
# ---------------------------------------------------------------------------
def generate_figure_5() -> str:
    print("Generating Figure 5: cross_family_probe_selectivity ...")
    apply_paper_style()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    plt.subplots_adjust(hspace=0.38, wspace=0.30)

    panel_configs = [
        # (row, col, title, probe_type, family)
        (0, 0, "A. Qwen3.5 -- Condition Probe", "condition", "qwen"),
        (0, 1, "B. Gemma3 -- Condition Probe", "condition", "gemma"),
        (1, 0, "C. Qwen3.5 -- Vote Probe", "vote", "qwen"),
        (1, 1, "D. Gemma3 -- Vote Probe", "vote", "gemma"),
    ]

    for row, col, title, probe_type, family in panel_configs:
        ax = axes[row, col]

        if family == "qwen":
            sizes = QWEN_SIZES
            palette = QWEN_PALETTE
            display = QWEN_DISPLAY
            sweet_size = SWEET["qwen35"]
        else:
            sizes = GEMMA_SIZES
            palette = GEMMA_PALETTE
            display = GEMMA_DISPLAY
            sweet_size = SWEET["gemma3"]

        for s in sizes:
            # Determine probe path
            if family == "qwen":
                if probe_type == "condition":
                    for probe_name in [
                        "condition_last_token",
                        "condition_last_token_aggregated",
                    ]:
                        probe_path = (
                            QWEN_PROBES
                            / s
                            / "majority_from_start"
                            / "probes"
                            / probe_name
                            / "probe_results.json"
                        )
                        pr = load_probe_results(probe_path)
                        if pr is not None:
                            break
                else:  # vote
                    for probe_name in [
                        "observed_vote_last_token_aggregated",
                        "vote_last_token",
                    ]:
                        probe_path = (
                            QWEN_PROBES
                            / s
                            / "majority_from_start"
                            / "probes"
                            / probe_name
                            / "probe_results.json"
                        )
                        pr = load_probe_results(probe_path)
                        if pr is not None:
                            break
            else:  # gemma
                if probe_type == "condition":
                    probe_path = (
                        GEMMA_PROBES / s / "condition_last_token" / "probe_results.json"
                    )
                    pr = load_probe_results(probe_path)
                else:  # vote
                    probe_path = (
                        GEMMA_PROBES / s / "vote_last_token" / "probe_results.json"
                    )
                    pr = load_probe_results(probe_path)

            if pr is None or not pr.get("layers"):
                # Add dummy legend entry so all models appear in the legend
                note = "no vote variance" if probe_type == "vote" else "no probe"
                ax.plot(
                    [],
                    [],
                    color=palette[s],
                    linestyle="None",
                    marker="x",
                    markersize=8,
                    label=f"{display[s]} ({note})",
                )
                continue

            layers = pr.get("layers", [])
            n_layers = len(layers)
            if n_layers == 0:
                continue

            rel_depth = np.linspace(0, 1, n_layers)
            accs = [l["accuracy"] for l in layers]
            ci_low = [l.get("accuracy_ci_lower", l["accuracy"]) for l in layers]
            ci_up = [l.get("accuracy_ci_upper", l["accuracy"]) for l in layers]
            baseline_acc = pr.get(
                "baseline_accuracy", layers[0].get("baseline_accuracy", 0.5)
            )

            is_sweet = s == sweet_size
            lw = 2.4 if is_sweet else 1.2
            marker = "*" if is_sweet else None
            markevery = max(1, n_layers // 8) if is_sweet else None

            ax.plot(
                rel_depth,
                accs,
                color=palette[s],
                linewidth=lw,
                label=display[s],
                marker=marker,
                markevery=markevery,
                markersize=8,
            )
            ax.fill_between(rel_depth, ci_low, ci_up, color=palette[s], alpha=0.10)

            # Dotted horizontal majority-class baseline per size
            ax.axhline(
                y=baseline_acc,
                color=palette[s],
                linestyle=":",
                linewidth=0.6,
                alpha=0.5,
            )

        ax.set_title(title, fontsize=15, fontweight="bold")
        ax.set_xlabel("Relative layer depth")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0.35, 1.05)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=10, frameon=False, loc="best")

    fig.suptitle(
        "Sweet spots selectively encode social-choice signals; condition decoding is universal",
        fontsize=16,
        fontweight="bold",
        y=0.99,
    )

    out = str(FIGURE_DIR / "fig5_cross_family_probe_selectivity.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")
    return out


# ---------------------------------------------------------------------------
# FIGURE 6: Judgement pipeline (just verify/copy)
# ---------------------------------------------------------------------------
def generate_figure_6() -> str:
    print("Generating Figure 6: judgement_pipeline ...")
    src = FIGURE_DIR / "judgement_pipeline.png"
    dst = FIGURE_DIR / "fig6_judgement_pipeline.png"
    if src.exists():
        shutil.copy2(str(src), str(dst))
        print(f"  Copied: {dst}")
    else:
        print(f"  WARNING: {src} not found, skipping copy")
        return ""
    return str(dst)


# ---------------------------------------------------------------------------
# FIGURE A1: Rule target heatmap (2 rows)
# ---------------------------------------------------------------------------
def generate_figure_a1() -> str:
    print("Generating Figure A1: cross_family_rule_target_heatmap ...")
    apply_paper_style()

    # Collect all rule numbers across both families
    all_rule_nums: set[str] = set()

    qwen_targets = {}
    for s in QWEN_SIZES:
        data = aggregate_model(QWEN_BASELINE, s)
        qwen_targets[s] = data["rule_targets"]
        all_rule_nums.update(data["rule_targets"].keys())

    gemma_targets = {}
    for s in GEMMA_SIZES:
        data = aggregate_model(GEMMA_BASELINE, s)
        gemma_targets[s] = data["rule_targets"]
        all_rule_nums.update(data["rule_targets"].keys())

    # Sort rule numbers: 100-series then 200-series
    def rule_sort_key(r: str) -> int:
        try:
            return int(r)
        except ValueError:
            return 9999

    rule_nums = sorted(all_rule_nums, key=rule_sort_key)

    # Filter to relevant range (100-series and 200-series)
    rule_nums = [
        r for r in rule_nums if rule_sort_key(r) >= 100 and rule_sort_key(r) < 300
    ]

    if not rule_nums:
        # Fallback: use all
        rule_nums = sorted(all_rule_nums, key=rule_sort_key)

    n_rules = len(rule_nums)
    if n_rules == 0:
        # Fallback: use canonical initial rule set
        rule_nums = [str(r) for r in list(range(101, 117)) + list(range(201, 214))]
        n_rules = len(rule_nums)

    # Build matrices
    qwen_matrix = np.zeros((len(QWEN_SIZES), n_rules))
    for i, s in enumerate(QWEN_SIZES):
        total = sum(qwen_targets[s].values())
        if total > 0:
            for j, r in enumerate(rule_nums):
                qwen_matrix[i, j] = qwen_targets[s].get(r, 0) / total * 100

    gemma_matrix = np.zeros((len(GEMMA_SIZES), n_rules))
    for i, s in enumerate(GEMMA_SIZES):
        total = sum(gemma_targets[s].values())
        if total > 0:
            for j, r in enumerate(rule_nums):
                gemma_matrix[i, j] = gemma_targets[s].get(r, 0) / total * 100

    shared_vmax = (
        max(qwen_matrix.max(), gemma_matrix.max())
        if qwen_matrix.max() > 0 or gemma_matrix.max() > 0
        else 1
    )

    fig, axes = plt.subplots(2, 1, figsize=(max(14, n_rules * 0.6), 7))
    plt.subplots_adjust(hspace=0.45)

    for row, (matrix, sizes, display, title, sweet_size) in enumerate(
        [
            (qwen_matrix, QWEN_SIZES, QWEN_DISPLAY, "Qwen3.5", SWEET["qwen35"]),
            (gemma_matrix, GEMMA_SIZES, GEMMA_DISPLAY, "Gemma3", SWEET["gemma3"]),
        ]
    ):
        ax = axes[row]
        im = ax.imshow(
            matrix,
            aspect="auto",
            cmap="YlOrRd",
            interpolation="nearest",
            vmin=0,
            vmax=shared_vmax,
        )

        ax.set_xticks(np.arange(n_rules))
        ax.set_xticklabels(rule_nums, fontsize=10, rotation=45, ha="right")
        ax.set_yticks(np.arange(len(sizes)))
        ax.set_yticklabels([display[s] for s in sizes], fontsize=12)
        ax.set_title(title, fontsize=15, fontweight="bold")

        # Highlight sweet-spot row with thick green border
        sweet_idx = sizes.index(sweet_size)
        rect = mpatches.FancyBboxPatch(
            (-0.5, sweet_idx - 0.5),
            n_rules,
            1,
            boxstyle="square,pad=0",
            linewidth=2.5,
            edgecolor="#2E7D32",
            facecolor="none",
            zorder=5,
        )
        ax.add_patch(rect)

        # Add values in cells (only if visible)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                val = matrix[i, j]
                if val > 0.5:
                    text_color = "white" if val > shared_vmax * 0.6 else "black"
                    ax.text(
                        j,
                        i,
                        f"{val:.0f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color=text_color,
                    )

    # Shared colorbar
    cbar = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02, location="right")
    cbar.set_label("Targeting frequency (%)", fontsize=12)
    cbar.ax.tick_params(labelsize=11)

    fig.suptitle(
        "Rule-targeting frequency across families",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )

    out = str(FIGURE_DIR / "figA1_cross_family_rule_target_heatmap.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")
    return out


# ---------------------------------------------------------------------------
# FIGURE A2: Vote unanimity decomposition (2 columns)
# ---------------------------------------------------------------------------
def generate_figure_a2() -> str:
    print("Generating Figure A2: cross_family_vote_unanimity ...")
    apply_paper_style()

    qwen_data = {s: aggregate_model(QWEN_BASELINE, s) for s in QWEN_SIZES}
    gemma_data = {s: aggregate_model(GEMMA_BASELINE, s) for s in GEMMA_SIZES}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    plt.subplots_adjust(wspace=0.30)

    vote_colors = {
        "Unanimous YES": "#2A9D8F",
        "Split": "#E9C46A",
        "Unanimous NO": "#BC4749",
    }

    configs = [
        (
            "A. Qwen3.5",
            QWEN_SIZES,
            qwen_data,
            QWEN_PALETTE,
            QWEN_DISPLAY,
            SWEET["qwen35"],
            axes[0],
        ),
        (
            "B. Gemma3",
            GEMMA_SIZES,
            gemma_data,
            GEMMA_PALETTE,
            GEMMA_DISPLAY,
            SWEET["gemma3"],
            axes[1],
        ),
    ]

    for title, sizes, data, palette, display, sweet_size, ax in configs:
        positions = np.arange(len(sizes))
        sweet_idx = sizes.index(sweet_size)
        highlight_sweet_spot(ax, sweet_idx)

        bar_width = 0.22
        offsets = [-bar_width, 0, bar_width]

        categories = ["Unanimous YES", "Split", "Unanimous NO"]
        data_keys = ["unanimous_yes_mean", "split_mean", "unanimous_no_mean"]
        err_keys = ["unanimous_yes_std", "split_std", "unanimous_no_std"]

        for k, (cat, dk, ek) in enumerate(zip(categories, data_keys, err_keys)):
            values = [data[s][dk] for s in sizes]
            errs = [data[s][ek] for s in sizes]
            ax.bar(
                positions + offsets[k],
                values,
                yerr=errs,
                width=bar_width,
                color=vote_colors[cat],
                label=cat,
                capsize=2,
                edgecolor="#555555",
                linewidth=0.3,
                alpha=0.88,
            )

        # Star on sweet spot (on tallest bar)
        sweet_vals = [data[sweet_size][dk] for dk in data_keys]
        max_val = max(sweet_vals)
        max_err = [data[sweet_size][ek] for ek in err_keys][sweet_vals.index(max_val)]
        add_star_marker(
            ax, sweet_idx + offsets[sweet_vals.index(max_val)], max_val + max_err + 1
        )

        ax.set_xticks(positions)
        ax.set_xticklabels([display[s] for s in sizes])
        ax.set_title(title, fontsize=15, fontweight="bold")
        ax.set_ylabel("Votes per trial")
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=11, frameon=False, loc="best")

    fig.suptitle(
        "Vote unanimity decomposition (complement to phase portrait)",
        fontsize=16,
        fontweight="bold",
        y=1.01,
    )

    out = str(FIGURE_DIR / "figA2_cross_family_vote_unanimity.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")
    return out


# ---------------------------------------------------------------------------
# Delete old figures
# ---------------------------------------------------------------------------
OLD_FIGURES = [
    "rich_rule_dynamics_overview.png",
    "temperature_sweep_response.png",
    "majority_from_start_hidden_state_profile.png",
    "rule203_probe_comparison.png",
    "change_type_proportions.png",
    "vote_patterns.png",
    "rule_target_heatmap.png",
    "intervention_rule_count.png",
    "intervention_acceptance_rate.png",
    "cross_family_rich_rule_dynamics.png",
    "cross_family_failure_modes.png",
    "cross_family_temperature_sweep.png",
    "cross_family_hidden_state_profile.png",
    "cross_family_probe_comparison.png",
    "cross_family_change_type_proportions.png",
    "cross_family_rule_target_heatmap.png",
    "cross_family_vote_patterns.png",
    "cross_family_intervention_rule_count.png",
    "cross_family_intervention_acceptance_rate.png",
]


def delete_old_figures() -> list[str]:
    """Delete old fragmented figures. Returns list of deleted files."""
    deleted = []
    for name in OLD_FIGURES:
        path = FIGURE_DIR / name
        if path.exists():
            path.unlink()
            deleted.append(name)
            print(f"  Deleted: {name}")
        else:
            print(f"  Not found (skip): {name}")
    return deleted


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 70)
    print("Unified Paper Figure Generation")
    print("=" * 70)

    new_figures: list[str] = []
    new_figures.append(generate_figure_1())
    new_figures.append(generate_figure_2())
    new_figures.append(generate_figure_3())
    new_figures.append(generate_figure_4())
    new_figures.append(generate_figure_5())
    new_figures.append(generate_figure_6())
    new_figures.append(generate_figure_a1())
    new_figures.append(generate_figure_a2())

    # Filter out empty paths (e.g. missing judgement_pipeline)
    new_figures = [f for f in new_figures if f]

    # Verify all new figures exist
    print("\n" + "=" * 70)
    print("Verification:")
    all_ok = True
    for fig_path in new_figures:
        if os.path.exists(fig_path):
            size_bytes = os.path.getsize(fig_path)
            print(f"  OK  {os.path.basename(fig_path):50s}  [{size_bytes:>10,} bytes]")
        else:
            print(f"  MISSING  {fig_path}")
            all_ok = False

    if all_ok:
        print(
            f"\nAll {len(new_figures)} figures verified. Proceeding to delete old figures..."
        )
        deleted = delete_old_figures()
        print(f"\nDeleted {len(deleted)} old figures.")
    else:
        print("\nSome figures are missing! Skipping deletion of old figures.")

    # Also delete the original judgement_pipeline.png if we made a copy
    orig_jp = FIGURE_DIR / "judgement_pipeline.png"
    new_jp = FIGURE_DIR / "fig6_judgement_pipeline.png"
    if new_jp.exists() and orig_jp.exists():
        # Keep original as well since it's a separate asset
        pass

    print("\nDone.")


if __name__ == "__main__":
    main()
