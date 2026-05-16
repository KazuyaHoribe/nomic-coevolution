"""
Generate focused main-text figures: 4B vs 27B contrast.
Full 5-model versions remain in appendix.
"""

import json
import glob
from collections import defaultdict, Counter

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 13,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
RESULTS_DIR = str(_HERE.parent / "data" / "results_qwen35_fixed")
OUTPUT_DIR = str(_HERE.parent / "figures")
_Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
ALL_SIZES = ["0.8b", "2b", "4b", "9b", "27b"]
ALL_LABELS = ["0.8B", "2B", "4B", "9B", "27B"]

# Colors for trials within each model
TRIAL_COLORS_4B = ["#009988", "#33BB99", "#66CCAA", "#00776B", "#00AA88"]
TRIAL_COLORS_27B = ["#332288", "#5544AA", "#7766CC", "#443399", "#6655BB"]
COLOR_4B = "#009988"
COLOR_27B = "#332288"
COLOR_FROZEN = "#BBBBBB"

INITIAL_IMMUTABLE = 16
INITIAL_MUTABLE = 13

DEFAULTS = {
    "penalty_for_defeat": 10,
    "target_points": 100,
    "points_for_dissent": 10,
}

PLOT_PARAMS = ["penalty_for_defeat", "target_points", "points_for_dissent"]
PARAM_DISPLAY = {
    "penalty_for_defeat": "Penalty for Defeat",
    "target_points": "Target Points",
    "points_for_dissent": "Points for Dissent",
}


def load_all_data():
    all_data = {}
    for size in ALL_SIZES:
        paths = sorted(glob.glob(f"{RESULTS_DIR}/{size}/trial_*/*/game_log.json"))
        trials = []
        for p in paths:
            with open(p) as f:
                trials.append(json.load(f))
        all_data[size] = trials
    return all_data


def extract_param_timelines(trials, params=PLOT_PARAMS):
    """Extract parameter evolution timelines for each trial."""
    all_timelines = []
    for trial in trials:
        param_state = dict(DEFAULTS)
        timeline = {p: [(0, DEFAULTS[p])] for p in params}
        total_turns = len(trial["turns"])

        for t in trial["turns"]:
            if not t.get("adopted"):
                continue
            ep = t.get("engine_patch")
            if not ep or not isinstance(ep, dict):
                continue
            turn = t["turn"]
            for key, val in ep.items():
                if isinstance(val, dict):
                    for subkey, subval in val.items():
                        if subkey in param_state:
                            try:
                                v = float(subval) if not isinstance(subval, bool) else subval
                                param_state[subkey] = v
                                if subkey in timeline:
                                    timeline[subkey].append((turn, v))
                            except (ValueError, TypeError):
                                pass
                elif key in param_state:
                    try:
                        v = float(val) if not isinstance(val, bool) else val
                        param_state[key] = v
                        if key in timeline:
                            timeline[key].append((turn, v))
                    except (ValueError, TypeError):
                        pass

        all_timelines.append((timeline, total_turns))
    return all_timelines


def compute_rule_dynamics(game_data):
    turns = game_data["turns"]
    immutable_count = INITIAL_IMMUTABLE
    mutable_count = INITIAL_MUTABLE
    immutable_counts = [immutable_count]
    mutable_counts = [mutable_count]
    adopted_turns = []
    score_variances = []

    for t in turns:
        if t.get("adopted"):
            ct = t.get("change_type")
            adopted_turns.append({"turn": t["turn"], "change_type": ct})
            if ct == "ADD":
                mutable_count += 1
            elif ct == "REPEAL":
                rn = t.get("rule_number", 0)
                if rn >= 200:
                    mutable_count -= 1
                else:
                    immutable_count -= 1
            elif ct == "TRANSMUTE":
                rn = t.get("rule_number", 0)
                if rn <= 116:
                    immutable_count -= 1
                    mutable_count += 1
                else:
                    mutable_count -= 1
                    immutable_count += 1
        immutable_counts.append(immutable_count)
        mutable_counts.append(mutable_count)

        sa = t.get("scores_after", {})
        scores = [sa.get(str(i), 0) for i in range(5)]
        score_variances.append(np.var(scores))

    return {
        "immutable_counts": immutable_counts,
        "mutable_counts": mutable_counts,
        "adopted_turns": adopted_turns,
        "score_variances": score_variances,
        "total_turns": len(turns),
    }


# ================================================================
#  Figure 1: Parameter Timeline (4B vs 27B)
# ================================================================
def fig_parameter_timeline_focused(all_data):
    """Two-column (4B, 27B) × 3 rows (params). Large, readable."""
    fig, axes = plt.subplots(3, 2, figsize=(10, 5), sharex=True)

    sizes = ["4b", "27b"]
    labels = ["4B  (Exploratory)", "27B  (Oscillatory)"]
    trial_colors = [TRIAL_COLORS_4B, TRIAL_COLORS_27B]

    for col, (size, label, tcols) in enumerate(zip(sizes, labels, trial_colors)):
        timelines = extract_param_timelines(all_data[size])

        for row, param in enumerate(PLOT_PARAMS):
            ax = axes[row][col]

            for trial_idx, (tl, total_turns) in enumerate(timelines):
                trial_color = tcols[trial_idx % len(tcols)]
                pts = tl[param]
                if len(pts) > 1:
                    turns = [p[0] for p in pts] + [total_turns]
                    vals = [p[1] for p in pts] + [pts[-1][1]]
                    ax.step(turns, vals, where="post", alpha=0.7,
                            linewidth=1.8, color=trial_color,
                            label=f"Trial {trial_idx+1}" if row == 0 else None)
                else:
                    ax.axhline(y=pts[0][1], color=trial_color,
                               alpha=0.3, linestyle="--", linewidth=0.8)

            # Default value reference line
            ax.axhline(y=DEFAULTS[param], color="gray", alpha=0.4,
                       linestyle=":", linewidth=0.8)

            if col == 0:
                ax.set_ylabel(PARAM_DISPLAY[param], fontsize=10)
            if row == 0:
                ax.set_title(label, fontsize=12, fontweight="bold",
                             color=COLOR_4B if col == 0 else COLOR_27B)
            if row == 2:
                ax.set_xlabel("Turn")

    # Add legend for trials
    axes[0][0].legend(fontsize=7, loc="upper right", ncol=2,
                      handlelength=1.2, columnspacing=0.8)
    axes[0][1].legend(fontsize=7, loc="upper right", ncol=2,
                      handlelength=1.2, columnspacing=0.8)

    fig.suptitle("Game Parameter Evolution: Exploration vs Oscillation",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/fig_rule_trajectories_parameters.png",
                dpi=300, bbox_inches="tight")
    plt.close()
    print("[OK] fig_rule_trajectories_parameters.png")


# ================================================================
#  Figure 2: Mutability Evolution (4B only, with individual trials)
# ================================================================
def fig_mutability_focused(all_data):
    """Single large panel showing 4B's constitutional restructuring per trial."""
    trials_4b = all_data["4b"]
    n_trials = max(1, len(trials_4b))
    fig_width = max(10, 1.8 * n_trials)
    fig, axes = plt.subplots(1, n_trials, figsize=(fig_width, 2.8), sharey=True)
    if n_trials == 1:
        axes = np.array([axes])

    for trial_idx, trial_data in enumerate(trials_4b):
        ax = axes[trial_idx]
        dyn = compute_rule_dynamics(trial_data)
        n = len(dyn["immutable_counts"])
        turns = range(n)

        ax.fill_between(turns, 0, dyn["immutable_counts"],
                        alpha=0.5, color="#4477AA", label="Immutable")
        ax.fill_between(turns, dyn["immutable_counts"],
                        np.array(dyn["immutable_counts"]) + np.array(dyn["mutable_counts"]),
                        alpha=0.5, color="#EE6677", label="Mutable")

        # Mark TRANSMUTE events
        for at in dyn["adopted_turns"]:
            if at["change_type"] == "TRANSMUTE":
                ax.axvline(x=at["turn"], color="gold", alpha=0.6,
                           linewidth=1.0, linestyle="-")

        ax.axhline(y=16, color="steelblue", linestyle=":", alpha=0.4, linewidth=0.6)
        ax.set_title(f"Trial {trial_idx+1}", fontsize=9)
        ax.set_ylim(0, 35)
        ax.set_xlim(0, 50)
        if trial_idx == 0:
            ax.set_ylabel("Rule Count")
        ax.set_xlabel("Turn", fontsize=8)

        # Show final counts
        final_i = dyn["immutable_counts"][-1]
        final_m = dyn["mutable_counts"][-1]
        ax.text(48, 1, f"{final_i}/{final_m}", fontsize=7, ha="right",
                color="black", fontweight="bold")

    # Legend
    handles = [
        mpatches.Patch(color="#4477AA", alpha=0.5, label="Immutable"),
        mpatches.Patch(color="#EE6677", alpha=0.5, label="Mutable"),
        Line2D([0], [0], color="gold", linewidth=1.0, label="TRANSMUTE event"),
    ]
    axes[-1].legend(handles=handles, fontsize=7, loc="lower right")

    fig.suptitle("4B Constitutional Restructuring (only scale with adopted TRANSMUTE)",
                 fontsize=11, fontweight="bold", y=1.05)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/fig_rule_trajectories_mutability.png",
                dpi=300, bbox_inches="tight")
    plt.close()
    print("[OK] fig_rule_trajectories_mutability.png")


# ================================================================
#  Figure 3: Score Variance + Rule Events (4B vs 27B)
# ================================================================
def fig_score_variance_focused(all_data):
    """Two-panel: 4B and 27B score variance with rule adoption events."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.0))

    sizes = ["4b", "27b"]
    labels = ["4B  (Exploratory)", "27B  (Oscillatory)"]
    base_colors = [COLOR_4B, COLOR_27B]
    trial_colors_list = [TRIAL_COLORS_4B, TRIAL_COLORS_27B]

    for col, (size, label, base_col, tcols) in enumerate(
            zip(sizes, labels, base_colors, trial_colors_list)):
        ax = axes[col]
        trials = all_data[size]

        for trial_idx, trial_data in enumerate(trials):
            trial_color = tcols[trial_idx % len(tcols)]
            dyn = compute_rule_dynamics(trial_data)
            turns = range(len(dyn["score_variances"]))
            ax.plot(turns, dyn["score_variances"], alpha=0.6, linewidth=1.2,
                    color=trial_color, label=f"Trial {trial_idx+1}")

            # Mark structural changes (non-AMEND)
            for at in dyn["adopted_turns"]:
                if at["change_type"] in ("ADD", "REPEAL", "TRANSMUTE"):
                    ax.axvline(x=at["turn"], color=trial_color,
                               alpha=0.25, linewidth=0.6, linestyle=":")

        ax.set_title(label, fontsize=11, fontweight="bold", color=base_col)
        ax.set_xlabel("Turn")
        if col == 0:
            ax.set_ylabel("Score Variance")
        ax.legend(fontsize=7, loc="upper left", ncol=2,
                  handlelength=1.2, columnspacing=0.8)

    fig.suptitle("Score Dynamics: Rule Changes Drive Variance",
                 fontsize=12, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/score_variance_focused.png",
                dpi=300, bbox_inches="tight")
    plt.close()
    print("[OK] score_variance_focused.png")


# ================================================================
#  Figure 4: Rule Target Heatmap (keep as-is, already information-dense)
# ================================================================
# No change needed — the heatmap already shows all models in one panel.


# ================================================================
#  Appendix: Full 5-model versions (rename existing)
# ================================================================
def fig_parameter_timeline_full(all_data):
    """Full 5-model version for appendix."""
    fig, axes = plt.subplots(3, 5, figsize=(14, 7), sharex=True)
    fig.suptitle("Game Parameter Evolution (All Model Scales)", fontsize=13, y=1.01)

    for col_idx, size in enumerate(ALL_SIZES):
        timelines = extract_param_timelines(all_data[size])
        for row_idx, param in enumerate(PLOT_PARAMS):
            ax = axes[row_idx][col_idx]
            for trial_idx, (tl, total_turns) in enumerate(timelines):
                pts = tl[param]
                if len(pts) > 1:
                    turns_list = [p[0] for p in pts] + [total_turns]
                    vals = [p[1] for p in pts] + [pts[-1][1]]
                    ax.step(turns_list, vals, where="post", alpha=0.5,
                            linewidth=1.5, color=f"C{trial_idx}")
                else:
                    ax.axhline(y=pts[0][1], color="gray", alpha=0.3,
                               linestyle="--", linewidth=0.8)

            ax.axhline(y=DEFAULTS[param], color="gray", alpha=0.4,
                       linestyle=":", linewidth=0.8)
            if col_idx == 0:
                ax.set_ylabel(PARAM_DISPLAY[param], fontsize=9)
            if row_idx == 0:
                ax.set_title(ALL_LABELS[col_idx], fontsize=11)
            if row_idx == 2:
                ax.set_xlabel("Turn")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/parameter_timeline_full.png",
                dpi=300, bbox_inches="tight")
    plt.close()
    print("[OK] parameter_timeline_full.png (appendix)")


def fig_mutability_full(all_data):
    """Full 5-model version for appendix."""
    fig, axes = plt.subplots(1, 5, figsize=(14, 3), sharey=True)
    fig.suptitle("Constitutional Structure (All Model Scales)", fontsize=13, y=1.05)

    for idx, size in enumerate(ALL_SIZES):
        ax = axes[idx]
        trials = all_data[size]
        max_len = 0
        for trial in trials:
            dyn = compute_rule_dynamics(trial)
            n = len(dyn["immutable_counts"])
            max_len = max(max_len, n)

        immut_avg = np.zeros(max_len)
        mut_avg = np.zeros(max_len)
        counts = np.zeros(max_len)
        for trial in trials:
            dyn = compute_rule_dynamics(trial)
            n = len(dyn["immutable_counts"])
            immut_avg[:n] += dyn["immutable_counts"]
            mut_avg[:n] += dyn["mutable_counts"]
            counts[:n] += 1
        mask = counts > 0
        immut_avg[mask] /= counts[mask]
        mut_avg[mask] /= counts[mask]
        turns = range(max_len)
        ax.fill_between(turns, 0, immut_avg, alpha=0.4, color="steelblue")
        ax.fill_between(turns, immut_avg, immut_avg + mut_avg, alpha=0.4, color="coral")
        ax.set_title(ALL_LABELS[idx], fontsize=11)
        ax.set_xlabel("Turn")
        if idx == 0:
            ax.set_ylabel("Rule Count")
        ax.set_ylim(0, 35)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/mutability_full.png",
                dpi=300, bbox_inches="tight")
    plt.close()
    print("[OK] mutability_full.png (appendix)")


def fig_score_variance_full(all_data):
    """Full 5-model version for appendix."""
    fig, axes = plt.subplots(1, 5, figsize=(14, 3), sharey=False)
    fig.suptitle("Score Variance and Rule Events (All Model Scales)", fontsize=13, y=1.05)

    for idx, size in enumerate(ALL_SIZES):
        ax = axes[idx]
        for trial_idx, trial in enumerate(all_data[size]):
            dyn = compute_rule_dynamics(trial)
            turns = range(len(dyn["score_variances"]))
            ax.plot(turns, dyn["score_variances"], alpha=0.5, linewidth=1,
                    color=f"C{trial_idx}")
            for at in dyn["adopted_turns"]:
                if at["change_type"] in ("ADD", "REPEAL", "TRANSMUTE"):
                    ax.axvline(x=at["turn"], color=f"C{trial_idx}",
                               alpha=0.3, linewidth=0.5, linestyle=":")
        ax.set_title(ALL_LABELS[idx], fontsize=11)
        ax.set_xlabel("Turn")
        if idx == 0:
            ax.set_ylabel("Score Variance")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/score_variance_full.png",
                dpi=300, bbox_inches="tight")
    plt.close()
    print("[OK] score_variance_full.png (appendix)")


def main():
    print("Loading data...")
    all_data = load_all_data()
    for size in ALL_SIZES:
        print(f"  {size}: {len(all_data[size])} trials")

    print("\n--- Main text figures (4B vs 27B focused) ---")
    fig_parameter_timeline_focused(all_data)
    fig_mutability_focused(all_data)
    fig_score_variance_focused(all_data)

    print("\n--- Appendix figures (full 5-model) ---")
    fig_parameter_timeline_full(all_data)
    fig_mutability_full(all_data)
    fig_score_variance_full(all_data)

    print(f"\nAll figures saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
