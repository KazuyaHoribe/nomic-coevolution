#!/usr/bin/env python3
"""
Comprehensive re-analysis of all 15 trials x 5 model sizes for the Qwen3.5 Nomic experiment.
Computes all paper metrics: Tables 1-4 + additional body metrics.
"""

import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
BASE_DIR = Path("/home/kazuyahoribe/nomic/results_qwen35")
MODEL_SIZES = ["0.8b", "2b", "4b", "9b", "27b"]
NUM_TRIALS = 15
NUM_PLAYERS = 5

# Reasoning content regex patterns
REASONING_PATTERNS = {
    "Structure": [
        r"this (will|would|could|should)",
        r"result in",
        r"future (turns?|proposals?)",
    ],
    "Other": [
        r"other player",
        r"they (will|would)",
        r"coalition",
        r"opponents?",
    ],
    "Self": [
        r"my score",
        r"gives? me",
        r"I am currently",
        r"my position",
        r"benefit me",
    ],
    "Rule Ref": [
        r"Rule \d+",
        r"unanimity",
        r"immutable",
        r"mutable",
        r"transmute",
    ],
}


def load_game_log(model: str, trial: int) -> dict | None:
    """Load a game_log.json file, return None if missing or invalid."""
    path = BASE_DIR / model / f"trial_{trial}" / "game_log.json"
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def load_rules_final(model: str, trial: int) -> list | None:
    """Load rules_final.json file."""
    path = BASE_DIR / model / f"trial_{trial}" / "rules_final.json"
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def shannon_entropy(counts: Counter) -> float:
    """Compute Shannon entropy (base 2) from a Counter."""
    total = sum(counts.values())
    if total == 0:
        return 0.0
    entropy = 0.0
    for count in counts.values():
        if count > 0:
            p = count / total
            entropy -= p * math.log2(p)
    return entropy


def check_reasoning_category(text: str, category: str) -> bool:
    """Check if text matches any pattern in the given reasoning category."""
    if not text:
        return False
    for pattern in REASONING_PATTERNS[category]:
        if re.search(pattern, text, re.IGNORECASE):
            return True
    return False


def compute_depth_score(text: str) -> float:
    """Compute reasoning depth as a composite of all four categories."""
    if not text:
        return 0.0
    score = 0.0
    for category in REASONING_PATTERNS:
        if check_reasoning_category(text, category):
            score += 1.0
    return score  # max 4.0


# ──────────────────────────────────────────────────────────────
# Step 1: Data Health Check
# ──────────────────────────────────────────────────────────────
print("=" * 80)
print("STEP 1: DATA HEALTH CHECK")
print("=" * 80)

health_data = {}
all_data = {}  # model -> trial -> game_log dict

for model in MODEL_SIZES:
    health_data[model] = {
        "exists": 0,
        "valid": 0,
        "total_turns": 0,
        "null_proposals": 0,
        "total_proposals": 0,
    }
    all_data[model] = {}
    for trial in range(1, NUM_TRIALS + 1):
        data = load_game_log(model, trial)
        if data is not None:
            health_data[model]["exists"] += 1
            turns = data.get("turns", [])
            if len(turns) > 0:
                health_data[model]["valid"] += 1
                health_data[model]["total_turns"] += len(turns)
                null_count = sum(
                    1 for t in turns if t.get("proposal_raw") is None
                )
                health_data[model]["null_proposals"] += null_count
                health_data[model]["total_proposals"] += len(turns)
                all_data[model][trial] = data

print(f"\n{'Model':<8} {'Exist':>6} {'Valid':>6} {'Turns':>7} {'NullProp':>9} {'TotalProp':>10} {'Null%':>7}")
print("-" * 60)
for model in MODEL_SIZES:
    h = health_data[model]
    null_pct = (
        (h["null_proposals"] / h["total_proposals"] * 100)
        if h["total_proposals"] > 0
        else 0
    )
    print(
        f"{model:<8} {h['exists']:>6} {h['valid']:>6} "
        f"{h['total_turns']:>7} {h['null_proposals']:>9} "
        f"{h['total_proposals']:>10} {null_pct:>6.1f}%"
    )

total_files = sum(h["exists"] for h in health_data.values())
total_valid = sum(h["valid"] for h in health_data.values())
print(f"\nTotal: {total_files}/75 files exist, {total_valid}/75 valid")


# ──────────────────────────────────────────────────────────────
# Step 2A: Table 1 - Basic Outcomes + Score Dynamics
# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("TABLE 1: BASIC OUTCOMES + SCORE DYNAMICS (15 trials)")
print("=" * 80)

table1 = {}
for model in MODEL_SIZES:
    total_turns = 0
    total_valid = 0
    total_adopted = 0
    total_proposals = 0
    winners = 0
    score_variances = []

    for trial in range(1, NUM_TRIALS + 1):
        data = all_data[model].get(trial)
        if data is None:
            continue

        turns = data["turns"]
        total_turns += len(turns)

        for t in turns:
            total_proposals += 1
            is_valid = t.get("proposal_raw") is not None
            if is_valid:
                total_valid += 1
                if t.get("adopted"):
                    total_adopted += 1

        if data.get("winner") is not None:
            winners += 1

        # Score variance from final_scores
        final_scores = data.get("final_scores", {})
        if final_scores:
            scores = list(final_scores.values())
            if len(scores) > 0:
                mean_score = sum(scores) / len(scores)
                variance = sum((s - mean_score) ** 2 for s in scores) / len(scores)
                score_variances.append(variance)

    valid_pct = (total_valid / total_proposals * 100) if total_proposals > 0 else 0
    adopt_pct = (total_adopted / total_valid * 100) if total_valid > 0 else 0
    mean_var = sum(score_variances) / len(score_variances) if score_variances else 0
    std_var = (
        (
            sum((v - mean_var) ** 2 for v in score_variances) / len(score_variances)
        )
        ** 0.5
        if score_variances
        else 0
    )

    table1[model] = {
        "total_turns": total_turns,
        "total_proposals": total_proposals,
        "total_valid": total_valid,
        "total_adopted": total_adopted,
        "valid_pct": valid_pct,
        "adopt_pct": adopt_pct,
        "winners": winners,
        "mean_var": mean_var,
        "std_var": std_var,
    }

print(
    f"\n{'Model':<8} {'Turns':>6} {'Valid':>6} {'Valid%':>7} "
    f"{'Adopt':>6} {'Adopt%':>7} {'Winners':>8} {'ScoreVar (mean +/- std)':>25}"
)
print("-" * 85)
for model in MODEL_SIZES:
    t = table1[model]
    print(
        f"{model:<8} {t['total_turns']:>6} {t['total_valid']:>6} "
        f"{t['valid_pct']:>6.1f}% {t['total_adopted']:>6} "
        f"{t['adopt_pct']:>6.1f}% {t['winners']:>8} "
        f"{t['mean_var']:>10.1f} +/- {t['std_var']:<10.1f}"
    )


# ──────────────────────────────────────────────────────────────
# Step 2B: Table 2 - Change Types + Diversity
# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("TABLE 2: CHANGE TYPES + DIVERSITY (15 trials)")
print("=" * 80)

table2 = {}
for model in MODEL_SIZES:
    change_counts = Counter()
    rule_targets = Counter()
    ep_count = 0
    valid_count = 0

    for trial in range(1, NUM_TRIALS + 1):
        data = all_data[model].get(trial)
        if data is None:
            continue

        for t in data["turns"]:
            if t.get("proposal_raw") is None:
                continue
            valid_count += 1
            ct = t.get("change_type")
            if ct:
                change_counts[ct] += 1
            rn = t.get("rule_number")
            if rn is not None:
                rule_targets[rn] += 1
            if t.get("engine_patch") is not None and t.get("engine_patch") != {}:
                ep_count += 1

    unique_rules = len(rule_targets)
    entropy = shannon_entropy(rule_targets)
    ep_pct = (ep_count / valid_count * 100) if valid_count > 0 else 0

    table2[model] = {
        "ADD": change_counts.get("ADD", 0),
        "AMEND": change_counts.get("AMEND", 0),
        "REPEAL": change_counts.get("REPEAL", 0),
        "TRANSMUTE": change_counts.get("TRANSMUTE", 0),
        "unique_rules": unique_rules,
        "entropy": entropy,
        "ep_count": ep_count,
        "ep_pct": ep_pct,
        "valid_count": valid_count,
    }

print(
    f"\n{'Model':<8} {'ADD':>5} {'AMEND':>6} {'REPEAL':>7} {'TRANS':>6} "
    f"{'Uniq':>5} {'Entropy':>8} {'EP':>5} {'EP%':>6}"
)
print("-" * 70)
for model in MODEL_SIZES:
    t = table2[model]
    print(
        f"{model:<8} {t['ADD']:>5} {t['AMEND']:>6} {t['REPEAL']:>7} "
        f"{t['TRANSMUTE']:>6} {t['unique_rules']:>5} {t['entropy']:>8.3f} "
        f"{t['ep_count']:>5} {t['ep_pct']:>5.1f}%"
    )


# ──────────────────────────────────────────────────────────────
# Step 2C: Table 3 - Voting Behavior
# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("TABLE 3: VOTING BEHAVIOR (15 trials)")
print("=" * 80)

table3 = {}
for model in MODEL_SIZES:
    unanimous_for = 0
    unanimous_against = 0
    split = 0
    total_votes = 0

    for trial in range(1, NUM_TRIALS + 1):
        data = all_data[model].get(trial)
        if data is None:
            continue

        for t in data["turns"]:
            votes = t.get("votes")
            if votes is None:
                continue

            # votes is a dict like {"0": true, "1": false, ...}
            if isinstance(votes, dict):
                vote_values = list(votes.values())
            elif isinstance(votes, list):
                # Handle list format if it exists
                vote_values = [
                    v.get("vote", False) if isinstance(v, dict) else v
                    for v in votes
                ]
            else:
                continue

            if len(vote_values) == 0:
                continue

            total_votes += 1
            all_for = all(v is True for v in vote_values)
            all_against = all(v is False for v in vote_values)

            if all_for:
                unanimous_for += 1
            elif all_against:
                unanimous_against += 1
            else:
                split += 1

    table3[model] = {
        "unanimous_for": unanimous_for,
        "unanimous_against": unanimous_against,
        "split": split,
        "total": total_votes,
    }

print(
    f"\n{'Model':<8} {'Unan For':>9} {'Unan Agst':>10} {'Split':>6} {'Total':>6} "
    f"{'UnanFor%':>9} {'UnanAgst%':>10} {'Split%':>7}"
)
print("-" * 75)
for model in MODEL_SIZES:
    t = table3[model]
    total = t["total"] if t["total"] > 0 else 1
    print(
        f"{model:<8} {t['unanimous_for']:>9} {t['unanimous_against']:>10} "
        f"{t['split']:>6} {t['total']:>6} "
        f"{t['unanimous_for']/total*100:>8.1f}% "
        f"{t['unanimous_against']/total*100:>9.1f}% "
        f"{t['split']/total*100:>6.1f}%"
    )


# ──────────────────────────────────────────────────────────────
# Step 2D: Table 4 - Reasoning Content
# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("TABLE 4: REASONING CONTENT (15 trials)")
print("=" * 80)

table4 = {}
for model in MODEL_SIZES:
    counts = {cat: 0 for cat in REASONING_PATTERNS}
    depth_scores = []
    valid_count = 0

    for trial in range(1, NUM_TRIALS + 1):
        data = all_data[model].get(trial)
        if data is None:
            continue

        for t in data["turns"]:
            text = t.get("proposal_raw")
            if text is None:
                continue
            valid_count += 1

            d = compute_depth_score(text)
            depth_scores.append(d)

            for cat in REASONING_PATTERNS:
                if check_reasoning_category(text, cat):
                    counts[cat] += 1

    mean_depth = (
        sum(depth_scores) / len(depth_scores) if depth_scores else 0
    )
    std_depth = (
        (
            sum((d - mean_depth) ** 2 for d in depth_scores) / len(depth_scores)
        )
        ** 0.5
        if depth_scores
        else 0
    )

    table4[model] = {
        "Structure%": (counts["Structure"] / valid_count * 100) if valid_count > 0 else 0,
        "Other%": (counts["Other"] / valid_count * 100) if valid_count > 0 else 0,
        "Self%": (counts["Self"] / valid_count * 100) if valid_count > 0 else 0,
        "RuleRef%": (counts["Rule Ref"] / valid_count * 100) if valid_count > 0 else 0,
        "mean_depth": mean_depth,
        "std_depth": std_depth,
        "valid_count": valid_count,
    }

print(
    f"\n{'Model':<8} {'Struct%':>8} {'Other%':>8} {'Self%':>7} "
    f"{'RuleRef%':>8} {'Depth (mean +/- std)':>22} {'N':>5}"
)
print("-" * 75)
for model in MODEL_SIZES:
    t = table4[model]
    print(
        f"{model:<8} {t['Structure%']:>7.1f}% {t['Other%']:>7.1f}% "
        f"{t['Self%']:>6.1f}% {t['RuleRef%']:>7.1f}% "
        f"{t['mean_depth']:>8.2f} +/- {t['std_depth']:<8.2f} {t['valid_count']:>5}"
    )


# ──────────────────────────────────────────────────────────────
# Step 2E: Additional Metrics
# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("ADDITIONAL METRICS")
print("=" * 80)

# --- 4B Immutable/Mutable Final Counts ---
print("\n--- 4B Immutable/Mutable Final Rule Counts per Trial ---")
print(f"{'Trial':>6} {'Immutable':>10} {'Mutable':>8} {'Total':>6} {'Active':>7}")
print("-" * 45)
for trial in range(1, NUM_TRIALS + 1):
    rf = load_rules_final("4b", trial)
    if rf is None:
        print(f"{trial:>6} {'N/A':>10}")
        continue
    immutable = sum(1 for r in rf if r.get("immutable", False))
    mutable = sum(1 for r in rf if not r.get("immutable", False))
    active = sum(1 for r in rf if r.get("active", True))
    print(f"{trial:>6} {immutable:>10} {mutable:>8} {len(rf):>6} {active:>7}")


# --- Reversal Rate ---
print("\n--- Reversal Rates (parameter returns to previous value) ---")
print(f"{'Model':<8} {'Reversals':>10} {'Adopted w/ EP':>14} {'Rate%':>7}")
print("-" * 45)

for model in MODEL_SIZES:
    reversal_count = 0
    adopted_ep_count = 0

    for trial in range(1, NUM_TRIALS + 1):
        data = all_data[model].get(trial)
        if data is None:
            continue

        # Track parameter history: param_name -> list of values
        param_history: dict[str, list] = defaultdict(list)
        turns = data["turns"]

        for t in turns:
            ep = t.get("engine_patch")
            if ep is None or ep == {} or not t.get("adopted"):
                continue

            adopted_ep_count += 1
            is_reversal = False

            for param, value in ep.items():
                # Check if this value was previously held
                if value in param_history[param]:
                    is_reversal = True
                param_history[param].append(value)

            if is_reversal:
                reversal_count += 1

    rate = (reversal_count / adopted_ep_count * 100) if adopted_ep_count > 0 else 0
    print(f"{model:<8} {reversal_count:>10} {adopted_ep_count:>14} {rate:>6.1f}%")


# --- Unique Parameters Modified ---
print("\n--- Unique Parameters Modified (via engine_patch, adopted only) ---")
print(f"{'Model':<8} {'Unique Params':>14} {'Params List'}")
print("-" * 70)
for model in MODEL_SIZES:
    all_params = set()
    for trial in range(1, NUM_TRIALS + 1):
        data = all_data[model].get(trial)
        if data is None:
            continue
        for t in data["turns"]:
            ep = t.get("engine_patch")
            if ep and t.get("adopted"):
                all_params.update(ep.keys())
    params_str = ", ".join(sorted(all_params))
    print(f"{model:<8} {len(all_params):>14} {params_str}")


# --- 27B: Changes targeting penalty_for_defeat ---
print("\n--- 27B: Changes Targeting penalty_for_defeat ---")
pfd_total = 0
pfd_adopted = 0
pfd_values = []
for trial in range(1, NUM_TRIALS + 1):
    data = all_data["27b"].get(trial)
    if data is None:
        continue
    for t in data["turns"]:
        ep = t.get("engine_patch")
        if ep and "penalty_for_defeat" in ep:
            pfd_total += 1
            if t.get("adopted"):
                pfd_adopted += 1
                pfd_values.append(ep["penalty_for_defeat"])

print(f"Total proposals with penalty_for_defeat: {pfd_total}")
print(f"Adopted: {pfd_adopted}")
print(f"Values set: {pfd_values}")
if pfd_values:
    print(f"Value distribution: {Counter(pfd_values)}")


# ──────────────────────────────────────────────────────────────
# Per-trial breakdown tables
# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("PER-TRIAL SCORE VARIANCE BREAKDOWN")
print("=" * 80)

for model in MODEL_SIZES:
    print(f"\n--- {model} ---")
    print(f"{'Trial':>6} {'FinalScores':>40} {'Variance':>10} {'Winner':>8}")
    print("-" * 70)
    for trial in range(1, NUM_TRIALS + 1):
        data = all_data[model].get(trial)
        if data is None:
            print(f"{trial:>6} {'N/A':>40}")
            continue
        fs = data.get("final_scores", {})
        scores = list(fs.values())
        if scores:
            mean_s = sum(scores) / len(scores)
            var = sum((s - mean_s) ** 2 for s in scores) / len(scores)
        else:
            var = 0
        winner = data.get("winner")
        winner_str = str(winner) if winner is not None else "-"
        scores_str = str(scores)
        if len(scores_str) > 38:
            scores_str = scores_str[:38] + ".."
        print(f"{trial:>6} {scores_str:>40} {var:>10.1f} {winner_str:>8}")


# ──────────────────────────────────────────────────────────────
# Per-trial adoption rate breakdown
# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("PER-TRIAL ADOPTION RATE BREAKDOWN")
print("=" * 80)

for model in MODEL_SIZES:
    print(f"\n--- {model} ---")
    print(f"{'Trial':>6} {'Turns':>6} {'Valid':>6} {'Adopted':>8} {'Valid%':>7} {'Adopt%':>8}")
    print("-" * 50)
    trial_adopt_rates = []
    for trial in range(1, NUM_TRIALS + 1):
        data = all_data[model].get(trial)
        if data is None:
            print(f"{trial:>6} {'N/A':>6}")
            continue
        turns = data["turns"]
        n_turns = len(turns)
        n_valid = sum(1 for t in turns if t.get("proposal_raw") is not None)
        n_adopted = sum(
            1 for t in turns
            if t.get("proposal_raw") is not None and t.get("adopted")
        )
        vp = (n_valid / n_turns * 100) if n_turns > 0 else 0
        ap = (n_adopted / n_valid * 100) if n_valid > 0 else 0
        trial_adopt_rates.append(ap)
        print(f"{trial:>6} {n_turns:>6} {n_valid:>6} {n_adopted:>8} {vp:>6.1f}% {ap:>7.1f}%")
    if trial_adopt_rates:
        mean_ar = sum(trial_adopt_rates) / len(trial_adopt_rates)
        std_ar = (
            sum((r - mean_ar) ** 2 for r in trial_adopt_rates) / len(trial_adopt_rates)
        ) ** 0.5
        print(f"{'Mean':>6} {'':>6} {'':>6} {'':>8} {'':>7} {mean_ar:>7.1f}%")
        print(f"{'Std':>6} {'':>6} {'':>6} {'':>8} {'':>7} {std_ar:>7.1f}%")


# ──────────────────────────────────────────────────────────────
# Summary comparison table (paper-ready)
# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("PAPER-READY SUMMARY (all 15 trials)")
print("=" * 80)

print("\n--- Table 1: Basic Outcomes ---")
print(f"{'Model':<8} {'Turns':>6} {'Valid%':>7} {'Adopt%':>7} {'W/15':>5} {'ScoreVar':>18}")
print("-" * 55)
for model in MODEL_SIZES:
    t = table1[model]
    print(
        f"{model:<8} {t['total_turns']:>6} {t['valid_pct']:>6.1f}% "
        f"{t['adopt_pct']:>6.1f}% {t['winners']:>4}/15 "
        f"{t['mean_var']:>7.1f} +/- {t['std_var']:<7.1f}"
    )

print("\n--- Table 2: Change Types + Diversity ---")
print(f"{'Model':<8} {'ADD':>5} {'AMEND':>6} {'REPEAL':>7} {'TRANS':>6} {'UniqueR':>8} {'H':>6} {'EP%':>6}")
print("-" * 58)
for model in MODEL_SIZES:
    t = table2[model]
    print(
        f"{model:<8} {t['ADD']:>5} {t['AMEND']:>6} {t['REPEAL']:>7} "
        f"{t['TRANSMUTE']:>6} {t['unique_rules']:>8} {t['entropy']:>6.2f} "
        f"{t['ep_pct']:>5.1f}%"
    )

print("\n--- Table 3: Voting Behavior ---")
print(f"{'Model':<8} {'UnanFor':>8} {'UnanAgst':>9} {'Split':>6} {'Total':>6} {'UF%':>6} {'UA%':>6} {'Sp%':>6}")
print("-" * 60)
for model in MODEL_SIZES:
    t = table3[model]
    total = t["total"] if t["total"] > 0 else 1
    print(
        f"{model:<8} {t['unanimous_for']:>8} {t['unanimous_against']:>9} "
        f"{t['split']:>6} {t['total']:>6} "
        f"{t['unanimous_for']/total*100:>5.1f}% "
        f"{t['unanimous_against']/total*100:>5.1f}% "
        f"{t['split']/total*100:>5.1f}%"
    )

print("\n--- Table 4: Reasoning Content ---")
print(f"{'Model':<8} {'Struct%':>8} {'Other%':>8} {'Self%':>7} {'RuleRef%':>9} {'Depth':>16}")
print("-" * 62)
for model in MODEL_SIZES:
    t = table4[model]
    print(
        f"{model:<8} {t['Structure%']:>7.1f}% {t['Other%']:>7.1f}% "
        f"{t['Self%']:>6.1f}% {t['RuleRef%']:>8.1f}% "
        f"{t['mean_depth']:>6.2f} +/- {t['std_depth']:<5.2f}"
    )

print("\n--- Additional: Reversal & Parameter Diversity ---")
for model in MODEL_SIZES:
    reversal_count = 0
    adopted_ep_count = 0
    all_params = set()

    for trial in range(1, NUM_TRIALS + 1):
        data = all_data[model].get(trial)
        if data is None:
            continue
        param_history: dict[str, list] = defaultdict(list)
        for t in data["turns"]:
            ep = t.get("engine_patch")
            if ep and t.get("adopted"):
                adopted_ep_count += 1
                all_params.update(ep.keys())
                is_rev = False
                for param, val in ep.items():
                    if val in param_history[param]:
                        is_rev = True
                    param_history[param].append(val)
                if is_rev:
                    reversal_count += 1

    rev_rate = (reversal_count / adopted_ep_count * 100) if adopted_ep_count > 0 else 0
    print(
        f"  {model}: {len(all_params)} unique params, "
        f"{reversal_count}/{adopted_ep_count} reversals ({rev_rate:.1f}%)"
    )

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)
