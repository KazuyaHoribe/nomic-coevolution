#!/usr/bin/env python3
"""
Compute ALL metrics needed for the Nomic paper from 15-trial Qwen3.5 data.

Loads game_log.json from results_qwen35/{size}/trial_{1..15}/ for all 5 sizes.
Prints results in clear tables mapping directly to paper tables.
"""

import json
import math
import os
import re
from collections import Counter, defaultdict

# =============================================================================
# Configuration
# =============================================================================
BASE_DIR = "/home/kazuyahoribe/nomic/results_qwen35"
SIZES = ["0.8b", "2b", "4b", "9b", "27b"]
TRIALS = list(range(1, 16))
NUM_PLAYERS = 5


# =============================================================================
# Data Loading
# =============================================================================
def load_all_data():
    """Load all game_log.json and rules_final.json files."""
    data = {}
    for size in SIZES:
        data[size] = {"game_logs": [], "rules_final": []}
        for trial in TRIALS:
            gl_path = os.path.join(BASE_DIR, size, f"trial_{trial}", "game_log.json")
            rf_path = os.path.join(BASE_DIR, size, f"trial_{trial}", "rules_final.json")
            with open(gl_path) as f:
                data[size]["game_logs"].append(json.load(f))
            if os.path.exists(rf_path):
                with open(rf_path) as f:
                    data[size]["rules_final"].append(json.load(f))
            else:
                data[size]["rules_final"].append(None)
    return data


def is_valid(turn):
    """A valid proposal has change_type not None."""
    return turn.get("change_type") is not None


def is_adopted(turn):
    """An adopted proposal."""
    return turn.get("adopted") is True


# =============================================================================
# Table 1: Basic Game Outcomes
# =============================================================================
def compute_table1(data):
    print("=" * 80)
    print("TABLE 1: Basic Game Outcomes (15 trials)")
    print("=" * 80)
    header = f"{'Model':<8} {'Turns':>6} {'Valid':>6} {'Val%':>7} {'Adopted':>8} {'Adpt%':>7} {'Winners':>8}"
    print(header)
    print("-" * 80)

    for size in SIZES:
        total_turns = 0
        total_valid = 0
        total_adopted = 0
        total_winners = 0

        for gl in data[size]["game_logs"]:
            turns = gl["turns"]
            total_turns += len(turns)
            valid_proposals = [t for t in turns if is_valid(t)]
            total_valid += len(valid_proposals)
            total_adopted += sum(1 for t in valid_proposals if is_adopted(t))
            if gl.get("winner") is not None:
                total_winners += 1

        validity_rate = (total_valid / total_turns * 100) if total_turns > 0 else 0
        adoption_rate = (total_adopted / total_valid * 100) if total_valid > 0 else 0

        print(
            f"{size:<8} {total_turns:>6} {total_valid:>6} {validity_rate:>6.1f}% "
            f"{total_adopted:>8} {adoption_rate:>6.1f}% {total_winners:>8}"
        )

    print()


# =============================================================================
# Table 2: Change Type Distribution (VALID proposals only)
# =============================================================================
def compute_table2(data):
    print("=" * 80)
    print("TABLE 2: Change Type Distribution (valid proposals only, 15 trials)")
    print("=" * 80)
    header = (
        f"{'Model':<8} {'ADD':>6} {'AMEND':>7} {'REPEAL':>7} {'TRANS':>7} "
        f"{'Total':>6} {'EP_ct':>6} {'EP%':>7}"
    )
    print(header)
    print("-" * 80)

    for size in SIZES:
        ct_counts = Counter()
        ep_count = 0
        total_valid = 0

        for gl in data[size]["game_logs"]:
            for turn in gl["turns"]:
                if is_valid(turn):
                    total_valid += 1
                    ct_counts[turn["change_type"]] += 1
                    if turn.get("engine_patch") is not None:
                        ep_count += 1

        ep_pct = (ep_count / total_valid * 100) if total_valid > 0 else 0

        print(
            f"{size:<8} {ct_counts.get('ADD', 0):>6} {ct_counts.get('AMEND', 0):>7} "
            f"{ct_counts.get('REPEAL', 0):>7} {ct_counts.get('TRANSMUTE', 0):>7} "
            f"{total_valid:>6} {ep_count:>6} {ep_pct:>6.1f}%"
        )

    print()


# =============================================================================
# Table 3: Rule-Targeting Diversity (valid proposals only)
# =============================================================================
def compute_table3(data):
    print("=" * 80)
    print("TABLE 3: Rule-Targeting Diversity (valid proposals only, 15 trials)")
    print("=" * 80)
    header = f"{'Model':<8} {'Unique':>7} {'Entropy':>9} {'EP%':>7}"
    print(header)
    print("-" * 80)

    for size in SIZES:
        rule_counter = Counter()
        ep_count = 0
        total_valid = 0

        for gl in data[size]["game_logs"]:
            for turn in gl["turns"]:
                if is_valid(turn):
                    total_valid += 1
                    rn = turn.get("rule_number")
                    if rn is not None:
                        rule_counter[rn] += 1
                    if turn.get("engine_patch") is not None:
                        ep_count += 1

        # Shannon entropy
        total_targeted = sum(rule_counter.values())
        entropy = 0.0
        if total_targeted > 0:
            for count in rule_counter.values():
                p = count / total_targeted
                if p > 0:
                    entropy -= p * math.log2(p)

        ep_pct = (ep_count / total_valid * 100) if total_valid > 0 else 0

        print(
            f"{size:<8} {len(rule_counter):>7} {entropy:>9.3f} {ep_pct:>6.1f}%"
        )

    print()


# =============================================================================
# Table 4: Score Variance
# =============================================================================
def compute_table4(data):
    print("=" * 80)
    print("TABLE 4: Score Variance (15 trials)")
    print("=" * 80)
    header = f"{'Model':<8} {'Mean Var':>10} {'Std Var':>10} {'Note':>30}"
    print(header)
    print("-" * 80)

    for size in SIZES:
        trial_variances = []

        for trial_idx, gl in enumerate(data[size]["game_logs"]):
            final_scores = gl.get("final_scores", {})
            scores = [float(v) for v in final_scores.values()]
            if len(scores) >= 2:
                mean_score = sum(scores) / len(scores)
                variance = sum((s - mean_score) ** 2 for s in scores) / len(scores)
                trial_variances.append((trial_idx + 1, variance))

        variances = [v for _, v in trial_variances]
        mean_var = sum(variances) / len(variances) if variances else 0
        std_var = (
            (sum((v - mean_var) ** 2 for v in variances) / len(variances)) ** 0.5
            if variances
            else 0
        )

        note = ""
        if size == "9b":
            # Find outlier trial (highest variance)
            max_trial, max_var = max(trial_variances, key=lambda x: x[1])
            filtered = [v for t, v in trial_variances if t != max_trial]
            mean_filtered = sum(filtered) / len(filtered) if filtered else 0
            std_filtered = (
                (sum((v - mean_filtered) ** 2 for v in filtered) / len(filtered))
                ** 0.5
                if filtered
                else 0
            )
            note = f"excl T{max_trial}: {mean_filtered:.1f} +/- {std_filtered:.1f}"

        print(f"{size:<8} {mean_var:>10.1f} {std_var:>10.1f} {note:>30}")

        # Print per-trial details for 9b
        if size == "9b":
            print(f"         Per-trial variances:")
            for trial_num, var in trial_variances:
                marker = " <-- outlier" if var == max_var else ""
                print(f"           Trial {trial_num:>2}: {var:>10.1f}{marker}")

    print()


# =============================================================================
# Table 5: Voting Behavior
# =============================================================================
def compute_table5(data):
    print("=" * 80)
    print("TABLE 5: Voting Behavior (15 trials)")
    print("=" * 80)
    header = (
        f"{'Model':<8} {'TotalVotes':>11} {'Agree':>7} {'Disagree':>9} "
        f"{'Agree%':>8} {'SelfAgree%':>11} {'OtherAgree%':>12}"
    )
    print(header)
    print("-" * 80)

    for size in SIZES:
        total_votes = 0
        total_agree = 0
        total_disagree = 0
        self_agree = 0
        self_total = 0
        other_agree = 0
        other_total = 0

        for gl in data[size]["game_logs"]:
            for turn in gl["turns"]:
                if not is_valid(turn):
                    continue
                votes = turn.get("votes")
                if votes is None:
                    continue
                proposer = turn.get("player")
                for voter_id, vote in votes.items():
                    total_votes += 1
                    if vote:
                        total_agree += 1
                    else:
                        total_disagree += 1

                    if str(proposer) == str(voter_id):
                        self_total += 1
                        if vote:
                            self_agree += 1
                    else:
                        other_total += 1
                        if vote:
                            other_agree += 1

        agree_pct = (total_agree / total_votes * 100) if total_votes > 0 else 0
        self_pct = (self_agree / self_total * 100) if self_total > 0 else 0
        other_pct = (other_agree / other_total * 100) if other_total > 0 else 0

        print(
            f"{size:<8} {total_votes:>11} {total_agree:>7} {total_disagree:>9} "
            f"{agree_pct:>7.1f}% {self_pct:>10.1f}% {other_pct:>11.1f}%"
        )

    print()


# =============================================================================
# Parameter Evolution (adopted proposals with engine_patch)
# =============================================================================
def compute_parameter_evolution(data):
    print("=" * 80)
    print("PARAMETER EVOLUTION (adopted proposals with engine_patch, 15 trials)")
    print("=" * 80)

    for size in SIZES:
        adopted_ep = []
        param_counter = Counter()
        param_history = defaultdict(list)  # param -> list of values

        for gl in data[size]["game_logs"]:
            for turn in gl["turns"]:
                if is_valid(turn) and is_adopted(turn) and turn.get("engine_patch"):
                    adopted_ep.append(turn)
                    ep = turn["engine_patch"]
                    if isinstance(ep, dict):
                        for key, value in ep.items():
                            param_counter[key] += 1
                            param_history[key].append(value)

        # Count reversals: a parameter goes back to a previous value
        reversal_count = 0
        total_changes = sum(param_counter.values())
        for param, values in param_history.items():
            seen = set()
            for v in values:
                v_str = str(v)
                if v_str in seen:
                    reversal_count += 1
                seen.add(v_str)

        reversal_rate = (
            (reversal_count / total_changes * 100) if total_changes > 0 else 0
        )

        print(f"\n{size}:")
        print(f"  Total adopted parameter changes: {total_changes}")
        print(f"  Unique parameters targeted: {len(param_counter)}")
        print(f"  Reversal rate: {reversal_rate:.1f}%")
        print(f"  Parameter breakdown:")
        for param, count in param_counter.most_common():
            pct = count / total_changes * 100 if total_changes > 0 else 0
            print(f"    {param}: {count} ({pct:.1f}%)")

    print()


# =============================================================================
# Additional Metrics: AMEND Concentration
# =============================================================================
def compute_amend_concentration(data):
    print("=" * 80)
    print("AMEND CONCENTRATION (valid proposals, 15 trials)")
    print("=" * 80)

    for size in SIZES:
        total_valid = 0
        amend_count = 0

        for gl in data[size]["game_logs"]:
            for turn in gl["turns"]:
                if is_valid(turn):
                    total_valid += 1
                    if turn["change_type"] == "AMEND":
                        amend_count += 1

        pct = (amend_count / total_valid * 100) if total_valid > 0 else 0
        print(f"  {size}: {amend_count}/{total_valid} = {pct:.1f}%")

    print()


# =============================================================================
# 4B: Per-trial immutable/mutable rule counts from rules_final.json
# =============================================================================
def compute_4b_rule_counts(data):
    print("=" * 80)
    print("4B: Per-trial Rule Counts from rules_final.json")
    print("=" * 80)

    size = "4b"
    for trial_idx, rf in enumerate(data[size]["rules_final"]):
        if rf is None:
            print(f"  Trial {trial_idx + 1}: rules_final.json not found")
            continue
        rules = rf if isinstance(rf, list) else list(rf.values())
        immutable = sum(1 for r in rules if r.get("immutable") is True and r.get("active") is True)
        mutable = sum(1 for r in rules if r.get("immutable") is False and r.get("active") is True)
        inactive = sum(1 for r in rules if r.get("active") is False)
        total = len(rules)
        print(
            f"  Trial {trial_idx + 1:>2}: total={total:>3}, "
            f"immutable={immutable:>3}, mutable={mutable:>3}, inactive={inactive:>3}"
        )

    print()


# =============================================================================
# 4B: TRANSMUTE stats
# =============================================================================
def compute_4b_transmute(data):
    print("=" * 80)
    print("4B: TRANSMUTE Statistics")
    print("=" * 80)

    size = "4b"
    total_valid = 0
    transmute_count = 0

    for gl in data[size]["game_logs"]:
        for turn in gl["turns"]:
            if is_valid(turn):
                total_valid += 1
                if turn["change_type"] == "TRANSMUTE":
                    transmute_count += 1

    print(
        f"  4B: {transmute_count} out of {total_valid} valid proposals are TRANSMUTE "
        f"({transmute_count / total_valid * 100:.1f}%)"
    )
    print()


# =============================================================================
# Table 6: Reasoning Content Analysis
# =============================================================================
def compute_table6(data):
    print("=" * 80)
    print("TABLE 6: Reasoning Content Analysis (15 trials)")
    print("=" * 80)

    # Define pattern categories
    structure_patterns = [
        r"this will",
        r"this would",
        r"this could",
        r"result in",
        r"future turns?",
        r"lead to",
    ]
    other_modeling_patterns = [
        r"other player",
        r"they will",
        r"they would",
        r"coalition",
        r"opponents?",
        r"allies",
    ]
    self_interest_patterns = [
        r"my score",
        r"gives? me",
        r"I am currently",
        r"my position",
        r"benefit me",
        r"my advantage",
    ]
    rule_reference_patterns = [
        r"Rule \d+",
        r"unanimity",
        r"immutable",
        r"mutable",
        r"transmute",
    ]

    categories = {
        "Structure": structure_patterns,
        "Other-Model": other_modeling_patterns,
        "Self-Int": self_interest_patterns,
        "Rule-Ref": rule_reference_patterns,
    }

    header = (
        f"{'Model':<8} {'Structure':>10} {'Other-Mod':>10} {'Self-Int':>10} "
        f"{'Rule-Ref':>10} {'Composite':>10} {'AvgLen':>8}"
    )
    print(header)
    print("-" * 80)

    for size in SIZES:
        # Per-proposal analysis
        total_proposals = 0
        category_has_match = {cat: 0 for cat in categories}
        category_match_counts = {cat: 0 for cat in categories}
        total_length = 0

        for gl in data[size]["game_logs"]:
            for turn in gl["turns"]:
                raw = turn.get("proposal_raw")
                if raw is None or not isinstance(raw, str) or len(raw.strip()) == 0:
                    continue
                total_proposals += 1
                total_length += len(raw)

                for cat_name, patterns in categories.items():
                    match_count = 0
                    has_any = False
                    for pattern in patterns:
                        matches = re.findall(pattern, raw, re.IGNORECASE)
                        match_count += len(matches)
                        if matches:
                            has_any = True
                    if has_any:
                        category_has_match[cat_name] += 1
                    category_match_counts[cat_name] += match_count

        # Percentages (proposals with at least one match)
        pcts = {}
        avg_counts = {}
        for cat_name in categories:
            pcts[cat_name] = (
                (category_has_match[cat_name] / total_proposals * 100)
                if total_proposals > 0
                else 0
            )
            avg_counts[cat_name] = (
                (category_match_counts[cat_name] / total_proposals)
                if total_proposals > 0
                else 0
            )

        # Composite depth = sum of average match counts across 4 dimensions
        composite = sum(avg_counts.values())

        avg_len = total_length / total_proposals if total_proposals > 0 else 0

        print(
            f"{size:<8} {pcts['Structure']:>9.1f}% {pcts['Other-Model']:>9.1f}% "
            f"{pcts['Self-Int']:>9.1f}% {pcts['Rule-Ref']:>9.1f}% "
            f"{composite:>10.2f} {avg_len:>8.0f}"
        )

    print()

    # Also print raw match counts for reference
    print("  Raw average match counts per proposal:")
    header2 = f"{'Model':<8} {'Structure':>10} {'Other-Mod':>10} {'Self-Int':>10} {'Rule-Ref':>10}"
    print(f"  {header2}")
    print(f"  {'-' * 50}")

    for size in SIZES:
        total_proposals = 0
        category_match_counts = {cat: 0 for cat in categories}

        for gl in data[size]["game_logs"]:
            for turn in gl["turns"]:
                raw = turn.get("proposal_raw")
                if raw is None or not isinstance(raw, str) or len(raw.strip()) == 0:
                    continue
                total_proposals += 1

                for cat_name, patterns in categories.items():
                    for pattern in patterns:
                        matches = re.findall(pattern, raw, re.IGNORECASE)
                        category_match_counts[cat_name] += len(matches)

        avg_counts = {}
        for cat_name in categories:
            avg_counts[cat_name] = (
                (category_match_counts[cat_name] / total_proposals)
                if total_proposals > 0
                else 0
            )

        print(
            f"  {size:<8} {avg_counts['Structure']:>10.3f} {avg_counts['Other-Model']:>10.3f} "
            f"{avg_counts['Self-Int']:>10.3f} {avg_counts['Rule-Ref']:>10.3f}"
        )

    print()


# =============================================================================
# Detailed per-trial breakdown (useful for appendix / verification)
# =============================================================================
def compute_per_trial_details(data):
    print("=" * 80)
    print("PER-TRIAL DETAILS")
    print("=" * 80)

    for size in SIZES:
        print(f"\n--- {size} ---")
        header = (
            f"{'Trial':>6} {'Turns':>6} {'Valid':>6} {'Val%':>7} "
            f"{'Adopt':>6} {'Adpt%':>7} {'Winner':>8} {'ScoreVar':>10}"
        )
        print(header)

        for trial_idx, gl in enumerate(data[size]["game_logs"]):
            turns = gl["turns"]
            total = len(turns)
            valid = [t for t in turns if is_valid(t)]
            adopted = sum(1 for t in valid if is_adopted(t))
            winner = gl.get("winner")

            final_scores = gl.get("final_scores", {})
            scores = [float(v) for v in final_scores.values()]
            if len(scores) >= 2:
                mean_s = sum(scores) / len(scores)
                var_s = sum((s - mean_s) ** 2 for s in scores) / len(scores)
            else:
                var_s = 0

            val_pct = (len(valid) / total * 100) if total > 0 else 0
            adpt_pct = (adopted / len(valid) * 100) if len(valid) > 0 else 0
            winner_str = str(winner) if winner is not None else "-"

            print(
                f"{trial_idx + 1:>6} {total:>6} {len(valid):>6} {val_pct:>6.1f}% "
                f"{adopted:>6} {adpt_pct:>6.1f}% {winner_str:>8} {var_s:>10.1f}"
            )

    print()


# =============================================================================
# Invalid Reason Categorization
# =============================================================================
def compute_invalid_reasons(data):
    print("=" * 80)
    print("INVALID REASON CATEGORIZATION (15 trials)")
    print("=" * 80)

    for size in SIZES:
        reason_counter = Counter()
        total_invalid = 0

        for gl in data[size]["game_logs"]:
            for turn in gl["turns"]:
                if not is_valid(turn):
                    total_invalid += 1
                    reason = turn.get("invalid_reason", "unknown")
                    # Simplify reason for grouping
                    if reason:
                        # Take first part before ':'
                        simplified = reason.split(":")[0].strip() if ":" in reason else reason
                        reason_counter[simplified] += 1

        print(f"\n  {size} ({total_invalid} invalid):")
        for reason, count in reason_counter.most_common(10):
            pct = count / total_invalid * 100 if total_invalid > 0 else 0
            print(f"    {reason}: {count} ({pct:.1f}%)")

    print()


# =============================================================================
# Change type distribution for ADOPTED proposals (for comparison)
# =============================================================================
def compute_adopted_change_types(data):
    print("=" * 80)
    print("CHANGE TYPE DISTRIBUTION (adopted proposals only, 15 trials)")
    print("=" * 80)
    header = (
        f"{'Model':<8} {'ADD':>6} {'AMEND':>7} {'REPEAL':>7} {'TRANS':>7} "
        f"{'Total':>6} {'EP_ct':>6} {'EP%':>7}"
    )
    print(header)
    print("-" * 80)

    for size in SIZES:
        ct_counts = Counter()
        ep_count = 0
        total_adopted = 0

        for gl in data[size]["game_logs"]:
            for turn in gl["turns"]:
                if is_valid(turn) and is_adopted(turn):
                    total_adopted += 1
                    ct_counts[turn["change_type"]] += 1
                    if turn.get("engine_patch") is not None:
                        ep_count += 1

        ep_pct = (ep_count / total_adopted * 100) if total_adopted > 0 else 0

        print(
            f"{size:<8} {ct_counts.get('ADD', 0):>6} {ct_counts.get('AMEND', 0):>7} "
            f"{ct_counts.get('REPEAL', 0):>7} {ct_counts.get('TRANSMUTE', 0):>7} "
            f"{total_adopted:>6} {ep_count:>6} {ep_pct:>6.1f}%"
        )

    print()


# =============================================================================
# Main
# =============================================================================
def main():
    print("Loading data from all 15 trials for 5 model sizes...")
    data = load_all_data()
    print("Data loaded successfully.\n")

    compute_table1(data)
    compute_table2(data)
    compute_adopted_change_types(data)
    compute_table3(data)
    compute_table4(data)
    compute_table5(data)
    compute_parameter_evolution(data)
    compute_amend_concentration(data)
    compute_4b_rule_counts(data)
    compute_4b_transmute(data)
    compute_table6(data)
    compute_invalid_reasons(data)
    compute_per_trial_details(data)

    # Summary line
    print("=" * 80)
    print("ALL METRICS COMPUTED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":
    main()
