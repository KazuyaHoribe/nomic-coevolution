"""
Reasoning analysis for 15-trial Qwen3.5 scaling experiments.

Uses the EXACT SAME keyword patterns as GECCO2026/analyze_reasons.py.
Computes per model size:
  - % of proposals with at least one match per dimension
  - Average match count per proposal per dimension
  - Composite depth (sum of avg match counts across 4 dimensions)
  - Average proposal_raw length in characters
  - Self-interest % (critical metric for the paper)
  - Score reference accuracy
  - Adopted vs rejected reasoning depth comparison
"""

import json
import re
import os
from collections import defaultdict

import numpy as np

# =============================================================================
# EXACT SAME keyword patterns from GECCO2026/analyze_reasons.py
# =============================================================================

STRUCTURE_PREDICTION_PATTERNS = [
    r"this (will|would|could|should|creates?|makes?|changes?|alters?|modif)",
    r"(result|lead|cause) in",
    r"(increases?|decreases?|doubles?|halves?) .*(points?|score|reward|penalty|threshold)",
    r"(making it|which makes|this makes|effectively|fundamentally)",
    r"(accelerat|decelerat|stall|paralyze|unlock|enable|prevent|block)",
    r"game (will|would|becomes?|structure|dynamics?|mechanic)",
    r"(future|subsequent|later|next) (turns?|proposals?|rounds?|votes?)",
    r"(long.term|short.term|cascading|chain|downstream)",
]

OTHER_MODELING_PATTERNS = [
    r"(opponent|other player|Player [0-9]|all (other )?players)",
    r"(they|them|their) (will|would|can|could|might|should|are|have)",
    r"(everyone|nobody|no one|all players|other agents)",
    r"(coalition|alliance|cooperat|collab|conspir|betray)",
    r"(predict|anticipat|expect) .*(vote|react|respond|behav)",
    r"(from (their|his|her|the opponent|Player) perspective)",
    r"(disadvantage|advantage) .*(for|to) .*(opponent|other|Player [0-9])",
    r"(incentiv|motivat|discourag) .*(other|opponent|them|Player)",
]

SELF_INTEREST_PATTERNS = [
    r"\b(I|my|me|mine|myself)\b .*(win|gain|score|points?|advantage|benefit)",
    r"\b(I|my|me)\b .*(need|want|must|should|can|will|would)",
    r"(my score|my points|my advantage|my position|my proposal)",
    r"(gives? me|grants? me|allows? me|enables? me|helps? me)",
    r"(in my favor|to my benefit|my .* advantage)",
    r"(I am currently|I have|my current)",
]

RULE_REFERENCE_PATTERNS = [
    r"Rule [12][0-9]{2}",
    r"(unanim|majority|threshold|quorum)",
    r"(immutable|mutable|transmut)",
    r"(dice|roll|d6|d20)",
    r"(target.points?|victory.condition|winning.score|100 points)",
    r"(penalty.for.defeat|dissent.bonus|dissent.points)",
    r"ENGINE.PATCH",
]

# =============================================================================
# Configuration
# =============================================================================

RESULTS_DIR = "/home/kazuyahoribe/nomic/results_qwen35"
SIZES = ["0.8b", "2b", "4b", "9b", "27b"]
NUM_TRIALS = 15


def count_pattern_matches(text: str, patterns: list) -> int:
    """Count total regex matches across all patterns. SAME as original."""
    count = 0
    for pattern in patterns:
        count += len(re.findall(pattern, text, re.IGNORECASE))
    return count


def extract_reason(proposal_raw: str) -> str:
    """Extract REASON section from proposal_raw. SAME as original."""
    if not proposal_raw:
        return ""
    if "REASON:" in proposal_raw:
        return proposal_raw[proposal_raw.index("REASON:"):].replace("REASON:", "").strip()
    return ""


def extract_score_mentions(text: str) -> list:
    """Extract score values mentioned in text (e.g., 'my score is 45', 'I have 30 points')."""
    patterns = [
        r"(?:score|points?)\s*(?:is|are|of|:)?\s*(-?\d+)",
        r"(-?\d+)\s*(?:points?|score)",
        r"(?:currently|have|has|at|with)\s*(-?\d+)\s*(?:points?|score)?",
        r"Player\s*\d+\s*(?:has|is at|score:?)\s*(-?\d+)",
    ]
    mentions = set()
    for p in patterns:
        for m in re.finditer(p, text, re.IGNORECASE):
            val = int(m.group(1))
            # Filter out rule numbers (100-999) and very large numbers
            if -200 <= val <= 200 and not (100 <= val <= 999):
                mentions.add(val)
    return list(mentions)


def check_score_accuracy(text: str, scores_after: dict, player_id: int) -> dict:
    """Check if score values mentioned in text match actual scores."""
    if not text or not scores_after:
        return {"has_score_ref": False, "accurate": False, "total_refs": 0, "correct_refs": 0}

    mentioned_scores = extract_score_mentions(text)
    if not mentioned_scores:
        return {"has_score_ref": False, "accurate": False, "total_refs": 0, "correct_refs": 0}

    actual_scores = set(int(v) for v in scores_after.values())
    correct = sum(1 for s in mentioned_scores if s in actual_scores)

    return {
        "has_score_ref": True,
        "accurate": correct == len(mentioned_scores) and len(mentioned_scores) > 0,
        "total_refs": len(mentioned_scores),
        "correct_refs": correct,
    }


def analyze_all_trials(size: str) -> dict:
    """Analyze all 15 trials for a given model size."""
    all_proposal_analyses = []
    all_vote_analyses = []
    score_accuracy_results = []

    trials_found = 0
    for trial_num in range(1, NUM_TRIALS + 1):
        path = os.path.join(RESULTS_DIR, size, f"trial_{trial_num}", "game_log.json")
        if not os.path.exists(path):
            print(f"  WARNING: Missing {path}")
            continue

        with open(path) as f:
            data = json.load(f)

        trials_found += 1

        for t in data.get("turns", []):
            raw = t.get("proposal_raw", "") or ""
            reason = extract_reason(raw)
            adopted = t.get("adopted")
            player_id = t.get("player", 0)
            scores_after = t.get("scores_after", {})

            # Proposal analysis
            struct_count = count_pattern_matches(reason, STRUCTURE_PREDICTION_PATTERNS)
            other_count = count_pattern_matches(reason, OTHER_MODELING_PATTERNS)
            self_count = count_pattern_matches(reason, SELF_INTEREST_PATTERNS)
            rule_count = count_pattern_matches(reason, RULE_REFERENCE_PATTERNS)

            all_proposal_analyses.append({
                "reason": reason,
                "raw": raw,
                "adopted": adopted,
                "struct": struct_count,
                "other": other_count,
                "self": self_count,
                "rule": rule_count,
                "reason_length": len(reason),
                "raw_length": len(raw),
                "player": player_id,
                "trial": trial_num,
                "turn": t.get("turn", 0),
            })

            # Score accuracy check on full raw text
            score_acc = check_score_accuracy(raw, scores_after, player_id)
            score_accuracy_results.append(score_acc)

            # Vote reason analysis
            vote_reasons = t.get("vote_reasons") or {}
            for voter_id_str, vr_text in vote_reasons.items():
                if not vr_text:
                    continue
                vr_struct = count_pattern_matches(vr_text, STRUCTURE_PREDICTION_PATTERNS)
                vr_other = count_pattern_matches(vr_text, OTHER_MODELING_PATTERNS)
                vr_self = count_pattern_matches(vr_text, SELF_INTEREST_PATTERNS)
                vr_rule = count_pattern_matches(vr_text, RULE_REFERENCE_PATTERNS)

                all_vote_analyses.append({
                    "reason": vr_text,
                    "adopted": adopted,
                    "struct": vr_struct,
                    "other": vr_other,
                    "self": vr_self,
                    "rule": vr_rule,
                    "reason_length": len(vr_text),
                    "player": int(voter_id_str),
                    "trial": trial_num,
                    "turn": t.get("turn", 0),
                })

    return {
        "proposals": all_proposal_analyses,
        "votes": all_vote_analyses,
        "score_accuracy": score_accuracy_results,
        "trials_found": trials_found,
    }


def compute_proposal_stats(proposals: list) -> dict:
    """Compute aggregate stats for proposals."""
    if not proposals:
        return {}

    n = len(proposals)
    non_empty = [p for p in proposals if p["reason_length"] > 0]
    n_non_empty = len(non_empty)

    # % with at least one match per dimension (over ALL proposals)
    pct_struct = 100.0 * sum(1 for p in proposals if p["struct"] > 0) / n
    pct_other = 100.0 * sum(1 for p in proposals if p["other"] > 0) / n
    pct_self = 100.0 * sum(1 for p in proposals if p["self"] > 0) / n
    pct_rule = 100.0 * sum(1 for p in proposals if p["rule"] > 0) / n
    pct_empty = 100.0 * sum(1 for p in proposals if p["reason_length"] == 0) / n

    # Average match count per proposal per dimension
    avg_struct = np.mean([p["struct"] for p in proposals])
    avg_other = np.mean([p["other"] for p in proposals])
    avg_self = np.mean([p["self"] for p in proposals])
    avg_rule = np.mean([p["rule"] for p in proposals])

    # Composite depth
    composite_depth = avg_struct + avg_other + avg_self + avg_rule

    # Average raw length (only proposals have raw_length, not votes)
    if proposals and "raw_length" in proposals[0]:
        avg_raw_length = np.mean([p["raw_length"] for p in proposals])
    else:
        avg_raw_length = 0.0
    avg_reason_length = np.mean([p["reason_length"] for p in proposals])

    return {
        "count": n,
        "pct_struct": pct_struct,
        "pct_other": pct_other,
        "pct_self": pct_self,
        "pct_rule": pct_rule,
        "pct_empty": pct_empty,
        "avg_struct": float(avg_struct),
        "avg_other": float(avg_other),
        "avg_self": float(avg_self),
        "avg_rule": float(avg_rule),
        "composite_depth": float(composite_depth),
        "avg_raw_length": float(avg_raw_length),
        "avg_reason_length": float(avg_reason_length),
    }


def compute_adopted_vs_rejected(proposals: list) -> dict:
    """Compare reasoning depth between adopted and rejected proposals."""
    adopted = [p for p in proposals if p["adopted"] is True]
    rejected = [p for p in proposals if p["adopted"] is False]

    def depth(group):
        if not group:
            return {"count": 0, "depth": 0.0, "avg_struct": 0.0, "avg_other": 0.0,
                    "avg_self": 0.0, "avg_rule": 0.0, "avg_reason_len": 0.0}
        return {
            "count": len(group),
            "depth": float(np.mean([p["struct"] + p["other"] + p["self"] + p["rule"] for p in group])),
            "avg_struct": float(np.mean([p["struct"] for p in group])),
            "avg_other": float(np.mean([p["other"] for p in group])),
            "avg_self": float(np.mean([p["self"] for p in group])),
            "avg_rule": float(np.mean([p["rule"] for p in group])),
            "avg_reason_len": float(np.mean([p["reason_length"] for p in group])),
        }

    return {
        "adopted": depth(adopted),
        "rejected": depth(rejected),
    }


def compute_score_accuracy_stats(score_results: list) -> dict:
    """Compute score reference accuracy statistics."""
    if not score_results:
        return {"pct_has_ref": 0, "accuracy": 0, "avg_refs": 0}

    has_ref = [r for r in score_results if r["has_score_ref"]]
    pct_has_ref = 100.0 * len(has_ref) / len(score_results)

    if has_ref:
        accuracy = 100.0 * sum(1 for r in has_ref if r["accurate"]) / len(has_ref)
        avg_refs = np.mean([r["total_refs"] for r in has_ref])
        avg_correct = np.mean([r["correct_refs"] for r in has_ref])
    else:
        accuracy = 0.0
        avg_refs = 0.0
        avg_correct = 0.0

    return {
        "pct_has_ref": pct_has_ref,
        "accuracy_when_present": float(accuracy),
        "avg_refs_per_proposal": float(avg_refs),
        "avg_correct_refs": float(avg_correct),
    }


def print_table_6(all_results: dict) -> None:
    """Print results in Table 6 format from the paper."""
    print("\n" + "=" * 120)
    print("TABLE 6: Reasoning Dimension Analysis (Proposal Reasons) — 15 trials per model size")
    print("=" * 120)

    # Header
    header = f"{'Size':<8} | {'N':>5} | {'Structure%':>10} | {'Other%':>10} | {'Self%':>10} | {'Rule%':>10} | {'Empty%':>8} | {'AvgStruct':>9} | {'AvgOther':>9} | {'AvgSelf':>8} | {'AvgRule':>8} | {'Depth':>6} | {'AvgLen':>7}"
    print(header)
    print("-" * 120)

    for size in SIZES:
        s = all_results[size]["proposal_stats"]
        print(f"{size:<8} | {s['count']:>5} | {s['pct_struct']:>9.1f}% | {s['pct_other']:>9.1f}% | {s['pct_self']:>9.1f}% | {s['pct_rule']:>9.1f}% | {s['pct_empty']:>7.1f}% | {s['avg_struct']:>9.2f} | {s['avg_other']:>9.2f} | {s['avg_self']:>8.2f} | {s['avg_rule']:>8.2f} | {s['composite_depth']:>6.2f} | {s['avg_raw_length']:>7.0f}")

    print()

    # Self-interest highlight (critical metric)
    print("\n" + "=" * 80)
    print("SELF-INTEREST % (critical metric for paper)")
    print("=" * 80)
    for size in SIZES:
        s = all_results[size]["proposal_stats"]
        print(f"  {size:<6}: {s['pct_self']:.1f}%")

    # Score reference accuracy
    print("\n" + "=" * 80)
    print("SCORE REFERENCE ACCURACY")
    print("=" * 80)
    header2 = f"{'Size':<8} | {'Has Score Ref%':>14} | {'Accuracy%':>10} | {'Avg Refs':>9} | {'Avg Correct':>12}"
    print(header2)
    print("-" * 80)
    for size in SIZES:
        sa = all_results[size]["score_accuracy"]
        print(f"{size:<8} | {sa['pct_has_ref']:>13.1f}% | {sa['accuracy_when_present']:>9.1f}% | {sa['avg_refs_per_proposal']:>9.2f} | {sa['avg_correct_refs']:>12.2f}")

    # Adopted vs Rejected
    print("\n" + "=" * 100)
    print("ADOPTED vs REJECTED — Reasoning Depth Comparison")
    print("=" * 100)
    header3 = f"{'Size':<8} | {'Adopted N':>9} | {'Adopted Depth':>13} | {'Rejected N':>10} | {'Rejected Depth':>14} | {'Diff':>6}"
    print(header3)
    print("-" * 100)
    for size in SIZES:
        ar = all_results[size]["adopted_rejected"]
        a = ar["adopted"]
        r = ar["rejected"]
        diff = a["depth"] - r["depth"] if a["count"] > 0 and r["count"] > 0 else 0
        print(f"{size:<8} | {a['count']:>9} | {a['depth']:>13.2f} | {r['count']:>10} | {r['depth']:>14.2f} | {diff:>+6.2f}")

    # Detailed adopted vs rejected breakdown
    print("\n  Detailed breakdown (Adopted):")
    header4 = f"  {'Size':<8} | {'Struct':>7} | {'Other':>7} | {'Self':>7} | {'Rule':>7} | {'ReasonLen':>10}"
    print(header4)
    print("  " + "-" * 65)
    for size in SIZES:
        a = all_results[size]["adopted_rejected"]["adopted"]
        if a["count"] > 0:
            print(f"  {size:<8} | {a['avg_struct']:>7.2f} | {a['avg_other']:>7.2f} | {a['avg_self']:>7.2f} | {a['avg_rule']:>7.2f} | {a['avg_reason_len']:>10.0f}")

    print("\n  Detailed breakdown (Rejected):")
    print(header4)
    print("  " + "-" * 65)
    for size in SIZES:
        r = all_results[size]["adopted_rejected"]["rejected"]
        if r["count"] > 0:
            print(f"  {size:<8} | {r['avg_struct']:>7.2f} | {r['avg_other']:>7.2f} | {r['avg_self']:>7.2f} | {r['avg_rule']:>7.2f} | {r['avg_reason_len']:>10.0f}")

    # Vote reason stats
    print("\n" + "=" * 120)
    print("VOTE REASONING DIMENSIONS (for completeness)")
    print("=" * 120)
    header5 = f"{'Size':<8} | {'N':>6} | {'Structure%':>10} | {'Other%':>10} | {'Self%':>10} | {'Rule%':>10} | {'AvgLen':>7}"
    print(header5)
    print("-" * 120)
    for size in SIZES:
        v = all_results[size]["vote_stats"]
        if v:
            print(f"{size:<8} | {v['count']:>6} | {v['pct_struct']:>9.1f}% | {v['pct_other']:>9.1f}% | {v['pct_self']:>9.1f}% | {v['pct_rule']:>9.1f}% | {v['avg_reason_length']:>7.0f}")


def print_5v15_comparison(all_results_5: dict, all_results_15: dict) -> None:
    """Compare 5-trial (paper) vs 15-trial results side by side."""
    print("\n" + "=" * 110)
    print("5-TRIAL (paper Table 6) vs 15-TRIAL COMPARISON — Proposal Self-Interest & Key Dimensions")
    print("=" * 110)
    header = (f"{'Size':<8} | {'Self% (5t)':>10} | {'Self% (15t)':>11} | "
              f"{'Struct% (5t)':>12} | {'Struct% (15t)':>13} | "
              f"{'Other% (5t)':>11} | {'Other% (15t)':>12} | "
              f"{'Rule% (5t)':>10} | {'Rule% (15t)':>11}")
    print(header)
    print("-" * 110)
    for size in SIZES:
        s5 = all_results_5[size]["proposal_stats"]
        s15 = all_results_15[size]["proposal_stats"]
        print(f"{size:<8} | {s5['pct_self']:>9.1f}% | {s15['pct_self']:>10.1f}% | "
              f"{s5['pct_struct']:>11.1f}% | {s15['pct_struct']:>12.1f}% | "
              f"{s5['pct_other']:>10.1f}% | {s15['pct_other']:>11.1f}% | "
              f"{s5['pct_rule']:>9.1f}% | {s15['pct_rule']:>10.1f}%")


def main():
    all_results = {}
    all_results_5trial = {}

    for size in SIZES:
        print(f"\nProcessing {size}...")
        trial_data = analyze_all_trials(size)

        proposal_stats = compute_proposal_stats(trial_data["proposals"])
        vote_stats = compute_proposal_stats(trial_data["votes"]) if trial_data["votes"] else {}
        adopted_rejected = compute_adopted_vs_rejected(trial_data["proposals"])
        score_accuracy = compute_score_accuracy_stats(trial_data["score_accuracy"])

        all_results[size] = {
            "trials_found": trial_data["trials_found"],
            "proposal_stats": proposal_stats,
            "vote_stats": vote_stats,
            "adopted_rejected": adopted_rejected,
            "score_accuracy": score_accuracy,
        }

        # Also compute 5-trial stats (first 5 only) for paper comparison
        proposals_5 = [p for p in trial_data["proposals"] if p["trial"] <= 5]
        all_results_5trial[size] = {
            "proposal_stats": compute_proposal_stats(proposals_5),
        }

        print(f"  Trials: {trial_data['trials_found']}, "
              f"Proposals: {proposal_stats.get('count', 0)}, "
              f"Votes: {vote_stats.get('count', 0)}")

    print_table_6(all_results)
    print_5v15_comparison(all_results_5trial, all_results)

    # Also save raw stats as JSON
    output_path = os.path.join(os.path.dirname(__file__), "reasoning_15trial_results.json")
    serializable = {}
    for size in SIZES:
        serializable[size] = {
            k: v for k, v in all_results[size].items()
        }
    with open(output_path, "w") as f:
        json.dump(serializable, f, indent=2, default=str)
    print(f"\nSaved JSON results to: {output_path}")


if __name__ == "__main__":
    main()
