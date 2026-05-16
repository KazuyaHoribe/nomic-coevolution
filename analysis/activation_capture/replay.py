"""Prompt replay pipeline for hidden-state capture pilots."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from analysis.activation_capture.capture import HFActivationCapturer
from nomic_sim.engine.rule_engine import RuleEngine
from nomic_sim.llm.proposer import (
    ChangeType,
    RuleChangeProposal,
    build_proposal_prompt,
    parse_proposal,
)
from nomic_sim.llm.voter import build_vote_prompt
from nomic_sim.rules.initial_rules import load_initial_rules


@dataclass
class ReplayExample:
    """One replayable proposal or vote prompt."""

    kind: str
    source_game_log: str
    condition: str
    run_model: str
    turn: int
    acting_player: int
    observer_player: int | None
    prompt: str
    prompt_hash: str
    segment_char_spans: dict[str, list[int]]
    proposal_raw: str | None
    observed_vote: bool | None
    observed_reason: str | None
    adopted: bool | None
    invalid_reason: str | None


def build_examples_from_game_log(
    game_log_path: str | Path,
    *,
    include_kinds: set[str] | None = None,
    min_turn: int | None = None,
    max_turn: int | None = None,
) -> list[ReplayExample]:
    """Reconstruct proposal/vote prompts from a completed game log."""
    include_kinds = include_kinds or {"proposal", "vote"}
    path = Path(game_log_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    experiment_config = payload.get("experiment_config", {})
    condition = experiment_config.get("rule_intervention") or "baseline"
    run_model = experiment_config.get("model", "unknown")
    overrides = _normalize_rule_overrides(
        experiment_config.get("initial_rule_overrides")
    )

    engine = RuleEngine(load_initial_rules(overrides))
    scores = [0 for _ in range(int(payload.get("num_players", 0)))]
    examples: list[ReplayExample] = []

    for turn_record in payload.get("turns", []):
        turn = int(turn_record["turn"])
        if min_turn is not None and turn < min_turn:
            continue
        if max_turn is not None and turn > max_turn:
            continue
        player = int(turn_record["player"])
        rules_snapshot = engine.snapshot()
        proposal_raw = turn_record.get("proposal_raw")
        proposal = _proposal_from_turn_record(turn_record)

        if proposal_raw is not None and "proposal" in include_kinds:
            prompt = build_proposal_prompt(
                current_rules=rules_snapshot,
                scores=scores,
                turn=turn,
                agent_index=player,
            )
            segment_spans = _proposal_segment_spans(prompt, rules_snapshot, scores)
            examples.append(
                _make_example(
                    kind="proposal",
                    source_game_log=path,
                    condition=condition,
                    run_model=run_model,
                    turn=turn,
                    acting_player=player,
                    observer_player=None,
                    prompt=prompt,
                    segment_char_spans=segment_spans,
                    proposal_raw=proposal_raw,
                    observed_vote=None,
                    observed_reason=None,
                    adopted=turn_record.get("adopted"),
                    invalid_reason=turn_record.get("invalid_reason"),
                )
            )

        if (
            proposal is not None
            and turn_record.get("votes") is not None
            and "vote" in include_kinds
        ):
            votes = {
                int(voter_idx): bool(vote)
                for voter_idx, vote in turn_record["votes"].items()
            }
            vote_reasons = {
                int(voter_idx): reason
                for voter_idx, reason in (turn_record.get("vote_reasons") or {}).items()
            }
            for voter_idx, vote_value in votes.items():
                prompt = build_vote_prompt(
                    proposal=proposal,
                    current_rules=rules_snapshot,
                    voter_index=voter_idx,
                    proposer_index=player,
                )
                segment_spans = _vote_segment_spans(prompt, proposal, rules_snapshot)
                examples.append(
                    _make_example(
                        kind="vote",
                        source_game_log=path,
                        condition=condition,
                        run_model=run_model,
                        turn=turn,
                        acting_player=player,
                        observer_player=voter_idx,
                        prompt=prompt,
                        segment_char_spans=segment_spans,
                        proposal_raw=proposal_raw,
                        observed_vote=vote_value,
                        observed_reason=vote_reasons.get(voter_idx),
                        adopted=turn_record.get("adopted"),
                        invalid_reason=turn_record.get("invalid_reason"),
                    )
                )

        if proposal is not None and turn_record.get("adopted"):
            engine.apply_proposal(proposal)

        scores = _scores_after_to_list(turn_record.get("scores_after", {}), len(scores))

    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--game-log",
        action="append",
        dest="game_logs",
        required=True,
        help="Path to a game_log.json file. Repeat for multiple logs.",
    )
    parser.add_argument(
        "--kinds",
        nargs="+",
        choices=["proposal", "vote"],
        default=["proposal", "vote"],
        help="Prompt kinds to replay.",
    )
    parser.add_argument(
        "--hf-model-id",
        required=True,
        help="Transformers model id used for direct hidden-state capture.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where manifest and capture files will be written.",
    )
    parser.add_argument(
        "--max-examples-per-log",
        type=int,
        default=12,
        help="Cap proposal+vote examples taken from each game log.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=48,
        help="Greedy generation length for replay sanity checks.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device placement for Transformers model.",
    )
    parser.add_argument(
        "--torch-dtype",
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Torch dtype passed to model loading.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom model code when loading the HF checkpoint.",
    )
    parser.add_argument(
        "--min-turn",
        type=int,
        help="Optional minimum turn number to include.",
    )
    parser.add_argument(
        "--max-turn",
        type=int,
        help="Optional maximum turn number to include.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    capturer = HFActivationCapturer(
        model_id=args.hf_model_id,
        device=args.device,
        torch_dtype=args.torch_dtype,
        trust_remote_code=args.trust_remote_code,
    )

    manifest: dict[str, Any] = {
        "hf_model_id": args.hf_model_id,
        "device": args.device,
        "torch_dtype": args.torch_dtype,
        "trust_remote_code": args.trust_remote_code,
        "max_new_tokens": args.max_new_tokens,
        "examples": [],
    }

    include_kinds = set(args.kinds)
    example_counter = 0
    for game_log in args.game_logs:
        examples = build_examples_from_game_log(
            game_log,
            include_kinds=include_kinds,
            min_turn=args.min_turn,
            max_turn=args.max_turn,
        )
        if args.max_examples_per_log > 0:
            examples = examples[: args.max_examples_per_log]
        for example in examples:
            capture = capturer.capture(
                example.prompt,
                segment_char_spans={
                    name: (span[0], span[1])
                    for name, span in example.segment_char_spans.items()
                },
                max_new_tokens=args.max_new_tokens,
            )
            output_file = (
                output_dir / f"{example_counter:04d}_{capture.prompt_hash}.npz"
            )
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

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"saved {example_counter} replay captures to {output_dir}")


def _proposal_from_turn_record(
    turn_record: dict[str, Any],
) -> RuleChangeProposal | None:
    proposal_raw = turn_record.get("proposal_raw")
    if proposal_raw is None:
        return None
    try:
        return parse_proposal(proposal_raw)
    except Exception:
        change_type = turn_record.get("change_type")
        rule_number = turn_record.get("rule_number")
        if change_type is None or rule_number is None:
            return None
        try:
            parsed_change_type = ChangeType(change_type)
        except ValueError:
            return None
        rule_text = _extract_rule_text_from_raw(change_type, proposal_raw)
        return RuleChangeProposal(
            change_type=parsed_change_type,
            rule_number=int(rule_number),
            rule_text=rule_text,
            engine_patch=turn_record.get("engine_patch"),
            reason=_extract_reason_from_raw(proposal_raw),
            raw_response=proposal_raw,
        )


def _extract_reason_from_raw(proposal_raw: str) -> str:
    marker = "REASON:"
    if marker not in proposal_raw:
        return ""
    return proposal_raw.split(marker, 1)[1].strip()


def _extract_rule_text_from_raw(change_type: str, proposal_raw: str) -> str:
    if change_type == "REPEAL":
        return ""
    marker_map = {
        "ADD": "PROPOSED RULE",
        "AMEND": "AMEND RULE",
        "TRANSMUTE": "TRANSMUTE RULE",
    }
    marker = marker_map.get(change_type)
    if marker is None:
        return ""
    line = proposal_raw.splitlines()[0]
    if ":" not in line:
        return line.strip()
    return line.split(":", 1)[1].strip()


def _normalize_rule_overrides(
    raw_overrides: dict[str, Any] | dict[int, Any] | None,
) -> dict[int, dict[str, Any]] | None:
    if not raw_overrides:
        return None
    normalized: dict[int, dict[str, Any]] = {}
    for rule_number, attrs in raw_overrides.items():
        if not isinstance(attrs, dict):
            continue
        normalized[int(rule_number)] = attrs
    return normalized


def _scores_after_to_list(scores_after: dict[str, Any], num_players: int) -> list[int]:
    scores = [0 for _ in range(num_players)]
    for player, value in scores_after.items():
        scores[int(player)] = int(value)
    return scores


def _make_example(
    *,
    kind: str,
    source_game_log: Path,
    condition: str,
    run_model: str,
    turn: int,
    acting_player: int,
    observer_player: int | None,
    prompt: str,
    segment_char_spans: dict[str, tuple[int, int]],
    proposal_raw: str | None,
    observed_vote: bool | None,
    observed_reason: str | None,
    adopted: bool | None,
    invalid_reason: str | None,
) -> ReplayExample:
    from hashlib import sha256

    return ReplayExample(
        kind=kind,
        source_game_log=str(source_game_log),
        condition=condition,
        run_model=run_model,
        turn=turn,
        acting_player=acting_player,
        observer_player=observer_player,
        prompt=prompt,
        prompt_hash=sha256(prompt.encode("utf-8")).hexdigest()[:16],
        segment_char_spans={
            name: [span[0], span[1]] for name, span in segment_char_spans.items()
        },
        proposal_raw=proposal_raw,
        observed_vote=observed_vote,
        observed_reason=observed_reason,
        adopted=adopted,
        invalid_reason=invalid_reason,
    )


def _proposal_segment_spans(
    prompt: str,
    current_rules: list[dict[str, Any]],
    scores: list[int],
) -> dict[str, tuple[int, int]]:
    from nomic_sim.prompts.templates import format_rules_text, format_scores_text

    spans: dict[str, tuple[int, int]] = {}
    rules_text = format_rules_text(current_rules)
    scores_text = format_scores_text(scores)
    _maybe_add_span(spans, prompt, "rules_block", rules_text)
    _maybe_add_span(spans, prompt, "scores_block", scores_text)
    _maybe_add_span(
        spans,
        prompt,
        "instruction_block",
        "Propose one rule change. Use EXACTLY one of these formats:",
    )
    _add_rule_spans(spans, prompt, current_rules)
    return spans


def _vote_segment_spans(
    prompt: str,
    proposal: RuleChangeProposal,
    current_rules: list[dict[str, Any]],
) -> dict[str, tuple[int, int]]:
    from nomic_sim.llm.voter import _summarise_proposal
    from nomic_sim.prompts.templates import format_rules_text

    spans: dict[str, tuple[int, int]] = {}
    rules_text = format_rules_text(current_rules)
    proposal_text = _summarise_proposal(proposal)
    _maybe_add_span(spans, prompt, "proposal_block", proposal_text)
    _maybe_add_span(spans, prompt, "rules_block", rules_text)
    _maybe_add_span(
        spans,
        prompt,
        "instruction_block",
        "Vote on this proposal using EXACTLY this format:",
    )
    _add_rule_spans(spans, prompt, current_rules)
    return spans


def _add_rule_spans(
    spans: dict[str, tuple[int, int]],
    prompt: str,
    current_rules: list[dict[str, Any]],
) -> None:
    """Track rule-specific spans for intervention-sensitive rules."""
    for target in (203, 204, 206):
        for rule in current_rules:
            if rule["number"] != target:
                continue
            line = (
                f"Rule {target} "
                f"({'immutable' if rule.get('immutable', False) else 'mutable'}): "
                f"{rule['text']}"
            )
            _maybe_add_span(spans, prompt, f"rule_{target}_block", line)
            break


def _maybe_add_span(
    spans: dict[str, tuple[int, int]],
    prompt: str,
    name: str,
    needle: str,
) -> None:
    start = prompt.find(needle)
    if start == -1:
        return
    spans[name] = (start, start + len(needle))


if __name__ == "__main__":
    main()
