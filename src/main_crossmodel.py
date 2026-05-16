#!/usr/bin/env python3
"""Nomic cross-model experiment — different model sizes play together.

Each player can use a different model and connect to a different Ollama server,
avoiding model-swap overhead by keeping each model loaded on a dedicated server.
"""

from __future__ import annotations

import argparse
import json

from nomic_sim.experiment.interventions import (
    RULE_INTERVENTION_CHOICES,
    get_rule_intervention_overrides,
    merge_rule_overrides,
)
from nomic_sim.game.game import NomicGame
from nomic_sim.llm.provider import LLMConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cross-model Nomic simulation")
    parser.add_argument(
        "--player-configs",
        required=True,
        help=(
            "JSON array of player configs. Each entry has 'model' and optional 'host'. "
            'Example: \'[{"model":"qwen3.5:4b","host":"http://localhost:11434"},'
            '{"model":"qwen3.5:27b","host":"http://localhost:11435"}]\''
        ),
    )
    parser.add_argument("--turns", type=int, default=50)
    parser.add_argument("--output", default="results_crossmodel")
    parser.add_argument(
        "--rule-intervention",
        choices=RULE_INTERVENTION_CHOICES,
        default=None,
        help="Apply one canonical single-factor initial rule intervention.",
    )
    parser.add_argument(
        "--initial-rule-overrides",
        default=None,
        help="JSON object mapping rule numbers to initial patch attributes.",
    )
    parser.add_argument(
        "--default-host",
        default="http://localhost:11434",
        help="Default Ollama host (used when player config omits 'host')",
    )
    args = parser.parse_args()

    player_specs = json.loads(args.player_configs)
    if not isinstance(player_specs, list) or len(player_specs) < 2:
        raise ValueError(
            "--player-configs must be a JSON array with at least 2 players"
        )

    initial_rule_overrides = get_rule_intervention_overrides(args.rule_intervention)
    if args.initial_rule_overrides:
        cli_overrides = {
            int(rule_number): attrs
            for rule_number, attrs in json.loads(args.initial_rule_overrides).items()
        }
        initial_rule_overrides = merge_rule_overrides(
            initial_rule_overrides,
            cli_overrides,
        )

    players: list[LLMConfig] = []
    model_names: list[str] = []
    host_map: dict[str, str] = {}
    for i, spec in enumerate(player_specs):
        model = spec.get("model", "qwen3.5:4b")
        host = spec.get("host", args.default_host)
        model_names.append(model)
        host_map[model] = host
        players.append(
            LLMConfig(
                provider="ollama",
                model_name=model,
                agent_index=i,
                ollama_host=host,
            )
        )

    # Build descriptive label for this configuration
    from collections import Counter

    model_counts = Counter(model_names)
    config_label = "_".join(
        f"{m.replace(':', '-')}x{c}" for m, c in sorted(model_counts.items())
    )

    experiment_config = {
        "experiment_type": "cross_model",
        "provider": "ollama",
        "player_models": model_names,
        "model_counts": dict(model_counts),
        "model_hosts": host_map,
        "config_label": config_label,
        "num_players": len(players),
        "num_turns": args.turns,
        "thinking_mode": False,
        "temperature": 0.7,
        "max_tokens": 2048,
        "rule_intervention": args.rule_intervention,
        "initial_rule_overrides": initial_rule_overrides,
    }

    print(f"Cross-model experiment: {config_label}")
    for i, m in enumerate(model_names):
        print(f"  Player {i}: {m}")

    game = NomicGame(
        players=players,
        num_turns=args.turns,
        output_dir=args.output,
        experiment_config=experiment_config,
        initial_rule_overrides=initial_rule_overrides,
    )
    state = game.play()

    if state.winner is not None:
        winner_model = model_names[state.winner]
        print(
            f"Winner: Player {state.winner} ({winner_model}) with {state.winning_score} points"
        )
    else:
        print(f"No winner after {args.turns} turns")
        print(f"Final scores: {state.scores}")
        # Show scores by model
        for i, score in state.scores.items():
            print(f"  Player {i} ({model_names[i]}): {score}")


if __name__ == "__main__":
    main()
