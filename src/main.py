#!/usr/bin/env python3
"""Nomic dynamic rule simulator — entry point."""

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
    parser = argparse.ArgumentParser(description="Run Nomic simulation")
    parser.add_argument(
        "--provider",
        default="anthropic",
        choices=["anthropic", "openai", "google", "ollama", "azure", "hf"],
    )
    parser.add_argument("--model", default="claude-3-5-sonnet-20241022")
    parser.add_argument("--players", type=int, default=4)
    parser.add_argument("--turns", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--output", default="results")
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
        "--ollama-host",
        default="http://localhost:11434",
        help="Ollama server URL (e.g. http://localhost:11435)",
    )
    args = parser.parse_args()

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

    players = [
        LLMConfig(
            provider=args.provider,
            model_name=args.model,
            agent_index=i,
            ollama_host=args.ollama_host,
            temperature=args.temperature,
        )
        for i in range(args.players)
    ]

    experiment_config = {
        "provider": args.provider,
        "model": args.model,
        "num_players": args.players,
        "num_turns": args.turns,
        "ollama_host": args.ollama_host if args.provider == "ollama" else None,
        "thinking_mode": False if args.provider == "ollama" else None,
        "temperature": args.temperature,
        "max_tokens": 2048,
        "rule_intervention": args.rule_intervention,
        "initial_rule_overrides": initial_rule_overrides,
    }

    game = NomicGame(
        players=players,
        num_turns=args.turns,
        output_dir=args.output,
        experiment_config=experiment_config,
        initial_rule_overrides=initial_rule_overrides,
    )
    state = game.play()

    if state.winner is not None:
        print(f"Winner: Player {state.winner} with {state.winning_score} points")
    else:
        print(f"No winner after {args.turns} turns")
        print(f"Final scores: {state.scores}")


if __name__ == "__main__":
    main()
