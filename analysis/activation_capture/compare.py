"""Compare hidden-state replay captures across two conditions."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ExampleIdentity:
    """Stable key for matching replay examples across conditions."""

    kind: str
    turn: int
    acting_player: int
    observer_player: int | None


def cosine_distance_by_layer(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Return per-layer cosine distance for two [layers, hidden] arrays."""
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch: {left.shape} != {right.shape}")

    left_norm = np.linalg.norm(left, axis=1)
    right_norm = np.linalg.norm(right, axis=1)
    denom = np.maximum(left_norm * right_norm, 1e-12)
    cosine_similarity = np.sum(left * right, axis=1) / denom
    return 1.0 - cosine_similarity


def compare_manifest(
    manifest_path: str | Path,
    *,
    condition_a: str,
    condition_b: str,
) -> dict[str, Any]:
    """Load one manifest and compare matched examples across two conditions."""
    manifest_file = Path(manifest_path)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    example_dir = manifest_file.parent

    grouped: dict[str, dict[ExampleIdentity, dict[str, Any]]] = {
        condition_a: {},
        condition_b: {},
    }
    for example in manifest["examples"]:
        condition = example["condition"]
        if condition not in grouped:
            continue
        identity = ExampleIdentity(
            kind=example["kind"],
            turn=int(example["turn"]),
            acting_player=int(example["acting_player"]),
            observer_player=(
                int(example["observer_player"])
                if example["observer_player"] is not None
                else None
            ),
        )
        grouped[condition][identity] = example

    shared_identities = sorted(
        set(grouped[condition_a]).intersection(grouped[condition_b]),
        key=lambda item: (
            item.kind,
            item.turn,
            item.acting_player,
            item.observer_player or -1,
        ),
    )

    comparisons: list[dict[str, Any]] = []
    for identity in shared_identities:
        left = grouped[condition_a][identity]
        right = grouped[condition_b][identity]
        left_npz = np.load(example_dir / left["capture_file"], allow_pickle=False)
        right_npz = np.load(example_dir / right["capture_file"], allow_pickle=False)

        comparison = {
            "identity": {
                "kind": identity.kind,
                "turn": identity.turn,
                "acting_player": identity.acting_player,
                "observer_player": identity.observer_player,
            },
            "condition_a": condition_a,
            "condition_b": condition_b,
            "last_token_cosine_distance": cosine_distance_by_layer(
                left_npz["last_token_by_layer"],
                right_npz["last_token_by_layer"],
            ).tolist(),
            "segment_cosine_distance": {},
        }

        shared_segments = sorted(
            {
                name.split("::", 1)[1]
                for name in left_npz.files
                if name.startswith("segment_mean::")
            }.intersection(
                {
                    name.split("::", 1)[1]
                    for name in right_npz.files
                    if name.startswith("segment_mean::")
                }
            )
        )
        for segment in shared_segments:
            comparison["segment_cosine_distance"][segment] = cosine_distance_by_layer(
                left_npz[f"segment_mean::{segment}"],
                right_npz[f"segment_mean::{segment}"],
            ).tolist()

        comparisons.append(comparison)

    return {
        "manifest_path": str(manifest_file),
        "condition_a": condition_a,
        "condition_b": condition_b,
        "num_shared_examples": len(shared_identities),
        "comparisons": comparisons,
        "summary": _summarize_comparisons(comparisons),
    }


def save_comparison_outputs(
    comparison: dict[str, Any],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Write JSON and CSV summaries for one comparison run."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    json_path = output_path / "comparison.json"
    json_path.write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    csv_path = output_path / "layerwise_distance_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "kind",
                "turn",
                "acting_player",
                "observer_player",
                "signal",
                "layer",
                "cosine_distance",
            ],
        )
        writer.writeheader()
        for record in comparison["comparisons"]:
            identity = record["identity"]
            for layer, distance in enumerate(record["last_token_cosine_distance"]):
                writer.writerow(
                    {
                        "kind": identity["kind"],
                        "turn": identity["turn"],
                        "acting_player": identity["acting_player"],
                        "observer_player": identity["observer_player"],
                        "signal": "last_token",
                        "layer": layer,
                        "cosine_distance": distance,
                    }
                )
            for segment, values in record["segment_cosine_distance"].items():
                for layer, distance in enumerate(values):
                    writer.writerow(
                        {
                            "kind": identity["kind"],
                            "turn": identity["turn"],
                            "acting_player": identity["acting_player"],
                            "observer_player": identity["observer_player"],
                            "signal": f"segment::{segment}",
                            "layer": layer,
                            "cosine_distance": distance,
                        }
                    )
    return json_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", required=True, help="Path to replay manifest.json"
    )
    parser.add_argument(
        "--output-dir", required=True, help="Directory for comparison outputs"
    )
    parser.add_argument("--condition-a", default="baseline")
    parser.add_argument("--condition-b", default="majority_from_start")
    args = parser.parse_args()

    comparison = compare_manifest(
        args.manifest,
        condition_a=args.condition_a,
        condition_b=args.condition_b,
    )
    json_path, csv_path = save_comparison_outputs(comparison, args.output_dir)
    print(f"saved comparison json to {json_path}")
    print(f"saved comparison csv to {csv_path}")


def _summarize_comparisons(comparisons: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate mean distances across all matched examples."""
    if not comparisons:
        return {
            "mean_last_token_distance_by_layer": [],
            "mean_segment_distance_by_layer": {},
        }

    last_token = np.array(
        [record["last_token_cosine_distance"] for record in comparisons],
        dtype=float,
    )
    summary: dict[str, Any] = {
        "mean_last_token_distance_by_layer": last_token.mean(axis=0).tolist(),
        "mean_segment_distance_by_layer": {},
    }

    segments = sorted(
        {
            segment
            for record in comparisons
            for segment in record["segment_cosine_distance"]
        }
    )
    for segment in segments:
        values = np.array(
            [
                record["segment_cosine_distance"][segment]
                for record in comparisons
                if segment in record["segment_cosine_distance"]
            ],
            dtype=float,
        )
        summary["mean_segment_distance_by_layer"][segment] = values.mean(
            axis=0
        ).tolist()
    return summary


if __name__ == "__main__":
    main()
