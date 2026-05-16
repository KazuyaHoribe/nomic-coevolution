# Nomic Co-Evolution: Reproducibility Package

Source code, experimental logs, and analysis pipeline accompanying the paper

> **Rule–Game Co-Evolution in Self-Amending Games: A Cross-Family,
> Scale-Controlled Study of LLM Agents**
> Kazuya Horibe, Masaomi Hatakeyama, Gen Masumoto, Peter Romero (2026).

The paper studies a structured Nomic game played by populations of identical
LLM agents at five parameter scales, across two model families
(**Qwen3.5**: 0.8B / 2B / 4B / 9B / 27B, **Gemma3**: 270M / 1B / 4B / 12B / 27B),
and probes the resulting hidden-state dynamics under a `majority_from_start`
intervention.

This package lets you:

1. **Re-run** Nomic games (single-family or cross-family) against any supported
   LLM backend (Ollama / Anthropic / OpenAI / Google / HuggingFace).
2. **Re-capture** hidden states and **re-train** vote-prediction probes from
   completed game logs.
3. **Regenerate every figure in the paper** from the bundled experimental data
   with a single command.

---

## Repository Layout

```
artifact_release/
├── src/                              # Core simulation
│   ├── nomic_sim/                    # engine / game / llm / prompts / rules
│   ├── main.py                       # CLI: single-family games
│   └── main_crossmodel.py            # CLI: heterogeneous (5 different scales)
├── analysis/                         # Post-hoc analysis
│   ├── activation_capture/           # Hidden-state replay + probing
│   │   ├── replay.py                 # Replay prompts through HF checkpoints
│   │   ├── capture.py                # Forward pass + hidden-state extraction
│   │   ├── compare.py                # Pairwise cosine-distance between conditions
│   │   ├── stats.py                  # Bootstrap CIs, Cohen's d
│   │   ├── probe.py                  # Per-layer logistic-regression probes
│   │   └── multi_trial_runner.py    # Batch orchestrator
│   ├── compute_paper_metrics.py      # Adoption rate, vote rate, regime tables
│   └── reanalyze_15trial.py          # Detailed per-trial breakdown
├── figure_scripts/                   # Figure regeneration
│   ├── generate_unified_paper_figures.py   # fig1–fig5, figA1, figA2 (main)
│   ├── generate_judgement_pipeline.py      # fig6 (schematic)
│   ├── generate_focused_figures.py         # rule-trajectory figures
│   └── figure_style.py
├── scripts/                          # Experiment runners (shell)
│   ├── run_qwen35_fixed_more_trials.sh     # Qwen3.5 baseline (trials 6–15)
│   ├── run_qwen35_temperature_sweep.sh     # Qwen3.5 temperature sweep
│   ├── run_qwen35_rule_intervention.sh     # majority_from_start
│   ├── run_heterogeneous.sh                # Cross-scale societies
│   └── run_hidden_state_pilot.sh           # Hidden-state replay (pilot)
├── data/                             # Frozen experimental results (see below)
├── figures/                          # Final PNGs as they appear in the paper
├── requirements.txt
├── LICENSE                           # MIT
└── README.md
```

### Bundled data

```
data/
├── results_qwen35_fixed/             # Qwen3.5 baseline 5 sizes × 15 trials
├── results_gemma3/                   # Gemma3 baseline 5 sizes × 15 trials
├── results_qwen35_temperature/       # Qwen3.5 temperature sweep (T = 0.1…1.3)
├── results_gemma3_temperature/       # Gemma3 temperature sweep
├── results_qwen35_interventions/
│   └── majority_from_start/
├── results_gemma3_interventions/
│   └── majority_from_start/
├── results_heterogeneous/            # 5-scale mixed Qwen3.5 societies
├── analysis_output_hidden_state/     # Qwen3.5 aggregated stats + probe results
└── analysis_output_gemma3/           # Gemma3 aggregated stats + probe results
```

Each `trial_*/` directory under a behavioural results folder contains a
`game_log.json` with the full transcript: proposals, votes, vote reasons,
dice rolls, score progression, adoption flags, validity flags, and any
`ENGINE_PATCH` payloads. Game log schema is documented at the bottom of this
file.

Raw per-prompt hidden-state vectors (NumPy arrays, ~14 GB) are **not** included
to keep the archive portable. They are reproducible from the included game
logs by running `python -m analysis.activation_capture.multi_trial_runner`
(see "Hidden-state reproduction" below). The aggregated statistics and probe
results used to draw Figures 4 and 5 **are** included.

---

## Quick Start: regenerate all paper figures

```bash
pip install -r requirements.txt
python figure_scripts/generate_unified_paper_figures.py        # fig1–5, A1, A2
python figure_scripts/generate_judgement_pipeline.py           # fig6
python figure_scripts/generate_focused_figures.py              # rule-trajectory
```

Outputs land in `figures/` and should match the reference PNGs already bundled
there. Total runtime ≈ 2 minutes on a laptop; no GPU and no network required.

---

## Requirements

* **Python** 3.11+
* `pip install -r requirements.txt` installs everything for behavioural
  experiments, analysis, and figure generation.
* **Behavioural experiments** also need at least one LLM backend:
  - [Ollama](https://ollama.ai/) for local Qwen3.5 / Gemma3 models, **or**
  - Anthropic / OpenAI / Google / Azure API keys (set via env vars
    `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`).
* **Hidden-state capture** needs an NVIDIA GPU (the paper used GB10 with
  128 GB unified memory) and HuggingFace checkpoints for the Qwen3.5 and
  Gemma3 families.

---

## Reproducing the Behavioural Experiments

### Single game (sanity check)

```bash
python src/main.py \
    --provider ollama \
    --model qwen3.5:4b \
    --players 5 \
    --turns 50 \
    --temperature 0.7 \
    --output runs/sanity_qwen35_4b
```

Output: `runs/sanity_qwen35_4b/game_log.json` (plus `scores.csv`,
`rules_final.json`).

### Full Qwen3.5 baseline (5 sizes × 15 trials)

```bash
bash scripts/run_qwen35_fixed_more_trials.sh
```

Each shell script invokes `src/main.py` once per `(size, trial)` and writes
under `results_qwen35_fixed/<size>/trial_<n>/`. To use the included data
instead of re-running, simply point your tools at `data/results_qwen35_fixed/`.

### Interventions

```bash
bash scripts/run_qwen35_rule_intervention.sh         # majority_from_start
```

The `--rule-intervention` flag is documented in
`src/nomic_sim/experiment/interventions.py`.

### Temperature sweep (six trials × seven temperatures × five sizes)

```bash
bash scripts/run_qwen35_temperature_sweep.sh
bash scripts/run_qwen35_all_temperature_curves.sh
```

### Cross-scale (heterogeneous) societies

```bash
bash scripts/run_heterogeneous.sh
```

Uses `src/main_crossmodel.py` to seat five different Qwen3.5 scales in a single
game.

### Gemma3 experiments

The shell runners are Qwen-specific because the Gemma3 trials in the paper
were executed on a separate GPU host. To reproduce them, copy
`run_qwen35_fixed_more_trials.sh` and replace the model identifiers (and the
output directory) with the corresponding Gemma3 names, e.g.
`google/gemma-3-12b-it` → `data/results_gemma3/12b/trial_<n>/`.

---

## Reproducing the Hidden-State Analysis

### 1. Replay prompts and capture hidden states

For each `(model size, intervention)` pair, replay the completed game's
prompts through the matching HuggingFace checkpoint and store per-layer
hidden states:

```bash
python -m analysis.activation_capture.multi_trial_runner \
    --model-size 4b \
    --hf-model-id Qwen/Qwen3.5-4B \
    --intervention majority_from_start \
    --baseline-dir data/results_qwen35_fixed \
    --intervention-dir data/results_qwen35_interventions \
    --output-dir analysis_output_hidden_state/full
```

This script chains `replay.py → capture.py → compare.py → stats.py → probe.py`
internally. See `analysis/activation_capture/multi_trial_runner.py` for
per-stage flags. The pilot shell script
`scripts/run_hidden_state_pilot.sh` is a minimal one-trial example.

### 2. Probing classifiers (Figure 5)

Probes are trained automatically by the multi-trial runner. To retrain a
single probe from cached activations:

```bash
python -m analysis.activation_capture.probe \
    --manifest analysis_output_hidden_state/full/4b/.../manifest.json \
    --target observed_vote \
    --representation last_token
```

Probe outputs (`probe_results.json`) are the inputs to Figure 5 and are
included in `data/analysis_output_hidden_state/` / `data/analysis_output_gemma3/`.

---

## Figure → Source Map

| Figure | Source script | Inputs |
|---|---|---|
| **Fig 1** Phase portrait | `generate_unified_paper_figures.py:generate_figure_1` | `results_{qwen35_fixed,gemma3}` |
| **Fig 2** Temperature robustness | `:generate_figure_2` | `results_{qwen35,gemma3}_temperature` |
| **Fig 3** Intervention behaviour | `:generate_figure_3` | baseline + intervention dirs |
| **Fig 4** Hidden-state divergence | `:generate_figure_4` | `analysis_output_{hidden_state,gemma3}/…/aggregated_stats.json` |
| **Fig 5** Probe selectivity | `:generate_figure_5` | `…/probes/<target>/probe_results.json` |
| **Fig 6** Judgement pipeline | `generate_judgement_pipeline.py` | (schematic; no data) |
| **Fig A1** Rule-target heatmap | `:generate_figure_a1` | baseline game logs |
| **Fig A2** Vote unanimity | `:generate_figure_a2` | baseline game logs |
| **Rule-trajectory params** | `generate_focused_figures.py:fig_parameter_timeline_focused` | `results_qwen35_fixed/{4b,27b}` |
| **Rule-trajectory mutability** | `:fig_mutability_focused` | `results_qwen35_fixed/{4b,27b}` |

---

## Paper Metrics

Reproduce all numerical tables (regime classification, vote-yes rate,
adoption rate, mean score, reversal rate, EP%, rule-targeting entropy):

```bash
python analysis/compute_paper_metrics.py
python analysis/reanalyze_15trial.py
```

Outputs go to stdout and to `analysis/*.json` summary files. The metric
definitions used in the paper are documented in Appendix C of `main_npj.tex`.

---

## Game-Log Schema

Each `game_log.json` has the structure:

```jsonc
{
  "num_players": 5,
  "total_turns": 49,
  "winner": null,
  "final_scores": {"0": 85, "1": 92, "2": 78, "3": 100, "4": 65},
  "turns": [
    {
      "turn": 0,
      "player": 0,
      "proposal_raw": "FOR NEW RULE...\nPROPOSED RULE 301: ...\nREASON: ...",
      "change_type": "ADD",                  // ADD / AMEND / REPEAL / TRANSMUTE
      "rule_number": 301,
      "engine_patch": {"203": {"unanimity_required": false}},
      "valid": true,
      "invalid_reason": null,
      "adopted": true,
      "votes": {"0": true, "1": true, "2": false, "3": true, "4": true},
      "vote_reasons": {"0": "...", "1": "...", "2": "...", "3": "...", "4": "..."},
      "roll": 5,
      "scores_after": {"0": 10, "1": 0, "2": 0, "3": 0, "4": 0},
      "winner": null
    }
  ],
  "experiment_config": {
    "provider": "ollama",
    "model": "qwen3.5:4b",
    "num_players": 5,
    "num_turns": 50,
    "temperature": 0.7,
    "max_tokens": 2048,
    "rule_intervention": null
  }
}
```

The patchable parameters on built-in mutable rules are:

| Rule | Parameters |
|---|---|
| 202 (Dice scoring) | `dice_sides: int`, `reroll_on: list[int]` |
| 203 (Voting) | `unanimity_required: bool`, `majority_threshold: float` |
| 204 (Dissent bonus) | `points_for_dissent: int` |
| 206 (Defeat penalty) | `penalty_for_defeat: int` |
| 208 (Victory) | `target_points: int` |
| 209 (Rule limit) | `max_mutable_rules: int` |

The validator (`src/nomic_sim/engine/rule_validator.py`) rejects values that
make execution ill-formed (`dice_sides < 1`, `majority_threshold ∉ (0,1]`,
`target_points < 1`, `max_mutable_rules < 1`). Sign inversion of incentives
(e.g. turning a defeat penalty into a defeat reward) is permitted; the engine
does not enforce a blanket non-negativity rule.

---

## Known Limitations

1. **Re-runs are not bit-for-bit reproducible.** Local LLM stacks (Ollama,
   HuggingFace + sampling temperature) introduce non-determinism even with
   fixed seeds. Figures regenerated from the bundled data are exactly
   reproducible; figures regenerated from freshly re-run experiments will
   reproduce the paper *qualitatively*.
2. **Hidden-state activations are not bundled** (≈14 GB). Re-derive them with
   `multi_trial_runner.py` if needed.
3. **Rule 212 Judge** is implemented as a programmatic classifier
   (constitutional / procedural / precedence / runtime / unresolved), not as a
   separately prompted LLM agent. Overrule is procedural but not
   agent-deliberative — see paper Method §4.1.
4. **Gemma3 shell runners** are not included because those experiments were
   driven from a separate GPU host. The bundled game logs were produced by
   the identical `main.py` entry point.

---

## Citation

```bibtex
@article{horibe2026rule_game_coevolution,
  title   = {Rule-Game Co-Evolution in Self-Amending Games:
             A Cross-Family, Scale-Controlled Study of LLM Agents},
  author  = {Horibe, Kazuya and Hatakeyama, Masaomi and
             Masumoto, Gen and Romero, Peter},
  journal = {(under review)},
  year    = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE).
