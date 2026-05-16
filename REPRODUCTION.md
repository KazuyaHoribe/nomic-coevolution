# Step-by-Step Reproduction Guide

This document tells you exactly which command produces each result in the
paper. Run all commands from the repository root.

---

## 0. Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

For behavioural runs against local Qwen3.5 / Gemma3 models, also install
[Ollama](https://ollama.ai/) and pull the weights:

```bash
ollama pull qwen3.5:0.8b   qwen3.5:2b   qwen3.5:4b   qwen3.5:9b   qwen3.5:27b
ollama pull gemma3:270m    gemma3:1b    gemma3:4b    gemma3:12b   gemma3:27b
```

For hidden-state capture, install PyTorch with CUDA support that matches
your driver and download the HuggingFace checkpoints (`Qwen/Qwen3.5-*`,
`google/gemma-3-*-it`).

---

## 1. Regenerate every figure from bundled data (≈2 minutes, no GPU)

```bash
python figure_scripts/generate_unified_paper_figures.py
python figure_scripts/generate_judgement_pipeline.py
python figure_scripts/generate_focused_figures.py
```

Outputs written to `figures/`. Compare against the bundled reference PNGs.

---

## 2. Recompute behavioural metrics (Tables 1–3 of the paper)

```bash
python analysis/compute_paper_metrics.py            # adoption / vote / regime
python analysis/reanalyze_15trial.py                # per-trial breakdown
python analysis/compute_reasoning_15trial.py        # reasoning-content analysis
```

---

## 3. Re-run behavioural experiments

Each command below is a complete, idempotent replication of one experimental
block. Outputs go under the corresponding `data/...` directory if you pass
that path with `--output`; the bundled shell scripts use the original
directory names (`results_*`).

| Block | Command | Wall-clock |
|---|---|---|
| Qwen3.5 baseline 5 sizes × 15 trials | `bash scripts/run_qwen35_fixed_more_trials.sh` | ~24 h |
| Qwen3.5 intervention (`majority_from_start`) | `bash scripts/run_qwen35_rule_intervention.sh` | ~24 h |
| Qwen3.5 temperature sweep | `bash scripts/run_qwen35_temperature_sweep.sh` + `bash scripts/run_qwen35_all_temperature_curves.sh` | ~3 days |
| Heterogeneous (5-scale societies) | `bash scripts/run_heterogeneous.sh` | ~8 h |
| Gemma3 baselines/interventions/temperature | adapt the Qwen3.5 shell scripts to Gemma3 model IDs | ~5 days |

All wall-clock figures assume a single workstation with Ollama and a GPU
suitable for the 27B checkpoints. Trials are independent and can be
parallelised across machines.

### Single ad-hoc run

```bash
python src/main.py \
    --provider ollama --model qwen3.5:4b \
    --players 5 --turns 50 --temperature 0.7 \
    --output runs/example
```

`--rule-intervention majority_from_start` applies the Rule-203 intervention
documented in `src/nomic_sim/experiment/interventions.py`.

---

## 4. Hidden-state capture and probing (Figures 4 and 5)

### 4.1 Replay + capture + compare + probe (one model size)

```bash
python -m analysis.activation_capture.multi_trial_runner \
    --model-size 4b \
    --hf-model-id Qwen/Qwen3.5-4B \
    --intervention majority_from_start \
    --baseline-dir data/results_qwen35_fixed \
    --intervention-dir data/results_qwen35_interventions \
    --output-dir analysis_output_hidden_state/full
```

Internally this calls, in order:

1. `replay.py` — reconstructs full proposal/vote prompts from game logs.
2. `capture.py` — forward pass with `output_hidden_states=True`, extracts
   last-token and segment-mean hidden states at every layer.
3. `compare.py` — pairwise per-layer cosine distance between matched
   (baseline, intervention) prompts (matching key:
   `(kind, turn, acting_player, observer_player)`).
4. `stats.py` — bootstrap 95 % CIs on trial-level mean distances.
5. `probe.py` — per-layer logistic-regression probes for
   `observed_vote`, `adopted`, `condition` (representations:
   `last_token`, `last_token_aggregated`, segment means).

Repeat the command for each `(model_size, family)` pair you want to capture.
The aggregated outputs (small JSONs) feed directly into Figures 4 and 5.

### 4.2 Pilot (single trial, fast smoke test)

```bash
bash scripts/run_hidden_state_pilot.sh
```

---

## 5. Direct figure dependencies

| Figure | Required data | Required script |
|---|---|---|
| Fig 1 | `data/results_qwen35_fixed`, `data/results_gemma3` | `generate_unified_paper_figures.py` (fn `generate_figure_1`) |
| Fig 2 | `data/results_qwen35_temperature`, `data/results_gemma3_temperature` | `… generate_figure_2` |
| Fig 3 | baseline + `data/results_*_interventions/majority_from_start` | `… generate_figure_3` |
| Fig 4 | `data/analysis_output_hidden_state/full/*/majority_from_start/aggregated_stats.json` and `data/analysis_output_gemma3/hidden_state/majority_from_start/*/.../aggregated_stats.json` | `… generate_figure_4` |
| Fig 5 | `…/probes/<target>/probe_results.json` (last_token, last_token_aggregated, observed_vote_last_token_aggregated, vote_last_token) for both families | `… generate_figure_5` |
| Fig 6 | (schematic, no data) | `generate_judgement_pipeline.py` |
| Fig A1 | baseline game logs | `… generate_figure_a1` |
| Fig A2 | baseline game logs | `… generate_figure_a2` |
| Rule-trajectory (parameters) | `data/results_qwen35_fixed/{4b,27b}` | `generate_focused_figures.py:fig_parameter_timeline_focused` |
| Rule-trajectory (mutability) | `data/results_qwen35_fixed/{4b,27b}` | `… fig_mutability_focused` |

---

## 6. Smoke test the package

```bash
# 1) Regenerate Figure 1 (fast)
python -c "
import sys; sys.path.insert(0, 'figure_scripts')
import generate_unified_paper_figures as g
g.generate_figure_1()
"

# 2) Inspect output
ls -la figures/fig1_cross_family_phase_portrait.png
```

If the file is written, every path inside the package resolves correctly
and you are ready to run the full pipeline.
