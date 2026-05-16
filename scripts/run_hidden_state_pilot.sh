#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUTPUT_BASE="${OUTPUT_BASE:-$ROOT_DIR/analysis_output_hidden_state/pilot_majority_from_start}"
HF_MODEL_ID="${HF_MODEL_ID:-Qwen/Qwen3.5-0.8B}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-1}"
MAX_EXAMPLES_PER_LOG="${MAX_EXAMPLES_PER_LOG:-8}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32}"
DEVICE="${DEVICE:-auto}"
TORCH_DTYPE="${TORCH_DTYPE:-auto}"

BASELINE_LOG="${BASELINE_LOG:-$ROOT_DIR/results_qwen35_fixed/0.8b/trial_1/20260311_111120/game_log.json}"
INTERVENTION_LOG="${INTERVENTION_LOG:-$ROOT_DIR/results_qwen35_interventions/majority_from_start/0.8b/trial_1/20260407_223139/game_log.json}"

mkdir -p "$OUTPUT_BASE"

CMD=(
  "$PYTHON_BIN" -m analysis.activation_capture.replay
  --game-log "$BASELINE_LOG"
  --game-log "$INTERVENTION_LOG"
  --hf-model-id "$HF_MODEL_ID"
  --output-dir "$OUTPUT_BASE"
  --max-examples-per-log "$MAX_EXAMPLES_PER_LOG"
  --max-new-tokens "$MAX_NEW_TOKENS"
  --device "$DEVICE"
  --torch-dtype "$TORCH_DTYPE"
)

if [[ "$TRUST_REMOTE_CODE" == "1" ]]; then
  CMD+=(--trust-remote-code)
fi

cd "$ROOT_DIR"
printf 'Running Phase 1 hidden-state pilot\n'
printf '  output: %s\n' "$OUTPUT_BASE"
printf '  model : %s\n' "$HF_MODEL_ID"
printf '  logs  : %s\n' "$BASELINE_LOG"
printf '          %s\n' "$INTERVENTION_LOG"
"${CMD[@]}"
