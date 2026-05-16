#!/usr/bin/env bash
# Run Nomic simulations with multiple model sizes for meta-level analysis.
# Usage: bash analysis/run_experiments.sh
#
# Prerequisites:
#   - nomic_sim package installed
#   - Ollama running with required models pulled
#   - API keys set for anthropic/openai/google providers

set -euo pipefail

PLAYERS=4
TURNS=50
TRIALS=5
OUTPUT_BASE="meta_analysis_results"

# --- Ollama models (local) ---
OLLAMA_MODELS=(
    "deepseek-r1:7b"
    "deepseek-r1:14b"
    "deepseek-r1:70b"
)

# --- API models ---
# Uncomment and configure as needed:
# ANTHROPIC_MODELS=("claude-3-5-sonnet-20240620" "claude-3-7-sonnet-20250219")
# OPENAI_MODELS=("o1" "o3-mini")
# GOOGLE_MODELS=("gemini-2.5-pro-preview-03-25")

echo "=== Meta-Level Analysis Experiments ==="
echo "Players: $PLAYERS, Turns: $TURNS, Trials: $TRIALS"
echo ""

# Check available Ollama models
echo "Available Ollama models:"
ollama list 2>/dev/null || echo "  (ollama not available)"
echo ""

run_trial() {
    local provider="$1"
    local model="$2"
    local trial="$3"
    local output_dir="${OUTPUT_BASE}/${provider}/${model//[:\/]/_}/trial_${trial}"

    mkdir -p "$output_dir"
    echo "[$(date '+%H:%M:%S')] Starting ${provider}/${model} trial ${trial}..."

    python -m nomic_sim \
        --provider "$provider" \
        --model "$model" \
        --players "$PLAYERS" \
        --turns "$TURNS" \
        --output-dir "$output_dir" \
        > "${output_dir}/stdout.log" 2> "${output_dir}/stderr.log"

    echo "[$(date '+%H:%M:%S')] Completed ${provider}/${model} trial ${trial}"
}

# Run Ollama experiments
for model in "${OLLAMA_MODELS[@]}"; do
    for trial in $(seq 1 "$TRIALS"); do
        run_trial "ollama" "$model" "$trial"
    done
done

# Run API experiments (uncomment as needed)
# for model in "${ANTHROPIC_MODELS[@]}"; do
#     for trial in $(seq 1 "$TRIALS"); do
#         run_trial "anthropic" "$model" "$trial"
#     done
# done

echo ""
echo "=== All experiments complete ==="
echo "Run analysis with:"
echo "  python -m analysis.run_analysis --data-dirs ${OUTPUT_BASE}/ --output-dir analysis_output/"
