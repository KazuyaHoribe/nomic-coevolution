#!/usr/bin/env bash

set -uo pipefail

RESULT_ROOT="results_qwen35_temperature"
PLAYERS=5
TURNS=50
TRIALS=3
BASE_PORT=12300

MODELS=(
  "qwen3.5:2b"
  "qwen3.5:4b"
  "qwen3.5:9b"
)

TEMPERATURES=(
  "0.1"
  "0.7"
  "1.2"
)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_LOG="${SCRIPT_DIR}/${RESULT_ROOT}/run.log"

timestamp() { date +"%Y-%m-%d %H:%M:%S"; }

log() {
  mkdir -p "$(dirname "$RUN_LOG")"
  printf "[%s] %s\n" "$(timestamp)" "$1" | tee -a "$RUN_LOG"
}

is_port_available() {
  if (echo >/dev/tcp/127.0.0.1/"$1") >/dev/null 2>&1; then
    return 1
  fi
  return 0
}

find_available_port() {
  local port="$1"
  while ! is_port_available "$port"; do
    port=$((port + 1))
  done
  echo "$port"
}

run_trial() {
  local model="$1" temp="$2" trial="$3" port="$4"
  local model_clean="${model/:/-}"
  local trial_dir="${SCRIPT_DIR}/${RESULT_ROOT}/${model_clean}_temp${temp}/trial_${trial}"
  
  if [ -d "$trial_dir" ] && ls -1qA "$trial_dir" | grep -q "^202"; then
     log "[${model}][temp:${temp}][trial_${trial}] Already completed, skipping."
     return 0
  fi
  
  mkdir -p "$trial_dir"
  local server_log="$trial_dir/ollama_server.log"
  
  log "[${model}][temp:${temp}][trial_${trial}] Starting Ollama on port ${port}"
  OLLAMA_HOST="127.0.0.1:${port}" ollama serve >"$server_log" 2>&1 &
  local server_pid=$!
  
  # Wait for ollama to start
  sleep 5
  
  log "[${model}][temp:${temp}][trial_${trial}] Running simulation"
  python3 "${SCRIPT_DIR}/main.py" \
    --provider ollama \
    --model "$model" \
    --players "$PLAYERS" \
    --turns "$TURNS" \
    --temperature "$temp" \
    --output "$trial_dir" \
    --ollama-host "http://localhost:${port}" \
    >"$trial_dir/simulation.out" 2>"$trial_dir/simulation.err"
    
  local sim_status=$?
  
  if (( sim_status == 0 )); then
    log "[${model}][temp:${temp}][trial_${trial}] Completed successfully."
  else
    log "[${model}][temp:${temp}][trial_${trial}] ERROR: exit code ${sim_status}."
  fi
  
  kill -TERM "$server_pid" >/dev/null 2>&1 || true
  sleep 2
  kill -9 "$server_pid" >/dev/null 2>&1 || true
}

main() {
  mkdir -p "${SCRIPT_DIR}/${RESULT_ROOT}"
  : >"$RUN_LOG"

  log "=== Qwen3.5 Temperature Sweep Experiment ==="
  
  local next_port="$BASE_PORT"
  
  # Start a base ollama server to pull models if needed
  ollama serve >/dev/null 2>&1 &
  local base_ollama_pid=$!
  sleep 3
  
  for model in "${MODELS[@]}"; do
    log "Ensuring model ${model} is pulled..."
    ollama pull "$model" >/dev/null 2>&1
  done
  
  kill -TERM "$base_ollama_pid" >/dev/null 2>&1 || true
  
  # Configuration for safe parallelization
  # Max 2 concurrent runs to avoid OOM or CPU starvation, especially with 9B models
  local max_concurrent=2
  
  for model in "${MODELS[@]}"; do
    for temp in "${TEMPERATURES[@]}"; do
      log "------------------------------------------------------------"
      log "Starting ${model} with temperature ${temp} (max ${max_concurrent} concurrent)"
      
      declare -a pids=()
      for trial in $(seq 1 $TRIALS); do
        local port=$(find_available_port "$next_port")
        next_port=$((port + 1))
        
        run_trial "$model" "$temp" "$trial" "$port" &
        pids+=($!)
        
        # Limit concurrency
        if (( ${#pids[@]} >= max_concurrent )); then
          wait "${pids[0]}"
          pids=("${pids[@]:1}")
        fi
      done
      
      # Wait for remaining processes
      for pid in "${pids[@]}"; do
        wait "$pid"
      done
    done
  done

  log "All temperature sweep experiments completed."
}

main "$@"
