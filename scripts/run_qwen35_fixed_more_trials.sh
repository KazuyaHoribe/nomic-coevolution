#!/usr/bin/env bash
#
# Run 5 trials for all Qwen3.5 models with the FIXED prompt
# (removed "+10 for adopted proposal" — now faithful to original Nomic rules).
#
# Results are saved to results_qwen35_fixed/ to avoid overwriting previous data.
# Each model runs sequentially; trials within a model run in parallel.
#

set -uo pipefail

RESULT_ROOT="results_qwen35_fixed"
START_TRIAL=6
END_TRIAL=15
PLAYERS=5
TURNS=50
BASE_PORT=12200
MAX_HEALTH_CHECK_ATTEMPTS=60
HEALTH_CHECK_INTERVAL_SEC=1

MODELS=(
  "qwen3.5:0.8b"
  "qwen3.5:2b"
  "qwen3.5:4b"
  "qwen3.5:9b"
  "qwen3.5:27b"
)

MODEL_SIZES=(
  "0.8b"
  "2b"
  "4b"
  "9b"
  "27b"
)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_LOG="${SCRIPT_DIR}/${RESULT_ROOT}/run.log"

declare -a ACTIVE_TRIAL_PIDS=()
declare -a ACTIVE_SERVER_PID_FILES=()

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

wait_for_ollama() {
  local port="$1" server_pid="$2" attempt=1
  while (( attempt <= MAX_HEALTH_CHECK_ATTEMPTS )); do
    kill -0 "$server_pid" >/dev/null 2>&1 || return 1
    curl -fsS "http://127.0.0.1:${port}/api/version" >/dev/null 2>&1 && return 0
    sleep "$HEALTH_CHECK_INTERVAL_SEC"
    attempt=$((attempt + 1))
  done
  return 1
}

graceful_stop_server() {
  local pid="$1"
  [[ -z "$pid" ]] && return 0
  kill -0 "$pid" >/dev/null 2>&1 || return 0
  kill -TERM "$pid" >/dev/null 2>&1 || true
  for _ in {1..10}; do
    kill -0 "$pid" >/dev/null 2>&1 || return 0
    sleep 1
  done
  kill -KILL "$pid" >/dev/null 2>&1 || true
}

cleanup_active_servers() {
  for pid_file in "${ACTIVE_SERVER_PID_FILES[@]}"; do
    if [[ -f "$pid_file" ]]; then
      local pid; pid="$(cat "$pid_file" 2>/dev/null || true)"
      [[ -n "$pid" ]] && graceful_stop_server "$pid"
      rm -f "$pid_file"
    fi
  done
  ACTIVE_SERVER_PID_FILES=()
}

on_interrupt() {
  log "Interrupt received. Cleaning up."
  for pid in "${ACTIVE_TRIAL_PIDS[@]}"; do
    kill -TERM "$pid" >/dev/null 2>&1 || true
  done
  cleanup_active_servers
  exit 130
}

start_trial() {
  local model="$1" model_size="$2" trial_index="$3" port="$4" trial_dir="$5"
  local server_pid_file="$trial_dir/ollama.pid"
  local server_log="$trial_dir/ollama_server.log"
  local sim_out="$trial_dir/simulation.out"
  local sim_err="$trial_dir/simulation.err"

  (
    export OLLAMA_HOST="127.0.0.1:${port}"
    log "[${model_size}][trial_${trial_index}] Starting Ollama on port ${port}"
    ollama serve >"$server_log" 2>&1 &
    local server_pid=$!
    echo "$server_pid" >"$server_pid_file"

    if ! wait_for_ollama "$port" "$server_pid"; then
      log "[${model_size}][trial_${trial_index}] ERROR: Ollama health check failed."
      graceful_stop_server "$server_pid"
      exit 1
    fi

    log "[${model_size}][trial_${trial_index}] Running simulation."
    python3 "${SCRIPT_DIR}/main.py" \
      --provider ollama \
      --model "$model" \
      --players "$PLAYERS" \
      --turns "$TURNS" \
      --output "$trial_dir" \
      --ollama-host "http://localhost:${port}" \
      >"$sim_out" 2>"$sim_err"
    local sim_status=$?

    if (( sim_status == 0 )); then
      log "[${model_size}][trial_${trial_index}] Completed successfully."
    else
      log "[${model_size}][trial_${trial_index}] ERROR: exit code ${sim_status}."
    fi

    graceful_stop_server "$server_pid"
    rm -f "$server_pid_file"
    exit "$sim_status"
  ) &

  ACTIVE_TRIAL_PIDS+=("$!")
  ACTIVE_SERVER_PID_FILES+=("$server_pid_file")
}

run_model() {
  local model="$1" model_size="$2"
  local model_dir="${SCRIPT_DIR}/${RESULT_ROOT}/${model_size}"
  mkdir -p "$model_dir"

  log "[${model_size}] Pulling model ${model}."
  if ! ollama pull "$model" >>"$RUN_LOG" 2>&1; then
    log "[${model_size}] ERROR: pull failed. Skipping."
    return 1
  fi

  log "[${model_size}] Starting trials ${START_TRIAL}-${END_TRIAL} in parallel."
  ACTIVE_TRIAL_PIDS=()
  ACTIVE_SERVER_PID_FILES=()

  local next_port="$BASE_PORT"
  for trial_index in $(seq "$START_TRIAL" "$END_TRIAL"); do
    local trial_dir="${model_dir}/trial_${trial_index}"
    mkdir -p "$trial_dir"
    local port; port="$(find_available_port "$next_port")"
    next_port=$((port + 1))
    start_trial "$model" "$model_size" "$trial_index" "$port" "$trial_dir"
  done

  local failed=0
  for pid in "${ACTIVE_TRIAL_PIDS[@]}"; do
    wait "$pid" || failed=1
  done
  cleanup_active_servers

  if (( failed == 1 )); then
    log "[${model_size}] Completed with failures."
    return 1
  fi
  log "[${model_size}] All trials completed successfully."
}

start_pull_server() {
  # Start a temporary Ollama server on the default port for model pulling
  log "Starting temporary Ollama server for model pulls."
  ollama serve >"${SCRIPT_DIR}/${RESULT_ROOT}/ollama_pull_server.log" 2>&1 &
  PULL_SERVER_PID=$!
  local attempt=1
  while (( attempt <= MAX_HEALTH_CHECK_ATTEMPTS )); do
    curl -fsS "http://127.0.0.1:11434/api/version" >/dev/null 2>&1 && {
      log "Pull server ready (PID: ${PULL_SERVER_PID})."
      return 0
    }
    sleep "$HEALTH_CHECK_INTERVAL_SEC"
    attempt=$((attempt + 1))
  done
  log "ERROR: Pull server failed to start."
  return 1
}

stop_pull_server() {
  if [[ -n "${PULL_SERVER_PID:-}" ]]; then
    log "Stopping pull server (PID: ${PULL_SERVER_PID})."
    graceful_stop_server "$PULL_SERVER_PID"
    PULL_SERVER_PID=""
  fi
}

main() {
  trap 'on_interrupt; stop_pull_server' INT TERM
  mkdir -p "${SCRIPT_DIR}/${RESULT_ROOT}"
  : >"$RUN_LOG"

  log "=== Qwen3.5 Fixed Prompt Experiment ==="
  log "Change: Removed '+10 for adopted proposal' from prompt (not in original Nomic rules)"
  log "Result root: ${SCRIPT_DIR}/${RESULT_ROOT}"
  log "Trials: ${START_TRIAL}-${END_TRIAL}, Players: ${PLAYERS}, Turns: ${TURNS}"

  # Start a server for pulling models
  if ! start_pull_server; then
    log "Cannot start Ollama. Aborting."
    return 1
  fi

  local total_failures=0
  for index in "${!MODELS[@]}"; do
    log "------------------------------------------------------------"
    if ! run_model "${MODELS[$index]}" "${MODEL_SIZES[$index]}"; then
      total_failures=$((total_failures + 1))
    fi
  done

  stop_pull_server

  if (( total_failures > 0 )); then
    log "Batch finished with ${total_failures} failures."
    return 1
  fi
  log "All experiments completed successfully."
}

main "$@"
