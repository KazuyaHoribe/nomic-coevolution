#!/usr/bin/env bash

set -uo pipefail

RESULT_ROOT="${RESULT_ROOT:-results_qwen35_temperature}"
PLAYERS="${PLAYERS:-5}"
TURNS="${TURNS:-50}"
TARGET_TRIALS="${TARGET_TRIALS:-6}"
BASE_PORT="${BASE_PORT:-12500}"
PULL_PORT="${PULL_PORT:-11444}"
MAX_HEALTH_CHECK_ATTEMPTS="${MAX_HEALTH_CHECK_ATTEMPTS:-60}"
HEALTH_CHECK_INTERVAL_SEC="${HEALTH_CHECK_INTERVAL_SEC:-1}"
IDLE_POLL_SEC="${IDLE_POLL_SEC:-60}"
TEMPERATURES=(${TEMPERATURES_OVERRIDE:-0.1 0.3 0.5 0.7 0.9 1.1 1.3})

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

declare -A MODEL_MAX_CONCURRENT=(
  ["0.8b"]=4
  ["2b"]=3
  ["4b"]=2
  ["9b"]=2
  ["27b"]=1
)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_LOG="${SCRIPT_DIR}/${RESULT_ROOT}/run_all_temperature_curves.log"
PULL_SERVER_PID=""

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
      local pid
      pid="$(cat "$pid_file" 2>/dev/null || true)"
      [[ -n "$pid" ]] && graceful_stop_server "$pid"
      rm -f "$pid_file"
    fi
  done
  ACTIVE_SERVER_PID_FILES=()
}

list_active_simulations() {
  ps -eo pid=,ppid=,args= | awk '/python3 .*\/main\.py/ {print}'
}

wait_for_external_simulations() {
  local active
  while true; do
    active="$(list_active_simulations)"
    if [[ -z "$active" ]]; then
      return 0
    fi

    log "Detected active simulation(s). Waiting ${IDLE_POLL_SEC}s before starting the next model."
    while IFS= read -r line; do
      [[ -n "$line" ]] && log "[active] ${line}"
    done <<<"$active"
    sleep "$IDLE_POLL_SEC"
  done
}

is_trial_completed() {
  local trial_dir="$1"
  if [[ ! -d "$trial_dir" ]]; then
    return 1
  fi
  find "$trial_dir" -maxdepth 2 -name "game_log.json" | grep -q .
}

start_pull_server() {
  log "Starting pull server on ${PULL_PORT}."
  OLLAMA_HOST="127.0.0.1:${PULL_PORT}" ollama serve \
    >"${SCRIPT_DIR}/${RESULT_ROOT}/ollama_pull_server_temperature.log" 2>&1 &
  PULL_SERVER_PID=$!

  if wait_for_ollama "$PULL_PORT" "$PULL_SERVER_PID"; then
    log "Pull server ready (PID: ${PULL_SERVER_PID})."
    return 0
  fi

  log "ERROR: pull server failed to start."
  return 1
}

stop_pull_server() {
  if [[ -n "${PULL_SERVER_PID:-}" ]]; then
    log "Stopping pull server (PID: ${PULL_SERVER_PID})."
    graceful_stop_server "$PULL_SERVER_PID"
    PULL_SERVER_PID=""
  fi
}

pull_model() {
  local model="$1"
  log "Pulling ${model} via port ${PULL_PORT}."
  OLLAMA_HOST="127.0.0.1:${PULL_PORT}" ollama pull "$model" >>"$RUN_LOG" 2>&1
}

on_interrupt() {
  log "Interrupt received. Cleaning up."
  for pid in "${ACTIVE_TRIAL_PIDS[@]}"; do
    kill -TERM "$pid" >/dev/null 2>&1 || true
  done
  cleanup_active_servers
  stop_pull_server
  exit 130
}

start_trial() {
  local model="$1" model_size="$2" temp="$3" trial_index="$4" port="$5" trial_dir="$6"
  local server_pid_file="${trial_dir}/ollama.pid"
  local server_log="${trial_dir}/ollama_server.log"
  local sim_out="${trial_dir}/simulation.out"
  local sim_err="${trial_dir}/simulation.err"

  (
    export OLLAMA_HOST="127.0.0.1:${port}"

    log "[${model_size}][temp:${temp}][trial_${trial_index}] Starting Ollama on port ${port}."
    ollama serve >"$server_log" 2>&1 &
    local server_pid=$!
    echo "$server_pid" >"$server_pid_file"

    if ! wait_for_ollama "$port" "$server_pid"; then
      log "[${model_size}][temp:${temp}][trial_${trial_index}] ERROR: Ollama health check failed."
      graceful_stop_server "$server_pid"
      rm -f "$server_pid_file"
      exit 1
    fi

    log "[${model_size}][temp:${temp}][trial_${trial_index}] Running simulation."
    python3 "${SCRIPT_DIR}/main.py" \
      --provider ollama \
      --model "$model" \
      --players "$PLAYERS" \
      --turns "$TURNS" \
      --temperature "$temp" \
      --output "$trial_dir" \
      --ollama-host "http://localhost:${port}" \
      >"$sim_out" 2>"$sim_err"
    local sim_status=$?

    if (( sim_status == 0 )); then
      log "[${model_size}][temp:${temp}][trial_${trial_index}] Completed successfully."
    else
      log "[${model_size}][temp:${temp}][trial_${trial_index}] ERROR: exit code ${sim_status}."
    fi

    graceful_stop_server "$server_pid"
    rm -f "$server_pid_file"
    exit "$sim_status"
  ) &

  ACTIVE_TRIAL_PIDS+=("$!")
  ACTIVE_SERVER_PID_FILES+=("$server_pid_file")
}

run_temperature() {
  local model="$1" model_size="$2" temp="$3" max_concurrent="$4" next_port_ref="$5"
  local model_root="${SCRIPT_DIR}/${RESULT_ROOT}/qwen3.5-${model_size}_temp${temp}"
  local failed=0

  mkdir -p "$model_root"
  ACTIVE_TRIAL_PIDS=()
  ACTIVE_SERVER_PID_FILES=()

  log "[${model_size}][temp:${temp}] Target trials=${TARGET_TRIALS}, max_concurrent=${max_concurrent}."

  local next_port="${!next_port_ref}"
  for trial_index in $(seq 1 "$TARGET_TRIALS"); do
    local trial_dir="${model_root}/trial_${trial_index}"
    if is_trial_completed "$trial_dir"; then
      log "[${model_size}][temp:${temp}][trial_${trial_index}] Already completed, skipping."
      continue
    fi

    mkdir -p "$trial_dir"
    local port
    port="$(find_available_port "$next_port")"
    next_port=$((port + 1))
    start_trial "$model" "$model_size" "$temp" "$trial_index" "$port" "$trial_dir"

    if (( ${#ACTIVE_TRIAL_PIDS[@]} >= max_concurrent )); then
      wait "${ACTIVE_TRIAL_PIDS[0]}" || failed=1
      ACTIVE_TRIAL_PIDS=("${ACTIVE_TRIAL_PIDS[@]:1}")
    fi
  done

  for pid in "${ACTIVE_TRIAL_PIDS[@]}"; do
    wait "$pid" || failed=1
  done
  cleanup_active_servers
  ACTIVE_TRIAL_PIDS=()

  printf -v "$next_port_ref" '%s' "$next_port"
  return "$failed"
}

run_model() {
  local model="$1" model_size="$2"
  local next_port="$BASE_PORT"
  local max_concurrent="${MODEL_MAX_CONCURRENT[$model_size]:-1}"
  local failed=0

  wait_for_external_simulations

  if ! pull_model "$model"; then
    log "[${model_size}] ERROR: pull failed."
    return 1
  fi

  log "[${model_size}] Starting temperature curve with max_concurrent=${max_concurrent}."
  for temp in "${TEMPERATURES[@]}"; do
    log "------------------------------------------------------------"
    if ! run_temperature "$model" "$model_size" "$temp" "$max_concurrent" next_port; then
      failed=1
    fi
  done

  if (( failed == 1 )); then
    log "[${model_size}] Completed with failures."
    return 1
  fi

  log "[${model_size}] Completed successfully."
  return 0
}

main() {
  trap on_interrupt INT TERM
  mkdir -p "${SCRIPT_DIR}/${RESULT_ROOT}"
  : >"$RUN_LOG"

  log "=== Qwen3.5 All-Model Temperature Curve Run ==="
  log "Result root: ${SCRIPT_DIR}/${RESULT_ROOT}"
  log "Temperatures: ${TEMPERATURES[*]}"
  log "Target trials: ${TARGET_TRIALS}"
  log "Per-model concurrency: 0.8b=${MODEL_MAX_CONCURRENT["0.8b"]} 2b=${MODEL_MAX_CONCURRENT["2b"]} 4b=${MODEL_MAX_CONCURRENT["4b"]} 9b=${MODEL_MAX_CONCURRENT["9b"]} 27b=${MODEL_MAX_CONCURRENT["27b"]}"

  if ! start_pull_server; then
    log "Cannot start pull server. Aborting."
    return 1
  fi

  local total_failures=0
  for index in "${!MODELS[@]}"; do
    log "============================================================"
    if ! run_model "${MODELS[$index]}" "${MODEL_SIZES[$index]}"; then
      total_failures=$((total_failures + 1))
    fi
  done

  stop_pull_server

  if (( total_failures > 0 )); then
    log "All-model temperature run finished with ${total_failures} model-level failure(s)."
    return 1
  fi

  log "All-model temperature run completed successfully."
}

main "$@"
