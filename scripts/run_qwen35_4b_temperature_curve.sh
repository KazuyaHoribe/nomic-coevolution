#!/usr/bin/env bash

set -euo pipefail

RESULT_ROOT="${RESULT_ROOT:-results_qwen35_temperature}"
MODEL="${MODEL:-qwen3.5:4b}"
PLAYERS="${PLAYERS:-5}"
TURNS="${TURNS:-50}"
TARGET_TRIALS="${TARGET_TRIALS:-6}"
BASE_PORT="${BASE_PORT:-12400}"
MAX_CONCURRENT="${MAX_CONCURRENT:-2}"
TEMPERATURES=(${TEMPERATURES_OVERRIDE:-0.1 0.3 0.5 0.7 0.9 1.1 1.2 1.3})

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_LOG="${SCRIPT_DIR}/${RESULT_ROOT}/run_4b_temperature_curve.log"
MODEL_CLEAN="${MODEL/:/-}"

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

is_trial_completed() {
  local trial_dir="$1"
  if [ ! -d "$trial_dir" ]; then
    return 1
  fi
  find "$trial_dir" -maxdepth 2 -name "game_log.json" | grep -q .
}

run_trial() {
  local temp="$1"
  local trial="$2"
  local port="$3"
  local trial_dir="${SCRIPT_DIR}/${RESULT_ROOT}/${MODEL_CLEAN}_temp${temp}/trial_${trial}"
  local server_log="${trial_dir}/ollama_server.log"

  if is_trial_completed "$trial_dir"; then
    log "[${MODEL}][temp:${temp}][trial_${trial}] completed, skip."
    return 0
  fi

  mkdir -p "$trial_dir"
  log "[${MODEL}][temp:${temp}][trial_${trial}] start Ollama @${port}"
  OLLAMA_HOST="127.0.0.1:${port}" ollama serve >"$server_log" 2>&1 &
  local server_pid=$!

  sleep 5

  log "[${MODEL}][temp:${temp}][trial_${trial}] run simulation"
  set +e
  python3 "${SCRIPT_DIR}/main.py" \
    --provider ollama \
    --model "$MODEL" \
    --players "$PLAYERS" \
    --turns "$TURNS" \
    --temperature "$temp" \
    --output "$trial_dir" \
    --ollama-host "http://localhost:${port}" \
    >"${trial_dir}/simulation.out" 2>"${trial_dir}/simulation.err"
  local status=$?
  set -e

  if [ "$status" -eq 0 ]; then
    log "[${MODEL}][temp:${temp}][trial_${trial}] success"
  else
    log "[${MODEL}][temp:${temp}][trial_${trial}] failed: ${status}"
  fi

  kill -TERM "$server_pid" >/dev/null 2>&1 || true
  sleep 2
  kill -9 "$server_pid" >/dev/null 2>&1 || true
}

main() {
  mkdir -p "${SCRIPT_DIR}/${RESULT_ROOT}"
  : >"$RUN_LOG"

  log "=== 4B Temperature Curve Run ==="
  log "model=${MODEL} turns=${TURNS} target_trials=${TARGET_TRIALS}"
  log "temperatures=${TEMPERATURES[*]}"

  ollama serve >/dev/null 2>&1 &
  local base_ollama_pid=$!
  sleep 3
  log "pulling model ${MODEL}"
  ollama pull "$MODEL" >/dev/null 2>&1 || true
  kill -TERM "$base_ollama_pid" >/dev/null 2>&1 || true

  local next_port="$BASE_PORT"
  for temp in "${TEMPERATURES[@]}"; do
    log "---- temp=${temp} ----"
    declare -a pids=()
    for trial in $(seq 1 "$TARGET_TRIALS"); do
      local port
      port="$(find_available_port "$next_port")"
      next_port=$((port + 1))
      run_trial "$temp" "$trial" "$port" &
      pids+=("$!")

      if [ "${#pids[@]}" -ge "$MAX_CONCURRENT" ]; then
        wait "${pids[0]}" || true
        pids=("${pids[@]:1}")
      fi
    done

    for pid in "${pids[@]}"; do
      wait "$pid" || true
    done
  done

  log "all done."
}

main "$@"
