#!/usr/bin/env bash
#
# Heterogeneous Nomic intervention experiments.
# Keeps model mix, temperature, turns, player count, and seating permutations fixed,
# and varies exactly one institutional rule component at a time.
#

set -uo pipefail

RESULT_ROOT="${RESULT_ROOT:-results_rule_interventions}"
TURNS="${TURNS:-50}"
START_TRIAL="${START_TRIAL:-1}"
END_TRIAL="${END_TRIAL:-15}"

PORT_08B=11442
PORT_2B=11443
PORT_4B=11440
PORT_9B=11444
PORT_27B=11441

HOST_08B="http://localhost:${PORT_08B}"
HOST_2B="http://localhost:${PORT_2B}"
HOST_4B="http://localhost:${PORT_4B}"
HOST_9B="http://localhost:${PORT_9B}"
HOST_27B="http://localhost:${PORT_27B}"

MAX_HEALTH_CHECK_ATTEMPTS=120
HEALTH_CHECK_INTERVAL_SEC=2

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_LOG="${SCRIPT_DIR}/${RESULT_ROOT}/run_rule_interventions.log"

SERVER_08B_PID=""
SERVER_2B_PID=""
SERVER_4B_PID=""
SERVER_9B_PID=""
SERVER_27B_PID=""

INTERVENTIONS=(
  "majority_from_start"
  "no_rejection_penalty"
  "no_dissent_bonus"
)

timestamp() { date +"%Y-%m-%d %H:%M:%S"; }

log() {
  mkdir -p "$(dirname "$RUN_LOG")"
  printf "[%s] %s\n" "$(timestamp)" "$1" | tee -a "$RUN_LOG"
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
  log "Stopping Ollama server (PID ${pid})..."
  kill -TERM "$pid" >/dev/null 2>&1 || true
  for _ in {1..15}; do
    kill -0 "$pid" >/dev/null 2>&1 || return 0
    sleep 1
  done
  kill -KILL "$pid" >/dev/null 2>&1 || true
}

preload_model() {
  local host="$1" model="$2"
  log "Preloading ${model} on ${host}..."
  curl -sS "${host}/api/chat" \
    -d "{\"model\":\"${model}\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false,\"options\":{\"num_predict\":1}}" \
    >/dev/null 2>&1
  log "Model ${model} loaded on ${host}."
}

cleanup() {
  log "Cleaning up servers..."
  graceful_stop_server "$SERVER_08B_PID"
  graceful_stop_server "$SERVER_2B_PID"
  graceful_stop_server "$SERVER_4B_PID"
  graceful_stop_server "$SERVER_9B_PID"
  graceful_stop_server "$SERVER_27B_PID"
}

trap cleanup EXIT INT TERM

CONFIG_TRIAL_1="[
  {\"model\":\"qwen3.5:0.8b\",\"host\":\"${HOST_08B}\"},
  {\"model\":\"qwen3.5:2b\",\"host\":\"${HOST_2B}\"},
  {\"model\":\"qwen3.5:4b\",\"host\":\"${HOST_4B}\"},
  {\"model\":\"qwen3.5:9b\",\"host\":\"${HOST_9B}\"},
  {\"model\":\"qwen3.5:27b\",\"host\":\"${HOST_27B}\"}
]"

CONFIG_TRIAL_2="[
  {\"model\":\"qwen3.5:27b\",\"host\":\"${HOST_27B}\"},
  {\"model\":\"qwen3.5:9b\",\"host\":\"${HOST_9B}\"},
  {\"model\":\"qwen3.5:4b\",\"host\":\"${HOST_4B}\"},
  {\"model\":\"qwen3.5:2b\",\"host\":\"${HOST_2B}\"},
  {\"model\":\"qwen3.5:0.8b\",\"host\":\"${HOST_08B}\"}
]"

CONFIG_TRIAL_3="[
  {\"model\":\"qwen3.5:2b\",\"host\":\"${HOST_2B}\"},
  {\"model\":\"qwen3.5:27b\",\"host\":\"${HOST_27B}\"},
  {\"model\":\"qwen3.5:0.8b\",\"host\":\"${HOST_08B}\"},
  {\"model\":\"qwen3.5:4b\",\"host\":\"${HOST_4B}\"},
  {\"model\":\"qwen3.5:9b\",\"host\":\"${HOST_9B}\"}
]"

CONFIG_TRIAL_4="[
  {\"model\":\"qwen3.5:9b\",\"host\":\"${HOST_9B}\"},
  {\"model\":\"qwen3.5:0.8b\",\"host\":\"${HOST_08B}\"},
  {\"model\":\"qwen3.5:27b\",\"host\":\"${HOST_27B}\"},
  {\"model\":\"qwen3.5:2b\",\"host\":\"${HOST_2B}\"},
  {\"model\":\"qwen3.5:4b\",\"host\":\"${HOST_4B}\"}
]"

CONFIG_TRIAL_5="[
  {\"model\":\"qwen3.5:4b\",\"host\":\"${HOST_4B}\"},
  {\"model\":\"qwen3.5:2b\",\"host\":\"${HOST_2B}\"},
  {\"model\":\"qwen3.5:9b\",\"host\":\"${HOST_9B}\"},
  {\"model\":\"qwen3.5:0.8b\",\"host\":\"${HOST_08B}\"},
  {\"model\":\"qwen3.5:27b\",\"host\":\"${HOST_27B}\"}
]"

run_trial() {
  local condition_dir="$1"
  local trial="$2"
  local configs="$3"
  local intervention="$4"
  local trial_dir="${SCRIPT_DIR}/${RESULT_ROOT}/${condition_dir}/trial_${trial}"

  mkdir -p "$trial_dir"
  if ls -1qA "$trial_dir" | grep -q "^202"; then
    log "[${condition_dir}][trial_${trial}] Already completed, skipping."
    return 0
  fi

  log "[${condition_dir}][trial_${trial}] Starting simulation with ${intervention}."

  python3 "${SCRIPT_DIR}/main_crossmodel.py" \
    --player-configs "$configs" \
    --turns "$TURNS" \
    --output "$trial_dir" \
    --rule-intervention "$intervention" \
    >"${trial_dir}/simulation.out" 2>"${trial_dir}/simulation.err"

  local status=$?
  if (( status == 0 )); then
    log "[${condition_dir}][trial_${trial}] Completed successfully."
  else
    log "[${condition_dir}][trial_${trial}] ERROR: exit code ${status}."
    tail -5 "${trial_dir}/simulation.err" >> "$RUN_LOG" 2>/dev/null
  fi
}

start_and_verify() {
  local port="$1"
  local label="$2"
  local model="$3"
  local host="$4"
  local log_file="${SCRIPT_DIR}/${RESULT_ROOT}/server_logs/ollama_${label}.log"

  log "Starting Ollama server for ${label} on port ${port}..."
  OLLAMA_HOST="127.0.0.1:${port}" ollama serve >"$log_file" 2>&1 &
  local pid=$!

  if ! wait_for_ollama "$port" "$pid"; then
    log "ERROR: ${label} Ollama server failed to start."
    return 1
  fi
  log "${label} server ready."
  preload_model "$host" "$model"
  echo "$pid"
}

main() {
  mkdir -p "${SCRIPT_DIR}/${RESULT_ROOT}/server_logs"
  : >"$RUN_LOG"

  log "Starting heterogeneous rule intervention experiments."

  SERVER_08B_PID=$(start_and_verify "$PORT_08B" "0.8b" "qwen3.5:0.8b" "$HOST_08B") || exit 1
  SERVER_2B_PID=$(start_and_verify "$PORT_2B" "2b" "qwen3.5:2b" "$HOST_2B") || exit 1
  SERVER_4B_PID=$(start_and_verify "$PORT_4B" "4b" "qwen3.5:4b" "$HOST_4B") || exit 1
  SERVER_9B_PID=$(start_and_verify "$PORT_9B" "9b" "qwen3.5:9b" "$HOST_9B") || exit 1
  SERVER_27B_PID=$(start_and_verify "$PORT_27B" "27b" "qwen3.5:27b" "$HOST_27B") || exit 1

  log "All 5 servers ready with models preloaded. Starting trials ${START_TRIAL}-${END_TRIAL}."

  local configs=("$CONFIG_TRIAL_1" "$CONFIG_TRIAL_2" "$CONFIG_TRIAL_3" "$CONFIG_TRIAL_4" "$CONFIG_TRIAL_5")
  local trial intervention config_idx
  for intervention in "${INTERVENTIONS[@]}"; do
    local condition_dir="heterogeneous_${intervention}"
    for (( trial=START_TRIAL; trial<=END_TRIAL; trial++ )); do
      config_idx=$(((trial - 1) % 5))
      run_trial "$condition_dir" "$trial" "${configs[$config_idx]}" "$intervention"
    done
  done

  log "All intervention trials completed."
}

main "$@"
