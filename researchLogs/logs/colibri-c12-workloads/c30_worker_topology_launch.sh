#!/usr/bin/env bash
# C30a: cooled topology comparison. This intentionally takes a long,
# exclusive maintenance window. It does not run merely because the server is
# momentarily idle: every arm needs a cold-system settle period before prefill,
# then a second settle period before its cache-reused decode sample.
set -euo pipefail
ROOT=/Users/creemac/colibri/colibri
W="$ROOT/researchLogs/logs/colibri-c12-workloads"
MODEL=/Users/creemac/.lmstudio/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ2_XXS.colibri
KEY='-4Jc6egKcHmI-1okTj4_MUWOU4etmppT8LLG-wxzUBk'
COOL_SECONDS=${C30_COOL_SECONDS:-900}
RUN_ID=${C30_RUN_ID:-r2}
ORDER=${C30_ORDER:-auto:auto,six:6,four:4,five:5}
EXEC_PROFILE=${C30_EXEC_PROFILE:-0}
TIMINGS="$W/timings-requests.jsonl"

if pgrep -f '[c]olibri.cli serve.*--port 8001' >/dev/null &&
   [ "${C30_ALLOW_LIVE_SERVER:-0}" != 1 ]; then
    echo "Refusing to interrupt live serving. Use an authorized maintenance window." >&2
    exit 2
fi
if [ "$COOL_SECONDS" -lt 600 ]; then
    echo "C30 requires at least 600 seconds of idle cooling per boundary." >&2
    exit 2
fi
cd "$ROOT"

stop_server() {
    pkill -TERM -f '[c]olibri.cli serve.*--port 8001' 2>/dev/null || true
    for _ in $(seq 1 90); do
        pgrep -f '[c]olibri.cli serve.*--port 8001' >/dev/null || return 0
        sleep 1
    done
    return 1
}
cool() {
    echo "=== C30 cooling ${COOL_SECONDS}s: no server, no benchmark work ==="
    sleep "$COOL_SECONDS"
}
start_arm() { # arm, explicit OMP value or 'auto'
    local arm="$1" nth="$2" log="$W/serve-c30-${arm}.log"
    local -a envs=(env -u OMP_NUM_THREADS)
    if [ "$nth" != auto ]; then envs+=(OMP_NUM_THREADS="$nth"); fi
    # C30 measures a cold seed then an in-RAM next turn. Disk snapshots would
    # turn either boundary into a storage benchmark, so they are off here.
    "${envs[@]}" COLI_PROMPT_CACHE=0 Q36_MTP=0 COLI_LOOKUP=1 COLI_TIMERS=1 Q36_EXEC_PROFILE="$EXEC_PROFILE" \
        COLI_PREFIX_LOG=1 COLI_PCACHE_LOG=1 COLI_LOG_TIMINGS="$TIMINGS" \
        PYTHONPATH="$ROOT" \
        /opt/homebrew/bin/python3 -m colibri.cli serve \
        --model "$MODEL" --host 0.0.0.0 --port 8001 --ctx 80000 --api-key="$KEY" \
        >>"$log" 2>&1 &
    for _ in $(seq 1 120); do
        curl -fsS --max-time 2 http://127.0.0.1:8001/health >/dev/null 2>&1 && return 0
        sleep 1
    done
    echo "arm failed: $arm" >&2; tail -60 "$log" >&2; return 1
}

# The order begins with native auto selection and alternates the extremes. A
# second C30 window should reverse this order; never pool monotonic runs.
IFS=, read -r -a SPECS <<<"$ORDER"
for spec in "${SPECS[@]}"; do
    arm=${spec%%:*}; nth=${spec##*:}
    stop_server
    cool
    echo "=== C30 arm=$arm omp=$nth: cold prefill ==="
    start_arm "$arm" "$nth"
    C30_RESULT="${C30_RESULT:-phaseC30_worker_topology.jsonl}" /opt/homebrew/bin/python3 "$W/c30_worker_probe.py" --arm "$arm" --phase seed_prefill
    echo "=== C30 arm=$arm: preserving KV state while cooling before decode ==="
    cool
    C30_RESULT="${C30_RESULT:-phaseC30_worker_topology.jsonl}" /opt/homebrew/bin/python3 "$W/c30_worker_probe.py" --arm "$arm" --phase repeat_decode
done
stop_server
echo "C30 arms complete; restore canonical serving separately after verdict review."
