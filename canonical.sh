#!/bin/ksh
# Start the canonical IQ2_XXS CPU serving configuration.
#
# Normal use:
#   ksh canonical.sh
#
# This deliberately replaces any listener on the selected port with the
# canonical stack.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
MODEL="${COLIBRI_MODEL:-$HOME/.lmstudio/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ2_XXS.colibri}"
PORT="${COLIBRI_PORT:-8001}"
HOST="${COLIBRI_HOST:-0.0.0.0}"
CTX="${COLIBRI_CTX:-80000}"
KEY="${COLIBRI_API_KEY:--4Jc6egKcHmI-1okTj4_MUWOU4etmppT8LLG-wxzUBk}"
TIMINGS="$ROOT/researchLogs/logs/colibri-c12-workloads/timings-requests.jsonl"
WORK="$ROOT/researchLogs/logs/colibri-c12-workloads"
LOG="$WORK/serve-canonical.log"

if ! test -d "$MODEL"; then
    print -u2 "Model directory not found: $MODEL"
    exit 1
fi

mkdir -p "$WORK" "$ROOT/logs" "$ROOT/researchLogs/logs/real-agent"

if test -f "$ROOT/logs/serve-observer-current.pid"; then
    OLD_OBSERVER=$(cat "$ROOT/logs/serve-observer-current.pid" 2>/dev/null || true)
    test -n "$OLD_OBSERVER" && kill -TERM "$OLD_OBSERVER" 2>/dev/null || true
fi

# A port owner may be a previous Colibri gateway or another manually launched
# server. The user explicitly requested that this launcher free the port.
PIDS=$(lsof -nP -tiTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true)
if test -n "$PIDS"; then
    print "Stopping listener(s) on :$PORT: $PIDS"
    kill -TERM $PIDS 2>/dev/null || true
    i=0
    while lsof -nP -tiTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; do
        i=$((i + 1))
        if [ "$i" -ge 30 ]; then
            PIDS=$(lsof -nP -tiTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true)
            print -u2 "Listener did not stop; force-stopping: $PIDS"
            test -n "$PIDS" && kill -KILL $PIDS 2>/dev/null || true
            break
        fi
        sleep 1
    done
    i=0
    while lsof -nP -tiTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; do
        i=$((i + 1))
        if [ "$i" -ge 10 ]; then
            print -u2 "Could not free :$PORT; refusing to start another server."
            exit 1
        fi
        sleep 1
    done
fi

# Defaults in the binary enable SGEMM attention, expert decode-once and expert
# fuse. Explicitly remove experimental overrides before the child is spawned.
nohup env \
    -u Q36_ATTN_GQA_TILE \
    -u Q36_MOE_PROF \
    -u Q36_EXEC_PROFILE \
    -u Q36_HYBRID_GB \
    -u Q36_ATTN_SGEMM \
    -u Q36_EXPERT_DEC1 \
    -u Q36_EXPERT_FUSE \
    OMP_NUM_THREADS=6 \
    Q36_MTP=0 \
    COLI_PROMPT_CACHE=1 \
    COLI_PREFIX_LOG=1 \
    COLI_PCACHE_LOG=1 \
    COLI_TIMERS=1 \
    COLI_LOG_TIMINGS="$TIMINGS" \
    PYTHONPATH="$ROOT" \
    /opt/homebrew/bin/python3 -m colibri.cli serve \
    --model "$MODEL" --host "$HOST" --port "$PORT" --ctx "$CTX" --api-key="$KEY" \
    >>"$LOG" 2>&1 < /dev/null &
GATEWAY=$!

i=0
while ! curl -fsS --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
    i=$((i + 1))
    if [ "$i" -ge 120 ]; then
        print -u2 "Canonical server failed to become healthy; see $LOG"
        exit 1
    fi
    sleep 1
done

ENGINE=$(pgrep -P "$GATEWAY" | head -1 || true)
if [ -z "$ENGINE" ]; then
    print -u2 "Gateway is healthy but its engine child was not found."
    exit 1
fi

STAMP=$(date -u +%Y-%m-%dT%H%M%SZ)
OBS_RUN="$ROOT/researchLogs/logs/real-agent/canonical-$STAMP"
nohup /opt/homebrew/bin/python3 "$ROOT/c/tools/serve_observer.py" \
    --timings "$TIMINGS" --output-dir "$OBS_RUN" --label canonical-real-agent \
    --tag omp_threads=6 --tag mtp=off --tag coli_timers=on \
    --tag prompt_cache=on --tag q36_attn_gqa_tile=off \
    --pid "$GATEWAY" --pid "$ENGINE" --interval 5 \
    >>"$ROOT/logs/serve-observer-canonical.log" 2>&1 < /dev/null &
OBSERVER=$!

print -- "$GATEWAY" >"$ROOT/logs/canonical-gateway.pid"
print -- "$OBSERVER" >"$ROOT/logs/serve-observer-current.pid"
print "Canonical server ready: http://127.0.0.1:$PORT"
print "gateway=$GATEWAY engine=$ENGINE observer=$OBSERVER"
print "timings=$TIMINGS"
