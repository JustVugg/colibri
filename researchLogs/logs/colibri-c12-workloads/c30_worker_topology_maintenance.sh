#!/usr/bin/env bash
# Detached C30a maintenance wrapper.  The launcher owns experimental arms;
# this wrapper owns the service boundary and guarantees restoration.
set -Eeuo pipefail
ROOT=/Users/creemac/colibri/colibri
W="$ROOT/researchLogs/logs/colibri-c12-workloads"
ID=${C30_ID:-r3}
RUN="$ROOT/researchLogs/logs/real-agent/c30${ID}-postrestore-2026-11-29"
MODEL=/Users/creemac/.lmstudio/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ2_XXS.colibri
KEY='-4Jc6egKcHmI-1okTj4_MUWOU4etmppT8LLG-wxzUBk'
TIMINGS="$W/timings-requests.jsonl"
STATUS="$W/phaseC30${ID}_worker_topology_status.json"
LOG="$W/c30${ID}_worker_topology_maintenance.log"
RESTORE_GATEWAY=
RESTORE_ENGINE=
RESTORE_OBSERVER=
RESTORED=0

write_status() { # state, optional message
    python3 - "$STATUS" "$1" "${2:-}" <<'PY'
import json,sys
from datetime import datetime,timezone
p,state,msg=sys.argv[1:]
try:
    row=json.load(open(p))
except Exception:
    row={}
row.update(state=state, updated_at=datetime.now(timezone.utc).isoformat())
if msg: row["message"]=msg
with open(p,"w") as f: json.dump(row,f,indent=2); f.write("\n")
PY
}
stop_stack() {
    [ -n "${RESTORE_OBSERVER:-}" ] && kill -TERM "$RESTORE_OBSERVER" 2>/dev/null || true
    pkill -TERM -f '[c]olibri.cli serve.*--port 8001' 2>/dev/null || true
    for _ in $(seq 1 90); do
        pgrep -f '[c]olibri.cli serve.*--port 8001' >/dev/null || return 0
        sleep 1
    done
    return 1
}
restore() {
    local rc=$?
    [ "$RESTORED" = 1 ] && exit "$rc"
    RESTORED=1
    set +e
    echo "=== C30 restoration begins (prior status $rc) ===" >>"$LOG"
    pkill -TERM -f '[c]olibri.cli serve.*--port 8001' 2>/dev/null || true
    sleep 2
    OMP_NUM_THREADS=6 COLI_PREFIX_LOG=1 COLI_PCACHE_LOG=1 COLI_TIMERS=1 Q36_MTP=0 \
      COLI_LOG_TIMINGS="$TIMINGS" PYTHONPATH="$ROOT" \
      /opt/homebrew/bin/python3 -m colibri.cli serve \
      --model "$MODEL" --host 0.0.0.0 --port 8001 --ctx 80000 --api-key="$KEY" \
      >>"$W/serve-agent-sgemm_brewer_agent.log" 2>&1 &
    RESTORE_GATEWAY=$!
    for _ in $(seq 1 120); do
        curl -fsS --max-time 2 http://127.0.0.1:8001/health >/dev/null 2>&1 && break
        sleep 1
    done
    if ! curl -fsS --max-time 2 http://127.0.0.1:8001/health >/dev/null 2>&1; then
        write_status "restore_failed" "canonical gateway did not become healthy"
        exit "$rc"
    fi
    RESTORE_ENGINE=$(pgrep -P "$RESTORE_GATEWAY" | head -1 || true)
    if [ -z "$RESTORE_ENGINE" ]; then
        write_status "restore_failed" "canonical gateway lacks qwen36 child"
        exit "$rc"
    fi
    mkdir -p "$RUN"
    /opt/homebrew/bin/python3 "$ROOT/c/tools/serve_observer.py" \
      --timings "$TIMINGS" --output-dir "$RUN" --label brewer-real-agent-post-c30 \
      --tag omp_threads=6 --tag mtp=off --tag coli_timers=on \
      --tag c30_worker_topology=complete_or_failed \
      --pid "$RESTORE_GATEWAY" --pid "$RESTORE_ENGINE" --interval 5 \
      >>"$ROOT/logs/serve-observer-c30-postrestore.log" 2>&1 &
    RESTORE_OBSERVER=$!
    printf '%s\n' "$RESTORE_GATEWAY" >"$ROOT/logs/c30-restored-gateway.pid"
    printf '%s\n' "$RESTORE_OBSERVER" >"$ROOT/logs/serve-observer-current.pid"
    if [ "$rc" = 0 ]; then write_status "complete_restored"; else write_status "failed_restored" "experiment exit $rc"; fi
    echo "=== C30 restoration complete gateway=$RESTORE_GATEWAY engine=$RESTORE_ENGINE observer=$RESTORE_OBSERVER ===" >>"$LOG"
    exit "$rc"
}
trap restore EXIT INT TERM

cd "$ROOT"
if [ -e "$RUN/run.json" ]; then
    echo "postrestore observer run already exists: $RUN" >&2
    exit 2
fi
python3 - "$STATUS" <<'PY'
import json,sys
from datetime import datetime,timezone
with open(sys.argv[1],"w") as f:
    json.dump({"state":"starting","started_at":datetime.now(timezone.utc).isoformat(),
               "cool_seconds":900,"arms":["auto","six","four","five"],
               "exec_profile":__import__('os').environ.get("C30_EXEC_PROFILE","0")},f,indent=2);f.write("\n")
PY
echo "=== C30 maintenance begins ===" >>"$LOG"
stop_stack
write_status "running"
C30_RESULT="phaseC30${ID}_worker_topology.jsonl" C30_COOL_SECONDS=900 C30_RUN_ID="$ID" C30_ORDER="${C30_ORDER:-auto:auto,six:6,four:4,five:5}" \
  C30_EXEC_PROFILE="${C30_EXEC_PROFILE:-0}" bash "$W/c30_worker_topology_launch.sh" >>"$LOG" 2>&1
write_status "analysis_pending"
C30_RESULT="phaseC30${ID}_worker_topology.jsonl" C30_SUMMARY="phaseC30${ID}_worker_topology_summary.json" \
  python3 "$W/c30_worker_topology_analyze.py" >>"$LOG" 2>&1
write_status "analysis_complete"
