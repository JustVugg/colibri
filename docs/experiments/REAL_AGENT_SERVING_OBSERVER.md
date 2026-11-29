# Real-agent serving observer

`c/tools/serve_observer.py` passively records request timing summaries and
server-process resource samples while an ordinary OpenAI-compatible agent
client uses the server. It does not send benchmark prompts or capture prompts,
responses, credentials, or request bodies.

## What it records

- Per-request server timings: TTFT, prefill, prompt/reused-token counts,
  prefix-reuse outcome, prefill phase totals, decode tok/s, and—when the
  instrumented Qwen36 engine is used—decode phase totals.
- DeltaNet prefill and decode subphase timings.
- Optional prefill MoE counters (`Q36_MOE_PROF=1`): expert matmul, activation,
  holds, bytes, expert count, and routed pair count.
- Periodic RSS, cumulative and interval CPU utilization, and host 1-minute load
  average for each selected PID plus the aggregate.
- p50/p95 summaries per request metric and per host metric.

The observer only sees new timing records by default. Existing history is not
included unless `--from-start` is supplied. A run directory must be new (or
contain none of the observer's output files).

## What it cannot infer

Process CPU/RSS samples and engine phase wall times are not worker traces.
They cannot distinguish useful OpenMP loop work from barrier/scheduling time,
memory/cache stalls, page faults, device queue/join time, or P-core/E-core
residency. A high CPU percentage is not proof of useful work; a low percentage
does not identify why a phase waited.

Use the observer to locate an affected request/phase. For worker or resource
causality, run a bounded diagnostic with explicit engine work accounting or a
platform profiler; do not add high-frequency profiling to unattended
real-agent collection. See
`docs/experiments/QWEN36_EXECUTION_ARCHITECTURE_AUDIT.md`.

## Run with a real client

Start the service with request timing logging enabled. `COLI_TIMERS=1` adds
phase timers to each request; `Q36_MOE_PROF=1` adds extra MoE profiling work and
should be enabled only for a targeted diagnostic run.

To replace an existing instance on port 8001 on macOS, stop only the Colibri
gateway serving that port, wait for it to exit, then launch the timed instance.
Keep any API key in your normal secure configuration; do not paste it into
shared logs or commit it.

```sh
pkill -TERM -f '[c]olibri.cli serve.*--port 8001' || true
while pgrep -f '[c]olibri.cli serve.*--port 8001' >/dev/null; do sleep 1; done

COLI_TIMERS=1 \
COLI_LOG_TIMINGS="$PWD/serve-timings.jsonl" \
OMP_NUM_THREADS=6 Q36_MTP=0 \
python3 -m colibri.cli serve --model "$MODEL" --host 0.0.0.0 --port 8001
```

After the server is ready, start the observer and then connect the usual agent
client. Supply the Python gateway PID and, if available, the Qwen engine PID to
record both processes; repeat `--pid` for each. Host metrics are summarized
separately per PID. Record experimental settings as tags so runs can be compared
later.

```sh
python3 c/tools/serve_observer.py \
  --timings "$PWD/serve-timings.jsonl" \
  --output-dir researchLogs/logs/real-agent/run-omp6 \
  --label agent-session \
  --tag omp_threads=6 --tag mtp=off --tag prompt_cache=on \
  --pid "$GATEWAY_PID" --pid "$ENGINE_PID"
```

For a persistent, unattended collection, omit `--duration` and detach the
observer. Use a fresh output directory for each collection window:

```sh
nohup python3 c/tools/serve_observer.py \
  --timings "$PWD/serve-timings.jsonl" \
  --output-dir researchLogs/logs/real-agent/continuous-run \
  --label brewer-real-agent \
  --tag omp_threads=6 --tag mtp=off \
  --pid "$GATEWAY_PID" --pid "$ENGINE_PID" \
  > logs/serve-observer.log 2>&1 < /dev/null &
```

The request and host JSONL files are flushed as data arrives. `summary.json`
is finalized when the observer is stopped (for example, with `kill` on its
PID); until then, inspect the live JSONL files for current measurements.

The observer prints each finished request as it arrives. Stop it with Ctrl-C
after one or more real chat sessions. It writes:

- `run.json`: run label, tags, host/runtime and timing-log configuration.
- `requests.jsonl`: privacy-filtered, request-level timing events.
- `host.jsonl`: periodic process and host samples.
- `summary.json`: p50/p95 metrics and timer-availability diagnostics.

Run without `--pid` to record request timings only. Keep the same client/session
pattern when comparing thread-count configurations, and interleave repeated
runs; this tool records evidence but does not by itself establish causality or
an optimization win.
