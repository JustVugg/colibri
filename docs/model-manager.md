# Opt-in multi-model gateway

`coli gateway` is an opt-in OpenAI-compatible HTTP front that keeps **one**
configured model resident at a time and switches models on demand. It is
separate from `coli serve`: ordinary single-model `coli serve` behavior is
unchanged, and nothing is loaded until a request names a configured model.

## Quick start

The example config at [examples/model-manager.json](examples/model-manager.json)
uses placeholder paths relative to the current working directory:

```bash
# run from a directory that contains a models/ folder, or pass absolute --models-dir roots
python /path/to/colibri/c/coli gateway \
  --config docs/examples/model-manager.json \
  --models-dir models \
  --host 127.0.0.1 --port 8000
```

Replace the placeholder `models/...` paths with real model directories (and
adjust `context` to the model family's limit). Model paths in the config are
resolved relative to the current working directory; every enabled path must
resolve inside one of the `--models-dir` roots (default root: the current
working directory). No local absolute paths are shipped in the example.

## CUDA placement

The gateway does not implicitly change a model's backend. To use CUDA, build the
engine with CUDA loader support and make the matching `coli_cuda.dll` and CUDA
runtime available to the child. On Windows, for example:

```bash
make -C c qwen38 qwen36 CUDA_DLL=1
```

Then opt in per model with `COLI_CUDA=1` and `--auto-tier`. Auto-tier sizes the
placement from the model, configured context, and available VRAM; it does not
coordinate other servers such as Ollama:

```json
"env": {
  "COLI_CUDA": "1"
},
"args": ["--auto-tier"]
```

Without those per-model settings, an engine built only for CPU continues to use
CPU. Use matching engine and CUDA runtime builds rather than mixing incompatible
versions.

## CLI options

| Option | Default | Use |
|---|---|---|
| `--config FILE` | required | JSON registry of model entries |
| `--models-dir DIR` | current directory | root allowed for configured paths; repeatable |
| `--host HOST` | `127.0.0.1` | bind address; non-loopback binds require an API key |
| `--port PORT` | `8000` | listen port (`0` picks an ephemeral port) |
| `--api-key KEY` | `COLI_API_KEY` | require client Bearer / `x-api-key` auth |
| `--idle-timeout N` | `600` (`COLI_IDLE_TIMEOUT`) | unload a model idle for N seconds; `0` disables |
| `--max-queue N` | `8` (`COLI_MAX_QUEUE`) | bounded FIFO of requests waiting for a transition |
| `--queue-timeout N` | `300` (`COLI_QUEUE_TIMEOUT`) | seconds a queued request may wait |
| `--load-timeout N` | `900` (`COLI_LOAD_TIMEOUT`) | seconds to load a child model |
| `--drain-timeout N` | `45` (`COLI_DRAIN_TIMEOUT`) | seconds to drain disconnected backend turns before hard-stop |
| `--log-dir DIR` | system temp `colibri-model-manager-logs` | per-model child log directory |
| `--allowed-host HOST` | loopback + bind address (`COLI_ALLOWED_HOSTS`) | extra Host header accepted by the DNS-rebinding guard; repeatable |
| `--cors-origin URL` | built-in loopback/desktop origins | allowed browser Origin for the CSRF/CORS guard; repeatable (`+URL` extends defaults) |

`SIGTERM`, `SIGBREAK` (Windows) and `SIGINT`/Ctrl-C stop accepting requests,
shut down the supervisor and reap the resident child before exit. A failed
bind or invalid config exits nonzero before any model is launched.

## Explicit enabled registry, not all-on-disk discovery

The JSON config is the source of truth. `GET /v1/models` lists exactly the
entries with `"enabled": true` (disabled entries are hidden and cannot be
requested). The gateway never scans model directories or Ollama storage to
invent models, and it never loads or evicts models it was not configured to
manage.

Each entry accepts:

- `id` (required): safe model id (`[A-Za-z0-9][A-Za-z0-9._-]*`, 1-128 chars).
- `path` (required): model directory, resolved and contained by `--models-dir`.
- `enabled` (optional, default `true`).
- `context` (optional): served context; defaults to the family default and
  must not exceed the family maximum.
- `max_context` (optional): upper bound; defaults to the family maximum.
- `env` and `args` (optional): extra child environment / CLI args. Manager-owned
  options (`COLI_IDLE_TIMEOUT`, `COLI_API_KEY`, `--port`, `--host`,
  `--model-id`, `--api-key`, `--idle-timeout`) cannot be overridden.

At config load, each entry must have a recognized marker (`config.json`,
`gguf.json` or `model_index.json`), a complete download manifest if present, a
valid linked GGUF target if `gguf.json` is used, a supported text family, and
context within family limits. Before every switch commit, the supervisor runs a
cheap preflight re-check of the same path markers, manifest, GGUF target,
family/engine artifact and context bounds; it performs no hardware probing and
launches nothing. A preflight failure leaves the currently resident model
untouched (`READY`).

## Endpoints and auth

Authentication matches the existing `coli serve` style: when an API key is
configured, clients present `Authorization: Bearer <key>` or `x-api-key: <key>`
(constant-time comparison). The edge key is never forwarded to children; each
child receives its own random per-process key. Binding beyond loopback without
an API key is refused.

Like `coli serve`, the edge applies DNS-rebinding and CSRF guards before auth
or body parsing: the `Host` header must be loopback, the bind address, or listed
with `--allowed-host`; POSTs carrying an `Origin` must be same-origin or listed
with `--cors-origin` (browser `text/plain` cross-site POSTs are refused with
`403 forbidden`). `Origin` is stripped before forwarding upstream. Request
bodies are capped (16 MiB), non-SSE responses are capped (64 MiB), connections
are capped (64 concurrent) and request/read operations use the downstream
timeout (60 s by default).

| Endpoint | Auth | Behavior |
|---|---|---|
| `GET /health` | public | always includes `status: "ok"`, `resident` (active model id or `null`), normalized `state` (`idle`, `loading`, `ready`, `switching`, `stopping`, `unloading`, `shutting_down`), `supervisor_state`, plus lease/queue counts; `last_error` (which can contain child failure text) is included only with configured API-key auth |
| `GET /v1/models` | required | OpenAI list shape with all enabled entries; each carries `context_length` and `max_model_len` |
| `GET /v1/models/<id>` | required | one enabled entry, or `404 model_not_found` |
| `POST /v1/chat/completions` | required | proxied to the resident child; streaming SSE is passed through chunk by chunk |

| `POST /v1/completions` | required | same proxy path |

Only those two POST endpoints are allowlisted. `POST /v1/messages`,
`/v1/systemone`, image endpoints and everything else return `404 not_found`
for now.

## OpenCode

Add only this provider block to OpenCode's `provider` configuration, replacing
`<HOST_IP>` with the gateway host:

```jsonc
"colibri": {
  "npm": "@ai-sdk/openai-compatible",
  "name": "Colibri",
  "options": {
    "baseURL": "http://<HOST_IP>:8123/v1"
  },
  "models": {
    "qwen4": { "name": "Qwen4 (Colibri)" },
    "qwen38": { "name": "Qwen3.8 Turbo Coder (Colibri)" }
  }
}
```

Select `colibri/qwen4` or `colibri/qwen38` in OpenCode. The model IDs must match
the enabled IDs in the gateway registry.

`/health` always shows residency and coarse state so local acceptance works
without a key; potentially sensitive `last_error` detail (which can include
child failure text) requires a configured API key and valid auth. Listing and
`/health` never spawn a model and never reset the idle timer.
Missing or wrong-type `model` returns `400` with `error.param = "model"`;
an unknown or disabled model returns `404` with `error.code = "model_not_found"`
before any lease or backend launch.

## Queueing, switching and cancellation

Requests for the resident model take leases directly (the child's own scheduler
handles same-model concurrency). Requests for another model wait in a bounded
FIFO (`--max-queue`). Concurrent arrivals for the same target coalesce onto one
load/switch; a switch requires the old model's leases to be zero **and** the
child's scheduler to report drained before the old child is stopped and reaped.
The next child is not spawned until the old child and its process group/job are
confirmed gone, so two GPU models never overlap.

- Queue full: `429` `queue_full` with `Retry-After: 1`.
- Queue timeout: `429` `queue_timeout` with `Retry-After: 1`.
- Waiter cancellation (client disconnect before commit) removes the ticket and
  never spawns a child.
- Once a load or switch is committed (child spawning started or the old model
  entered draining), it finishes even if the initiating client disconnects, so
  the gateway is never left half-switched.
- A lease is held for the entire upstream request and downstream response/SSE
  stream. Each upstream request uses one HTTP connection with `Connection:
  close`; if the downstream client disconnects or times out, the edge sets
  cancellation and closes the upstream connection so the child detects the
  disconnect, drains its turn, and the lease is released.
- SSE responses are streamed with a flush per chunk (`text/event-stream`,
  close-delimited, no buffering into JSON). Once SSE headers are committed, an
  upstream error closes the stream without appending a JSON error object.
- Child status codes, OpenAI error envelopes, `Retry-After` and non-hop headers
  are preserved. Upstream connect/read failures become `502`/`504` OpenAI error
  envelopes before headers are committed.

## Idle behavior

With `--idle-timeout` positive (default `600`), the resident child is fully
stopped and reaped after that many idle seconds, freeing RAM/VRAM. The timer
advances only when a real inference lease completes or while the child's busy
probe still reports draining cancelled turns; `/health`, `/v1/models` and idle
probes do not extend it. The next request loads the model again on demand.
`--idle-timeout 0` disables manager idle unloading.

## Failed switch state

If preflight fails before a switch commits, the old model stays `READY`. If the
old child has already stopped and then the target fails preflight/load (or the
load timeout expires), the gateway goes to `EMPTY` with `last_error` visible in
`GET /health` (authenticated detail), kills/reaps the failed target, and does
not automatically restart the previous model. A later request loads its named
model on demand.

If the resident main `coli serve` process exits unexpectedly — even when a
native engine descendant is still alive — the supervisor treats the main exit
as dead, reaps the whole process group/job, returns to `EMPTY` with
`last_error`, and the next request reloads cleanly.

## Logs and child lifetime

Every child writes stdout/stderr to a log file in `--log-dir` (default: system
temp `colibri-model-manager-logs`), named `<model-id>-<port>.log`. Logs are
files, never undrained pipes, so heavy startup output cannot deadlock a child.
Children are launched as `coli serve --model ... --host 127.0.0.1 --port <private>
--model-id <id> --ctx <context> ...`, with `COLI_IDLE_TIMEOUT=0` and a random
per-child `COLI_API_KEY` in their environment. On Windows each child is held in
a manager-owned `KILL_ON_JOB_CLOSE` job and stopped with `CTRL_BREAK` then a
hard job/process kill; failure to create the job aborts startup. On POSIX
children run in their own session/process group, stop with `SIGTERM` then
`killpg(SIGKILL)`, and carry a parent-death pipe watcher so a `SIGKILL`ed
manager cannot leave the child/native engine running.

## Ollama is never touched

The gateway only manages children it spawns from the explicit config. It does
not read, modify, load or evict Ollama blobs/models, and a running Ollama model
is outside its lifecycle.

## Testing and live validation

CPU tests cover registry/preflight, supervisor leases/switching, process
launcher, HTTP edge and CLI wiring with fake children and mocked process
semantics; they launch no real weights and touch no GPU. Run them from `c/`:

```bash
python -m unittest tests.test_model_manager_cli tests.test_model_manager \
  tests.test_model_backend tests.test_model_gateway \
  tests.test_model_manager_registry tests.test_idle_engine
```

Live validation still requires real model directories, a built engine and the
target GPU/CPU, and must be done deliberately outside the unit suite. Start with
a model whose runtime is already validated (for example Qwen4), then check:
first request loads one child, `/health` reports `resident`/`ready`, a request
for another configured model switches without overlapping children, an SSE
client disconnect lets the child drain and releases the lease, idle unload frees
the child, and server shutdown leaves no child process. GLM-5.3-Flash and
Qwen3.8-turbo-coder runtime settings were not live-validated when this feature
was written; do not treat them as accepted until separately verified. Keep
local absolute paths out of committed configs and docs.
