# OpenAI-compatible API, KV contexts & web UI

## `coli serve`

`coli serve` keeps one model process loaded and exposes a text-only
OpenAI-compatible HTTP API. (Clients that speak Ollama's API instead -- Open WebUI,
the Ollama libraries -- get it from `coli gateway`, which sits in front of this
server: [openwebui.md](openwebui.md).) The gateway uses only the Python standard library;
inference still runs in the same dependency-free C engine.

```bash
cd c
COLI_MODEL=/nvme/glm52_i4 COLI_API_KEY=local-secret ./coli serve \
  --host 127.0.0.1 --port 8000 --model-id glm-5.2-colibri

curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Authorization: Bearer local-secret' \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "glm-5.2-colibri",
    "messages": [{"role": "user", "content": "Hello"}],
    "stream": true
  }'
```

Implemented endpoints are `GET /v1/models`, `GET /v1/models/{model}`,
`POST /v1/chat/completions`, legacy `POST /v1/completions` and
`POST /v1/systemone`, colibri's one decision API ([systemone.md](systemone.md)):
the request and reply of TypeSafe's Jev API, scored by a language model through
its logprob channel or answered natively by a decision model such as
[Laya](laya.md),
[GLiNER2.5-Decide](gliner_decide.md) or [Clef](clef.md). Chat and
completion requests support JSON responses, SSE streaming, usage counts,
`max_tokens`/`max_completion_tokens`, `temperature`, `top_p`, and up to four
custom `stop` sequences. `max_tokens` is a ceiling, not a target: when the
prompt leaves less room than the budget asks for, every engine clamps the
budget to what the context holds and the reply ends with `finish_reason:
"length"`; only a prompt that does not fit is refused, with
`context_length_exceeded` (#260, #1641). A request without a budget gets the server's
ceiling (`--max-tokens`, reported by `GET /health` as `max_tokens`); a chat server started by
`coli serve`, `coli web` or `coli chat` without `--ngen` sets none, so a response may run to
the end of the context: a reasoning model's turn is its reasoning plus its answer (#382).
Stop sequences are removed from the response and end generation early in both JSON and
streaming modes.

On the GLM engine, legacy `POST /v1/completions` also accepts a non-empty
`prompt` array of integer token IDs, for example `[12, 345, 6]`. The IDs go
directly to the engine's pre-tokenized intake; they must be non-negative and
within the model's vocabulary. An out-of-vocabulary ID receives a `prompt`
400. Other engines currently reject token-ID prompts with a named 400, and
batched prompts (arrays of strings or arrays of arrays) remain unsupported.

A trailing `assistant` message *continues* that turn instead of starting a new
one: the prompt ends inside it, which is the official template rendered with
`add_generation_prompt=False`. This is on by default — a message list ending in a
non-empty `assistant` turn continues, the same contract as Anthropic's API — and
there is no request field for it, because a trailing assistant turn already says
"continue me" and a body extension would only be reachable by hand-written JSON
rather than from the clients that want it. The server-side switch
`COLI_CONTINUE_ASSISTANT=0` restores the old behaviour (fold the turn into a
completed one and append a fresh cue). Continuation is refused together with
`tools`/`tool_calls`, because the tool-call parsers read an assistant turn from
its start, and the turn must carry text not ending in whitespace: the template
strips trailing whitespace, so the model would resume from different bytes than
the ones sent. A family whose renderer has no open-turn shape yet falls through
to the old behaviour rather than erroring — though every shipped family supports
continuation today, Kimi K3 included (its open turn is framed engine-side, in
`kimi_k3.c`, not derived in the gateway renderer).

A continuation resumes from the exact bytes you send, which makes the split
point part of the prompt. Splitting mid-word puts the model at a token boundary
it would not have produced itself, and the first generated token is conditioned
on that split: measured on GLM-5.3-Flash, `The capital of France is Par`
completes to `París`, not `Paris` — deterministically, across every effort level
and both endpoints. The continuation is real (the model finished the partial
word rather than restarting, which is the behaviour this feature exists for);
the spelling is an artefact of where the split fell. This is inherent to
resuming from an arbitrary byte offset rather than specific to this engine, and
it is the same hazard as the trailing whitespace above — in the one form that
cannot be refused, because splitting mid-word is sometimes exactly what the
caller wants. Split at a token-ish boundary when the spelling matters. The extension
`x_colibri_ignore_leading_stop: true` discards leading stop sequences until
the first non-whitespace response content, which is useful for local templates
that occasionally emit a role marker before the answer; strict OpenAI stop
behavior remains the default for client-provided sequences. GLM chat requests
with no client `stop` automatically use the template's `<|user|>` and
`<|observation|>` role markers, patiently ignoring only leading markers; this
prevents a model-completed turn from silently generating a new user or tool
turn. Inkling chat and legacy completion requests receive no implicit GLM stop
sequences. The extension
`enable_thinking: true` enables GLM-5.2's reasoning block; the standard
`reasoning_effort` field also enables it unless set to `none`.

The full GLM-5.3 also runs on the `colibri` engine and shares GLM-5.2's model
architecture identifier. When its official `chat_template.jinja` (or that template
inside `tokenizer_config.json`) is present, the gateway selects GLM-5.3's always-open
reasoning contract: maximum effort by default; `enable_thinking: false` or
`reasoning_effort: "none"` requests its minimum supported effort, Low, rather than
closing a thinking block the model cannot disable. Reasoning remains separate
from answer content. GLM-5.2's existing opt-in behavior is unchanged.

The FP8 converter preserves `chat_template.jinja` alongside the tokenizer metadata.
For an older converted GLM-5.3 folder missing that metadata, copy the template from
the original checkpoint into the converted folder before restarting the gateway.
The folder name alone does not select this contract; a folder without the template
keeps the existing GLM behavior. This is separate from the GLM-5.3-Flash engine.

The optional template check needs Jinja2 and the original checkpoint's template,
not its weights:

```sh
python3 c/tests/glm53_chat_template_harness.py --full-model --template /path/to/GLM-5.3/chat_template.jinja
```

On Qwen3.6 the extension `preserve_thinking` is the official template's kwarg of
the same name: past assistant turns keep their `<think>` block, with the
`reasoning_content` the client sends back, empty when it sends none. It
defaults to `true` when thinking is off and to `false` when it is on. With
thinking off, the empty block is the one each past turn was generated after,
so a client that resends only `content` sends the history the engine already
holds and the KV prefix is reused instead of prefilled again (#1759). With
thinking on a standard client drops the reasoning, the history cannot match
either way, and the template's default applies; a client that sends
`reasoning_content` back can set `preserve_thinking: true` to get the reuse
too. Both values render byte for byte like the official `chat_template.jinja`.

`thinking_budget: N` limits a chat request's reasoning to about N tokens (a positive
integer, also read from `chat_template_kwargs`). When the reasoning reaches N the gateway
stops the engine, closes the block as the model's template does, and the answer continues
in the same slot with what is left of `max_tokens`. The few tokens the engine wrote before
it read the stop are kept, so the reasoning can run slightly past N, and a character
that takes several tokens counts once. `usage` adds up both parts; the closing marker is
not counted. Without a budget a model that never closes its reasoning spends all of
`max_tokens` there and returns an empty answer. `COLI_THINK_BUDGET=N` sets a default for
the requests that name none. An engine that reuses the prefix it holds reads only the
marker again; one that does not reads the prompt twice. On Inkling-2 the budget ends the
reasoning part and opens the text part, as its template writes a turn. With tools offered it
ends the reasoning part and the model opens the next part, a call or text; one more reasoning
part is ended at once, into the text part. A reasoning part the model ends by itself is left
as it is. The first
Inkling, Kimi K3, Muse Spark, Flint and the models with no thinking mode refuse
`thinking_budget` with a 400, as does a request with `logprobs`; the server default is
ignored there.

The server serves one generation at a time: the model stays in one persistent
process, so concurrent HTTP requests queue instead of loading duplicate model
copies. Tool calling depends on the active engine; see the support matrix below.
Images and token penalties return an explicit error rather than being silently
ignored. The OpenAI-compatible endpoints request log probabilities only from a
glm engine (see below); on every other engine such a request is refused with a
named error, never silently ignored. `seed` is honoured only by engines that
seed their requests, and accepted and ignored on the others (see below). Audio
is accepted only by Inkling checkpoints with audio support. The default bind
address is localhost; set `COLI_API_KEY` before exposing the server beyond the
machine.

Request bodies must fit within 4 MiB and the running Python JSON parser's
limits. An integer or nesting depth the runtime cannot parse receives HTTP
400 before engine work; the gateway preserves the runtime's limits.

The hosted-platform bookkeeping fields `store`, `metadata`, `service_tier`,
`user`, `safety_identifier`, `parallel_tool_calls`, `prompt_cache_key`,
`verbosity`, `web_search_options`, `moderation`, and
`stream_options.include_obfuscation` are accepted and intentionally ignored:
they have no local equivalent and do not affect generation. Unsupported
result-shaping requests are refused explicitly: `best_of` values above 1, a
non-empty `logit_bias`, and `suffix` infill. The optional `modalities` array
accepts text output only; malformed values and requests for other output
modalities receive a named 400 rather than silently returning text.

### `prompt_tokens_details.cached_tokens`

When the engine reports prompt-prefix reuse on its `DONE` frame (all generation
engines), `usage` on `/v1/chat/completions`, `/v1/completions` (both JSON and
streaming with `stream_options.include_usage: true`), and the Responses shim
includes `prompt_tokens_details: {"cached_tokens": <n>}` (or
`input_tokens_details.cached_tokens` on `/v1/responses`), giving the exact
number of prompt tokens served from the engine's KV prefix cache, pinned
snapshot, prefix store, or cross-slot adoption (`0` on a cold prefill). Older
engines that omit the count from `DONE` omit `prompt_tokens_details` rather
than fabricating `0`.

### `seed`

On an engine that seeds its requests, `seed` (any signed 64-bit integer) starts
that request's sampler from a state of its own: the same seed, the same request
and the same batch shape draw the same tokens at any temperature. A different
batch shape (other requests decoding alongside it) is not covered, since the
rows of a batch are not computed bit for bit as they are alone. A value that is
not such an integer is a named 400 (`invalid_value`).

No engine seeds its requests yet; their support is being added one engine at a
time. On the others `seed` is accepted (not rejected) for OpenAI-API
request-shape compatibility, the value is not validated, and the server puts
nothing on the wire for it, so it has no effect at any temperature.

### Log probabilities and prompt echo

`/v1/completions` accepts the legacy integer `logprobs` (**0–32**; 0 means no log
probabilities at all, see below; the upper bound is the engine's top-32 read-out
interface, and anything above 32 is a named 400) and boolean `echo`;
`/v1/chat/completions` accepts boolean `logprobs` plus integer `top_logprobs` (0–32) and
returns `choices[].logprobs.content[]` (`{token, logprob, bytes, top_logprobs}` per
generated token) — chat has no `echo` concept and rejects one with a 400. Each endpoint
takes the OpenAI request shape for it and refuses the other's by name. A non-boolean
`echo` is a named 400 (`invalid_value`) on both endpoints, independent of whether
`logprobs` is requested at all. On chat, `top_logprobs` is type- and range-checked even
when `logprobs` is false or absent, so a malformed `top_logprobs` is a named 400 whether
or not the gate it would feed is open; a valid `top_logprobs` with `logprobs` off remains
a documented no-op.

The zero semantics are explicit, not a truthiness accident: on `/v1/completions`,
`logprobs: 0`, `false` and `null` all mean **no log probabilities** (the request succeeds
with `choices[].logprobs: null`, exactly as if the field were omitted), while boolean
`true` is a named 400 — the legacy field is an integer count, and a boolean carries no
count. On `/v1/chat/completions` the field is a boolean gate (`null` behaves like `false`;
any integer is a named 400). `echo: null` normalises to absent on both endpoints, so a
client that serialises its whole request model with nulls is never refused for a field it
did not mean to set. `logprobs` together with `stream` is a named 400: per-delta log
probabilities are not built.

`/v1/completions` with `echo: true` returns the full legacy `logprobs` object (`tokens`,
`token_logprobs`, `top_logprobs`, `text_offset`) covering the echoed prompt plus any
generated tokens, and `text` itself is the reconstructed prompt followed by the completion
(the standard OpenAI legacy behavior for `echo: true`) rather than the completion alone;
`echo: true` without an active `logprobs` request is a named 400 (`echo` requires
`logprobs`): the prompt echo is built out of the engine's per-token records, so without
them there is nothing to echo, and a request that asks for one is told so rather than
served without it. Echoing a prompt with no logprobs at all is offered as a separate
proposal. `text_offset` is a character offset into
that same returned `text` string, always counted from 0 — including when `echo` is false,
where `text` holds only the completion and the offsets describe only that text, not a
position within the (unreturned) prompt.

`"".join(tokens)` is the returned `text`: where a `stop` sequence matches partway through
a token, that token's `tokens` entry is truncated to the characters actually emitted (a
`stop` of `"lo"` against a token decoding to `"Hello"` reports `"Hel"`), rather than being
dropped or reporting characters the client did not receive. On chat, a truncated entry's
`bytes` — and its `top_logprobs` entries' `bytes` — are truncated with it, to the UTF-8 of
the characters that entry reports. An entry that was not truncated keeps its frame's own
payload, which need not be the encoding of its `token`: a frame carrying only part of a
multi-byte codepoint reports `token: ""` with that frame's bytes.

The requested top-k table is **unsorted** on the wire — do not assume the first entry is
the argmax. Per-token values are printed by the engine to six decimal digits of precision.
Non-finite values (a degenerate all-`-inf` logit row, say) serialize as JSON `null`, never
a clamped number.

These endpoints request the numeric per-token channel only from an engine whose family
reads out every prompt position `echo` needs (`logprobs_echo` in `c/family_registry.py`:
glm, qwen36, mimo and ergo); on every other engine the request returns a named 400 rather
than being silently ignored. A checkpoint that ships another family's chat template (a
Qwen3.8-27B, Qwen3-Coder, Flint, Muse Spark or LFM3 checkpoint on the qwen36 engine) keeps
the channel on `/v1/completions`, which renders no template and parses no tool call, and
loses it on chat, where that template's tool-call parser reports no spans to align the
records with. Mistral-Large-4 has it on neither: its `[THINK]` markers are rewritten on
every endpoint. That is a statement about what these endpoints request, and about nothing
else. `coli bench` scores every such model through `/v1/completions` (`echo`, `logprobs: 1`,
`max_tokens: 1`), as lm-evaluation-harness does with an OpenAI-compatible server.

Known limitations, current build:

- **Cost.** Requesting `logprobs` at all — completions or chat, `echo` or not — asks the
  engine for a full read-out pass over the whole prompt, because the request carries one
  opt-in and not a separate "echo" one. Such a request normally forfeits prefix-cache
  reuse. There is no cap on prompt length for it, so a very long prompt pays a
  correspondingly large one-shot cost.
- **Waiting.** A logprobs request waits for the engine exactly as any other request waits.
  An engine that never acknowledges the submission — one older than this extension, or one
  whose parser disagrees about the header's shape — leaves the request waiting, as it
  would through a cold prefill. There is no separate bounded wait for the opt-in. A request
  whose per-token frames could not be read waits the same way: the turn belongs to the
  engine until it sends a terminal frame, so the refusal below is delivered then rather
  than the moment the unreadable frame arrives. The engine is sent one stop when that
  happens, so the turn does not spend the rest of its budget on a response nobody receives.
- **Cancellation.** A cancel may not take effect until the read-out this request asked for
  has finished, so the window in which a disconnect goes unnoticed is wider on a long
  prompt than it is without `logprobs`.
- **Alternative-token labels.** `top_logprobs` entries for candidate token ids other than
  the position's own actual token are not decoded text (no server-side tokenizer exists, by
  design) — they are labeled `<token_id:N>`. Only the position's own token, identified by
  an exact logprob match rather than by id, gets its real decoded text.
- **The sampled token is not guaranteed to appear in its own `top_logprobs` table.** The
  engine's numeric channel reports the top-k candidates by its own read-out; if the chosen
  token falls outside that table, no entry represents it, and the response's
  `token_logprobs`/`logprob` field is still the chosen token's own value read from the
  frame directly, not looked up in the table.
- **The arrays describe the text the client received, exactly, and nothing beyond it.**
  Every generated token is located in the returned text by its span in the raw engine
  stream, so the stage that consumed a character decides how much of that token's entry
  reaches the array: a token a matched `stop` cut partway through reports the characters
  that were emitted, and generated text that does not reach `message.content` — reasoning,
  template markers, tool-call syntax, a swallowed role marker — is not described there.
  Reasoning, template and tool-call tokens are therefore not described by
  `logprobs.content`; a separate field for the full stream is proposed separately. On
  every response that carries logprobs, `"".join(tokens)` is the returned `text` and
  `"".join` over `logprobs.content` is `message.content`. When the engine's records cannot
  support that — they stop short of the generated text, or none arrive at all — the
  request is refused by name rather than answered with arrays describing a prefix.
- **Engine-side faults are named, not generic.** When the engine's per-token records cannot
  answer the request, the 5xx body carries a `code` saying what the engine did:
  `engine_logprob_tail_malformed` (a numeric tail this server cannot read — it fails that
  one request and no other), `engine_echo_position_malformed` (an unreadable prompt-echo
  position, which is a different field of the same frame),
  `engine_duplicate_logprob_candidate` (a top-k table repeating a candidate at one
  position), `engine_logprob_records_incomplete` (records that stop
  short of the generated text, none at all, or — under `echo` — no prompt-echo records,
  any of which would leave the arrays describing a prefix), and
  `engine_pinned_prefix_not_echoed` (a KV slot holding a pin snapshot, so the echoed
  positions would not start at 0). No logprobs-bearing response is ever a truncated or
  half-described 200.
- **Server-side buffering.** A request that asks to see the echoed prompt (`echo: true` on
  `/v1/completions`) has its full echo table held in memory for the request's lifetime; no
  streaming is allowed together with `logprobs`, so that hold is bounded by one
  non-streaming response. A logprobs request that does not ask for the echo — all of chat,
  and every `echo: false` completion — retains nothing: the engine still sends an ECHO frame
  for every prompt position, and they are dropped as they arrive rather than held.

### Tool-calling support

| Engine | OpenAI `tools` | Anthropic `tool_use` | Native format |
|---|---|---|---|
| GLM-5.2 (`colibri`) | yes | yes | `<tool_call>` blocks |
| GLM-5.3-Flash | yes | yes | `<tool_call>` blocks, with the 5.3 declaration block |
| DeepSeek V4 | yes | yes | native DSML tool-call blocks |
| Inkling | no | no | active tool declarations/choices return HTTP 400 |
| Kimi K3 | yes | yes | native XTML `tools`/`call`/`argument` blocks (#1143) |
| MiMo-V2.6 | yes | yes | native `<tools>` / `<tool_call>` blocks |
| Qwen3.6 | yes | yes | native `<tool_call>`/`<tool_response>` blocks, the same XML-ish form as Qwen3.8 |
| Qwen3.8-Flash-Next | yes | yes | native `<tool_call>`/`<tool_response>` blocks |
| OLMoE | no | no | active tool declarations/choices return HTTP 400 |

On supported engines, pass OpenAI `tools` and optionally `tool_choice` to
`/v1/chat/completions`. The Anthropic endpoint translates `tools`,
`tool_use`/`tool_result`, and the `auto`, `any`, `none`, and forced-tool choice
modes into the active engine's native prompt and back into protocol responses.
Protocol support does not guarantee that every quantized model emits valid
tool syntax; `COLI_TOOL_SALVAGE=1` is an opt-in recovery path for malformed GLM
int4 tool calls. DeepSeek V4 uses its strict native DSML parser instead.

If Qwen returns literal `<tool_call>` blocks in an OpenAI chat reply, check
the server log for `[api] qwen tool call to ... not taken:`. Compare the
function name and arguments with the `tools` sent in that request. For
example, if a tool requires a non-nullable `path` and the model omits it,
the block stays in `message.content`. A valid block in the same reply can
still appear in `message.tool_calls`. For streaming replies, look in
`choices[].delta.content` and `choices[].delta.tool_calls`. Dispatch only
structured calls and treat the remaining XML as text.

If the log says `qwen tool markers present but no call parsed`, check
whether generation stopped before the closing tag.

A parameter the schema declares as an `array` or an `object` is sometimes written
the way Python prints it rather than as JSON: `[7, 'x,y', None]`, a trailing comma.
Every call form reads such text as a Python literal, with JSON's `null`, `true` and
`false` accepted too, and passes it on as that list or dict when every part of it is a
JSON value (Kimi K3 goes by the type its argument tag names; DeepSeek V4 and V4.1 read a
call's whole arguments this way when they are not JSON). The text is parsed, never run.
Anything else keeps the form's previous answer: tuples, sets, non-string keys,
non-finite numbers and cut-off text are not read, and `strict_tool_calls` accepts
JSON only. The gateway logs `[api] tool call: an array argument written as a Python
literal, read as one` for each such value.

`tool_choice: "required"` is a prompt-level instruction, not a sampling
constraint. Every renderer that offers a tool block appends the same one line to
it, and no renderer filters tokens or forces the sampler, so a model that
answers in prose anyway has done nothing the API said was impossible.
Grammar forcing is not a remedy: that path feeds a draft the engine then
verifies, so a schema the engine cannot compile costs the speedup and nothing
else. An engine with no tool block to attach the instruction to (Inkling, OLMoE
without `COLI_TOOL_FALLBACK=1`) answers HTTP 400 rather than accept the choice
and ignore it.

A forced choice, `tool_choice: {"type": "function", "function": {"name": …}}`,
is applied per engine and the engines do not agree on how: some narrow the
offered tools to the named one, some keep the full list and name the tool in
prose instead, and some (Qwen3.6, Qwen3.8) do neither. Read the rendered prompt
rather than assuming the request was honoured.

For GLM calls that will execute tools, an OpenAI chat request may set
`"strict_tool_calls": true`. This opt-in accepts only complete `<tool_call>`
blocks whose function and arguments match the declared tool schema. It returns
HTTP 502 with code `invalid_model_tool_call` for incomplete, duplicate, unknown,
or invalid arguments and for a tool call cut off by the generation limit. It
never recovers or salvages a malformed call. The default recovery behavior is
unchanged. Strict mode currently requires `stream: false` and does not support
`logprobs`; these combinations receive HTTP 400 before generation.

When a reverse proxy or MagicDNS hostname preserves a public `Host` header,
trust that exact hostname with repeatable `--allowed-host` options. The
comma-separated `COLI_ALLOWED_HOSTS` environment variable is equivalent:

```bash
COLI_ALLOWED_HOSTS=llm.example.com ./coli serve --model /nvme/glm52_i4
# or: ./coli serve --model /nvme/glm52_i4 --allowed-host llm.example.com
```

Only configure hostnames or IP addresses you control; there is no wildcard.
This setting extends the DNS-rebinding allowlist and is independent of CORS and
API-key authentication.

Browser access from the Vite development server and Tauri local origins is
enabled by default. Repeat `--cors-origin https://your-ui.example` to allow
another exact origin, or use `--cors-origin '*'` only on a trusted local
network.

A POST that names an `Origin` runs only for an origin on that list or this server's own;
any other gets 403. A page on another site can send a POST without a preflight, and CORS
only decides whether it may read the reply, so without this the request would still run on
the engine. A script or an SDK sends no `Origin` and is not affected.

The engine owns its KV contexts, so HTTP generation uses a bounded FIFO
admission queue instead of pretending to run unsafe parallel sequences.
Configure it with `--max-queue N` (default 8) and `--queue-timeout SECONDS`
(default 300), or the `COLI_MAX_QUEUE` / `COLI_QUEUE_TIMEOUT` environment
variables. Saturated and timed-out requests receive OpenAI-shaped HTTP 429
errors before streaming headers are sent, except a streamed request that already
waited `COLI_QUEUE_HEARTBEAT_S` seconds: its stream is open, and the error arrives
as a `data:` chunk with the same error object. With `--max-queue 0`, a request
pinned to an occupied KV slot is rejected immediately even if another slot
is free. Queue deadlines are checked before slot assignment: an expired
waiter receives `queue_timeout` even if a slot is now available. `GET /health` exposes
active/queued/completed/rejected counters, and successful generation responses
include `x-colibri-queue-wait-ms` (not a stream that opened while it waited: its
headers went out first, and it beats `: waiting in the queue` comments instead).
Requests targeting any slot may use a free slot not reserved by earlier waiters.
An earlier pinned request keeps priority for its target; an earlier any-slot
request keeps priority across all slots. A full waiting queue does not reject
a request that can immediately take an unreserved free slot; the queue limit
bounds waiting requests, independently of active capacity.

### When the engine stops

`coli serve` starts the engine again when it dies (a crash, the out-of-memory
killer, a kill). While the new engine loads, `GET /health` answers 503 with
`{"status": "restarting"}` and `Retry-After: 5`, and nothing is admitted: a
request waits in the queue for the new engine, within `--queue-timeout`, rather
than failing on the old one. A request the dead engine was answering fails with
`engine_error` and frees its slot. A start that fails is tried again after 2 s,
then twice as long each time, up to 60 s. The authenticated `/health` counts the
restarts in `engine_restarts`, and the log names the cause:

```
[gateway] the engine stopped (colibri engine exited unexpectedly (killed by signal 9, SIGKILL, most often the out-of-memory killer)); starting it again
[gateway] the engine is running again (restart 1)
```

`coli chat` waits for a restarting server instead of starting a second one.

## Prometheus metrics

`GET /metrics` returns Prometheus text exposition (version 0.0.4). When an
API key is configured, supply the same `Authorization: Bearer ...` or
`x-api-key` header used for generation; missing or invalid credentials return
401. Without an API key, the endpoint follows the server's usual unauthenticated
access policy. Metrics contain no prompts, model paths, or request-ID labels.

All names start with `colibri_scheduler_`:

| Suffix | Type | Meaning |
|---|---|---|
| `active`, `queued`, `capacity`, `max_queue` | gauge | Admitted requests, waiters, KV slot capacity, and queue limit |
| `admitted_total` | counter | Requests admitted to a KV slot |
| `completed_total` | counter | Admitted requests that returned normally |
| `failed_total` | counter | Admitted requests that raised an error, excluding `ClientCancelled` |
| `rejected_total`, `timed_out_total` | counter | Queue-full refusals and queue timeouts |
| `cancelled_total` | counter | Cancellations detected before admission or during admitted work |
| `queue_wait_seconds` | histogram | Wait until admission, for admitted requests only |
| `slot_duration_seconds` | histogram | Slot occupancy until completion, failure, or cancellation |
| `first_output_seconds` | histogram | Engine-call start to first nonempty text or tool-output callback |
| `engine_call_seconds` | histogram | Duration of each finished engine generation call, including failure/cancellation |

Histogram buckets are 0.001, 0.01, 0.05, 0.1, 0.5, 1, 5, 10, 30, 60, 300 seconds,
and `+Inf`; each histogram exposes `_bucket`, `_sum`, and `_count`.
Counters reset when the gateway restarts. Collection does not call the engine
or consume a generation slot. `failed` is also included in `/health`'s
authenticated scheduler snapshot; failures no longer increment `completed`.

Cancellation is checked before acquiring an available KV slot, including when a
waiting request wakes as capacity becomes free. A request cancelled at this
point increments `cancelled_total`, but not `admitted_total`, and contributes
no admission-wait or slot-duration sample. Queue-full and scheduler-closed
checks can still reject a request before the cancellation check is reached.


The engine-call histograms exclude admission queue wait and prompt rendering.
First output is observed before the gateway's stop filtering, reasoning split,
or HTTP serialization: it can be reasoning or tool data, not necessarily
user-visible answer text. Empty callbacks, ACCEPT frames, and SSE keepalives do
not count. Calls that finish or fail without output add no first-output sample;
a failure after output retains that sample. Engine-call duration includes callback
processing and response writes during generation. One request can invoke the
engine multiple times (for example System One scoring), so these histogram counts are
engine calls, not HTTP request counts.

These are gateway observations, not end-to-end client TTFT, per-token latency,
or GPU kernel measurements. Output callbacks need not correspond one-to-one to
tokens. Slot occupancy includes any response handling while the slot is held. Validation/authentication failures before admission are not counted.
`completed` means the admitted handler returned normally, not that the client
received every response byte. Request exceptions can include client input or
transport errors as well as engine failures.

Example PromQL for the admitted-request queue-wait p95:

```promql
histogram_quantile(0.95, sum by (le) (rate(colibri_scheduler_queue_wait_seconds_bucket[5m])))
```

## Anthropic-protocol endpoint (`/v1/messages`)

The same server also speaks the **Anthropic Messages API**, so clients that only talk
to Anthropic endpoints — Claude Code, the Anthropic SDKs — work against colibri
without a shim. Nothing to enable: `/v1/messages` is served alongside
`/v1/chat/completions` on the same port.

```bash
curl http://127.0.0.1:8000/v1/messages \
  -H 'x-api-key: local' -H 'content-type: application/json' \
  -d '{"model":"glm-5.2-colibri","max_tokens":128,
       "messages":[{"role":"user","content":"Hello"}]}'
```

For Claude Code, point it at the server and give it any non-empty key:

```bash
export ANTHROPIC_BASE_URL=http://localhost:8000
export ANTHROPIC_API_KEY=local            # only enforced if you set COLI_API_KEY
export ANTHROPIC_MODEL=glm-5.2-colibri
claude
```

Supported on every served architecture: system prompts (string or text blocks),
multi-turn `user`/`assistant` messages, streaming with the full named-event
sequence (`message_start` → `content_block_*` → `message_delta` → `message_stop`,
plus protocol `ping` keepalives during long prefills), `stop_reason`, Anthropic
`usage` field names, and `x-api-key` authentication (`Authorization: Bearer`
also works). The gateway renders each request with the active engine's native
chat template; GLM, Inkling, Kimi K3, Qwen3.8, OLMoE, and DeepSeek V4 prompts are not
interchangeable. Where the engine exposes a reasoning mode, extended thinking
is enabled with `{"thinking": {"type": "enabled"}}` and translated to that
architecture's reasoning protocol; OLMoE disables it explicitly.
`{"type": "disabled"}` turns it off, and `{"type": "adaptive"}` (what Claude Code
sends) leaves the choice to the model: the family's default, as with no
`thinking` field and on `/v1/chat/completions` (on for Qwen3.8, Qwen4, the full
GLM-5.3, Muse Spark, MiMo, Ergo and LFM3, or for every family under
`COLI_THINK=1`). Any other `type` is refused. `budget_tokens` of an `enabled` request
limits its reasoning like `thinking_budget` above; a model that does not support the
limit runs without it. When thinking is on, `output_config.effort` (Claude Code's
`/effort`) sets the reasoning effort: `low`, `medium`, `high` and `xhigh` as
`reasoning_effort` takes them, and `max` as `xhigh` (`high` on Mistral-Large-4, its
highest level).

Tool use follows the per-engine matrix above. Unsupported engines reject active
tool declarations and choices explicitly instead of feeding another
architecture's markers to an incompatible tokenizer.

`stop_sequences` end the turn with `stop_reason: "stop_sequence"` and name the
sequence in `stop_sequence`; the model family's own role markers still end it as
`end_turn`. `POST /v1/messages/count_tokens` answers `{"input_tokens": N}`, an
estimate from the rendered prompt and the tokens per character measured on the
prompts served so far (nothing reaches the engine).

Not supported, and refused explicitly rather than ignored: `top_k`, and non-text
content blocks (images, documents). Errors use Anthropic's own
`{"type":"error","error":{...}}` envelope on this path, with the `type` its HTTP
status has in Anthropic's API (`authentication_error`, `not_found_error`,
`rate_limit_error`, `overloaded_error`, `api_error`, ...); an error after a stream
has started is sent as an `error` event before the close. Architecture-local
features that have not been wired to this protocol are likewise rejected with
an explicit error.

A trailing `assistant` message continues that turn by default on both the
Anthropic- and OpenAI-compatible endpoints (`COLI_CONTINUE_ASSISTANT=0` restores
the old behavior, where this endpoint appended a fresh cue). Note this changes
what an existing Anthropic client sees on `/v1/messages`: a trailing assistant
turn now continues rather than starting fresh — which is the real Anthropic
contract — and the off-switch is the escape hatch for anyone relying on the old
behavior.

> The prefill warning below applies here too, and applies *hardest* to Claude Code:
> its system prompt and tool catalog are large, and on a disk-streaming CPU path
> that is a long silent wait before the first token. Read it before you connect.

## Connect a coding CLI or editor

The API is OpenAI-compatible, so most coding CLIs and editor extensions work by
pointing them at Colibri as an *OpenAI-compatible* provider. Three settings:

- **Base URL** — `http://localhost:8000/v1`
- **Model** — `glm-5.2-colibri` (or whatever you pass to `--model-id`)
- **API key** — any non-empty string, e.g. `local`

Colibri needs **no** API key by default, but many clients refuse to start without
one — give them any dummy value. The key is only enforced if you set `COLI_API_KEY`.

Smoke-test the endpoint first (no key needed unless you set one):

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glm-5.2-colibri","messages":[{"role":"user","content":"hi"}]}'
```

**aider**

```bash
export OPENAI_API_BASE=http://localhost:8000/v1
export OPENAI_API_KEY=local
aider --model openai/glm-5.2-colibri     # the openai/ prefix routes to OPENAI_API_BASE
```

**crush** — add a provider to `crush.json` (`~/.config/crush/crush.json`, or
`%USERPROFILE%\AppData\Local\crush\crush.json` on Windows):

```json
{
  "$schema": "https://charm.land/crush.json",
  "providers": {
    "colibri": {
      "name": "Colibri",
      "type": "openai-compat",
      "base_url": "http://localhost:8000/v1/",
      "api_key": "local",
      "models": [
        { "name": "GLM-5.2 (Colibri)", "id": "glm-5.2-colibri",
          "context_window": 131072, "default_max_tokens": 1024 }
      ]
    }
  }
}
```

The `"api_key": "local"` dummy is what satisfies clients that demand a key.
`context_window` is only the client's budget display — set it to whatever your
KV configuration actually allows.

**pi** — add a custom provider to `~/.pi/agent/models.json` ([pi](https://github.com/earendil-works/pi-coding-agent) loads every OpenAI-compatible server through its `openai-completions` API):

```json
{
  "providers": {
    "colibri": {
      "baseUrl": "http://localhost:8000/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "compat": {
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": false
      },
      "models": [
        {
          "id": "glm-5.2-colibri",
          "name": "GLM-5.2 (Colibri)",
          "contextWindow": 131072,
          "maxTokens": 1024
        }
      ]
    }
  }
}
```

The `apiKey` dummy satisfies pi's auth requirement; colibri only enforces a
key if you set `COLI_API_KEY`. The `compat` flags tell pi to send the system
prompt as a plain `system` message and to omit `reasoning_effort`, which keeps
the request inside what the gateway accepts by default. If you serve GLM-5.2
and want its reasoning block, set `"reasoning": true` on the model and drop
`supportsReasoningEffort` — the standard `reasoning_effort` field enables
thinking on that engine. Then select the model with `pi --list-models` or the
`/model` picker (`colibri / GLM-5.2 (Colibri)`).

`contextWindow` is only the client's budget display — set it to whatever your
KV configuration actually allows. Tool calling in pi works on the engines in
the [tool-calling matrix](#tool-calling-support) above; on unsupported engines
pi's tool calls fail the same way any OpenAI `tools` request does.

The same provider entry serves the other engines — swap the model `id` and
`name` (`qwen3.6-colibri` for Qwen3.6, `deepseek-v4-flash-colibri` for DeepSeek
V4 Flash; `coli status` prints the id of the running model). Serve with a
context that fits pi's preamble plus the working set: pi sends its system
prompt, tool catalog and project instructions — about 5,000 tokens — before the
first user word, so start the server with e.g. `coli serve --ctx 32768` and set
`contextWindow` to the same value. Measured with pi 1.4.0 against
Qwen3.6-35B-A3B resident in RAM (Vulkan, Ryzen 9 9950X): the ~4,900-token
preamble prefills in about 30 s, and follow-up turns reuse the cached prefix.

**Continue, Cline / Roo, `llm`, the OpenAI SDKs, …** — set the provider's base
URL to `http://localhost:8000/v1`, the model to `glm-5.2-colibri`, and any dummy
key (`OPENAI_API_KEY` / `OPENAI_BASE_URL` for env-based tools).

> **Set your expectations before connecting an agentic CLI.** Two costs dominate,
> and the first one is invisible until you know it's there:
>
> 1. **Prefill.** Coding agents (crush, aider in repo-map mode, Cline, …) send a
>    large system prompt plus tool definitions — often 10–20k tokens — *before
>    your first word*. Prefill on the CPU-streaming path runs at a few tokens per
>    second (it is attention-bound, see #153), so a 15k-token agent preamble is
>    **an hour of silent "thinking" before the first output token**. The client
>    looks hung; it isn't. Smoke-test with the tiny `curl` above first — if that
>    answers in about a minute, the pipeline works and what you're paying for is
>    prompt size.
> 2. **Decode.** Roughly 1 tok/s for a large model, so multi-turn agent loops
>    (which re-pay the growing context every turn) compound the cost.
>
> Practical guidance: single surgical asks with a short context work; iterative
> agent sessions against a disk-streaming 744B model do not resemble a hosted
> API and mostly won't be worth the wait. If your client lets you trim or disable
> its system preamble and tool catalog, do it.

### Agents: Hermes Agent, OpenClaw, Cline

These agents need room: Hermes Agent refuses a window below 64,000 tokens, and
their first request alone is 5-14k tokens (a system prompt plus a few dozen tool
schemas). A server whose context nobody set gives a chat model 65536 tokens
whenever that fits in a quarter of the memory (more where a tenth allows it, see
[below](#conversations-longer-than-the-context)), and `GET /v1/models` reports
it as `context_length` and `max_model_len`. Hermes Agent reads it from there; for
the others, put the same number in their configuration (`coli serve` prints it:
`[gateway] 65536 tokens of context ...`). An agent that believes in a larger
window than the server holds compacts too late and ends in
`context_length_exceeded`.

Measured on 2026-10-11 against Qwen3.6-35B-A3B (int4) on a Ryzen 7 PRO 8700GE,
each agent asked to count the files in a directory with a tool:

| Agent | First request | Tools sent | Result |
|---|---|---|---|
| Hermes Agent 0.19.0 | 13,753 tokens | 27 | `terminal` called, the right count |
| OpenClaw 2026.10.1 | 10,855 tokens | 11 | `ls` called, the right count and the names |
| Cline CLI 3.0.70 | 5,566 tokens | 25 | `run_commands` called, the right count, 2 minutes in all |

The first request is the slow one: about 35 tokens a second of prefill on that
machine, six and a half minutes for Hermes' 13,753 tokens, with a keepalive on
the stream every 10 seconds so the client does not give up. The next turns
reuse the prefix and prefill only what is new.

**Hermes Agent** (`~/.hermes/config.yaml`):

```yaml
model:
  default: qwen3.6            # the --model-id of coli serve
  provider: custom
  base_url: http://localhost:8000/v1
  api_key: local
```

**OpenClaw** (`~/.openclaw/openclaw.json`; `contextWindow` is the server's
`context_length`):

```json
{
  "agents": { "defaults": { "model": { "primary": "colibri/qwen3.6" } } },
  "models": {
    "mode": "merge",
    "providers": {
      "colibri": {
        "baseUrl": "http://localhost:8000/v1",
        "apiKey": "sk-local",
        "api": "openai-completions",
        "timeoutSeconds": 3600,
        "models": [{ "id": "qwen3.6", "name": "Qwen3.6 (colibri)", "reasoning": false,
                     "input": ["text"], "contextWindow": 65536, "maxTokens": 8192 }]
      }
    }
  }
}
```

**Cline CLI**: `cline auth -p openai -b http://localhost:8000/v1 -k local -m qwen3.6`,
then `cline "..."`. In the editor extension, choose the *OpenAI Compatible*
provider with the same base URL and model, and set its context window to the
server's `context_length`.

## Conversations longer than the context

A chat request may opt into context compaction with the extension field
`"context_compaction": "auto"` (`"off"` is the default, the standard behavior;
`COLI_COMPACT=1` on the server makes `auto` the default for every client). The
chat UI and `coli chat` send it, so a conversation there never ends in
`context_length_exceeded`:

1. When the conversation does not fit the context, or leaves the answer less
   room than it asks for (up to a quarter of the context), the server asks the
   model itself to summarize the conversation before the new message. The
   request to summarize comes after the history the engine already holds, so
   only that request is prefilled.
2. The turn then runs on the system message, with the summary appended to it,
   and the last messages verbatim (about a quarter of the context, at least the
   new message).
3. The server keeps the summary, keyed by the messages it replaces. The client
   keeps sending its whole history; every later turn finds the same summary and
   renders the same prompt, so the engine's prefix reuse works as before until
   the next compaction. A restarted server summarizes once more.

The reply says what happened: a `compaction` object,
`{"summarized_messages": 8, "summary": "..."}`, in the JSON response and in a
stream chunk (empty `choices`) before the first token, and the header
`x-colibri-compacted-messages`. Pictures in the summarized messages become
`[image]`. A last message longer than the context alone is still refused with
`context_length_exceeded`.

The context itself: a server whose context variable nobody set (`--ctx`, or the
family's `CTX`, `Q36_MAXT`, ...) picks the largest of 16384, 32768, 65536, 131072
and 262144 tokens (up to the family's maximum) whose conversation state, for every
KV slot, takes at most a quarter of the memory up to 65536 tokens and a tenth
beyond (`RAM_GB` when set, the available memory otherwise; on a card run the free
memory of the smallest card the run uses, when that is less, since the chain keeps
the conversation state's mirrors on the card), and the family's own default when
even 16384 does not fit that. The larger share up to 64k is for
coding agents, which do not run on less. DeepSeek V4.1 and MiMo, whose expert cache
the plan sizes and which do not start without a slot a layer, count the prompt's
workspace beside the state: V4.1 prefills a prompt in one forward (about 200 KB a
token), so a 64 GB box gets 65536 tokens rather than the 262144 its 6.4 KB a token of
state allowed, which left the cache nothing. The state is counted as the engine
holds it: Qwen3.6 and Qwen3.8 (Qwen4 among them) keep K and V as float16, so
Qwen4-35B-A3B's 65536 tokens are 1.7 GB, not the 3.0 of float32 values. Where
CUDA runs the model (`COLI_CUDA=1`) the float32 count stays, since the card's
copies of the cache follow the context. The startup log says which
(`[gateway] 65536 tokens of context ...`), and `GET /v1/models` reports it as
`context_length` (and `max_model_len`), where agents read it.

## Isolated KV contexts

`coli serve --kv-slots N` allocates up to 16 independent sequence contexts.
Requests select one with the optional integer `cache_slot` field; ordinary
OpenAI clients omit it and keep the original slot 0 behavior.

```json
{
  "model": "glm-5.2-colibri",
  "messages": [{"role": "user", "content": "Continue this conversation"}],
  "cache_slot": 1
}
```

Each slot owns its token history and its conversation's state: the KV cache, and
on the engines that have them the DeltaNet, KDA and convolution states and the
compressed DeepSeek attention. The engine matches each request's tokenized prompt
against the slot's history and reuses the common prefix, so stateless HTTP turns
keep their cache across requests. On GLM-5.2 each slot also has its MTP window and
a crash-safe persistence file (`.coli_kv`, `.coli_kv.1`, ...), so the cache
survives an engine restart too. Use `COLI_KV_SLOTS=N` as the environment
equivalent. Start small: at the default 4096-token context, every slot costs
hundreds of MB, and `coli plan` counts them.

Every text engine serves the slots at the same time. Requests on different slots
are decoded together: each step takes the next token of every active
conversation as one batch, so the weights and the routed experts a step reads
serve all of them, while each row's attention and recurrent state stay its own
conversation's. A request gets the tokens it would get alone (greedy on the CPU,
the same bytes; `tests/serve_mux_check.py` checks it on every engine). A prompt is
prefilled when it arrives, between two steps. With more than one slot, the
engines other than GLM-5.2 and GLM-5.3-Flash draft nothing (MTP, DSpark and
prompt lookup follow one conversation), and their Vulkan dense chain, DeltaNet on
the GPU and Metal paths stay off; the Vulkan expert tier serves every
conversation's experts.

## The chat in the browser

One command serves the OpenAI-compatible API and starts the chat UI in front of
it, then opens your browser on the chat when the engine is ready:

```bash
./coli web --model <model-dir>     # the API on :8000, the chat on :8790
```

`coli web` is `coli serve` plus the chat UI (`ui/server.py`, Python's standard
library, no build step) on the API's port + 790 (`--ui-port` picks another); the
UI stops with it. The API's own address (`http://HOST:8000/`, where the dashboard
was before the chat) sends a browser on to the chat at the same host;
`coli web --no-ui` serves the API alone, as the desktop app runs it.
`coli serve` serves the API alone too, and `coli ui` starts the
chat next to a `coli serve` that already runs, on this machine or another
(`--backend http://HOST:PORT`). On a headless host use `coli serve` or
`coli web --no-browser` and point a browser at it from another machine.

The chat proxies `/v1/`, `/health`, `/profile` and `/experts` to the gateway, so
the page and the API share one origin: streaming answers with the reasoning in
its own block, pictures where the engine loaded a vision tower, documents (PDF,
Word, OpenDocument, PowerPoint, web pages, text) read into the message, web
search, the expert map, the monitor with each turn's profile, System One
(`POST /v1/systemone`, see [systemone.md](systemone.md)), the Models page and
coding agents. What it does and how: [ui/README.md](../ui/README.md).

## Unresponsive text engines

The gateway watchdog can also retire a text or decision engine that is alive but no
longer answers. Three deadlines, in seconds, all **off unless set** (unset or `0`):
when one expires the engine is killed and every request on it fails, and no value is
safe for every machine. A model streamed from a slow disk can read a prompt for
fifteen minutes without a frame, take minutes over a single token, and answer a
CANCEL only when the step it is in ends. That engine is working, not stuck.

| variable | expires when | where to start |
|---|---|---|
| `COLI_ENGINE_DECODE_STALL_TIMEOUT` | a request that has had its first DATA frame gets no further frame for this long | `300` on a server whose model writes a token every second or two; several times your slowest token otherwise |
| `COLI_ENGINE_CANCEL_TIMEOUT` | a request that has had its first DATA frame gets no terminal frame this long after CANCEL or STOP (from the later of the two) | `30` under the same condition; above your slowest step otherwise |
| `COLI_ENGINE_STALL_TIMEOUT` | a request that has had no DATA frame yet gets no ACCEPT, ECHO, TOOL or DECISION frame for this long, from its registration with the engine (a blocked pipe submission counts) | above the longest prompt you expect to be read; most engines send nothing while they read one |

The first is the one that catches an engine frozen mid-answer while `/health` keeps
answering: once the prompt is read every token sends a DATA frame, so a long
silence there is not a slow prompt. The cancel deadline does not run before the
first DATA frame, because until then some engines read a CANCEL only when the prompt
is done. A slow engine that keeps producing frames is never retired, however long
the whole request runs. Queue waiting is governed separately by `--queue-timeout`.
Each value must be finite and not negative.

On expiry, admission pauses and the old process is killed and reaped before a
replacement is loaded. All requests on that process fail; they are not replayed.

An engine that ends between two requests is a different case: a request it had not
started yet (no output sent to the client) waits for the engine `keep_engine` starts
in its place and runs there once, instead of failing. That is how an engine that lost
its GPU for real (a driver's reset; `COLI_VK_LOST_RESTART` in docs/ENVIRONMENT.md)
comes back on a fresh device without a failed turn. `COLI_ENGINE_RETRY_WAIT` (900 s)
bounds the wait for the new engine's load; a request that fails again, or one that
had produced output, fails as before.
The old pinned-prefix state is discarded. While recovery is pending, health is
unavailable and queued clients retain their ordinary queue timeout. If the OS
cannot reap the process, admission stays paused and the watchdog retries; it does
not load another engine over the live one. These limits require the watchdog
started by `coli serve`; they do not cover the separate image-engine protocol or
initial model loading.
