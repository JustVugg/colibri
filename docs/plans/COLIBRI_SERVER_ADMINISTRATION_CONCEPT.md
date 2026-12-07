# Colibri Server Administration — Concept Draft

**Status:** future concept only (C31 follow-on); no implementation or wiring authorised.  
**Purpose:** a compact, honest visual interpretation of Colibri's structured execution evidence—not a control surface and not an inference change.

![Illustrative dark instrument-panel mockup](assets/colibri-admin-concept.svg)

> All numbers and states in the illustration are deterministic **mock data**. They
> do not claim physical GPU-core activity/residency, real allocation totals, or a
> measured Colibri run.

## Why, and when

The eventual `/admin` page on the local server (for example `localhost:8001/admin`)
would help an operator see one request's phase ledger, CPU/Metal attempts,
memory-pressure signals, routing shape, and uncertainty in one place. It is a
viewer for evidence, not proof that a resource was usable or that overlap was
legal.

It is deferred. C30e E1 remains unqualified; E2 and C31 have not begun. This
document neither opens those milestones nor permits telemetry/dashboard wiring,
model runs, scheduling changes, kernel changes, or inference-path changes.

## Proposed experience

Top-line cards: generation `tok/s`, context tokens, **OS unified-memory pressure
(state/proxy, not allocation)**, and active requests. Tabs are intentionally
separate so a headline cannot erase uncertainty:

| Tab | Intended signals | Evidence status today |
|---|---|---|
| Overview | request phase ledger, throughput, availability/staleness | C30d ledger is evidenced; dashboard is future |
| Execution | logical worker intervals; ready/block/queue/dispatch/complete; CPU/Metal attempt and outcome | partial C30/C30e observations; causal reconstruction future |
| Memory | OS pressure, VM/page-fault/residency proxies, supported resource observations | partial/proxy only; never add RSS, process footprint, and Metal allocation |
| Experts | 256-expert routing/selection heatmap by layer, fetch/hold where supported | routing shapes need a typed contract; future view |
| Layer inspector | one layer's dependency chain and operation outcomes | future drill-down |
| Timeline | common monotonic event timeline, gaps/drops/clock provenance | future shared trace view |
| Requests | request lifecycle, phase/accounting coverage, sanitized identifiers | future aggregation |
| Flock | bounded server/worker health and queue summaries, not a placement controller | future capability |
| Event log | structured warnings, fallbacks, unsupported fields, replay gaps | future typed stream |

**Unit discipline:** execution donuts compare only accounted elapsed work in one
common unit (for example ms in a declared request window). An IQ2 row-dot is a
work/count unit, not elapsed time; show it separately. CPU fallback, ineligible
Metal attempts, discarded speculative work, and unknown/unaccounted time must
remain explicit rather than being painted as Metal activity or summed into a
throughput claim.

## Lightweight architecture

```text
existing human logs / initial JSONL     long-term shared typed observations
              \                                  /
               +-- adapter (off hot path) ------+
                              |
              /api/admin/snapshot  (read-only JSON)
              /api/admin/events    (typed SSE)
                              |
       static /admin assets: HTML + CSS + native ES modules + SVG
```

The first useful contract is a JSON snapshot plus typed Server-Sent Events:
request/layer IDs, a common monotonic timestamp, phase and unit, provenance,
availability, and reason codes. Event producers use bounded queues and
coalescing; the UI displays `dropped`, `stale`, `unsupported`, and replay gaps.
Reconnect includes a cursor/sequence and a bounded replay window, otherwise an
explicit gap—not invented continuity. Existing readable logs and JSONL can feed
an initial adapter, but arbitrary text parsing is never the long-term hot-path
source; shared typed observations are.

Suggested future-only layout:

```text
c/admin/                  # read-only endpoint and telemetry contract
c/admin_static/            # index, CSS, ES modules, SVG helpers
docs/admin/telemetry.md    # field/unit/provenance contract
docs/plans/assets/         # static concept artwork
```

The page can stay deliberately plain: vanilla HTML, CSS Grid/Flexbox/media
queries, ES-module event handlers, SVG line/donut charts and CSS heatmaps/bars.
Canvas is optional for dense timelines. React, Node, npm, a bundler, and a
third-party chart library are not required.

## Guardrails

- Read-only, authenticated local admin endpoints; default bind and exposure
  policy must be explicit. No prompt/completion text, credentials, tool inputs,
  model paths, or raw user content in events.
- Bound retention, payload size, cardinality, queue depth, and UI history; do
  not add meaningful work or synchronisation to inference just to draw a chart.
- Capability/provenance is displayed with every panel. Unsupported counters are
  `unavailable`; logical workers are never renamed as physical CPU cores, and
  no GPU-core/thread residency is fabricated.
- Treat OS pressure, RSS/footprint, and Metal allocation as distinct, non-additive
  measures. Show only a supported metric with its source and sampling window.

## Later sequence and acceptance

1. After the C30e review/approval and an explicit C31 authorization, agree the
   small typed schema, units, privacy rules, and unavailable/gap behavior.
2. Build the static view first against a deterministic dummy-data/replay adapter
   marked as illustrative; test reconnect, stale data, overflow, fallbacks, and
   unsupported shapes without touching inference.
3. Wire selected real observations only when their contract has stabilised,
   preserving C30 ledgers and validation gates; qualify measurement overhead and
   correctness separately.

Acceptance means a local authenticated read-only page can render a snapshot and
recover from an SSE interruption; every chart names its unit/provenance; known
fallback/discarded/unknown work stays visible; privacy and bounded-overhead tests
pass; and a real panel never claims unsupported hardware or additive memory
figures. It does **not** mean dashboard charts establish C30e qualification or
C31 scheduling safety.
