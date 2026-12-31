# Hy4.1-flash 220B-A12B (`hy4_flash`) Metal vs CPU on Apple M5 Pro 64 GB

**Date:** 2026-12-29
**Commit:** `db94e336f967309e16c40a5bfccea81757460bfb` (`colibri 2.5.0`, `dev`)
**Model:** `AngelSlim/Hy4.1-flash-GGUF` `Q4_K_M` (`hy_v4_flash`, 220B-A12B, 42 layers = 1 dense + 41 sparse MoE with 512 routed experts/layer and 16 active + 1 shared expert, 4 streamed Engram layers `[2, 12, 22, 32]`; 2-part GGUF totaling **156.79 GiB** / 168.35 GB on disk, linked via `python3 c/tools/gguf_import.py --mode link`, text-only without `--mmproj`)

## Hardware and build

- **Machine:** Apple Mac mini (`Mac17,16`), Apple M5 Pro — 18 CPU cores (6 Super + 12 Performance), 20-core Apple GPU (Metal 4), 64 GB unified memory
- **OS & toolchain:** macOS 27.3 (Build `26C62`, Darwin 27.3.0 arm64), Apple clang 21.0.0 (`clang-2100.5.3.3`), Homebrew `libomp`
- **Storage:** internal Apple SSD — `./c/iobench` (`O_DIRECT`, 8 threads, 64 × 19 MB = 1.3 GB in 0.18 s) measured **7.05 GB/s** (`2.8 effective ms/block`)
- **Build:** `make -C c hy4_flash METAL=1`
- **Pre-check:** `./c/tests/test_metal_chain` (`METAL=1`) → `PASSED: 0 failed` (`dsv4`, `attn_full`, `route`, `expert batch`)
- **GGUF SHA-256 verification:**
  - `Hy4.1-flash-Q4_K_M-00001-of-00002.gguf` (97.78 GiB): `90a97ef815fa7373dc49783c30a3eaaaddc397e561904dc72ed07498047de111`
  - `Hy4.1-flash-Q4_K_M-00002-of-00002.gguf` (59.01 GiB): `653156720fd560fea0f2c9b9cd5d25bef4b6946008d8624709e88bd3ad693ae3`
- **Background memory state:** local background services kept 2.3–8.3 GB resident (`active_requests=0`); all other large LLMs were unloaded before every session.

### Commands

```sh
# Build hy4_flash with Metal chain + tier
make -C c hy4_flash METAL=1
./c/tests/test_metal_chain

# Link the 2-part Q4_K_M GGUF (no weight copy)
python3 c/tools/gguf_import.py --mode link \
  <gguf-dir>/Hy4.1-flash-Q4_K_M-00001-of-00002.gguf <model-dir>

# Alternating A/B (1 Metal warmup, then 3 alternating CPU / Metal pairs, greedy)
PROMPT='Explain in three concise sentences how Mixture-of-Experts models reduce compute per token during inference.'

# Baseline (CPU, 20 GB RAM expert cache)
SNAP=<model-dir> COLI_VULKAN=0 RAM_GB=20 CTX=8192 NGEN=32 COLI_TEMP=0 USAGE_SAVE=0 \
  /usr/bin/time -l ./c/hy4_flash --prompt "$PROMPT" --ctx 8192 --max-tokens 32 --temp 0

# Trial (Metal dense chain + 18 GiB routed-expert tier, 1 GB RAM cache)
SNAP=<model-dir> COLI_VULKAN=1 COLI_VK_CHAIN=1 COLI_VK_TIER_DECODE=1 \
  COLI_VK_TIER_WARM=0 COLI_VK_TIER_GB=18 RAM_GB=1 CTX=8192 NGEN=32 COLI_TEMP=0 USAGE_SAVE=0 \
  /usr/bin/time -l ./c/hy4_flash --prompt "$PROMPT" --ctx 8192 --max-tokens 32 --temp 0

# Standard speedtest (Metal optimal 64 GB setup)
COLI_VULKAN=1 COLI_VK_CHAIN=1 COLI_VK_TIER_DECODE=1 COLI_VK_TIER_WARM=0 \
  COLI_VK_TIER_GB=18 RAM_GB=1 CTX=8192 USAGE_SAVE=0 \
  python3 c/coli speedtest --model <model-dir> --port 18089 --ctx 8192 --no-tune-profile
```

## Alternating CPU vs Metal A/B (3+3 pairs, warm OS page cache)

Measured in one session after 1 Metal warmup run (`4.01 tok/s`, excluded from medians) with identical ~19–20 GiB unified-memory expert budgets (`CPU`: `RAM_GB=20` = 4,357 experts; `Metal`: `COLI_VK_TIER_GB=18` = 4,400 experts on the Metal tier + `RAM_GB=1` = 217 RAM experts, plus 8.50 GB trunk/KV on device). System swap remained flat at `2,989.31 MiB` before, during, and after all 7 runs (**0.00 MB added swap**).

| arm | runs | prefill (median) | decode (median) | decode samples | wall (median) | peak footprint | greedy parity |
|---|---:|---:|---:|---|---:|---:|---|
| CPU (`COLI_VULKAN=0`, `RAM_GB=20`) | 3 | 2.5 tok/s (7.86 s) | 3.49 tok/s | 3.10, 3.49, 3.50 | 18.72 s | 27.93 GB | reference (`ce70c44dea0e`) |
| **Metal (`COLI_VK_TIER_GB=18`, `RAM_GB=1`)** | 3 | **3.0 tok/s (6.69 s)** | **4.81 tok/s** | **4.81, 4.72, 4.81** | **15.04 s** | **23.34 GB** | **32/32 byte-exact (3/3)** |
| delta (Metal vs CPU) | — | **+17.5% faster** | **+37.8% (1.38x)** | wins **3/3 pairs** | **-19.7%** | **-4.59 GB** | 100% match |

All 14 CLI runs across both sessions (1 warmup + 6 alternating A/B runs + 7 configuration-sweep runs below) produced byte-identical greedy output (`stdout` SHA-256 `ce70c44dea0e7cacda4dda60b851fa06609a6108a6b9e6e4744ae78ec1d20652`).

## `coli speedtest` (Metal, `COLI_VK_TIER_GB=18`, `RAM_GB=1`, `--ctx 8192`)

Loaded in **2 s**, lowest free RAM **12.1 GB**, **0 added swap** (`vm.swapusage` decreased from `5,842.00 MiB` to `4,835.81 MiB`). Short-prompt wall timings: `28.0 s`, `29.3 s`, `27.9 s`.

| test | runs | prompt | written | first token | read | write |
|---|---:|---:|---:|---:|---:|---:|
| short prompt | 3 | 72 tok | 128 tok | 10.03 s | – | **4.54 tok/s** |
| 4,050-token prompt | 2 | 4,050 tok | 64 tok | 207.1 s | **20 tok/s** | **4.19 tok/s** |

Medians of the runs (`read = prompt tokens / time to first token`). Note: on this 2-part linked GGUF, `coli speedtest` reports the part-1 file size (`GGUF 105.0 GB`) and the `config.json` label `Bf16`; the actual linked model on disk is `Q4_K_M` totaling **168.35 GB (156.79 GiB)**.

## Configuration and memory-tier sweep (session 1, single runs)

Same 20-token prompt (`p_moe`, 32 generated tokens, greedy, all 7 runs byte-identical to CPU `ce70c44dea0e`). Negative results are kept in full because unified-memory sizing is the primary performance lever for a 156.8 GiB model on 64 GB RAM:

| run | key settings | resident experts | prefill | decode | wall | peak footprint | note |
|---|---|---|---:|---:|---:|---:|---|
| `run_cpu` | `COLI_VULKAN=0 RAM_GB=32` (cold) | 6,972 RAM | 2.1 tok/s (9.58 s) | 2.43 tok/s | 25.39 s | 38.63 GB | cold page-cache baseline |
| `metal_b1_default` | `COLI_VULKAN=1 RAM_GB=32`, tier unset | 6,972 RAM + **2 Metal** | 2.1 tok/s (9.62 s) | 2.97 tok/s | 23.19 s | 47.62 GB | auto tier collapses to `0.0 KiB` -> `16.3 MiB`, no streaming slots |
| `m1_tier20_dec1_nowarm` | `TIER_GB=20 RAM_GB=1 WARM=0 CHAIN=1 DEC=1` | **4,896 Metal** + 217 RAM | 2.5 tok/s (7.87 s) | **4.94 tok/s** | **15.92 s** | **23.12 GB** | peak single-run decode on 64 GB |
| `m3_tier20_nochain` | `TIER_GB=20 RAM_GB=1 WARM=0 CHAIN=0 DEC=1` | **4,896 Metal** + 217 RAM | 2.6 tok/s (7.56 s) | 4.53 tok/s | 16.22 s | 14.30 GB | trunk on CPU (7.04 GB); Metal chain adds +9.1% decode |
| `m2_ram26_dec0_tier2` | `RAM_GB=26 TIER_GB=2 WARM=0 DEC=0` | 5,665 RAM + 432 Metal | 2.0 tok/s (9.87 s) | 3.34 tok/s | 22.23 s | 43.80 GB | disabling tier decode loses 32% vs `m1` |
| `metal_b2_tier32_dec1` | `TIER_GB=32 RAM_GB=2` (warm start 11.7 s) | 7,872 Metal + 435 RAM | 0.8 tok/s (25.31 s) | **1.61 tok/s** | 59.85 s | 53.80 GB | negative: oversubscribes 64 GB unified RAM |
| `metal_b3_ram32_dec0` | `RAM_GB=32 TIER_GB=2 DEC=0` (warm start) | 6,972 RAM + 432 Metal | 0.7 tok/s (28.83 s) | **0.48 tok/s** | 98.73 s | 49.53 GB | negative: severe unified-memory pressure / thrashing |

## Multi-turn `coli serve` at `COLI_VK_TIER_GB=24` and profiler breakdown

Raising the Metal tier from `18–20 GiB` to `24 GiB` in a persistent `coli serve --ctx 8192` session (`RAM_GB=1`, `COLI_VK_TIER_WARM=0`, ready in `1.50 s`, `temperature=0.0`) fits initially on turn 1 (`4.32 tok/s`) but crosses into system swap as the tier fills (`+1.85 GB` swap growth across 4 turns, pulling steady-state decode down to `3.59–3.78 tok/s`):

| turn | prompt rows | generated | TTFT | total | decode | swap used (system) |
|---|---:|---:|---:|---:|---:|---:|
| `turn1_cold_128` | 43 | 128 tok | 11.46 s | 40.83 s | 4.32 tok/s | 4,007.69 MiB |
| `turn2_warm_128` | 41 | 128 tok | 9.32 s | 44.66 s | 3.59 tok/s | 4,860.94 MiB |
| `turn3_ctx1k_64` | 887 | 64 tok | 41.71 s | 58.40 s | 3.78 tok/s | 5,113.00 MiB |
| `turn4_ctx4k_64` | 3,434 | 64 tok | 179.10 s | 196.12 s | 3.70 tok/s | 5,858.00 MiB |

Cumulative `[VK] hy4 chain` profiler across all 391 steps (`334,427 ms` accounted):
- **Device frames wait (dense chain + resident Metal experts):** `128,535 ms` (**38.4%**)
- **Host experts total:** `205,892 ms` (**61.6%**):
  - CPU cold experts: `76,309 ms` (22.8%)
  - RAM cache misses (SSD reads): `52,160 ms` (15.6%)
  - Tier issue overhead: `39,556 ms` (11.8%)
  - Waiting for tier: `34,030 ms` (10.2%)
  - Notes and sums: `3,632 ms` (1.1%)

## Bottleneck and engineering observations

1. **SSD streaming dominates 220B on 64 GB RAM:** `Hy4.1-flash` has 20,992 routed experts (~89.5 GiB) plus ~59 GiB of streamed Engram tables. On a 64 GB machine, a swap-free Metal tier (`18–20 GiB`) holds only **21–23%** of the routed experts (4,400–4,896 of 20,992); every token therefore streams cold experts and Engram rows over the 7.05 GB/s SSD (~208 ms/tok decode at 4.81 tok/s, vs ~71 ms/tok for the GPU dense chain alone).
2. **Auto-budget collapse when `RAM_GB` is large or default on unified memory:** in `c/hy4_flash.c`, `ecache_init` sizes the CPU RAM expert cache first (`RAM_GB`, or ~85% of available RAM by default), leaving `hy4_xt_start` ("shared RAM: a quarter of what the expert cache leaves") minus `dense_b` (8.25–8.50 GB) with **`0.0 KiB`**. The tier falls back to `16.3 MiB` (2 resident experts) and prints `no device memory for the streaming slots, cold experts stay on the CPU` (`2.97 tok/s`). Setting `RAM_GB=1 COLI_VK_TIER_GB=18 COLI_VK_TIER_WARM=0` bypasses the collapse and delivers **4.54–4.94 tok/s** with zero added swap and **23.1–23.4 GB** peak footprint.
3. **Sweet spot on 64 GB unified memory:** `COLI_VK_TIER_GB=18..20` with `RAM_GB=1` and `COLI_VK_TIER_WARM=0` avoids swap completely; `24 GiB` triggers swap in multi-turn `coli serve` (`3.59–3.78 tok/s`); `32 GiB` with warm start (`11.7 s` pre-fill of 7,872 experts) hits heavy memory pressure (`1.61 tok/s`, `53.8 GB` peak footprint).

## Evidence

- Raw measurements and verbatim logs: [`hy4-flash-m5pro-metal-2026-12-29-raw.txt`](hy4-flash-m5pro-metal-2026-12-29-raw.txt)
- Validated A/B manifest: [`hy4-flash-m5pro-metal-2026-12-29.json`](hy4-flash-m5pro-metal-2026-12-29.json)
