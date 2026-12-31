# NemoChonk-Nano-95B-A7B on Apple M5 Pro 64 GB (Metal vs CPU)

Bare-metal characterization of `nemochonk` (`libnemochonk_metal.dylib`, `colibri 2.5.0`, commit `db94e336`) running Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, 54.1 GB MXFP4/int4 container from `tools/convert_nemochonk_int4.py`) on an Apple Mac mini with M5 Pro and 64 GB unified memory.

## Hardware and setup

- **Machine:** Apple Mac mini (`Mac17,16`), Apple M5 Pro — 18 CPU cores (6 Super + 12 Performance), 20-core Apple GPU (Metal 4: 51.84 GiB recommended working set, 38.88 GiB maxBufferLength), 64 GB unified memory.
- **Storage:** internal Apple SSD (`iobench` 19 MB x 64, 8 threads: 6.96 GB/s `F_NOCACHE` cold, 7.52 GB/s buffered).
- **OS / build:** macOS 27.3 (Build 26C62, Darwin 27.3.0 arm64), Apple clang 21.0.0, `make -C c nemochonk NC_GPU_DLL=1 && make -C c libnemochonk_metal.dylib` (`make -C c nemochonk-metal-test` passed 17/17).
- **Memory state:** 2.5 GB local embedding service resident in background; all large LLMs unloaded before the runs (35 GB unused before warmup; lowest free RAM 24.6 GB during `coli speedtest --full`).

### Commands

```sh
# Build
make -C c nemochonk NC_GPU_DLL=1 && make -C c libnemochonk_metal.dylib
make -C c nemochonk-metal-test

# Disk baseline (19 MB x 64, 8 threads: cold F_NOCACHE and buffered)
./c/iobench <container>/model-00001-of-00011.safetensors 19 64 8 1
./c/iobench <container>/model-00001-of-00011.safetensors 19 64 8 0

# Alternating greedy A/B (1 Metal warmup, then 3 alternating CPU / Metal pairs)
NC_INST=1 NC_NO_USAGE_SAVE=1 /usr/bin/time -l ./c/nemochonk --model <container> --prompt-file p200.txt -n 128 --ctx 8192
NC_INST=1 NC_NO_USAGE_SAVE=1 /usr/bin/time -l ./c/nemochonk --model <container> --prompt-file p200.txt -n 128 --ctx 8192 --cuda

# Full speedtest (Metal)
python3 c/coli speedtest --model <container> --ctx 36864 --full

# Prefix store comparison (Metal)
COLI_PREFIX_STORE=<0|1> python3 c/coli serve --model <container> --ctx 8192
```

## CPU vs Metal A/B (alternating, greedy)

One Metal warmup run (32 tokens) filled the OS page cache, followed by three alternating pairs (CPU, Metal) of 128-token greedy generation (`NC_INST=1 NC_NO_USAGE_SAVE=1 --ctx 8192`) on a 136-token technical prose prompt (`p200`), plus a paired 107-token coding prompt (`pcode`).

| prompt | backend | runs | prefill (median) | decode (median) | max RSS | peak footprint | reply parity |
|---|---|---:|---:|---:|---:|---:|---|
| `p200` (136 tok) | CPU (18 cores) | 3 | 5.01 tok/s (27.15 s) | 5.03 tok/s | 29.41 GB | 0.81 GB | reference (`c2999241c854`) |
| `p200` (136 tok) | **Metal (`NCM_EXVIEW=1`)** | 3 | **116.24 tok/s (1.17 s)** | **41.06 tok/s** | 0.97 GB | 0.90 GB | **127/127 exact** (max logit diff 0.001) |
| `pcode` (107 tok) | CPU (18 cores) | 1 | 4.58 tok/s (23.38 s) | 4.94 tok/s | 29.43 GB | 0.81 GB | reference (`1fc0c76cad18`) |
| `pcode` (107 tok) | **Metal (`NCM_EXVIEW=1`)** | 1 | **110.31 tok/s (0.97 s)** | **41.42 tok/s** | 0.94 GB | 0.88 GB | **127/127 exact** (max logit diff 0.001) |

- **Speedup:** Metal is **8.16x faster** on decode (41.06 vs 5.03 tok/s; samples: Metal 41.06, 40.99, 41.28 vs CPU 4.85, 5.03, 5.05) and **23.2x faster** on prefill (116.24 vs 5.01 tok/s).
- **Correctness:** across all 127 logged decode steps on both `p200` and `pcode`, Metal and CPU match token-for-token with byte-identical output text, `0.000` step-0 logit delta, and max printed top-1 logit delta `0.001`. Metal run 1 vs run 2 agrees to `0.000` on every step.
- **Page cache residency:** once warm, Metal steady-state runs caused only 8–74 pageins, 0 pageouts, and 0 swapouts, with `0.00 s` spent loading experts and 0.90 GB private footprint (because dense and routed weights stay zero-copy mmap views over the OS page cache).

## Metal environment levers (`p200`, 3 runs each)

| config | decode (median) | prefill (median) | max RSS | peak footprint | expert load time | vs default |
|---|---:|---:|---:|---:|---:|---|
| default (`NCM_EXVIEW=1`, `NCM_WIDE=1`) | 41.06 tok/s | 116.24 tok/s | 0.97 GB | 0.90 GB | 0.00 s | baseline |
| `NCM_WIDE=0` | 41.32 tok/s | 116.24 tok/s | 0.97 GB | 0.90 GB | 0.00 s | +0.6% |
| `NC_ADVISE=1` | 41.06 tok/s | 116.24 tok/s | 0.97 GB | 0.90 GB | 0.00 s | 0.0% |
| `COLI_NO_OMP_TUNE=1` | 41.12 tok/s | 117.24 tok/s | 0.97 GB | 0.90 GB | 0.00 s | +0.1% |
| **`NCM_EXVIEW=0`** | **8.89 tok/s** | **3.51 tok/s** | **31.76 GB** | **42.57 GB** | **40.21 s** | **-78.3% (4.6x slower)** |

Every lever produced the exact same 127/127 tokens (`c2999241c854`, max logit diff 0.001 vs CPU).

- **`NCM_EXVIEW=1` (zero-copy mmap expert views) is the decisive architectural win on unified memory.** Disabling it (`NCM_EXVIEW=0`) forces the CPU to copy experts into an explicit 42.6 GB buffer pool (`40.1–40.3 s` loading experts), drives 1.61M–1.73M pageins and +173,769 compressed pages on run 1, and collapses prefill by 33x and decode by 4.6x.
- **`NC_ADVISE=1`** is neutral when the 54.1 GB container fits in unified RAM / page cache, matching `docs/nemochonk.md`.
- **`NCM_WIDE=0`** and **`COLI_NO_OMP_TUNE=1`** are within run-to-run noise (+0.6% / +0.1%).

## Context scaling and `NCM_CHUNK` sweep (Metal)

| prompt | `--ctx` | `NCM_CHUNK` | runs | prefill (median) | decode (median) | peak footprint | swapouts |
|---|---:|---:|---:|---:|---:|---:|---:|
| `p200` (136 tok) | 8,192 | 512 (default) | 3 | 116.24 tok/s (1.17 s) | 41.06 tok/s | 0.90 GB | 0 |
| `p4k` (3,413 tok) | 8,192 | 2048 | 3 | 112.45 tok/s (30.35 s)* | 33.87 tok/s* | 2.22 GB | 0 |
| `p4k` (3,413 tok) | 8,192 | 1024 | 3 | 119.17 tok/s (28.64 s) | 33.88 tok/s | 1.51 GB | 0 |
| `p4k` (3,413 tok) | 8,192 | **512 (default)** | 3 | **119.80 tok/s (28.49 s)** | **33.95 tok/s** | **1.16 GB** | 0 |
| `p16k` (13,568 tok) | 20,480 | 512 (default) | 2 | 105.53 tok/s (128.56 s) | 33.14 tok/s | 2.57 GB | 0 |
| `p32k` (27,111 tok) | 36,864 | 512 (default) | 2 | 101.13 tok/s (268.09 s) | 32.63 tok/s | 3.05 GB | 0 |

\*`scale_4k_chunk2048_r1` ran immediately after `NCM_EXVIEW=0` had evicted part of the page cache (94.02 tok/s prefill, 28.90 tok/s decode, 1.56M pageins); warm runs r2/r3 reached 112.45–113.73 tok/s prefill and 33.87–33.98 tok/s decode. Even warm, `NCM_CHUNK=512` beats `2048` by +5.9% on prefill while cutting footprint almost in half (1.16 vs 2.22 GB). All 9 `p4k` runs across chunk sizes produced byte-identical replies (`bcfb883f0e11`).

## `coli speedtest --full` (Metal, `--ctx 36864`)

Measured via `coli speedtest --model <container> --ctx 36864 --full` (thinking off, loaded in 1 s, lowest free RAM 24.6 GB):

| test | runs | prompt | written | first token | read | write |
|---|---:|---:|---:|---:|---:|---:|
| short prompt | 3 | 63 tok | 128 tok | 0.61 s | – | 40.7 tok/s |
| 4,008-token prompt | 2 | 4,008 tok | 64 tok | 36.14 s | 111 tok/s | 33.7 tok/s |
| 15,799-token prompt | 1 | 15,799 tok | 64 tok | 150.53 s | 105 tok/s | 32.4 tok/s |
| 31,553-token prompt | 1 | 31,553 tok | 64 tok | 316.47 s | 100 tok/s | 26.9 tok/s |

## Prefix store (`COLI_PREFIX_STORE=0` vs `1`, Metal)

Five requests sent in turn to a single `coli serve --ctx 8192` process (`temperature=0`, `max_tokens=32`, `reasoning_effort="low"`), alternating two ~3,530-token system prompts (`sys1`, `sys2`) so the single KV slot changes hands between requests. (With `max_tokens=32`, output tokens stayed inside the reasoning trace; TTFT measures time from HTTP request to first streamed token.)

| request | prompt tok | read (off) | read (on) | TTFT (off) | TTFT (on) | speedup |
|---|---:|---:|---:|---:|---:|---:|
| `req1_sys1_first` | 3,534 | 3,534 | 3,534 | 31.31 s | 31.16 s | 1.0x |
| `req2_sys1_new_q` | 3,533 | 3,533 | **9** | 31.43 s | **0.32 s** | **98.8x** |
| `req3_sys2_first` | 3,530 | 3,530 | 3,530 | 31.12 s | 31.16 s | 1.0x |
| `req4_sys1_turn2` | 3,554 | 3,554 | **30** | 31.30 s | **0.37 s** | **85.8x** |
| `req5_sys2_new_q` | 3,530 | 3,530 | **10** | 31.18 s | **0.19 s** | **163.2x** |

Engine `[PREFIX]` summary: 5 lookups, 3 served from store (10,568 prompt tokens skipped), **198.2 MiB** in 26 blocks (256 tokens/block) and 2 checkpoints, 0 evicted.

## Per-kernel GPU profile and optimization observations

Profiled with `NCM_PROF=1 NCM_CHUNK=0` on `p200` (`-n 64`, 136 prompt tokens + 63 decode steps = 199 single-token forwards, 64 `lm_head` dispatches; total GPU kernel time `3.109 s`, 64/64 tokens identical to CPU):

| kernel | GPU time | share | dispatches | avg / dispatch |
|---|---:|---:|---:|---:|
| `mvm` (batched dense matvec) | 1.180 s | 38.0% | 13,532 | 87.2 us |
| `ex2v` (routed MoE down-proj) | 0.523 s | 16.8% | 5,572 | 93.9 us |
| `mv4` (int4 dense matvec) | 0.508 s | 16.3% | 20,696 | 24.5 us |
| `ex1v` (routed MoE gate/up-proj) | 0.430 s | 13.8% | 5,572 | 77.2 us |
| `head` (`lm_head`, 262k vocab) | 0.176 s | 5.7% | 64 | 2,746.2 us |
| `gdpc` (GDP recurrent mixer) | 0.116 s | 3.7% | 6,368 | 18.2 us |
| `wrrd` / `aout` / `rms` / `score` / `ln` / `dkey` / `soft` / `rdrms` | 0.176 s | 5.7% | 29,451 | 6.0 us |

Two observations from profiling:

1. **Host/GPU command-buffer wait overhead (~24% on short decode):** on `ab_metal_p200` (128 tokens), `nemochonk cuda:` reports `4.06 s` waiting for the GPU vs `3.10–3.14 s` of GPU execution across `3,741` waits (~28 MoE router waits per token, ~0.25 ms host/driver synchronization per wait). Moving router top-k selection onto the GPU (or fusing adjacent command buffers) is the largest non-kernel headroom on Apple Silicon decode.
2. **`NCM_PROF=1` with chunked prefill (`NCM_CHUNK > 0`):** in `c/nemochonk_metal.m` (`p_moe`), `PCUT("pex1")` commits the command buffer and opens a fresh compute command encoder before `P_pex2`, which drops buffer bindings `4..15` (`eb`) and `16` (`cpr`) set before `P_pex1`. Passing `NCM_CHUNK=0` avoids the chunked prefill path when profiling decode.

## Evidence

- Raw measurements and verbatim logs: [`nemochonk-m5pro-metal-2026-12-28-raw.txt`](nemochonk-m5pro-metal-2026-12-28-raw.txt)
- Validated A/B manifest: [`nemochonk-m5pro-metal-2026-12-28.json`](nemochonk-m5pro-metal-2026-12-28.json)
