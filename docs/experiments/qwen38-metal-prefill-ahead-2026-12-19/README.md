# qwen38 on Metal: the prompt's expert reads with a small cache (2026-12-19)

Two changes to qwen38's Metal prompt path, measured on one machine, one manifest each:

- `manifest-pipe.json`: a prompt chunk's expert reads overlap the GPU also when the cache holds fewer than two groups, in groups of half the cache. Variable: `Q38_METAL_PIPE` (`0`: every read of a chunk first, as dev at this cache size).
- `manifest-ahead.json`: `Q38_METAL_AHEAD=1` reads the next layer's experts ahead on four reader threads during the prompt. Variable: `Q38_METAL_AHEAD` (off by default).

Commit `a906b6577f7882961e5bb4d2b2f17c2ebdc59db0`. Machine: Apple M4 (4 performance and 6 efficiency cores, 10-core GPU; Mac16,10); the engine's team OMP_NUM_THREADS=4; 16 GiB unified memory, shared by the CPU and the GPU; the internal SSD (245.1 GB, Apple Fabric), APFS; the GGUF read in place from it through the file cache, emptied with sudo purge before every run; macOS 27.2.1 (26B131), Darwin 27.2.0; Apple clang version 21.0.0 (clang-2100.5.3.3); libomp 22.1.8; Metal (qwen38 built with METAL=1, COLI_METAL=1).
Model: Qwen4-35B-A3B UD-Q4_K_M GGUF (Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf and its second part), read in place (tools/gguf_import.py --mode link), with its vision tower mmproj-F16.gguf; routed experts GGUF IQ4_XS/IQ4_XS/Q5_K (layer 0), 1.75 MiB per expert.

## Commands

Build:

    cd c && make -j4 -B qwen38 METAL=1

Each run is a new process after `sudo purge`, with a new expert history file:

    cd c && env SNAP=<model> N_NEW=33 COLI_TEMP=0 SEED=1 COLI_TIMERS=1 COLI_METAL=1 Q38_MTP=0 Q38_KV=f32 OMP_NUM_THREADS=4 COLI_USAGE=<a new file a run> [ARM] ./qwen38 40 8 prompt-2714-tokens.txt

ARM: `Q38_METAL_PIPE=0` (a), nothing (b, the default), `Q38_METAL_AHEAD=1` (c). One warm-up run of b, not counted, then three rounds: a b c, b c a, c a b. prompt tok/s = prompt tokens / TTFT; decode tok/s = 32 / (S - TTFT), S the seconds of the `Speed` line (33 tokens); request s = S.

Correctness, one run per arm (`logits.txt`, also on dev ee60884ecadb; `text-300.txt`):

    cd c && env SNAP=<model> N_NEW=1 DUMP=<file> COLI_TEMP=0 SEED=1 COLI_TIMERS=1 COLI_METAL=1 Q38_MTP=0 Q38_KV=f32 OMP_NUM_THREADS=4 COLI_USAGE=<a new file a run> [ARM] ./qwen38 40 8 prompt-2714-tokens.txt
    cd c && env SNAP=<model> N_NEW=300 COLI_LOOKUP_DRAFTS=4 COLI_TEMP=0 SEED=1 COLI_TIMERS=1 COLI_METAL=1 Q38_MTP=0 Q38_KV=f32 OMP_NUM_THREADS=4 COLI_USAGE=<a new file a run> [ARM] ./qwen38 40 8 prompt-2714-tokens.txt

`COLI_LOOKUP_DRAFTS=4` keeps every verify of the prompt lookup on the Metal decode chain. With the default of 5, a verify of six rows runs on the CPU, which rounds differently, and whether one happens depends on a timing gate: the text can change between two runs of the same build.

make check (Ran 3874 tests in 345.383s) and make -C c test-qwen38-metal METAL=1 pass on a906b6577f78.

Validate:

    python3 c/experiment_manifest.py docs/experiments/qwen38-metal-prefill-ahead-2026-12-19/manifest-pipe.json docs/experiments/qwen38-metal-prefill-ahead-2026-12-19/manifest-ahead.json

## Files

| file | sha256 |
|---|---|
| `prompt-pipe.txt` | `2624a42666ed1492e125a2d5fd4e42105435415d5c03a30d1e40b13af76db006` |
| `prompt-ahead.txt` | `e545a6f39ffe8f679ceeafda1d61a31b30600e1f2958e6327a427d5f88b5977b` |
| `logits.txt` | `6c89b112bfae22a071e7ff6ad4e71f93c87080a15bbc9b291233ef1283c4ed50` |
| `text-300.txt` | `b729446896af036563578e621c469738c7a3cb0b52771d5c72713233295c1aa6` |
| `prompt-2714-tokens.txt` | `3ec66d7ea9f669a1e52c21ababbc3e372b8044ada9b7d6a75bbd38cc7f47fa3d` |
| `manifest-pipe.json` | `cbd127e22751b4655d8e10fc0314fbbf9117b32e19b3f3540e0a754d39b66dca` |
| `manifest-ahead.json` | `e5d69ad51ad68204d283bd20def9134c655af9a9838cd707f7d5e1dc73ecc069` |
