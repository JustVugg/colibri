### M4 replication: standard Metal, balanced polled wait and 200 ms keep-alive

Thanks [@MichelePiperno](https://github.com/JustVugg/colibri/discussions/208#discussioncomment-20477427) for the patch and the independent M4 measurements. The calibration launcher now offers `--priority balanced` (3,000 µs polling window, 25 µs step, keep-alive off). Speed and energy select the best measured median for this Mac and model. All three priorities reuse the same cached trials.

Apple M4 Mac mini (4P + 6E, 10 GPU cores, 16 GB), native macOS 27.3 (26C62). Unsloth Qwen4-35B-A3B UD-Q4_K_M split GGUF. Fresh greedy processes, cap 22, four OpenMP threads, MTP off, f32 KV, 160 output tokens. Six rounds in all six permutations, no discarded run. Decode speed uses 159 intervals between first and last output. Energy is system CPU + GPU from powermetrics at 500 ms over that window. Background activity is included. macOS locked the desktop during the series. These are whole-system CPU + GPU readings; absolute energy may vary with desktop activity.

| Mode | This M4 tok/s | J/token | Michele tok/s | J/token |
|---|---:|---:|---:|---:|
| standard | 5.292 | 0.155 | 4.363 | 0.148 |
| balanced | 6.181 | 0.294 | 4.890 | 0.275 |
| keepalive | 7.871 | 0.637 | 6.063 | 0.652 |

All 18 outputs match (SHA-256 `66d80a67285d37ae83066a349d4bfe3c8d735afd5557b5b9594603a523de96fb`). Minimum power coverage 100.0%. Relative to standard Metal, balanced changed median decode speed by +16.8% and energy per token by +90.1%.

Engine build: `make -C c qwen38 METAL=1 OMPDIR=<libomp-prefix>`. Invocation for each trial:

```sh
env COLI_METAL=1 OMP_NUM_THREADS=4 Q38_MTP=0 Q38_KV=f32 \
    Q38_METAL_KEEPALIVE_MS="$keep" Q38_METAL_POLL_US="$poll" Q38_METAL_POLL_STEP_US=25 \
    SNAP="$MODEL" TOK="$MODEL/tokenizer.json" N_NEW=160 TEMP=0 COLI_TEMP=0 SEED=1 \
    ./c/qwen38 22 8 prompt.txt
```

The three (keep, poll) pairs are (0, 0), (0, 3000), (200, 0). The prompt is the calibration launcher’s built-in water-cycle prompt.

<details><summary>All measurements in execution order</summary>

| Run | Mode | tok/s | J/token |
|---:|---|---:|---:|
| 1 | standard | 4.863 | 0.521 |
| 2 | balanced | 5.961 | 0.760 |
| 3 | keepalive | 6.851 | 1.131 |
| 4 | standard | 5.235 | 0.719 |
| 5 | keepalive | 7.293 | 1.071 |
| 6 | balanced | 5.989 | 0.489 |
| 7 | balanced | 6.245 | 0.312 |
| 8 | standard | 5.339 | 0.141 |
| 9 | keepalive | 7.889 | 0.634 |
| 10 | balanced | 6.354 | 0.240 |
| 11 | keepalive | 7.873 | 0.640 |
| 12 | standard | 5.354 | 0.168 |
| 13 | keepalive | 7.869 | 0.624 |
| 14 | standard | 5.284 | 0.118 |
| 15 | balanced | 6.233 | 0.277 |
| 16 | keepalive | 7.880 | 0.620 |
| 17 | balanced | 6.130 | 0.245 |
| 18 | standard | 5.300 | 0.141 |

</details>
