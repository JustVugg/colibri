# Metal expert scheduling on an M4 Pro

This compares upstream `dev` at `48a0e90a75bc65dd3d2b9458f6f5f7dac8ce9b4f`
with `88d38117943df01c46486aef5f5f2447bea8cc7c`. Both executables use
the same model files and runtime settings. Each manifest varies only the
engine revision. This measures the combined change with the listed cache
sizes. It does not isolate the contribution of any one switch.

## Results

The decode columns give median generated tokens per second after the first
token of each answer. First-token time is the sum for both prompts in
seconds. Total time includes both prompts and both answers, excluding
process startup. Each column is a separate median over three runs.

| Checkpoint and cache | dev | Trial | Change | First tokens, dev → trial | Total, dev → trial |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen4, dedicated, partial](manifest-qwen.json) | 11.01 | 14.14 | +28.4% | 8.47 → 8.72 | 15.74 → 14.29 |
| [Qwen4, dedicated, full](manifest-qwenfull.json) | 21.65 | 21.63 | -0.1% | 7.76 → 7.73 | 11.46 → 11.43 |
| [Qwen4, shared, partial](manifest-qchain.json) | 8.48 | 10.57 | +24.6% | 9.76 → 9.87 | 19.19 → 17.45 |
| [Inkling-2-Mini, shared, partial](manifest-ink.json) | 7.59 | 8.79 | +15.9% | 11.81 → 10.98 | 22.21 → 20.09 |
| [Inkling-2-Mini, shared, full](manifest-inkfull.json) | 12.68 | 16.64 | +31.2% | 9.00 → 9.01 | 15.31 → 13.83 |

## Interpreting the measurements

* **Dedicated Qwen4, partial** uses 80 slots per layer. Median decode cache
  misses fell from 4,408 to 4,322. The trial submitted 2,096 batches before
  reading the missing experts. It used 5,456 command buffers and 3,360
  flushes. The baseline used 3,360 of each. The CPU still reads the router
  logits. The scheduling change lets more of the GPU work overlap reads.
  There were 1,000 hits on borrowed slots. Those hits include experts that
  could otherwise have occupied permanent slots, so they cannot be counted
  as 1,000 avoided reads.
* **Dedicated Qwen4, full** uses 256 slots per layer. Upstream already
  routes on the GPU. Both builds did so for all 3,200 decode-layer steps,
  with 160 flushes and no demand misses in the decode cache counters. The
  first fill of a layer still reads weights. Both runs include that cost.
* **Shared Qwen4, partial** uses a 4 GiB tier and 32 host slots per layer.
  Its expert budget and kernels differ from dedicated Qwen4. Compare
  revisions within each row. The trial deferred 2,714 joins and used 825
  hits on borrowed slots.
* **Inkling-2-Mini, partial** uses a 3 GiB tier holding 560 of 3,072 experts,
  plus 24 host slots per layer. Median tier load counts fell from 11,288
  to 10,981 across both requests. The trial deferred 3,304 joins, which
  let the next readback cover the pending work. The baseline has no
  comparable wait counter.
* **Inkling-2-Mini, full** uses a 17 GiB tier and eight host slots per
  layer. The trial ran the experts inside the Metal frame on all 3,840
  decode-layer steps. The upstream tier also held all the weights but
  returned to the host for routing.
## Method

* On AC power throughout the benchmark. Apple M4 Pro with 10 performance and 4 efficiency cores, 48 GiB unified
  memory, internal 500 GB Apple SSD AP0512Z on APFS, macOS 26.5.1 (25F80),
  Apple clang 17.0.0 and system Metal.
* The [prompts](prompts.json) ask for a technical memo and a Python LRU cache.
  The runner uses the repository's chat templates with thinking off. It
  disables prefix reuse and Qwen drafts, sets a 2,048-token context and uses
  ten OpenMP threads. Each request asks for 41 greedy tokens.
* Each executable runs once to warm up. Three measured pairs follow in
  dev/trial, trial/dev, dev/trial order. Each process starts with a new
  expert cache and answers both prompts in order. The OS file cache is left
  alone. The dedicated Qwen run enables `Q38_DIRECT=1`. A cache miss is a logical load and need not reach the SSD.
* The runner checks macOS memory pressure and available memory before
  launching **each** process, including warm-ups. The working-set estimates
  below are specific to these checkpoints and cache settings. The check
  reserves another 8 GiB beyond the estimate.
* The correctness check compares token IDs and emitted bytes from both
  builds, including warm-ups, to the dev warm-up. The runner checks Metal
  diagnostics. Matching these two continuations does not establish general
  equivalence across prompts, quants or model sizes.
* Each evidence file stores the shared output once and the per-process
  measurements for its three runs. `pieces` contains hex-encoded bytes per
  token. `output_sha256` hashes the compact JSON encoding of `outputs`
  (Python `json.dumps(outputs, separators=(',', ':'))`). The manifest's
  prompt hash covers the runner's `rendered.json`. Absent counters were
  unreported or inactive. The dedicated Qwen load counter covers decode.
  The shared tier counter covers both prompt and decode. Rates are the total number of tokens after the
  first token of each request divided by the total decode seconds.
* With three pairs these measurements are descriptive. Changes below 2%
  in either direction are labeled no-change for the manifests.

## Checkpoints

Use the following GGUFs from the specified revisions. Keep the two Qwen
parts together. Only the first part is passed to the importer.

| File | SHA-256 |
| --- | --- |
| [Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf) | `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433` |
| [Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| [Inkling-2-Mini-UD-Q4_K_XL.gguf](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-Q4_K_XL.gguf) | `e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3` |

## Reproduction

Run from the repository root on the trial revision, with the GGUF files
in `$MODELS`. Use an empty directory for `$RESULTS` and a new worktree
path for `$REF`. Copy `prompts.json` from this report if using the engine
commit directly. The manifests contain the complete build and benchmark
commands for each row.

```sh
git worktree add --detach "$REF" 48a0e90a75bc65dd3d2b9458f6f5f7dac8ce9b4f
python3 c/tools/gguf_import.py "$MODELS/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" "$MODELS/qwen38.colibri" --mode link
python3 c/tools/gguf_import.py "$MODELS/Inkling-2-Mini-UD-Q4_K_XL.gguf" "$MODELS/inkling.colibri" --mode link
python3 c/experiment_manifest.py docs/experiments/metal-streamed-2026-12-29/manifest-*.json
```
