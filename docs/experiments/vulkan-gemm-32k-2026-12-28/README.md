# The block-format experts' GEMM in 32 KiB of shared memory (RX 7600, 2026-12-28)

`COLI_VK_TIER_GEMM_BDS` at its default against `0`, on two models. Three alternated rounds, a new server for each run.

- `inkling.json`, `qwen4.json`: the manifests (`python3 c/experiment_manifest.py <file>`), on the longest prompt.
- `inkling-raw.jsonl`, `qwen4-raw.jsonl`: every request of every round, the short and the 3,000-character prompts too.
  `gemm` is `off` for `COLI_VK_TIER_GEMM_BDS=0`; `decode_tok_s` leaves the first token out.
- `prompt.md`: the longest prompt, an earlier copy of the `coli tui` guide.

The runs were made on this change over `dev` a90e4ee1, before it was rebased; the commit in the manifests is the
rebased one. Between the two, `dev` changed nothing in the Vulkan sources or shaders.
