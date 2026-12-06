# Qwen4Moe fused GGUF oracle

This fixture checks the fused loader from KairaCode's PR #3240 against
Transformers' official `Qwen4MoeForCausalLM` and `Qwen4MoeTextConfig`.
It shares the existing tiny geometry/seed helper, but executes the released
Qwen4Moe classes. It does not use Qwen4Exp model outputs as its reference.

The fixture generator pins llama.cpp to `4066b9d406ec1dd4f82809cd735f515adca607ce`. Its converter
class is named `Qwen4ExpTextModel` and registers Qwen4Moe architectures too.
The generator uses that converter's tensor transformations and fusion; its
only override supplies a synthetic numeric-ID vocabulary and omits MTP.
Keep the upstream checkout's MIT license and contributor notices with it.

```sh
uv venv .venv-qwen4
uv pip install --python .venv-qwen4/bin/python -r c/tools/requirements-qwen4-moe-tiny.txt
git clone https://github.com/ggml-org/llama.cpp /tmp/llama-qwen4
git -C /tmp/llama-qwen4 checkout 4066b9d406ec1dd4f82809cd735f515adca607ce
.venv-qwen4/bin/python c/tools/make_qwen4_moe_tiny.py \
  --out c/qwen4_moe_tiny --llama-cpp /tmp/llama-qwen4
make -C c qwen4-moe-oracle-check PYTHON=../.venv-qwen4/bin/python QWEN4_FIXTURE=qwen4_moe_tiny
```

The generator writes weights, config, fused F32 GGUF, full prefill layer/mix
outputs, logits, greedy continuation and SHA-256 provenance. Generated files
stay outside commits. PyTorch and converter dependencies belong only to this
explicit generation path; `make check` remains dependency-free.

The runner compares all four layer outputs, next-layer attention mixes and
logits for both safetensors and GGUF with the official float32 reference
(`atol=1e-7`, `rtol=1e-6`). It also runs the engine's greedy/numeric gate.
It rotates one row in each of `hc_attn_down_inject`, `hc_ffn_down_inject`,
`attn_qkv_gate` and `ssm_beta_alpha`, separately; each corrupted GGUF must fail
the layer/logit comparison. The dependency-free `test_qwen4_fused_rows` checks
eight slice offsets using distinct values in F32 and native/expanded BF16.

The fixture uses BF16-stored weights widened to float32 for the reference.
It checks CPU semantics, not CUDA/Metal kernels, vision, production-checkpoint
quality, or speculative acceptance. `local_reference.py` in the supplied
qwen4-hybrid-mlx project was a source cross-check for hyper-connection mixing
and on-demand PLE reads; it did not generate this oracle's expected values.

Implemented with OpenAI Codex. The tested fused loader belongs to KairaCode's
PR #3240; this patch adds validation and does not duplicate that implementation.
