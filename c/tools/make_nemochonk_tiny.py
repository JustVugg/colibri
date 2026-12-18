#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Parts of the reference below (the gated DeltaProduct recurrence, the lightning indexer, the
# wide residual streams, the latent MoE) are adapted from vLLM's Mistral 5 implementation
# (mistral/Mistral5-NemoChonk-Preview fork, vllm/models/mistral/mistral_large5),
# Copyright contributors to the vLLM project, Apache-2.0.
"""A tiny Mistral 5 Nano (GGUF arch "nemochonk") with random weights: the float32 Torch
reference that the tiny GGUF fixture is checked against.

The weights carry the GGUF's tensor names (blk.{i}.attn_q.weight, ...) and llama.cpp's
converter semantics (convert_hf_to_gguf's NemoChonkModel), in torch's [out, in] layout; the
math is llama.cpp's graph (src/models/nemochonk.cpp), since the fixture is cross-checked
against llama.cpp. The text model:

1. the token embedding, copied into n_stream (3) residual streams. Every block reads its
   input as a weighted sum of the streams (hc_*_read) and an RMSNorm, and writes its output
   back as streams <- mix @ streams + write[s] * update (hc_*_mix, hc_*_write). After the last
   block hc_head_read and output_norm read the streams once more, then the head;
2. a block is a mixer, gated DeltaProduct (GDP, "M") or sparse MQA ("*"), and at most one
   FFN: dense ("-"), latent MoE ("E") or none. The layer pattern spells them out;
3. GDP: q, k (num_householder per head) and v (num_householder per head) from the input,
   a causal depthwise conv of width 4 over them, SiLU, q and k L2-normed. Per token the state
   S [value, key] of every head decays once, exp(g) with g = softplus(alpha x + dt_b) * ssm_a,
   then takes num_householder delta-rule updates S <- S + beta_u (v_u - S k_u) k_u^T, then is
   read once: o = S q / sqrt(key dim). o times SiLU(gate x), RMSNorm per head times ssm_norm,
   then attn_output;
4. sparse MQA: n_head query heads over one key/value head, no RoPE (NoPE), softmax at
   head_dim^-0.5. The lightning indexer picks the keys: k_i = LayerNorm(indexer.attn_k x),
   q_i = indexer.attn_q_b LayerNorm(x), score(t, s) = sum_h relu(q_i[t, h] . k_i[s]) w[t, h]
   with w = indexer.proj x / sqrt(index_head_dim * index_heads), causal; each query attends
   to its index_topk highest-scoring keys only (all of them while there are no more);
5. FFNs use the tanh-clamped squared ReLU relu(16 tanh(x / 16))^2. The dense FFN is up, act,
   down. The latent MoE routes on a second read of the streams taken *before* the mixer wrote
   (hc_moe_read, ffn_pre_exp_norm): sigmoid scores, top-k on score + exp_probs_b, the chosen
   scores renormalised and times routed_scale; the experts run in the latent space
   (ffn_latent_down, up_exps, act, down_exps, weighted sum), ffn_routed_norm (RMSNorm), then
   ffn_latent_up. The shared expert runs on the ordinary FFN read (hc_ffn_read, ffn_norm);
   the block's FFN update is shared + routed.

Where vLLM (the release's reference) and llama.cpp differ, this follows llama.cpp:

- wide residual read: vLLM holds read_logit and takes sigmoid(read_logit) at run time;
  the GGUF's hc_*_read already holds sigmoid(read_logit); we use the stored weight as is.
- wide residual write: vLLM takes 2 * sigmoid(write_logit); hc_*_write holds that product.
- retention: vLLM scales each stream by 1 - max_forget * sigmoid(-retention_logit); the GGUF
  stores diag(that) as the 3x3 hc_*_mix and llama.cpp does mix @ streams; we do mix @ streams
  (random_weights makes it diagonal, as the converter does).
- decay: vLLM holds A_log and computes -exp(A_log) * softplus(...); ssm_a holds -exp(A_log)
  already; we multiply softplus(alpha x + dt_b) by ssm_a.
- k, v, beta order: vLLM lays the Householder updates out per head ([head, update, dim]);
  the converter reorders attn_k, attn_v and ssm_beta to [update, head, dim] (all heads of one
  update, then the next); we read them in that order.
- conv: vLLM has separate q_conv1d, k_conv1d, v_conv1d; the GGUF has one ssm_conv1d
  [q | k | v channels, kernel] with the k and v channels reordered as above; we run one conv.
- GDP state: llama.cpp pads the value dim to the key dim (a square state) and scales the
  readout by 1/sqrt(padded value dim) = 1/sqrt(key dim); vLLM scales by key_dim^-0.5 on an
  unpadded state. The same numbers; we keep the unpadded [value, key] state.
- router bias: vLLM's router_biases is exp_probs_b.bias, same sign; router_bias_space
  "score" adds it to sigmoid(logits) for the selection only, "logit" to the logits (both as
  llama.cpp); the weights are the unbiased sigmoid scores.
- routing weights: vLLM always renormalises the chosen scores; llama.cpp only with
  expert_weights_norm (true in the release), dividing by max(sum, 2^-14); we follow llama.cpp.
- activation: vLLM rounds the tanh clamp to bf16 before the square; we stay in float32.
- GDP head sizes 128/64 because llama.cpp rejects other values (load_arch_hparams checks
  ssm_d_state == 128 and ssm_d_inner == 64 * n_group); the release has the same sizes.
- indexer and attention keys are float32 here; vLLM quantises the indexer to FP8 and
  llama.cpp keeps an F16 mask. Top-k ties (keys that score relu 0 on every head) resolve to
  the lower position here; random_weights biases the indexer so they are rare, and forward's
  trace reports the indexer's and router's margins so a seed or prompt can avoid near-ties.

    from make_nemochonk_tiny import tiny_config, random_weights, forward, Decoder
"""
import math
import sys

try:
    import torch
    import torch.nn.functional as F
except ImportError as exc:   # pragma: no cover
    sys.exit(f"Missing deps: {exc}. Run: pip install torch")


def tiny_config():
    """The release's architecture at toy size. Every entry may be overridden in the dict
    (e.g. index_topk for a dense-attention run); the layer list follows "pattern"."""
    return {
        "vocab": 128, "dim": 64, "n_stream": 3,
        # gated DeltaProduct: heads, key (state) dim, value dim, Householder updates, conv width.
        # GDP head sizes 128/64 because llama.cpp rejects other values (ssm.state_size must be
        # 128, ssm.inner_size 64 * heads); conv 4, 3 streams and 3 updates are fixed there too
        "gdp_heads": 4, "gdp_qk": 128, "gdp_v": 64, "num_householder": 3, "conv_kernel": 4,
        "ssm_decay_min": None,   # the release has no lower bound on g
        # sparse MQA with the lightning indexer
        "heads": 4, "head_dim": 32, "kv_heads": 1,
        "index_heads": 2, "index_head_dim": 16, "index_topk": 6,
        # latent MoE (one shared expert as wide as a routed one) and the dense FFN
        "experts": 8, "experts_used": 2, "latent": 16, "expert_hidden": 32, "shared_hidden": 32,
        "dense_hidden": 96,
        "routed_scale": 3.16, "expert_weights_norm": True, "router_bias_space": "score",
        "relu_clamp": 16.0,
        "rms_eps": 1e-5, "ln_eps": 1e-6,
        # GDP+dense, GDP+MoE, GDP, attn+MoE, GDP+MoE, attn, GDP+MoE, attn+dense
        "pattern": "M-MEM*EME*ME*-",
    }


_MIXERS = {"M": "gdp", "*": "attn"}
_FFNS = {"-": "dense", "E": "moe"}


def layer_blocks(c):
    """[(mixer, ffn)] per block from c["pattern"]: a mixer (M or *) and at most one FFN after
    it (- or E); a mixer followed by a mixer has ffn "none"."""
    blocks = []
    for pos, sym in enumerate(c["pattern"]):
        if sym in _MIXERS:
            blocks.append([_MIXERS[sym], "none"])
        elif sym in _FFNS and blocks and blocks[-1][1] == "none":
            blocks[-1][1] = _FFNS[sym]
        else:
            raise ValueError(f"unexpected {sym!r} at {pos} of layer pattern {c['pattern']!r}")
    return [tuple(b) for b in blocks]


def _gdp_channels(c):
    h, d, v, r = c["gdp_heads"], c["gdp_qk"], c["gdp_v"], c["num_householder"]
    return h * d, r * h * d, r * h * v


def random_weights(c, seed):
    """The weights under the GGUF's tensor names, [out, in] (experts [expert, out, in]),
    already in the converter's stored form (sigmoids applied, -exp(A_log), reordered k/v)."""
    if c["shared_hidden"] != c["expert_hidden"]:
        raise ValueError("llama.cpp sizes the shared expert by expert_feed_forward_length")
    g = torch.Generator().manual_seed(seed)

    def r(*shape, std=0.15):
        return (torch.randn(*shape, generator=g) * std).float()

    def norm(n, around=1.0, std=0.2):
        return (around + std * torch.randn(n, generator=g)).float()

    def uniform(n, lo, hi):
        return (lo + (hi - lo) * torch.rand(n, generator=g)).float()

    D, V, S = c["dim"], c["vocab"], c["n_stream"]
    max_forget = 0.5   # the checkpoint's retention.max_forget; only shapes the random mix

    def read():       # sigmoid(read_logit)
        return torch.sigmoid(r(S, std=0.5))

    def write():      # 2 * sigmoid(write_logit)
        return 2 * torch.sigmoid(r(S, std=0.5))

    def mix():        # diag(1 - max_forget * sigmoid(-retention_logit))
        return torch.diag(1 - max_forget * torch.sigmoid(-(2.0 + r(S, std=0.5))))

    w = {"token_embd.weight": r(V, D, std=1.0), "output_norm.weight": norm(D),
         "output.weight": r(V, D, std=0.3), "hc_head_read.weight": read()}
    for i, (mixer, ffn) in enumerate(layer_blocks(c)):
        p = f"blk.{i}."
        w[p + "attn_norm.weight"] = norm(D)
        w[p + "hc_attn_read.weight"], w[p + "hc_attn_write.weight"] = read(), write()
        w[p + "hc_attn_mix.weight"] = mix()
        if mixer == "gdp":
            h, v, k = c["gdp_heads"], c["gdp_v"], c["conv_kernel"]
            nq, nk, nv = _gdp_channels(c)
            w[p + "attn_q.weight"], w[p + "attn_k.weight"] = r(nq, D), r(nk, D)
            w[p + "attn_v.weight"] = r(nv, D)
            w[p + "attn_gate.weight"] = r(h * v, D)
            w[p + "attn_output.weight"] = r(D, h * v, std=0.3)
            w[p + "ssm_conv1d.weight"] = r(nq + nk + nv, k, std=0.4)
            w[p + "ssm_alpha.weight"] = r(h, D)
            w[p + "ssm_beta.weight"] = r(c["num_householder"] * h, D)
            w[p + "ssm_a.weight"] = -uniform(h, 0.5, 4.0)   # -exp(A_log), A in [0.5, 4]
            w[p + "ssm_dt.bias"] = r(h, std=0.3) - 1.0
            w[p + "ssm_norm.weight"] = norm(h * v)
        else:
            H, hd, KV = c["heads"], c["head_dim"], c["kv_heads"]
            IH, ID = c["index_heads"], c["index_head_dim"]
            w[p + "attn_q.weight"], w[p + "attn_k.weight"] = r(H * hd, D), r(KV * hd, D)
            w[p + "attn_v.weight"] = r(KV * hd, D)
            w[p + "attn_output.weight"] = r(D, H * hd)
            # positive norm biases and a positive mean in attn_q_b keep most q . k above 0: with
            # zero-mean weights relu clips many keys of a head to exactly 0, and keys that score
            # 0 on every head tie at the top-k boundary (an arbitrary pick, here and in llama.cpp)
            w[p + "indexer.q_norm.weight"], w[p + "indexer.q_norm.bias"] = norm(D), norm(D, std=0.1)
            w[p + "indexer.attn_q_b.weight"] = r(IH * ID, D, std=0.3) + 0.05
            w[p + "indexer.attn_k.weight"] = r(ID, D, std=0.3)
            w[p + "indexer.k_norm.weight"], w[p + "indexer.k_norm.bias"] = norm(ID), norm(ID, std=0.1)
            w[p + "indexer.proj.weight"] = r(IH, D, std=0.5)
        if ffn == "none":
            continue
        w[p + "ffn_norm.weight"] = norm(D)
        w[p + "hc_ffn_read.weight"], w[p + "hc_ffn_write.weight"] = read(), write()
        w[p + "hc_ffn_mix.weight"] = mix()
        if ffn == "dense":
            Fd = c["dense_hidden"]
            w[p + "ffn_up.weight"], w[p + "ffn_down.weight"] = r(Fd, D), r(D, Fd)
        else:
            E, L, Fe = c["experts"], c["latent"], c["expert_hidden"]
            w[p + "hc_moe_read.weight"] = read()
            w[p + "ffn_pre_exp_norm.weight"] = norm(D)
            w[p + "ffn_gate_inp.weight"] = r(E, D, std=0.5)
            w[p + "exp_probs_b.bias"] = r(E, std=0.1)
            w[p + "ffn_latent_down.weight"] = r(L, D)
            w[p + "ffn_latent_up.weight"] = r(D, L, std=0.3)
            w[p + "ffn_routed_norm.weight"] = norm(L)
            w[p + "ffn_up_exps.weight"] = r(E, Fe, L, std=0.3)
            w[p + "ffn_down_exps.weight"] = r(E, L, Fe, std=0.2)
            w[p + "ffn_up_shexp.weight"] = r(Fe, D)
            w[p + "ffn_down_shexp.weight"] = r(D, Fe, std=0.2)
    return w


# ---------------------------------------------------------------- shared pieces

def _rms(x, weight, eps):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y if weight is None else y * weight


def _ln(x, weight, bias, eps):
    mu = x.mean(-1, keepdim=True)
    var = (x - mu).pow(2).mean(-1, keepdim=True)
    return (x - mu) * torch.rsqrt(var + eps) * weight + bias


def _l2(x, eps=1e-6):
    """llama.cpp's build_gdn_l2_norm: x / sqrt(sum x^2 + eps)."""
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)


def _act(c, x):
    """Tanh-clamped squared ReLU."""
    lim = c["relu_clamp"]
    return torch.relu(lim * torch.tanh(x / lim)).square()


def _top(scores, k):
    """Indices of the k largest along the last dim, ties to the lower index."""
    return torch.sort(scores, dim=-1, descending=True, stable=True).indices[..., :k]


def _margin(scores, k):
    """How far the k-th selected score is above the first unselected one (inf if none)."""
    if scores.shape[-1] <= k:
        return math.inf
    s = torch.sort(scores, dim=-1, descending=True).values
    return float((s[..., k - 1] - s[..., k]).min())


def _mm(x, weight):
    """x [..., in] times weight [out, in] -> [..., out]. Multiply and sum instead of a matmul:
    BLAS rounds a row differently with the batch size, this does not, so a prompt's prefix,
    the whole prompt and the token-by-token decoder give a row the same bits."""
    return (x.unsqueeze(-2) * weight).sum(-1)


def _read(c, streams, weight, norm):
    """streams [T, S, D] -> RMSNorm(sum_s weight[s] streams[:, s]) [T, D]."""
    return _rms((weight[None, :, None] * streams).sum(1), norm, c["rms_eps"])


def _write(streams, mix, weight, update):
    """streams <- mix @ streams + weight[s] * update."""
    mixed = (mix[None, :, :, None] * streams[:, None, :, :]).sum(2)
    return mixed + weight[None, :, None] * update[:, None, :]


def gdp_token_update(S, q, k, v, g, beta, scale):
    """One token of the gated DeltaProduct for a state S [..., value, key] (leading dims:
    heads). q [..., key]; k [updates, ..., key]; v [updates, ..., value]; beta [updates, ...];
    g [...] or a float, the log decay, applied once before the first update. Each update is
    the delta rule S <- S + beta_u (v_u - S k_u) k_u^T; then out = (S q) * scale.
    Returns (new S, out [..., value])."""
    g = torch.as_tensor(g, dtype=S.dtype)
    S = S * torch.exp(g)[..., None, None]
    for u in range(k.shape[0]):
        pred = (S @ k[u].unsqueeze(-1)).squeeze(-1)
        delta = (v[u] - pred) * beta[u].unsqueeze(-1)
        S = S + delta.unsqueeze(-1) * k[u].unsqueeze(-2)
    return S, (S @ q.unsqueeze(-1)).squeeze(-1) * scale


def _gdp_inputs(c, w, p, x, mixed):
    """Split the conv output mixed [T, C] into q [T, h, d], k [r, T, h, d], v [r, T, h, dv]
    and compute g [T, h], beta [r, T, h] from x [T, D]."""
    T = x.shape[0]
    h, d, dv, r = c["gdp_heads"], c["gdp_qk"], c["gdp_v"], c["num_householder"]
    nq, nk, _ = _gdp_channels(c)
    q = _l2(mixed[:, :nq].reshape(T, h, d))
    k = _l2(mixed[:, nq:nq + nk].reshape(T, r, h, d)).transpose(0, 1)
    v = mixed[:, nq + nk:].reshape(T, r, h, dv).transpose(0, 1)
    beta = torch.sigmoid(_mm(x, w[p + "ssm_beta.weight"])).reshape(T, r, h).transpose(0, 1)
    g = F.softplus(_mm(x, w[p + "ssm_alpha.weight"]) + w[p + "ssm_dt.bias"]) * w[p + "ssm_a.weight"]
    if c["ssm_decay_min"] is not None and c["ssm_decay_min"] < 0:
        g = g.clamp(c["ssm_decay_min"], 0.0)
    return q, k, v, g, beta


def _conv(kernel, window):
    """The causal depthwise conv and SiLU: window [K - 1 + T, C] (the K - 1 inputs before the
    first token, then the T tokens'), kernel [C, K], its last column on the current token."""
    K = kernel.shape[1]
    T = window.shape[0] - K + 1
    return F.silu(sum(window[j:j + T] * kernel[:, j] for j in range(K)))


def _gdp_qkv(w, p, x):
    return torch.cat([_mm(x, w[p + n]) for n in ("attn_q.weight", "attn_k.weight", "attn_v.weight")], -1)


def _gdp_out(c, w, p, x, o):
    """o [T, h, dv] -> gate, per-head RMSNorm, ssm_norm, attn_output."""
    T = x.shape[0]
    h, dv = c["gdp_heads"], c["gdp_v"]
    o = o.reshape(T, h * dv) * F.silu(_mm(x, w[p + "attn_gate.weight"]))
    o = _rms(o.reshape(T, h, dv), None, c["rms_eps"]).reshape(T, h * dv) * w[p + "ssm_norm.weight"]
    return _mm(o, w[p + "attn_output.weight"])


def _gdp_run(c, w, p, x, mixed, S):
    """Run the recurrence over the T tokens of x from state S [h, dv, d]."""
    q, k, v, g, beta = _gdp_inputs(c, w, p, x, mixed)
    scale = 1.0 / math.sqrt(c["gdp_qk"])
    outs = []
    for t in range(x.shape[0]):
        S, o = gdp_token_update(S, q[t], k[:, t], v[:, t], g[t], beta[:, t], scale)
        outs.append(o)
    return _gdp_out(c, w, p, x, torch.stack(outs)), S


def _indexer_qkw(c, w, p, x):
    IH, ID = c["index_heads"], c["index_head_dim"]
    k = _ln(_mm(x, w[p + "indexer.attn_k.weight"]), w[p + "indexer.k_norm.weight"],
            w[p + "indexer.k_norm.bias"], c["ln_eps"])
    q = _ln(x, w[p + "indexer.q_norm.weight"], w[p + "indexer.q_norm.bias"], c["ln_eps"])
    q = (_mm(q, w[p + "indexer.attn_q_b.weight"])).reshape(-1, IH, ID)
    weights = (_mm(x, w[p + "indexer.proj.weight"])) / math.sqrt(ID * IH)
    return q, k, weights


def _attend_row(c, q, iq, iw, keys, values, ikeys, trace):
    """One query position over the n keys it sees (positions 0..n-1): the indexer scores
    them, sum_h relu(iq[h] . ik[s]) iw[h], and the query attends to the index_topk best
    (all of them while n <= index_topk). q [H, hd], iq [IH, ID], iw [IH], keys/values [n, hd],
    ikeys [n, ID] -> [H * hd]."""
    n, k = keys.shape[0], c["index_topk"]
    if n > k:
        scores = (torch.relu((iq[:, None, :] * ikeys[None]).sum(-1)) * iw[:, None]).sum(0)
        if trace is not None:
            trace.setdefault("indexer_margin", []).append(_margin(scores, k))
        sel = _top(scores, k).sort().values
        keys, values = keys[sel], values[sel]
    logits = (q[:, None, :] * keys[None]).sum(-1) / math.sqrt(c["head_dim"])
    probs = torch.softmax(logits, -1)
    return (probs[:, :, None] * values[None]).sum(1).reshape(-1)


def _ffn(c, w, p, ffn, cur, shortcut, trace):
    if ffn == "dense":
        return _mm(_act(c, _mm(cur, w[p + "ffn_up.weight"])), w[p + "ffn_down.weight"])
    logits = _mm(shortcut, w[p + "ffn_gate_inp.weight"])
    probs = torch.sigmoid(logits)
    bias = w[p + "exp_probs_b.bias"]
    if c["router_bias_space"] == "score":
        sel = probs + bias
    elif c["router_bias_space"] == "logit":
        sel = logits + bias
    else:
        raise ValueError(f"router_bias_space {c['router_bias_space']!r}")
    top = _top(sel, c["experts_used"])
    if trace is not None:
        trace.setdefault("router_margin", []).append(_margin(sel, c["experts_used"]))
    weights = probs.gather(-1, top)
    if c["expert_weights_norm"]:
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(6.103515625e-5)
    weights = weights * c["routed_scale"]
    latent = _mm(shortcut, w[p + "ffn_latent_down.weight"])
    up, down = w[p + "ffn_up_exps.weight"], w[p + "ffn_down_exps.weight"]
    routed = torch.zeros_like(latent)
    for t in range(latent.shape[0]):
        for j in range(top.shape[1]):
            e = int(top[t, j])
            routed[t] += weights[t, j] * _mm(_act(c, _mm(latent[t], up[e])), down[e])
    routed = _rms(routed, w[p + "ffn_routed_norm.weight"], c["rms_eps"])
    shared = _mm(_act(c, _mm(cur, w[p + "ffn_up_shexp.weight"])), w[p + "ffn_down_shexp.weight"])
    return shared + _mm(routed, w[p + "ffn_latent_up.weight"])


def _block(c, w, i, mixer, ffn, streams, run_mixer, trace):
    """One block on streams [T, S, D]; run_mixer(x) is the mixer on the normed read."""
    p = f"blk.{i}."
    x = _read(c, streams, w[p + "hc_attn_read.weight"], w[p + "attn_norm.weight"])
    shortcut = None
    if ffn == "moe":   # read before the mixer writes
        shortcut = _read(c, streams, w[p + "hc_moe_read.weight"], w[p + "ffn_pre_exp_norm.weight"])
    streams = _write(streams, w[p + "hc_attn_mix.weight"], w[p + "hc_attn_write.weight"], run_mixer(x))
    if ffn != "none":
        cur = _read(c, streams, w[p + "hc_ffn_read.weight"], w[p + "ffn_norm.weight"])
        streams = _write(streams, w[p + "hc_ffn_mix.weight"], w[p + "hc_ffn_write.weight"],
                         _ffn(c, w, p, ffn, cur, shortcut, trace))
    return streams


def _logits(c, w, streams):
    return _mm(_read(c, streams, w["hc_head_read.weight"], w["output_norm.weight"]), w["output.weight"])


def _embed(c, w, ids):
    x = w["token_embd.weight"][torch.as_tensor(ids, dtype=torch.long)]
    return x[:, None, :].repeat(1, c["n_stream"], 1)


# ---------------------------------------------------------------- prefill and decode

def forward(c, w, ids, trace=None):
    """Logits [len(ids), vocab] for a whole prompt in one pass. trace, a dict, collects the
    indexer's and the router's top-k margins (indexer_margin, router_margin)."""
    T = len(ids)
    streams = _embed(c, w, ids)
    with torch.no_grad():
        for i, (mixer, ffn) in enumerate(layer_blocks(c)):
            p = f"blk.{i}."
            if mixer == "gdp":
                def run(x, p=p):
                    K = c["conv_kernel"]
                    qkv = _gdp_qkv(w, p, x)
                    padded = torch.cat([qkv.new_zeros(K - 1, qkv.shape[1]), qkv])
                    mixed = _conv(w[p + "ssm_conv1d.weight"], padded)
                    S = x.new_zeros(c["gdp_heads"], c["gdp_v"], c["gdp_qk"])
                    return _gdp_run(c, w, p, x, mixed, S)[0]
            else:
                def run(x, p=p):
                    q = _mm(x, w[p + "attn_q.weight"]).reshape(T, c["heads"], c["head_dim"])
                    keys, values = _mm(x, w[p + "attn_k.weight"]), _mm(x, w[p + "attn_v.weight"])
                    iq, ik, iw = _indexer_qkw(c, w, p, x)
                    out = torch.stack([_attend_row(c, q[t], iq[t], iw[t], keys[:t + 1], values[:t + 1],
                                                   ik[:t + 1], trace) for t in range(T)])
                    return _mm(out, w[p + "attn_output.weight"])
            streams = _block(c, w, i, mixer, ffn, streams, run, trace)
        return _logits(c, w, streams)


class Decoder:
    """Token-by-token decoding with the caches llama.cpp keeps: per GDP block the last
    conv_kernel - 1 conv inputs and the state [heads, value, key]; per attention block the
    keys, values and indexer keys of every position so far."""

    def __init__(self, c, w):
        self.c, self.w = c, w
        self.blocks = layer_blocks(c)
        self.cache = {}
        for i, (mixer, _) in enumerate(self.blocks):
            if mixer == "gdp":
                C = sum(_gdp_channels(c))
                self.cache[i] = {"conv": torch.zeros(c["conv_kernel"] - 1, C),
                                 "S": torch.zeros(c["gdp_heads"], c["gdp_v"], c["gdp_qk"])}
            else:
                self.cache[i] = {"k": [], "v": [], "ik": []}

    def _gdp(self, i, x):
        c, w, st, p = self.c, self.w, self.cache[i], f"blk.{i}."
        qkv = _gdp_qkv(w, p, x)                      # [1, C]
        window = torch.cat([st["conv"], qkv])        # [K, C], oldest first
        mixed = _conv(w[p + "ssm_conv1d.weight"], window)
        st["conv"] = window[1:]
        out, st["S"] = _gdp_run(c, w, p, x, mixed, st["S"])
        return out

    def _attn(self, i, x, trace):
        c, w, st, p = self.c, self.w, self.cache[i], f"blk.{i}."
        q = _mm(x, w[p + "attn_q.weight"]).reshape(c["heads"], c["head_dim"])
        st["k"].append(_mm(x, w[p + "attn_k.weight"])[0])
        st["v"].append(_mm(x, w[p + "attn_v.weight"])[0])
        iq, ik, iw = _indexer_qkw(c, w, p, x)
        st["ik"].append(ik[0])
        keys, values, ikeys = (torch.stack(st[n]) for n in ("k", "v", "ik"))
        out = _attend_row(c, q, iq[0], iw[0], keys, values, ikeys, trace)
        return _mm(out[None], w[p + "attn_output.weight"])

    def step(self, token, trace=None):
        """Feed one token; returns its logits [vocab]."""
        streams = _embed(self.c, self.w, [token])
        with torch.no_grad():
            for i, (mixer, ffn) in enumerate(self.blocks):
                if mixer == "gdp":
                    run = lambda x, i=i: self._gdp(i, x)   # noqa: E731
                else:
                    run = lambda x, i=i: self._attn(i, x, trace)   # noqa: E731
                streams = _block(self.c, self.w, i, mixer, ffn, streams, run, trace)
            return _logits(self.c, self.w, streams)[0]
