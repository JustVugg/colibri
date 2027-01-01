#!/usr/bin/env python3
"""Hardware and model placement planning for colibri's disk/RAM/VRAM tiers."""

import collections
import json
import os
import platform
import re
import shutil
import statistics
import struct
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

from family_registry import (expert_contributions, planner_geometry,
                             fixed_resident_contribution, resident_contribution,
                             trunk_contribution,
                             resolve_model)


GB = 1_000_000_000
EXPERT_RE = re.compile(r"(?:model\.)?layers\.(\d+)\.(?:mlp|ffn)\.experts\.(\d+)\.")

# Cgroup and procfs inputs are tiny kernel-maintained text files. Bound every
# read anyway: the planner may run in a container with a synthetic or partially
# mounted cgroup tree, and admission must never turn an unexpected file into an
# unbounded read or an unbounded hierarchy walk.
_CGROUP_VALUE_MAX_BYTES = 128
_CGROUP_STAT_MAX_BYTES = 64 * 1024
_CGROUP_MEMBERSHIP_MAX_BYTES = 64 * 1024
_CGROUP_MOUNTINFO_MAX_BYTES = 4 * 1024 * 1024
_CGROUP_MAX_ANCESTORS = 64
_MEMINFO_MAX_BYTES = 256 * 1024
_CGROUP_UINT64_MAX = (1 << 64) - 1
_CGROUP_UINT64_DIGITS = len(str(_CGROUP_UINT64_MAX))
# cgroup v1 represents "unlimited" with a page-aligned value just below the
# signed 64-bit maximum (commonly 9223372036854771712). No consumer host can
# provide an exbibyte of usable RAM, so this conservative threshold also covers
# the other kernel sentinel variants without confusing a real finite limit.
_CGROUP_V1_UNLIMITED_MIN = 1 << 60


class CgroupError(ValueError):
    """A present cgroup or procfs input cannot be trusted for memory admission."""


class CgroupFormatError(CgroupError):
    """A present procfs or cgroup file does not have the kernel's grammar."""


class CgroupAccessError(CgroupError):
    """A present cgroup input cannot be read completely or mapped soundly."""


@dataclass(frozen=True)
class _CgroupMemberships:
    v2: tuple | None
    v1_memory: tuple | None


@dataclass(frozen=True)
class _CgroupMount:
    mount_id: int
    parent_id: int
    root: tuple
    mount_point: Path
    fs_type: str
    options: frozenset


# analyze_model() scans every shard header + regex-matches ~116k tensor names on the
# 372 GB model; it reruns on every `coli plan/doctor/tune/run --auto-tier`. Its output
# is a pure function of each shard's and config.json's (size, mtime), so cache it to a
# sidecar and self-invalidate on any change. Best-effort: any read/write failure falls
# straight back to a full recompute (see analyze_model). Sits alongside .coli_usage/.coli_ssd.
_ANALYSIS_CACHE_NAME = ".coli_analysis.json"
_ANALYSIS_CACHE_VERSION = 14   # 13: a GGUF's experts counted for every family (V4, Inkling); 14: V4.1's engram tables out of a GGUF's dense bytes


def _dense_in_ram(descriptor, on_disk_bytes):
    """I byte che i pesi densi occuperanno, non quelli che occupano sul disco.

    Coincidono per chi li carica come stanno; una famiglia che li riquantizza
    al caricamento lo dichiara nel registro. Un errore qui non e' cosmetico:
    e' la differenza fra dire a qualcuno che il modello ci sta e dirgli di no."""
    # GLM53's quantization is per matrix, with F32 vectors/vision and an int8
    # fallback for narrow rows. A whole-checkpoint ratio cannot represent it;
    # _glm53_dense_tensors prices its source inventory below, outside the cache.
    if descriptor.id == "glm53":
        return on_disk_bytes
    ratio = getattr(descriptor, "dense_load_ratio", None)
    if ratio is None:
        return on_disk_bytes
    try:
        return max(0, int(ratio(on_disk_bytes)))
    except Exception:
        return on_disk_bytes


# A token embedding table: "embed_tokens", DeepSeek's "embed", "tok_embeddings",
# "wte"; not a vision tower's patch or position embedding.
# token_embd: a GGUF's (_gguf_tensor_sizes keeps the file's names but the experts')
_EMBED_TABLE = re.compile(r"(^|\.)(embed_tokens|embed|tok_embeddings|wte|word_embeddings|token_embd)\.weight$")


def _vk_flag(env, name):
    value = (env.get(name) or "").strip()
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return 1


# The families whose dense chain is on by default on an integrated GPU with the
# expert tier (coli_vk_chain_decide's measured `igpu`, docs/vulkan.md), and those where
# it is on only from MANY_COMPUTE_UNITS compute units.
_VK_IGPU_CHAIN_ON = ("qwen36", "olmoe")
_VK_IGPU_MANY_CU_CHAIN_ON = ("qwen38",)
MANY_COMPUTE_UNITS = 32
_VK_DENSE_HOST_FAMILIES = frozenset((
    "qwen36", "qwen38", "glm", "glm53", "inkling", "kimi", "mimo",
    "olmoe", "deepseek_v4", "deepseek_v41",
))


def _vk_device(env, vulkan):
    if vulkan is not None or not _vk_flag(env, "COLI_VULKAN"):
        return vulkan
    try:
        # COLI_VK_DEV's device when it names one, as the engine opens it (#2127)
        from setup_hw import detect_vulkan, engine_vulkan_device
        return engine_vulkan_device(detect_vulkan().get("devices", []), env)
    except Exception:
        return None


def _vk_igpu_many_units(vulkan):
    """Whether the device is an integrated GPU with MANY_COMPUTE_UNITS compute units or more
    (coli_vk_device_igpu_many_cu); setup_hw reads the units."""
    device = vulkan or {}
    return device.get("type") == "integrated" and (device.get("compute_units") or 0) >= MANY_COMPUTE_UNITS


def _vk_igpu_units_unknown(vulkan):
    """Whether the device is an integrated GPU without a count of compute units. setup_hw
    reads the count through the Vulkan loader, not through `vulkaninfo`."""
    device = vulkan or {}
    return device.get("type") == "integrated" and device.get("compute_units") is None


def _vk_chain_dense(family_id, env, vulkan):
    """(chain, dense): whether the engine runs its dense chain, and its per-matrix
    path, on the Vulkan device (coli_vk_chain_decide, coli_vk_dense_decide); both
    False when it does not open one."""
    if (family_id not in _VK_DENSE_HOST_FAMILIES or
            not _vk_flag(env, "COLI_VULKAN") or _vk_flag(env, "COLI_CUDA")):
        return False, False
    kind = (vulkan or {}).get("type")
    if kind not in ("discrete", "integrated", "cpu", "virtual", "other"):
        return False, False
    tier = _vk_flag(env, "COLI_VK_TIER") != 0
    chain, dense = _vk_flag(env, "COLI_VK_CHAIN"), _vk_flag(env, "COLI_VK_DENSE")
    if chain is None:
        # COLI_VK_DENSE=0 keeps the trunk on the CPU, and the chain with it
        igpu_on = (family_id in _VK_IGPU_CHAIN_ON or
                   family_id in _VK_IGPU_MANY_CU_CHAIN_ON and _vk_igpu_many_units(vulkan))
        chain = dense != 0 and (kind not in ("integrated", "cpu") or kind == "integrated" and tier and igpu_on)
    if dense is None:
        # colibri.c passes default=0 to coli_vk_dense_decide; its chain is
        # independent, but disabling that chain does not enable per-matrix GEMVs.
        dense = family_id != "glm" and (kind not in ("integrated", "cpu") or not tier)
    return bool(chain), bool(dense)


def _vk_dense_active(family_id, env, vulkan):
    return any(_vk_chain_dense(family_id, env, vulkan))


def _text_weight_name(name):
    return name.removeprefix("language_model.").replace("model.language_model.", "model.", 1)


_Q38_TRUNK_COMPONENTS = {
    "self_attn.q_proj": "attnq", "self_attn.k_proj": "attnk",
    "self_attn.v_proj": "attnv", "self_attn.o_proj": "attno",
    "self_attn.indexer.index_qk_proj": "qsaidx",
    "linear_attn.in_proj_qkv": "dnqkv", "linear_attn.in_proj_z": "dnz",
    "linear_attn.out_proj": "dnout", "mlp.gate": "router",
    "mlp.shared_expert.gate_proj": "shg", "mlp.shared_expert.up_proj": "shu",
    "mlp.shared_expert.down_proj": "shd",
}
for _block, _tag in (("attn", "hca"), ("mlp", "hcm")):
    for _part, _suffix in (("input_mix_weight_down", "d"),
                           ("input_mix_weight_up", "u"), ("block_inject_weight", "i")):
        _Q38_TRUNK_COMPONENTS[f"{_block}_hyper_connection.{_part}"] = _tag + _suffix


def _layer_component(name):
    match = re.fullmatch(r"model\.layers\.\d+\.(.+)\.weight", _text_weight_name(name))
    return match[1] if match else None


def _matrix_shape(tensor):
    shape = tensor.get("shape")
    element = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1}.get(tensor["dtype"])
    if (not element or not isinstance(shape, list) or len(shape) != 2 or
            any(type(n) is not int or n <= 0 for n in shape) or
            shape[0] * shape[1] * element != tensor["size"]):
        return None
    return shape


def _q38_cpu_dense_tensors(info, env):
    """Price q38_trunk_offer_all's CPU rows, independently of CUDA placement.

    The scan cache is environment independent. Selection happens here on each
    plan: the threshold includes a float scale per output row, the skip list is
    component based, and F16 checkpoints are loaded as F32 before quantization.
    """
    tensors = info.get("dense_tensors", [])
    if info["resolved_family"].descriptor.id != "qwen38" or env.get("Q38_TRUNK_CPU_INT8") == "0":
        return info
    threshold = re.match(r"\s*([+-]?\d+)", env.get("Q38_TRUNK_MIN_KB", "1024"))
    min_kb = int(threshold[1]) if threshold else 0   # C atol; negative casts to size_t
    skipped = set(env.get("Q38_TRUNK_SKIP", "").split(","))
    adjusted, delta = [], 0
    for tensor in tensors:
        shape = _matrix_shape(tensor)
        name = _text_weight_name(tensor["name"])
        tag = "lmhead" if name == "lm_head.weight" else _Q38_TRUNK_COMPONENTS.get(_layer_component(name))
        if shape and tag and tag not in skipped and min_kb >= 0:
            rows, columns = shape
            quantized = rows * columns + 4 * rows
            if quantized >= min_kb * 1024:
                delta += quantized - tensor["resident"]
                tensor = dict(tensor, resident=quantized)
        adjusted.append(tensor)
    return dict(info, dense_bytes=info["dense_bytes"] + delta, dense_tensors=adjusted)


_ATTENTION_PROJECTIONS = frozenset("self_attn." + p + "_proj" for p in ("q", "k", "v", "o"))
_MLP_PROJECTIONS = frozenset("mlp." + p + "_proj" for p in ("gate", "up", "down"))
_SHARED_PROJECTIONS = frozenset("mlp.shared_experts." + p + "_proj" for p in ("gate", "up", "down"))
_G53_MATRICES = (_ATTENTION_PROJECTIONS | _MLP_PROJECTIONS | _SHARED_PROJECTIONS |
                 frozenset("self_attn." + p + "_proj" for p in ("q_a", "q_b", "g_a", "g_b", "f_a", "f_b", "b")) |
                 {"self_attn.kv_a_proj_with_mqa", "self_attn.indexer.wq_b",
                  "self_attn.indexer.wk", "self_attn.indexer.weights_proj"})


def _glm53_dense_tensors(info, env):
    """Mirror glm53.c's quantize_loaded for known matrices, reserve F32 otherwise.

    Cached scans contain source geometry. Never cache GLM53_BITS or multiply
    vectors, embeddings and the vision tower by a quantized-matrix ratio. kv_b's
    absorbed halves and unrecognized components retain a conservative F32 budget.
    """
    if info["resolved_family"].descriptor.id != "glm53":
        return info
    setting = re.match(r"\s*([+-]?\d+)", env.get("GLM53_BITS", "4"))
    bits = int(setting[1]) if setting else 0
    if bits not in (4, 8, 32):
        raise ValueError("GLM53_BITS must be 4, 8 or 32")
    adjusted, total, embedding = [], 0, 0
    for tensor in info.get("dense_tensors", []):
        name = _text_weight_name(tensor["name"])
        size, dtype = tensor["size"], tensor["dtype"]
        element = {"BF16": 2, "F16": 2, "F32": 4}.get(dtype)
        resident = (size // element * 4) if element and size % element == 0 else size
        shape = _matrix_shape(tensor)
        known = (name == "lm_head.weight" or _layer_component(name) in _G53_MATRICES or
                 re.fullmatch(r"model\.layers\.\d+\.self_attn\.indexer\.index_kpool_compress_gate", name))
        if element and shape and known and bits != 32:
            rows, columns = shape
            if bits == 4 and columns % 64 == 0:
                resident = rows * (columns // 2) + rows * (columns // 64) * 4
            else:
                resident = rows * columns + rows * 4
        adjusted.append(dict(tensor, resident=resident))
        total += resident
        if _EMBED_TABLE.search(name):
            embedding += resident
    return dict(info, dense_bytes=total, embed_bytes=embedding, dense_tensors=adjusted)


# The matrices qwen36.c loads through load_tq, by their name in the layer: the attention's
# projections and gate, the router, the shared expert or a dense layer's MLP, the DeltaNet's
# input and output projections, LFM3's short conv and Muse Spark's latent projections (and
# the lm_head). The vectors and the small matrices beside them (norms, conv taps, in_proj_a
# and in_proj_b, dt_bias, A_log, the shared expert's gate) go through load_t_n: float32.
_Q36_LOAD_TQ = (_ATTENTION_PROJECTIONS | _MLP_PROJECTIONS |
                frozenset(p.replace("shared_experts", "shared_expert") for p in _SHARED_PROJECTIONS) |
                {"mlp.gate", "self_attn.gate_proj", "linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
                 "linear_attn.out_proj", "conv.in_proj", "conv.out_proj",
                 "mlp.pre_expert_proj", "mlp.post_expert_proj"})
_Q36_FLOAT32 = re.compile(r"(norm\.weight|layernorm\.weight|conv1d\.weight|conv\.conv\.weight|"
                          r"in_proj_a\.weight|in_proj_b\.weight|shared_expert_gate\.weight|"
                          r"dt_bias|A_log|e_score_correction_bias|softmax_offset)$")


def _q36_dense_tensors(info, env):
    """Price qwen36's dense weights as qwen36.c holds them, not as the checkpoint stores them.

    With the int8 trunk (COLI_DENSE_I8 on, COLI_DENSE_BITS 8, no COLI_KEEP_F32: the
    default) load_tq turns each matrix of _Q36_LOAD_TQ into int8 rows with a float32
    scale a row while it loads, and the embedding's rows are read in place from the
    checkpoint (qwen36_embedding.h) unless a Vulkan run or COLI_EMBED_MMAP=0 keeps the
    float32 table. The vectors are read into float32. A GGUF's tensors, the other
    trunks, macOS's Metal graph and the tensors not named here keep the checkpoint's
    bytes, as before. Priced as the checkpoint stores them (4.56 GiB in BF16 on the 35B
    int4 gs64 container), the plan kept 244 of its 256 experts a layer in the 30.5 GiB
    a 32 GB box had free, and the CUDA tier pools the experts for a prompt chunk's copy
    only when the RAM holds every one: a 5.6K-token prompt on an 8 GB card took 119 s,
    7.9 with every expert in RAM (#2900). Held so, it is 2.34 GiB of RSS beside the experts.
    """
    if info["resolved_family"].descriptor.id != "qwen36" or sys.platform == "darwin":
        return info
    setting = re.match(r"\s*([+-]?\d+)", env.get("COLI_DENSE_BITS") or "8")
    bits = int(setting[1]) if setting else 8   # dense_bits(): 4 and 16 are those, any other is 8
    if (env.get("COLI_DENSE_I8") or "").startswith("0") or bits in (4, 16) or env.get("COLI_KEEP_F32") is not None:
        return info
    in_place = not (env.get("COLI_EMBED_MMAP") or "").startswith("0") and not _vk_flag(env, "COLI_VULKAN")
    adjusted, total, embedding = [], 0, 0
    for tensor in info.get("dense_tensors", []):
        name, size, resident = _text_weight_name(tensor["name"]), tensor["size"], tensor["resident"]
        element = {"BF16": 2, "F16": 2, "F32": 4}.get(tensor["dtype"])
        shape = _matrix_shape(tensor)
        if element and size % element == 0:
            if _EMBED_TABLE.search(name):
                resident = 0 if in_place and shape else size // element * 4
            elif shape and (name == "lm_head.weight" or _layer_component(name) in _Q36_LOAD_TQ):
                rows, columns = shape
                resident = rows * columns + rows * 4
            elif (name.startswith("model.layers.") or name == "model.norm.weight") and _Q36_FLOAT32.search(name):
                resident = size // element * 4
        adjusted.append(dict(tensor, resident=resident))
        total += resident
        if _EMBED_TABLE.search(name):
            embedding += resident
    return dict(info, dense_bytes=total, embed_bytes=embedding, dense_tensors=adjusted)


def _engine_state_bytes(family_id, state_bytes, env, halved=0):
    """The KV the engine allocates for the planner's float32 state of a context: qwen36.c keeps
    K and V as float16 (kv16.h) unless Q36_KV=f32, a served qwen38 its K and V (halved: their
    float32 bytes, PlannerGeometry.halved_state_bytes; the index keys stay float32) unless
    Q38_KV=f32. The cache's sizing takes it, and chat_context where CUDA does not run the model:
    there the float32 steps stay, since a wider default context would grow the CUDA chain's mirrors
    on the card further at a request without max_tokens (#2900)."""
    if family_id == "qwen36" and (env.get("Q36_KV") or "").strip() != "f32":
        return state_bytes // 2
    q38_kv = (env.get("Q38_KV") or "").strip()
    # a Metal build keeps qwen38's caches float32 unless Q38_KV says otherwise (#3366); on by default
    # there, so a Mac counts floats unless COLI_METAL=0 (a CPU-only Mac build is overcounted, not short)
    if family_id == "qwen38" and not q38_kv and sys.platform == "darwin" and (env.get("COLI_METAL") or "").strip() != "0":
        return state_bytes
    if family_id == "qwen38" and q38_kv != "f32":
        return state_bytes - min(halved, state_bytes) // 2
    return state_bytes


def _q38_state_file(env, setting, default, model_dir):
    return os.path.realpath(env.get(setting) or os.path.join(model_dir, default))


def _q38_usage_file(env, model_dir):
    """The expert history qwen38 writes: COLI_USAGE, else <model>/.coli_usage.decode (the decode's rows), or
    <model>/.coli_usage with Q38_HIST_PROMPT=1 (every row)."""
    every = (env.get("Q38_HIST_PROMPT") or "")[:1] == "1"
    return _q38_state_file(env, "COLI_USAGE", ".coli_usage" if every else ".coli_usage.decode", model_dir)


def _q38_draft_list_on(env, model_dir):
    """Whether qwen38 may score MTP drafts from a token list (draft_vocab.h), which needs the host
    int8 rows of the lm_head. The head drafts unless Q38_MTP=0, and from a list unless Q38_MTP_VOCAB=0
    or the counts file of the list is the file of the expert history.
    A checkpoint without an MTP head has no list. Crediting 0 for the lm_head of that checkpoint is
    still a lower bound."""
    return ((env.get("Q38_MTP") or "").strip() != "0" and (env.get("Q38_MTP_VOCAB") or "").strip() != "0" and
            _q38_state_file(env, "COLI_VOCAB_USAGE", ".coli_vocab", model_dir) !=
            _q38_usage_file(env, model_dir))


def _vk_released_tensor_bytes(tensor, family, env, model_dir=""):
    """A lower bound on the host allocation an engine's dho pass can free.

    Only audited matrix names and source formats get credit. Keep norms, vision,
    routers used by the CPU, unknown packed layouts and hardware-dependent BF16
    kernels in RAM. Upload refusal can still retain a copy at runtime.
    """
    shape = _matrix_shape(tensor)
    if not shape:
        return 0
    name, dtype = _text_weight_name(tensor["name"]), tensor["dtype"]
    part = _layer_component(name)
    rows, columns = shape
    count, resident = rows * columns, tensor["resident"]
    head = name == "lm_head.weight"
    floating = dtype in ("BF16", "F16", "F32")
    if family == "qwen38":
        if head and _q38_draft_list_on(env, model_dir):
            return 0
        known = (head or part in _Q38_TRUNK_COMPONENTS or
                 part in ("linear_attn.in_proj_a", "linear_attn.in_proj_b", "ple.key_proj", "ple.value_proj") or
                 name in ("model.hyper_connection_mixer.input_mix_weight_down.weight",
                          "model.hyper_connection_mixer.input_mix_weight_up.weight"))
        return resident if known and floating else 0
    if family == "qwen36":
        known = (head or part in _ATTENTION_PROJECTIONS or part in _MLP_PROJECTIONS or
                 part in ("mlp.gate", "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj") or
                 part in {p.replace("shared_experts", "shared_expert") for p in _SHARED_PROJECTIONS})
        setting = re.match(r"\s*([+-]?\d+)", env.get("COLI_DENSE_BITS", "8"))
        bits = int(setting[1]) if setting else 8
        if not known or not floating or bits == 16:
            return 0
        # The checkpoint can be F32 while the engine holds int4/int8. Crediting
        # the checkpoint bytes would also erase RAM that was never duplicated.
        lower = count // 2 if bits == 4 else count
        return min(resident, lower)
    if family == "olmoe":
        return min(resident, count * 4) if floating and (head or part in _ATTENTION_PROJECTIONS or part == "mlp.gate") else 0
    if family == "glm53":
        # kv_b's absorbed halves and a tied head can remain CPU-readable.
        # Conservatively reserve those; every matrix listed here is in g53_dho_pass.
        if not floating or part not in _G53_MATRICES:
            return 0
        bits = env.get("GLM53_BITS", "4")
        lower = count * 4 if bits == "32" else count if bits == "8" else count // 2
        return min(resident, lower)
    if family == "kimi":
        if env.get("K3_MMAP") not in (None, "", "0") or not floating:
            return 0
        known = (head or part in _ATTENTION_PROJECTIONS or part in _MLP_PROJECTIONS or
                 part in ("self_attn.g_proj", "self_attn.q_a_proj", "self_attn.q_b_proj", "self_attn.kv_a_proj_with_mqa", "self_attn.kv_b_proj") or
                 part in ("block_sparse_moe.routed_expert_down_proj", "block_sparse_moe.routed_expert_up_proj") or
                 part in {p.replace("mlp.", "block_sparse_moe.", 1) for p in _SHARED_PROJECTIONS})
        return min(resident, count // 2) if known else 0
    if family == "inkling":
        known = head or part in _ATTENTION_PROJECTIONS or part == "self_attn.r_proj" or part in _MLP_PROJECTIONS or part in _SHARED_PROJECTIONS
        # BF16 may use AVX512-BF16 on the CPU and be ineligible for Vulkan;
        # packed 2/3-bit or unknown group layouts may be ineligible as well.
        return resident if known and dtype == "F32" else 0
    if family == "mimo":
        known = head or part in ("self_attn.qkv_proj", "self_attn.o_proj") or part in _MLP_PROJECTIONS
        return min(resident, count) if known else 0
    if family == "deepseek_v4":
        # coli_v4_dense_device_only_tensor: layer FP8 matrices and the two
        # BF16 compressor projections. Head, mHC, routers and scales stay.
        known = re.fullmatch(r"layers\.\d+\.(?:attn|ffn)\..+\.weight", name)
        droppable = dtype == "F8_E4M3" or (dtype == "BF16" and name.endswith(("compressor.wkv.weight", "compressor.wgate.weight")))
        return resident if known and droppable else 0
    if family == "deepseek_v41":
        # v41_dho_bytes names the mapped trunk. Sidecar block scales stay.
        known = re.fullmatch(r"layers\.\d+\.(?:attn\.(?:wq_a|wq_b|wkv|wo_a|wo_b|compressor\.(?:wkv|wgate)|indexer\.(?:wk|wq_b|weights_proj))|ffn\.shared_experts\.w[123]|engram\.wkv)\.weight", name)
        return resident if known and dtype in ("BF16", "F8_E4M3") else 0
    # GLM's CLI-selected QT format (including unsupported planar/IQ/E8/2-bit
    # forms) is not described by this scan. Do not guess a releasable allocation.
    return 0


def vk_dense_device_only(dense_bytes, family_id=None, env=None, vulkan=None):
    """(device_only, why): whether a Vulkan engine keeps its dense weights on the
    device only, with no host copy (docs/vulkan.md, "Dense weights on the device
    only"), as the engine's coli_vk_dense_host_decide() decides it: COLI_VULKAN=1,
    the dense part on the device (the chain or the per-matrix path), and
    COLI_VK_DENSE_HOST=0, or unset with an integrated GPU or a discrete one whose
    free memory, less 1 GiB, holds them. `vulkan` is the device setup_hw would
    report (probed when None and needed)."""
    env = os.environ if env is None else env
    host = _vk_flag(env, "COLI_VK_DENSE_HOST")
    if host is not None and host != 0:
        return False, None
    vulkan = _vk_device(env, vulkan)
    kind = (vulkan or {}).get("type")
    if not _vk_dense_active(family_id, env, vulkan):
        return False, None
    if host == 0:
        return True, "COLI_VK_DENSE_HOST=0"
    if kind == "integrated":
        return True, "an integrated GPU: its memory is the same RAM"
    if kind == "discrete":
        used = sum(heap.get("usage", 0) for heap in vulkan.get("heaps", [])
                   if heap.get("device_local"))
        free = ((vulkan.get("budget_bytes") or vulkan.get("device_local_bytes") or 0)
                - used - (1 << 30))
        if dense_bytes <= free:
            return True, "a discrete GPU with room for the dense weights"
    return False, None


# ---- the partial chain (docs/vulkan.md, "A partial chain") ------------------------------
# When the dense layers do not all fit the device, the chain takes the first N of them and
# the CPU the rest and the head; only the N layers' host copies can then be dropped. The
# engine decides N with vkc_fit (vk_chain.c) from what the device has free; this mirrors
# it, per family, from the scanned tensors and the config:
#   _VK_CHAIN_LAYOUT[family_id](info, env) -> VkChainLayout(layers, fixed, tail) or None
#     layers  each layer's device bytes as the engine's fit counts them (its matrices,
#             each range aligned, its state at its first size, its share of the
#             parameters), fixed  the engine's fixed bytes (the scratch of one prompt
#             chunk, without the pools' granularity), tail  what goes up only with every
#             layer (the head, matrices the per-matrix path uploads as it meets them).
# Families without an entry keep N = L (the plan as before).
VkChainLayout = collections.namedtuple("VkChainLayout", "layers fixed tail")
_VK_CHAIN_LAYOUT = {}
_VK_ALIGN = 256   # coli_vk_buffer_alignment: a storage buffer's alignment, at least 256


def _vk_up(value, align=_VK_ALIGN):
    return (value + align - 1) // align * align


_HALF_FMT = {}
_SHARD_INDEX = {}


def _shard_key(model_dir):
    """A checkpoint's shards as they are now: a rewritten one is another key."""
    shards = sorted(Path(model_dir).glob("*.safetensors"))
    try:
        return (str(model_dir),) + tuple((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in shards)
    except OSError:
        return (str(model_dir),)


def _shard_index(model_dir):
    """{tensor name: (shard, first byte, last byte + 1)} over a checkpoint's shards, once."""
    key = _shard_key(model_dir)
    if key not in _SHARD_INDEX:
        index = {}
        for shard in sorted(Path(model_dir).glob("*.safetensors")):
            try:
                with shard.open("rb") as stream:
                    length = int.from_bytes(stream.read(8), "little")
                    header = json.loads(stream.read(length))
            except (OSError, ValueError):
                continue
            for name, meta in header.items():
                if name != "__metadata__" and isinstance(meta, dict):
                    begin, stop = meta.get("data_offsets") or (0, 0)
                    index.setdefault(name, (shard, 8 + length + begin, 8 + length + stop))
        _SHARD_INDEX[key] = index
    return _SHARD_INDEX[key]


def _f32_is_f16(u):
    """f32 bits an f16 holds exactly (backend_vulkan.c f32_is_f16)."""
    a, e = u & 0x7FFFFFFF, ((u >> 23) & 0xFF) - 127
    m = a & 0x7FFFFF
    if not a:
        return True
    if e == 128:
        return not m & 0x1FFF
    if e > 15 or e < -24:
        return False
    if e >= -14:
        return not m & 0x1FFF
    return not (m | 0x800000) & ((1 << (-1 - e)) - 1)


def _half_fmt(info, name):
    """The 2-byte format an engine uploads its f32 copy of checkpoint tensor `name` in, or
    None when it stays f32: the test backend_vulkan.c's coli_vk_f32_fmt makes, bf16 (fmt
    11) when every value is a bf16 widened, f16 (fmt 14) when every value is one an f16
    holds. A BF16 tensor is the first and an F16 one the second, from the header; an F32
    one is read from its shard once (up to the first value that rules both out); any
    other dtype (FP8 with its scales, a quantized container) is taken as neither. The one
    read of tensor values the planner makes, and only for F32 matrices: the checkpoints
    themselves are BF16 or F16."""
    tensor = next((t for t in info.get("dense_tensors", []) if _text_weight_name(t["name"]) == name), None)
    if tensor is None:
        return None
    if tensor["dtype"] in ("BF16", "F16"):
        return 11 if tensor["dtype"] == "BF16" else 14
    if tensor["dtype"] != "F32" or not info.get("path"):
        return None
    key = (_shard_key(info["path"]), tensor["name"])
    if key not in _HALF_FMT:
        where = _shard_index(info["path"]).get(tensor["name"])
        bf16 = f16 = where is not None and (where[2] - where[1]) % 4 == 0
        if bf16:
            try:
                with where[0].open("rb") as stream:
                    stream.seek(where[1])
                    left = where[2] - where[1]
                    while left and (bf16 or f16):
                        data = stream.read(min(left, 1 << 24))
                        if not data:
                            bf16 = f16 = False
                            break
                        words = len(data) // 4
                        # little-endian floats: bytes 0 and 1 of every word are its low half
                        bf16 = bf16 and data[0::4].count(0) == words and data[1::4].count(0) == words
                        if f16:
                            f16 = all(_f32_is_f16(u) for u in struct.unpack(f"<{words}I", data))
                        left -= len(data)
            except OSError:
                bf16 = f16 = False
        _HALF_FMT[key] = 11 if bf16 else 14 if f16 else None
    return _HALF_FMT[key]


def _f32_vk_fmt(info, name):
    """The format an engine uploads its f32 copy of checkpoint tensor `name` in."""
    return (_half_fmt(info, name) if name else None) or 10


def vk_tensor_bytes(fmt, columns, rows, group=0):
    """vkc_fit_tensor: a resident tensor's rows at their padded stride and its scales,
    each range aligned (fmt as the backend numbers them: 10 f32, 11 bf16, 12 fp8 in
    groups, 1 int8 rows, 2 int4 rows, 4 int4 in groups, 7 MXFP4, 13 int8 in groups)."""
    row = {10: 4 * columns, 11: 2 * columns, 14: 2 * columns, 12: columns, 13: columns, 1: columns,
           2: (columns + 1) // 2, 4: (columns + 1) // 2, 7: (columns + 1) // 2}[fmt]
    data = (row + 3) // 4 * 4 * rows
    if fmt in (10, 11, 14):
        scales = 1
    elif fmt in (4, 7, 12, 13):
        scales = rows * -(-columns // group)
    else:
        scales = rows
    return _vk_up(data or 4) + _vk_up(4 * scales)


def vk_buf_bytes(value):
    """vkc_fit_buf: a chain buffer (vkc_buf) of `value` bytes."""
    return _vk_up((max(value, 4) + 3) // 4 * 4)


def _vk_layer_index(name):
    match = re.match(r"(?:model\.)?layers\.(\d+)\.", _text_weight_name(name))
    return int(match[1]) if match else None


def _vk_cap_bytes(env):
    value = (env.get("COLI_VK_DEVICE_CAP_MB") or "").strip()
    try:
        return max(0, int(float(value) * 1048576)) if value else 0
    except ValueError:
        return 0


def _vk_block(cap, default):
    """coli_vk_block_bytes: a pool's block, smaller under COLI_VK_DEVICE_CAP_MB."""
    if not cap:
        return default
    block = 64 << 10
    while block < cap // 4096:
        block <<= 1
    return min(block, default)


def vk_fit_pools(cap=0):
    """vkc_fit_pools: a weight block, a block of each chain pool, the frames' staging."""
    return _vk_block(cap, 256 << 20) + 3 * _vk_block(cap, 64 << 20) + 4 * (4 << 20)


def _vk_free_bytes(env, vulkan):
    """coli_vk_free_bytes as a plan sees it: the cap (the process holds nothing yet),
    else the device's budget (or its device-local heap) less its heaps' usage."""
    cap = _vk_cap_bytes(env)
    if cap:
        return cap
    vulkan = vulkan or {}
    used = sum(heap.get("usage", 0) for heap in vulkan.get("heaps", []) if heap.get("device_local"))
    return max(0, (vulkan.get("budget_bytes") or vulkan.get("device_local_bytes") or 0) - used)


def vk_chain_fit(info, family_id, env=None, vulkan=None):
    """The engine's vkc_fit for this model and device: {"n", "L", "tail", "forced",
    "free", "reserve", "fixed", "layers"}, or None when the chain does not run or the
    family has no layout (N = L then, as before)."""
    env = os.environ if env is None else env
    vulkan = _vk_device(env, vulkan)
    chain, _ = _vk_chain_dense(family_id, env, vulkan)
    layout_of = _VK_CHAIN_LAYOUT.get(family_id)
    layout = layout_of(info, env, vulkan) if chain and layout_of else None
    if layout is None:
        return None
    layers = list(layout.layers)
    count = len(layers)
    free = _vk_free_bytes(env, vulkan)
    try:
        reserve = max(0, int(float(env.get("COLI_VK_TIER_RESERVE_GB") or 1.0) * (1 << 30)))
    except ValueError:
        reserve = 1 << 30
    fixed = layout.fixed + vk_fit_pools(_vk_cap_bytes(env))
    room = max(0, free - reserve)
    forced = (env.get("COLI_VK_CHAIN_LAYERS") or "").strip()
    if forced and forced != "auto":
        match = re.match(r"\s*([+-]?\d+)", forced)
        n = min(max(int(match[1]) if match else 0, 0), count)
        tail = n == count and count > 0
    elif fixed + sum(layers) <= room:
        n, tail = count, fixed + sum(layers) + layout.tail <= room
    else:
        n, used = 0, fixed
        while n < count and used + layers[n] <= room:
            used += layers[n]
            n += 1
        tail = False
    return {"n": n, "L": count, "tail": tail, "forced": bool(forced and forced != "auto"),
            "free": free, "reserve": reserve, "fixed": fixed, "layers": layers}


def _v4_chain_rows(env):
    """deepseek_v4_chain.h v4c_rows: the CPU's prefill block, COLI_VK_CHAIN_ROWS below it."""
    def number(name, default):
        match = re.match(r"\s*([+-]?\d+)", env.get(name) or "")
        return int(match[1]) if match else default
    block = number("V4_PREFILL_CHUNK", 128)
    if block < 1 or block > 128:
        block = 128
    value = env.get("COLI_VK_CHAIN_ROWS") or ""
    rows = number("COLI_VK_CHAIN_ROWS", block) if value.strip() and value.strip() != "auto" else block
    return min(max(rows, 1), block)


def _v4_chain_layout(info, env, vulkan):
    """deepseek_v4_chain.h: v4c_layer_bytes, v4c_fixed_bytes, v4c_tail_bytes."""
    c = info.get("config") or {}
    try:
        L = int(c["num_hidden_layers"])
        ratios = [int(r) for r in c["compress_ratios"][:L]]
        D, H, nh, hd = c["hidden_size"], c.get("hc_mult", 1), c["num_attention_heads"], c["head_dim"]
        rd, QL, og, ol = c["qk_rope_head_dim"], c["q_lora_rank"], c.get("o_groups", 1), c["o_lora_rank"]
        W, inter = c["sliding_window"], c["moe_intermediate_size"]
    except (KeyError, TypeError, ValueError):
        return None
    if len(ratios) < L or L < 1:
        return None
    IH = c.get("index_n_heads") or 0
    IH = IH if IH > 0 else 1
    ID = c.get("index_head_dim") or 0
    ID = ID if ID > 0 else 2
    topk = c.get("index_topk") or 0
    HD, nm, hr = H * D, (2 + H) * H, 2 * H + H * H
    rows = _v4_chain_rows(env)
    layers = [0] * L
    for tensor in info.get("dense_tensors", []):
        layer, shape = _vk_layer_index(tensor["name"]), tensor.get("shape")
        if layer is None or layer >= L or not isinstance(shape, list) or len(shape) != 2:
            continue
        suffix = re.sub(r"^(?:model\.)?layers\.\d+\.", "", _text_weight_name(tensor["name"]))
        out, columns, parts, fmt = shape[0], shape[1], 1, 0
        if tensor["dtype"] == "F8_E4M3":
            fmt = 12
            if suffix == "attn.wo_a.weight":
                parts, out = og, ol
        elif tensor["dtype"] == "BF16" and (suffix.endswith(("compressor.wkv.weight", "compressor.wgate.weight"))
                                            or suffix == "attn.indexer.weights_proj.weight"):
            fmt = 11
        elif tensor["dtype"] == "F32" and suffix in ("hc_attn_fn", "hc_ffn_fn"):
            fmt = 10
        if fmt:
            layers[layer] += parts * vk_tensor_bytes(fmt, columns, out, 128 if fmt == 12 else 0)
    for i, r in enumerate(ratios):
        crows, cproj = (8 if r == 4 else r), (2 if r == 4 else 1) * hd
        state = vk_buf_bytes((W + rows) * hd * 4)
        if r > 0:
            state += vk_buf_bytes(2 * crows * cproj * 4) + vk_buf_bytes(64 * hd * 4)
        if r == 4:
            state += vk_buf_bytes(2 * 8 * 2 * ID * 4) + vk_buf_bytes(64 * ID * 4)
        floats = 2 * D + QL + hd + nh + 2 * (3 + nm)
        if r > 0:
            floats += hd + r * cproj
        if r == 4:
            floats += ID + 8 * ID
        floats += min(rows, W) * hd
        if r > 0:
            floats += (rows // r) * hd + 2 * (crows if r == 4 else min(rows, r)) * cproj
        if r == 4:
            floats += (rows // 4) * ID + 2 * 8 * 2 * ID
        layers[i] += state + 4 * floats
    # v4c_scratch's counting pass at `rows` rows, the context of the window and them
    E = W + rows
    K = max([topk if r == 4 else E // r if r > 0 else 0 for r in ratios] + [0])
    LR = W + (K if K > 0 else 1)
    kinds = 1 + len({r for r in ratios if r > 0 and r != 4})
    rmax = max([1] + ratios)
    taps = 3 if int(c.get("num_nextn_predict_layers") or 0) >= 3 else 1
    r_ = rows
    counts = [r_ * HD, r_ * HD, r_ * nm, r_ * hr, r_ * hr, r_ * D, r_ * D, r_ * D, r_ * QL, r_ * QL, r_ * QL,
              r_ * nh * hd, r_ * hd, r_ * nh * hd, r_ * og * ol, r_ * D, r_ * 2 * hd, r_ * 2 * hd,
              r_ * 2 * ID, r_ * 2 * ID, r_ * IH * ID, r_ * IH, r_ * max(E // 4, 1), kinds * r_ * LR,
              (2 * r_ + rmax) * rd, r_ * D, r_ * inter, r_ * inter, r_ * inter, r_ * D, r_ * D, r_ * D,
              r_ * HD, taps * r_ * HD]
    fixed = sum(4 * (n if n else 1) for n in counts)
    _, dense = _vk_chain_dense("deepseek_v4", env, vulkan)
    tail = 0
    if dense:
        tail = (vk_tensor_bytes(11, D, int(c.get("vocab_size") or 0)) +
                L * vk_tensor_bytes(11, D, int(c.get("n_routed_experts") or 0)))
    return VkChainLayout(layers, fixed, tail)


_VK_CHAIN_LAYOUT["deepseek_v4"] = _v4_chain_layout


# ---- qwen36 (Qwen3.6, Qwen3-Coder, Qwen3.8-27B, Clef's backbone) and olmoe ------------
def _vk_chain_rows(env, default=256):
    """vkc_fit_rows: COLI_VK_CHAIN_ROWS when it is a number, else the engine's block."""
    value = (env.get("COLI_VK_CHAIN_ROWS") or "").strip()
    match = re.match(r"\s*([+-]?\d+)", value)
    if not value or value == "auto" or not match:
        return default
    return min(max(int(match[1]), 1), 65535)


def _vk_kv_block(env):
    match = re.match(r"\s*([+-]?\d+)", env.get("COLI_VK_KV_BLOCK") or "")
    return max(int(match[1]) if match else 64, 1)


def _q36_dense_fmt(env, tag, columns):
    """The format qwen36.c puts a dense matrix on the device in (load_tq, vk_qw_fmt): f32
    with COLI_DENSE_I8=0, f16 with COLI_DENSE_BITS=16, int4 in groups of 64 with
    COLI_DENSE_BITS=4 where COLI_DENSE_INT4 (unset: every tag) names its tag and the
    columns divide by 64, else int8 rows."""
    if (env.get("COLI_DENSE_I8") or "").strip() == "0":
        return 10
    match = re.match(r"\s*([+-]?\d+)", env.get("COLI_DENSE_BITS") or "")
    bits = int(match[1]) if match else 8
    if bits == 16:
        return 14
    if bits == 4 and columns % 64 == 0:
        tags = (env.get("COLI_DENSE_INT4") or "").strip()
        if not tags or tag in re.split(r"[ ,]+", tags):
            return 4
    return 1


# the matrices qwen36's chain multiplies by, and load_tq's tag for each (a dense model's
# MLP loads as the shared expert)
_Q36_CHAIN_TAGS = {"self_attn.q_proj": "attn", "self_attn.k_proj": "attn", "self_attn.v_proj": "attn",
                   "self_attn.o_proj": "attn", "linear_attn.in_proj_qkv": "dnproj",
                   "linear_attn.in_proj_z": "dnproj", "linear_attn.out_proj": "dnout", "mlp.gate": "router",
                   "mlp.shared_expert.gate_proj": "shexp", "mlp.shared_expert.up_proj": "shexp",
                   "mlp.shared_expert.down_proj": "shexp", "mlp.gate_proj": "shexp", "mlp.up_proj": "shexp",
                   "mlp.down_proj": "shexp"}


def _q36_chain_layout(info, env, vulkan):
    """qwen36_chain.h: q36c_fit_layer, q36c_start's fixed bytes and lm_head as the tail,
    from the scanned matrices' shapes and the scalars of qwen36_meta.json (what the engine
    reads; config.json's when the checkpoint has none)."""
    try:
        meta = json.loads((Path(info["path"]) / "qwen36_meta.json").read_text(encoding="utf-8"))
    except (KeyError, OSError, ValueError):
        meta = {}
    c = info.get("config") or {}
    c = c.get("text_config", c)
    try:
        L = int(meta.get("n_layers") or c["num_hidden_layers"])
        D = int(meta.get("hidden") or c["hidden_size"])
        hd = int(meta.get("head_dim") or c["head_dim"])
        kdim = int(meta.get("dn_kdim") or c.get("linear_key_head_dim") or 0)
        convk = int(meta.get("dn_convk") or c.get("linear_conv_kernel_dim") or 0)
    except (KeyError, TypeError, ValueError):
        return None
    types = meta.get("layer_types") or c.get("layer_types")
    if not isinstance(types, list):
        interval = int(c.get("full_attention_interval") or 4)
        types = ["full_attention" if i % interval == interval - 1 else "linear_attention" for i in range(L)]
    if L < 1 or len(types) < L:
        return None
    attn = [t in ("full_attention", "sliding_attention") for t in types[:L]]   # Flint's windowed layers attend too
    rot = int(meta.get("rotary_dim") or 0)
    if rot <= 0:
        factor = float(meta.get("partial_rotary_factor") or c.get("partial_rotary_factor") or 0)
        rot = int(hd * factor + 0.5) if factor > 0 else hd
        rot = min(max(rot + rot % 2, 2), hd)
    # the shapes the engine loads, from the checkpoint
    rows_of, layers, norms = {}, [0] * L, [0] * L
    matrices = []
    for tensor in info.get("dense_tensors", []):
        name, shape = _text_weight_name(tensor["name"]), tensor.get("shape")
        layer, part = _vk_layer_index(name), _layer_component(name)
        if layer is not None and layer < L and part in ("self_attn.q_norm", "self_attn.k_norm"):
            norms[layer] += hd
            continue
        if layer is not None and layer < L and name.endswith(".self_attn.softmax_offset") and isinstance(shape, list) and shape:
            norms[layer] += int(shape[0])                              # Flint: a sink per head, with the norms
            continue
        if not isinstance(shape, list) or len(shape) != 2:
            continue
        if name == "lm_head.weight" or (layer is not None and layer < L and (part in _Q36_CHAIN_TAGS or part in (
                "linear_attn.in_proj_b", "mlp.shared_expert_gate"))):
            rows_of.setdefault(name if layer is None else part, shape)
            matrices.append((layer, part if layer is not None else name, shape))
    def rows(part, default=0):
        return rows_of[part][0] if part in rows_of else default
    E = rows("mlp.gate")
    SI = max(rows("mlp.shared_expert.gate_proj"), rows("mlp.gate_proj"))   # Flint's dense layers: a wider MLP
    vh = rows("linear_attn.in_proj_b")
    conv, vd = rows("linear_attn.in_proj_qkv"), rows("linear_attn.in_proj_z")
    qo, kvo = rows("self_attn.q_proj"), rows("self_attn.k_proj")
    o_in = rows_of["self_attn.o_proj"][1] if "self_attn.o_proj" in rows_of else 0
    vocab = rows("lm_head.weight", int(c.get("vocab_size") or 0))
    vdim = vd // vh if vh else 0
    # COLI_VK_IMPORT (qwen36.c main, vk_qw_tensor): int8 and f16 rows read in place, only
    # their scales on the device; by default for a model without routed experts on a device
    # sharing the CPU's RAM, never while host copies are dropped off a non-integrated one
    kind = (vulkan or {}).get("type")
    flag = _vk_flag(env, "COLI_VK_IMPORT")
    imports = flag != 0 if flag is not None else E == 0 and kind in ("integrated", "cpu")
    if imports and kind != "integrated" and _vk_flag(env, "COLI_VK_DENSE_HOST") == 0:
        imports = False

    def placed(tag, shape):
        out, columns = shape
        fmt = _q36_dense_fmt(env, tag, columns)
        if imports and fmt in (1, 14):
            return _vk_up(4 * (out if fmt == 1 else 1))
        return vk_tensor_bytes(fmt, columns, out, 64 if fmt == 4 else 0)
    head = 0
    for layer, part, shape in matrices:
        if layer is None:
            head = placed("lmhead", shape)
        elif part in _Q36_CHAIN_TAGS:
            layers[layer] += placed(_Q36_CHAIN_TAGS[part], shape)
        elif part == "mlp.shared_expert_gate" and E and SI:
            layers[layer] += vk_tensor_bytes(10, D, 1)                 # the gate row, f32
    for i in range(L):
        floats = 2 * D
        if attn[i]:
            floats += norms[i]
            layers[i] += 2 * vk_buf_bytes(kvo * 3 * _vk_kv_block(env) * 4)   # the K/V mirror at the split's floor
        else:
            floats += conv * convk + 2 * vh + vdim
            layers[i] += vk_tensor_bytes(10, D, 2 * vh)                # the b|a rows, f32
            layers[i] += vk_buf_bytes(vh * kdim * vdim * 4) + vk_buf_bytes(conv * (convk - 1) * 4)
        layers[i] += 4 * floats                                        # its share of the parameters
    # q36c_bufs for the fit's rows, their read-back, the arena's final norm
    r, n_attn = _vk_chain_rows(env), sum(attn)
    counts = [r * D, r * D, r * D, r * qo, r * kvo, r * kvo, r * o_in, r * conv, r * vd, r * 2 * vh, r * conv,
              r * vd, r * D, r * max(E, 1), r * max(SI, 1), r * max(SI, 1), r * max(SI, 1), r * D, r, D, r * D,
              r * max(E, 1), max(n_attn, 1) * 2 * r * kvo, vocab, r * D, r * max(rot, 2), r * D]
    fixed = sum(vk_buf_bytes(4 * max(n, 1)) for n in counts) + vk_buf_bytes(4 * D) + vk_buf_bytes(4)
    return VkChainLayout(layers, fixed, head)


_VK_CHAIN_LAYOUT["qwen36"] = _q36_chain_layout


def _olmoe_chain_layout(info, env, vulkan):
    """olmoe_chain.h olc_fit_start: q, k, v, o and the router as the engine uploads its f32
    copies (bf16 or f16 where exact, _f32_vk_fmt), the K/V mirror at the split's floor, the
    parameters; one chunk's scratch; lm_head the tail."""
    c = info.get("config") or {}
    try:
        L, D, H = int(c["num_hidden_layers"]), int(c["hidden_size"]), int(c["num_attention_heads"])
        E, vocab = int(c["num_experts"]), int(c["vocab_size"])
    except (KeyError, TypeError, ValueError):
        return None
    if L < 1 or H < 1 or D % H:
        return None
    hd = D // H
    layers = []
    for i in range(L):
        p = f"model.layers.{i}."
        layers.append(sum(vk_tensor_bytes(_f32_vk_fmt(info, p + f"self_attn.{x}_proj.weight"), D, D) for x in "qkvo") +
                      vk_tensor_bytes(_f32_vk_fmt(info, p + "mlp.gate.weight"), D, E) +
                      2 * vk_buf_bytes(H * 3 * _vk_kv_block(env) * hd * 4) + 4 * 4 * D)
    r = _vk_chain_rows(env)
    counts = [r * D] * 8 + [r * E, D, r * D, r * E, 2 * r * D, vocab, r * D, r * hd, r * D]
    if (env.get("PILOT") or "").strip() not in ("", "0"):
        counts.append(r * D)   # PILOT's rows after attention
    fixed = sum(vk_buf_bytes(4 * max(n, 1)) for n in counts) + vk_buf_bytes(4 * D) + vk_buf_bytes(4)
    return VkChainLayout(layers, fixed, vk_tensor_bytes(_f32_vk_fmt(info, "lm_head.weight"), D, vocab))


_VK_CHAIN_LAYOUT["olmoe"] = _olmoe_chain_layout


_Q38_CHAIN_MATRICES = frozenset(_Q38_TRUNK_COMPONENTS) | {
    "linear_attn.in_proj_a", "linear_attn.in_proj_b", "ple.key_proj", "ple.value_proj"}


def _q38_env_int(env, name, default):
    """C's atol/atoi: the leading integer, 0 when there is none."""
    value = env.get(name)
    if value is None or not value.strip():
        return default
    match = re.match(r"\s*([+-]?\d+)", value)
    return int(match[1]) if match else 0


def _q38_vk_fmt(tensor, tag, env):
    """q38_vk_fmt: the format a resident matrix goes up in. The trunk's int8 rows (fmt 1)
    when q38_trunk_cpu_int8 quantized it (a trunk component of at least Q38_TRUNK_MIN_KB
    with its float scales, not in Q38_TRUNK_SKIP); else the rows as loaded: bf16 (fmt 11)
    from a BF16 tensor with Q38_NATIVE_BF16, f32 (fmt 10) otherwise."""
    rows, columns = tensor["shape"]
    if tag and env.get("Q38_TRUNK_CPU_INT8") != "0":
        min_kb = _q38_env_int(env, "Q38_TRUNK_MIN_KB", 1024)
        skipped = set((env.get("Q38_TRUNK_SKIP") or "").split(","))
        if min_kb >= 0 and rows * columns + 4 * rows >= min_kb * 1024 and tag not in skipped:
            return 1
    return 11 if tensor["dtype"] == "BF16" and env.get("Q38_NATIVE_BF16") != "0" else 10


def _q38_chain_layout(info, env, vulkan):
    """qwen38_chain.h: q38c_fit_layer, q38c_fit_fixed, q38c_fit_tail. None for a device
    whose memory the plan does not know (no budget, no heap size, no cap) unless N is
    forced: no prediction, the plan as before (every layer and every host copy)."""
    device = vulkan or {}
    known = _vk_cap_bytes(env) or device.get("budget_bytes") or device.get("device_local_bytes")
    if not known and (env.get("COLI_VK_CHAIN_LAYERS") or "").strip() in ("", "auto"):
        return None
    c = info.get("config") or {}
    c = c.get("text_config") or c
    try:
        L, H, vocab = int(c["num_hidden_layers"]), int(c["hidden_size"]), int(c["vocab_size"])
        kinds = [0 if t == "linear_attention" else 1 for t in c["layer_types"]][:L]
        QH, KVH, D = int(c["num_attention_heads"]), int(c["num_key_value_heads"]), int(c["head_dim"])
        IQ, ID = int(c["indexer_n_heads"]), int(c["indexer_head_dim"])
        budget, ratio = int(c["indexer_budget"]), int(c["indexer_compress_ratio"])
        VH, VD = int(c["linear_num_value_heads"]), int(c["linear_value_head_dim"])
        KH, KD, CK = int(c["linear_num_key_heads"]), int(c["linear_key_head_dim"]), int(c["linear_conv_kernel_dim"])
        E, SI = int(c["num_experts"]), int(c["shared_expert_intermediate_size"])
    except (KeyError, TypeError, ValueError):
        return None
    if L < 1 or len(kinds) != L:
        return None
    C, R = int(c.get("hc_count") or 4), int(c.get("hc_lowrank") or 320)
    W = C * H
    rope = c.get("rope_parameters") or {}
    partial = rope.get("partial_rotary_factor", c.get("partial_rotary_factor", 1.0))
    rotary = int(D * float(partial if partial is not None else 1.0))
    ngram, per_ngram = int(c.get("ngram_size") or 3), int(c.get("heads_per_ngram") or 8)
    ple_dim, ple_k = int(c.get("ple_embed_dim") or H), int(c.get("ple_conv_kernel_size") or 4)
    heads = (ngram - 1) * per_ngram
    Ep = max(heads * (ple_dim // heads if heads > 0 else 0), 1)
    ids = c.get("ple_layer_ids") or []
    ple = int(ids[0]) - 1 if ids else -1
    CD = 2 * KH * KD + VH * VD
    rows = _q38_chain_rows(env)
    rows0 = 3 * max(_q38_env_int(env, "COLI_VK_KV_BLOCK", 64), 1)
    kvo = KVH * D
    # each layer's matrices as they go up, and the shared expert's gate (fmt 10, H x 1)
    layers = [vk_tensor_bytes(10, H, 1) for _ in range(L)]
    for tensor in info.get("dense_tensors", []):
        layer, part, shape = _vk_layer_index(tensor["name"]), _layer_component(tensor["name"]), tensor.get("shape")
        if layer is None or layer >= L or part not in _Q38_CHAIN_MATRICES or not isinstance(shape, list) or len(shape) != 2:
            continue
        if part.startswith("ple.") and layer != ple:
            continue
        fmt = _q38_vk_fmt(tensor, _Q38_TRUNK_COMPONENTS.get(part), env)
        layers[layer] += vk_tensor_bytes(fmt, shape[1], shape[0])
    for i in range(L):
        floats = 2 * W
        if kinds[i]:
            floats += 2 * D + 2 * ID
            layers[i] += (2 * vk_buf_bytes(kvo * rows0 * 4) + vk_buf_bytes(ID * rows0 * 4) +
                          vk_buf_bytes(ID * (rows0 // max(ratio, 1) + 1) * 4) + rows * (2 * kvo + ID) * 4)
        else:
            floats += CD * CK + 2 * VH + VD
            layers[i] += 2 * vk_buf_bytes(VH * KD * VD * 4) + 2 * vk_buf_bytes(CD * (CK - 1) * 4)
        if i == ple:
            floats += 3 * W + W * ple_k
            layers[i] += vk_buf_bytes(2 * W * (ple_k - 1) * ngram * 4)
        layers[i] += 4 * floats
    # q38c_bufs' counting pass at `rows` rows, no context yet and no attention layer, the
    # streams' read-back and the final norm
    r, nb, rot = rows, 1, rotary if rotary > 0 else 2
    counts = [r * W, r * W, r * R, r * W, r * H, r * C, r * C, r * H, r * QH * 2 * D, r * kvo, r * kvo,
              r * (IQ + 1) * ID, r * QH * D, r * nb, r * (budget + ratio), r * CD, r * VH * VD, r * 2 * VH,
              r * CD, r * VH * VD, r * E, r * SI, r * SI, r * SI, r * H, r, r * H, r * W, r * H, r * W, r * W,
              r * H, r * E, r * (2 * kvo + ID), 2 * vocab, r * H, r * Ep, r * rot, nb * rot]
    fixed = sum(4 * (n if n else 1) for n in counts) + (rows + 1) * W * 4
    # the tail: the final mixer and lm_head; under Q38_MTP=1 the MTP head's matrices too
    # (the scan leaves its tensors out: its decoder layer has an attention layer's shapes,
    # its two projections are H x H and its mixer the final mixer's)
    tail, head_dtype = 0, "BF16"
    attn_parts = {}
    last_attn = max([i for i in range(L) if kinds[i]] + [-1])
    for tensor in info.get("dense_tensors", []):
        name, shape = _text_weight_name(tensor["name"]), tensor.get("shape")
        if not isinstance(shape, list) or len(shape) != 2:
            continue
        if name == "lm_head.weight":
            head_dtype = tensor["dtype"]
            tail += vk_tensor_bytes(_q38_vk_fmt(tensor, "lmhead", env), shape[1], shape[0])
        elif name in ("model.hyper_connection_mixer.input_mix_weight_down.weight",
                      "model.hyper_connection_mixer.input_mix_weight_up.weight"):
            tail += vk_tensor_bytes(_q38_vk_fmt(tensor, None, env), shape[1], shape[0])
        elif _vk_layer_index(tensor["name"]) == last_attn and _layer_component(tensor["name"]) in _Q38_CHAIN_MATRICES:
            attn_parts[_layer_component(tensor["name"])] = tensor
    if env.get("Q38_MTP") == "1" and int(c.get("mtp_num_hidden_layers") or 0) == 1:
        for part, tensor in attn_parts.items():
            tail += vk_tensor_bytes(_q38_vk_fmt(tensor, _Q38_TRUNK_COMPONENTS.get(part), env),
                                    tensor["shape"][1], tensor["shape"][0])
        for tag, out, cols in (("mtpfce", H, H), ("mtpfch", H, H), ("mtpmixd", R, W), ("mtpmixu", W, R)):
            tensor = {"shape": [out, cols], "dtype": head_dtype}
            tail += vk_tensor_bytes(_q38_vk_fmt(tensor, tag, env), cols, out)
    return VkChainLayout(layers, fixed, tail)


def _q38_chain_rows(env):
    """vkc_fit_rows(256): COLI_VK_CHAIN_ROWS when it is a number, else 256."""
    value = (env.get("COLI_VK_CHAIN_ROWS") or "").strip()
    if not value or value == "auto":
        return 256
    return min(max(_q38_env_int(env, "COLI_VK_CHAIN_ROWS", 256), 1), 65535)


_VK_CHAIN_LAYOUT["qwen38"] = _q38_chain_layout


def _glm53_rows_cap(env):
    """glm53_chain.h g53c_rows_cap: the most rows a step of the chain takes, COLI_VK_CHAIN_ROWS
    (not "auto"), else COLI_VK_CHAIN_ROWS_MAX, else 8192, within 1..65535 (atoi's reading)."""
    rows = (env.get("COLI_VK_CHAIN_ROWS") or "").strip()
    value = rows if rows and rows != "auto" else (env.get("COLI_VK_CHAIN_ROWS_MAX") or "").strip()
    if not value:
        return 8192
    match = re.match(r"\s*([+-]?\d+)", value)
    return min(max(int(match[1]) if match else 0, 1), 65535)


def _glm53_chain_layout(info, env, vulkan):
    """glm53_chain.h g53c_fit_plan: each layer's device bytes (the mHC mixes in f32, its
    matrices at GLM53_BITS as quantize_loaded leaves them (32: f32, uploaded as bf16 or f16 where
    exact, _f32_vk_fmt), an int4 container's as it is,
    the absorbed kv_b halves, its share of the parameter arena, a KDA layer's state and
    window, an MLA layer's caches at their first 256 positions), the scratch of one prompt
    chunk at GLM53_MAXT and the head."""
    config = info.get("config") or {}
    c = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    try:
        L, D, V = int(c["num_hidden_layers"]), int(c["hidden_size"]), int(c["vocab_size"])
        H = int(c.get("hc_mult") or 1)
        linear = c["linear_attn_config"]
        kh, kd, ck = int(linear["num_heads"]), int(linear["head_dim"]), int(linear["short_conv_kernel_size"])
        nh, ql, kvl = int(c["num_attention_heads"]), int(c["q_lora_rank"]), int(c["kv_lora_rank"])
        qn, qr, vh = int(c["qk_nope_head_dim"]), int(c.get("qk_rope_head_dim") or 0), int(c["v_head_dim"])
        di, mi, ns = int(c["intermediate_size"]), int(c["moe_intermediate_size"]), int(c.get("n_shared_experts") or 1)
        kinds = list(c["layer_types"])[:L]
    except (KeyError, TypeError, ValueError):
        return None
    if len(kinds) < L or L < 1:
        return None
    IH, ID = int(c.get("index_n_heads") or 0), int(c.get("index_head_dim") or 0)
    pool, topk = int(c.get("index_kpool") or 1), int(c.get("index_topk") or 0)
    full = ["linear" not in str(k) for k in kinds]
    if c.get("first_k_dense_replace") is not None:
        first_dense = int(c["first_k_dense_replace"])
    else:
        mlp = c.get("mlp_layer_types") or []
        first_dense = next((i for i, k in enumerate(mlp) if "sparse" in str(k)), len(mlp))
    setting = re.match(r"\s*([+-]?\d+)", env.get("GLM53_BITS", "4"))
    bits = int(setting[1]) if setting else 4
    packed = {_text_weight_name(t["name"]) for t in info.get("dense_tensors", []) if t.get("dtype") in ("U8", "I8")}
    P, nm, HD = kh * kd, (2 + H) * H, H * D

    def mat(rows, columns, name=None, source=None):
        # source: the checkpoint tensor an f32 matrix's values come from (kv_b's absorbed
        # halves are a reordering of kv_b): bf16 on the device where exact
        if name is not None and name in packed:
            return vk_tensor_bytes(4, columns, rows, 64)
        if bits == 32:
            return vk_tensor_bytes(_f32_vk_fmt(info, source or name), columns, rows)
        if bits == 4 and columns % 64 == 0:
            return vk_tensor_bytes(4, columns, rows, 64)
        return vk_tensor_bytes(1, columns, rows)
    layers = []
    for i in range(L):
        p = f"model.layers.{i}."
        size = 2 * vk_tensor_bytes(10, HD, nm)
        if full[i]:
            a = p + "self_attn."
            size += (mat(ql, D, a + "q_a_proj.weight") + mat(nh * (qn + qr), ql, a + "q_b_proj.weight") +
                     mat(kvl + qr, D, a + "kv_a_proj_with_mqa.weight") +
                     mat(nh * kvl, qn, source=a + "kv_b_proj.weight") + mat(nh * vh, kvl, source=a + "kv_b_proj.weight") +
                     mat(D, nh * vh, a + "o_proj.weight") + mat(IH * ID, ql, a + "indexer.wq_b.weight") +
                     mat(ID, D, a + "indexer.wk.weight") + mat(IH, D, a + "indexer.weights_proj.weight") +
                     mat(ID, D, a + "indexer.index_kpool_compress_gate"))
            floats = 2 * D + 2 * (3 + nm) + ql + kvl + 2 * ID + pool * ID
            # g53c_fit's mirror: 256 rows, or planned (COLI_KV_PLAN, on) a serve slot's whole context
            # (GLM53_MAXT, 8192), its latent rows at most 32768 (glm53_chain.h)
            ctx0 = 256
            if str(env.get("COLI_KV_PLAN", "1"))[:1] != "0":
                try:
                    ctx0 = max(64, int(env.get("GLM53_MAXT") or 8192))
                except ValueError:
                    ctx0 = 8192
            cap0 = min(ctx0, 32768)
            # the latent in float16 (COLI_VK_KV16, on; g53c_lat16_want), the index keys and gates float32,
            # those for a window of two pools past a step's most rows (COLI_VK_IDX_WINDOW, on; g53c_icap),
            # the whole context where that is no bigger
            lat = 2 if str(env.get("COLI_VK_KV16", "1"))[:1] != "0" and kvl % 2 == 0 else 4
            icap = ctx0
            if str(env.get("COLI_VK_IDX_WINDOW", "1"))[:1] != "0":
                icap = min(ctx0, 2 * pool + _glm53_rows_cap(env))
            size += (vk_buf_bytes(cap0 * kvl * lat) + 2 * vk_buf_bytes(icap * ID * 4) +
                     vk_buf_bytes((ctx0 // pool + 1) * ID * 4))
        else:
            a = p + "self_attn."
            size += (mat(P, D, a + "q_proj.weight") + mat(P, D, a + "k_proj.weight") + mat(P, D, a + "v_proj.weight") +
                     mat(D, P, a + "o_proj.weight") + mat(kd, D, a + "g_a_proj.weight") + mat(P, kd, a + "g_b_proj.weight") +
                     mat(kd, D, a + "f_a_proj.weight") + mat(P, kd, a + "f_b_proj.weight") + mat(kh, D, a + "b_proj.weight"))
            floats = 2 * D + 2 * (3 + nm) + 3 * P * ck + kh + P + kd
            size += vk_buf_bytes(3 * P * ck * 4) + vk_buf_bytes(kh * kd * kd * 4)
        m = p + ("mlp." if i < first_dense else "mlp.shared_experts.")
        inner = di if i < first_dense else mi * ns
        size += mat(inner, D, m + "gate_proj.weight") + mat(inner, D, m + "up_proj.weight") + mat(D, inner, m + "down_proj.weight")
        layers.append(size + 4 * floats)
    # g53c_scratch's counting pass for one chunk (every layer's new rows down) and the MLA
    # scratch, at vkc_fit_rows(128) rows and a serve slot's context
    value = (env.get("COLI_VK_CHAIN_ROWS") or "").strip()
    match = re.match(r"([+-]?\d+)", value) if value and value != "auto" else None
    r = min(max(int(match[1]), 1), 65535) if match else 128
    match = re.match(r"\s*([+-]?\d+)", env.get("GLM53_MAXT") or "")
    ctx = max(int(match[1]) if match else 8192, 64)
    wide = max(di, mi)
    width = topk + pool - 1 if c.get("index_kpool_always_select_tail") else topk
    counts = [r * HD, r * HD, r * D, r * D, r * D, r * nm, r * (2 * H + H * H), r * wide, r * wide, r * wide, r * D,
              r * D, L * r * (kvl + 2 * ID), r * HD, r * D]
    if P > 0:
        counts += [3 * r * P, 3 * r * P, r * P, r * kh, r * P, r * kd, r * P]
    if any(full):
        counts += [r * ID, r * IH * ID, r * IH, r * ID, r * (ctx // pool + 1), r * (1 + width)]
        counts += [r * ql, r * nh * qn, r * kvl, r * nh * kvl, r * nh * kvl, r * nh * vh]
    fixed = sum(vk_buf_bytes(4 * (n if n else 1)) for n in counts) + vk_buf_bytes(4)
    tail = 0 if c.get("tie_word_embeddings") else mat(V, D, "lm_head.weight")
    return VkChainLayout(layers, fixed, tail)


_VK_CHAIN_LAYOUT["glm53"] = _glm53_chain_layout


def _vk_rows(env, default):
    """vkc_fit_rows(default): COLI_VK_CHAIN_ROWS when a number, else the engine's block."""
    value = (env.get("COLI_VK_CHAIN_ROWS") or "").strip()
    if not value or value == "auto":
        return default
    match = re.match(r"\s*([+-]?\d+)", value)
    rows = int(match[1]) if match else 0
    return min(max(rows, 1), 65535)


def _v41_chain_layout(info, env, vulkan):
    """deepseek_v41_chain.h: v41c_layer_bytes, v41c_fixed_bytes, v41c_tail_bytes, with the
    device-only placement's extra matrices when COLI_VK_DENSE_HOST may drop the host copies
    (v41c_fit_now runs at v41_dho_open then)."""
    root = info.get("config") or {}
    c = root.get("text_config") or root
    try:
        L = int(c.get("n_layers") or c["num_hidden_layers"])
        D = int(c.get("dim") or c["hidden_size"])
        nh = int(c.get("n_heads") or c["num_attention_heads"])
        hd, QL, ol = int(c["head_dim"]), int(c["q_lora_rank"]), int(c["o_lora_rank"])
        og = int(c.get("o_groups") or 1)
        inter = int(c.get("moe_inter_dim") or c["moe_intermediate_size"])
        rd = int(c.get("rope_head_dim") or c["qk_rope_head_dim"])
        W = int(c.get("window_size") or c.get("sliding_window") or 128)
        ratios = [int(r) for r in c["compress_ratios"][:L]]
    except (KeyError, TypeError, ValueError):
        return None
    if L < 1 or len(ratios) < L or og < 1:
        return None
    H = int(c.get("hc_mult") or 1)
    IH0, ID0 = int(c.get("index_n_heads") or 0), int(c.get("index_head_dim") or 0)
    K = max(int(c.get("index_topk") or 0), 0)
    kv_source = set(c.get("kv_source_layers") or c.get("kv_source_layer_ids") or [])
    index_source = set(c.get("index_source_layers") or c.get("index_source_layer_ids") or [])
    targets = len(c.get("dspark_target_layer_ids") or [])
    maxpos = int(c.get("max_seq_len") or c.get("max_position_embeddings") or 4096)
    match = re.match(r"\s*([+-]?\d+)", env.get("CTX") or "")
    if match and 2 <= int(match[1]) < maxpos:
        maxpos = int(match[1])
    nm, hr, HD = (2 + H) * H, 2 * H + H * H, H * D
    # the engram tables (a sidecar the scan does not read): the layers whose wkv is there
    engram = {}
    for tensor in info.get("dense_tensors", []):
        name = _text_weight_name(tensor["name"])
        found = re.fullmatch(r"layers\.(\d+)\.engram\.wkv\.weight", name)
        if found and isinstance(tensor.get("shape"), list) and len(tensor["shape"]) == 2:
            engram[int(found[1])] = tensor["shape"]
    host = _vk_flag(env, "COLI_VK_DENSE_HOST")
    dho = host is None or host == 0
    prefill = _vk_flag(env, "COLI_VK_CHAIN") == 2
    views = prefill and dho
    rows = _vk_rows(env, 512)
    ring = _vk_rows(env, 512)

    def t(fmt, columns, out):
        return vk_tensor_bytes(fmt, columns, out, 32 if fmt == 12 else 0)
    layers = []
    for i in range(L):
        r = ratios[i]
        b = 2 * t(10, HD, nm) + t(12, D, QL) + t(12, QL, nh * hd) + t(12, D, hd)
        b += t(12, nh * hd // og, og * ol) + (og * t(12, nh * hd // og, ol) if views else 0)
        b += t(12, og * ol, D) + 2 * t(12, D, inter) + t(12, inter, D)
        if i in kv_source:
            b += t(11, D, hd) + (t(11, D, hd) if r > 1 else 0) + t(11, hd, ID0)
        if i in index_source and (r > 0 or dho):
            b += t(12, QL, IH0 * ID0) + t(11, D, IH0)
        if i in engram:
            b += t(12, engram[i][1], engram[i][0])
        b += vk_buf_bytes((W + ring) * hd * 4)
        floats = 2 * D + QL + hd + nh + 2 * (3 + nm)
        if i in kv_source and r > 0:
            first = min(64, max(maxpos // r, 1))
            if r > 1:
                b += vk_buf_bytes(2 * r * hd * 4)
            b += vk_buf_bytes(first * hd * 4) + vk_buf_bytes(first * ID0 * 4)
            floats += hd + ID0 + (rows // r) * (hd + ID0) + (2 * r * hd if r > 1 else 0)
        if i in engram:
            floats += 2 * H * D
        floats += min(rows, W) * hd
        layers.append(b + 4 * floats)
    # v41c_scratch's counting pass at `rows` rows, the context of the window and them
    IH, ID = IH0 if IH0 > 0 else 1, ID0 if ID0 > 0 else 1
    rmax = max([1] + [ratios[i] for i in kv_source if i < L])
    ew = next(iter(engram.values()))[1] if engram else 1
    T = targets if targets > 0 else 1
    wcap, n = W + rows, rows
    counts = [n * HD, n * HD, n * nm, n * hr, n * hr, n * D, n * D, n * QL, n * QL, n * nh * hd, n * hd,
              n * nh * hd, n * og * ol, n * D, n * hd, n * hd, n * IH * ID, n * IH, n * wcap, n * wcap,
              n * (W + K), (n + rmax) * 2 * rd, n * ew, n * D * (H + 1), n * inter, n * inter, n * inter,
              n * D, n * D, n * T * D, n * HD, n * hr, n * D]
    fixed = sum(4 * (x if x else 1) for x in counts)
    _, dense = _vk_chain_dense("deepseek_v41", env, vulkan)
    tail = 0
    if dense:
        tail = t(11, D, int(c.get("vocab_size") or 0)) + L * t(11, D, int(c.get("n_routed_experts") or 0))
        if prefill and not dho:
            tail += L * og * t(12, nh * hd // og, ol)
    return VkChainLayout(layers, fixed, tail)


def _k3_vk_fmt(tensors, name, out, columns, bits, explicit):
    """kimi_k3.c w_load as the device takes the result (k3_vk_fmt): (fmt, group)."""
    tensor = tensors.get(name)
    if tensor is not None and tensor["dtype"] == "U8":   # a repacked container: its own bits
        if tensor["size"] == out * columns:
            return (4, 64) if explicit and bits == 4 and columns % 64 == 0 else (1, 0)
        return (4, 64)
    if bits >= 32:
        return (10, 0)
    if bits <= 4 and columns % 64 == 0:
        return (4, 64)
    return (1, 0)


def _k3_chain_layout(info, env, vulkan):
    """kimi_k3_chain.h: k3c_layer_bytes, k3c_fixed_bytes, the head as the tail."""
    root = info.get("config") or {}
    c = root.get("text_config") or root
    la = c.get("linear_attn_config") or {}
    try:
        L, D, vocab = int(c["num_hidden_layers"]), int(c["hidden_size"]), int(c["vocab_size"])
        first_dense, dense_inter = int(c["first_k_dense_replace"]), int(c["intermediate_size"])
        nh, QL, KL = int(c["num_attention_heads"]), int(c["q_lora_rank"]), int(c["kv_lora_rank"])
        nope, R, V = int(c["qk_nope_head_dim"]), int(c["qk_rope_head_dim"]), int(c["v_head_dim"])
        E, inter, LT = int(c["num_experts"]), int(c["moe_intermediate_size"]), int(c["routed_expert_hidden_size"])
        shared, res_bs = int(c["num_shared_experts"]), int(c["attn_res_block_size"])
        heads, hd, conv = int(la["num_heads"]), int(la["head_dim"]), int(la["short_conv_kernel_size"])
        kda = {int(v) - 1 for v in la["kda_layers"]}
    except (KeyError, TypeError, ValueError):
        return None
    if L < 1 or res_bs < 1:
        return None
    P = heads * hd

    def number(name, default):
        match = re.match(r"\s*([+-]?\d+)", env.get(name) or "")
        return int(match[1]) if match else default
    explicit = (env.get("K3_BITS") is not None)
    bits, mbits, hbits = number("K3_BITS", 4), number("K3_MLA_BITS", 8), number("K3_HEAD_BITS", 8)
    tensors = {_text_weight_name(tensor["name"]): tensor for tensor in info.get("dense_tensors", [])}

    def w(name, out, columns, b):
        fmt, group = _k3_vk_fmt(tensors, name, out, columns, b, explicit)
        if fmt == 10:   # an f32 W goes up as bf16 or f16 where exact (k3_vk_ensure)
            fmt = _f32_vk_fmt(info, name)
        return vk_tensor_bytes(fmt, columns, out, group)
    rows = _vk_rows(env, 256)
    layers = []
    for i in range(L):
        p = f"model.layers.{i}."
        b, floats = 0, 4 * D
        if i in kda:
            for part in ("q", "k", "v", "g"):
                b += w(p + f"self_attn.{part}_proj.weight", P, D, bits)
            b += w(p + "self_attn.o_proj.weight", D, P, bits)
            a = p + "self_attn."
            b += (vk_tensor_bytes(_f32_vk_fmt(info, a + "f_a_proj.weight"), D, hd) +
                  vk_tensor_bytes(_f32_vk_fmt(info, a + "f_b_proj.weight"), hd, P) +
                  vk_tensor_bytes(_f32_vk_fmt(info, a + "b_proj.weight"), D, heads))
            b += vk_buf_bytes(3 * P * conv * 4) + vk_buf_bytes(heads * hd * hd * 4)
            floats += 3 * P * conv + heads + P + hd
        else:
            b += (w(p + "self_attn.q_a_proj.weight", QL, D, mbits) +
                  w(p + "self_attn.q_b_proj.weight", nh * (nope + R), QL, mbits) +
                  w(p + "self_attn.kv_a_proj_with_mqa.weight", KL + R, D, mbits) +
                  w(p + "self_attn.kv_b_proj.weight", nh * (nope + V), KL, mbits) +
                  w(p + "self_attn.o_proj.weight", D, nh * V, mbits) +
                  w(p + "self_attn.g_proj.weight", nh * V, D, mbits))
            b += vk_buf_bytes(rows * KL * 4) + (vk_buf_bytes(rows * R * 4) if R > 0 else 0)
            floats += QL + KL + rows * (KL + R)
        if i >= first_dense:
            moe, si = p + "block_sparse_moe.", inter * shared
            b += vk_tensor_bytes(_f32_vk_fmt(info, moe + "gate.weight"), D, E)
            b += (w(moe + "routed_expert_down_proj.weight", LT, D, bits) + w(moe + "routed_expert_up_proj.weight", D, LT, bits) +
                  w(moe + "shared_experts.gate_proj.weight", si, D, bits) + w(moe + "shared_experts.up_proj.weight", si, D, bits) +
                  w(moe + "shared_experts.down_proj.weight", D, si, bits))
            floats += LT
        else:
            b += (w(p + "mlp.gate_proj.weight", dense_inter, D, bits) + w(p + "mlp.up_proj.weight", dense_inter, D, bits) +
                  w(p + "mlp.down_proj.weight", D, dense_inter, bits))
        layers.append(b + 4 * floats)
    # k3c_scratch's counting pass at `rows` rows, the MLA scratch as k3c_chunk_rows counts
    # it, and the output mix's parameters
    nbmax = (L + res_bs - 1) // res_bs
    MI = max(inter * shared, dense_inter)
    n = rows
    counts = [n * D, n * nbmax * D, n * D, n * D, n * D, 3 * n * P, n * 3 * P, n * hd, n * P, n * heads, n * P, n * P,
              n * nh * V, n * E, n * LT, n * MI, n * MI, n * MI, n * D, n * LT, n * D, n * D, n * E, n * LT,
              n * (KL + R), n * D, vocab, n * LT]
    fixed = sum(4 * (x if x else 1) for x in counts) + (4 * n * R if R > 0 else 0)
    if any(i not in kda for i in range(L)):
        fixed += 4 * n * (QL + nh * (nope + R) + (KL + R) + 2 * nh * KL + nh * V)
    fixed += 8 * D
    tail = w("lm_head.weight", vocab, D, hbits)
    return VkChainLayout(layers, fixed, tail)


_VK_CHAIN_LAYOUT["deepseek_v41"] = _v41_chain_layout
_VK_CHAIN_LAYOUT["kimi"] = _k3_chain_layout


def _env_number(env, name, default):
    match = re.match(r"\s*([+-]?\d+)", env.get(name) or "")
    return int(match[1]) if match else default


def _vk_fit_rows(env, default):
    """vkc_fit_rows: COLI_VK_CHAIN_ROWS when it is a number, else the engine's block."""
    value = (env.get("COLI_VK_CHAIN_ROWS") or "").strip()
    if value and value != "auto":
        return min(max(_env_number(env, "COLI_VK_CHAIN_ROWS", 1), 1), 65535)
    return max(default, 1)


def _inkling_chain_layout(info, env, vulkan):
    """inkling_chain.h inkc_fit_start: each layer's matrices in the form inkling.c holds
    them (f32 fmt 10, bf16 fmt 11, the dense-int4g64 container's int8 fmt 1 and int4-g64
    fmt 4), the router's f32 copy, its share of the parameter arena, its convolution rings
    and its K/V mirror at the window's rows; fixed, inkc_bufs at vkc_fit_rows(256) rows,
    the residual's read-back and the final norm; the tail, lm_head."""
    root = info.get("config") or {}
    c = root.get("text_config") or root
    try:
        D, L = int(c.get("hidden_size", 6144)), int(c.get("num_hidden_layers", 66))
        heads, kvh, hd = int(c.get("num_attention_heads", 64)), int(c.get("num_key_value_heads", 8)), int(c.get("head_dim", 128))
        sheads = int(c.get("swa_num_attention_heads", heads))
        skvh, shd = int(c.get("swa_num_key_value_heads", 16)), int(c.get("swa_head_dim", hd))
        window, dr, ext = int(c.get("sliding_window_size", 512)), int(c.get("d_rel", 16)), int(c.get("rel_extent", 1024))
        taps = int(c.get("sconv_kernel_size", c.get("conv_kernel_size", 4)))
        E, ns = int(c.get("n_routed_experts", 256)), int(c.get("n_shared_experts", 2))
        vocab = int(c.get("vocab_size", 201024))
        unpad = int(c.get("unpadded_vocab_size", vocab))
        if "dense_intermediate_size" in c:
            dense_inter, inter = int(c["dense_intermediate_size"]), int(c.get("intermediate_size", 3072))
        else:
            dense_inter, inter = int(c.get("intermediate_size", 24576)), int(c.get("moe_intermediate_size", 3072))
    except (TypeError, ValueError):
        return None
    if L < 1:
        return None
    types, ids = c.get("layer_types"), c.get("local_layer_ids")
    local = []
    for i in range(L):
        kind = types[i] if isinstance(types, list) and i < len(types) and isinstance(types[i], str) else None
        if kind is not None:
            local.append(kind == "hybrid_sliding")
        elif isinstance(ids, list):
            local.append(i in ids)
        else:
            local.append((i + 1) % 6 != 0)
    mlp, first_dense = c.get("mlp_layer_types"), int(c.get("dense_mlp_idx", 0) or 0)
    sparse = [(mlp[i] == "sparse") if isinstance(mlp, list) and i < len(mlp) and isinstance(mlp[i], str)
              else i >= first_dense for i in range(L)]
    # the dense-int4g64 container beside the snapshot (load_w_quant): a byte tensor (U8 or
    # I8) with its .qs scales replaces the original, int8 rows when it has as many bytes as
    # the original has weights and few scales, int4-g64 when about half as many; any other
    # geometry keeps the original
    container = {}
    sidecar = Path(info.get("path") or ".") / "dense-int4g64"
    for shard in sorted(sidecar.glob("*.safetensors")) if sidecar.is_dir() else []:
        try:
            for name, size, dtype, _ in _tensor_sizes(shard, with_shape=True):
                container[name] = (size, dtype)
        except (OSError, ValueError):
            return None
    main = {}
    for t in info.get("dense_tensors", []):
        numel = 1
        for n in t.get("shape") or [0]:
            numel *= n
        main[t["name"]] = (t["dtype"], numel)

    def form(name):
        dtype, numel = main.get(name, (None, 0))
        q, s = container.get(name), container.get(name + ".qs")
        if q and s and q[1] in ("U8", "I8"):
            scales = s[0] // 4
            if q[0] == numel and scales * 64 < q[0]:
                return 1, 0
            if numel <= 2 * q[0] <= numel + 2 * scales:
                return 4, 64
        return {"F32": (10, 0), "F16": (10, 0), "BF16": (11, 0)}.get(dtype)

    layers = []
    for i in range(L):
        H, KV, d = (sheads, skvh, shd) if local[i] else (heads, kvh, hd)
        kvo, p = KV * d, f"model.layers.{i}."
        mats = [("self_attn.q_proj.weight", D, H * d), ("self_attn.k_proj.weight", D, kvo),
                ("self_attn.v_proj.weight", D, kvo), ("self_attn.r_proj.weight", D, H * dr),
                ("self_attn.o_proj.weight", H * d, D)]
        if not sparse[i]:
            mats += [("mlp.gate_proj.weight", D, dense_inter), ("mlp.up_proj.weight", D, dense_inter),
                     ("mlp.down_proj.weight", dense_inter, D)]
        total = 0
        for suffix, columns, rows in mats:
            f = form(p + suffix)
            if f is None:
                return None   # a form the shaders do not take: the chain declines, N = L as before
            total += vk_tensor_bytes(f[0], columns, rows, f[1])
        if sparse[i]:
            total += vk_tensor_bytes(_f32_vk_fmt(info, p + "mlp.gate.weight"), D, E + ns)   # the router's f32 copy
            for suffix, columns, rows in (("mlp.shared_experts.gate_proj", D, inter),
                                          ("mlp.shared_experts.up_proj", D, inter),
                                          ("mlp.shared_experts.down_proj", inter, D)):
                f = form(p + suffix)
                if f is None:
                    return None
                total += ns * vk_tensor_bytes(f[0], columns, rows, f[1])
        total += 4 * (2 * D + 2 * d + dr * (window if local[i] else ext) + 2 * kvo * taps + 2 * D * taps)
        for bank in range(4):
            cells = (kvo if bank < 2 else D) * (taps - 1)
            total += vk_buf_bytes(4 * max(cells, 1)) + 4 * cells
        total += 2 * vk_buf_bytes(4 * KV * max(window, 1) * d)
        layers.append(total)
    # inkc_bufs at R rows: the scratch's geometry over every layer and the frames (a MoE
    # layer ends one)
    R = _vk_fit_rows(env, 256)
    kvo_max = max((skvh * shd if local[i] else kvh * hd) for i in range(L))
    qo_max = max((sheads * shd if local[i] else heads * hd) for i in range(L))
    ro_max = max((sheads if local[i] else heads) * dr for i in range(L))
    mi_max = max((inter if sparse[i] else dense_inter) for i in range(L))
    nslot, frame = 0, 0
    for i in range(L):
        frame += 1
        nslot = max(nslot, frame)
        if sparse[i]:
            frame = 0
    nsl, ET = max(ns, 1), E + ns
    vs = (R * kvo_max + 63) & ~63
    counts = [R * D, R * D, R * D, R * qo_max, vs + R * kvo_max, R * ro_max, R * qo_max, R * D, R * ET,
              R * mi_max, R * mi_max, nsl * R * D, R * D, D, R * D, R * ET, nslot * 2 * R * kvo_max, 0,
              unpad, R * D, nsl * R, 2 * R]
    fixed = sum(vk_buf_bytes(4 * max(n, 1)) for n in counts) + vk_buf_bytes(4 * R * D) + vk_buf_bytes(4 * D)
    head = form("lm_head.weight")
    if head is None:
        return None
    return VkChainLayout(layers, fixed, vk_tensor_bytes(head[0], D, unpad, head[1]))


_VK_CHAIN_LAYOUT["inkling"] = _inkling_chain_layout


# the tower's matrices vk_dense_upload places (mimo_vision.h): the patch embedding (a
# Conv3d read as a Linear over the flattened patch), each block's, the merger's two
_MIMO_TOWER = re.compile(r"visual\.(?:patch_embed\.proj|blocks\.\d+\.(?:attn\.(?:qkv|proj)|mlp\.(?:gate|up|down)_proj)"
                         r"|merger\.mlp\.[02])\.weight")


def _mimo_chain_layout(info, env, vulkan):
    """mimo.c mc_fit_start: each layer's matrices in their MIMO_DENSE_BITS form (0: the
    release's FP8 with 128-column block scales, fmt 12, and BF16, fmt 11; 8: int8 rows,
    fmt 1; 32: f32, fmt 10), its K/V mirror at the size the chain allocates (a sliding
    layer's ring, a full layer's context or COLI_VK_KV_DEVICE_ROWS when that is fewer) and
    its norms and sink logits; fixed, mc_scratch at vkc_fit_rows(MIMO_CHUNK) rows and the
    final norm; the tail, the head (and the vision tower the per-matrix path takes)."""
    c = info.get("config") or {}
    try:
        L, H, V = int(c["num_hidden_layers"]), int(c["hidden_size"]), int(c["vocab_size"])
        dense_inter = int(c.get("intermediate_size") or 0)
        heads = [int(c["num_attention_heads"]), 0]
        kvh = [int(c["num_key_value_heads"]), 0]
        hd = [int(c["head_dim"]), 0]
        vd = [int(c.get("v_head_dim", hd[0])), 0]
        heads[1] = int(c.get("swa_num_attention_heads", heads[0]))
        kvh[1] = int(c.get("swa_num_key_value_heads", kvh[0]))
        hd[1] = int(c.get("swa_head_dim", hd[0]))
        vd[1] = int(c.get("swa_v_head_dim", vd[0]))
        window = int(c.get("sliding_window") or 0)
        prf = float(c.get("partial_rotary_factor", 1.0))
        max_pos = int(c.get("max_position_embeddings", 32768))
    except (KeyError, TypeError, ValueError):
        return None
    if L < 1 or max(hd + vd) > 256:
        return None
    pattern, freq = c.get("hybrid_layer_pattern"), c.get("moe_layer_freq")
    if not isinstance(pattern, list) or not isinstance(freq, list) or len(pattern) < L or len(freq) < L:
        return None
    swa = [pattern[i] == 1 for i in range(L)]
    moe = [freq[i] != 0 for i in range(L)]
    sink = [bool(c.get("add_full_attention_sink_bias")), bool(c.get("add_swa_attention_sink_bias"))]
    bits = _env_number(env, "MIMO_DENSE_BITS", 0)

    def size(fmt_native, columns, rows):
        if bits == 32:
            return vk_tensor_bytes(10, columns, rows)
        if bits == 8:
            return vk_tensor_bytes(1, columns, rows)
        return vk_tensor_bytes(fmt_native, columns, rows, 128 if fmt_native == 12 else 0)

    text = env.get("MIMO_CTX") or env.get("CTX") or ""   # mimo.c: MIMO_CTX, else CTX, else 8192
    ctx = _env_number({"v": text}, "v", 0) if text else 8192
    ctx = max(16, min(ctx, max_pos))
    forced = _env_number(env, "COLI_VK_KV_DEVICE_ROWS", 0)
    layers = []
    for i in range(L):
        k = 1 if swa[i] else 0
        kd, vdd, qd = kvh[k] * hd[k], kvh[k] * vd[k], heads[k] * hd[k]
        total = size(12, H, qd + kd + vdd) + size(11, heads[k] * vd[k], H)
        if not moe[i]:
            total += 2 * size(12, H, dense_inter) + size(12, dense_inter, H)
        rows = min(window, ctx) if swa[i] and window > 0 else ctx
        if not swa[i] and 0 < forced < rows:
            rows = forced
        total += vk_buf_bytes(4 * rows * kd) + vk_buf_bytes(4 * rows * vdd)
        total += 4 * (2 * H + (heads[k] if sink[k] else 0))
        layers.append(total)
    # mc_scratch at R rows, one row of logits
    R = _vk_fit_rows(env, _env_number(env, "MIMO_CHUNK", 64) if _env_number(env, "MIMO_CHUNK", 0) > 0 else 64)
    geo = []
    for i in range(L):
        k = 1 if swa[i] else 0
        rows = min(window, ctx) if swa[i] and window > 0 else ctx
        geo.append((swa[i], kvh[k] * hd[k], kvh[k] * vd[k], heads[k] * hd[k], heads[k] * vd[k], rows))
    rw = max(qd + kd + vdd for _, kd, vdd, qd, _, _ in geo)
    kdm = max(g[1] for g in geo)
    vdm = max(g[2] for g in geo)
    ctxw = max(g[4] for g in geo)
    kvd = sum((rows if s and rows < R else R) * (kd + vdd) for s, kd, vdd, _, _, rows in geo)
    rope = [int(hd[0] * prf) // 2 * 2, int(hd[1] * prf) // 2 * 2]
    counts = [R * H, R * H, R * H, R * rw, R * kdm, R * vdm, R * ctxw, H, R * H, kvd, V, R * H,
              R * 2 * (rope[0] // 2 + rope[1] // 2)]
    windowed = [g for g in geo if g[0]]
    if windowed:
        win = max(g[5] for g in windowed) - 1
        counts += [(win + R) * max(g[1] for g in windowed), (win + R) * max(g[2] for g in windowed)]
    if not all(moe):
        counts += [R * dense_inter, R * dense_inter]
    fixed = sum(vk_buf_bytes(4 * max(n, 1)) for n in counts) + vk_buf_bytes(4 * H)
    tail = size(11, H, V)
    _, dense = _vk_chain_dense("mimo", env, vulkan)
    if dense:   # the vision tower, on the device through the per-matrix path
        for tensor in info.get("dense_tensors", []):
            shape = tensor.get("shape")
            if _MIMO_TOWER.fullmatch(tensor["name"]) and isinstance(shape, list) and len(shape) >= 2:
                columns = 1
                for n in shape[1:]:
                    columns *= n
                tail += vk_tensor_bytes(10 if bits == 32 else 11, columns, shape[0])
    return VkChainLayout(layers, fixed, tail)


_VK_CHAIN_LAYOUT["mimo"] = _mimo_chain_layout


def _analysis_signature(shards, config_path):
    parts = [f"v{_ANALYSIS_CACHE_VERSION}"]
    st = config_path.stat()
    parts.append(f"config:{st.st_size}:{st.st_mtime_ns}")
    for shard in shards:
        s = shard.stat()
        parts.append(f"{shard.name}:{s.st_size}:{s.st_mtime_ns}")
    return "|".join(parts)


def _tensor_sizes(path, with_shape=False):
    file_size = path.stat().st_size
    with path.open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError(f"short safetensors header: {path}")
        length = int.from_bytes(raw, "little")
        if length < 2 or length > file_size - 8:
            raise ValueError(f"invalid safetensors header length: {path}")
        header = json.loads(stream.read(length))
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        start, end = meta["data_offsets"]
        if not 0 <= start <= end <= file_size - 8 - length:
            raise ValueError(f"invalid tensor offsets for {name}: {path}")
        dtype = meta.get("dtype")
        if not isinstance(dtype, str):
            raise ValueError(f"invalid tensor dtype for {name}: {path}")
        item = (name, end - start, dtype)
        yield (*item, meta.get("shape")) if with_shape else item


def _gguf_sources(model_dir):
    """A model directory made by tools/gguf_import.py: (gguf.json, [GGUF parts]) or None."""
    link = Path(model_dir) / "gguf.json"
    if not link.is_file():
        return None
    meta = json.loads(link.read_text(encoding="utf-8"))
    target = Path(meta["gguf"])
    if not target.is_absolute():
        target = Path(model_dir) / target
    m = re.match(r"^(.*)-00001-of-(\d{5})\.gguf$", str(target))
    parts = [Path(f"{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf") for i in range(1, int(m.group(2)) + 1)] if m else [target]
    missing = [str(p) for p in parts if not p.is_file()]
    if missing:
        raise ValueError(f"GGUF named by {link} is missing: {', '.join(missing)}")
    return link, parts


# The routed experts _gguf_tensor_sizes names, one entry per expert whatever the family
# (analyze_model counts them as experts without the family's checkpoint names).
_GGUF_EXPERT = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(?:(?:gate_up|gate|up|down)_proj\.weight|gguf)$")


def _gguf_tensor_sizes(parts, layers=None):
    """(name, bytes, dtype, shape) for a GGUF model, the shape in safetensors
    order (rows first; ggml stores the dimensions the other way round), named so the family's expert
    inventory sees one entry per routed expert (the file stores each layer's
    experts fused, or packed by tools/gguf_import.py --mode copy). layers: the
    model's own layers (its config); past them a multi-token-prediction head's,
    which the engine does not load. Unset, the file's block_count less its
    nextn_predict_layers."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("gguf_reader", Path(__file__).resolve().parent / "tools" / "gguf_reader.py")
    gr = importlib.util.module_from_spec(spec); spec.loader.exec_module(gr)
    # gate_up: one tensor of both, an expert's gate rows then its up rows (Inkling-2-Mini's files)
    fused = re.compile(r"^blk\.(\d+)\.ffn_(gate_up|gate|up|down)_exps\.weight$")
    packed = re.compile(r"^blk\.(\d+)\.ffn_exps_colibri$")
    last = None
    for part in parts:
        reader = gr.GGUFReader(str(part))
        try:
            meta = reader.metadata
            arch = meta.get("general.architecture", "")
            # a multi-token-prediction head is stored as extra layers past the
            # model's own (nextn_predict_layers); the engine does not load it.
            # Only the first part of a split model carries the metadata.
            blocks = meta.get(f"{arch}.block_count")
            if layers:
                last = int(layers)
            elif blocks:
                last = int(blocks) - int(meta.get(f"{arch}.nextn_predict_layers", 0) or 0)
            stride_bytes = None
            if meta.get("colibri.layout") == "expert-packed-v1":
                b = meta.get("colibri.expert_bytes") or []
                stride_bytes = [sum(b[3 * i:3 * i + 3]) for i in range(len(b) // 3)]
            for t in reader.tensors:
                dtype = "GGUF_" + t["type_name"]
                m = fused.match(t["name"])
                if m and last is not None and int(m.group(1)) >= last:
                    continue
                if m:
                    n = int(t["dims"][-1])
                    shape = [int(d) for d in reversed(t["dims"][:-1])]
                    for e in range(n):
                        yield (f"model.layers.{m.group(1)}.mlp.experts.{e}.{m.group(2)}_proj.weight",
                               t["nbytes"] // n, dtype, shape)
                    continue
                m = packed.match(t["name"])
                if m and stride_bytes is not None:
                    layer, n = int(m.group(1)), int(t["dims"][1])
                    for e in range(n):
                        yield (f"model.layers.{layer}.mlp.experts.{e}.gguf", stride_bytes[layer], dtype, None)
                    continue
                yield t["name"], t["nbytes"], dtype, [int(d) for d in reversed(t["dims"])]
        finally:
            reader.close()


def _gguf_head(model_dir):
    """gguf.json's "dspark": the path of a draft head's own GGUF (DeepSeek V4.1's DSpark), or None."""
    link = Path(model_dir) / "gguf.json"
    try:
        head = json.loads(link.read_text(encoding="utf-8")).get("dspark")
    except (OSError, ValueError):
        return None
    if not head:
        return None
    path = Path(head)
    return path if path.is_absolute() else Path(model_dir) / path


def _gguf_head_sizes(path, layers):
    """(name, bytes, dtype, shape) for a draft head's own GGUF: its stages' routed experts
    filed after the model's `layers` (the engine gives a stage an expert cache as it does a
    layer, and _dsv41_expert_inventory files a checkpoint's mtp.* experts there too), the
    rest under the head's names."""
    for name, size, dtype, shape in _gguf_tensor_sizes([path], layers=1 << 30):
        m = re.match(r"^model\.layers\.(\d+)\.mlp\.experts\.(.*)$", name)
        if m:
            yield f"model.layers.{layers + int(m.group(1))}.mlp.experts.{m.group(2)}", size, dtype, shape
        else:
            yield f"dspark.{name}", size, dtype, shape


def analyze_model(model):
    resolved = resolve_model(model)
    model = Path(resolved.model_dir)
    config = resolved.config
    gguf = _gguf_sources(model)
    shards = gguf[1] if gguf else sorted(model.glob("*.safetensors"))
    if not shards:
        raise ValueError(f"no safetensors shards: {model}")

    # Sidecar cache: return the stored analysis if every shard + config is unchanged.
    # resolve_model() already read config.json, so it exists by this point.
    signature = _analysis_signature(shards, model / "config.json")
    if gguf:
        signature += f"|gguf.json:{gguf[0].stat().st_size}:{gguf[0].stat().st_mtime_ns}"
    cache_path = model / _ANALYSIS_CACHE_NAME
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(cached, dict) and cached.get("signature") == signature \
                and isinstance(cached.get("analysis"), dict):
            analysis = cached["analysis"]
            # JSON object keys are always strings: restore the int layer
            # indices so a cache hit is identical to a fresh scan.
            by_layer = analysis.get("expert_bytes_by_layer")
            if isinstance(by_layer, dict):
                analysis["expert_bytes_by_layer"] = {
                    int(layer): size for layer, size in by_layer.items()}
            # resolved_family is a live registry object and cannot be JSON'd.
            # The resolve_model() above recomputed it cheaply (config.json
            # only); the one scan-derived bit it carries for glm is the
            # indexer-presence flag, which the cache stores alongside.
            indexer = analysis.pop("_colibri_indexer_present", None)
            if indexer is not None and resolved.descriptor.id == "glm":
                family_cfg = dict(resolved.family_config,
                                  _colibri_indexer_present=indexer)
                resolved = type(resolved)(resolved.descriptor, resolved.model_type,
                                          resolved.config, family_cfg,
                                          resolved.model_dir)
            analysis["resolved_family"] = resolved
            return analysis
    except (OSError, ValueError):
        pass  # missing/corrupt/unreadable cache -> recompute

    dense_bytes = 0
    # The embedding tables among them: the engines gather their rows on the CPU, so
    # they keep a host copy when the rest of the dense weights live on a Vulkan
    # device only (vk_dense_device_only below).
    embed_bytes = 0
    # Model-owned allocations that are retained once, independently of the
    # number of per-layer cache slots. Qwen3.8's native FP8 path uses this for
    # its normalized scale bank; fallback accounting remains conservative.
    expert_fixed_bytes = 0
    # What the engine's GPU trunk offload would put in VRAM (int8), for the
    # families that have one; taken out of the VRAM budget before experts.
    trunk_int8_bytes = 0
    # Keep the source geometry, dtype and resident contribution for placement
    # decisions. These facts can be cached; environment-dependent credits cannot.
    dense_tensors = []
    expert_groups = {}
    tensor_names = set()
    own_layers = (resolved.family_config.get("text_config") or resolved.family_config).get("num_hidden_layers")
    for shard in ([None] if gguf else shards):
        try:
            sizes = (list(_gguf_tensor_sizes(shards, own_layers if isinstance(own_layers, int) else None)) if gguf
                     else list(_tensor_sizes(shard, with_shape=True)))
            head = _gguf_head(model) if gguf and isinstance(own_layers, int) else None
            if head is not None:
                sizes += list(_gguf_head_sizes(head, own_layers))
        except OSError as error:
            # Name the file. An OSError raised by read() on an already-open
            # stream carries no filename, so `coli doctor` reported bare
            # "[Errno 5] Input/output error" for a bad sector or a dropped
            # network mount — indistinguishable from a corrupt download, which
            # is what the reporter in #191 assumed and re-downloaded 372 GB to
            # rule out. Which shard failed is the whole diagnosis: one file is
            # storage, all of them is the mount.
            raise OSError(error.errno,
                          f"{error.strerror or error}: {shard}") from error
        for name, size, dtype, shape in sizes:
            tensor_names.add(name)
            m = _GGUF_EXPERT.match(name) if gguf else None
            contributions = (((int(m.group(1)), int(m.group(2)), size),) if m
                             else expert_contributions(resolved, name, size, dtype))
            if contributions:
                for layer, expert, byte_count in contributions:
                    key = (layer, expert)
                    expert_groups[key] = expert_groups.get(key, 0) + byte_count
            else:
                fixed_bytes = fixed_resident_contribution(
                    resolved, name, size, dtype)
                if fixed_bytes:
                    expert_fixed_bytes += fixed_bytes
                else:
                    resident = resident_contribution(resolved, name, size, dtype)
                    dense_bytes += resident
                    if resident:
                        dense_tensors.append({"name": name, "size": size, "dtype": dtype,
                                              "shape": shape,
                                              "resident": _dense_in_ram(resolved.descriptor, resident)})
                    if _EMBED_TABLE.search(name):
                        embed_bytes += resident
                    trunk_int8_bytes += trunk_contribution(
                        resolved, name, size, dtype)

    layer_sizes = {}
    for (layer, _), size in expert_groups.items():
        layer_sizes.setdefault(layer, []).append(size)
    # Most families ship uniform experts and retain the historical median to
    # tolerate container padding. Qwen3.8 explicitly accepts heterogeneous
    # source dtypes; one LRU slot may hold any expert, so each layer must be
    # priced at its largest retained representation just like the C runtime.
    reducer = max if resolved.descriptor.id == "qwen38" else statistics.median
    per_layer = {layer: int(reducer(sizes)) for layer, sizes in layer_sizes.items()}
    per_cap_bytes = sum(per_layer.values())
    typical_expert_bytes = int(statistics.median(per_layer.values())) if per_layer else 0
    max_expert_bytes = max(per_layer.values(), default=0)
    model_bytes = sum(shard.stat().st_size for shard in shards)
    if resolved.descriptor.id == "glm":
        family_cfg = resolved.family_config
        layers = int(family_cfg.get("num_hidden_layers") or 0)
        kinds = family_cfg.get("indexer_types")
        if isinstance(kinds, list):
            required = [layer for layer, kind in enumerate(kinds[:layers])
                        if kind == "full"]
        else:
            frequency = max(1, int(family_cfg.get("index_topk_freq") or 1))
            offset = int(family_cfg.get("index_skip_topk_offset") or 2)
            required = [layer for layer in range(layers)
                        if max(layer - offset + 1, 0) % frequency == 0]
        indexer_present = bool(required and all(
            f"model.layers.{layer}.self_attn.indexer.wq_b.weight" in tensor_names
            for layer in required))
        family_cfg = dict(family_cfg, _colibri_indexer_present=indexer_present)
        resolved = type(resolved)(resolved.descriptor, resolved.model_type,
                                  resolved.config, family_cfg, resolved.model_dir)
    result = {
        "path": str(model),
        "shards": len(shards),
        "model_bytes": model_bytes,
        # Come pesano DAVVERO in RAM: un motore che riquantizza al caricamento
        # ne occupa meno di quanto ne occupino sul disco, e il pianificatore
        # serve a rispondere "ci sta?", non "quanto pesa il file".
        "dense_bytes": _dense_in_ram(resolved.descriptor, dense_bytes),
        "dense_disk_bytes": dense_bytes,
        "embed_bytes": _dense_in_ram(resolved.descriptor, embed_bytes),
        "expert_fixed_bytes": expert_fixed_bytes,
        "trunk_int8_bytes": trunk_int8_bytes,
        "dense_tensors": dense_tensors,
        "expert_bytes": sum(expert_groups.values()),
        "expert_count": len(expert_groups),
        "expert_layers": len(per_layer),
        "typical_expert_bytes": typical_expert_bytes,
        "max_expert_bytes": max_expert_bytes,
        "expert_bytes_by_layer": per_layer,
        "per_cap_bytes": per_cap_bytes,
        "config": config,
        "resolved_family": resolved,
    }
    # analyze_model has one stable, default-format answer regardless of the
    # caller's process environment. build_plan reapplies its requested settings.
    result = _glm53_dense_tensors(result, {})
    try:  # best-effort write; a read-only model dir must never break planning.
        # Atomic write (tmp file + os.replace): a concurrent `coli plan` on the
        # same model dir must never observe a half-written cache -- write_text()
        # alone can leave a truncated file for a racing reader's json.loads to
        # choke on, which just falls back to a full recompute (harmless but
        # defeats the cache for that call). Same directory so the replace stays
        # on one filesystem (os.replace requires that to be atomic).
        # resolved_family is a registry object, not JSON-serializable: persist
        # only the scan-derived indexer flag it carries; the hit path rebuilds
        # the object from a fresh (cheap) resolve_model().
        payload = dict(result)
        resolved_family = payload.pop("resolved_family")
        family_cfg = getattr(resolved_family, "family_config", None)
        if isinstance(family_cfg, dict) and "_colibri_indexer_present" in family_cfg:
            payload["_colibri_indexer_present"] = family_cfg["_colibri_indexer_present"]
        # The tmp name must be per-THREAD, not per-process: concurrent writers
        # in one process would otherwise write the same tmp file, and one
        # thread's os.replace renames it out from under the other. On Windows
        # the replace can also fail (PermissionError) while a concurrent
        # reader holds the destination open -- caught below, and the tmp must
        # not be left behind either way.
        tmp_path = cache_path.with_suffix(
            f".{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp_path.write_text(
                json.dumps({"signature": signature, "analysis": payload}),
                encoding="utf-8")
            os.replace(tmp_path, cache_path)
        except (OSError, TypeError, ValueError):
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
    except (OSError, TypeError, ValueError):
        pass
    return result


QWEN38_INT4_SIDECAR = "experts-int4g64"
QWEN38_INT2_SIDECAR = "experts-int2g32"
QWEN38_LOWBIT = ("int2g32", "int2g16", "int3g16", "vq2g32", "vq1g64")   # Q38_EXPERT_LOWBIT: experts-<name>/ (qwen38_core.h)


def qwen38_int4_sidecar(info):
    """Price Qwen3.8's routed experts as qwen38 will hold them.

    tools/convert_qwen38_experts_int4.py writes <model>/experts-int4g64/, and
    the engine loads every routed expert from it instead of the FP8 shards
    when its index says it is complete (Q38_EXPERT_INT4=0 keeps FP8). One of
    its records is 56% of an FP8 expert, so pricing the cache with FP8 bytes
    would hand the engine a cap for half the RAM it was given. Only the index
    is read here; the engine validates the files themselves and refuses a
    sidecar that disagrees with it. Returns the analysis unchanged when the
    sidecar does not apply, otherwise a copy priced with its records and
    marked `qwen38_int4_experts`: no FP8 scale bank is built either.
    Q38_EXPERT_LOWBIT=<name> (int2g32, int2g16, int3g16, vq2g32, vq1g64; Q38_EXPERT_INT2=1:
    int2g32) makes the engine load experts-<name>/ instead (1.40 MB a record at 2 bits,
    2.01 MB at 3, 1.32 MB vq2, 0.82 MB vq1 on the release), priced the same way: by the
    record its index states, whatever the name, so a format this list does not know yet is
    never priced with the FP8 bytes (a 188-expert cap where RAM held 512, 2026-10-14).
    A checkpoint whose shards carry no routed experts, the sidecar being their only copy,
    takes its sparse layers from the index (which states the config's): priced by the
    shards' layers it had none, a cap of 0 slots, or with the MTP head on one made of the
    head's record alone (512 slots of 30 GiB on a 25 GiB budget, Qwen3.8 Flash Next on vq2g32).
    """
    resolved = info["resolved_family"]
    lowbit = (os.environ.get("Q38_EXPERT_LOWBIT") or "").strip()
    if not re.fullmatch(r"[a-z0-9]+", lowbit):   # a sidecar name; its index is checked below
        lowbit = "int2g32" if os.environ.get("Q38_EXPERT_INT2") == "1" else ""
    if resolved.descriptor.id != "qwen38" or (os.environ.get("Q38_EXPERT_INT4") == "0" and not lowbit):
        return info
    try:
        index = json.loads((Path(info["path"]) / (f"experts-{lowbit}" if lowbit else QWEN38_INT4_SIDECAR) /
                            "index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return info
    config = info["config"]
    text = config.get("text_config", config) if isinstance(config, dict) else {}
    want = {"format": f"colibri.qwen38.experts-{lowbit}" if lowbit else "colibri.qwen38.experts-int4g64",
            "version": 1, "complete": True,
            "layers": text.get("num_hidden_layers"), "experts": text.get("num_experts"),
            "hidden_size": text.get("hidden_size"),
            "moe_intermediate_size": text.get("moe_intermediate_size")}
    record = index.get("record_bytes") if isinstance(index, dict) else None
    if (any(index.get(key) != value for key, value in want.items()) or
            isinstance(record, bool) or not isinstance(record, int) or record < 1):
        return info
    layers = info["expert_bytes_by_layer"] or (range(want["layers"]) if isinstance(want["layers"], int) else ())
    per_layer = {layer: record for layer in layers}
    return dict(info,
                expert_bytes=record * want["experts"] * len(per_layer),
                typical_expert_bytes=record, max_expert_bytes=record,
                expert_bytes_by_layer=per_layer, per_cap_bytes=record * len(per_layer),
                expert_fixed_bytes=0, qwen38_int4_experts=True, qwen38_sidecar=lowbit or "int4g64")


def _q38_mtp_igpu_defaults(env, vulkan):
    """Whether qwen38.c sets the values for an integrated GPU with many compute units
    (q38_mtp_igpu_defaults): the expert tier is wanted and the dense chain runs for decode."""
    chain, _dense = _vk_chain_dense("qwen38", env, vulkan)
    return (_vk_igpu_many_units(vulkan) and _vk_flag(env, "COLI_VK_TIER") != 0 and chain and
            _vk_flag(env, "COLI_VK_CHAIN") != 2)


def dflash_cache_rows(cfg, env, context):
    """The positions a DFlash2 drafter's cache holds (dflash_cuda.h: df_window, df_ring, df_cap_for): the context's, or
    a ring of 8,192 where the config gives every layer a sliding window (a window past 6,540: it, a quarter and a block)."""
    window, types = cfg.get("sliding_window"), cfg.get("layer_types")
    if (str((env or {}).get("COLI_DFLASH_WINDOW") or "").strip().startswith("0") or cfg.get("use_sliding_window") is not True or
            not isinstance(window, int) or window < 1 or not isinstance(types, list) or
            len(types) != int(cfg["num_hidden_layers"]) or any(t != "sliding_attention" for t in types)):
        return max(1, int(context))
    return max(1, min(int(context), max(8192, window + window // 4 + 16)))


def dflash_device_bytes(env, context, rows=8192):
    """What a DFlash2 drafter (COLI_DFLASH=<dir>, dflash_cuda.h) holds on the device: its weights as the
    directory has them, its context cache (K and V of every drafter layer, f32, for dflash_cache_rows
    positions: df_reserve's cap) and a segment's rows (the target layers' taps, the inputs, K and V: rows of the
    prompt's layer-major segment). Qwen3.8-Flash-Next's drafter at 128K: 1.2 GB of weights, 0.3 GB of
    context (5.4 without its window) and 0.7 GB of rows. 0 without a drafter or with a directory the engine would refuse."""
    path = str((env or {}).get("COLI_DFLASH") or "").strip()
    if not path or path == "0":
        return 0
    try:
        folder = Path(path).expanduser()
        cfg = json.loads((folder / "config.json").read_text())
        D, L = int(cfg["hidden_size"]), int(cfg["num_hidden_layers"])
        kvo = int(cfg["num_key_value_heads"]) * int(cfg["head_dim"])
        taps = len((cfg.get("dflash_config") or {}).get("target_layer_ids") or []) or 1
        weights = sum(f.stat().st_size for f in folder.glob("*.safetensors"))
    except (OSError, ValueError, KeyError, TypeError):
        return 0
    context_cache = 2 * L * kvo * dflash_cache_rows(cfg, env, context) * 4
    row_bytes = (taps * D + 2 * D + 2 * kvo + int(cfg["head_dim"])) * 4
    return int(weights + context_cache + max(1, int(rows)) * row_bytes)


def glm53_mtp_device_bytes(model_dir, family_id, env):
    """What glm53's CUDA chain puts on the card for the MTP head's drafts (g53u_mtp_setup): its block as the GGUF holds it
    (the layers past block_count less nextn_predict_layers: GLM-5.3-Flash UD-IQ2_XXS's 2.6 GB, its routed experts the most
    of it) and a verify's copies of the KDA state (about 150 MiB). A GB10 kept 5 GB of its memory with the head on and
    the tier sized without it. 0 for another family, GLM53_MTP=0 or GLM53_MTP_CUDA=0, or a checkpoint that is not a GGUF
    (the head then stays on the CPU, and drafts only with GLM53_MTP=1)."""
    env = env or {}
    if family_id != "glm53" or str(env.get("GLM53_MTP", "")).strip() == "0" or str(env.get("GLM53_MTP_CUDA", "")).strip() == "0":
        return 0
    try:
        src = _gguf_sources(model_dir) if model_dir else None
    except (OSError, ValueError):
        return 0
    if not src:
        return 0
    import importlib.util
    spec = importlib.util.spec_from_file_location("gguf_reader", Path(__file__).resolve().parent / "tools" / "gguf_reader.py")
    gr = importlib.util.module_from_spec(spec); spec.loader.exec_module(gr)
    last, total, block = None, 0, re.compile(r"^blk\.(\d+)\.")
    for part in src[1]:
        try:
            reader = gr.GGUFReader(str(part), header_only=True)
        except (OSError, ValueError):
            return 0
        try:
            if last is None:
                meta = reader.metadata
                arch = meta.get("general.architecture", "")
                blocks, nextn = meta.get(f"{arch}.block_count"), int(meta.get(f"{arch}.nextn_predict_layers", 0) or 0)
                if not blocks or nextn <= 0:
                    return 0
                last = int(blocks) - nextn
            for t in reader.tensors:
                m = block.match(t["name"])
                if m and int(m.group(1)) >= last:
                    total += int(t["nbytes"])
        finally:
            reader.close()
    return total + (150 << 20) if total else 0


def prefix_store_bytes(env):
    """The prefix store's budget (prefix_store.h coli_ps_init_env): COLI_PREFIX_STORE_MB, else at most 4096 MiB
    (a quarter of what is free at the first request); 0 with COLI_PREFIX_STORE=0. It fills as prompts are read."""
    env = env or {}
    if str(env.get("COLI_PREFIX_STORE", "")).strip() == "0":
        return 0
    mb = str(env.get("COLI_PREFIX_STORE_MB", "")).strip()
    try:
        return max(0, int(mb)) << 20 if mb else 4096 << 20
    except ValueError:
        return 4096 << 20


def _q38_mtp_head(info, env, vulkan):
    """Price Qwen3.8's MTP head when the engine attaches it (qwen38_core.h,
    q38_mtp_attach): on by default when the config names one head and the
    checkpoint carries its weights, off with Q38_MTP=0. The head is one more
    layer over the model's, which analyze_model does not count: its dense
    tensors (attention with the indexer, the shared expert, the mixers, the two
    fc projections) stay resident, priced here at their size on disk, and its
    routed experts get their own cache of Q38_MTP_CAP slots, the layers' cap by
    default, at the head's own record (the snapshot's FP8: the int4-g64 sidecar
    holds the model's layers only). With the default that is one more expert per
    cache slot; a fixed Q38_MTP_CAP is a fixed cost instead. The cache of every
    expert of the head that qwen38.c sets on an integrated GPU with many compute
    units, the expert tier and the dense chain (q38_mtp_igpu_defaults) is a
    fixed cost too. Without this the plan handed the cache about 0.9 GB the head
    then took (cap 161 on Qwen3.8 Flash Next: 161 FP8 experts of 4.69 MiB, and
    173 MiB of head)."""
    resolved = info["resolved_family"]
    if resolved.descriptor.id != "qwen38" or (env.get("Q38_MTP") or "").strip() == "0":
        return info
    config = info.get("config") or {}
    text = config.get("text_config", config) if isinstance(config, dict) else {}
    if text.get("mtp_num_hidden_layers") != 1:
        return info
    dense, experts = 0, {}
    try:
        for shard in sorted(Path(info["path"]).glob("*.safetensors")):
            for name, size, _dtype, _shape in _tensor_sizes(shard, with_shape=True):
                if not (name.startswith("mtp.") or ".mtp." in name):
                    continue
                expert = re.search(r"\.experts\.(\d+)\.", name)
                if expert:
                    experts[int(expert[1])] = experts.get(int(expert[1]), 0) + size
                else:
                    dense += size
    except OSError:
        return info
    if not dense or not experts:
        return info      # a container without the head's weights: the engine decodes without it
    record = max(experts.values())
    fixed = info["expert_fixed_bytes"]
    per_cap = info["per_cap_bytes"]
    cap = (env.get("Q38_MTP_CAP") or "").strip()
    if cap.isdigit() and int(cap) > 0:
        fixed += min(int(cap), len(experts)) * record
    elif _q38_mtp_igpu_defaults(env, vulkan):
        fixed += len(experts) * record
    else:
        per_cap += record
    return dict(info, dense_bytes=info["dense_bytes"] + dense, per_cap_bytes=per_cap,
                expert_fixed_bytes=fixed, qwen38_mtp_head_bytes=dense,
                qwen38_mtp_expert_bytes=record)


#: MEMORYSTATUSEX as Windows defines it, in order. Kept as data so a test can
#: pin the order without a Windows machine.
WINDOWS_MEMORYSTATUSEX_FIELDS = (
    ("dwLength", "c_ulong"), ("dwMemoryLoad", "c_ulong"),
    ("ullTotalPhys", "c_ulonglong"), ("ullAvailPhys", "c_ulonglong"),
    ("ullTotalPageFile", "c_ulonglong"), ("ullAvailPageFile", "c_ulonglong"),
    ("ullTotalVirtual", "c_ulonglong"), ("ullAvailVirtual", "c_ulonglong"),
    ("ullAvailExtendedVirtual", "c_ulonglong"),
)


def windows_available_bytes(avail_phys, avail_pagefile):
    """What a Windows process can still get from malloc: the smaller of free
    physical memory and the commit still grantable (RAM + page file, minus
    what every process has already committed).

    #1375: the planner budgeted 88 % of ullAvailPhys on a 128 GB machine and
    handed the resulting cap to the engine; the engine filled it slot by slot
    until Windows refused the next 14 MB. Physical memory was there. Commit
    was not, and nothing had looked at it."""
    if avail_pagefile is not None and 0 <= avail_pagefile < avail_phys:
        return avail_pagefile
    return avail_phys


def darwin_available_bytes(vm_stat_text):
    """What macOS can take back without compressing or swapping, from vm_stat:
    Pages free + File-backed pages + Pages purgeable. That is physical memory
    less Activity Monitor's "Memory Used" (App + Wired + Compressed), and the
    same figure compat_meminfo_gb computes from host_statistics64. None when
    vm_stat printed none of the three.

    vm_stat prints free_count - speculative_count as "Pages free" and
    external_page_count as "File-backed pages". Whether the external count holds
    the speculative (read-ahead) pages depends on the macOS version (on 15.6 it
    does not), so they are counted once or not at all, never twice.

    Not "Pages inactive": that queue holds file pages, which macOS can drop,
    and anonymous pages, which it can only compress or swap. It leaves out file
    pages still in the active queue, so it moves as they age (one possible
    reason for #2785's drift), and it counts other apps' inactive anonymous
    memory (#1614). Can, not will: the compressor is not modeled, and macOS
    may compress before it drops."""
    text = vm_stat_text or ""
    pages = 0
    for key in ("Pages free", "File-backed pages", "Pages purgeable"):
        match = re.search(rf"{key}:\s+(\d+)\.", text)
        if match:
            pages += int(match.group(1))
    if not pages:
        return None
    page = re.search(r"page size of (\d+) bytes", text)
    return pages * (int(page.group(1)) if page else os.sysconf("SC_PAGE_SIZE"))


def _read_bounded_bytes(path, max_bytes, description):
    """Return ``(present, raw)`` for one small kernel pseudo-file.

    ``present`` keeps an absent file (that controller or proc path is simply
    not mounted here) distinct from one that exists but cannot be trusted. Any
    other read failure, and any file larger than the kernel would ever write,
    is a typed refusal: it is never evidence that the process is unconstrained.
    """
    path = Path(path)
    try:
        with path.open("rb") as stream:
            raw = stream.read(max_bytes + 1)
    except (FileNotFoundError, NotADirectoryError):
        return (False, None)
    except OSError as error:
        raise CgroupAccessError(f"cannot read {description} {path}: {error}") from error
    if len(raw) > max_bytes:
        raise CgroupFormatError(f"oversized {description}: {path}")
    return (True, raw)


def _read_bounded_ascii(path, max_bytes, description):
    present, raw = _read_bounded_bytes(path, max_bytes, description)
    if not present:
        return (False, None)
    try:
        return (True, raw.decode("ascii"))
    except UnicodeDecodeError as error:
        raise CgroupFormatError(f"non-ASCII {description}: {path}") from error


def _proc_lines(text, description):
    """Split one procfs record file; an empty file or a blank record is malformed."""
    if not text:
        raise CgroupFormatError(f"empty {description}")
    newline = b"\n" if isinstance(text, bytes) else "\n"
    lines = (text[:-1] if text.endswith(newline) else text).split(newline)
    if any(not line for line in lines):
        raise CgroupFormatError(f"blank record in {description}")
    return lines


def _parse_bounded_id(field, description, *, allow_zero=True):
    """Parse one canonical decimal u64 procfs field after a lexical length bound."""
    if (not field or len(field) > _CGROUP_UINT64_DIGITS or not field.isdigit()
            or (len(field) > 1 and field.startswith(b"0"))):
        raise CgroupFormatError(f"malformed {description}: {field!r}")
    value = int(field)
    if value > _CGROUP_UINT64_MAX or (value == 0 and not allow_zero):
        raise CgroupFormatError(f"out-of-range {description}: {field!r}")
    return value


def _path_components(raw, description):
    """Split one absolute kernel path into components; "", "." and ".." are malformed."""
    if raw == b"/":
        return ()
    if not raw.startswith(b"/"):
        raise CgroupFormatError(f"{description} is not absolute: {raw!r}")
    components = raw[1:].split(b"/")
    if any(component in (b"", b".", b"..") for component in components):
        raise CgroupFormatError(f"unnormalized {description}: {raw!r}")
    if len(components) >= _CGROUP_MAX_ANCESTORS:
        raise CgroupFormatError(
            f"{description} nesting exceeds {_CGROUP_MAX_ANCESTORS - 1} levels")
    return tuple(os.fsdecode(component) for component in components)


# mountinfo(5) escapes exactly these four bytes as three-digit octal.
_PROC_PATH_ESCAPES = {b"011": b"\t", b"012": b"\n", b"040": b" ", b"134": b"\\"}


def _decode_proc_path(field, description):
    """Decode one escaped mountinfo path field into normalized components."""
    decoded = bytearray()
    index = 0
    while index < len(field):
        byte = field[index]
        if byte == ord("\\"):
            escape = field[index + 1:index + 4]
            if escape not in _PROC_PATH_ESCAPES:
                raise CgroupFormatError(f"malformed escape in {description}: {field!r}")
            decoded += _PROC_PATH_ESCAPES[escape]
            index += 4
            continue
        if byte in (0, ord(" "), ord("\t"), ord("\n")):
            raise CgroupFormatError(f"unescaped byte in {description}: {field!r}")
        decoded.append(byte)
        index += 1
    return _path_components(bytes(decoded), description)


def _decode_cgroup_membership_path(field, description):
    """Decode a raw /proc/self/cgroup path (the kernel does not escape it)."""
    if b"\0" in field:
        raise CgroupFormatError(f"NUL byte in {description}: {field!r}")
    return _path_components(field, description)


def _parse_cgroup_counter(text):
    """Parse one non-negative cgroup byte counter under an explicit u64 cap."""
    match = re.fullmatch(r"(\d+)\n?", text or "")
    if match is None or len(match.group(1)) > _CGROUP_UINT64_DIGITS:
        return None
    value = int(match.group(1))
    return value if value <= _CGROUP_UINT64_MAX else None


def _cgroup_file_cache(directory, v1=False):
    """Return the file cache charged to one cgroup, inactive and active, in bytes.

    ``memory.current`` (v1: ``usage_in_bytes``) charges clean page cache -- for
    this engine, the mmap'd shards a previous run left behind -- while the host
    half of the minimum, MemAvailable, counts such cache as available. Subtract
    ``inactive_file`` and ``active_file`` (v1: ``total_inactive_file`` and
    ``total_active_file``, the hierarchical figures that pair with the
    hierarchical usage counter): at the limit the kernel reclaims from both
    lists before it calls the OOM killer, and the pages of a model an engine
    has mapped and read sit on the active one (seen on Linux 6.8 with MGLRU:
    pages touched through a mapping went active, pages read with read() stayed
    inactive). Docker and cAdvisor subtract only the inactive pages, which
    counts such a model as spent. Not ``file``:
    it includes tmpfs and shared memory, which sit on the anon lists. Absent
    statistics, or a kernel without a key, subtract nothing for it; a present
    but malformed file is a refusal.
    """
    stat_path = Path(directory) / "memory.stat"
    present, text = _read_bounded_ascii(stat_path, _CGROUP_STAT_MAX_BYTES,
                                        "cgroup memory statistics")
    if not present:
        return 0
    prefix = "total_" if v1 else ""
    values = {prefix + "inactive_file": [], prefix + "active_file": []}
    for line in _proc_lines(text, "cgroup memory statistics"):
        match = re.fullmatch(r"([A-Za-z0-9_]+) (\d+)", line)
        if match is None:
            raise CgroupFormatError(f"malformed cgroup memory statistics: {stat_path}")
        if match.group(1) in values:
            values[match.group(1)].append(match.group(2))
    cache = 0
    for key, found in values.items():
        if len(found) > 1:
            raise CgroupFormatError(f"duplicate {key} in cgroup memory statistics: {stat_path}")
        value = _parse_cgroup_counter(found[0]) if found else 0
        if value is None:
            raise CgroupFormatError(f"malformed {key} in cgroup memory statistics: {stat_path}")
        cache += value
    return cache


def _cgroup_pair_remaining(directory, limit_name, current_name, v1=False, whole=False):
    """Return ``(controls_present, finite_remaining_or_none)`` for one cgroup.

    Present controls with ``None`` remaining are the kernel's unlimited value
    (v2 ``max``; v1's sentinel just below 2**63). Both files must be present
    and well-formed together: an incomplete pair or a malformed counter is a
    refusal, never something a looser ancestor may mask. Headroom is measured
    against the working set, charged usage less reclaimable file cache
    (inactive and active), so cached model pages do not read as spent budget.
    ``whole`` returns the limit itself, not what is left of it.
    """
    directory = Path(directory)
    limit_path = directory / limit_name
    current_path = directory / current_name
    limit_present, limit_text = _read_bounded_ascii(
        limit_path, _CGROUP_VALUE_MAX_BYTES, "cgroup memory limit")
    current_present, current_text = _read_bounded_ascii(
        current_path, _CGROUP_VALUE_MAX_BYTES, "cgroup memory usage")
    if not limit_present and not current_present:
        return (False, None)
    if not limit_present or not current_present:
        missing = current_path if limit_present else limit_path
        raise CgroupAccessError(f"incomplete cgroup memory control pair: {missing}")
    current = _parse_cgroup_counter(current_text)
    if current is None:
        raise CgroupFormatError(f"malformed cgroup memory usage: {current_path}")
    if not v1 and limit_text in ("max", "max\n"):
        return (True, None)
    limit = _parse_cgroup_counter(limit_text)
    if limit is None:
        raise CgroupFormatError(f"malformed cgroup memory limit: {limit_path}")
    if v1 and limit >= _CGROUP_V1_UNLIMITED_MIN:
        return (True, None)
    if whole:
        return (True, limit)
    working_set = max(0, current - _cgroup_file_cache(directory, v1=v1))
    return (True, max(0, limit - working_set))


def _read_cgroup_memberships(proc_cgroup_path):
    """Strictly parse v2 and v1-memory membership from ``/proc/self/cgroup``.

    ``None`` means the file is absent. Hybrid layouts are ordinary -- a
    ``0::/...`` v2 record beside v1 records for controllers this planner never
    consumes, such as ``1:net_cls:/`` from a VPN client -- and must not fail.
    """
    present, raw = _read_bounded_bytes(
        proc_cgroup_path, _CGROUP_MEMBERSHIP_MAX_BYTES, "cgroup membership file")
    if not present:
        return None
    v2_path = None
    v1_path = None
    hierarchy_ids = set()
    for line in _proc_lines(raw, "cgroup membership file"):
        fields = line.split(b":", 2)
        if len(fields) != 3:
            raise CgroupFormatError(f"malformed cgroup membership record: {line!r}")
        hierarchy, controllers, member_path = fields
        hierarchy_id = _parse_bounded_id(hierarchy, "cgroup hierarchy id")
        if hierarchy_id in hierarchy_ids:
            raise CgroupFormatError(f"duplicate cgroup hierarchy id: {hierarchy!r}")
        hierarchy_ids.add(hierarchy_id)
        controller_list = controllers.split(b",") if controllers else []
        if (any(re.fullmatch(rb"[A-Za-z0-9_.=-]+", item) is None for item in controller_list)
                or len(set(controller_list)) != len(controller_list)):
            raise CgroupFormatError(f"malformed cgroup controller list: {controllers!r}")
        member = _decode_cgroup_membership_path(member_path, "cgroup membership path")
        if hierarchy_id == 0:
            if controller_list or v2_path is not None:
                raise CgroupFormatError("ambiguous cgroup v2 membership")
            v2_path = member
        elif not controller_list:
            raise CgroupFormatError(f"v1 cgroup membership lacks controllers: {line!r}")
        elif b"memory" in controller_list:
            if v1_path is not None:
                raise CgroupFormatError("ambiguous cgroup v1 memory membership")
            v1_path = member
    return _CgroupMemberships(v2=v2_path, v1_memory=v1_path)


def _parse_mount_options(field, description):
    try:
        options = field.decode("ascii").split(",")
    except UnicodeDecodeError as error:
        raise CgroupFormatError(f"non-ASCII {description}: {field!r}") from error
    if any(not option for option in options):
        raise CgroupFormatError(f"malformed {description}: {field!r}")
    return frozenset(options)


def _read_cgroup_mounts(proc_mountinfo_path):
    """Return every cgroup/cgroup2 mount from a strict, bounded mountinfo read.

    ``None`` means the file is absent. Every record is held to mountinfo(5)'s
    grammar so a truncated or synthetic file is a refusal rather than a quiet
    "no cgroup mounts here"; paths are decoded only for cgroup records, so an
    unrelated mount with an unusual name cannot block discovery. The super options
    end the record and are the one field the kernel does not escape: a filesystem
    prints them itself, and WSL's 9p mounts carry a Windows path with its spaces
    (``path=C:\\Program Files\\...``), so they are the rest of the line.
    """
    present, raw = _read_bounded_bytes(
        proc_mountinfo_path, _CGROUP_MOUNTINFO_MAX_BYTES, "cgroup mountinfo file")
    if not present:
        return None
    mounts = []
    mount_ids = set()
    for line in _proc_lines(raw, "cgroup mountinfo file"):
        fields = line.split(b" ")
        if any(not field for field in fields):
            raise CgroupFormatError(f"malformed mountinfo spacing: {line!r}")
        try:
            separator = fields.index(b"-", 6)
        except ValueError as error:
            raise CgroupFormatError(f"mountinfo record lacks separator: {line!r}") from error
        if len(fields) < separator + 4:
            raise CgroupFormatError(f"malformed mountinfo record: {line!r}")
        super_options = b" ".join(fields[separator + 3:])
        mount_id = _parse_bounded_id(fields[0], "mountinfo mount id", allow_zero=False)
        parent_id = _parse_bounded_id(fields[1], "mountinfo parent id")
        device = fields[2].split(b":")
        if len(device) != 2:
            raise CgroupFormatError(f"malformed mountinfo device: {line!r}")
        for number in device:
            _parse_bounded_id(number, "mountinfo device number")
        if mount_id in mount_ids:
            raise CgroupFormatError(f"duplicate mountinfo id: {fields[0]!r}")
        mount_ids.add(mount_id)
        fs_type = fields[separator + 1]
        if fs_type not in (b"cgroup", b"cgroup2"):
            continue
        if fields[3].split(b"/")[1:2] == [b".."]:
            # cgroup_namespaces(7): a cgroupfs mount inherited from outside the
            # process's cgroup namespace reports its root relative to that
            # namespace as leading ".." components. Membership is reported
            # relative to the namespace root, so no sound mapping exists.
            raise CgroupAccessError(
                f"unsupported cgroup mount root {fields[3]!r}: remount cgroupfs "
                "inside the cgroup namespace")
        root = _decode_proc_path(fields[3], "cgroup mount root")
        mount_point = Path("/").joinpath(
            *_decode_proc_path(fields[4], "cgroup mount point"))
        options = (_parse_mount_options(fields[5], "cgroup mount options")
                   | _parse_mount_options(super_options, "cgroup super options"))
        mounts.append(_CgroupMount(mount_id=mount_id, parent_id=parent_id, root=root,
                                   mount_point=mount_point,
                                   fs_type=fs_type.decode("ascii"), options=options))
    return mounts


def _resolve_cgroup_hierarchy(mounts, member, *, v1=False, controller="memory"):
    """Return the mounts exposing ``member``, shallowest root first.

    A mount's root is the cgroup its mount point shows; ``member`` maps into
    it by stripping that root and appending the rest to the mount point. Of
    several applicable mounts, the one with the shallowest root shows the
    most ancestors: a deeper bind mount can hide an ancestor's limit, so it
    must never be preferred. Every view is returned and the caller takes the
    minimum, which also makes two mounts of one root harmless.
    """
    if v1:
        applicable = [mount for mount in mounts
                      if mount.fs_type == "cgroup" and controller in mount.options]
    else:
        applicable = [mount for mount in mounts if mount.fs_type == "cgroup2"]
    views = [mount for mount in applicable if member[:len(mount.root)] == mount.root]
    return sorted(views, key=lambda mount: len(mount.root))


def _cgroup_hierarchy_remaining(views, member, limit_name, current_name, v1=False, whole=False):
    """Return ``(controls_seen, tightest finite headroom)`` across every view.

    Each view is walked from the membership leaf up to and including its mount
    point, so an ancestor's finite limit bounds the result whenever any view
    exposes it. Missing directories simply contribute nothing.
    """
    seen = False
    remaining = None
    for mount in views:
        suffix = member[len(mount.root):]
        for depth in range(len(suffix), -1, -1):
            directory = mount.mount_point.joinpath(*suffix[:depth])
            present, candidate = _cgroup_pair_remaining(
                directory, limit_name, current_name, v1=v1, whole=whole)
            seen = seen or present
            if candidate is not None:
                remaining = candidate if remaining is None else min(remaining, candidate)
    return (seen, remaining)


_CGROUP_V2_CONTROLS = ("memory.max", "memory.current")
_CGROUP_V1_CONTROLS = ("memory.limit_in_bytes", "memory.usage_in_bytes")


def _fixed_root_view(root, v1=False):
    """A synthetic whole-hierarchy mount at ``root`` for kernels without mountinfo."""
    return _CgroupMount(mount_id=0, parent_id=0, root=(), mount_point=Path(root),
                        fs_type="cgroup" if v1 else "cgroup2",
                        options=frozenset({"memory"}) if v1 else frozenset())


def _cgroup_memory_remaining(cgroup_root=Path("/sys/fs/cgroup"),
                             proc_cgroup_path=Path("/proc/self/cgroup"),
                             proc_mountinfo_path=Path("/proc/self/mountinfo"), whole=False):
    """Return this process's tightest finite cgroup memory headroom, or ``None``.

    Cgroup v2 is authoritative when its memory controls are visible; v1 is
    consulted through mounts whose options include the memory controller.
    ``None`` means no finite limit applies (or no cgroupfs is mounted here at
    all). Present but malformed, incomplete or unreadable inputs raise
    ``CgroupError`` instead of reading as unconstrained. ``cgroup_root`` is
    consulted only by the fixed-layout probe used when mountinfo is absent.
    ``whole`` gives the tightest finite limit itself, not the headroom under it.
    """
    memberships = _read_cgroup_memberships(proc_cgroup_path)
    mounts = _read_cgroup_mounts(proc_mountinfo_path)
    v2_member = memberships.v2 if memberships else None
    v1_member = memberships.v1_memory if memberships else None
    if mounts is None:
        # No mountinfo: probe the conventional roots. The leaf-to-mount-point
        # walk also covers runtimes that mount the process's own subgroup at
        # the root while procfs still reports its host-side path.
        probes = ((cgroup_root, v2_member, _CGROUP_V2_CONTROLS, False),
                  (Path(cgroup_root) / "memory", v1_member, _CGROUP_V1_CONTROLS, True),
                  (cgroup_root, v1_member, _CGROUP_V1_CONTROLS, True))
        for root, member, controls, v1 in probes:
            seen, remaining = _cgroup_hierarchy_remaining(
                [_fixed_root_view(root, v1=v1)], member or (), *controls, v1=v1, whole=whole)
            if seen:
                return remaining
        return None

    has_v2_mount = any(mount.fs_type == "cgroup2" for mount in mounts)
    has_v1_memory_mount = any(mount.fs_type == "cgroup" and "memory" in mount.options
                              for mount in mounts)
    if memberships is None:
        if has_v2_mount or has_v1_memory_mount:
            raise CgroupAccessError(
                "cgroup membership is unavailable for a mounted memory hierarchy")
        return None
    if has_v2_mount and v2_member is None:
        raise CgroupAccessError("cgroup v2 mount has no corresponding membership record")
    if has_v1_memory_mount and v1_member is None:
        raise CgroupAccessError(
            "cgroup v1 memory mount has no corresponding membership record")

    if has_v2_mount:
        views = _resolve_cgroup_hierarchy(mounts, v2_member)
        if not views:
            raise CgroupAccessError(
                f"no visible cgroup2 mount exposes cgroup /{'/'.join(v2_member)}")
        seen, remaining = _cgroup_hierarchy_remaining(
            views, v2_member, *_CGROUP_V2_CONTROLS, whole=whole)
        if seen:
            return remaining
    if has_v1_memory_mount:
        views = _resolve_cgroup_hierarchy(mounts, v1_member, v1=True)
        if not views:
            raise CgroupAccessError(
                f"no visible cgroup v1 memory mount exposes cgroup /{'/'.join(v1_member)}")
        seen, remaining = _cgroup_hierarchy_remaining(
            views, v1_member, *_CGROUP_V1_CONTROLS, v1=True, whole=whole)
        if not seen:
            raise CgroupAccessError("cgroup v1 memory mount exposes no memory control files")
        return remaining
    return None


def _host_memory_available(meminfo_path):
    """Return strict host MemAvailable bytes, or ``None`` when it is unknown.

    Unknown covers an absent ``/proc/meminfo`` and a kernel that predates
    MemAvailable (3.14), exactly the cases the planner always fell back on. A
    present line that is duplicated, not ``<digits> kB``, or beyond a u64 byte
    counter is a refusal.
    """
    meminfo_path = Path(meminfo_path)
    present, text = _read_bounded_ascii(meminfo_path, _MEMINFO_MAX_BYTES,
                                        "memory information file")
    if not present:
        return None
    lines = [line for line in text.split("\n") if line.startswith("MemAvailable")]
    if not lines:
        return None
    match = (re.fullmatch(r"MemAvailable:[ \t]+(\d+)[ \t]+kB[ \t]*", lines[0])
             if len(lines) == 1 else None)
    if match is None:
        raise CgroupFormatError(f"MemAvailable is malformed: {meminfo_path}")
    kib = _parse_cgroup_counter(match.group(1))
    if kib is None or kib > _CGROUP_UINT64_MAX // 1024:
        raise CgroupFormatError(f"MemAvailable overflows a byte counter: {meminfo_path}")
    return kib * 1024


def freebsd_available_bytes(sysctl_text):
    """Available memory on FreeBSD from ``sysctl -n vm.stats.vm.v_free_count
    vm.stats.vm.v_inactive_count vm.stats.vm.v_page_size`` (one number per line):
    free + inactive pages, the definition the C engine's compat_meminfo_gb uses
    there. ``None`` when the output is not those three numbers."""
    try:
        free, inactive, page = (int(value) for value in (sysctl_text or "").split())
    except ValueError:
        return None
    return (free + inactive) * page


def memory_available(*, meminfo_path=Path("/proc/meminfo"),
                     cgroup_root=Path("/sys/fs/cgroup"),
                     proc_cgroup_path=Path("/proc/self/cgroup"),
                     proc_mountinfo_path=Path("/proc/self/mountinfo")):
    """Bytes this process may plan to allocate; ``None`` when nothing could measure it.

    On Linux this is ``min(host MemAvailable, remaining finite cgroup budget)``:
    a container started with a memory limit is killed at that limit however
    much the host has free, and the cgroup half is what lets the planner refuse
    an over-budget model before it allocates anything substantial. The result
    is a tri-state -- an int (including an authoritative 0 when the budget is
    already exhausted), ``None`` when no probe could measure anything so the
    planner keeps its historical fallback, or ``CgroupError`` when a present
    cgroup or procfs input is malformed, incomplete or unreadable. That last
    case is a refusal with a reason, never permission to assume the process is
    unconstrained, so it deliberately propagates.
    """
    # Linux (and MSYS2/Git-Bash CPython where /proc exists): MemAvailable.
    host_available = _host_memory_available(meminfo_path)
    cgroup_remaining = None
    if sys.platform.startswith("linux"):
        # Cgroups are a Linux kernel facility; nothing else has a hierarchy to
        # read. Probed even when the host figure is unknown, because a finite
        # limit is still a valid conservative bound when a restricted container
        # hides /proc/meminfo.
        cgroup_remaining = _cgroup_memory_remaining(
            cgroup_root=cgroup_root, proc_cgroup_path=proc_cgroup_path,
            proc_mountinfo_path=proc_mountinfo_path)
    if host_available is not None and cgroup_remaining is not None:
        return min(host_available, cgroup_remaining)
    if host_available is not None:
        return host_available
    if cgroup_remaining is not None:
        return cgroup_remaining
    # Windows native CPython: GlobalMemoryStatusEx -> ullAvailPhys.
    # Same definition the C engine uses (compat_meminfo in compat.h):
    # standby/free/zero pages, i.e. reclaimable without swapping.
    if sys.platform == "win32":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                # The real layout. The previous copy skipped the two PageFile
                # fields, which put ullTotalVirtual/ullAvailVirtual at the
                # wrong offsets; ullAvailPhys happened to be right, so nobody
                # noticed. The PageFile pair is the point now (#1375).
                _fields_ = [(name, getattr(ctypes, kind))
                            for name, kind in WINDOWS_MEMORYSTATUSEX_FIELDS]

            stat = MEMORYSTATUSEX(dwLength=ctypes.sizeof(MEMORYSTATUSEX))
            kernel32 = ctypes.windll.kernel32
            kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.c_void_p]
            kernel32.GlobalMemoryStatusEx.restype = ctypes.c_int
            if kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)) and stat.ullAvailPhys:
                return windows_available_bytes(stat.ullAvailPhys, stat.ullAvailPageFile)
            # Fallback (e.g. sandboxed callers where GlobalMemoryStatusEx reports
            # nothing): total installed RAM in KB. Less precise than ullAvailPhys
            # — it ignores standby/reclaimable pages — but never returns 0 on a
            # real machine, which keeps the expert cache from being mis-sized.
            total_kb = ctypes.c_ulonglong(0)
            kernel32.GetPhysicallyInstalledSystemMemory.argtypes = [ctypes.c_void_p]
            kernel32.GetPhysicallyInstalledSystemMemory.restype = ctypes.c_int
            if kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(total_kb)):
                return total_kb.value * 1024
        except OSError:
            pass
    # macOS: no /proc and not win32. vm_stat's free + file-backed + purgeable pages
    # (darwin_available_bytes), the definition the C engines' compat_meminfo_gb uses.
    # Fall back to total RAM (never 0 on a Mac).
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["vm_stat"], text=True, capture_output=True, timeout=5).stdout
            available = darwin_available_bytes(out)
            if available:
                return available
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
        try:
            total = subprocess.run(["sysctl", "-n", "hw.memsize"], text=True,
                                   capture_output=True, timeout=5).stdout.strip()
            if total:
                return int(total)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    # FreeBSD: no /proc/meminfo unless linprocfs is mounted there, which a default
    # install does not do. The kernel's page counters instead (freebsd_available_bytes).
    if sys.platform.startswith("freebsd"):
        try:
            out = subprocess.run(["sysctl", "-n", "vm.stats.vm.v_free_count",
                                  "vm.stats.vm.v_inactive_count", "vm.stats.vm.v_page_size"],
                                 text=True, capture_output=True, timeout=5).stdout
            available = freebsd_available_bytes(out)
            if available:
                return available
        except (OSError, subprocess.SubprocessError):
            pass
    return None


def memory_limit(*, cgroup_root=Path("/sys/fs/cgroup"),
                 proc_cgroup_path=Path("/proc/self/cgroup"),
                 proc_mountinfo_path=Path("/proc/self/mountinfo")):
    """The memory this process is confined to, in bytes; ``None`` when nothing confines it.

    The tightest finite cgroup memory limit on Linux (a container's ``--memory``), read
    through the same hierarchy walk as ``memory_available``, whose refusals
    (``CgroupError``) it shares. What a machine "has" for a caller that sizes a model
    choice by total RAM: MemTotal is the host's, and the limit is where this process is
    killed.
    """
    if not sys.platform.startswith("linux"):
        return None
    return _cgroup_memory_remaining(cgroup_root=cgroup_root, proc_cgroup_path=proc_cgroup_path,
                                    proc_mountinfo_path=proc_mountinfo_path, whole=True)


#: the expert slots a layer the RAM tier keeps on unified memory before the GPU's tier takes the rest of the shared
#: pool (Qwen3.8-Flash-Next Q6 on a GB10 ran at 30 a layer)
UNIFIED_RAM_SLOTS = 32
#: ... and at least this many where that puts every expert on the card (the RAM cache then only stages them)
UNIFIED_RAM_SLOTS_MIN = 8
#: what automatic budgets leave the system on unified memory: this many GiB, or this share of the memory if more
UNIFIED_SYSTEM_GB = 4
UNIFIED_SYSTEM_FRACTION = 0.04


def _host_unified_memory():
    """Whether the host itself exposes one CPU/GPU physical memory pool.

    This is intentionally separate from accelerator placement.  A CPU-only
    engine such as glm53 still runs on unified-memory Apple Silicon, but that
    fact must not fabricate a VRAM tier or make an unrelated GPU steer cache
    placement.
    """
    return sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")


# Strict .coli_ssd grammar -- the byte-for-byte mirror of colibri.c's
# coli_ssd_cache_parse() (keep the two in lockstep; test_resource_plan.py and
# test_ssd_probe.c chew the same vector file, tests/fixtures/ssd_cache_vectors.txt):
#   v2:     b"v2 <gbs> <st_dev>"   single spaces, at most one trailing \n
#   legacy: b"<gbs>"               the pre-fix format, never trusted
# where <gbs> = digits["."digits] with 0 < gbs < 1000 and <st_dev> = 1..20
# digits fitting unsigned 64-bit; total length <= 64 bytes, no NULs, nothing
# else. float() permissiveness ("inf", "nan", "1e99", whitespace, signs) is
# deliberately out: it let corrupt caches surface as measurements, and "inf"
# reached doctor's JSON as the invalid literal Infinity.
_SSD_CACHE_V2 = re.compile(rb"\Av2 (\d+(?:\.\d+)?) (\d{1,20})\n?\Z")
_SSD_CACHE_LEGACY = re.compile(rb"\A(\d+(?:\.\d+)?)\n?\Z")


def parse_ssd_cache(data):
    """Classify raw .coli_ssd bytes under the strict grammar above. Returns
    ("v2", gbs, st_dev), ("legacy", gbs, None), or (None, None, None) for
    garbage. Classification only -- trust (the st_dev match) is the caller's."""
    if not data or len(data) > 64 or b"\x00" in data:
        return (None, None, None)
    match = _SSD_CACHE_V2.match(data)
    if match:
        gbs, dev = float(match.group(1)), int(match.group(2))
        if 0 < gbs < 1000 and dev <= 0xFFFFFFFFFFFFFFFF:
            return ("v2", gbs, dev)
        return (None, None, None)
    match = _SSD_CACHE_LEGACY.match(data)
    if match:
        gbs = float(match.group(1))
        if 0 < gbs < 1000:
            return ("legacy", gbs, None)
    return (None, None, None)


def ssd_probe_state(model_dir):
    """Classify the cached F_NOCACHE storage probe the C engine writes to
    <model>/.coli_ssd on its first Metal+darwin startup (colibri.c
    coli_ssd_probe_cached, issue #379). Read-only: never re-measures, never
    guesses -- mirrors S4's "read-and-display only" contract for `coli
    doctor`/`coli plan`. Returns (state, gbs):
      ("ok", gbs)        v2 cache recorded on THIS volume -- the one case the
                         engine itself would trust
      ("legacy", None)   pre-v2 bare number; the engine re-probes + upgrades
      ("foreign", None)  v2 from another volume (st_dev mismatch); re-probed
      ("garbage", None)  a file exists but fails the strict grammar
      ("absent", None)   no cache file at all
    The distinctions matter for wording (#386 r2, F10): "no cached probe yet"
    is a lie when a file exists. The read is bounded to 65 bytes (F13): the
    strict grammar caps a well-formed cache at 64, so byte 65 alone already
    convicts -- no reason to slurp an arbitrarily large impostor file."""
    try:
        with open(Path(model_dir) / ".coli_ssd", "rb") as fh:
            data = fh.read(65)
    except OSError:
        return ("absent", None)
    kind, gbs, dev = parse_ssd_cache(data)
    if kind == "v2":
        try:
            if dev == os.stat(model_dir).st_dev:
                return ("ok", gbs)
        except OSError:
            pass
        return ("foreign", None)
    if kind == "legacy":
        return ("legacy", None)
    return ("garbage", None)


def read_ssd_probe(model_dir):
    """The measured GB/s as a float when the engine itself would trust the
    cache (ssd_probe_state "ok"), else None."""
    return ssd_probe_state(model_dir)[1]


# What doctor/plan say for a cache that exists but is not trusted (#386 r2,
# F10): each state names what will actually happen, never "no cached probe
# yet" while a file sits right there.
SSD_PROBE_PENDING = {
    "legacy": "legacy cache pending engine upgrade; re-measured on the next Metal+darwin start",
    "foreign": "cache from another volume; the engine will re-probe here",
    "garbage": "unreadable cache; the engine will re-probe",
}


def discover_gpus():
    if sys.platform == "darwin":
        return _discover_metal_gpus()
    # NVIDIA first; if there are none (or no nvidia-smi), fall back to ROCm/HIP so
    # a working AMD engine isn't planned CPU-only and --gpu N stops failing (#662).
    devices = _discover_nvidia_gpus()
    if devices:
        return devices
    devices = _discover_amd_gpus()
    if devices:
        return devices
    # Intel GPUs last, and only from a SYCL=1 build's own lister: before this an Intel host
    # with a SYCL engine was planned CPU-only ("no supported GPU detected"), four Arc Pro
    # B60 cards included.
    return _discover_intel_gpus()


def _discover_metal_gpus():
    """Return Apple Metal devices without pretending unified RAM is VRAM."""
    try:
        result = subprocess.run(
            ["system_profiler", "SPDisplaysDataType", "-json"],
            text=True, capture_output=True, check=True, timeout=10)
        displays = json.loads(result.stdout).get("SPDisplaysDataType", [])
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        return []
    devices = []
    for index, display in enumerate(displays):
        if not isinstance(display, dict):
            continue
        metal = display.get("spdisplays_mtlgpufamilysupport")
        if not metal:
            continue
        name = display.get("sppci_model") or display.get("_name")
        if not isinstance(name, str) or not name:
            continue
        # Apple Silicon has one unified pool. Its free capacity cannot be used
        # as an independent VRAM budget, so retain device identity only.
        devices.append({"index": index, "name": name,
                        "total_bytes": 0, "free_bytes": None,
                        "unified_memory": True, "backend": "metal"})
    return devices


def _filter_cuda_visible_devices(devices, visible=None):
    if visible is None:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return devices
    spec = visible.strip()
    if not spec or spec.lower() == "nodevfiles":
        return []
    by_index = {d["index"]: d for d in devices}
    selected = []
    seen = set()
    for raw_tok in spec.split(","):
        tok = raw_tok.strip()
        if not tok:
            break
        matched = None
        if re.fullmatch(r"\d+", tok):
            matched = by_index.get(int(tok))
        elif re.fullmatch(r"-\d+", tok):
            break
        else:
            low = tok.lower()
            exact = [d for d in devices if (d.get("uuid") or "").lower() == low]
            if len(exact) == 1:
                matched = exact[0]
            else:
                pref = [d for d in devices if (d.get("uuid") or "").lower().startswith(low)]
                if len(pref) == 1:
                    matched = pref[0]
        if matched is None:
            break
        phys = matched["index"]
        if phys in seen:
            continue
        seen.add(phys)
        copy = dict(matched)
        copy["physical_index"] = phys
        copy["index"] = len(selected)
        selected.append(copy)
    return selected


def _sycl_list_executable():
    """The SYCL backend's device lister, which a SYCL=1 build leaves beside the engines
    (sycl/tools/coli_sycl_list.cpp); None in any other build."""
    tool = Path(__file__).resolve().parent / "coli-sycl-list"
    return tool if tool.is_file() and os.access(tool, os.X_OK) else None


# why the last Intel discovery found nothing although the build has a lister: the plan
# names it, so a "no supported GPU detected" on a machine with cards says what to fix
_sycl_list_failure = None


def sycl_list_failure():
    """The SYCL lister's last failure in this process, in a line; None where it ran, or
    where there is no lister (not a SYCL build)."""
    return _sycl_list_failure


def _discover_intel_gpus():
    """Intel GPUs as the SYCL backend lists them: Level Zero's, in PCI order, under the
    ordinals COLI_GPUS and --gpu name, with the runtime's own total and free bytes. The
    lister opens no device and runs no kernel. Linux only, as SYCL=1 is, and only where
    the build is a SYCL one: with no lister there is no engine here that could use the card.

    A discrete card's free figure is its budget, as an NVIDIA card's. An integrated part
    (the lister's "integrated": the device shares the host's memory) keeps its numbers and
    is marked unified, as the GB10 is above. A device with no free-memory query (Level Zero
    without sysman) is reported with free_bytes None: found, not a budget (plans_placement).
    The integrated case is written from the runtime's documentation, not measured on one."""
    if not sys.platform.startswith("linux"):
        return []
    tool = _sycl_list_executable()
    if tool is None:
        return []
    global _sycl_list_failure
    try:
        result = subprocess.run([str(tool), "--json"], text=True, capture_output=True,
                                check=True, timeout=30)
        listed = json.loads(result.stdout)["devices"]
    except subprocess.CalledProcessError as error:
        # the usual case: the SYCL runtime's libraries are not on the path (the oneAPI
        # environment was not sourced), and the loader says so on stderr
        said = (error.stderr or "").strip().splitlines()
        _sycl_list_failure = (f"{tool.name} exited {error.returncode}" +
                              (f": {said[-1].strip()}" if said else ""))
        return []
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as error:
        _sycl_list_failure = f"{tool.name}: {error}"
        return []
    _sycl_list_failure = None
    devices = []
    for entry in listed if isinstance(listed, list) else []:
        if not isinstance(entry, dict):
            continue
        index, name, total, free = (entry.get(key) for key in
                                    ("index", "name", "total_bytes", "free_bytes"))
        # bool is an int in Python: a true/false where a number belongs is not a number
        if (not isinstance(index, int) or isinstance(index, bool) or index < 0
                or not isinstance(name, str) or not name
                or not isinstance(total, int) or isinstance(total, bool) or total <= 0):
            continue
        if not isinstance(free, int) or isinstance(free, bool) or free < 0:
            free = None
        device = {"index": index, "name": name, "total_bytes": total,
                  "free_bytes": None if free is None else min(free, total),
                  "unified_memory": entry.get("integrated") is True, "backend": "sycl"}
        for key in ("pci_address", "pci_device_id", "arch"):
            if isinstance(entry.get(key), str) and entry[key]:
                device[key] = entry[key]
        devices.append(device)
    return devices


def _discover_nvidia_gpus():
    # compute_cap last before uuid: a driver that predates compute_cap refuses
    # the whole query, and then the same without it (setup_hw.py does the same)
    result = None
    for fields_asked in ("index,name,memory.total,memory.free,compute_cap,uuid",
                         "index,name,memory.total,memory.free,uuid"):
        command = ["nvidia-smi", f"--query-gpu={fields_asked}", "--format=csv,noheader,nounits"]
        try:
            result = subprocess.run(command, text=True, capture_output=True, check=True, timeout=5)
            break
        except subprocess.CalledProcessError:
            continue
        except (OSError, subprocess.SubprocessError):
            return []
    if result is None:
        return []
    devices = []
    import csv
    for fields in csv.reader(result.stdout.splitlines()):
        fields = [f.strip() for f in fields]
        if len(fields) not in (4, 5, 6):
            continue
        cap = None
        uuid = None
        if len(fields) == 6:
            m = re.fullmatch(r"(\d+)\.(\d+)", fields[4])
            cap = (int(m.group(1)), int(m.group(2))) if m else None
            uuid = fields[5] or None
            fields = fields[:4]
        elif len(fields) == 5:
            m = re.fullmatch(r"(\d+)\.(\d+)", fields[4])
            if m:
                cap = (int(m.group(1)), int(m.group(2)))
            else:
                uuid = fields[4] or None
            fields = fields[:4]
        try:
            index = int(fields[0])
        except ValueError:
            continue
        # Unified-memory chips (e.g. NVIDIA GB10 Grace Blackwell) have no
        # discrete VRAM pool, so nvidia-smi reports memory.total/memory.free
        # as "[N/A]" rather than a number. Fall back to system RAM figures
        # in that case instead of silently dropping the GPU from discovery.
        try:
            total, free = int(fields[2]), int(fields[3])
        except ValueError:
            try:
                meminfo = Path("/proc/meminfo").read_text()
                total = int(re.search(r"MemTotal:\s+(\d+)", meminfo).group(1)) // 1024
                free = (memory_available() or 0) // (1024 * 1024)
            except (OSError, AttributeError, CgroupError):
                total = free = 0
        name = fields[1]
        unified = any(token in name.lower() for token in ("gb10", "jetson", "grace blackwell"))
        device = {"index": index, "name": name,
                  "total_bytes": total * 1024 * 1024,
                  "free_bytes": free * 1024 * 1024,
                  "unified_memory": unified}
        if cap:
            device["compute_cap"] = cap
        if uuid:
            device["uuid"] = uuid
        devices.append(device)
    return _filter_cuda_visible_devices(devices)


_HIPINFO_UNITS = {"B": 1, "KB": 1024, "MB": 1024 ** 2,
                  "GB": 1024 ** 3, "TB": 1024 ** 4}


def _hipinfo_executable():
    """Locate hipInfo.exe, preferring the runtime Colibri will actually bind.

    rocm-smi does not exist on Windows -- neither the HIP SDK installer nor a
    source build ships it -- so the rocm-smi probe below finds nothing there and
    every Windows AMD host planned CPU-only. hipInfo.exe is what both shipped
    SDKs do provide, and it sits in the same directory as amdhip64_7.dll.

    Lookup order, and why:

    1. ``COLI_HIP_RUNTIME_DIR`` -- the directory the loader binds the HIP
       runtime from (docs/windows.md). hipInfo lives beside amdhip64_7.dll
       there, so its answer describes the runtime the engine will actually
       load.
    2. ``HIP_PATH``\\bin -- the SDK root the Windows HIP SDK installer sets, and
       the same variable c/Makefile derives HIP_SDK_ROOT from.
    3. ``PATH``.

    The order is the point on a host carrying more than one HIP install: a
    stale ambient HIP_PATH must not describe the hardware through a runtime the
    engine is not going to bind. No install location is hardcoded.
    """
    if sys.platform != "win32":
        return None
    candidates = []
    runtime_dir = os.environ.get("COLI_HIP_RUNTIME_DIR")
    if runtime_dir:
        candidates.append(Path(runtime_dir.strip('"')) / "hipInfo.exe")
    hip_path = os.environ.get("HIP_PATH")
    if hip_path:
        candidates.append(Path(hip_path.strip('"')) / "bin" / "hipInfo.exe")
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    found = shutil.which("hipInfo")
    return Path(found) if found else None


def _hipinfo_bytes(value):
    """``"89.39 GB"`` -> bytes, or None. hipInfo divides by 1024 (it prints a
    65536-byte shared block as ``64.00 KB``), so the units are binary."""
    match = re.match(r"([0-9.]+)\s*([KMGT]?B)\b", (value or "").strip())
    if not match:
        return None
    try:
        return int(float(match.group(1)) * _HIPINFO_UNITS[match.group(2)])
    except (ValueError, KeyError, OverflowError):
        return None


def _parse_hipinfo(text):
    """Devices from hipInfo output, one block per ``device#`` line.

    A block that does not carry both a name and a total is dropped rather than
    completed with zeros: a half-trusted device is worse than no device,
    because the zeros would read as measurements.

    ``memInfo.free`` is deliberately NOT carried into ``free_bytes``. hipInfo
    does report it, but on integrated hardware it has not been qualified as a
    budget. On the validated gfx1151 host, four controlled rebooted sessions
    varying the firmware shared-memory limit reported the same 76.79 GiB total
    at the ~6, ~32 and ~64 GB settings -- about 12.8x the configured limit at
    the minimum -- and 93.00 GiB only at the ~123 GB maximum, with
    Windows-visible memory unchanged throughout. What that figure permits, and
    at what cost to the host, is a later slice; until then the value is
    observed and discarded, and ``free_bytes`` stays None. See
    plans_placement().
    """
    blocks = []
    current = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("device#"):
            index = stripped[len("device#"):].strip()
            current = {"index": int(index)} if index.isdigit() else None
            if current is not None:
                blocks.append(current)
            continue
        if current is None:
            continue
        key, sep, value = line.partition(":")
        if sep:
            current[key.strip()] = value.strip()
    devices = []
    for block in blocks:
        name = block.get("Name", "")
        total = _hipinfo_bytes(block.get("memInfo.total")
                               or block.get("totalGlobalMem"))
        if not name or not total:
            continue
        devices.append({"index": block["index"], "name": name,
                        "arch": block.get("gcnArchName", ""),
                        "total_bytes": total,
                        "free_bytes": None,
                        "unified_memory": block.get("isIntegrated") == "1"})
    return devices


def _discover_amd_gpus_windows():
    hipinfo = _hipinfo_executable()
    if hipinfo is None:
        return []
    try:
        result = subprocess.run([str(hipinfo)], text=True, capture_output=True,
                                check=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    return _parse_hipinfo(result.stdout)


def _discover_amd_gpus():
    """ROCm/HIP discovery. Windows goes through hipInfo (see above); everywhere
    else through rocm-smi (#662), which is absent on non-AMD hosts so this
    returns [] there. rocm-smi --showmeminfo vram reports BYTES (unlike
    nvidia-smi's MiB), so no unit scaling. Column names drift across ROCm
    versions, so match them by substring rather than position. The rocm-smi
    branch remains VERIFY-on-AMD-hardware (labelled hardware-owner-needed) --
    authored without a ROCm host to test against."""
    if sys.platform == "win32":
        return _discover_amd_gpus_windows()
    command = ["rocm-smi", "--showmeminfo", "vram", "--showproductname", "--csv"]
    try:
        result = subprocess.run(command, text=True, capture_output=True, check=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return []
    import csv
    rows = list(csv.DictReader(result.stdout.splitlines()))
    if not rows:
        return []

    def find_col(row, *needles):
        for key in row:
            low = (key or "").lower()
            if all(n in low for n in needles):
                return key
        return None

    devices = []
    for i, row in enumerate(rows):
        dev = (row.get("device") or "").strip()
        m = re.search(r"(\d+)", dev)
        index = int(m.group(1)) if m else i
        total_col = find_col(row, "vram", "total", "memory")
        used_col = find_col(row, "vram", "used")
        name_col = (find_col(row, "card", "series") or find_col(row, "card", "model")
                    or find_col(row, "product"))
        try:
            total = int((row.get(total_col) or "0").strip())
        except (ValueError, TypeError):
            total = 0
        try:
            used = int((row.get(used_col) or "0").strip())
        except (ValueError, TypeError):
            used = 0
        free = max(total - used, 0)
        name = (row.get(name_col) or "").strip() if name_col else ""
        devices.append({"index": index, "name": name or f"AMD GPU {index}",
                        "total_bytes": total, "free_bytes": free,
                        "unified_memory": False})
    return devices


#: The oldest compute capability an engine's CUDA tier is built for by default, and
#: what reaches older cards (docs/deepseek-v4.md).
CUDA_TIER_FLOOR = {
    "deepseek_v4": ((8, 0), "a build with CUDA_ARCH=portable-pre-ampere NO_TC=1 (CUDA <= 12.9) runs on Pascal, Volta and Turing"),
}


def plans_placement(gpu):
    """Whether a discovered device's memory is qualified to drive placement.

    Discovery is a fact; a placement budget is a policy decision, and the two
    are not the same thing. ``free_bytes`` normally carries both, because a
    discrete card's free VRAM *is* the budget. It is ``None`` for a device that
    exists and is worth reporting but whose free memory has not been qualified
    as a Colibri budget -- today, a Windows AMD part found through hipInfo,
    where the GPU and the host draw on one physical pool and the relationship
    between the runtime's free figure and host-available memory has not been
    measured.

    ``None`` is deliberately distinct from ``0``. Zero is a measurement ("the
    card is full") and keeps every behaviour it has always had. ``None`` says
    "not measured in a way this planner may spend", which is a different claim
    and must not silently collapse into the other -- hence ``is not None``
    rather than a truthiness test.
    """
    return gpu.get("free_bytes") is not None


def _physical_cores_warn(message):
    """Visibility for a mis-detected core count: a silent "1" here becomes
    OMP_NUM_THREADS=1 and pins the whole run to a single core (#325). Emit on
    stderr so it surfaces in the [PLAN]/[OMP] stream without being swallowed."""
    print(f"[plan] warning: {message}", file=sys.stderr)


def apple_team(tiers):
    """Apple Silicon's team out of its perflevel tiers, fastest first, as
    (logical CPUs, name or None): every tier but the efficiency ones (omp_tune.h
    coli_apple_team, the same rule). The names decide when every tier has one: an
    M5 Pro's two tiers are Super and Performance, neither of them efficiency
    (#2938). Without them the last tier is taken for the efficiency one, as on an
    M1-M4 (P + E) and an M6 (Super + Performance + Efficiency, #2194). One tier,
    or only efficiency tiers: every core."""
    named = all(name is not None for _, name in tiers)
    kept = sum(cpus for i, (cpus, name) in enumerate(tiers)
               if cpus > 0 and (name != "Efficiency" if named else (len(tiers) == 1 or i < len(tiers) - 1)))
    return kept or sum(cpus for cpus, _ in tiers if cpus > 0)


def physical_cpu_count():
    """Number of physical CPU cores (not SMT siblings).

    Per-expert matmul regions are tiny and back-to-back; two SMT siblings share
    one AVX-512 unit and contend, so logical (SMT) counts over-subscribe and
    hurt throughput. We want true physical cores. A silent 1 here propagates to
    OMP_NUM_THREADS=1 and pins the run to one core (#325), so every fallback
    must be visible, never just ``or 1``.
    """
    if sys.platform == "win32":
        # Contiamo i core fisici veri con GetLogicalProcessorInformationEx
        # (RelationProcessorCore). Le firme vanno dichiarate: su Python a 64 bit
        # una WinAPI non dichiarata ritorna c_int (32 bit) e riceve i puntatori
        # come c_int di default, quindi il probe puo' fallire silenziosamente.
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            k32.GetLogicalProcessorInformationEx.argtypes = [
                ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
            k32.GetLogicalProcessorInformationEx.restype = ctypes.c_int
            need = ctypes.c_ulong(0)
            k32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(need))
            buf = (ctypes.c_char * need.value)()
            if k32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(need)):
                raw, cores, off = bytes(buf), 0, 0
                while off + 8 <= need.value:
                    relationship = int.from_bytes(raw[off:off + 4], "little")
                    size = int.from_bytes(raw[off + 4:off + 8], "little")
                    if size <= 0:
                        break
                    if relationship == 0:  # RelationProcessorCore
                        cores += 1
                    off += size
                if cores:
                    return cores
            _physical_cores_warn("GetLogicalProcessorInformationEx returned no cores")
        except (OSError, ValueError, AttributeError) as error:
            _physical_cores_warn(f"Windows core probe failed: {error}")
    if sys.platform == "darwin":
        # Apple Silicon: every core but the efficiency tier's paces barriered expert
        # matmuls (omp_tune.h coli_physical_cores, the same rule). The tiers are
        # hw.perflevel0 .. hw.perflevel(N-1), fastest first, each with its name;
        # apple_team picks them.
        def sysctl_text(name):
            result = subprocess.run(["sysctl", "-n", name], text=True, capture_output=True,
                                    check=True, timeout=5)
            return result.stdout.strip()

        def sysctl_int(name):
            return int(sysctl_text(name))

        def tier_name(i):
            try:
                return sysctl_text(f"hw.perflevel{i}.name") or None
            except (OSError, subprocess.SubprocessError):
                return None
        try:
            levels = min(sysctl_int("hw.nperflevels"), 16)
            cores = apple_team([(sysctl_int(f"hw.perflevel{i}.logicalcpu"), tier_name(i))
                                for i in range(levels)]) if levels >= 1 else 0
            if cores > 0:
                return cores
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        try:
            cores = sysctl_int("hw.perflevel0.logicalcpu")
            if cores > 0:
                return cores
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        try:
            result = subprocess.run(["sysctl", "-n", "hw.physicalcpu"], text=True,
                                    capture_output=True, check=True, timeout=5)
            cores = int(result.stdout.strip())
            if cores > 0:
                return cores
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            _physical_cores_warn(f"sysctl core probe failed: {error}")
    if sys.platform.startswith("freebsd"):
        # kern.smp.cores counts a core once, whatever kern.smp.threads_per_core is
        # (omp_tune.h coli_physical_cores, the same sysctl). There is no lscpu here.
        try:
            result = subprocess.run(["sysctl", "-n", "kern.smp.cores"], text=True,
                                    capture_output=True, check=True, timeout=5)
            cores = int(result.stdout.strip())
            if cores > 0:
                return cores
            _physical_cores_warn("kern.smp.cores reported no cores")
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            _physical_cores_warn(f"sysctl core probe failed: {error}")
    try:
        # Ask lscpu for exactly core,socket and dedupe on (core, socket).
        # Counting un-deduplicated rows would return logical threads (SMT),
        # which was the original over-subscription bug. Empty fields ("-")
        # mark an offline core/socket and fail int() -> skipped.
        #
        # Column layout robustness: `lscpu -p=<list>` emits *exactly* the
        # requested columns (no CPU prefix), while bare `lscpu -p` prepends
        # CPU. We requested two columns, but take the LAST TWO fields so the
        # parser stays correct whether or not a CPU column is present
        # (JustVugg review: the previous fields[1]/fields[2] indexing assumed
        #  a 3-column layout and regressed 2-column output to the logical
        # count -- the opposite of the fix).
        result = subprocess.run(["lscpu", "-p=core,socket"], text=True,
                                capture_output=True, check=True, timeout=5)
        cores = set()
        for line in result.stdout.splitlines():
            if not line or line.startswith("#"):
                continue
            fields = line.split(",")
            if len(fields) < 2:
                continue
            try:
                core, socket = int(fields[-2]), int(fields[-1])
            except ValueError:
                continue  # "-" for an offline core/socket
            cores.add((core, socket))
        if cores:
            return len(cores)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        _physical_cores_warn(f"lscpu core probe failed: {error}")
    logical = os.cpu_count()
    if not logical:
        _physical_cores_warn(
            "could not detect any CPU cores; falling back to 1. "
            "Set OMP_NUM_THREADS manually to fix single-core decode (#325).")
        return 1
    _physical_cores_warn(
        f"physical-core probes unavailable; using {logical} logical CPUs "
        f"(SMT may over-subscribe). Set OMP_NUM_THREADS to physical cores if slow.")
    return logical


def _cpulist(text):
    """The CPUs of a sysfs list ("0-11,16") as a set; empty on a malformed one."""
    cpus = set()
    for part in text.strip().split(","):
        if not part:
            continue
        try:
            lo, _, hi = part.partition("-")
            cpus.update(range(int(lo), int(hi or lo) + 1))
        except ValueError:
            return set()
    return cpus


def performance_core_count():
    """The performance cores of a hybrid x86 CPU (Intel's P and E cores), else None.

    An OpenMP team meets at a barrier after every matmul, so its slowest thread sets the
    pace, as on Apple Silicon (physical_cpu_count leaves the efficiency cores out there,
    #707). Measured on an i5-13500 (6 P + 8 E cores), Qwen3.8 IQ2_XS on the CPU alone,
    four runs each: the 6 P-cores decoded at 9.40 tok/s against 9.00 for all 14 and
    prefilled 1.7% faster. None on a CPU with one kind of core, or where the probe
    cannot tell (the caller keeps the physical count)."""
    if sys.platform == "win32":
        # PROCESSOR_RELATIONSHIP's EfficiencyClass (byte 9 of a RelationProcessorCore
        # record): larger is faster; one value for every core means one kind of core
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            k32.GetLogicalProcessorInformationEx.argtypes = [
                ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
            k32.GetLogicalProcessorInformationEx.restype = ctypes.c_int
            need = ctypes.c_ulong(0)
            k32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(need))
            buf = (ctypes.c_char * need.value)()
            if not k32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(need)):
                return None
            return _windows_performance_cores(bytes(buf)[:need.value])
        except (OSError, ValueError, AttributeError):
            return None
    if sys.platform.startswith("linux"):
        return _linux_performance_cores(Path("/sys"))
    return None


def _linux_cores(sysfs):
    """A Linux CPU's cores, each (first CPU, its SMT sibling list, performance core?), and
    whether there are both kinds, as omp_tune.h's coli_linux_cores reads them. The kind from,
    in order: Intel's hybrid PMU lists (cpu_core the P-cores; cpu_atom, and cpu_lowpower for the
    LP E-cores of Meteor Lake and Arrow Lake-H, which are in neither of the others); else each
    core's cpu_capacity (ARM's big.LITTLE); else its cpuinfo_max_freq (AMD's Zen 5c cores, whose
    capacity reads the same): under 90% of the largest is an efficiency core, so a favoured core
    a few percent faster does not split a CPU of one kind. None where /sys cannot be read."""
    cpu_dir = sysfs / "devices/system/cpu"
    cores, seen = [], set()
    try:
        cpus = sorted(int(d.name[3:]) for d in cpu_dir.iterdir() if re.fullmatch(r"cpu\d+", d.name))
    except OSError:
        return None
    for cpu in cpus:
        try:
            sib = (cpu_dir / f"cpu{cpu}/topology/thread_siblings_list").read_text(encoding="ascii").strip()
        except OSError:
            continue   # offline
        if sib and sib not in seen:
            seen.add(sib)
            cores.append([cpu, sib, True])
    if not cores:
        return None

    def read(path):
        try:
            return path.read_text(encoding="ascii")
        except OSError:
            return None
    p = read(sysfs / "devices/cpu_core/cpus")
    e = read(sysfs / "devices/cpu_atom/cpus")
    lp = read(sysfs / "devices/cpu_lowpower/cpus")
    known = False
    if p is not None and (e is not None or lp is not None):
        pc, other = _cpulist(p), _cpulist(e or "") | _cpulist(lp or "")
        for c in cores:
            c[2] = c[0] in pc and c[0] not in other
        known = True
    for what in ("cpu_capacity", "cpufreq/cpuinfo_max_freq"):
        if known:
            break
        caps = []
        for c in cores:
            v = read(cpu_dir / f"cpu{c[0]}/{what}")
            try:
                caps.append(int(v))
            except (TypeError, ValueError):
                caps = None
                break
        if not caps or min(caps) <= 0 or min(caps) * 10 >= max(caps) * 9:
            continue
        for c, cap in zip(cores, caps):
            c[2] = cap * 10 >= max(caps) * 9
        known = True
    perf = sum(c[2] for c in cores)
    hybrid = known and 0 < perf < len(cores)
    if not hybrid:
        for c in cores:
            c[2] = True
    return [tuple(c) for c in cores], hybrid


def _linux_performance_cores(sysfs):
    """performance_core_count's Linux half: the performance cores of _linux_cores, None on a
    CPU of one kind."""
    got = _linux_cores(sysfs)
    if not got or not got[1]:
        return None
    return sum(1 for c in got[0] if c[2]) or None


def omp_places(sysfs=None):
    """OMP_PLACES for a team that must start on the performance cores, as omp_tune.h's
    coli_omp_places writes it: every core a place, the performance ones first, so
    OMP_PROC_BIND=close puts a team of their count on them (Intel numbers its P-cores first
    anyway; an ARM board or an AMD part with Zen 5c cores may not). "cores" on a CPU of one
    kind, or off Linux."""
    if sysfs is None:
        if not sys.platform.startswith("linux"):
            return "cores"
        sysfs = Path("/sys")
    got = _linux_cores(sysfs)
    if not got or not got[1]:
        return "cores"
    order = [c for c in got[0] if c[2]] + [c for c in got[0] if not c[2]]
    places = []
    for c in order:
        cpus = sorted(_cpulist(c[1]))
        if not cpus:
            return "cores"
        places.append("{" + ",".join(map(str, cpus)) + "}")
    return ",".join(places)


def _windows_performance_cores(raw):
    """performance_core_count's Windows half, on GetLogicalProcessorInformationEx's buffer."""
    classes, off = [], 0
    while off + 10 <= len(raw):
        relationship = int.from_bytes(raw[off:off + 4], "little")
        size = int.from_bytes(raw[off + 4:off + 8], "little")
        if size <= 0 or off + size > len(raw):
            return None
        if relationship == 0:  # RelationProcessorCore
            classes.append(raw[off + 9])
        off += size
    if not classes or len(set(classes)) < 2:
        return None
    return classes.count(max(classes))


def _cgroup_cpu_memberships(proc_cgroup_path):
    """``(v2 path, v1 cpu path)`` from ``/proc/self/cgroup``, ``None`` for an absent file.

    Only the two records the CPU probe reads: the v2 one and the v1 hierarchy whose
    controllers include ``cpu`` (``cpu,cpuacct`` on most systems)."""
    present, raw = _read_bounded_bytes(
        proc_cgroup_path, _CGROUP_MEMBERSHIP_MAX_BYTES, "cgroup membership file")
    if not present:
        return None
    v2_path = v1_path = None
    for line in _proc_lines(raw, "cgroup membership file"):
        fields = line.split(b":", 2)
        if len(fields) != 3:
            raise CgroupFormatError(f"malformed cgroup membership record: {line!r}")
        hierarchy, controllers, member_path = fields
        if hierarchy == b"0" and not controllers:
            v2_path = _decode_cgroup_membership_path(member_path, "cgroup membership path")
        elif b"cpu" in controllers.split(b","):
            v1_path = _decode_cgroup_membership_path(member_path, "cgroup membership path")
    return (v2_path, v1_path)


def _cgroup_cpu_limit_of(directory, v1=False):
    """``(controls_present, cpus_or_none)`` for one cgroup: v2 ``cpu.max`` is
    ``"<quota> <period>"`` or ``"max <period>"`` (no quota); v1 is ``cpu.cfs_quota_us``
    (-1: no quota) over ``cpu.cfs_period_us``. A present but malformed file raises."""
    directory = Path(directory)
    if not v1:
        path = directory / "cpu.max"
        present, text = _read_bounded_ascii(path, _CGROUP_VALUE_MAX_BYTES, "cgroup cpu limit")
        if not present:
            return (False, None)
        match = re.fullmatch(r"(max|\d{1,20}) (\d{1,20})\n?", text)
        if match is None or int(match.group(2)) == 0 or match.group(1) == "0":
            raise CgroupFormatError(f"malformed cgroup cpu limit: {path}")
        if match.group(1) == "max":
            return (True, None)
        return (True, int(match.group(1)) / int(match.group(2)))
    quota_path = directory / "cpu.cfs_quota_us"
    period_path = directory / "cpu.cfs_period_us"
    present, text = _read_bounded_ascii(quota_path, _CGROUP_VALUE_MAX_BYTES, "cgroup cpu quota")
    if not present:
        return (False, None)
    match = re.fullmatch(r"(-1|\d{1,20})\n?", text)
    if match is None or match.group(1) == "0":
        raise CgroupFormatError(f"malformed cgroup cpu quota: {quota_path}")
    if match.group(1) == "-1":
        return (True, None)
    present, text = _read_bounded_ascii(period_path, _CGROUP_VALUE_MAX_BYTES, "cgroup cpu period")
    period = re.fullmatch(r"(\d{1,20})\n?", text) if present else None
    if period is None or int(period.group(1)) == 0:
        raise CgroupFormatError(f"malformed or missing cgroup cpu period: {period_path}")
    return (True, int(match.group(1)) / int(period.group(1)))


def _cgroup_cpu_walk(views, member, v1=False):
    """``(controls_seen, tightest quota in CPUs)``, each view walked from the member's
    directory up to its mount point, as the memory probe walks it."""
    seen = False
    cpus = None
    for mount in views:
        suffix = member[len(mount.root):]
        for depth in range(len(suffix), -1, -1):
            present, value = _cgroup_cpu_limit_of(
                mount.mount_point.joinpath(*suffix[:depth]), v1=v1)
            seen = seen or present
            if value is not None:
                cpus = value if cpus is None else min(cpus, value)
    return (seen, cpus)


def cgroup_cpu_quota(cgroup_root=Path("/sys/fs/cgroup"),
                     proc_cgroup_path=Path("/proc/self/cgroup"),
                     proc_mountinfo_path=Path("/proc/self/mountinfo")):
    """The tightest CPU quota on this process's cgroup and its ancestors, in CPUs
    (7.65 for a ``cpu.max`` of ``765000 100000``), or ``None``: no quota, not Linux,
    or nothing that could be read.

    A container's quota throttles a team larger than it as soon as the team has spent
    the period's share, whatever the host's core count: 48 threads under a quota of
    7.65 CPUs decoded Qwen3.6 at 18-21 tok/s against 134 with 7 (#2914). The engines
    read the same files (compat.h, compat_cgroup_cpu_limit). Unlike the memory probe
    this one fails open: an input it cannot read leaves the team as it was."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        memberships = _cgroup_cpu_memberships(proc_cgroup_path)
        if memberships is None:
            return None
        v2_member, v1_member = memberships
        mounts = _read_cgroup_mounts(proc_mountinfo_path)
        if mounts is None:
            root = Path(cgroup_root)
            probes = ((root, v2_member, False), (root / "cpu", v1_member, True),
                      (root / "cpu,cpuacct", v1_member, True), (root, v1_member, True))
            for base, member, v1 in probes:
                if member is None:
                    continue
                seen, cpus = _cgroup_cpu_walk([_fixed_root_view(base, v1=v1)], member, v1=v1)
                if seen:
                    return cpus
            return None
        for member, v1 in ((v2_member, False), (v1_member, True)):
            if member is None:
                continue
            views = _resolve_cgroup_hierarchy(mounts, member, v1=v1, controller="cpu")
            seen, cpus = _cgroup_cpu_walk(views, member, v1=v1)
            if seen:
                return cpus
        return None
    except (CgroupError, OSError, ValueError):
        return None


def allowed_cpu_count():
    """The CPUs this process may run on when that is fewer than the machine's online
    CPUs (a container's cpuset, a ``taskset``), else ``None``. lscpu and sysfs count
    the host's cores whatever the affinity mask says."""
    getter = getattr(os, "sched_getaffinity", None)
    if getter is None:
        return None
    try:
        allowed = len(getter(0))
    except OSError:
        return None
    online = os.cpu_count() or 0
    return allowed if 0 < allowed < online else None


def bound_team(cores, quota_cpus=None, allowed_cpus=None):
    """``cores`` no larger than the CPUs the process may run on and no larger than its
    CPU quota, floored (7.65 CPUs: 7 threads) and at least one."""
    team = cores
    if allowed_cpus and allowed_cpus < team:
        team = allowed_cpus
    if quota_cpus is not None and quota_cpus > 0:
        team = min(team, max(1, int(quota_cpus)))
    return team


def default_omp_team(env, threads):
    """Give `env` the launcher's default OpenMP team unless the user chose one, and say it is
    a default (COLI_OMP_TEAM_AUTO): an engine leaves a user's OMP_NUM_THREADS alone, but a
    count it is told is ours it may still lower when it measures that the machine does not
    give it that many CPUs at once (omp_tune.h's team probe: a busy host under WSL or a VM)."""
    if "OMP_NUM_THREADS" not in env:
        env["OMP_NUM_THREADS"] = str(threads)
        env["COLI_OMP_TEAM_AUTO"] = "1"


def team_cpu_count():
    """The OpenMP team a launch defaults to: the performance cores of a hybrid CPU
    (performance_core_count), else the physical cores (physical_cpu_count), no more
    than the CPUs the process may run on (allowed_cpu_count) or its container's CPU
    quota lets run at once (cgroup_cpu_quota, #2914). The launcher sets
    OMP_NUM_THREADS from this, and an engine given OMP_NUM_THREADS sizes nothing
    itself, so this is where a container's limits must be seen."""
    return bound_team(performance_core_count() or physical_cpu_count(),
                      cgroup_cpu_quota(), allowed_cpu_count())


def _resolve_physical_cores(physical_cpus):
    """Coerce the build_plan() physical-core argument to a sane positive int.

    A None/0/None-ish value reaching here means physical_cpu_count() already
    warned; clamp to 1 (so the engine always gets a positive team size) but keep
    that clamp visible rather than silently masking it as the old ``max(1, int())``
    did (#325)."""
    try:
        count = int(physical_cpus or 0)
    except (TypeError, ValueError):
        count = 0
    if count < 1:
        _physical_cores_warn(
            "physical core count resolved to 0; defaulting to 1. "
            "Set OMP_NUM_THREADS to fix single-core decode (#325).")
        return 1
    return count


def cpu_socket_count():
    """Return the number of physical CPU sockets visible to this process."""
    if not sys.platform.startswith("linux"):
        return 1
    try:
        result = subprocess.run(["lscpu", "-p=socket"], text=True,
                                capture_output=True, check=True, timeout=5)
        sockets = {int(line) for line in result.stdout.splitlines()
                   if line and not line.startswith("#")}
        if sockets:
            return len(sockets)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return 1


def memory_node_count():
    """The memory nodes the kernel reports (Linux); 1 elsewhere or when unknown.

    Not the socket count: a Xeon Platinum 8580 is one socket with two nodes of
    four memory channels each, and spreading a CPU run's weights over both is
    what gains the bandwidth (qwen36's COLI_NUMA)."""
    if not sys.platform.startswith("linux"):
        return 1
    try:
        nodes = [name for name in os.listdir("/sys/devices/system/node")
                 if name.startswith("node") and name[4:].isdigit()]
    except OSError:
        return 1
    return max(1, len(nodes))


def qwen36_cpu_team(team_threads, memory_nodes, has_gpu, engine_group):
    """qwen36 on the CPU of a host with several memory nodes: a team of one node's worth of
    cores, or None where the rule does not apply (another engine, one node, a card in the plan).

    Measured on Qwen3.6 35B A3B int4, a one-socket Xeon of 60 cores in two memory nodes, the
    memory spread over the nodes (COLI_NUMA=1), 1,000 new tokens, two runs each: 30 threads
    46.9 and 47.7 tok/s, 40 threads 45.6 and 46.5, 45 threads 45.5 and 46.4, 60 threads 40.0
    and 41.9; the same tokens and the same score at 30 as at 60. The decode is bound by the
    memory channels, and more threads than a node's cores add contention, not bandwidth.
    The tuning sweep keeps the whole count as a candidate (candidate_steps: the cores and
    half of them), so a host where this does not hold can still measure its way back."""
    if engine_group != "qwen36" or has_gpu or memory_nodes <= 1:
        return None
    return max(1, int(team_threads) // int(memory_nodes))


def _auto_tune(bottleneck_class, projected_hit, gpus, cpu_sockets, plan_has_metal,
               engine_group=None, unified=False, memory_nodes=1):
    """Derive tuning knobs from the bottleneck classification."""
    tune = {}
    has_gpu = bool(gpus)
    n_gpu = len(gpus)

    # qwen36 reads one of the knobs below: COLI_NUMA=1 spreads a CPU run's pages
    # over every memory node (set_mempolicy at start, before the weights are
    # read). Worth it where there is more than one node and no device tier:
    # Qwen3.6 35B int4 on a one-socket Xeon with two nodes, 60 threads, went
    # from 34 to 36 tok/s to 43 with it. With a card the engine leaves it off.
    if engine_group == "qwen36":
        if memory_nodes > 1 and not has_gpu:
            tune["COLI_NUMA"] = {"value": "1",
                                 "reason": "CPU run, several memory nodes: spread the weights over all of them"}
        # A card run keeps a CPU team for the router, the norms and the experts that did not
        # fit the card; unbound, that team is unstable. Measured on two Arc Pro B60 (Qwen3.6 35B
        # int4, 60 threads, 400 tokens): unbound 84.5, 82.4, 83.8, 13.9, 65.6, 65.6 tok/s, the
        # slow runs spending their time fetching experts for the host (28.6 ms a token against
        # 5.1 of compute); OMP_PROC_BIND=close 83.0 to 83.8 in seven runs; the wait policy
        # (active or passive) made no difference. A card run does not re-exec through
        # omp_tune.h, so the engine's own binding does not apply; the plan sets it. An explicit
        # OMP_PROC_BIND in the environment wins (environment_for_plan uses setdefault).
        if has_gpu:
            tune["OMP_PROC_BIND"] = {"value": "close",
                                     "reason": "card run: bind the CPU team; unbound it collapses at times (measured 84 or 14 tok/s)"}
        return tune

    # glm53 has its own loader/cache controls and does not consume the generic
    # DRAFT/PIPE/PIN/NUMA knobs below. Recommending them is worse than leaving
    # them unset because `coli tune` then reports changes the engine ignores.
    # The same holds for every engine but colibri.c: DRAFT, PIPE, COLI_CUDA_PIPE,
    # COLI_NUMA and PIN_GB have no reader anywhere else.
    if engine_group is not None and engine_group != "colibri-core":
        return tune

    # MTP: costs more than it saves when compute-bound (#389 measured 42% loss)
    # or streaming-bound (#467 measured 32% loss under CUDA at 85% hit).
    # EXCEPTION: an explicit COLI_CUDA_MTP=1 in the environment is a documented
    # opt-in to test speculation under CUDA (glm.c resolves DRAFT=-1 -> 3 only
    # when it sees the var). Exporting DRAFT=0 here preempted that auto path,
    # so the opt-in was silently inert on the Windows bare-run/auto-tier flows
    # (#467): respect it and let the engine's auto path take over. Unset still
    # gets DRAFT=0 -> MTP off, which is the measured-correct default.
    if os.environ.get("COLI_CUDA_MTP") == "1":
        pass  # explicit opt-in: leave DRAFT to the engine's auto resolution
    elif bottleneck_class == "compute":
        tune["DRAFT"] = {"value": "0",
                         "reason": "compute-bound: MTP batch overhead exceeds yield"}
    elif bottleneck_class == "disk" and projected_hit < 0.90:
        tune["DRAFT"] = {"value": "0",
                         "reason": "low hit rate: MTP widens expert union, adds disk reads"}
    # otherwise leave DRAFT unset (engine default: auto)

    # PIPE: resident pipeline mode depends on GPU count
    if has_gpu and n_gpu == 1:
        tune["COLI_CUDA_PIPE"] = {"value": "1",
                                  "reason": "single GPU: S=1 pipeline gate"}
    elif has_gpu and n_gpu > 1:
        tune["COLI_CUDA_PIPE"] = {"value": "2",
                                  "reason": "multi-GPU: residual stays on-device across layers"}
    elif not has_gpu and bottleneck_class == "disk":
        tune["PIPE"] = {"value": "1",
                        "reason": "overlap disk reads with resident expert compute"}
    # A GPU that shares the host's memory (a GB10) streaming from its NVMe: the expert reads
    # O_DIRECT and queued (the Windows launcher's defaults, plus io_uring's queue). GLM-5.3
    # int4-g64 (419 GB) on a DGX Spark: buffered reads 0.6 GB/s, ~20 s a token cold; these
    # 2.2-3.8 GB/s, a 12-token prompt 44 -> 15 s, decode 0.3 -> 0.5 tok/s.
    if has_gpu and unified and bottleneck_class == "disk":
        for key, value, reason in (
                ("DIRECT", "1", "unified-memory GPU streaming from NVMe: O_DIRECT expert reads"),
                ("PIPE", "1", "overlap disk reads with expert compute"),
                ("PILOT_REAL", "1", "real cross-layer prefetch loads"),
                ("URING", "1", "queued expert reads (io_uring)"),
                ("PIPE_WORKERS", "32", "queue depth for the NVMe")):
            tune[key] = {"value": value, "reason": reason}

    # NUMA: selective interleave for GPU hosts, blanket hint for CPU-only
    if cpu_sockets > 1 and has_gpu:
        tune["COLI_NUMA"] = {"value": "1",
                             "reason": "multi-socket + GPU: interleave expert slabs, protect DMA buffers"}
    elif cpu_sockets > 1 and not has_gpu:
        tune["COLI_NUMA"] = {"value": "1",
                             "reason": "multi-socket CPU-only: interleave expert slabs across nodes"}
        tune["_numa_hint"] = "numactl --interleave=all may perform better on CPU-only hosts"

    # OMP: kill hot-thread spin when GPU/Metal owns the power budget
    if plan_has_metal:
        tune["COLI_NO_OMP_TUNE"] = {"value": "1",
                                    "reason": "Metal: OMP spin-wait steals GPU power budget"}

    # PIN: fully resident if RAM allows and no GPU tier competes
    if projected_hit >= 0.99 and not has_gpu:
        tune["PIN_GB"] = {"value": "all",
                          "reason": "enough RAM for full expert residency"}

    return tune


def _next_actions(bottleneck_class, projected_hit, probe_state, probe_gbs,
                  planning_gpus):
    """Turn the capacity diagnosis into bounded, evidence-producing work.

    These are deliberately not more automatic knobs.  The planner may spend
    measured capacity, but it must not invent bandwidth or claim that a larger
    tier will improve end-to-end decode without a run on this machine.
    """
    actions = []
    if bottleneck_class == "disk":
        if probe_gbs is None:
            actions.append({
                "id": "measure-storage",
                "priority": "required",
                "reason": ("cold experts remain on disk and no trusted storage probe is available; "
                           "from a source checkout, replace <model-shard> with an existing "
                           "model weight file of at least 38 MiB on the model drive"),
                "command": 'make -C c iobench && ./c/iobench "<model-shard>" 19 64 8 1',
            })
        actions.append({
            "id": "measure-residency",
            "priority": "recommended",
            "reason": f"projected expert residency is {projected_hit:.0%}",
            "command": "coli tune --model <model>",
        })
        if len(planning_gpus) > 1:
            actions.append({
                "id": "profile-interconnect",
                "priority": "recommended",
                "reason": "multiple GPU tiers can move the bottleneck from storage to interconnect",
                "command": "PROF=1 coli run --auto-tier --model <model> <prompt>",
            })
    elif bottleneck_class == "mixed":
        actions.append({
            "id": "profile-overlap",
            "priority": "recommended",
            "reason": "CPU expert tail and GPU work must be timed separately before retuning placement",
            "command": "PROF=1 coli run --auto-tier --model <model> <prompt>",
        })
    elif bottleneck_class in ("compute", "memory"):
        actions.append({
            "id": "measure-kernels",
            "priority": "recommended",
            "reason": "weights are resident; kernel and memory-bandwidth timings decide the next optimization",
            "command": "PROF=1 coli run --auto-tier --model <model> <prompt>",
        })
    return actions


POLICIES = {
    "quality": {"preserve_quantization": True, "preserve_router": True},
    "balanced": {"preserve_quantization": True, "preserve_router": True},
    "experimental-fast": {"preserve_quantization": False, "preserve_router": False},
}


def _family_expert_cache_knob(family_id, cache_bytes):
    """Env var that actually sizes the expert LRU, when it is not RAM_GB.

    Kimi K3 reads K3_EXPERT_GB (default 8) and treats RAM_GB as a ceiling;
    main() never takes argv as a cap. GLM-5.3 reads GLM53_EXPERT_GB and never
    RAM_GB. Exporting only RAM_GB therefore left both engines on their own
    default cache under --auto-tier.
    """
    if (not isinstance(cache_bytes, int) or isinstance(cache_bytes, bool)
            or cache_bytes <= 0):
        return None
    if family_id == "kimi":
        return ("K3_EXPERT_GB",
                "Kimi K3 sizes the expert LRU from K3_EXPERT_GB; RAM_GB is only a ceiling")
    if family_id == "glm53":
        return ("GLM53_EXPERT_GB",
                "GLM-5.3 sizes the expert LRU from GLM53_EXPERT_GB, not RAM_GB")
    return None


# The context a chat server starts with when the operator set none. Each family's own
# default (4096-8192) is what its engine assumes standing alone; a chat in `coli web` or
# `coli chat` outgrew it in a few long answers (and was then compacted, or before that
# refused). The step chosen is the largest whose conversation state, for every KV slot,
# takes at most this share of the memory there is: the expert cache keeps the rest.
# Up to CHAT_CONTEXT_AGENT the share is larger: coding agents do not run below 64k
# (Hermes Agent refuses a smaller window, OpenClaw's system prompt alone is about 17k
# tokens), so a server that could hold 64k and gave 32k left them nothing to work with.
CHAT_CONTEXT_STEPS = (16384, 32768, 65536, 131072, 262144)
CHAT_CONTEXT_SHARE = 0.10
CHAT_CONTEXT_AGENT = 65536
CHAT_CONTEXT_AGENT_SHARE = 0.25
# The engines that size their expert cache from the plan and cannot start without a
# slot a layer (cap_for_arch): the plan reserves their workspace at the full context,
# so the step counts it beside the state. DeepSeek V4.1 prefills a prompt in one
# forward, about 200 KB a token: on a 64 GB box the 262144 the state alone allowed
# took 53.7 GB of workspace, left the cache no slot, and `coli serve` did not start.
CHAT_CONTEXT_WORKSPACE = ("deepseek_v41", "mimo")


def _chat_state_bytes(family_id, geometry, env):
    """A step's conversation state as chat_context counts it: as the engine holds it (K and V as
    float16 where it rounds them, _engine_state_bytes), and the planner's float32 bytes where CUDA
    runs the model (COLI_CUDA=1), so a card's mirrors do not follow a wider default context
    (#2900). Counted as float32 everywhere, Qwen4-35B-A3B's 65536 (3.0 GB, 1.7 as the engine holds
    it) wanted 12.1 GB of free memory: a 29 GB box with a Radeon 780M and less than that free
    started at 32768 and refused a coding agent's 48174-token prompt (#3436)."""
    if (env.get("COLI_CUDA") or "").strip() == "1":
        return geometry.context_state_bytes
    return _engine_state_bytes(family_id, geometry.context_state_bytes, env,
                               getattr(geometry, "halved_state_bytes", 0))


def card_budget(env, gpus=None):
    """On a card run (COLI_CUDA=1), the free bytes of the smallest card the run uses (COLI_GPUS,
    else every card found); None on a CPU run, where no card's free figure is known, or for a
    part that shares the host's memory. The chain keeps the conversation state's mirrors on the
    card, out of the experts' allowance: the context a card run starts with is sized to it."""
    if env.get("COLI_CUDA") != "1":
        return None
    if gpus is None:
        gpus = discover_gpus()
    wanted = None
    raw = env.get("COLI_GPUS", "")
    if raw:
        try:
            wanted = {int(x) for x in raw.split(",") if x.strip()}
        except ValueError:
            wanted = None
    frees = [g["free_bytes"] for g in gpus
             if g.get("free_bytes") and not g.get("unified_memory")
             and (wanted is None or g.get("index") in wanted)]
    return min(frees) if frees else None


def chat_context(model, env=None, kv_slots=1, available=None, card_bytes=None):
    """(context, reason) for a text model whose context nobody set; (None, reason) leaves
    the engine its own default. `available`: bytes, measured when not given (RAM_GB, when
    set, is the budget instead). On a card run the smaller of that and the card's free
    bytes is the budget (`card_bytes`, found through card_budget when not given): the
    chain's KV mirrors sit on the card. Measured on an Arc Pro B60 (22.7 GB free) with
    Qwen3.6-35B-A3B: the host's 455 GB allowed 262144 tokens, whose mirrors took 5 GiB
    of the card and left the experts 16.6 GB, part of them on the host at every token;
    the card's budget gives 65536 (2.7 GB)."""
    from family_registry import checkpoint_decides, default_context
    env = os.environ if env is None else env
    resolved = resolve_model(model)
    family = resolved.descriptor
    limits = family.limits
    if family.modality != "text" or checkpoint_decides(resolved) or not limits.context_env:
        return None, "not a chat model"
    own = {"mimo": ("MIMO_CTX",), "ergo": ("ERGO_CTX",)}.get(family.id, ())
    for name in (limits.context_env,) + own:
        if env.get(name):
            return None, f"{name} is set"
    ram = env.get("RAM_GB", "")
    try:
        budget = float(ram) * GB if ram not in ("", "auto") else None
    except ValueError:
        budget = None
    if budget is None or budget <= 0:
        try:
            budget = available if available is not None else memory_available()
        except Exception:                 # an unreadable cgroup: keep the default
            budget = None
    if not budget:
        return None, "available memory unknown"
    where = f"{budget / GB:.1f} GB"
    if env.get("COLI_CUDA") == "1":
        card = card_bytes if card_bytes is not None else card_budget(env)
        if card and card < budget:
            budget = card
            where = f"{budget / GB:.1f} GB free on the card"
    base = default_context(resolved)
    chosen = base
    for step in CHAT_CONTEXT_STEPS:
        if step <= chosen or step > limits.max_context:
            continue
        try:
            geometry = planner_geometry(resolved, step)
        except ValueError:
            break
        workspace = geometry.workspace_bytes if family.id in CHAT_CONTEXT_WORKSPACE else 0
        share = CHAT_CONTEXT_AGENT_SHARE if step <= CHAT_CONTEXT_AGENT else CHAT_CONTEXT_SHARE
        if _chat_state_bytes(family.id, geometry, env) * kv_slots + workspace > share * budget:
            break
        chosen = step
    if chosen == base:
        return None, f"{base} tokens is what {where} allows"
    geometry = planner_geometry(resolved, chosen)
    state = _chat_state_bytes(family.id, geometry, env) * kv_slots
    workspace = (f" and {geometry.workspace_bytes / GB:.1f} GB of prompt workspace"
                 if family.id in CHAT_CONTEXT_WORKSPACE else "")
    return chosen, (f"{chosen} tokens of context ({state / GB:.1f} GB of conversation state"
                    f"{workspace} of {where}); --ctx sets it")


def build_plan(model, ram_gb=0, context=4096, gpu_indices=None, vram_gb=0,
               available_memory=None, available_disk=None, gpus=None,
               policy="quality", physical_cpus=None, cpu_sockets=None,
               kv_slots=1, env=None, vulkan=None, memory_nodes=None):
    if policy not in POLICIES:
        raise ValueError(f"unknown policy: {policy}")
    info = qwen38_int4_sidecar(analyze_model(model))
    env_now = os.environ if env is None else env
    vulkan = _vk_device(env_now, vulkan)
    info = _q38_cpu_dense_tensors(info, env_now)
    info = _q38_mtp_head(info, env_now, vulkan)
    info = _glm53_dense_tensors(info, env_now)
    info = _q36_dense_tensors(info, env_now)
    # Only the matrices a family's dho pass can release earn RAM credit. The
    # embedding, norms, CPU-only components and unrecognized formats stay reserved.
    family_id = info["resolved_family"].descriptor.id
    kept = min(info["dense_bytes"], info.get("embed_bytes", 0))
    device_dense_bytes = max(0, info["dense_bytes"] - kept)
    # A partial chain (vk_chain_fit): only the first N layers' tensors go to the device;
    # the CPU's layers and the head keep their host copies.
    chain_fit = vk_chain_fit(info, family_id, env_now, vulkan)
    partial = chain_fit is not None and (chain_fit["n"] < chain_fit["L"] or not chain_fit["tail"])

    def on_device(tensor):
        if not partial:
            return True
        layer = _vk_layer_index(tensor["name"])
        return layer is not None and layer < chain_fit["n"]
    tensors_on_device = [tensor for tensor in info.get("dense_tensors", []) if on_device(tensor)]
    if partial:
        released = sum(_vk_released_tensor_bytes(tensor, family_id, env_now, info["path"])
                       for tensor in tensors_on_device)
        vk_dense, vk_dense_why = ((False, None) if chain_fit["n"] == 0 else
                                  vk_dense_device_only(released, family_id, env_now, vulkan))
    else:
        vk_dense, vk_dense_why = vk_dense_device_only(
            device_dense_bytes, family_id, env_now, vulkan)
    dense_on_device = 0
    if vk_dense:
        dense_on_device = min(device_dense_bytes, sum(
            _vk_released_tensor_bytes(tensor, family_id, env_now, info["path"])
            for tensor in tensors_on_device))
        info = dict(info, dense_bytes=info["dense_bytes"] - dense_on_device)
    # On an integrated/software device the remaining device copy still consumes
    # physical RAM. Keeping host copies costs two copies; dropping them saves one,
    # not both. Price the device copy even when COLI_VK_DENSE_HOST=1.
    device_copy = (min(device_dense_bytes, sum(tensor["resident"] for tensor in tensors_on_device))
                   if partial else device_dense_bytes)
    shared_dense_bytes = (device_copy
                          if (vulkan or {}).get("type") in ("integrated", "cpu")
                          and _vk_dense_active(family_id, env_now, vulkan) else 0)
    # the team a launch defaults to (environment_for_plan): a hybrid CPU's performance
    # cores, and no more than a container's CPU quota or the affinity mask lets run at
    # once (#2914, as team_cpu_count); probed only when the caller did not name a count
    team_cpus = (performance_core_count() if physical_cpus is None else None)
    cpu_limits = ((cgroup_cpu_quota(), allowed_cpu_count()) if physical_cpus is None
                  else (None, None))
    physical_cpus = physical_cpu_count() if physical_cpus is None else physical_cpus
    cpu_sockets = cpu_socket_count() if cpu_sockets is None else cpu_sockets
    memory_nodes = memory_node_count() if memory_nodes is None else memory_nodes
    resolved = info["resolved_family"]
    if info.get("qwen38_int4_experts") and info.get("qwen38_sidecar") != "int4g64":
        # qwen38's CUDA tier takes native FP8 experts and a whole int4-g64 sidecar
        # (its int4 mode, priced by the sidecar's records); with a low-bit sidecar
        # it stays off (trunk included): plan the CPU.
        name = info.get("qwen38_sidecar")
        if gpu_indices or vram_gb > 0:
            raise ValueError(
                f"Qwen3.8 {name} experts (experts-{name}/) run on the CPU; the GPU tier "
                "takes the FP8 experts and the int4-g64 sidecar")
        gpus = []
    if not resolved.descriptor.supports_accelerator:
        if gpu_indices:
            raise ValueError(
                f"{resolved.descriptor.display_name} currently supports CPU only; "
                "GPU selection is unavailable")
        if vram_gb > 0:
            raise ValueError(
                f"{resolved.descriptor.display_name} currently supports CPU only; "
                "a VRAM budget is unavailable")
        # Do not let unrelated GPUs distort unified-memory/RAM/cache planning
        # for an engine that cannot execute any part of this model on them.
        gpus = []
    geometry = planner_geometry(resolved, context)
    if (isinstance(kv_slots, bool) or not isinstance(kv_slots, int) or
            not 1 <= kv_slots <= resolved.descriptor.limits.max_kv_slots):
        raise ValueError(f"{resolved.descriptor.id}: invalid KV slot count {kv_slots}")
    automatic_ram = ram_gb <= 0
    if available_memory is None:
        available_memory = memory_available()
    available_memory_known = available_memory is not None
    if not available_memory_known:
        # Nothing could measure host memory (no /proc, vm_stat failed). Report
        # the historical 0 and let the 8 GB compatibility fallback below size
        # the budget; doctor's "could not be measured" warning keys on it.
        available_memory = 0
    elif automatic_ram and available_memory <= 0:
        raise ValueError(
            "no available RAM remains for automatic placement "
            "(host/cgroup memory budget is exhausted)")
    if available_disk is None:
        try:
            usage = shutil.disk_usage(info["path"])
            available_disk = usage.free
        except OSError:
            available_disk = 500 * GB
    gpus = discover_gpus() if gpus is None else gpus
    if gpu_indices is not None:
        wanted = set(gpu_indices)
        gpus = [gpu for gpu in gpus if gpu["index"] in wanted]

    # Every discovered device is reported; only the ones whose free memory is a
    # qualified budget may steer placement. Keeping the two lists apart is what
    # stops "a GPU exists" from being read as "a GPU should be used" -- see
    # plans_placement().
    planning_gpus = [gpu for gpu in gpus if plans_placement(gpu)]
    # A CUDA tier built for newer cards than the one found: that card drives no
    # placement (#1906: a Quadro P2000, sm_61, planned as "GPU compute" for V4)
    floor = CUDA_TIER_FLOOR.get(resolved.descriptor.id)
    below = [gpu for gpu in planning_gpus
             if floor and gpu.get("compute_cap") and tuple(gpu["compute_cap"]) < floor[0]]
    planning_gpus = [gpu for gpu in planning_gpus if gpu not in below]

    placement_unified = any(gpu.get("unified_memory", False)
                            for gpu in planning_gpus)
    unified = placement_unified or _host_unified_memory() or bool(shared_dense_bytes)
    typical = info["typical_expert_bytes"]
    max_expert = info["max_expert_bytes"] or typical
    state_bytes = _engine_state_bytes(family_id, geometry.context_state_bytes, env_now,
                                      getattr(geometry, "halved_state_bytes", 0))
    kv_bytes = (state_bytes + geometry.fixed_state_bytes) * kv_slots
    kv_buffer = geometry.workspace_bytes
    # expert_fixed_bytes is retained once per model (currently Qwen3.8's
    # normalized FP8 scale bank), unlike per_cap_bytes which is paid for
    # every cache slot. Include it in the resident runtime reservation so the
    # selected capacity cannot overrun the model's actual allocation.
    # The base is colibri.c's slack (expert_avail: 1.2 + 2.5 GB and 64 experts in
    # flight). olmoe.c sets aside 0.5 GB of activations beside its resident dense
    # (model_init_range, #2785).
    # On macOS Qwen3.8's engine reads a GGUF's experts past the file cache (F_NOCACHE,
    # Q38_DIRECT): the reads add nothing to the cache that slack was for, and half of it
    # is enough. Qwen4 UD-Q4_K_XL on a 16 GB Mac: 54 slots a layer with the whole slack,
    # 68 with half; 75 decoded fastest, 90 swapped.
    slack = 2.5 * GB
    if sys.platform == "darwin" and family_id == "qwen38" and str(env_now.get("Q38_DIRECT", "")).strip() != "0":
        slack = 1.25 * GB
    base_reserve = 0.5 * GB if family_id == "olmoe" else 1.2 * GB + slack + 64 * max_expert
    runtime_bytes = int(base_reserve +
                        info["expert_fixed_bytes"] + kv_bytes + kv_buffer + shared_dense_bytes)
    per_cap = info["per_cap_bytes"]
    configured_experts = geometry.configured_experts

    reserve = 2 * GB
    gpu_plan = []
    safe_vram = 0
    for gpu in gpus:
        usable = max(0, gpu["free_bytes"] - reserve) if plans_placement(gpu) and gpu not in below else 0
        safe_vram += usable
        gpu_plan.append(dict(gpu, reserve_bytes=reserve, usable_bytes=usable))
    requested_vram = int(vram_gb * GB) if vram_gb > 0 else safe_vram
    # The engine's placer (qwen36_tier.c, COLI_PLACE=auto) takes the dense
    # trunk first -- it is read every token -- on the first planned device,
    # if it fits that device's allowance; the experts get what is left.
    trunk_bytes = int(info.get("trunk_int8_bytes", 0) or 0)
    trunk_placed = 0
    if trunk_bytes and gpu_plan and gpu_plan[0]["usable_bytes"] >= trunk_bytes \
            and requested_vram >= trunk_bytes:
        trunk_placed = trunk_bytes
    requested_vram = max(0, requested_vram - trunk_placed)
    safe_vram = max(0, safe_vram - trunk_placed)
    requested_vram_before_clamp = requested_vram
    # The shared pool keeps the system its share when the budgets are automatic (UNIFIED_SYSTEM_GB, at least
    # UNIFIED_SYSTEM_FRACTION of the memory): without it the tier took what the RAM tier left and the two together all
    # of it (Qwen3.8-Flash-Next Q6, 169 GB, on a GB10 with 121 GB: a 101.7 GB tier and an 18.6 GB RAM budget, 0 GB left
    # to the system). 12% (the RAM budget's elsewhere) cost the same model 15-30% of its decode there against the memory
    # filled (--ram 112: 24-25 tok/s against 21-23); this keeps about 5 GB. An explicit --ram or --vram keeps its number.
    unified_keep = max(int(UNIFIED_SYSTEM_GB * GB), int(available_memory * UNIFIED_SYSTEM_FRACTION))
    unified_avail = max(0, available_memory - unified_keep) if (placement_unified and automatic_ram and vram_gb <= 0) \
        else available_memory
    # a DFlash2 drafter's memory (dflash_device_bytes) and the prefix store's (prefix_store_bytes) are the shared
    # pool's too: Qwen3.8-Flash-Next UD-Q6_K_XL with its drafter at 128K left a GB10 3 GB of its memory after a long
    # prompt, the tier sized as if neither were there
    # GLM-5.3's MTP head on the card likewise (glm53_mtp_device_bytes)
    later_bytes = (dflash_device_bytes(env_now, context) + prefix_store_bytes(env_now) +
                   glm53_mtp_device_bytes(info.get("path"), resolved.descriptor.id, env_now)) if placement_unified else 0
    unified_pool = max(0, unified_avail - info["dense_bytes"] - runtime_bytes - later_bytes)
    # ... and the RAM tier keeps a cache of its own before the tier takes the rest: the experts read from the disk
    # pass through it (the same model with the tier given the whole pool: 0 slots a layer, a plan the engine refuses)
    ram_floor = 0
    if placement_unified and automatic_ram and vram_gb <= 0 and per_cap and not geometry.dense:
        ram_floor = per_cap * min(UNIFIED_RAM_SLOTS, configured_experts or UNIFIED_RAM_SLOTS)
        # every expert on the card, with the arena's rounding, beats the RAM cache's full floor: down to
        # UNIFIED_RAM_SLOTS_MIN slots a layer where that is what they need (DeepSeek V4 Flash UD-Q2_K_XL, 90 GB of
        # experts, on a GB10: the 32-slot floor left 870 of its 11,008 off the card)
        least = per_cap * min(UNIFIED_RAM_SLOTS_MIN, configured_experts or UNIFIED_RAM_SLOTS_MIN)
        whole = info["expert_bytes"] + max(GB, info["expert_bytes"] * 3 // 100)
        if info["expert_bytes"] > 0 and unified_pool - ram_floor < whole <= unified_pool - least:
            ram_floor = unified_pool - whole
    if placement_unified:
        # Unified devices expose one physical pool to CUDA and the host. Do not
        # let an expert tier consume pages that the RAM tier also believes are
        # available. Dense/runtime reservations are shared exactly once below.
        requested_vram = min(requested_vram, max(0, unified_pool - ram_floor))
    vram_limit = max(0, unified_pool - ram_floor) if placement_unified else safe_vram
    vram_budget = min(requested_vram, vram_limit, info["expert_bytes"])
    vram_experts = int(vram_budget // typical) if typical else 0
    hot_bytes = min(info["expert_bytes"], vram_experts * typical)
    # A shared pool's tier number is the card's whole allowance (CUDA_EXPERT_GB, its trunk included). A budget cut at
    # the model's experts left the engine's trunk there, the arena's rounding and a prompt chunk's slots out of it: 550
    # of Qwen3-Coder-30B UD-Q3_K_XL's 6,144 experts stayed on the CPU of a GB10 (decode 16-29 tok/s, a 10k prompt at
    # 58). With every expert on the card the room beside them goes with it, within what the pool still has.
    # The engines on the shared CUDA tier (vk_tier.c as cu_tier.c: GLM-5.3-Flash, MiMo, Inkling, Kimi, DeepSeek V4) size
    # their chain apart and take CUDA_EXPERT_GB for the experts alone: the arena's rounding is the room they need beside
    # them (card_round_bytes). Cut at the experts' own bytes, 94 of GLM-5.3-Flash UD-IQ2_XXS's 12,096 stayed off a
    # GB10's card, a few in nearly every layer, and no layer could run its experts in the chain's frame.
    card_extra = card_round = 0
    if placement_unified and info["expert_bytes"] > 0 and vram_budget >= info["expert_bytes"]:
        room = max(0, min(requested_vram, vram_limit) - vram_budget)
        rounding = max(GB, info["expert_bytes"] * 3 // 100)
        beside = max(0, info["dense_bytes"] - trunk_placed) + rounding
        card_extra = min(room, beside)
        # the arena's rounding before the RAM cache's floor: with every expert on the card that cache only stages them
        # (GLM-5.3-Flash with its MTP head on a GB10: the floor took the rounding and 94 experts left the card)
        card_round = min(max(0, min(requested_vram_before_clamp, unified_pool) - vram_budget), rounding)
    warnings = []
    if not gpus and sycl_list_failure():
        # a SYCL build whose lister could not run: the cards are there and the plan does
        # not see them; say why instead of a bare "no supported GPU detected"
        warnings.append(f"no card planned: the SYCL device lister failed ({sycl_list_failure()}); "
                        "for the cards run with the oneAPI environment (setvars.sh) on the path")
    for gpu in below:
        cc = gpu["compute_cap"]
        warnings.append(
            f"GPU {gpu['index']} ({gpu['name']}, sm_{cc[0]}{cc[1]}) is below the "
            f"sm_{floor[0][0]}{floor[0][1]} {resolved.descriptor.id}'s CUDA tier is built for by "
            f"default; planned without it ({floor[1]})")
    if placement_unified:
        requested_ram = int(ram_gb * GB) if ram_gb > 0 else int(available_memory * 0.88)
        requested_ram_experts = max(0, requested_ram - info["dense_bytes"] - runtime_bytes)
        ram_expert_bytes = min(requested_ram_experts,
                               max(0, unified_pool - vram_budget))
        # The fixed resident footprint can itself exceed a small requested or
        # cgroup-derived budget. Keep reporting the actual admission ceiling in
        # that case; inflating the tier to the fixed footprint would make an
        # exhausted shared-memory plan look admissible. The zero-cache warning
        # below still explains that the model cannot retain even one expert.
        ram_budget = min(requested_ram,
                         info["dense_bytes"] + runtime_bytes + ram_expert_bytes)
        if requested_ram_experts > ram_expert_bytes:
            warnings.append(
                f"RAM budget clamped from {format_bytes(requested_ram)} to "
                f"{format_bytes(ram_budget)} because the GPU shares physical memory")
    else:
        ram_budget = int(ram_gb * GB) if ram_gb > 0 else int(available_memory * 0.88)
    # Keep the legacy 8 GB fallback only when every host-memory probe failed.
    # A known small value -- especially finite cgroup headroom -- must retain
    # the 12% safety reserve and can never be inflated above what is available.
    # An explicit --ram is an intentional override, but its smaller value must
    # likewise not be silently raised behind the user's back.
    if automatic_ram and not available_memory_known and not placement_unified:
        ram_budget = 8 * GB
    cache_bytes = max(0, ram_budget - info["dense_bytes"] - runtime_bytes)
    cap = int(cache_bytes // per_cap) if per_cap else 0
    if configured_experts:
        cap = min(cap, configured_experts)
    if geometry.dense:
        # Nothing to cache: the engine still takes a cache size, and one slot is
        # the smallest it accepts; no slot is ever filled.
        cap = 1
    warm_bytes = min(max(0, info["expert_bytes"] - hot_bytes), cache_bytes)
    cold_bytes = max(0, info["expert_bytes"] - hot_bytes - warm_bytes)

    if geometry.dense:
        if info["dense_bytes"] + runtime_bytes > ram_budget:
            warnings.append(
                f"a dense model keeps every weight resident: {format_bytes(info['dense_bytes'])} "
                f"of weights (as stored; the engine quantizes them at load) do not fit the "
                f"RAM budget of {format_bytes(ram_budget)}")
    elif cap < 1:
        warnings.append("RAM budget cannot hold one expert slot per sparse layer")
    if gpu_indices is not None and len(gpus) != len(set(gpu_indices)):
        warnings.append("one or more requested GPUs were not detected")
    if planning_gpus and vram_budget < requested_vram_before_clamp:
        warnings.append("VRAM tier was clamped by free VRAM, shared memory, or model expert size")
    for gpu in gpus:
        if not plans_placement(gpu):
            warnings.append(
                f"GPU {gpu['index']} ({gpu['name']}) was detected but its free memory is "
                "not qualified as a placement budget on this platform; it is reported "
                "only and drives no automatic tier")
    if placement_unified:
        warnings.append(
            "GPU and RAM share one physical memory pool; budgets were jointly constrained")
    if family_id == "qwen38" and _vk_flag(env_now, "COLI_VULKAN") and _vk_igpu_units_unknown(vulkan):
        warnings.append(
            f"the integrated GPU reports no compute units: qwen38 is planned as with fewer than "
            f"{MANY_COMPUTE_UNITS}, the dense chain off and the cache of the MTP head as large as "
            "the cache of a layer")
    # The plan sizes the hot tier from *free* VRAM, so running it while an engine
    # instance already holds the GPUs silently produces a tiny tier and a
    # pessimistic hit rate that describe nothing. That is exactly when a user
    # reaches for `coli plan` -- before changing a live deployment -- so say so
    # rather than let the numbers be read as a capacity answer.
    if planning_gpus:
        gpu_total = sum(g["total_bytes"] for g in planning_gpus)
        gpu_free = sum(g["free_bytes"] for g in planning_gpus)
        if gpu_total and gpu_free < 0.75 * gpu_total:
            warnings.append(
                f"{format_bytes(gpu_total - gpu_free)} of VRAM is already in use "
                f"(only {format_bytes(gpu_free)} of {format_bytes(gpu_total)} free): "
                "this plan plans against the remainder. Stop the running engine "
                "for a representative plan.")
    if cold_bytes:
        warnings.append("cold expert misses may reach disk; normal decode speed depends on hit rate")

    total_expert = info["expert_bytes"]
    resident_expert = hot_bytes + warm_bytes
    projected_hit = resident_expert / total_expert if total_expert else 1.0

    if geometry.dense:
        bottleneck = ("GPU compute (dense model, weights in VRAM)" if trunk_placed else
                      "RAM bandwidth (dense model: every weight is read for every token)")
        bottleneck_class = "compute" if trunk_placed else "memory"
    elif cold_bytes:
        bottleneck = "disk expert misses"
        bottleneck_class = "disk"
    elif warm_bytes and planning_gpus:
        bottleneck = "CPU expert tail and GPU compute"
        bottleneck_class = "mixed"
    elif projected_hit >= 0.99:
        if planning_gpus:
            bottleneck = "GPU compute and interconnect"
        else:
            bottleneck = "CPU expert compute (fully resident)"
        bottleneck_class = "compute"
    else:
        bottleneck = "CPU expert compute and RAM bandwidth"
        bottleneck_class = "memory"

    tune = _auto_tune(bottleneck_class, projected_hit, planning_gpus, cpu_sockets,
                      plan_has_metal=False,
                      engine_group=resolved.descriptor.engine_group, unified=unified,
                      memory_nodes=memory_nodes)
    # DRAFT/PIPE/PIN/NUMA stay colibri.c-only (#1585). These two are the
    # opposite leftover: the engines that size the expert LRU from their own
    # *EXPERT_GB variable, which RAM_GB does not set.
    knob = _family_expert_cache_knob(resolved.descriptor.id, cache_bytes)
    if knob:
        name, reason = knob
        tune[name] = {"value": f"{cache_bytes / GB:.3f}", "reason": reason}
    probe_state, probe_gbs = ssd_probe_state(info["path"])
    actions = _next_actions(bottleneck_class, projected_hit, probe_state,
                            probe_gbs, planning_gpus)
    cpu = {"physical_cores": _resolve_physical_cores(physical_cpus),
           "sockets": max(1, int(cpu_sockets)),
           "team_threads": bound_team(_resolve_physical_cores(team_cpus or physical_cpus),
                                      *cpu_limits),
           "thread_policy": "performance-cores" if team_cpus else "physical-cores"}
    # The most threads those limits let run at once, for a tuning sweep to stay within.
    # Named only when that is fewer than the cores: a machine without limits keeps the
    # block it had, and with it the fingerprint of its tuning profiles, which hashes it.
    limit_threads = bound_team(cpu["physical_cores"], *cpu_limits)
    if limit_threads < cpu["physical_cores"]:
        cpu["limit_threads"] = limit_threads
    # the memory nodes, named only where there are several (qwen36's COLI_NUMA in
    # the sweep): a one-node machine keeps its block, and its fingerprint
    if memory_nodes > 1:
        cpu["memory_nodes"] = int(memory_nodes)
    team = qwen36_cpu_team(cpu["team_threads"], memory_nodes, bool(planning_gpus),
                           resolved.descriptor.engine_group)
    if team is not None:
        cpu["team_threads"] = team
        cpu["thread_policy"] = "one memory node's cores"

    return {
        "version": 2,
        "policy": {"name": policy, **POLICIES[policy],
                   "quality_preserving": policy != "experimental-fast"},
        "model": {**{key: value for key, value in info.items()
                     if key not in ("config", "resolved_family")},
                  "family_id": resolved.descriptor.id,
                  "model_type": resolved.model_type,
                  "configured_experts": configured_experts},
        "cpu": cpu,
        "memory": {"unified": unified, "available_bytes": available_memory},
        # the Vulkan device a COLI_VULKAN=1 run opens (its expert tier and dense chain
        # size themselves from its free memory at start)
        "vulkan": ({"name": vulkan.get("name"), "type": vulkan.get("type")}
                   if vulkan and _vk_flag(env_now, "COLI_VULKAN") else None),
        "tiers": {
            "disk": {"role": "cold-backing", "model_bytes": info["model_bytes"],
                     "available_bytes": available_disk, "cold_expert_bytes": cold_bytes},
            "ram": {"role": "resident+warm-experts", "available_bytes": available_memory,
                    "budget_bytes": ram_budget, "dense_bytes": info["dense_bytes"],
                    "dense_on_device_bytes": dense_on_device,
                    "dense_on_device_reason": vk_dense_why if vk_dense else None,
                    "vk_chain_layers": ({"on_device": chain_fit["n"], "layers": chain_fit["L"],
                                         "tail": chain_fit["tail"], "forced": chain_fit["forced"]}
                                        if chain_fit is not None else None),
                    "shared_device_dense_bytes": shared_dense_bytes,
                    "runtime_bytes": runtime_bytes,
                    "expert_fixed_bytes": info["expert_fixed_bytes"],
                    "sequence_state_bytes": state_bytes,
                    "fixed_state_bytes": geometry.fixed_state_bytes,
                    "workspace_bytes": geometry.workspace_bytes,
                    "expert_cache_bytes": cache_bytes,
                    "warm_expert_bytes": warm_bytes, "cache_slots_per_layer": cap},
            "vram": {"role": "hot-experts", "devices": gpu_plan,
                     "budget_bytes": vram_budget, "hot_expert_bytes": hot_bytes,
                     "trunk_bytes": trunk_placed, "card_extra_bytes": card_extra,
                     "card_round_bytes": card_round,
                     "expert_capacity": vram_experts, "requires_host_backing": False},
        },
        "expected_bottleneck": bottleneck,
        "bottleneck_class": bottleneck_class,
        "projected_hit_rate": round(projected_hit, 4),
        "tune": tune,
        "next_actions": actions,
        # Un motore solo-CPU non ha un tier VRAM: annunciarlo comunque fa
        # scrivere al piano una riga che nessuno puo' eseguire.
        "decisions": ([{"target": "VRAM", "reason": "dense trunk as int8 residents"}]
                      if trunk_placed else []) + (
            [{"target": "RAM", "reason": "dense model: every weight resident, read every token"}]
            if geometry.dense else
            ([{"target": "VRAM", "reason": "profile-ranked hot experts"}]
             if resolved.descriptor.supports_accelerator else []) + [
                {"target": "RAM", "reason": "warm experts execute on CPU without quality loss"},
                {"target": "Disk", "reason": "immutable recovery source for cold experts"},
            ]),
        "warnings": warnings,
        # #379: read-only surfacing of the cached Metal-cache storage probe, if
        # the engine has already measured this model dir. gbs is None unless
        # the engine itself would trust the cache; the state says WHY (#386 r2,
        # F10) -- never re-measured or guessed here.
        "ssd_probe_gbs": probe_gbs,
        "ssd_probe_state": probe_state,
    }


def plan_has_cache_slot(plan):
    """Whether a plan leaves the expert cache a slot a layer (what Qwen3.8 needs to start)."""
    cap = plan["tiers"]["ram"].get("cache_slots_per_layer")
    return isinstance(cap, int) and not isinstance(cap, bool) and cap >= 1


def largest_context(build, context, low=4096, step=1024):
    """The largest context below `context` (a multiple of `step`, `low` at least) whose plan,
    build(c), leaves the expert cache a slot a layer; None when not even `low` does. The
    conversation state comes out of the same RAM as the cache, so the slots only fall as the
    context grows, and a bisection takes a few plans. For a launch the plan refused: Qwen4-35B-A3B
    at --ctx 128000 on a 29 GB box left the cache no slot, and the refusal named no context that
    would start (#3436)."""
    if context <= low or not plan_has_cache_slot(build(low)):
        return None
    lo, hi = low // step, (context - 1) // step
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if plan_has_cache_slot(build(mid * step)):
            lo = mid
        else:
            hi = mid - 1
    return lo * step


# --- the names on a SYCL build (docs/ai-engineering/arc/design/sycl-naming.md) --------------------------
# The launcher thinks in the registry's CUDA names (COLI_CUDA=1, CUDA_EXPERT_GB, COLI_CUDA_PIPE ...). Where the
# engine is a SYCL build it hands the engine, and prints, the same switches under their SYCL names: COLI_SYCL=1,
# SYCL_EXPERT_GB, COLI_SYCL_PIPE. The engine reads either (coli_env_sycl_aliases in c/coli_env.h); this is
# that rule for the launcher: COLI_CUDA<x> is COLI_SYCL<x>, CUDA_<x> is SYCL_<x>, for the registry's rows
# that have no SYCL row of their own. The one special case: COLI_SYCL_PROFILE is the device profile, so the
# timing COLI_CUDA_PROFILE is COLI_SYCL_TIMING (SYCL_SPECIAL, as coli_env_sycl_special in c/coli_env.h).
SYCL_SPECIAL = {"COLI_CUDA_PROFILE": "COLI_SYCL_TIMING"}
_ENV_ROWS = None


def _registry_rows():
    global _ENV_ROWS
    if _ENV_ROWS is None:
        try:
            with open(Path(__file__).resolve().parent / "coli_env.h", encoding="utf-8", errors="replace") as handle:
                _ENV_ROWS = frozenset(re.findall(r'^\s*\{"([A-Z0-9_]+)"', handle.read(), re.MULTILINE))
        except OSError:
            _ENV_ROWS = frozenset()
    return _ENV_ROWS


def sycl_env_name(name):
    """`name` as a SYCL build reads it: COLI_CUDA_CHAIN -> COLI_SYCL_CHAIN; any other name as it is."""
    rows = _registry_rows()
    if name in SYCL_SPECIAL and SYCL_SPECIAL[name] in rows:
        return SYCL_SPECIAL[name]
    if name in rows:
        if name == "COLI_CUDA" or name.startswith("COLI_CUDA_"):
            alias = "COLI_SYCL" + name[len("COLI_CUDA"):]
        elif name.startswith("CUDA_"):
            alias = "SYCL_" + name[len("CUDA_"):]
        else:
            return name
        if alias not in rows:
            return alias
    return name


def cuda_env_name(name):
    """The registry's name for a SYCL-build name: COLI_SYCL_CHAIN -> COLI_CUDA_CHAIN; any other name as it is."""
    rows = _registry_rows()
    for cuda, sycl in SYCL_SPECIAL.items():
        if name == sycl and cuda in rows:
            return cuda
    if name in rows:
        return name
    if name == "COLI_SYCL" or name.startswith("COLI_SYCL_"):
        twin = "COLI_CUDA" + name[len("COLI_SYCL"):]
    elif name.startswith("SYCL_"):
        twin = "CUDA_" + name[len("SYCL_"):]
    else:
        return name
    return twin if twin in rows else name


def env_to_sycl(env):
    """A copy of `env` with every switch under its SYCL-build name (the CUDA name wins where both are set)."""
    result = {}
    for key, value in env.items():
        result[sycl_env_name(key)] = value
    for key, value in env.items():
        if sycl_env_name(key) != key:
            result[sycl_env_name(key)] = value
    return result


def env_from_sycl(env):
    """A copy of `env` with the SYCL-build names put back to the registry's (the COLI_CUDA one wins where both are set)."""
    result = dict(env)
    for key in list(env):
        twin = cuda_env_name(key)
        if twin != key:
            result.setdefault(twin, result.pop(key))
            result.pop(key, None)
    return result


def plan_is_sycl(plan):
    """Is every card the plan places on a SYCL device (the lister's, backend "sycl")?"""
    try:
        devices = [d for d in plan["tiers"]["vram"]["devices"] if plans_placement(d)]
    except (KeyError, TypeError):
        return False
    return bool(devices) and all(d.get("backend") == "sycl" for d in devices)


def environment_for_plan(plan, env=None, cuda_enabled=True):
    """Apply a plan without overriding explicit user environment settings."""
    result = dict(env or {})
    result.setdefault("COLI_POLICY", plan["policy"]["name"])
    default_omp_team(result, plan["cpu"].get("team_threads", plan["cpu"]["physical_cores"]))
    # NOTE: we intentionally do NOT set OMP_PROC_BIND / OMP_PLACES here.
    # The engine's own hot-thread tuning (glm.c main(), the COLI_OMP_TUNED
    # self-exec) sets OMP_PROC_BIND=close with overwrite=0 -- it prefers
    # packing the team onto adjacent cores for the tiny back-to-back per-expert
    # matmuls. Pre-setting OMP_PROC_BIND=spread here ran first and won (the
    # engine's overwrite=0 setenv could not override an already-set var), and
    # spread + OMP_PLACES=cores collapsed the team to one CPU on some libgomp /
    # multi-socket topologies (#325: --auto-tier pinned decode to 1 core on a
    # 64-core box even with OMP_NUM_THREADS=64). Leaving affinity to the engine
    # makes --auto-tier match the plain (working) path. A user who wants a
    # specific policy can still set OMP_PROC_BIND/OMP_PLACES in the environment
    # themselves -- setdefault above only covers OMP_NUM_THREADS.
    tune = plan.get("tune", {})
    for key, entry in tune.items():
        if key.startswith("_"):
            continue
        result.setdefault(key, entry["value"])
    if plan["policy"]["name"] == "balanced":
        result.setdefault("REPIN", "64")
    ram = plan["tiers"]["ram"]
    result.setdefault("RAM_GB", f"{ram['budget_bytes'] / GB:.3f}")
    knob = _family_expert_cache_knob(plan.get("model", {}).get("family_id"),
                                    ram.get("expert_cache_bytes"))
    if knob:
        result.setdefault(knob[0], f"{ram['expert_cache_bytes'] / GB:.3f}")
    planned_cap = ram.get("cache_slots_per_layer")
    if (plan.get("model", {}).get("family_id") == "qwen38" and
            (not isinstance(planned_cap, int) or
             isinstance(planned_cap, bool) or planned_cap < 1)):
        raise ValueError(
            "Qwen3.8 RAM budget cannot hold one expert slot per loaded layer")
    if plan.get("model", {}).get("family_id") == "qwen38":
        disabled = [name for name in ("Q38_NATIVE_FP8", "Q38_NATIVE_BF16")
                    if result.get(name) == "0"]
        if disabled:
            raise ValueError(
                "Qwen3.8 auto-tier requires native expert storage; unset " +
                ", ".join(disabled) +
                " or disable auto-tier and choose an explicit cache cap")
    if (isinstance(planned_cap, int) and not isinstance(planned_cap, bool) and
            planned_cap >= 1):
        # Private bridge for engines whose expert capacity is an argv value.
        # The gateway consumes and removes it before starting the engine.
        result.setdefault("COLI_PLAN_CAP", str(planned_cap))

    vram = plan["tiers"]["vram"]
    # Report every device, but only name the placement-qualified ones to the
    # engine: COLI_GPU/COLI_GPUS is an instruction, not an inventory.
    devices = [device["index"] for device in vram["devices"] if plans_placement(device)]
    if not cuda_enabled or not devices or vram["budget_bytes"] <= 0:
        return result
    if result.get("COLI_CUDA", "1") == "0":
        return result

    result.setdefault("COLI_CUDA", "1")
    # MiMo on CUDA: the dense matrices in int8 (MIMO_DENSE_BITS=8), the form the CUDA dense part and its chain multiply; the
    # official checkpoint's FP8 left them and the chain on the CPU (MiMo-V2.6-Flash on a GB10: 1.6-1.9 -> 3.8-5.0 tok/s).
    # A GGUF's blocks go up as they are whatever it says.
    if plan.get("model", {}).get("family_id") == "mimo" and result.get("COLI_CUDA") == "1":
        result.setdefault("MIMO_DENSE_BITS", "8")
    # DeepSeek V4 on a shared pool that holds every routed expert: the engine preloads them onto the device (its
    # resident mirrors), each read through its RAM cache, which then keeps its size beside them: 37.5 GB beside DeepSeek
    # V4 Flash REAP's 76 GB on a GB10, 1.8 GB of the memory left. The cache at its least instead (the 16 pinned
    # slots and the 6 routed a layer), as the CUDA tier's GGUF path below takes it.
    model = plan.get("model", {})
    if (model.get("family_id") == "deepseek_v4" and model.get("expert_bytes", 0) > 0 and
            vram["budget_bytes"] >= model["expert_bytes"] and
            any(device.get("unified_memory") for device in vram["devices"] if plans_placement(device))):
        result.setdefault("COLI_V4_EXPERT_SLOTS", "22")
        # and a prompt's attention block and MoE batched on the card, the MoE's bank filled from the resident
        # mirrors (V4_MOE_BANK_RESIDENT): a 128-row chunk-layer's MoE 170 -> 51 ms there
        result.setdefault("COLI_CUDA_ATTN_BATCH", "1")
        result.setdefault("COLI_CUDA_MOE_BATCH", "1")
        # A checkpoint's own experts (not a GGUF's): the CUDA tier instead of the engine's FP4 tier, which takes them
        # as MXFP4 blocks (the same values), and the dense chain runs every layer with its routed experts in the frame
        # (deepseek_v4_cuchain.h): DeepSeek V4 Flash REAP on a GB10, decode 4.7 -> 10.1-10.4 tok/s, a 2.6K-token
        # prompt 116 -> 7 s
        if not (Path(model.get("path", "")) / "gguf.json").is_file():
            result.setdefault("DSV4_CUDA", "0")
    if "COLI_GPU" not in result and "COLI_GPUS" not in result:
        key = "COLI_GPU" if len(devices) == 1 else "COLI_GPUS"
        result[key] = ",".join(map(str, devices))
    # The qwen36 and qwen38 CUDA tier (qwen36_tier.c) reads CUDA_EXPERT_GB as GiB
    # for each card, its trunk included; unset, it sizes each card from what is
    # free there, less its trunk, its reserves and 1 GiB. This budget is GB for
    # all the cards, with qwen38's trunk already out: every card would get the
    # total, and the trunk would go twice. So a card of its own gets no number.
    # A card that shares the host's memory keeps one, in the tier's unit: there
    # the plan's budget is what keeps the tier off the RAM cache's pages, with the
    # room the engine needs beside the experts when they all fit (card_extra_bytes).
    if plan.get("model", {}).get("family_id") not in ("qwen36", "qwen38"):
        result.setdefault("CUDA_EXPERT_GB", f"{(vram['budget_bytes'] + vram.get('card_round_bytes', 0)) / GB:.3f}")
    elif any(device.get("unified_memory") for device in vram["devices"] if plans_placement(device)):
        tier = vram["budget_bytes"] + vram.get("trunk_bytes", 0) + vram.get("card_extra_bytes", 0)
        result.setdefault("CUDA_EXPERT_GB", f"{tier / (1 << 30):.3f}")
    if result.get("PIN"):
        result.setdefault("PIN_GB", f"{vram['budget_bytes'] / GB:.3f}")
    return result


def format_bytes(value):
    return f"{value / GB:.1f} GB"


def format_plan(plan):
    model, tiers = plan["model"], plan["tiers"]
    policy=plan["policy"]
    lines = [f"policy {policy['name']} · quality-preserving {'yes' if policy['quality_preserving'] else 'no'}",
             f"model  {model['shards']} shards · {format_bytes(model['model_bytes'])}",
             f"disk   {format_bytes(tiers['disk']['cold_expert_bytes'])} cold experts · "
             f"{format_bytes(tiers['disk']['available_bytes'])} free",
             f"RAM    {format_bytes(tiers['ram']['budget_bytes'])} budget · "
             f"{format_bytes(tiers['ram']['dense_bytes'])} dense"
             + (f" (+{format_bytes(tiers['ram']['dense_on_device_bytes'])} on the Vulkan device only"
                + (f", the first {tiers['ram']['vk_chain_layers']['on_device']} of "
                   f"{tiers['ram']['vk_chain_layers']['layers']} layers"
                   if (tiers['ram'].get('vk_chain_layers') or {}).get('on_device', 0)
                   < (tiers['ram'].get('vk_chain_layers') or {}).get('layers', 0) else "") + ")"
                if tiers['ram'].get('dense_on_device_bytes') else "") + " · "
             f"{format_bytes(tiers['ram']['runtime_bytes'])} runtime · "
             f"{format_bytes(tiers['ram']['warm_expert_bytes'])} warm experts · "
             f"cap {tiers['ram']['cache_slots_per_layer']}/layer"]
    vram = tiers["vram"]
    if vram["devices"]:
        metal_identity = [gpu for gpu in vram["devices"]
                          if gpu.get("backend") == "metal"
                          and gpu.get("free_bytes") is None]
        if len(metal_identity) == len(vram["devices"]):
            names = ", ".join(f"{gpu['index']}:{gpu['name']}"
                              for gpu in metal_identity)
            lines.append(f"Metal  {names} · unified memory · no independent VRAM budget")
        else:
            names = ", ".join(
                f"{gpu['index']}:{gpu['name']}"
                + ("" if plans_placement(gpu) else " (identity only)")
                for gpu in vram["devices"])
            trunk = vram.get("trunk_bytes", 0)
            lines.append("VRAM   " + (f"{format_bytes(trunk)} int8 trunk + " if trunk else "") +
                         f"{format_bytes(vram['budget_bytes'])} hot tier · "
                         f"~{vram['expert_capacity']} experts · {names}")
    elif plan.get("vulkan"):
        vk = plan["vulkan"]
        lines.append(f"VRAM   Vulkan · {vk.get('name') or 'device'} ({vk.get('type') or '?'}) · the expert tier "
                     "and the dense chain size themselves from its free memory at start")
    else:
        # Backend-neutral, matching the accelerator wording #903 settled on:
        # an AMD or Intel host that finds nothing is not "no NVIDIA device".
        lines.append("VRAM   no supported GPU detected · CPU path")
    if plan.get("ssd_probe_gbs") is not None:
        lines.append(f"ssd    {plan['ssd_probe_gbs']:.1f} GB/s F_NOCACHE (cached probe, #379)")
    elif plan.get("ssd_probe_state") in SSD_PROBE_PENDING:
        lines.append(f"ssd    {SSD_PROBE_PENDING[plan['ssd_probe_state']]}")
    lines.append(f"limit  {plan['expected_bottleneck']}")
    hit = plan.get("projected_hit_rate", 0)
    lines.append(f"hit    {hit:.0%} projected expert residency")
    tune = plan.get("tune", {})
    if tune:
        lines.append("")
        lines.append("auto-tune:")
        for key, entry in tune.items():
            if key.startswith("_"):
                continue
            shown = sycl_env_name(key) if plan_is_sycl(plan) else key   # a SYCL build's names, as it reads them
            lines.append(f"  {shown}={entry['value']:12s} {entry['reason']}")
        hint = tune.get("_numa_hint")
        if hint:
            lines.append(f"  hint: {hint}")
    actions = plan.get("next_actions", [])
    if actions:
        lines.append("")
        lines.append("next actions:")
        for action in actions:
            lines.append(f"  [{action['priority']}] {action['id']}: {action['reason']}")
            lines.append(f"    {action['command']}")
    lines.extend(f"warn   {warning}" for warning in plan["warnings"])
    return "\n".join(lines)
