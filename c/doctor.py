#!/usr/bin/env python3
"""Read-only installation diagnostics for colibri."""

import os
import sys
import json
import re
import subprocess
from pathlib import Path

from family_registry import (FamilyConfigError, PlannerUnsupportedError, UnknownFamilyError,
                             public_metadata, resolve_model)
from resource_plan import (GB, SSD_PROBE_PENDING, CgroupError, build_plan, discover_gpus,
                           format_plan, memory_available)

SAFETENSORS_MAX_HEADER = 512 << 20
MODEL_INDEX_MAX_BYTES = SAFETENSORS_MAX_HEADER
MAX_SAFETENSORS_SHARDS = 512
SAFETENSORS_DTYPES = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "U8": 1,
    "I8": 1,
    # dtypes st.h's st_dtype_code accepts beyond the classic set (DeepSeek V4 /
    # Kimi-style checkpoints); sizes mirror st_dtype_esz exactly.
    "I64": 8,
    "U64": 8,
    "F8_E4M3": 1,
    "F8_E4M3FN": 1,
    "float8_e4m3fn": 1,
    "F8_E8M0": 1,
    "F8_E8M0FNU": 1,
}
def _core_component(name, spellings):
    """Does the component immediately before `.weight` name this role?

    Not `endswith`: `"pos_embed.weight".endswith("embed.weight")` is True, and
    so is the vision tower's `patch_embed.weight`. Either would stand in for a
    token embedding that is not there, which is this bug with the sign flipped
    -- a checkpoint genuinely missing its embedding would pass. The component
    has to BE the role, so the match is on the name between the last two dots.

    `.layers.` is excluded for the reason _is_final_norm excludes it: a head or
    an embedding inside the layer stack is the block's, not the model's.
    """
    parts = name.split(".")
    return (len(parts) >= 2 and parts[-1] == "weight"
            and parts[-2] in spellings and ".layers." not in name)


def _is_embedding(name):
    return _core_component(name, {"embed_tokens", "embed"})


def _is_final_norm(name):
    # Every block has norms too. The final one is the norm that sits OUTSIDE
    # the layer stack, which _core_component's `.layers.` exclusion covers, and
    # the component test covers the rest: GLM-5.3-Flash's vision tower has
    # `model.visual.post_layernorm.weight`, whose component is
    # `post_layernorm`, not `norm`, so it cannot stand in for a final norm that
    # is not there.
    #
    # The component form also accepts a bare `norm.weight` at the root, which
    # the old `.norm.weight` tail required a prefix for. A container that names
    # its roles flat, which is exactly what DeepSeek V4 does with `embed.weight`
    # and `head.weight`, would otherwise fail this third role for the same
    # reason it failed the other two.
    return _core_component(name, {"norm"})


def _is_output_head(name):
    # `hc_head_base`, `hc_head_fn` and `hc_head_scale` sit next to the real head
    # in a DeepSeek V4 container and must not stand in for it. They fall out
    # here without an exclusion of their own: none of them ends in `.weight`.
    return _core_component(name, {"lm_head", "head"})


#: What a checkpoint must contain to be a language model at all, stated as
#: ROLES rather than names.
#:
#: #1365: the previous form was three literal names taken from GLM-5.2, and it
#: reported "2 required core tensor(s) are missing" for every GLM-5.3-Flash
#: download, converted or pre-converted. Nothing was missing. Flash's root is
#: the vision wrapper, so the language model is nested and the tensors are
#: `model.language_model.embed_tokens.weight` and
#: `model.language_model.norm.weight`. Two of three names did not match, and
#: the doctor called a healthy model broken.
#:
#: #1593: the same defect again, one family later. That fix made the predicates
#: prefix-agnostic but not NAME-agnostic, and DeepSeek V4 spells the roles
#: `embed.weight` and `head.weight` (deepseek_v4.c looks up exactly those, at
#: four call sites). Both roles were reported missing for a container the engine
#: loads and generates from, while `model.index`, scanning the same tensors,
#: was green. `_is_final_norm` survived only because `.norm.weight` is a
#: spelling V4 happens to share.
#:
#: Matching on the tail rather than the whole name is what makes this hold for
#: families nobody has written yet: it is prefix-agnostic, which is exactly
#: what the engines already are. `qwen38.c` probes
#: `model.language_model.embed_tokens.weight` and falls back to
#: `model.embed_tokens.weight`; every engine discovers its prefix at load time.
#: The doctor was the one place that assumed the prefix was a constant.
CORE_TENSOR_ROLES = (
    ("token embedding", _is_embedding),
    ("final norm", _is_final_norm),
    ("output head", _is_output_head),
)


def missing_core_roles(tensor_names, config=None):
    """Which core roles no tensor fills. Empty means the model is complete.

    `tie_word_embeddings` makes the output head legitimately absent: the
    embedding matrix is reused as the head, and there is no `lm_head.weight`
    to find. Requiring one anyway would trade this bug for the same bug on a
    different checkpoint.
    """
    tied = bool((config or {}).get("tie_word_embeddings"))
    missing = []
    for role, matches in CORE_TENSOR_ROLES:
        if any(matches(name) for name in tensor_names):
            continue
        if role == "output head" and tied:
            continue
        missing.append(role)
    return missing


def _check(identifier, status, summary, **details):
    item = {"id": identifier, "status": status, "summary": summary}
    if details:
        item["details"] = details
    return item


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _safetensors_header(path, max_header=SAFETENSORS_MAX_HEADER):
    """Read one bounded safetensors header without touching tensor payloads."""
    path = Path(path)
    with path.open("rb") as stream:
        file_size = os.fstat(stream.fileno()).st_size
        raw_length = stream.read(8)
        if len(raw_length) != 8:
            raise ValueError("short safetensors header")
        header_length = int.from_bytes(raw_length, "little")
        if (header_length < 2 or header_length > max_header or
                header_length > file_size - 8):
            raise ValueError(f"invalid safetensors header length: {header_length}")
        raw_header = stream.read(header_length)
        if len(raw_header) != header_length:
            raise ValueError("short safetensors header body")
    try:
        header = json.loads(raw_header, object_pairs_hook=_json_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid safetensors JSON: {error}") from error
    if not isinstance(header, dict):
        raise ValueError("safetensors header is not a JSON object")
    return file_size, raw_header, header


def _tensor_layout(meta, payload_size):
    if not isinstance(meta, dict):
        raise ValueError("tensor metadata is not an object")
    dtype = meta.get("dtype")
    offsets = meta.get("data_offsets")
    shape = meta.get("shape")
    if not isinstance(dtype, str) or dtype not in SAFETENSORS_DTYPES:
        raise ValueError(f"unsupported dtype: {dtype!r}")
    if (not isinstance(offsets, list) or len(offsets) != 2 or
            any(isinstance(value, bool) or not isinstance(value, int) for value in offsets)):
        raise ValueError("data_offsets must contain exactly two integers")
    start, end = offsets
    if start < 0 or end < start or end > payload_size:
        raise ValueError(f"data_offsets [{start}, {end}] exceed payload size {payload_size}")
    if (not isinstance(shape, list) or
            any(isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in shape)):
        raise ValueError("shape must contain only non-negative integers")
    elements = 1
    for dimension in shape:
        elements *= dimension
        if elements > (1 << 63) - 1:
            raise ValueError("shape element count exceeds int64")
    if dtype not in ("U8", "I8") and end - start != elements * SAFETENSORS_DTYPES[dtype]:
        raise ValueError("shape and dtype disagree with the tensor byte span")
    return start, end


def _shard_sequence_report(shards):
    hf_shards = []
    out_shards = []
    for shard in shards:
        hf_match = re.fullmatch(r"model-(\d+)-of-(\d+)\.safetensors", shard.name)
        out_match = re.fullmatch(r"out-(\d+)\.safetensors", shard.name)
        if hf_match:
            hf_shards.append(tuple(map(int, hf_match.groups())))
        elif out_match:
            out_shards.append(int(out_match.group(1)))
    if hf_shards and out_shards:
        return {
            "status": "fail",
            "summary": "model mixes filename-declared shard schemes",
            "details": {
                "huggingface_shards": len(hf_shards),
                "converter_shards": len(out_shards),
            },
        }
    if hf_shards:
        declared = {total for _, total in hf_shards}
        if len(declared) != 1:
            return {"status": "fail", "summary": "shard filenames declare different totals"}
        total = declared.pop()
        found = {index for index, _ in hf_shards}
        in_range = {index for index in found if 1 <= index <= total}
        missing = max(total - len(in_range), 0)
        unexpected = len(found - in_range)
        duplicates = len(hf_shards) - len(found)
        if missing or unexpected or duplicates:
            return {
                "status": "fail",
                "summary": "declared shard sequence is incomplete or inconsistent",
                "details": {
                    "declared_shards": total,
                    "found_shards": len(found),
                    "missing_shards": missing,
                    "unexpected_shards": unexpected,
                    "duplicate_shards": duplicates,
                },
            }
        return {
            "status": "pass",
            "summary": "all filename-declared shards are present",
            "details": {"declared_shards": total, "found_shards": len(found)},
        }
    if out_shards:
        found = set(out_shards)
        first = min(found)
        last = max(found)
        missing = last + 1 - len(found)
        duplicates = len(out_shards) - len(found)
        if missing or duplicates:
            return {
                "status": "fail",
                "summary": "converter shard numbering contains gaps or duplicates",
                "details": {
                    "first_shard": first,
                    "last_shard": last,
                    "found_shards": len(found),
                    "missing_shards": missing,
                    "duplicate_shards": duplicates,
                    "tail_completeness_declared": False,
                },
            }
        return {
            "status": "pass",
            "summary": "converter shard numbering is contiguous",
            "details": {
                "first_shard": min(found),
                "last_shard": max(found),
                "found_shards": len(found),
                "tail_completeness_declared": False,
            },
        }
    return {"status": "skip", "summary": "shard filenames do not declare a sequence"}


def deep_container_report(model, mirror_dir=None):
    """Validate all tensor headers/layouts and runtime-equivalent mirror admission."""
    model = Path(model).expanduser().resolve()
    shards = sorted(model.glob("*.safetensors"))
    if not shards:
        raise ValueError("no safetensors shards found")
    if len(shards) > MAX_SAFETENSORS_SHARDS:
        raise ValueError(
            f"more than {MAX_SAFETENSORS_SHARDS} safetensors shards "
            "are not supported by the runtime"
        )

    tensor_sources = {}
    shard_headers = {}
    tensor_count = 0
    header_bytes = 0
    payload_bytes = 0
    for shard in shards:
        try:
            file_size, raw_header, header = _safetensors_header(shard)
        except (OSError, ValueError) as error:
            raise ValueError(f"{shard.name}: {error}") from error
        payload_size = file_size - 8 - len(raw_header)
        ranges = []
        for name, meta in header.items():
            if name == "__metadata__":
                if not isinstance(meta, dict):
                    raise ValueError(f"{shard.name}: __metadata__ is not an object")
                continue
            if name in tensor_sources:
                raise ValueError(
                    f"duplicate tensor {name!r} in {tensor_sources[name]} and {shard.name}"
                )
            try:
                start, end = _tensor_layout(meta, payload_size)
            except ValueError as error:
                raise ValueError(f"{shard.name}: tensor {name!r}: {error}") from error
            tensor_sources[name] = shard.name
            tensor_count += 1
            ranges.append((start, end, name))
        ranges = [item for item in ranges if item[0] != item[1]]
        ranges.sort()
        for previous, current in zip(ranges, ranges[1:]):
            if current[0] < previous[1]:
                raise ValueError(
                    f"{shard.name}: tensors {previous[2]!r} and {current[2]!r} overlap"
                )
        shard_headers[shard.name] = (file_size, raw_header)
        header_bytes += len(raw_header)
        payload_bytes += payload_size

    index_path = model / "model.safetensors.index.json"
    index = {"status": "skip", "summary": "model index is not present"}
    if index_path.is_file():
        try:
            with index_path.open("rb") as stream:
                index_size = os.fstat(stream.fileno()).st_size
                if index_size > MODEL_INDEX_MAX_BYTES:
                    raise ValueError(
                        f"model index exceeds {MODEL_INDEX_MAX_BYTES} bytes"
                    )
                raw_index = stream.read(index_size + 1)
                if len(raw_index) != index_size:
                    raise ValueError("model index changed while reading")
            document = json.loads(raw_index, object_pairs_hook=_json_object)
            if not isinstance(document, dict):
                raise ValueError("model index is not a JSON object")
            weight_map = document.get("weight_map")
            if not isinstance(weight_map, dict):
                raise ValueError("weight_map is not an object")
            if any(not isinstance(name, str) or not isinstance(shard, str)
                   for name, shard in weight_map.items()):
                raise ValueError("weight_map keys and values must be strings")
            missing_tensors = sorted(set(weight_map) - set(tensor_sources))
            unindexed_tensors = sorted(set(tensor_sources) - set(weight_map))
            misplaced_tensors = sorted(
                name for name in set(weight_map) & set(tensor_sources)
                if weight_map[name] != tensor_sources[name]
            )
            unknown_shards = sorted(
                {name for name in weight_map.values() if name not in shard_headers}
            )
            if missing_tensors or unindexed_tensors or misplaced_tensors or unknown_shards:
                raise ValueError(
                    "index disagrees with scanned tensors "
                    f"(missing={len(missing_tensors)}, unindexed={len(unindexed_tensors)}, "
                    f"misplaced={len(misplaced_tensors)}, unknown_shards={len(unknown_shards)})"
                )
            index = {
                "status": "pass",
                "summary": "model index matches every scanned tensor",
                "details": {"indexed_tensors": len(weight_map)},
            }
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
            index = {"status": "fail", "summary": f"model index is invalid: {error}"}

    # Read here rather than take it as an argument: the signature is used by
    # callers and tests, and the only thing needed is one optional flag.
    core_config = {}
    try:
        with (model / "config.json").open("rb") as stream:
            loaded = json.loads(stream.read(MODEL_INDEX_MAX_BYTES))
        if isinstance(loaded, dict):
            core_config = loaded
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        pass                      # no config is already its own failed check
    missing_core = missing_core_roles(tensor_sources, core_config)
    required = {
        "status": "fail" if missing_core else "pass",
        "summary": (
            # Name the roles, not a count. "2 required core tensor(s) are
            # missing" sent someone to re-download 195 GB twice before asking.
            "no tensor fills these core roles: " + ", ".join(missing_core)
            if missing_core else "required core tensors are present"
        ),
        "details": {
            "required_roles": [role for role, _ in CORE_TENSOR_ROLES],
            "missing_roles": missing_core,
        },
    }

    mirror = {"status": "skip", "summary": "no mirror directory is configured"}
    if mirror_dir:
        mirror_path = Path(mirror_dir).expanduser().resolve()
        accepted = 0
        missing = 0
        divergent = 0
        if not mirror_path.is_dir():
            mirror = {
                "status": "warn",
                "summary": "configured mirror directory is unavailable",
                "details": {"path": str(mirror_path), "accepted_shards": 0},
            }
        else:
            for name, (primary_size, primary_header) in shard_headers.items():
                candidate = mirror_path / name
                if not candidate.is_file():
                    missing += 1
                    continue
                try:
                    mirror_size, mirror_header, _ = _safetensors_header(candidate)
                except (OSError, ValueError):
                    divergent += 1
                    continue
                if mirror_size == primary_size and mirror_header == primary_header:
                    accepted += 1
                else:
                    divergent += 1
            if divergent:
                status = "warn"
                summary = "one or more mirror shards would be rejected by the runtime"
            elif accepted:
                status = "pass"
                summary = "mirror shards satisfy runtime size and header admission"
            else:
                status = "warn"
                summary = "configured mirror contains no admissible primary shards"
            mirror = {
                "status": status,
                "summary": summary,
                "details": {
                    "path": str(mirror_path),
                    "accepted_shards": accepted,
                    "missing_shards": missing,
                    "divergent_shards": divergent,
                    "partial_mirror_allowed": True,
                },
            }

    return {
        "container": {
            "shards": len(shards),
            "tensors": tensor_count,
            "header_bytes": header_bytes,
            "payload_bytes": payload_bytes,
            "payload_hashing": False,
        },
        "sequence": _shard_sequence_report(shards),
        "required": required,
        "index": index,
        "mirror": mirror,
    }


def windows_backend_dll(image):
    """Which GPU backend DLL a Windows host compiled in, or None if CPU-only.

    backend_loader.c bakes exactly one basename: coli_hip.dll under COLI_HIP_DLL
    and coli_cuda.dll otherwise. That string is the build marker. The GLM/Qwen
    banner "[CUDA] mode: routed experts" is only printed by those two engines;
    a Kimi K3 CUDA_DLL host links the same loader and prints [K3-CUDA] instead.
    nemochonk's CUDA_DLL build loads kernels of its own, nemochonk_cuda.dll
    (nemochonk.c's nc_gpu_load). DeepSeek V4 has its own pair and is not this
    function's job.
    """
    if not image or b"[DSV4 CUDA]" in image:
        return None
    if b"nemochonk_cuda.dll" in image:
        return "nemochonk_cuda.dll"
    if b"coli_hip.dll" in image:
        return "coli_hip.dll"
    if b"coli_cuda.dll" in image:
        return "coli_cuda.dll"
    if b"[CUDA] mode: routed experts" in image or b"[K3-CUDA]" in image:
        return "coli_cuda.dll"
    return None


# The Vulkan loader a VK=1 engine opens at run time (backend_vulkan.c vk_load), by the names
# compiled into it: ldd never sees it, so a working Vulkan engine read as CPU-only (#2081).
_VULKAN_LOADER_NAMES = (b"libvulkan.so.1", b"vulkan-1.dll", b"libvulkan.1.dylib", b"libMoltenVK.dylib")


def vulkan_loader_present():
    """Whether the Vulkan loader the engine opens can be found: the GPU driver installs it."""
    import ctypes.util
    if sys.platform == "win32":
        root = os.environ.get("SystemRoot", r"C:\Windows")
        return Path(root, "System32", "vulkan-1.dll").is_file() or bool(ctypes.util.find_library("vulkan-1"))
    if sys.platform == "darwin":
        return bool(ctypes.util.find_library("vulkan") or ctypes.util.find_library("MoltenVK"))
    return bool(ctypes.util.find_library("vulkan")) or any(
        Path(d, "libvulkan.so.1").exists()
        for d in ("/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu", "/usr/lib64", "/usr/lib",
                  "/usr/local/lib"))


# What backend_metal.o compiles into every METAL=1 engine (backend_metal.mm's
# coli_metal_init messages, outside any #if). Metal.framework is linked, not loaded
# at run time, and macOS has no ldd: without these a working Metal build read as
# "GPU detected but the engine is CPU-only" (#2921).
_METAL_MARKERS = (b"[metal] pipeline failed", b"[metal] shader compile failed")
# Metal is switched on at run time, and not the same way in every engine, so the
# engine is told by its own messages:
#   qwen36 ([qwen36-metal], qwen36_metal.m): on unless COLI_METAL=0 (atoi), not with
#     KV_SLOTS > 1 (qwen36.c q36 graph eligibility);
#   Kimi K3 ([K3-METAL], kimi_k3.c): K3_METAL non-zero (atoi), not with KV_SLOTS > 1.
#     The name K3_METAL itself is in every engine, through coli_env.h's table;
#   Inkling ([inkling2], inkling.c and its headers): COLI_METAL starting with '1' and no
#     NOGPU; an Inkling-2 model also needs INK2_METAL starting with '1', and a build with
#     neither CUDA nor Vulkan ("runs on the CPU in this build") keeps Inkling-2 on the CPU;
#   colibri and glm53: COLI_METAL non-zero (atoi).
_METAL_ON_BY_DEFAULT = b"[qwen36-metal]"
_METAL_K3 = b"[K3-METAL]"
_METAL_INKLING = b"[inkling2]"
_METAL_INKLING2_CPU = b"Inkling-2 runs on the CPU in this build"


def _atoi(value):
    """C's atoi() of an environment value, as the engines read their switches."""
    match = re.match(r"\s*([+-]?\d+)", value or "")
    return int(match.group(1)) if match else 0


def _metal_engine(image):
    if _METAL_ON_BY_DEFAULT in image:
        return {"metal_engine": "qwen36", "metal_switch": "COLI_METAL", "metal_default": True}
    if _METAL_K3 in image:
        return {"metal_engine": "kimi_k3", "metal_switch": "K3_METAL", "metal_default": False}
    if _METAL_INKLING in image:
        return {"metal_engine": "inkling", "metal_switch": "COLI_METAL", "metal_default": False,
                "inkling2_cpu_build": _METAL_INKLING2_CPU in image}
    return {"metal_engine": "other", "metal_switch": "COLI_METAL", "metal_default": False}


def _inkling2_model(model):
    """config.json's model_type (or text_config's) starts with inkling2, as inkling.c
    ink_snap_v2 reads it."""
    try:
        config = json.loads(Path(model, "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    if not isinstance(config, dict):
        return False
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
    return any(str(c.get("model_type") or "").startswith("inkling2") for c in (config, text))


def metal_active(linkage, env=None, kv_slots=1, model=None):
    """(on, switch, why): whether a Metal engine (cuda_linkage's "metal") runs on the GPU
    with this environment, the variable that turns it on, and when it is off why, in the
    words of the check."""
    env = os.environ if env is None else env
    switch = linkage.get("metal_switch") or "COLI_METAL"
    value = env.get(switch)
    engine = linkage.get("metal_engine")
    slots = max(int(kv_slots or 1), _atoi(env.get("KV_SLOTS")))
    if linkage.get("metal_default"):
        if value is not None and _atoi(value) == 0:
            return False, switch, f"{switch}={value} keeps it on the CPU"
    elif engine == "inkling":
        if not (value or "").startswith("1"):
            return False, switch, f"{switch}=1 runs it on the Apple GPU"
        if env.get("NOGPU") is not None:
            return False, switch, "NOGPU keeps it on the CPU"
        if model is not None and _inkling2_model(model):
            if linkage.get("inkling2_cpu_build"):
                return False, switch, "Inkling-2 runs on the CPU in a build without CUDA or Vulkan"
            if not (env.get("INK2_METAL") or "").startswith("1"):
                return False, "INK2_METAL", "an Inkling-2 model also needs INK2_METAL=1"
    elif _atoi(value) == 0:
        return False, switch, f"{switch}=1 runs it on the Apple GPU"
    if engine in ("qwen36", "kimi_k3") and slots > 1:
        return False, switch, f"KV_SLOTS={slots} keeps it on the CPU (one conversation's state on the GPU)"
    return True, switch, None


def cuda_linkage(engine_path):
    """Return the engine's GPU linkage state without loading the executable or a GPU
    runtime: its CUDA/HIP runtime, else (a VK=1 build) the Vulkan loader it opens,
    reported with "vulkan": True, else (a METAL=1 build) "metal": True. Metal is part
    of macOS, so a Metal build is never missing its runtime."""
    engine = Path(engine_path)
    if not engine.is_file():
        return {"linked": False, "missing": False}
    state = _runtime_linkage(engine)
    if state["linked"] or state["missing"]:
        return state
    try:
        image = engine.read_bytes()
    except OSError:
        return state
    if any(name in image for name in _VULKAN_LOADER_NAMES):
        present = vulkan_loader_present()
        return {"linked": present, "missing": not present, "vulkan": True}
    if any(marker in image for marker in _METAL_MARKERS):
        return {"linked": True, "missing": False, "metal": True, **_metal_engine(image)}
    return state


def _runtime_linkage(engine):
    """The CUDA/HIP runtime an engine links (POSIX) or loads beside it (Windows)."""
    # `sys.platform` alone selects the branch, so a test can exercise the
    # Windows probe on a POSIX host by faking it. Faking `os.name` instead
    # would repoint pathlib at Windows semantics and turn the POSIX fixture
    # path into a WindowsPath that no longer resolves, so `is_file()` above
    # would return early. On every real host the two agree and this reads
    # exactly as `os.name == "posix"` did.
    if os.name == "posix" and sys.platform != "win32":
        try:
            result = subprocess.run(["ldd", str(engine)], capture_output=True, text=True,
                                    timeout=3, check=False)
        except (OSError, subprocess.SubprocessError):
            return {"linked": False, "missing": False}
        # A HIP/ROCm build links libamdhip64 (never libcudart), so match both
        # vendors here or a working AMD engine is reported CPU-only (#663). Mirrors
        # the vendor-aware probe cuda_binary() already uses in c/coli. A SYCL=1 build
        # (an Intel card) links libsycl, as sycl_binary() in c/coli reads it.
        lines = [line for line in result.stdout.splitlines()
                 if "libcudart" in line or "libamdhip64" in line or "libsycl" in line]
        return {"linked": any("not found" not in line for line in lines),
                "missing": any("not found" in line for line in lines)}
    if sys.platform == "win32":
        # Windows DLL-split builds never link the GPU runtime directly: the host
        # LoadLibrary's its backend at runtime (backend_loader.c), so there's no
        # import-table entry for ldd/dumpbin to see. Detect the GPU build from
        # the backend basename compiled into the host, then require that file
        # next to the executable. Asking for coli_cuda.dll unconditionally
        # failed a working HIP host (a hard error, not a warning), and requiring
        # the GLM routed-experts banner missed every Kimi K3 CUDA_DLL build.
        try:
            image = engine.read_bytes()
        except OSError:
            return {"linked": False, "missing": False}
        # The DeepSeek V4 engine has its own loader (backend_loader_dsv4.c):
        # it tries coli_cuda_dsv4_dg.dll then coli_cuda_dsv4.dll, so either
        # next to the engine means the tier can start.
        if b"[DSV4 CUDA]" in image:
            present = any((engine.parent / name).is_file()
                          for name in ("coli_cuda_dsv4_dg.dll", "coli_cuda_dsv4.dll"))
            return {"linked": present, "missing": not present}
        expected = windows_backend_dll(image)
        if expected is None:
            return {"linked": False, "missing": False}
        dll_present = (engine.parent / expected).is_file()
        return {"linked": dll_present, "missing": not dll_present}
    return {"linked": False, "missing": False}


def missing_shared_libraries(engine_path):
    """Shared libraries the engine needs but the loader cannot resolve.

    A binary built elsewhere (a prebuilt release, a copied build, a disk moved to a
    fresh host) can be present and executable yet still fail to start. The engine
    exits before printing anything and the caller only sees "engine exited
    unexpectedly", so name the unresolved libraries instead. Typical case: a minimal
    image without libgomp1, where every OpenMP build reports
    "libgomp.so.1 => not found".
    """
    engine = Path(engine_path)
    if os.name != "posix" or not engine.is_file():
        return []
    try:
        result = subprocess.run(["ldd", str(engine)], capture_output=True, text=True,
                                timeout=3, check=False)
    except (OSError, subprocess.SubprocessError):
        return []          # no ldd (musl, macOS): cannot tell, so claim nothing
    return sorted({line.split("=>")[0].strip()
                   for line in result.stdout.splitlines() if "not found" in line})


def _decision_head_check(model, resolved):
    """A decision head beside a chat model's shards (Clef): its config must read
    and fit the backbone, or the engine refuses to start."""
    from family_registry import decision_head_of
    head = decision_head_of(resolved)
    try:
        config = json.loads((Path(model) / head.files[0]).read_text(encoding="utf-8"))
        hidden = config.get("hidden_size")
    except (OSError, ValueError, AttributeError) as error:
        return _check("model.decision_head", "fail", f"{head.files[0]} is unreadable: {error}")
    want = resolved.family_config.get("hidden_size")
    if hidden != want:
        return _check("model.decision_head", "fail",
                      f"{head.display_name} head reads hidden size {hidden}, the backbone has {want}")
    return _check("model.decision_head", "pass",
                  f"{head.display_name} decision head: POST /v1/systemone answers natively",
                  head=head.id, hidden_size=hidden)


def run_doctor(model, ram_gb=0, context=4096, gpu_indices=None, vram_gb=0, *,
               engine_path, available_memory=None, available_disk=None, gpus=None,
               linkage=None, deep=False, mirror_dir=None, kv_slots=1,
               engine_error=None):
    """Collect a complete report. No model payload, engine, or CUDA context is loaded."""
    model = Path(model).expanduser().resolve()
    checks = []
    plan = None
    resolved = None

    if model.is_dir() and os.access(model, os.R_OK):
        checks.append(_check("model.path", "pass", "model directory is readable", path=str(model)))
    elif model.is_dir():
        checks.append(_check("model.path", "fail", "model directory is not readable", path=str(model)))
    else:
        checks.append(_check("model.path", "fail", "model directory does not exist", path=str(model)))

    config = model / "config.json"
    try:
        valid_config = isinstance(json.loads(config.read_text(encoding="utf-8")), dict)
    except (OSError, ValueError):
        valid_config = False
    checks.append(_check("model.config", "pass" if valid_config else "fail",
                         "config.json is valid" if valid_config else "config.json is missing or invalid"))
    if valid_config:
        try:
            resolved = resolve_model(model)
            checks.append(_check("model.family", "pass",
                                 f"{resolved.descriptor.display_name} family is registered",
                                 family_id=resolved.descriptor.id,
                                 model_type=resolved.model_type,
                                 descriptor=public_metadata(resolved.descriptor)))
            if resolved.decision_head:
                checks.append(_decision_head_check(model, resolved))
        except (FamilyConfigError, UnknownFamilyError) as error:
            checks.append(_check("model.family", "fail", str(error)))
    else:
        checks.append(_check("model.family", "skip", "family detection requires a valid config"))
    candidates = ("tokenizer.json",)
    if resolved is not None:
        family = resolved.descriptor
        candidates = (family.tokenizer_file,) + family.tokenizer_fallbacks
    found = next((name for name in candidates if (model / name).is_file()), None)
    checks.append(_check("model.tokenizer", "pass" if found else "fail",
                         f"{found} found" if found else f"{candidates[0]} is missing"))
    if model.is_dir() and os.access(model, os.W_OK):
        checks.append(_check("storage.persistence", "pass", "model directory can store usage and KV state"))
    elif model.is_dir():
        checks.append(_check("storage.persistence", "warn", "model directory is read-only; disable persistence or change permissions"))
    else:
        checks.append(_check("storage.persistence", "skip", "persistence requires a model directory"))

    engine = Path(engine_path)
    # On Windows, os.access(X_OK) always returns True for any existing file
    # (NTFS has no execute bit; executability is governed by file extension).
    # So a chmod(0o644) "non-executable" scenario can't be detected via X_OK
    # on Windows. Use a platform-aware check: on POSIX, honor the mode bits;
    # on Windows, any existing file is treated as executable. (#141)
    if sys.platform == "win32":
        engine_ok = engine.is_file()
    else:
        engine_ok = engine.is_file() and os.access(engine, os.X_OK)
    if engine_error:
        checks.append(_check("engine.binary", "fail", str(engine_error), path=str(engine)))
    elif engine_ok:
        unresolved = missing_shared_libraries(engine)
        if unresolved:
            checks.append(_check("engine.binary", "fail",
                                 "engine cannot load: " + ", ".join(unresolved) +
                                 " (install the runtime package, e.g. libgomp1, and retry)",
                                 path=str(engine), missing=unresolved))
        else:
            checks.append(_check("engine.binary", "pass", "engine executable is ready", path=str(engine)))
    elif engine.is_file():
        checks.append(_check("engine.binary", "fail", "engine exists but is not executable", path=str(engine)))
    else:
        checks.append(_check("engine.binary", "fail", "engine is not built", path=str(engine)))

    detected_gpus = discover_gpus() if gpus is None else list(gpus)
    linkage = cuda_linkage(engine) if linkage is None else linkage
    if linkage.get("vulkan") and linkage.get("linked") and gpu_indices:
        # --gpu on a Vulkan build names Vulkan devices, numbered as the engine enumerates
        # them (COLI_VK_DEV, COLI_VK_DEV2), not the CUDA/ROCm inventory (#2127)
        from setup_hw import detect_vulkan
        detected_gpus = [dict(device, index=index) for index, device
                         in enumerate(detect_vulkan().get("devices", [])[:8])]
    selected_gpus = detected_gpus
    if gpu_indices is not None:
        wanted = set(gpu_indices)
        selected_gpus = [gpu for gpu in detected_gpus if gpu["index"] in wanted]

    if gpu_indices == []:
        checks.append(_check("accelerator.gpu", "skip", "GPU use was explicitly disabled"))
    elif (linkage.get("vulkan") and linkage.get("linked") and gpu_indices
          and (len(gpu_indices) > 2 or len(set(gpu_indices)) != len(gpu_indices))):
        # what coli refuses for a Vulkan build: COLI_VK_DEV and one different COLI_VK_DEV2
        checks.append(_check("accelerator.gpu", "fail",
                             "a Vulkan build takes one device index, or two different ones",
                             requested=gpu_indices))
    elif gpu_indices is not None and len(selected_gpus) != len(set(gpu_indices)):
        checks.append(_check("accelerator.gpu", "fail", "one or more requested GPUs were not detected",
                             requested=gpu_indices, detected=[gpu["index"] for gpu in detected_gpus]))
    elif linkage.get("vulkan") and linkage.get("missing"):
        checks.append(_check("accelerator.gpu", "fail",
                             "the engine is a Vulkan build but the Vulkan loader is missing "
                             "(the GPU driver installs it)"))
    elif linkage.get("vulkan") and linkage.get("linked"):
        # the device the engine picks is its own probe's (coli_vk_init): any Vulkan GPU,
        # not only the CUDA/ROCm inventory below
        checks.append(_check("accelerator.gpu", "pass", "Vulkan engine; the loader is installed "
                             "(COLI_VULKAN=1 runs the expert tier and the dense chain on the GPU)",
                             devices=[gpu["index"] for gpu in selected_gpus]))
    elif linkage.get("metal") and linkage.get("linked"):
        metal = [gpu for gpu in selected_gpus if gpu.get("backend") == "metal"]
        on, switch, why = metal_active(linkage, kv_slots=kv_slots, model=model)
        if not metal:
            checks.append(_check("accelerator.gpu", "warn",
                                 "the engine is a Metal build but no Metal GPU was detected; "
                                 "it runs on the CPU"))
        elif on:
            checks.append(_check("accelerator.gpu", "pass",
                                 "Metal engine on the Apple GPU (unified memory)",
                                 devices=[gpu["index"] for gpu in metal], unified=True,
                                 switch=switch))
        else:
            # a Metal build that this environment leaves on the CPU, as the engine will
            checks.append(_check("accelerator.gpu", "warn",
                                 f"Metal engine, but it runs on the CPU here: {why}",
                                 devices=[gpu["index"] for gpu in metal], switch=switch))
    elif selected_gpus and linkage.get("missing"):
        checks.append(_check("accelerator.gpu", "fail", "GPU runtime library is missing"))
    elif selected_gpus and linkage.get("linked"):
        checks.append(_check("accelerator.gpu", "pass", "GPU engine and devices are available",
                             devices=[gpu["index"] for gpu in selected_gpus],
                             unified=any(gpu.get("unified_memory", False)
                                         for gpu in selected_gpus)))
    elif selected_gpus:
        checks.append(_check("accelerator.gpu", "warn", "GPU detected but the engine is CPU-only",
                             devices=[gpu["index"] for gpu in selected_gpus]))
    else:
        checks.append(_check("accelerator.gpu", "skip", "no supported GPU detected; CPU path is available"))

    try:
        if resolved is None:
            raise ValueError("placement requires a registered model family")
        # The placement report describes this installed engine, not merely the
        # hardware visible on the host. A CPU-only binary cannot spend VRAM;
        # passing discovered GPUs through here made doctor contradict its own
        # accelerator check and emit CUDA-only tuning advice. Keep inventory
        # details in accelerator.gpu above, but build an executable plan below.
        cuda = linkage.get("linked") and not linkage.get("vulkan") and not linkage.get("metal")
        plan_gpus = detected_gpus if cuda else []
        plan_gpu_indices = gpu_indices if cuda else []
        plan_vram_gb = vram_gb if cuda else 0
        if (linkage.get("metal") and linkage.get("linked") and gpu_indices != []
                and metal_active(linkage, kv_slots=kv_slots, model=model)[0]):
            # a Metal engine that runs on the GPU here: the Apple GPU as the planner knows
            # it (identity only, unified memory, no VRAM budget to spend:
            # resource_plan._discover_metal_gpus), so the plan's device line reads
            # "Metal ... unified memory" instead of a CPU-only plan (#2921)
            plan_gpus = [gpu for gpu in detected_gpus if gpu.get("backend") == "metal"]
            plan_gpu_indices = gpu_indices
        # a Vulkan engine: the plan of a COLI_VULKAN=1 run (the dense weights on the device,
        # the Vulkan line), not the CPU path's
        # Ambient COLI_VULKAN must not give a CPU binary a Vulkan plan, and
        # an explicit CPU selection disables this path even in a VK build.
        vulkan_active = linkage.get("vulkan") and linkage.get("linked") and gpu_indices != []
        plan_env = dict(os.environ, COLI_VULKAN="1" if vulkan_active else "0")
        if vulkan_active and gpu_indices:
            # --gpu N: the device the launcher opens with COLI_VK_DEV=N (#2127)
            plan_env["COLI_VK_DEV"] = str(gpu_indices[0])
        plan = build_plan(model, ram_gb, context, plan_gpu_indices, plan_vram_gb,
                          available_memory=available_memory, available_disk=available_disk,
                          gpus=plan_gpus, kv_slots=kv_slots, env=plan_env)
        # build_plan() owns the single memory probe -- min(host MemAvailable,
        # finite cgroup headroom); 0 means nothing could measure it (T15).
        available_memory = plan["memory"]["available_bytes"]
        model_info = plan["model"]
        checks.append(_check("model.shards", "pass", "safetensors headers are valid",
                             shards=model_info["shards"], model_bytes=model_info["model_bytes"]))
        disk = plan["tiers"]["disk"]
        disk_status = "warn" if disk["available_bytes"] < GB else "pass"
        disk_summary = ("less than 1 GB is free for runtime state" if disk_status == "warn" else
                        "model backing store is available")
        checks.append(_check("storage.disk", disk_status, disk_summary,
                             available_bytes=disk["available_bytes"], model_bytes=disk["model_bytes"]))
        ram = plan["tiers"]["ram"]
        if not available_memory:
            ram_status, ram_summary = "warn", "available RAM could not be measured"
        elif ram["budget_bytes"] > available_memory:
            ram_status, ram_summary = "fail", "planned RAM budget exceeds available memory"
        elif ram["cache_slots_per_layer"] < 1:
            ram_status, ram_summary = "fail", "RAM budget cannot hold one expert slot per sparse layer"
        else:
            ram_status, ram_summary = "pass", "RAM budget is viable"
        checks.append(_check("memory.ram", ram_status, ram_summary,
                             available_bytes=available_memory, budget_bytes=ram["budget_bytes"],
                             cache_slots_per_layer=ram["cache_slots_per_layer"]))
        if plan["warnings"]:
            checks.append(_check("placement.plan", "warn", "; ".join(plan["warnings"])))
        else:
            checks.append(_check("placement.plan", "pass", "tier placement has no warnings"))
        # #379: read-and-display only -- the cached value colibri.c already measured
        # (F_NOCACHE probe) on a Metal+darwin startup, never re-probed here. A cache
        # that exists but is not trusted says WHY (#386 r2, F10) -- "no cached probe
        # yet" would be a lie with a file sitting right there.
        ssd_gbs = plan.get("ssd_probe_gbs")
        ssd_state = plan.get("ssd_probe_state")
        if ssd_gbs is not None:
            checks.append(_check("storage.ssd_probe", "pass",
                                 f"F_NOCACHE probe: {ssd_gbs:.1f} GB/s (cached, .coli_ssd)", gbs=ssd_gbs))
        elif ssd_state in SSD_PROBE_PENDING:
            checks.append(_check("storage.ssd_probe", "skip",
                                 SSD_PROBE_PENDING[ssd_state], state=ssd_state))
        else:
            checks.append(_check("storage.ssd_probe", "skip",
                                 "no cached probe yet; measured on the first Metal+darwin engine start"))
    except PlannerUnsupportedError as error:
        checks.append(_check("model.shards", "pass", "safetensors headers are readable",
                             shards=len(list(model.glob("*.safetensors")))))
        checks.append(_check("storage.disk", "skip",
                             "storage projection requires a family planner"))
        checks.append(_check("memory.ram", "skip",
                             "RAM projection requires a family planner"))
        checks.append(_check("placement.plan", "skip", str(error)))
        checks.append(_check("storage.ssd_probe", "skip",
                             "probe surfacing requires a family planner"))
    except CgroupError as error:
        # A present but malformed, incomplete or unreadable cgroup/procfs input
        # is a refusal with a reason, not "could not be measured" (T15 A1).
        checks.append(_check("model.shards", "skip", "shard summary requires an admissible memory budget"))
        checks.append(_check("storage.disk", "skip", "storage check requires an admissible memory budget"))
        checks.append(_check("memory.ram", "fail", str(error)))
        checks.append(_check("placement.plan", "skip", "placement requires an admissible memory budget"))
        checks.append(_check("storage.ssd_probe", "skip",
                             "probe surfacing requires an admissible memory budget"))
    except (OSError, ValueError, KeyError, TypeError) as error:
        checks.append(_check("model.shards", "fail", str(error)))
        checks.append(_check("storage.disk", "skip", "storage check requires a valid model"))
        checks.append(_check("memory.ram", "skip", "RAM projection requires a valid model"))
        checks.append(_check("placement.plan", "skip", "placement requires a valid model"))
        checks.append(_check("storage.ssd_probe", "skip", "probe surfacing requires a valid model"))

    if deep:
        try:
            deep_report = deep_container_report(model, mirror_dir=mirror_dir)
            details = deep_report["container"]
            checks.append(_check(
                "model.container", "pass",
                "all tensor headers and layouts are internally consistent",
                **details,
            ))
            sequence = deep_report["sequence"]
            checks.append(_check(
                "model.shard_sequence", sequence["status"], sequence["summary"],
                **sequence.get("details", {}),
            ))
            required = deep_report["required"]
            checks.append(_check(
                "model.required", required["status"], required["summary"],
                **required.get("details", {}),
            ))
            index = deep_report["index"]
            checks.append(_check("model.index", index["status"], index["summary"],
                                 **index.get("details", {})))
            mirror = deep_report["mirror"]
            checks.append(_check("storage.mirror", mirror["status"], mirror["summary"],
                                 **mirror.get("details", {})))
        except (OSError, ValueError) as error:
            checks.append(_check("model.container", "fail", str(error)))
            checks.append(_check(
                "model.shard_sequence", "skip",
                "shard sequence check requires a valid container",
            ))
            checks.append(_check(
                "model.required", "skip",
                "required-tensor check requires a valid container",
            ))
            checks.append(_check("model.index", "skip", "index check requires a valid container"))
            checks.append(_check("storage.mirror", "skip", "mirror check requires a valid container"))

    statuses = {item["status"] for item in checks}
    status = "error" if "fail" in statuses else "warning" if "warn" in statuses else "ok"
    return {"schema_version": 1, "status": status, "model": str(model),
            "mode": "deep" if deep else "standard", "checks": checks, "plan": plan}


def run_image_doctor(model, engine_path, available_memory=None):
    """doctor for a text-to-image pipeline: the checks that apply to it.

    There is no config.json, no expert cache and no KV state to place, so the
    text checks would report failures that are not failures. What can be wrong
    here is a missing component, a missing tokenizer, an engine that is not
    built, or weights that do not fit in RAM even with the text encoder loaded
    on demand."""
    from image_engine import COMPONENTS, TOKENIZER_FILE, plan_image_model
    model = Path(model).expanduser().resolve()
    checks = []
    readable = model.is_dir() and os.access(model, os.R_OK)
    checks.append(_check("model.path", "pass" if readable else "fail",
                         "model directory is readable" if readable else
                         "model directory is missing or not readable", path=str(model)))
    try:
        resolved = resolve_model(model)
        checks.append(_check("model.family", "pass",
                             f"{resolved.descriptor.display_name} pipeline is registered",
                             family_id=resolved.descriptor.id, model_type=resolved.model_type,
                             descriptor=public_metadata(resolved.descriptor)))
    except (FamilyConfigError, UnknownFamilyError) as error:
        checks.append(_check("model.family", "fail", str(error)))
    missing = [name for name in COMPONENTS if not (model / name).is_dir()]
    checks.append(_check("model.components", "fail" if missing else "pass",
                         "missing: " + ", ".join(f"{name}/" for name in missing) if missing
                         else "text_encoder, transformer, vae, processor and scheduler present"))
    tokenizer = model / TOKENIZER_FILE
    checks.append(_check("model.tokenizer", "pass" if tokenizer.is_file() else "fail",
                         f"{TOKENIZER_FILE} found" if tokenizer.is_file()
                         else f"{TOKENIZER_FILE} is missing"))
    engine = Path(engine_path)
    engine_ok = engine.is_file() and (sys.platform == "win32" or os.access(engine, os.X_OK))
    checks.append(_check("engine.binary", "pass" if engine_ok else "fail",
                         "engine executable is ready" if engine_ok else "engine is not built",
                         path=str(engine)))
    plan = None
    try:
        available_memory = memory_available() if available_memory is None else available_memory
        plan = plan_image_model(model, available_memory or None)
        on_demand = plan["modes"]["text_encoder_on_demand"]
        resident = plan["modes"]["resident"]
        if not available_memory:
            status, summary = "warn", "available RAM could not be measured"
        elif resident.get("fits"):
            status, summary = "pass", "all weights fit in RAM together"
        elif on_demand.get("fits"):
            status, summary = ("warn", "weights fit only with the text encoder loaded on demand")
        else:
            status, summary = "fail", "the weights do not fit in the available RAM"
        checks.append(_check("memory.ram", status, summary, available_bytes=available_memory,
                             resident_bytes=resident["peak_bytes"],
                             on_demand_peak_bytes=on_demand["peak_bytes"]))
        for warning in plan["warnings"]:
            checks.append(_check("model.weights", "warn", warning))
    except CgroupError as error:
        checks.append(_check("memory.ram", "fail", str(error)))
    except (OSError, ValueError, KeyError) as error:
        checks.append(_check("model.weights", "fail", str(error)))
    statuses = {item["status"] for item in checks}
    status = "error" if "fail" in statuses else "warning" if "warn" in statuses else "ok"
    # The image plan has its own shape; it rides in `image_plan` so a consumer
    # of `plan` (the text placement report) never meets a document it cannot read.
    return {"schema_version": 1, "status": status, "model": str(model), "mode": "standard",
            "checks": checks, "plan": None, "image_plan": plan}


def run_decision_doctor(model, engine_path, available_memory=None):
    """doctor for a decision model (Laya, GLiNER2.5-Decide): no experts and no
    KV state. What can be wrong is a missing file of the checkpoint, an engine
    that is not built, or weights that do not fit in RAM as f32."""
    import json
    import struct
    model = Path(model).expanduser().resolve()
    checks = []
    readable = model.is_dir() and os.access(model, os.R_OK)
    checks.append(_check("model.path", "pass" if readable else "fail",
                         "model directory is readable" if readable else
                         "model directory is missing or not readable", path=str(model)))
    try:
        resolved = resolve_model(model)
        checks.append(_check("model.family", "pass",
                             f"{resolved.descriptor.display_name} decision model is registered",
                             family_id=resolved.descriptor.id, model_type=resolved.model_type,
                             descriptor=public_metadata(resolved.descriptor)))
        files = (resolved.descriptor.tokenizer_file,) + resolved.descriptor.checkpoint_files
    except (FamilyConfigError, UnknownFamilyError) as error:
        checks.append(_check("model.family", "fail", str(error)))
        files = ()
    for name in files:
        present = (model / name).is_file()
        checks.append(_check("model.files", "pass" if present else "fail",
                             f"{name} found" if present else f"{name} is missing"))
    engine = Path(engine_path)
    engine_ok = engine.is_file() and (sys.platform == "win32" or os.access(engine, os.X_OK))
    checks.append(_check("engine.binary", "pass" if engine_ok else "fail",
                         "engine executable is ready" if engine_ok else "engine is not built",
                         path=str(engine)))
    try:
        file_size, raw_header, header = _safetensors_header(
            model / "model.safetensors", max_header=64 << 20)
        payload_size = file_size - 8 - len(raw_header)
        params = 0
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            _tensor_layout(entry, payload_size)
            count = 1
            for dim in entry["shape"]:
                count *= dim
            params += count
        needed = params * 4
        available_memory = memory_available() if available_memory is None else available_memory
        if available_memory is None:
            status, summary = "warn", "available RAM could not be measured"
        elif needed < available_memory:
            status, summary = "pass", f"{needed / 1e9:.1f} GB of f32 weights fit in RAM"
        else:
            status, summary = "fail", f"{needed / 1e9:.1f} GB of f32 weights do not fit in RAM"
        checks.append(_check("memory.ram", status, summary, available_bytes=available_memory,
                             weight_bytes=needed, params=params))
    except CgroupError as error:
        checks.append(_check("memory.ram", "fail", str(error)))
    except (OSError, ValueError, struct.error) as error:
        checks.append(_check("model.weights", "fail", f"model.safetensors: {error}"))
    statuses = {item["status"] for item in checks}
    status = "error" if "fail" in statuses else "warning" if "warn" in statuses else "ok"
    return {"schema_version": 1, "status": status, "model": str(model), "mode": "standard",
            "checks": checks, "plan": None}


def format_doctor(report):
    icons = {"pass": "ok", "warn": "warn", "fail": "fail", "skip": "skip"}
    # model is null in the JSON when none was given (#724); say that rather than "None"
    lines = [f"colibri doctor · {report['model'] or '(no model given)'}"]
    for check in report["checks"]:
        lines.append(f"[{icons[check['status']]:>4}] {check['id']:<18} {check['summary']}")
    if report["plan"]:
        lines.extend(["", format_plan(report["plan"])])
    elif report.get("image_plan"):
        from image_engine import format_image_plan
        lines.extend(["", format_image_plan(report["image_plan"])])
    lines.extend(["", f"result {report['status']}"])
    return "\n".join(lines)


def exit_code(report):
    return 1 if report["status"] == "error" else 0
