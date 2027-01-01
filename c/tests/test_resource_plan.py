import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.cli_memory_fixture import cli_with_memory, memory_inputs
from resource_plan import (
    GB,
    MANY_COMPUTE_UNITS,
    CgroupFormatError,
    analyze_model,
    build_plan,
    chat_context,
    cpu_socket_count,
    darwin_available_bytes,
    discover_gpus,
    environment_for_plan,
    format_plan,
    memory_available,
    windows_available_bytes,
    WINDOWS_MEMORYSTATUSEX_FIELDS,
    parse_ssd_cache,
    physical_cpu_count,
    read_ssd_probe,
    ssd_probe_state,
    team_cpu_count,
)


def analyze_qwen38_mtp(model, env, vulkan=None):
    """The analysis build_plan works from, after the MTP head's pricing."""
    import resource_plan
    info = resource_plan.qwen38_int4_sidecar(resource_plan.analyze_model(model))
    return resource_plan._q38_mtp_head(info, env, vulkan)


def integrated(compute_units):
    """The device setup_hw reports for an integrated GPU with that many compute units."""
    return {"type": "integrated", "compute_units": compute_units}


# 1.0000001: an f32 that is not a bf16 widened (its low half is not zero)
NOT_BF16 = struct.pack("<f", 1.0000001)


def write_shard(path, tensors, f32_fill=None):
    offset = 0
    header = {}
    for tensor in tensors:
        name, size, *metadata = tensor
        dtype = metadata[0] if metadata else "U8"
        shape = metadata[1] if len(metadata) > 1 else [size]
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps(header).encode()
    # The planner reads headers and file sizes, and the values of one kind of
    # tensor only: an F32 matrix an engine uploads as bf16 when every value is
    # one (resource_plan._bf16_exact), which zeros are. Extending the file
    # retains the zero-filled payload without allocating it in Python;
    # filesystems supporting sparse extension also avoid writing gigabytes.
    # f32_fill: the F32 tensors' values instead (NOT_BF16, as the engines' tiny
    # fixtures, whose random values stay f32).
    with path.open("wb") as stream:
        stream.write(struct.pack("<Q", len(raw)))
        stream.write(raw)
        base = stream.tell()
        if f32_fill:
            for meta in header.values():
                if meta["dtype"] == "F32":
                    start, end = meta["data_offsets"]
                    stream.seek(base + start)
                    stream.write(f32_fill * ((end - start) // 4))
        stream.truncate(base + offset)


def write_gguf(path, tensors, arch, blocks, nextn=0):
    """A GGUF v3 file as tools/gguf_reader.py reads it: (name, ggml type, dims in ggml
    order) tensors of type 0 (F32) or 8 (Q8_0), the payload extended as write_shard's;
    nextn: its nextn_predict_layers (an MTP head's blocks past the model's)."""
    def text(value):
        return struct.pack("<Q", len(value.encode())) + value.encode()
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 3 if nextn else 2)
    out += text("general.architecture") + struct.pack("<I", 8) + text(arch)
    out += text(f"{arch}.block_count") + struct.pack("<II", 4, blocks)
    if nextn:
        out += text(f"{arch}.nextn_predict_layers") + struct.pack("<II", 4, nextn)
    offset = 0
    for name, kind, dims in tensors:
        count = 1
        for dim in dims:
            count *= dim
        out += text(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, kind, offset)
        offset += -(-(count * 4 if kind == 0 else count // 32 * 34) // 32) * 32
    with path.open("wb") as stream:
        stream.write(out)
        stream.truncate(-(-len(out) // 32) * 32 + offset)


class ShardFixtureTest(unittest.TestCase):
    def test_extended_payload_preserves_header_offsets_size_and_zero_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.safetensors"
            write_shard(path, [("first", 3), ("second", 5)])
            with path.open("rb") as stream:
                header_size, = struct.unpack("<Q", stream.read(8))
                header = json.loads(stream.read(header_size))
                self.assertEqual(header["first"]["data_offsets"], [0, 3])
                self.assertEqual(header["second"]["data_offsets"], [3, 8])
                self.assertEqual(stream.read(), b"\0" * 8)
            self.assertEqual(path.stat().st_size, 8 + header_size + 8)


class ResourcePlanTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.model = Path(self.tmp.name)
        (self.model / "config.json").write_text(json.dumps({
            "model_type": "glm_moe_dsa",
            "num_hidden_layers": 2,
            "n_routed_experts": 2,
            "kv_lora_rank": 4,
            "qk_rope_head_dim": 2,
            "qk_nope_head_dim": 3,
            "v_head_dim": 5,
            "num_attention_heads": 2,
        }))
        write_shard(self.model / "model.safetensors", [
            ("model.embed_tokens.weight", 100),
            ("model.layers.0.self_attn.q_a_proj.weight", 200),
            ("model.layers.1.mlp.experts.0.gate_proj.weight", 30),
            ("model.layers.1.mlp.experts.0.up_proj.weight", 30),
            ("model.layers.1.mlp.experts.1.gate_proj.weight", 30),
            ("model.layers.1.mlp.experts.1.up_proj.weight", 30),
        ])

    def tearDown(self):
        self.tmp.cleanup()

    def test_analyzes_dense_and_expert_storage(self):
        info = analyze_model(self.model)
        self.assertEqual(info["dense_bytes"], 300)
        self.assertEqual(info["expert_bytes"], 120)
        self.assertEqual(info["expert_count"], 2)
        self.assertEqual(info["per_cap_bytes"], 60)

    def test_memory_available_is_positive(self):
        # Regression: on native Windows CPython, /proc/meminfo does not exist,
        # so the Linux-only path returned 0 and the expert cache was sized to
        # 0 slots/layer. The value must be a sane positive number of bytes.
        if sys.platform.startswith("linux"):
            self.assertEqual(memory_available(**memory_inputs(self.model)), 8 << 30)
        else:
            self.assertGreater(memory_available(), 0)

    def test_apple_silicon_reports_unified_host_memory_without_fake_vram(self):
        # Host memory topology is a hardware fact, independent of whether the
        # selected engine can place anything on the GPU.  In particular glm53
        # is CPU-only today, but an M-series Mac must not be reported as
        # memory.unified=false merely because planning_gpus is empty.
        with mock.patch.object(sys, "platform", "darwin"), \
             mock.patch("resource_plan.platform.machine", return_value="arm64"):
            plan = build_plan(self.model, ram_gb=16, available_memory=32 * GB,
                              available_disk=1, gpus=[], physical_cpus=8,
                              cpu_sockets=1)
        self.assertTrue(plan["memory"]["unified"])
        self.assertEqual(plan["tiers"]["vram"]["budget_bytes"], 0)
        self.assertFalse(any("jointly constrained" in warning
                             for warning in plan["warnings"]))

    def test_macos_discovers_metal_gpu_without_cuda_or_rocm_probes(self):
        output = json.dumps({"SPDisplaysDataType": [{
            "_name": "Apple M1 Pro",
            "sppci_model": "Apple M1 Pro",
            "spdisplays_mtlgpufamilysupport": "spdisplays_metal4",
        }]})
        result = subprocess.CompletedProcess(args=[], returncode=0,
                                             stdout=output, stderr="")
        with mock.patch.object(sys, "platform", "darwin"), \
             mock.patch("resource_plan.subprocess.run", return_value=result) as run:
            devices = discover_gpus()
        self.assertEqual(devices, [{"index": 0, "name": "Apple M1 Pro",
                                    "total_bytes": 0, "free_bytes": None,
                                    "unified_memory": True, "backend": "metal"}])
        self.assertEqual(run.call_args.args[0],
                         ["system_profiler", "SPDisplaysDataType", "-json"])
        plan = build_plan(self.model, ram_gb=16, available_memory=32 * GB,
                  available_disk=1, gpus=devices, physical_cpus=8,
                  cpu_sockets=1)
        self.assertIn("Metal  0:Apple M1 Pro · unified memory",
                  format_plan(plan))

    def test_glm53_auto_tune_does_not_emit_generic_inert_knobs(self):
        from resource_plan import _auto_tune

        generic = _auto_tune("disk", 0.50, [], 1, False)
        self.assertIn("DRAFT", generic)
        self.assertIn("PIPE", generic)

        glm53 = _auto_tune("disk", 0.50, [], 1, False,
                           engine_group="glm53")
        self.assertEqual(glm53, {})

    def test_only_the_colibri_engine_gets_its_own_knobs(self):
        """DRAFT, PIPE, COLI_CUDA_PIPE, COLI_NUMA and PIN_GB are read by
        colibri.c and by no other engine. glm53 was excluded; every other
        sibling was still told to set them, in `coli plan`, in `coli doctor`
        and in the --auto-tier environment."""
        from family_registry import all_families
        from resource_plan import _auto_tune

        gpu = [{"index": 0, "name": "GPU", "total_bytes": 24 * GB,
                "free_bytes": 24 * GB}]
        cases = (("disk", 0.50, [], 2), ("compute", 1.0, [], 2),
                 ("compute", 1.0, gpu, 2), ("mixed", 0.80, gpu + gpu, 1))
        core = [_auto_tune(*case, False, engine_group="colibri-core") for case in cases]
        core_keys = {key for tune in core for key in tune}
        self.assertEqual(core_keys, {"DRAFT", "PIPE", "COLI_CUDA_PIPE", "COLI_NUMA",
                                     "_numa_hint", "PIN_GB"})
        groups = {family.engine_group for family in all_families()} - {"colibri-core"}
        self.assertIn("qwen36", groups)
        # qwen36 has knobs of its own here (COLI_NUMA on a CPU run with several memory nodes,
        # OMP_PROC_BIND with a card; the tests below); none of colibri.c's reach any sibling
        for group in sorted(groups):
            for case in cases:
                with self.subTest(engine_group=group, case=case[:2]):
                    tune = _auto_tune(*case, False, engine_group=group)
                    self.assertFalse(set(tune) & core_keys, tune)
                    if group != "qwen36":
                        self.assertEqual(tune, {})

    def test_qwen36_cpu_plan_spreads_memory_over_several_nodes(self):
        """qwen36 is the one sibling that reads COLI_NUMA: a CPU plan on a host
        with more than one memory node sets it; one node, or a card in the
        plan, does not; the other knobs stay colibri.c's."""
        from resource_plan import _auto_tune

        gpu = [{"index": 0, "name": "GPU", "total_bytes": 24 * GB, "free_bytes": 24 * GB}]
        spread = _auto_tune("compute", 1.0, [], 1, False, engine_group="qwen36", memory_nodes=2)
        self.assertEqual(set(spread), {"COLI_NUMA"})
        self.assertEqual(spread["COLI_NUMA"]["value"], "1")
        self.assertEqual(_auto_tune("compute", 1.0, [], 1, False, engine_group="qwen36", memory_nodes=1), {})
        self.assertNotIn("COLI_NUMA", _auto_tune("compute", 1.0, gpu, 1, False, engine_group="qwen36", memory_nodes=2))
        self.assertEqual(_auto_tune("compute", 1.0, [], 2, False, engine_group="qwen38", memory_nodes=2), {})

    def test_qwen36_card_run_binds_its_cpu_team(self):
        """A qwen36 card run's CPU team is bound (OMP_PROC_BIND=close): unbound, two B60s
        decoded at 84 or 14 tok/s run to run; bound, 83 every time. A CPU run is left to the
        engine's own binding (omp_tune.h); the other engines are not touched."""
        from resource_plan import _auto_tune

        gpu = [{"index": 0, "name": "GPU", "total_bytes": 24 * GB, "free_bytes": 24 * GB}]
        card = _auto_tune("compute", 1.0, gpu, 1, False, engine_group="qwen36", memory_nodes=2)
        self.assertEqual(card, {"OMP_PROC_BIND": card["OMP_PROC_BIND"]})
        self.assertEqual(card["OMP_PROC_BIND"]["value"], "close")
        self.assertNotIn("OMP_PROC_BIND", _auto_tune("compute", 1.0, [], 1, False, engine_group="qwen36", memory_nodes=2))
        self.assertNotIn("OMP_PROC_BIND", _auto_tune("compute", 1.0, gpu, 1, False, engine_group="qwen38"))
        self.assertNotIn("OMP_PROC_BIND", _auto_tune("compute", 1.0, gpu, 1, False, engine_group="colibri-core"))

    def test_qwen36_cpu_team_is_one_memory_nodes_cores(self):
        """qwen36 on a CPU with several memory nodes decodes fastest with one node's
        worth of threads (60 cores in two nodes: 30 threads 47 tok/s, 60 threads 41);
        one node, a card in the plan, or another engine keep the whole team."""
        from resource_plan import qwen36_cpu_team

        self.assertEqual(qwen36_cpu_team(60, 2, False, "qwen36"), 30)
        self.assertEqual(qwen36_cpu_team(64, 4, False, "qwen36"), 16)
        self.assertEqual(qwen36_cpu_team(1, 2, False, "qwen36"), 1)
        self.assertIsNone(qwen36_cpu_team(60, 1, False, "qwen36"))
        self.assertIsNone(qwen36_cpu_team(60, 2, True, "qwen36"))
        self.assertIsNone(qwen36_cpu_team(60, 2, False, "qwen38"))
        self.assertIsNone(qwen36_cpu_team(60, 2, False, "colibri-core"))

    def test_unified_memory_streaming_reads_direct_and_queued(self):
        """A GPU that shares the host's memory, the model streamed from the disk: colibri.c's
        expert reads O_DIRECT, piped, prefetched and on io_uring (GLM-5.3 on a GB10); a
        discrete card or a model in memory keeps the generic knobs."""
        from resource_plan import _auto_tune

        gpu = [{"index": 0, "name": "NVIDIA GB10", "total_bytes": 128 * GB,
                "free_bytes": 120 * GB}]
        want = {"DIRECT": "1", "PIPE": "1", "PILOT_REAL": "1", "URING": "1", "PIPE_WORKERS": "32"}
        tune = _auto_tune("disk", 0.60, gpu, 1, False, engine_group="colibri-core", unified=True)
        self.assertEqual({k: tune[k]["value"] for k in want}, want)
        discrete = _auto_tune("disk", 0.60, gpu, 1, False, engine_group="colibri-core", unified=False)
        self.assertFalse(set(want) & set(discrete))
        resident = _auto_tune("compute", 1.0, gpu, 1, False, engine_group="colibri-core", unified=True)
        self.assertFalse(set(want) & set(resident))
        self.assertEqual(_auto_tune("disk", 0.60, gpu, 1, False, engine_group="glm53", unified=True), {})

    def test_v41_gateway_sizes_cap_from_ram_without_auto_tier(self):
        from openai_server import cap_for_arch

        (self.model / "config.json").write_text(json.dumps({
            "model_type": "deepseek_v41", "num_hidden_layers": 2,
            "n_routed_experts": 128, "hidden_size": 128, "head_dim": 64,
            "window_size": 8, "index_head_dim": 32, "hc_mult": 4,
            "compress_ratios": [0, 2], "kv_source_layers": [1],
        }))
        write_shard(self.model / "model.safetensors", [
            ("embed.weight", GB),
            *[(f"layers.{layer}.ffn.experts.{expert}.w1.weight", 16 * 1024**2)
              for layer in range(2) for expert in range(128)],
        ])
        with mock.patch("resource_plan.memory_available", return_value=16 * GB):
            small = cap_for_arch("deepseek_v41", None, {"RAM_GB": "8"}, self.model)
            large = cap_for_arch("deepseek_v41", None, {"RAM_GB": "12"}, self.model)
            automatic = cap_for_arch("deepseek_v41", None, {}, self.model)
        self.assertGreater(small, 8)
        self.assertGreater(large, small)
        self.assertEqual(large, 128)
        self.assertEqual(automatic, 128)
        self.assertEqual(cap_for_arch("deepseek_v41", 4, {"RAM_GB": "12"}, self.model), 4)

    def test_sibling_plan_advises_no_colibri_knob(self):
        other = tempfile.TemporaryDirectory()
        self.addCleanup(other.cleanup)
        olmoe = Path(other.name)
        (olmoe / "config.json").write_text(json.dumps({
            "model_type": "olmoe", "num_hidden_layers": 2, "hidden_size": 32,
            "num_attention_heads": 4, "num_key_value_heads": 4,
            "num_experts": 2, "num_experts_per_tok": 2,
            "intermediate_size": 16, "vocab_size": 100,
        }))
        write_shard(olmoe / "model.safetensors", [
            ("model.embed_tokens.weight", 100),
            ("model.layers.0.mlp.experts.0.gate_proj.weight", 30),
            ("model.layers.0.mlp.experts.1.gate_proj.weight", 30),
        ])
        glm = build_plan(self.model, context=32, available_memory=32 * GB,
                         available_disk=1, gpus=[], cpu_sockets=1)
        self.assertEqual(set(glm["tune"]), {"DRAFT", "PIN_GB"})
        plan = build_plan(olmoe, context=32, available_memory=32 * GB,
                          available_disk=1, gpus=[], cpu_sockets=1)
        self.assertEqual(plan["bottleneck_class"], glm["bottleneck_class"])
        self.assertEqual(plan["tune"], {})
        self.assertNotIn("auto-tune:", format_plan(plan))
        env = environment_for_plan(plan, {})
        for key in ("DRAFT", "PIPE", "COLI_CUDA_PIPE", "COLI_NUMA", "PIN_GB"):
            self.assertNotIn(key, env)

    def _kimi_model(self):
        other = tempfile.TemporaryDirectory()
        self.addCleanup(other.cleanup)
        model = Path(other.name)
        (model / "config.json").write_text(json.dumps({
            "model_type": "kimi_k3",
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "q_lora_rank": 8,
            "kv_lora_rank": 8,
            "qk_nope_head_dim": 8,
            "qk_rope_head_dim": 4,
            "v_head_dim": 8,
            "num_experts": 2,
            "linear_attn_config": {
                "num_heads": 2,
                "head_dim": 8,
                "kda_layers": [1],
            },
        }))
        write_shard(model / "model.safetensors", [
            ("model.embed_tokens.weight", 100),
            ("model.layers.0.block_sparse_moe.experts.0.w1.weight", 80),
            ("model.layers.0.block_sparse_moe.experts.1.w1.weight", 80),
            ("model.layers.1.block_sparse_moe.experts.0.w1.weight", 80),
            ("model.layers.1.block_sparse_moe.experts.1.w1.weight", 80),
        ])
        return model

    def _qwen_dense_model(self, num_experts=None):
        """Qwen3.8-27B's shape at toy size (#1757): the qwen3_5 architecture with one
        dense MLP per layer and no expert count in the config."""
        other = tempfile.TemporaryDirectory()
        self.addCleanup(other.cleanup)
        model = Path(other.name)
        text = {
            "model_type": "qwen3_5_text", "num_hidden_layers": 4, "hidden_size": 32,
            "intermediate_size": 64, "num_key_value_heads": 1, "head_dim": 8,
            "linear_num_key_heads": 2, "linear_key_head_dim": 8,
            "linear_num_value_heads": 4, "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        }
        if num_experts is not None:
            text["num_experts"] = num_experts
        (model / "config.json").write_text(json.dumps(
            {"model_type": "qwen3_5", "text_config": text}))
        write_shard(model / "model.safetensors", [
            ("model.language_model.embed_tokens.weight", 100),
            ("model.language_model.layers.0.mlp.gate_proj.weight", 80),
            ("model.language_model.layers.0.mlp.up_proj.weight", 80),
            ("model.language_model.layers.0.mlp.down_proj.weight", 80),
        ])
        return model

    def test_dense_qwen_model_keeps_every_weight_resident(self):
        plan = build_plan(self._qwen_dense_model(), context=32, available_memory=32 * GB,
                          available_disk=100 * GB, gpus=[])
        self.assertEqual(plan["model"]["family_id"], "qwen36")
        self.assertEqual(plan["model"]["configured_experts"], 0)
        self.assertEqual(plan["tiers"]["ram"]["cache_slots_per_layer"], 1)
        self.assertIn("dense model", plan["expected_bottleneck"])
        self.assertFalse([w for w in plan["warnings"] if "expert slot" in w])
        self.assertEqual([d["target"] for d in plan["decisions"]], ["RAM"])

    def test_zero_experts_declared_is_still_a_broken_config(self):
        with self.assertRaisesRegex(ValueError, "num_experts|expert count is zero"):
            build_plan(self._qwen_dense_model(num_experts=0), context=32,
                       available_memory=32 * GB, available_disk=100 * GB, gpus=[])

    def _glm53_model(self):
        other = tempfile.TemporaryDirectory()
        self.addCleanup(other.cleanup)
        model = Path(other.name)
        (model / "config.json").write_text(json.dumps({
            "model_type": "glm5_next",
            "text_config": {
                "num_hidden_layers": 2,
                "n_routed_experts": 2,
                "hidden_size": 32,
                "num_attention_heads": 4,
                "q_lora_rank": 8,
                "kv_lora_rank": 8,
                "qk_nope_head_dim": 8,
                "v_head_dim": 8,
                "index_head_dim": 8,
                "hc_mult": 2,
                "layer_types": ["linear", "full"],
                "linear_attn_config": {
                    "num_heads": 2,
                    "head_dim": 8,
                    "short_conv_kernel_size": 2,
                },
            },
        }))
        write_shard(model / "model.safetensors", [
            ("model.language_model.embed_tokens.weight", 100),
            ("model.language_model.layers.1.mlp.experts.0.gate_proj.weight", 80),
            ("model.language_model.layers.1.mlp.experts.1.gate_proj.weight", 80),
        ])
        return model

    def test_kimi_plan_exports_the_expert_cache_knob_the_engine_reads(self):
        """Kimi K3 sizes the expert LRU from K3_EXPERT_GB (default 8 GB).
        RAM_GB is only a ceiling, and main() never takes argv as a cap, so
        --auto-tier that set RAM_GB and COLI_PLAN_CAP left the 8 GB default
        in place on a machine whose plan had hundreds of GB of warm experts."""
        plan = build_plan(self._kimi_model(), context=32, available_memory=32 * GB,
                          available_disk=1, gpus=[], cpu_sockets=1)
        cache = plan["tiers"]["ram"]["expert_cache_bytes"]
        self.assertGreater(cache, 0)
        expected = f"{cache / GB:.3f}"
        self.assertIn("K3_EXPERT_GB", plan["tune"])
        self.assertEqual(plan["tune"]["K3_EXPERT_GB"]["value"], expected)
        self.assertNotIn("GLM53_EXPERT_GB", plan["tune"])
        self.assertIn("K3_EXPERT_GB=", format_plan(plan))
        env = environment_for_plan(plan, {})
        self.assertIn("K3_EXPERT_GB", env)
        self.assertEqual(env["K3_EXPERT_GB"], expected)
        kept = environment_for_plan(plan, {"K3_EXPERT_GB": "3.5"})
        self.assertEqual(kept["K3_EXPERT_GB"], "3.5")

    def test_glm53_dense_ram_uses_loaded_components_and_each_plans_environment(self):
        model = self._glm53_model()
        write_shard(model / "model.safetensors", [
            ("model.language_model.embed_tokens.weight", 2048, "BF16", [16, 64]),
            ("model.language_model.layers.0.self_attn.q_proj.weight", 2048, "BF16", [16, 64]),
            # The eight-column projection falls back to int8 even at GLM53_BITS=4.
            ("model.language_model.layers.0.self_attn.g_b_proj.weight", 512, "F32", [16, 8]),
            ("lm_head.weight", 2048, "F16", [16, 64]),
            ("model.language_model.layers.0.mlp.gate.weight", 256, "BF16", [2, 64]),
            ("model.language_model.layers.0.input_layernorm.weight", 128, "BF16", [64]),
            ("model.visual.blocks.0.attn.qkv.weight", 2048, "BF16", [16, 64]),
            # Absorbed kv_b, unknown components and packed source weights never
            # receive a guessed checkpoint-wide shrink factor.
            ("model.language_model.layers.1.self_attn.kv_b_proj.weight", 1024, "BF16", [64, 8]),
            ("model.language_model.layers.0.unknown_projection.weight", 128, "BF16", [8, 8]),
            ("model.language_model.layers.0.mlp.up_proj.weight", 512, "U8", [16, 32]),
            ("model.language_model.layers.0.mlp.up_proj.weight.qs", 64, "F32", [16, 1]),
        ])
        kwargs = dict(context=32, available_memory=16 * GB, available_disk=16 * GB, gpus=[])
        retained = 4096 + 512 + 256 + 4096 + 2048 + 256 + 512 + 64
        expected = {4: retained + 2 * (512 + 64) + (128 + 64),
                    8: retained + 2 * (1024 + 64) + (128 + 64),
                    32: retained + 2 * 4096 + 512}
        with mock.patch.dict(os.environ, {"GLM53_BITS": "32"}):
            scan = analyze_model(model)
            self.assertEqual(scan["dense_bytes"], expected[4])
            self.assertEqual(scan["embed_bytes"], 4096)
            # The cached scan is reused for all plans. An explicit env wins over
            # os.environ, and none of these calls bakes its format into the cache.
            with mock.patch("resource_plan._tensor_sizes", side_effect=AssertionError("cache miss")):
                for bits in (4, 32, 8, 4):
                    plan = build_plan(model, env={"GLM53_BITS": str(bits)}, **kwargs)
                    self.assertEqual(plan["tiers"]["ram"]["dense_bytes"], expected[bits])
                inherited = build_plan(model, **kwargs)
                self.assertEqual(inherited["tiers"]["ram"]["dense_bytes"], expected[32])
        with mock.patch.dict(os.environ, {"GLM53_BITS": "8"}):
            self.assertEqual(analyze_model(model)["dense_bytes"], scan["dense_bytes"])

    def test_glm53_rejects_a_dense_precision_the_engine_cannot_load(self):
        model = self._glm53_model()
        for bits in ("0", "16", "", "invalid"):
            with self.subTest(bits=bits), self.assertRaisesRegex(ValueError, "GLM53_BITS"):
                build_plan(model, context=32, env={"GLM53_BITS": bits},
                           available_memory=16 * GB, available_disk=16 * GB, gpus=[])

    def test_glm53_plan_exports_the_expert_cache_knob_the_engine_reads(self):
        """glm53.c reads GLM53_EXPERT_GB, not RAM_GB. --auto-tier exported
        RAM_GB (inert) and relied on COLI_PLAN_CAP as argv, which a direct
        engine launch never sees."""
        plan = build_plan(self._glm53_model(), context=32, available_memory=32 * GB,
                          available_disk=1, gpus=[], cpu_sockets=1)
        cache = plan["tiers"]["ram"]["expert_cache_bytes"]
        self.assertGreater(cache, 0)
        expected = f"{cache / GB:.3f}"
        self.assertIn("GLM53_EXPERT_GB", plan["tune"])
        self.assertEqual(plan["tune"]["GLM53_EXPERT_GB"]["value"], expected)
        self.assertNotIn("K3_EXPERT_GB", plan["tune"])
        env = environment_for_plan(plan, {})
        self.assertIn("GLM53_EXPERT_GB", env)
        self.assertEqual(env["GLM53_EXPERT_GB"], expected)
        self.assertNotIn("K3_EXPERT_GB", env)
    def test_auto_ram_keeps_reserve_below_small_finite_headroom(self):
        # T15: detecting a 2 GB cgroup budget and later inflating it to the
        # planner's historical 8 GB floor is still over-admission. Preserve the
        # ordinary 12% reserve and never export more RAM than the finite value.
        with mock.patch("resource_plan.memory_available", return_value=2 * GB):
            plan = build_plan(self.model, available_disk=1, gpus=[])
        ram = plan["tiers"]["ram"]
        self.assertEqual(plan["memory"]["available_bytes"], 2 * GB)
        self.assertEqual(ram["budget_bytes"], int(2 * GB * 0.88))
        self.assertLessEqual(ram["budget_bytes"], ram["available_bytes"])
        self.assertEqual(environment_for_plan(plan)["RAM_GB"], "1.760")

    def test_auto_ram_never_exceeds_finite_headroom_on_unified_memory(self):
        gpu = {"index": 0, "name": "NVIDIA GB10", "total_bytes": 130 * GB,
               "free_bytes": 128 * GB, "unified_memory": True}
        with mock.patch("resource_plan.memory_available", return_value=2 * GB):
            plan = build_plan(self.model, available_disk=1, gpus=[gpu])
        ram = plan["tiers"]["ram"]
        self.assertTrue(plan["memory"]["unified"])
        self.assertEqual(ram["budget_bytes"], int(2 * GB * 0.88))
        self.assertLessEqual(ram["budget_bytes"], ram["available_bytes"])

    def test_auto_ram_rejects_known_zero_headroom(self):
        # current >= limit is authoritative exhaustion, not the old
        # unavailable-probe sentinel. Never turn it into an 8 GB launch --
        # whether the zero was probed or handed in explicitly.
        with mock.patch("resource_plan.memory_available", return_value=0), \
             self.assertRaisesRegex(ValueError, "memory budget is exhausted"):
            build_plan(self.model, available_disk=1, gpus=[])
        with self.assertRaisesRegex(ValueError, "memory budget is exhausted"):
            build_plan(self.model, available_memory=0, available_disk=1, gpus=[])

    def test_auto_ram_retains_legacy_fallback_only_when_probe_is_unknown(self):
        # None is the tri-state's "nothing could measure it": the historical
        # 8 GB fallback and the historical 0 in the report, never a refusal.
        with mock.patch("resource_plan.memory_available", return_value=None):
            plan = build_plan(self.model, available_disk=1, gpus=[])
        self.assertEqual(plan["tiers"]["ram"]["budget_bytes"], 8 * GB)
        self.assertEqual(plan["memory"]["available_bytes"], 0)

    def test_malformed_cgroup_input_is_a_typed_refusal_not_a_fallback(self):
        # A present but malformed controller reaches the caller with its
        # reason; it is a ValueError, so existing handlers still catch it.
        error = CgroupFormatError("malformed cgroup memory limit: /sys/fs/cgroup/memory.max")
        with mock.patch("resource_plan.memory_available", side_effect=error), \
             self.assertRaises(CgroupFormatError) as context:
            build_plan(self.model, available_disk=1, gpus=[])
        self.assertIsInstance(context.exception, ValueError)
        self.assertIn("memory.max", str(context.exception))

    def test_explicit_small_ram_budget_is_not_silently_inflated(self):
        plan = build_plan(self.model, ram_gb=2, available_memory=16 * GB,
                          available_disk=1, gpus=[])
        self.assertEqual(plan["tiers"]["ram"]["budget_bytes"], 2 * GB)

    def test_cpu_socket_count_is_positive(self):
        self.assertGreaterEqual(cpu_socket_count(), 1)

    # #379: read_ssd_probe reads the cached F_NOCACHE measurement colibri.c writes to
    # <model>/.coli_ssd on its first Metal+darwin startup. This is the read-only
    # Python-side half of the probe contract (S4) -- never re-measures, never
    # guesses, so every case here is pure file parsing. Trust mirrors the
    # engine: only a v2 cache recorded on THIS volume (matching st_dev) counts.
    def _write_v2_cache(self, gbs="14.322", dev=None):
        if dev is None:
            dev = os.stat(self.model).st_dev
        # byte-exact: text mode would CRLF-translate on Windows and the strict
        # reader would (correctly) reject the fixture as garbage
        (self.model / ".coli_ssd").write_bytes(f"v2 {gbs} {dev}\n".encode("ascii"))

    def test_ssd_probe_missing_file_returns_none(self):
        self.assertIsNone(read_ssd_probe(self.model))

    def test_ssd_probe_reads_cached_v2_value(self):
        self._write_v2_cache("14.322")
        self.assertEqual(read_ssd_probe(self.model), 14.322)

    def test_ssd_probe_foreign_volume_v2_returns_none(self):
        # A model dir rsync'd to another drive carries the OLD volume's
        # measurement; the engine re-probes it, so doctor/plan must not show it.
        self._write_v2_cache("14.322", dev=os.stat(self.model).st_dev + 1)
        self.assertIsNone(read_ssd_probe(self.model))

    def test_ssd_probe_legacy_bare_number_returns_none(self):
        # Pre-v2 caches were written before cold-range steering existed, so the
        # value may be page-cache contamination; the engine re-probes and
        # upgrades, and until then there is no number worth surfacing.
        (self.model / ".coli_ssd").write_bytes(b"14.322\n")
        self.assertIsNone(read_ssd_probe(self.model))

    def test_ssd_probe_unparsable_file_returns_none(self):
        (self.model / ".coli_ssd").write_bytes(b"not-a-number\n")
        self.assertIsNone(read_ssd_probe(self.model))

    def test_ssd_probe_empty_file_returns_none(self):
        (self.model / ".coli_ssd").write_bytes(b"")
        self.assertIsNone(read_ssd_probe(self.model))

    def test_ssd_probe_grammar_matches_c_reader_vectors(self):
        # THE parity pin (#386 fix round): parse_ssd_cache() must accept exactly
        # the grammar colibri.c's coli_ssd_cache_parse() accepts. Both suites
        # consume the same vector file; edit it and both sides re-judge.
        vectors = Path(__file__).parent / "fixtures" / "ssd_cache_vectors.txt"
        unescape = {"n": b"\n", "r": b"\r", "t": b"\t", "0": b"\x00",
                    "s": b" ", "\\": b"\\"}
        checked = 0
        for raw in vectors.read_text(encoding="utf-8").splitlines():
            if not raw or raw.startswith("#"):
                continue
            fields = raw.split("\t")
            payload = b""
            escaped = fields[-1] if len(fields) > 1 else ""
            i = 0
            while i < len(escaped):
                if escaped[i] == "\\" and i + 1 < len(escaped):
                    self.assertIn(escaped[i + 1], unescape, f"bad escape in: {raw!r}")
                    payload += unescape[escaped[i + 1]]
                    i += 2
                else:
                    payload += escaped[i].encode("utf-8")
                    i += 1
            kind, gbs, dev = parse_ssd_cache(payload)
            if fields[0] == "garbage":
                self.assertEqual((kind, gbs, dev), (None, None, None),
                                 f"garbage accepted: {payload!r} -> {(kind, gbs, dev)}")
            elif fields[0] == "legacy":
                self.assertEqual((kind, gbs, dev), ("legacy", float(fields[1]), None),
                                 f"legacy misread: {payload!r}")
            elif fields[0] == "v2":
                self.assertEqual((kind, gbs, dev), ("v2", float(fields[1]), int(fields[2])),
                                 f"v2 misread: {payload!r}")
            else:
                self.fail(f"unknown vector kind: {fields[0]}")
            checked += 1
        self.assertGreaterEqual(checked, 40, "vector file suspiciously short")

    def test_ssd_probe_state_classifies_every_case(self):
        # #386 r2, F10: doctor/plan wording keys off these states -- a cache
        # that exists but is not trusted must never read "no cached probe yet".
        self.assertEqual(ssd_probe_state(self.model), ("absent", None))
        self._write_v2_cache("14.322")
        self.assertEqual(ssd_probe_state(self.model), ("ok", 14.322))
        self._write_v2_cache("14.322", dev=os.stat(self.model).st_dev + 1)
        self.assertEqual(ssd_probe_state(self.model), ("foreign", None))
        (self.model / ".coli_ssd").write_bytes(b"14.322\n")
        self.assertEqual(ssd_probe_state(self.model), ("legacy", None))
        (self.model / ".coli_ssd").write_bytes(b"inf\n")
        self.assertEqual(ssd_probe_state(self.model), ("garbage", None))

    def test_ssd_probe_surfaces_in_plan_and_format(self):
        self._write_v2_cache("14.3")
        plan = build_plan(self.model, available_memory=16 * GB, available_disk=1)
        self.assertEqual(plan["ssd_probe_gbs"], 14.3)
        self.assertEqual(plan["ssd_probe_state"], "ok")
        self.assertIn("14.3 GB/s", format_plan(plan))

    def test_ssd_probe_pending_states_surface_in_format(self):
        (self.model / ".coli_ssd").write_bytes(b"14.3\n")   # legacy
        plan = build_plan(self.model, available_memory=16 * GB, available_disk=1)
        self.assertIsNone(plan["ssd_probe_gbs"])
        self.assertEqual(plan["ssd_probe_state"], "legacy")
        self.assertIn("legacy cache pending engine upgrade", format_plan(plan))

    def test_ssd_probe_absent_from_plan_and_format_when_not_cached(self):
        plan = build_plan(self.model, available_memory=16 * GB, available_disk=1)
        self.assertIsNone(plan["ssd_probe_gbs"])
        self.assertNotIn("F_NOCACHE", format_plan(plan))

    def test_builds_bounded_three_tier_plan(self):
        gpus = [{"index": 0, "name": "test-gpu", "total_bytes": 12 * GB,
                 "free_bytes": 10 * GB}]
        plan = build_plan(self.model, ram_gb=16, context=32, vram_gb=20,
                          available_memory=32 * GB, available_disk=100 * GB, gpus=gpus,
                          physical_cpus=24, cpu_sockets=2)
        self.assertEqual(plan["version"], 2)
        self.assertEqual(plan["policy"]["name"], "quality")
        self.assertEqual(plan["cpu"]["physical_cores"], 24)
        self.assertEqual(plan["cpu"]["sockets"], 2)
        self.assertTrue(plan["policy"]["preserve_quantization"])
        self.assertFalse(plan["tiers"]["vram"]["requires_host_backing"])
        self.assertEqual(plan["tiers"]["ram"]["budget_bytes"], 16 * GB)
        self.assertLessEqual(plan["tiers"]["vram"]["budget_bytes"], 8 * GB)
        self.assertIn("clamped", plan["warnings"][0])
        self.assertIn("0:test-gpu", format_plan(plan))

    def test_glm_kv_slots_scale_the_planned_state_pool(self):
        one = build_plan(self.model, context=32, kv_slots=1,
                         available_memory=32 * GB, available_disk=1, gpus=[])
        four = build_plan(self.model, context=32, kv_slots=4,
                          available_memory=32 * GB, available_disk=1, gpus=[])
        self.assertEqual(four["tiers"]["ram"]["sequence_state_bytes"],
                         one["tiers"]["ram"]["sequence_state_bytes"])
        delta = (four["tiers"]["ram"]["runtime_bytes"] -
                 one["tiers"]["ram"]["runtime_bytes"])
        per_slot = (one["tiers"]["ram"]["sequence_state_bytes"] +
                    one["tiers"]["ram"]["fixed_state_bytes"])
        self.assertEqual(delta, 3 * per_slot)

    def test_olmoe_plans_instead_of_refusing(self):
        # #1066: OLMoE used to refuse in `coli plan`/`doctor` because its
        # planner_geometry was None (which under-reserved as zero-byte KV). With
        # the adapter it plans, charging an fp32 K and V cache per layer sized at
        # num_attention_heads * head_dim (mirrors olmoe.c:1019-1020), no fixed
        # recurrent state.
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            (model / "config.json").write_text(json.dumps({
                "model_type": "olmoe",
                "num_hidden_layers": 2,
                "hidden_size": 32,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "num_experts": 2,
                "num_experts_per_tok": 2,
                "intermediate_size": 16,
                "vocab_size": 100,
            }))
            write_shard(model / "model.safetensors", [
                ("model.embed_tokens.weight", 100),
                ("model.layers.0.mlp.experts.0.gate_proj.weight", 30),
                ("model.layers.0.mlp.experts.1.gate_proj.weight", 30),
            ])
            plan = build_plan(model, context=32, kv_slots=1,
                              available_memory=32 * GB, available_disk=1, gpus=[])
            ram = plan["tiers"]["ram"]
            # layers=2, ctx=32, heads=4, head_dim=32//4=8, K and V, fp32:
            self.assertEqual(ram["sequence_state_bytes"], 2 * 32 * 4 * 8 * 2 * 4)
            self.assertEqual(ram["fixed_state_bytes"], 0)

    def test_olmoe_plans_the_cache_olmoe_sizes_itself(self):
        # #2785: the plan reserves what olmoe.c reserves (model_init_range): 0.5 GB of
        # activations beside the resident dense, not colibri.c's 1.2 + 2.5 GB and 64
        # experts. The KV of the planned context stays on top: the engine's own cache
        # gives that back as the KV grows (kv_room_fit). OLMoE-1B-7B's geometry, as
        # convert_olmoe_merged.py writes it (int8, one expert per layer, the BF16
        # embedding for the dense) and as `coli import` links a Q8_0 GGUF (two experts
        # per layer, every dense tensor).
        hidden, inter, layers, experts, vocab = 2048, 1024, 16, 64, 50304
        config = json.dumps({
            "model_type": "olmoe", "num_hidden_layers": layers, "hidden_size": hidden,
            "num_attention_heads": 16, "num_key_value_heads": 16, "num_experts": experts,
            "num_experts_per_tok": 8, "intermediate_size": inter, "vocab_size": vocab})
        merged, gguf = self.model / "merged", self.model / "gguf"
        for folder in (merged, gguf):
            folder.mkdir()
            (folder / "config.json").write_text(config)
        tensors = [("model.embed_tokens.weight", vocab * hidden * 2, "BF16", [vocab, hidden])]
        for i in range(layers):
            p = f"model.layers.{i}.mlp.experts.0."
            tensors += [(p + "merged_weight", 3 * inter * hidden, "I8", [3 * inter * hidden]),
                        (p + "qs", (2 * inter + hidden) * 4, "F32", [2 * inter + hidden])]
        write_shard(merged / "model.safetensors", tensors)
        q8, f32 = 8, 0
        tensors = [("token_embd.weight", q8, [hidden, vocab]), ("output.weight", q8, [hidden, vocab]),
                   ("output_norm.weight", f32, [hidden])]
        for i in range(layers):
            tensors += [(f"blk.{i}.{name}.weight", q8, [hidden, hidden])
                        for name in ("attn_q", "attn_k", "attn_v", "attn_output")]
            tensors += [(f"blk.{i}.{name}.weight", f32, [hidden])
                        for name in ("attn_norm", "attn_q_norm", "attn_k_norm", "ffn_norm")]
            tensors += [(f"blk.{i}.ffn_gate_inp.weight", f32, [hidden, experts]),
                        (f"blk.{i}.ffn_gate_exps.weight", q8, [hidden, inter, 2]),
                        (f"blk.{i}.ffn_up_exps.weight", q8, [hidden, inter, 2]),
                        (f"blk.{i}.ffn_down_exps.weight", q8, [inter, hidden, 2])]
        write_gguf(gguf / "olmoe.gguf", tensors, arch="olmoe", blocks=layers)
        (gguf / "gguf.json").write_text(json.dumps({"gguf": "olmoe.gguf"}))
        slot = {merged: hidden * inter * 3 + (inter * 2 + hidden) * 4,   # olmoe.c slot_bytes()
                gguf: 3 * hidden * inter // 32 * 34}                      # Q8_0 blocks
        # what _discover_metal_gpus reports for an M1 Pro: no placement budget
        metal = [{"index": 0, "name": "Apple M1 Pro", "total_bytes": 0, "free_bytes": None,
                  "unified_memory": True, "backend": "metal"}]
        for model, ram_gb, available, planned in ((merged, 0, 8 * GB, 52), (merged, 0, 11 * GB, 64),
                                                  (gguf, 8, 8 * GB, 55), (gguf, 0, 8 * GB, 46)):
            with self.subTest(model=model.name, ram_gb=ram_gb, available=available):
                plan = build_plan(model, ram_gb=ram_gb, context=4096, available_memory=available,
                                  available_disk=1, gpus=metal, physical_cpus=8,
                                  cpu_sockets=1, env={})
                ram = plan["tiers"]["ram"]
                room = ram["budget_bytes"] - ram["dense_bytes"] - GB // 2 - ram["sequence_state_bytes"]
                self.assertEqual(ram["cache_slots_per_layer"],
                                 min(experts, room // (slot[model] * layers)))
                self.assertEqual(ram["cache_slots_per_layer"], planned)

    def test_glm_dsa_state_is_charged_only_when_every_indexer_weight_exists(self):
        config = json.loads((self.model / "config.json").read_text())
        config.update({"index_head_dim": 16,
                       "indexer_types": ["full", "shared"]})
        (self.model / "config.json").write_text(json.dumps(config))
        absent = build_plan(self.model, context=32, available_memory=32 * GB,
                            available_disk=1, gpus=[])
        write_shard(self.model / "indexer.safetensors", [
            ("model.layers.0.self_attn.indexer.wq_b.weight", 4),
        ])
        present = build_plan(self.model, context=32, available_memory=32 * GB,
                             available_disk=1, gpus=[])
        self.assertEqual(
            present["tiers"]["ram"]["sequence_state_bytes"] -
            absent["tiers"]["ram"]["sequence_state_bytes"],
            1 * 32 * 16 * 4)

    def test_unified_memory_uses_one_shared_pool(self):
        gpus = [{"index": 0, "name": "NVIDIA GB10", "total_bytes": 130 * GB,
                 "free_bytes": 128 * GB, "unified_memory": True}]
        plan = build_plan(self.model, ram_gb=100, vram_gb=65,
                          available_memory=121 * GB, available_disk=1,
                          gpus=gpus, physical_cpus=8, cpu_sockets=1)
        ram = plan["tiers"]["ram"]["budget_bytes"]
        vram = plan["tiers"]["vram"]["budget_bytes"]
        self.assertTrue(plan["memory"]["unified"])
        self.assertLessEqual(ram + vram + plan["model"]["dense_bytes"], 121 * GB)
        self.assertTrue(any("share one physical memory" in warning
                            for warning in plan["warnings"]))

    def test_unified_memory_automatic_budgets_leave_the_system_its_share(self):
        # a model larger than the memory, on a GB10: the tier and the RAM budget together leave the system its share
        gpus = [{"index": 0, "name": "NVIDIA GB10", "total_bytes": 130 * GB,
                 "free_bytes": 128 * GB, "unified_memory": True}]
        plan = build_plan(self.model, available_memory=121 * GB, available_disk=1,
                          gpus=gpus, physical_cpus=8, cpu_sockets=1)
        ram = plan["tiers"]["ram"]["budget_bytes"]
        vram = plan["tiers"]["vram"]["budget_bytes"]
        from resource_plan import UNIFIED_SYSTEM_GB, UNIFIED_SYSTEM_FRACTION
        self.assertLessEqual(ram + vram, 121 * GB - max(UNIFIED_SYSTEM_GB * GB, int(121 * GB * UNIFIED_SYSTEM_FRACTION)))

    def test_glm53_mtp_head_bytes(self):
        # GLM-5.3's MTP head on the card (g53u_mtp_setup): the GGUF's blocks past block_count less nextn_predict_layers,
        # and the verify's KDA copies; nothing without a head, with GLM53_MTP=0 or GLM53_MTP_CUDA=0, for another family
        # or a checkpoint that is not a GGUF
        from resource_plan import glm53_mtp_device_bytes
        d = self.model / "g53"
        d.mkdir()
        tensors = [("blk.0.attn_q.weight", 8, [64, 4]), ("blk.1.ffn_up_exps.weight", 8, [64, 4, 2]),
                   ("blk.1.nextn.eh_proj.weight", 8, [64, 8])]
        write_gguf(d / "m.gguf", tensors, arch="glm5-next", blocks=2, nextn=1)
        (d / "gguf.json").write_text(json.dumps({"gguf": "m.gguf"}))
        head = (64 * 4 * 2 + 64 * 8) // 32 * 34
        self.assertEqual(glm53_mtp_device_bytes(d, "glm53", {}), head + (150 << 20))
        self.assertEqual(glm53_mtp_device_bytes(d, "glm53", {"GLM53_MTP": "0"}), 0)
        self.assertEqual(glm53_mtp_device_bytes(d, "glm53", {"GLM53_MTP_CUDA": "0"}), 0)
        self.assertEqual(glm53_mtp_device_bytes(d, "qwen38", {}), 0)
        self.assertEqual(glm53_mtp_device_bytes(self.model, "glm53", {}), 0)
        write_gguf(d / "m.gguf", tensors, arch="glm5-next", blocks=2)
        self.assertEqual(glm53_mtp_device_bytes(d, "glm53", {}), 0)

    def test_unified_memory_counts_a_dflash_drafter(self):
        # a DFlash2 drafter's weights, context cache and rows come out of the shared pool, not the tier's room
        from resource_plan import dflash_device_bytes
        drafter = self.model / "drafter"
        drafter.mkdir()
        (drafter / "config.json").write_text(json.dumps({
            "hidden_size": 256, "num_hidden_layers": 2, "num_key_value_heads": 2, "head_dim": 64,
            "dflash_config": {"target_layer_ids": [1, 2, 3]}}))
        (drafter / "model.safetensors").write_bytes(b"\0" * 1000)
        env = {"COLI_DFLASH": str(drafter)}
        expect = 1000 + 2 * 2 * 128 * 1024 * 4 + 8192 * (3 * 256 + 2 * 256 + 2 * 128 + 64) * 4
        self.assertEqual(dflash_device_bytes(env, 1024), expect)
        self.assertEqual(dflash_device_bytes({}, 1024), 0)
        # a sliding window every layer has: a ring of 8,192 positions past that context
        windowed = self.model / "windowed"
        windowed.mkdir()
        cfg = json.loads((drafter / "config.json").read_text())
        cfg.update({"use_sliding_window": True, "sliding_window": 2048, "layer_types": ["sliding_attention"] * 2})
        (windowed / "config.json").write_text(json.dumps(cfg))
        (windowed / "model.safetensors").write_bytes(b"\0" * 1000)
        wenv, a_row = {"COLI_DFLASH": str(windowed)}, 2 * 2 * 128 * 4
        self.assertEqual(dflash_device_bytes(wenv, 1024), expect)
        self.assertEqual(dflash_device_bytes(wenv, 262144), expect + (8192 - 1024) * a_row)
        self.assertEqual(dflash_device_bytes({**wenv, "COLI_DFLASH_WINDOW": "0"}, 262144), expect + (262144 - 1024) * a_row)
        cfg["layer_types"][1] = "full_attention"
        (windowed / "config.json").write_text(json.dumps(cfg))
        self.assertEqual(dflash_device_bytes(wenv, 262144), expect + (262144 - 1024) * a_row)
        self.assertEqual(dflash_device_bytes({"COLI_DFLASH": str(self.model / "nothing")}, 1024), 0)
        big = self.model / "big"
        big.mkdir()
        (big / "config.json").write_text(json.dumps({
            "model_type": "glm_moe_dsa", "num_hidden_layers": 2, "n_routed_experts": 256, "kv_lora_rank": 4,
            "qk_rope_head_dim": 2, "qk_nope_head_dim": 3, "v_head_dim": 5, "num_attention_heads": 2}))
        mb = 1 << 20
        write_shard(big / "model.safetensors", [("model.embed_tokens.weight", 100),
                                                ("model.layers.0.self_attn.q_a_proj.weight", 200)] +
                    [(f"model.layers.1.mlp.experts.{e}.{k}_proj.weight", 32 * mb) for e in range(256) for k in ("gate", "up")])
        gpus = [{"index": 0, "name": "NVIDIA GB10", "total_bytes": 130 * GB, "free_bytes": 128 * GB, "unified_memory": True}]
        bare = build_plan(big, context=1024, available_memory=20 * GB, available_disk=1, gpus=gpus,
                          physical_cpus=8, cpu_sockets=1, env={})
        drafted = build_plan(big, context=1024, available_memory=20 * GB, available_disk=1, gpus=gpus,
                             physical_cpus=8, cpu_sockets=1, env=env)
        self.assertEqual(bare["tiers"]["vram"]["budget_bytes"] - drafted["tiers"]["vram"]["budget_bytes"], expect)
        # the prefix store's budget too: COLI_PREFIX_STORE_MB, 4 GiB unset, none with the store off
        from resource_plan import prefix_store_bytes
        self.assertEqual(prefix_store_bytes({}), 4096 << 20)
        self.assertEqual(prefix_store_bytes({"COLI_PREFIX_STORE_MB": "512"}), 512 << 20)
        self.assertEqual(prefix_store_bytes({"COLI_PREFIX_STORE": "0"}), 0)
        off = build_plan(big, context=1024, available_memory=20 * GB, available_disk=1, gpus=gpus,
                         physical_cpus=8, cpu_sockets=1, env={"COLI_PREFIX_STORE": "0"})
        self.assertEqual(off["tiers"]["vram"]["budget_bytes"] - bare["tiers"]["vram"]["budget_bytes"], 4096 << 20)
        own = [dict(gpus[0], unified_memory=False, free_bytes=8 * GB)]   # a card of its own: the engine reserves it there
        self.assertEqual(build_plan(big, context=1024, available_memory=20 * GB, available_disk=1, gpus=own, physical_cpus=8,
                                    cpu_sockets=1, env=env)["tiers"]["vram"]["budget_bytes"],
                         build_plan(big, context=1024, available_memory=20 * GB, available_disk=1, gpus=own, physical_cpus=8,
                                    cpu_sockets=1, env={})["tiers"]["vram"]["budget_bytes"])

    def test_unified_memory_keeps_a_ram_cache_for_a_model_larger_than_the_pool(self):
        # the tier would take all the pool: the RAM tier keeps its slots (a plan with none is one the engine refuses)
        from resource_plan import UNIFIED_RAM_SLOTS
        big = self.model / "big"
        big.mkdir()
        (big / "config.json").write_text(json.dumps({
            "model_type": "glm_moe_dsa", "num_hidden_layers": 2, "n_routed_experts": 256, "kv_lora_rank": 4,
            "qk_rope_head_dim": 2, "qk_nope_head_dim": 3, "v_head_dim": 5, "num_attention_heads": 2}))
        mb = 1 << 20   # 256 experts of 64 MB: 16 GB of experts, more than the pool below (sparse files)
        write_shard(big / "model.safetensors", [("model.embed_tokens.weight", 100),
                                                ("model.layers.0.self_attn.q_a_proj.weight", 200)] +
                    [(f"model.layers.1.mlp.experts.{e}.{k}_proj.weight", 32 * mb) for e in range(256) for k in ("gate", "up")])
        gpus = [{"index": 0, "name": "NVIDIA GB10", "total_bytes": 130 * GB,
                 "free_bytes": 128 * GB, "unified_memory": True}]
        plan = build_plan(big, available_memory=20 * GB, available_disk=1,
                          gpus=gpus, physical_cpus=8, cpu_sockets=1)
        ram = plan["tiers"]["ram"]
        self.assertGreater(plan["model"]["expert_bytes"], plan["tiers"]["vram"]["budget_bytes"])
        self.assertGreaterEqual(ram["cache_slots_per_layer"], 32)
        self.assertEqual(UNIFIED_RAM_SLOTS, 32)
        self.assertFalse([w for w in plan["warnings"] if "cannot hold one expert slot" in w])
        self.assertLessEqual(ram["budget_bytes"] + plan["tiers"]["vram"]["budget_bytes"], 20 * GB - 4 * GB)
        self.assertEqual(plan["tiers"]["vram"]["card_extra_bytes"], 0)   # not every expert on the card: nothing beside

    def test_nvidia_compute_capability_is_read_when_the_driver_has_it(self):
        from resource_plan import _discover_nvidia_gpus
        ok = subprocess.CompletedProcess(args=[], returncode=0, stdout="0, Quadro P2000, 5120, 5000, 6.1\n", stderr="")
        with mock.patch("resource_plan.subprocess.run", return_value=ok) as run:
            devices = _discover_nvidia_gpus()
        self.assertEqual(devices[0]["compute_cap"], (6, 1))
        self.assertIn("compute_cap", run.call_args_list[0][0][0][1])
        # a driver that predates the field refuses the query: asked again without it
        old = subprocess.CompletedProcess(args=[], returncode=0, stdout="0, Quadro P2000, 5120, 5000\n", stderr="")
        with mock.patch("resource_plan.subprocess.run",
                        side_effect=[subprocess.CalledProcessError(2, "nvidia-smi"), old]) as run:
            devices = _discover_nvidia_gpus()
        self.assertEqual(run.call_count, 2)
        self.assertEqual(devices[0]["free_bytes"], 5000 * 1024 * 1024)
        self.assertNotIn("compute_cap", devices[0])

    B60_LIST = json.dumps({"devices": [
        {"index": i, "name": "Intel(R) Arc(TM) Pro B60 Graphics", "pci_address": addr,
         "pci_device_id": "0xe211", "profile": "bmg-sg16", "arch": "bmg", "gen": "xe2",
         "integrated": False, "total_bytes": 25669140480, "free_bytes": free,
         "platform": "Level-Zero", "driver": "1.17"}
        for i, (addr, free) in enumerate((("0000:42:00.0", 24341508096), ("0000:46:00.0", 1 << 30),
                                          ("0000:96:00.0", None), ("0000:9a:00.0", 99 << 40)))]})

    def intel(self, stdout=None, tool=Path("/opt/colibri/c/coli-sycl-list"), error=None):
        from resource_plan import _discover_intel_gpus
        ran = subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout or "", stderr="")
        with mock.patch.object(sys, "platform", "linux"), \
             mock.patch("resource_plan._sycl_list_executable", return_value=tool), \
             mock.patch("resource_plan.subprocess.run", return_value=ran, side_effect=error) as run:
            return _discover_intel_gpus(), run

    def test_intel_gpus_are_the_sycl_backends_list(self):
        """`coli plan` on four Arc Pro B60 cards with a SYCL engine said "no supported GPU
        detected": nothing listed an Intel card. The SYCL build's lister does, in the
        engine's order, and its bytes are the budget."""
        devices, run = self.intel(self.B60_LIST)
        self.assertEqual(run.call_args[0][0], ["/opt/colibri/c/coli-sycl-list", "--json"])
        self.assertEqual([d["index"] for d in devices], [0, 1, 2, 3])
        self.assertEqual(devices[0], {"index": 0, "name": "Intel(R) Arc(TM) Pro B60 Graphics",
                                      "total_bytes": 25669140480, "free_bytes": 24341508096,
                                      "unified_memory": False, "backend": "sycl",
                                      "pci_address": "0000:42:00.0", "pci_device_id": "0xe211",
                                      "arch": "bmg"})
        self.assertEqual(devices[1]["free_bytes"], 1 << 30)
        # no free-memory query: found, and not a budget
        self.assertIsNone(devices[2]["free_bytes"])
        from resource_plan import plans_placement
        self.assertEqual([plans_placement(d) for d in devices], [True, True, False, True])
        # a free figure above the total is not believed past the total
        self.assertEqual(devices[3]["free_bytes"], 25669140480)

    def test_intel_integrated_part_is_unified(self):
        listed = json.dumps({"devices": [{"index": 0, "name": "Intel(R) Arc(TM) Graphics", "integrated": True,
                                          "total_bytes": 57 << 30, "free_bytes": 50 << 30}]})
        devices, _ = self.intel(listed)
        self.assertTrue(devices[0]["unified_memory"])
        self.assertEqual(devices[0]["free_bytes"], 50 << 30)

    def test_intel_discovery_invents_nothing(self):
        from resource_plan import _discover_intel_gpus
        self.assertEqual(self.intel(self.B60_LIST, tool=None)[0], [])      # not a SYCL build
        self.assertEqual(self.intel('{"devices": []}')[0], [])             # no GPU the runtime sees
        for bad in ("", "0 GPU devices", "[]", '{"devices": 4}', '{"devices": [7, "x", {}]}',
                    '{"devices": [{"index": true, "name": "x", "total_bytes": 1}]}',
                    '{"devices": [{"index": 0, "name": "", "total_bytes": 1}]}',
                    '{"devices": [{"index": 0, "name": "x", "total_bytes": 0}]}',
                    '{"devices": [{"index": 0, "name": "x", "total_bytes": "24 GB"}]}'):
            with self.subTest(output=bad):
                self.assertEqual(self.intel(bad)[0], [])
        # a lister that cannot run says so (the plan prints it): the loader's own line for
        # a failed exit, the exception otherwise; a lister that ran clears it
        from resource_plan import sycl_list_failure
        for error, said in ((OSError("no libsycl"), "no libsycl"),
                            (subprocess.TimeoutExpired("coli-sycl-list", 30), "timed out"),
                            (subprocess.CalledProcessError(127, "coli-sycl-list",
                                                           stderr="./coli-sycl-list: error while loading shared "
                                                                  "libraries: libsycl.so.9: cannot open shared object file\n"),
                             "libsycl.so.9")):
            with self.subTest(error=error):
                self.assertEqual(self.intel(self.B60_LIST, error=error)[0], [])
                self.assertIn(said, sycl_list_failure())
                self.assertIn("coli-sycl-list", sycl_list_failure())
        self.assertEqual(len(self.intel(self.B60_LIST)[0]), 4)
        self.assertIsNone(sycl_list_failure())
        with mock.patch.object(sys, "platform", "win32"), \
             mock.patch("resource_plan._sycl_list_executable") as tool:
            self.assertEqual(_discover_intel_gpus(), [])
            tool.assert_not_called()

    def test_intel_comes_after_nvidia_and_amd(self):
        nvidia = [{"index": 0, "name": "RTX", "total_bytes": 1, "free_bytes": 1, "unified_memory": False}]
        with mock.patch.object(sys, "platform", "linux"), \
             mock.patch("resource_plan._discover_nvidia_gpus", return_value=nvidia), \
             mock.patch("resource_plan._discover_amd_gpus") as amd, \
             mock.patch("resource_plan._discover_intel_gpus") as intel:
            self.assertEqual(discover_gpus(), nvidia)
            amd.assert_not_called()
            intel.assert_not_called()
        with mock.patch.object(sys, "platform", "linux"), \
             mock.patch("resource_plan._discover_nvidia_gpus", return_value=[]), \
             mock.patch("resource_plan._discover_amd_gpus", return_value=[]), \
             mock.patch("resource_plan._discover_intel_gpus", return_value=["b60"]):
            self.assertEqual(discover_gpus(), ["b60"])

    def test_nvidia_unified_device_is_marked_from_name(self):
        output = "0, NVIDIA GB10, 130000, 120000\n"
        with mock.patch("resource_plan.subprocess.run",
                        return_value=subprocess.CompletedProcess(
                            args=[], returncode=0, stdout=output, stderr="")):
            from resource_plan import _discover_nvidia_gpus
            devices = _discover_nvidia_gpus()
        self.assertTrue(devices[0]["unified_memory"])

    def _discover_two(self, visible):
        from resource_plan import _discover_nvidia_gpus
        two = (
            "0, NVIDIA GeForce RTX 3070, 8192, 7000, 8.6, GPU-aaaa-1111\n"
            "1, NVIDIA GeForce RTX 4090, 24576, 22000, 8.9, GPU-bbbb-2222\n"
        )
        ok = subprocess.CompletedProcess(args=[], returncode=0, stdout=two, stderr="")
        env = dict(os.environ)
        if visible is None:
            env.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            env["CUDA_VISIBLE_DEVICES"] = visible
        with mock.patch("resource_plan.subprocess.run", return_value=ok), \
             mock.patch.dict(os.environ, env, clear=True):
            return _discover_nvidia_gpus()

    def test_cuda_visible_devices_renumbers_and_budgets_only_visible_card(self):
        devices = self._discover_two("1")
        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0]["index"], 0)
        self.assertEqual(devices[0]["physical_index"], 1)
        self.assertIn("4090", devices[0]["name"])
        plan = build_plan(self.model, ram_gb=16, available_memory=32 * GB,
                          available_disk=100 * GB, gpus=devices,
                          physical_cpus=8, cpu_sockets=1)
        env = environment_for_plan(plan)
        self.assertEqual(env.get("COLI_GPU"), "0")
        self.assertNotIn("COLI_GPUS", env)
        self.assertEqual(plan["tiers"]["vram"]["devices"][0]["index"], 0)

    def test_cuda_visible_devices_reorders_uuids_and_empty_spec(self):
        reordered = self._discover_two("1,0")
        self.assertEqual([d["index"] for d in reordered], [0, 1])
        self.assertEqual([d["physical_index"] for d in reordered], [1, 0])

        by_uuid = self._discover_two("GPU-bbbb")
        self.assertEqual(len(by_uuid), 1)
        self.assertEqual(by_uuid[0]["physical_index"], 1)
        self.assertEqual(by_uuid[0]["index"], 0)

        for hidden in ("", "-1", "NoDevFiles"):
            with self.subTest(hidden=hidden):
                self.assertEqual(self._discover_two(hidden), [])

    # --- identity-only devices -------------------------------------------
    # A device can be discovered without its free memory being qualified as a
    # Colibri placement budget. That is the state of a Windows AMD device found
    # through hipInfo: the runtime may well report a free figure, but on an
    # integrated part it describes the same physical pages the host RAM tier is
    # already counting. Until a later slice qualifies that relationship, such a
    # device carries free_bytes=None -- "unknown for planning", which is NOT the
    # same claim as free_bytes=0 ("measured, and none is free").

    def _identity_only_gpu(self):
        return {"index": 0, "name": "AMD Radeon(TM) 8060S Graphics",
                "total_bytes": 78 * GB, "free_bytes": None,
                "unified_memory": True}

    def test_identity_only_gpu_is_planned_without_a_free_memory_value(self):
        plan = build_plan(self.model, ram_gb=16, available_memory=32 * GB,
                          available_disk=1, gpus=[self._identity_only_gpu()],
                          physical_cpus=8, cpu_sockets=1)
        # It is still reported: the hardware exists and the user should see it.
        names = [gpu["name"] for gpu in plan["tiers"]["vram"]["devices"]]
        self.assertIn("AMD Radeon(TM) 8060S Graphics", names)
        text = format_plan(plan)
        self.assertIn("8060S", text)
        # ...and the reader is told why it earns no tier, rather than being
        # left to read "0.0 GB hot tier" as "the card is full".
        self.assertIn("identity only", text)
        self.assertTrue(any("not qualified as a placement budget" in warning
                            for warning in plan["warnings"]))

    def test_plan_wording_is_backend_neutral_without_a_gpu(self):
        plan = build_plan(self.model, ram_gb=16, available_memory=32 * GB,
                          available_disk=1, gpus=[], physical_cpus=8,
                          cpu_sockets=1)
        text = format_plan(plan)
        self.assertIn("no supported GPU detected", text)
        self.assertNotIn("NVIDIA", text)
        # But it buys no tier.
        self.assertEqual(plan["tiers"]["vram"]["budget_bytes"], 0)
        self.assertEqual(plan["tiers"]["vram"]["expert_capacity"], 0)

    def test_identity_only_gpu_decides_nothing_a_cpu_only_host_would_not(self):
        gpu_plan = build_plan(self.model, ram_gb=16, available_memory=32 * GB,
                              available_disk=1, gpus=[self._identity_only_gpu()],
                              physical_cpus=8, cpu_sockets=1)
        cpu_plan = build_plan(self.model, ram_gb=16, available_memory=32 * GB,
                              available_disk=1, gpus=[], physical_cpus=8,
                              cpu_sockets=1)
        # Presence alone must not reclassify the bottleneck or move DRAFT.
        self.assertEqual(gpu_plan["bottleneck_class"], cpu_plan["bottleneck_class"])
        self.assertNotEqual(gpu_plan["bottleneck_class"], "mixed")
        self.assertEqual(gpu_plan["tune"].get("DRAFT"), cpu_plan["tune"].get("DRAFT"))
        # Nor may it switch on the resident pipeline.
        self.assertNotIn("COLI_CUDA_PIPE", gpu_plan["tune"])
        # The strongest statement of the contract: for the same inputs, the
        # recommended environment is byte-identical to the CPU-only host's.
        # PIN_GB=all may legitimately appear in BOTH -- that is the no-GPU
        # residency advice (_auto_tune, `not has_gpu`), not a VRAM-derived
        # budget -- so equality is the assertion, not absence.
        env = environment_for_plan(gpu_plan, {"PIN": "stats.txt"})
        cpu_env = environment_for_plan(cpu_plan, {"PIN": "stats.txt"})
        self.assertEqual(env, cpu_env)
        self.assertNotIn("COLI_CUDA_PIPE", env)
        self.assertNotIn("COLI_CUDA", env)
        self.assertNotIn("COLI_GPU", env)
        self.assertNotIn("CUDA_EXPERT_GB", env)
        self.assertNotEqual(env.get("PIN_GB"), f"{gpu_plan['tiers']['vram']['budget_bytes'] / GB:.3f}")

    def test_identity_only_gpu_does_not_claim_vram_is_in_use(self):
        # The "already in use" warning divides free by total. With no qualified
        # free value there is nothing to divide, and telling the user to stop a
        # running engine would be a fabricated diagnosis.
        plan = build_plan(self.model, ram_gb=16, available_memory=32 * GB,
                          available_disk=1, gpus=[self._identity_only_gpu()],
                          physical_cpus=8, cpu_sockets=1)
        self.assertFalse(any("already in use" in warning
                             for warning in plan["warnings"]))

    def test_measured_zero_free_memory_still_plans_as_before(self):
        # free_bytes=0 is a MEASUREMENT, not the unqualified state, and keeps
        # every behaviour it had: the tier is empty because the card is full,
        # the pipeline knob is still offered, and the in-use warning still fires.
        gpus = [{"index": 0, "name": "full-gpu", "total_bytes": 12 * GB,
                 "free_bytes": 0}]
        plan = build_plan(self.model, ram_gb=16, available_memory=32 * GB,
                          available_disk=1, gpus=gpus, physical_cpus=8,
                          cpu_sockets=1)
        self.assertEqual(plan["tiers"]["vram"]["budget_bytes"], 0)
        self.assertEqual(plan["tune"]["COLI_CUDA_PIPE"]["value"], "1")
        self.assertTrue(any("already in use" in warning
                            for warning in plan["warnings"]))

    def test_mixed_fleet_plans_only_the_qualified_device(self):
        gpus = [self._identity_only_gpu(),
                {"index": 1, "name": "discrete", "total_bytes": 12 * GB,
                 "free_bytes": 10 * GB}]
        plan = build_plan(self.model, ram_gb=16, available_memory=32 * GB,
                          available_disk=1, gpus=gpus, physical_cpus=8,
                          cpu_sockets=1)
        env = environment_for_plan(plan)
        # The qualified card earns a tier; the unqualified one must not be
        # named to the engine as a placement target.
        self.assertGreater(plan["tiers"]["vram"]["budget_bytes"], 0)
        self.assertEqual(env.get("COLI_GPU"), "1")
        self.assertNotIn("COLI_GPUS", env)

    # --- Windows AMD discovery through hipInfo ----------------------------
    # Captured from hipInfo.exe shipped with the Windows HIP SDK (TheRock and
    # ROCm 7.1 both emit this layout). Trimmed to the fields the parser reads
    # plus a few it must ignore; the "89.39 GB" spellings are verbatim, and
    # hipInfo divides by 1024 (it prints a 65536-byte shared block as 64.00 KB).
    HIPINFO_INTEGRATED = """\
--------------------------------------------------------------------------------
device#                           0
Name:                             AMD Radeon(TM) 8060S Graphics
pciBusID:                         196
totalGlobalMem:                   89.39 GB
sharedMemPerBlock:                64.00 KB
isIntegrated:                     1
gcnArchName:                      gfx1151
peers:
non-peers:                        device#0

memInfo.total:                    89.39 GB
memInfo.free:                     89.24 GB (100%)
"""

    HIPINFO_DISCRETE = """\
--------------------------------------------------------------------------------
device#                           0
Name:                             AMD Radeon RX 7900 XTX
totalGlobalMem:                   24.00 GB
isIntegrated:                     0
gcnArchName:                      gfx1100

memInfo.total:                    24.00 GB
memInfo.free:                     23.50 GB (97%)
"""

    def _run_hipinfo(self, stdout, returncode=0):
        """Discover with hipInfo located and returning `stdout`."""
        from resource_plan import _discover_amd_gpus
        completed = subprocess.CompletedProcess(args=[], returncode=returncode,
                                                stdout=stdout, stderr="")
        with mock.patch.object(sys, "platform", "win32"), \
             mock.patch("resource_plan._hipinfo_executable",
                        return_value=Path("C:/sdk/bin/hipInfo.exe")), \
             mock.patch("resource_plan.subprocess.run", return_value=completed):
            return _discover_amd_gpus()

    def test_windows_integrated_amd_device_is_identity_only(self):
        devices = self._run_hipinfo(self.HIPINFO_INTEGRATED)
        self.assertEqual(len(devices), 1)
        gpu = devices[0]
        self.assertEqual(gpu["index"], 0)
        self.assertEqual(gpu["name"], "AMD Radeon(TM) 8060S Graphics")
        self.assertEqual(gpu["arch"], "gfx1151")
        self.assertTrue(gpu["unified_memory"])
        self.assertEqual(gpu["total_bytes"], int(89.39 * 1024 ** 3))
        # The whole point of the slice: hipInfo DID report free memory, and it
        # deliberately did not become a planning budget.
        self.assertIsNone(gpu["free_bytes"])

    def test_windows_positive_hipinfo_free_memory_never_becomes_a_budget(self):
        # Belt and braces on the regression that matters most: the fixture says
        # 89.24 GB free (100%), so any leak of that number into planning would
        # show up as a non-zero VRAM tier here.
        self.assertIn("memInfo.free", self.HIPINFO_INTEGRATED)
        devices = self._run_hipinfo(self.HIPINFO_INTEGRATED)
        plan = build_plan(self.model, ram_gb=16, available_memory=32 * GB,
                          available_disk=1, gpus=devices, physical_cpus=8,
                          cpu_sockets=1)
        self.assertEqual(plan["tiers"]["vram"]["budget_bytes"], 0)
        self.assertNotIn("COLI_CUDA_PIPE", plan["tune"])
        self.assertNotIn("CUDA_EXPERT_GB", environment_for_plan(plan))

    def test_windows_discrete_amd_device_is_not_marked_unified(self):
        devices = self._run_hipinfo(self.HIPINFO_DISCRETE)
        self.assertEqual(len(devices), 1)
        self.assertFalse(devices[0]["unified_memory"])
        self.assertEqual(devices[0]["arch"], "gfx1100")
        # Windows AMD free memory is unqualified for every part in this slice,
        # discrete included: we have no discrete Windows AMD host to qualify it
        # against, and guessing is what this slice exists to avoid.
        self.assertIsNone(devices[0]["free_bytes"])

    HIPINFO_SECOND_DEVICE = """\
--------------------------------------------------------------------------------
device#                           1
Name:                             AMD Radeon RX 7900 XTX
totalGlobalMem:                   24.00 GB
isIntegrated:                     0
gcnArchName:                      gfx1100

memInfo.total:                    24.00 GB
memInfo.free:                     23.50 GB (97%)
"""

    def test_windows_parses_every_complete_device_block(self):
        devices = self._run_hipinfo(self.HIPINFO_INTEGRATED
                                    + self.HIPINFO_SECOND_DEVICE)
        self.assertEqual([gpu["index"] for gpu in devices], [0, 1])
        self.assertEqual([gpu["unified_memory"] for gpu in devices], [True, False])
        self.assertEqual([gpu["free_bytes"] for gpu in devices], [None, None])

    def test_windows_without_hipinfo_reports_no_device(self):
        from resource_plan import _discover_amd_gpus
        with mock.patch.object(sys, "platform", "win32"), \
             mock.patch("resource_plan._hipinfo_executable", return_value=None):
            self.assertEqual(_discover_amd_gpus(), [])

    def test_windows_hipinfo_failure_invents_nothing(self):
        from resource_plan import _discover_amd_gpus
        with mock.patch.object(sys, "platform", "win32"), \
             mock.patch("resource_plan._hipinfo_executable",
                        return_value=Path("C:/sdk/bin/hipInfo.exe")), \
             mock.patch("resource_plan.subprocess.run",
                        side_effect=subprocess.CalledProcessError(1, "hipInfo")):
            self.assertEqual(_discover_amd_gpus(), [])

    def test_windows_incomplete_device_block_is_not_half_trusted(self):
        # A block that names a device but reports no memory must produce no
        # record at all rather than one with fabricated zeros.
        partial = ("--------------------------------------------------------\n"
                   "device#                           0\n"
                   "Name:                             AMD Radeon(TM) 8060S Graphics\n"
                   "isIntegrated:                     1\n")
        self.assertEqual(self._run_hipinfo(partial), [])
        headless = ("--------------------------------------------------------\n"
                    "device#                           0\n"
                    "totalGlobalMem:                   89.39 GB\n"
                    "memInfo.total:                    89.39 GB\n")
        self.assertEqual(self._run_hipinfo(headless), [])

    def test_hipinfo_lookup_prefers_the_colibri_runtime_over_a_stale_install(self):
        # This machine has had two Windows HIP installs at once. The engine
        # binds the runtime COLI_HIP_RUNTIME_DIR names, and hipInfo sits beside
        # amdhip64_7.dll in that same directory, so its answer describes the
        # runtime that will actually be used. An ambient HIP_PATH pointing at a
        # different SDK must not win.
        from resource_plan import _hipinfo_executable
        with tempfile.TemporaryDirectory() as root:
            chosen = Path(root) / "therock" / "bin"
            stale = Path(root) / "sdk" / "bin"
            for directory in (chosen, stale):
                directory.mkdir(parents=True)
                (directory / "hipInfo.exe").write_bytes(b"")
            env = {"COLI_HIP_RUNTIME_DIR": str(chosen),
                   "HIP_PATH": str(stale.parent)}
            with mock.patch.object(sys, "platform", "win32"), \
                 mock.patch.dict(os.environ, env, clear=False):
                self.assertEqual(_hipinfo_executable(), chosen / "hipInfo.exe")
            # With no Colibri-specific runtime selected, the SDK root is used.
            with mock.patch.object(sys, "platform", "win32"), \
                 mock.patch.dict(os.environ, {"HIP_PATH": str(stale.parent)}, clear=True):
                self.assertEqual(_hipinfo_executable(), stale / "hipInfo.exe")

    def test_linux_amd_discovery_still_uses_rocm_smi(self):
        from resource_plan import _discover_amd_gpus
        output = ("device,Card Series,VRAM Total Memory (B),VRAM Total Used Memory (B)\n"
                  "card0,Instinct MI300X,68719476736,8589934592\n")
        completed = subprocess.CompletedProcess(args=[], returncode=0,
                                                stdout=output, stderr="")
        with mock.patch.object(sys, "platform", "linux"), \
             mock.patch("resource_plan.subprocess.run",
                        return_value=completed) as run:
            devices = _discover_amd_gpus()
        self.assertEqual(run.call_args[0][0][0], "rocm-smi")
        self.assertEqual(devices[0]["total_bytes"], 68719476736)
        self.assertEqual(devices[0]["free_bytes"], 68719476736 - 8589934592)
        self.assertFalse(devices[0]["unified_memory"])

    def test_auto_tier_thread_count_uses_physical_cores(self):
        # End-to-end for #325: build_plan + environment_for_plan must export the
        # physical (not logical SMT) core count as OMP_NUM_THREADS. The original
        # suite passed physical_cpus=24 explicitly, so it never exercised the
        # real physical_cpu_count() probe whose single-core failure pinned decode.
        def lscpu(stdout):
            return subprocess.CompletedProcess(args=[], returncode=0,
                                               stdout=stdout, stderr="")
        # 1 socket, 12 cores, 2 SMT siblings -> 24 threads, 12 physical cores.

        # The parser must return 12 physical cores under BOTH lscpu layouts:
        #  - 2-col: `lscpu -p=core,socket` emits exactly [core,socket] (this is
        #           what the probe actually requests; the previous fields[1]/[2]
        #           indexing skipped every line here and fell through to the
        #           logical count -> the regression JustVugg caught).
        #  - 3-col: bare `lscpu -p` prepends a CPU column -> [cpu,core,socket].
        # Taking the last two fields is correct in both cases.
        layouts = {
            "2-col (-p=core,socket)": (
                "# core,socket\n" +
                "\n".join(f"{core},0" for core in range(12) for _ in range(2))),
            "3-col (bare -p, CPU prefix)": (
                "# CPU,Core,Socket\n" +
                "\n".join(f"{cpu},{core},0" for core in range(12) for cpu in range(2))),
        }
        for label, blob in layouts.items():
            with mock.patch("resource_plan.subprocess.run",
                            return_value=lscpu(blob)), \
                 mock.patch("resource_plan.performance_core_count", return_value=None), \
                 mock.patch("resource_plan.cgroup_cpu_quota", return_value=None), \
                 mock.patch("resource_plan.allowed_cpu_count", return_value=None), \
                 mock.patch.object(sys, "platform", "linux"):
                plan = build_plan(self.model, available_memory=16 * GB,
                                  available_disk=1, gpus=[])
                env = environment_for_plan(plan)
            self.assertEqual(plan["cpu"]["physical_cores"], 12, label)
            self.assertEqual(env["OMP_NUM_THREADS"], "12", label)
        # a hybrid CPU: the team is its performance cores, the physical count stays
        with mock.patch("resource_plan.subprocess.run", return_value=lscpu(layouts["2-col (-p=core,socket)"])), \
             mock.patch("resource_plan.performance_core_count", return_value=4), \
             mock.patch("resource_plan.cgroup_cpu_quota", return_value=None), \
             mock.patch("resource_plan.allowed_cpu_count", return_value=None), \
             mock.patch.object(sys, "platform", "linux"):
            plan = build_plan(self.model, available_memory=16 * GB, available_disk=1, gpus=[])
            env = environment_for_plan(plan)
        self.assertEqual((plan["cpu"]["physical_cores"], plan["cpu"]["team_threads"]), (12, 4))
        self.assertEqual(plan["cpu"]["thread_policy"], "performance-cores")
        self.assertEqual(env["OMP_NUM_THREADS"], "4")

    def test_auto_tier_thread_count_stays_within_a_cpu_quota_and_the_affinity_mask(self):
        # #2914: the launcher's default team sees a container's CPU quota and its
        # cpuset (team_cpu_count). The plan's team is that default too: 48 cores
        # under a cpu.max of 7.65 CPUs plan 7 threads, and the count of cores stays
        # the hardware's.
        def planned(quota, allowed, **named):
            with mock.patch("resource_plan.physical_cpu_count", return_value=48), \
                 mock.patch("resource_plan.performance_core_count", return_value=None), \
                 mock.patch("resource_plan.cgroup_cpu_quota", return_value=quota), \
                 mock.patch("resource_plan.allowed_cpu_count", return_value=allowed):
                plan = build_plan(self.model, available_memory=16 * GB, available_disk=1,
                                  gpus=[], cpu_sockets=1, **named)
                return plan["cpu"], environment_for_plan(plan)["OMP_NUM_THREADS"], team_cpu_count()
        cpu, threads, launcher_default = planned(7.65, None)
        self.assertEqual((cpu["physical_cores"], cpu["team_threads"], cpu.get("limit_threads")), (48, 7, 7))
        self.assertEqual((threads, launcher_default), ("7", 7))
        cpu, threads, launcher_default = planned(None, 8)
        self.assertEqual((cpu["team_threads"], cpu.get("limit_threads")), (8, 8))
        self.assertEqual((threads, launcher_default), ("8", 8))
        # no limit, or one looser than the cores: the block is the one it was, so the
        # fingerprint of a tuning profile saved on such a machine does not move
        unlimited = {"physical_cores": 48, "sockets": 1, "team_threads": 48,
                     "thread_policy": "physical-cores"}
        for quota, allowed in ((None, None), (64.0, None), (None, 96)):
            self.assertEqual(planned(quota, allowed)[0], unlimited, (quota, allowed))
        # a caller that names the cores is not probed, as for the performance cores
        self.assertEqual(planned(7.65, 8, physical_cpus=48)[0], unlimited)

    def test_plan_does_not_set_omp_affinity_vars(self):
        # The real #325 regression: --auto-tier set OMP_PROC_BIND=spread +
        # OMP_PLACES=cores, which ran before the engine's overwrite=0 setenv and
        # so won, collapsing the OpenMP team to one CPU on the reporter's 64-core
        # Linux box even though OMP_NUM_THREADS was correct. The plan must leave
        # affinity to the engine's own hot-thread tuning (which prefers 'close').
        plan = build_plan(self.model, available_memory=16 * GB,
                          available_disk=1, gpus=[], physical_cpus=64)
        env = environment_for_plan(plan)
        self.assertEqual(env["OMP_NUM_THREADS"], "64")
        self.assertNotIn("OMP_PROC_BIND", env)
        self.assertNotIn("OMP_PLACES", env)

    def test_plan_conserves_budget_and_experts_above_256gb(self):
        # Regression for #325's reporter: a 512 GB machine loading the whole
        # model into RAM. Verify the budget math stays exact at large RAM sizes
        # (no integer truncation, no over-allocation, no experts lost between
        # tiers). Checked at 256/512/800 GB to bracket the reporter's box.
        for ram_gb in (256, 512, 800):
            plan = build_plan(self.model, ram_gb=ram_gb, available_memory=ram_gb * GB,
                              available_disk=1, gpus=[], physical_cpus=64)
            ram = plan["tiers"]["ram"]
            self.assertEqual(ram["available_bytes"], ram_gb * GB)
            # RAM budget never over-allocated: dense + runtime + cache <= budget.
            allocated = (ram["dense_bytes"] + ram["runtime_bytes"]
                         + ram["expert_cache_bytes"])
            self.assertLessEqual(allocated, ram["budget_bytes"],
                                 f"over-allocated RAM at {ram_gb} GB")
            # Every expert byte is accounted for exactly once across the tiers.
            tiers = plan["tiers"]
            tiered = (tiers["vram"]["hot_expert_bytes"]
                      + ram["warm_expert_bytes"]
                      + tiers["disk"]["cold_expert_bytes"])
            self.assertEqual(tiered, plan["model"]["expert_bytes"],
                             f"expert bytes lost/duplicated at {ram_gb} GB")
            # A positive RAM budget yields a non-negative cache and a sensible cap.
            self.assertGreaterEqual(ram["expert_cache_bytes"], 0)
            self.assertGreaterEqual(ram["cache_slots_per_layer"], 0)

    def test_filters_requested_devices(self):
        gpus = [{"index": 0, "name": "a", "total_bytes": 8 * GB, "free_bytes": 8 * GB}]
        plan = build_plan(self.model, available_memory=16 * GB, available_disk=1,
                          gpus=gpus, gpu_indices=[1])
        self.assertEqual(plan["tiers"]["vram"]["devices"], [])
        self.assertIn("not detected", plan["warnings"][0])

    def write_qwen38(self):
        config = {
            "model_type": "qwen4_exp",
            "text_config": {
                "model_type": "qwen4_exp_text", "num_hidden_layers": 2,
                "hidden_size": 8, "vocab_size": 16,
                "max_position_embeddings": 128, "eos_token_id": 2,
                "layer_types": ["linear_attention", "qwen_sparse_attention"],
                "num_attention_heads": 2, "num_key_value_heads": 1,
                "head_dim": 4, "rope_parameters": {"partial_rotary_factor": 0.5},
                "indexer_kv_heads": 1, "indexer_head_dim": 2,
                "indexer_n_heads": 1, "indexer_budget": 2,
                "indexer_compress_ratio": 1,
                "linear_num_key_heads": 1, "linear_num_value_heads": 1,
                "linear_key_head_dim": 2, "linear_value_head_dim": 2,
                "linear_conv_kernel_dim": 2, "hc_count": 4, "hc_lowrank": 4,
                "ple_layer_ids": [1], "ple_embed_dim": 8,
                "ple_conv_kernel_size": 2, "ngram_size": 3,
                "heads_per_ngram": 1, "split_ngram_parts": 1,
                "num_experts": 2, "num_experts_per_tok": 1,
                "moe_intermediate_size": 4,
                "shared_expert_intermediate_size": 4,
            },
        }
        (self.model / "config.json").write_text(json.dumps(config))
        MiB = 1 << 20
        tensors = [("model.embed_tokens.weight", 256, "BF16", [16, 8]),
                   # dense matmul matrices the engine offers to the tier: one
                   # big enough to go (4 MiB BF16 -> 2 MiB int8), one under the
                   # 1 MiB line that stays on the CPU, one PLE projection that
                   # is never offered
                   ("model.layers.0.linear_attn.in_proj_qkv.weight", 4 * MiB, "BF16", [1024, 2048]),
                   ("model.layers.0.mlp.gate.weight", 1024, "BF16", [2, 256]),
                   ("model.layers.1.ple.key_proj.weight", 4 * MiB, "BF16", [1024, 2048])]
        for projection in ("gate_proj", "up_proj", "down_proj"):
            prefix = f"model.layers.0.mlp.experts.0.{projection}"
            tensors.append((prefix + ".weight", 32, "F8_E4M3"))
            tensors.append((prefix + ".weight_scale_inv", 4, "F32"))
            tensors.append((
                f"model.layers.0.mlp.experts.1.{projection}.weight", 128, "F32"
            ))
        write_shard(self.model / "model.safetensors", tensors)

    def write_qwen38_mtp(self):
        """The qwen38 checkpoint with an MTP head of two experts of 3 x 512 bytes; returns the config."""
        self.write_qwen38()
        config = json.loads((self.model / "config.json").read_text())
        config["text_config"]["mtp_num_hidden_layers"] = 1
        (self.model / "config.json").write_text(json.dumps(config))
        head = [("mtp.fc_embedding.weight", 2048, "BF16", [32, 32]),
                ("mtp.layers.0.self_attn.q_proj.weight", 1024, "BF16", [16, 32])]
        for e in range(2):
            for projection in ("gate_proj", "up_proj", "down_proj"):
                head.append((f"mtp.layers.0.mlp.experts.{e}.{projection}.weight", 512, "F8_E4M3", [16, 32]))
        write_shard(self.model / "model-mtp.safetensors", head)
        return config

    def test_qwen38_macos_slack_is_half_with_direct_reads(self):
        # macOS: Qwen3.8's expert reads skip the file cache (F_NOCACHE), half of colibri.c's 2.5 GB slack
        import resource_plan
        self.write_qwen38()
        kwargs = dict(context=64, available_memory=16 * GB, available_disk=16 * GB, gpus=[])
        kv = {"Q38_KV": "f16"}   # the same caches on both, or a Mac counts Metal's float32 ones (#3366)
        with mock.patch.object(resource_plan.sys, "platform", "linux"):
            linux = build_plan(self.model, env=dict(kv), **kwargs)["tiers"]["ram"]
        with mock.patch.object(resource_plan.sys, "platform", "darwin"):
            mac = build_plan(self.model, env=dict(kv), **kwargs)["tiers"]["ram"]
            buffered = build_plan(self.model, env=dict(kv, Q38_DIRECT="0"), **kwargs)["tiers"]["ram"]
        self.assertEqual(linux["runtime_bytes"] - mac["runtime_bytes"], int(1.25 * GB))
        self.assertEqual(buffered["runtime_bytes"], linux["runtime_bytes"])

    def test_qwen38_mtp_head_is_priced_when_the_engine_attaches_it(self):
        # qwen38_core.h attaches the checkpoint's MTP head by default: its dense
        # tensors stay resident and its experts get a cache of the layers' cap
        # (Q38_MTP_CAP), at the head's own record. The plan used to price neither.
        config = self.write_qwen38_mtp()
        kwargs = dict(context=64, ram_gb=4, available_memory=16 * GB, available_disk=16 * GB, gpus=[])
        off = build_plan(self.model, env={"Q38_MTP": "0"}, **kwargs)
        on = build_plan(self.model, env={}, **kwargs)
        fixed = build_plan(self.model, env={"Q38_MTP_CAP": "2"}, **kwargs)
        self.assertEqual(on["tiers"]["ram"]["dense_bytes"] - off["tiers"]["ram"]["dense_bytes"], 2048 + 1024)
        self.assertEqual(fixed["tiers"]["ram"]["dense_bytes"], on["tiers"]["ram"]["dense_bytes"])
        # the default: one head expert (3 x 512 bytes) more per cache slot, so a slot costs more
        self.assertGreaterEqual(off["tiers"]["ram"]["cache_slots_per_layer"],
                                on["tiers"]["ram"]["cache_slots_per_layer"])
        info_off = analyze_qwen38_mtp(self.model, {"Q38_MTP": "0"})
        info_on = analyze_qwen38_mtp(self.model, {})
        info_fixed = analyze_qwen38_mtp(self.model, {"Q38_MTP_CAP": "2"})
        self.assertEqual(info_on["per_cap_bytes"] - info_off["per_cap_bytes"], 3 * 512)
        self.assertEqual(info_fixed["per_cap_bytes"], info_off["per_cap_bytes"])
        self.assertEqual(info_fixed["expert_fixed_bytes"] - info_off["expert_fixed_bytes"], 2 * 3 * 512)
        # a config that names no head, or a container without its weights: nothing changes
        config["text_config"]["mtp_num_hidden_layers"] = 0
        (self.model / "config.json").write_text(json.dumps(config))
        self.assertEqual(analyze_qwen38_mtp(self.model, {})["per_cap_bytes"], info_off["per_cap_bytes"])

    def test_qwen38_mtp_head_cache_is_every_expert_where_the_engine_sets_it(self):
        # q38_mtp_igpu_defaults: on an integrated GPU with many compute units, the expert tier
        # wanted and the dense chain on for decode, the cache of the head has a slot for every
        # expert, a fixed cost. Q38_MTP_CAP still sets it. Elsewhere a slot costs one head expert.
        self.write_qwen38_mtp()
        record, experts = 3 * 512, 2
        base = analyze_qwen38_mtp(self.model, {"Q38_MTP": "0"})
        on = {"COLI_VULKAN": "1"}
        many = analyze_qwen38_mtp(self.model, on, integrated(MANY_COMPUTE_UNITS))
        self.assertEqual(many["expert_fixed_bytes"] - base["expert_fixed_bytes"], experts * record)
        self.assertEqual(many["per_cap_bytes"], base["per_cap_bytes"])
        cases = {
            "one compute unit fewer": (on, integrated(MANY_COMPUTE_UNITS - 1)),
            "no count": (on, integrated(None)),
            "no device": (on, None),
            "a discrete GPU": (on, {"type": "discrete", "compute_units": 2 * MANY_COMPUTE_UNITS}),
            "no expert tier": (dict(on, COLI_VK_TIER="0"), integrated(MANY_COMPUTE_UNITS)),
            "the CUDA tier": (dict(on, COLI_CUDA="1"), integrated(MANY_COMPUTE_UNITS)),
            "Vulkan off": ({}, integrated(MANY_COMPUTE_UNITS)),
            "dense chain off": (dict(on, COLI_VK_CHAIN="0"), integrated(MANY_COMPUTE_UNITS)),
            "dense chain for prompts only": (dict(on, COLI_VK_CHAIN="2"), integrated(MANY_COMPUTE_UNITS)),
            "trunk on the CPU": (dict(on, COLI_VK_DENSE="0"), integrated(MANY_COMPUTE_UNITS)),
        }
        for name, (env, device) in cases.items():
            with self.subTest(name):
                info = analyze_qwen38_mtp(self.model, env, device)
                self.assertEqual(info["expert_fixed_bytes"], base["expert_fixed_bytes"])
                self.assertEqual(info["per_cap_bytes"] - base["per_cap_bytes"], record)
        fixed = analyze_qwen38_mtp(self.model, dict(on, Q38_MTP_CAP="1"), integrated(MANY_COMPUTE_UNITS))
        self.assertEqual(fixed["expert_fixed_bytes"] - base["expert_fixed_bytes"], record)
        # build_plan hands the device it probed to the pricing of the head
        kwargs = dict(context=64, ram_gb=4, available_memory=16 * GB, available_disk=16 * GB, gpus=[])
        ram_many = build_plan(self.model, env=on, vulkan=integrated(MANY_COMPUTE_UNITS), **kwargs)["tiers"]["ram"]
        ram_few = build_plan(self.model, env=on, vulkan=integrated(MANY_COMPUTE_UNITS - 1), **kwargs)["tiers"]["ram"]
        self.assertEqual(ram_many["expert_fixed_bytes"] - ram_few["expert_fixed_bytes"], experts * record)

    def test_plan_warns_when_an_integrated_gpu_reports_no_compute_units(self):
        # the vulkaninfo path of setup_hw cannot read them: the plan prices fewer than MANY_COMPUTE_UNITS and says so
        self.write_qwen38_mtp()
        kwargs = dict(context=64, ram_gb=4, available_memory=16 * GB, available_disk=16 * GB, gpus=[])
        cases = {
            "unknown": ({"COLI_VULKAN": "1"}, integrated(None), True),
            "known": ({"COLI_VULKAN": "1"}, integrated(MANY_COMPUTE_UNITS), False),
            "a discrete GPU": ({"COLI_VULKAN": "1"}, {"type": "discrete", "compute_units": None}, False),
            "Vulkan off": ({}, integrated(None), False),
        }
        for name, (env, device, warned) in cases.items():
            with self.subTest(name):
                warnings = build_plan(self.model, env=env, vulkan=device, **kwargs)["warnings"]
                self.assertEqual(any("reports no compute units" in w for w in warnings), warned)

    def test_vk_igpu_threshold_header_is_what_the_generator_writes(self):
        c_dir = Path(__file__).resolve().parents[1]
        written = subprocess.run([sys.executable, str(c_dir / "tools" / "gen_vk_igpu.py")],
                                 check=True, capture_output=True, text=True).stdout
        self.assertEqual(written, (c_dir / "vk_igpu_threshold.h").read_text())

    def test_vulkan_chain_default_of_qwen38_follows_the_compute_units_of_an_integrated_gpu(self):
        # qwen38 passes coli_vk_chain_decide ON from MANY_COMPUTE_UNITS compute units, qwen36 and
        # olmoe on at any count, and an engine not measured on an integrated GPU off
        from resource_plan import _vk_chain_dense
        on = {"COLI_VULKAN": "1"}
        many, few = integrated(MANY_COMPUTE_UNITS), integrated(MANY_COMPUTE_UNITS - 1)
        cases = [
            ("qwen38", on, many, True),
            ("qwen38", on, few, False),
            ("qwen38", on, integrated(None), False),
            ("qwen38", dict(on, COLI_VK_TIER="0"), many, False),
            ("qwen38", dict(on, COLI_VK_CHAIN="0"), many, False),
            ("qwen38", dict(on, COLI_VK_DENSE="0"), many, False),
            ("qwen38", dict(on, COLI_VK_DENSE="0", COLI_VK_CHAIN="1"), many, True),
            ("qwen38", on, {"type": "cpu", "compute_units": MANY_COMPUTE_UNITS}, False),
            ("qwen36", on, few, True),
            ("olmoe", on, few, True),
            ("glm53", on, many, False),
        ]
        for family, env, device, chain in cases:
            with self.subTest(family=family, env=env, device=device):
                self.assertEqual(_vk_chain_dense(family, env, device)[0], chain)

    def test_qwen38_plan_prices_heterogeneous_cache_exports_cap_and_plans_vram(self):
        self.write_qwen38()
        MiB = 1 << 20
        analysis = analyze_model(self.model)
        self.assertEqual(analysis["dense_bytes"], 256 + 4 * MiB + 1024 + 4 * MiB)
        # The stage-1 trunk offload: int8 bytes of the offered matrices only.
        self.assertEqual(analysis["trunk_int8_bytes"], 2 * MiB)
        # The three native FP8 sidecars are retained once in the normalized
        # scale bank, not once per cache slot.
        self.assertEqual(analysis["expert_fixed_bytes"], 12)
        self.assertEqual(analysis["expert_bytes"], 480)
        # A slot can receive either expert. It must use the larger retained
        # representation, not the median of unlike source dtypes.
        self.assertEqual(analysis["expert_bytes_by_layer"], {0: 384})
        self.assertEqual(analysis["per_cap_bytes"], 384)
        gpu = {"index": 0, "name": "unrelated", "total_bytes": 16 * GB,
               "free_bytes": 14 * GB, "unified_memory": True}
        plan = build_plan(self.model, context=64, available_memory=16 * GB,
                          available_disk=16 * GB, gpus=[gpu])
        # Qwen3.8 has the CUDA VRAM expert tier (fp8 streaming mode): a
        # qualified device is planned, the environment names it, and the RAM
        # cache cap is still exported -- VRAM is a stage above the LRU, not
        # a replacement for it.
        self.assertEqual([device["index"] for device in plan["tiers"]["vram"]["devices"]], [0])
        self.assertGreater(plan["tiers"]["vram"]["budget_bytes"], 0)
        self.assertTrue(any(item["target"] == "VRAM" for item in plan["decisions"]))
        # The trunk goes first, out of the same VRAM, and the plan says so.
        self.assertEqual(plan["tiers"]["vram"]["trunk_bytes"], 2 * MiB)
        self.assertTrue(any(item["reason"] == "dense trunk as int8 residents"
                            for item in plan["decisions"]))
        self.assertIn("int8 trunk", format_plan(plan))
        cap = plan["tiers"]["ram"]["cache_slots_per_layer"]
        self.assertGreaterEqual(cap, 1)
        environment = environment_for_plan(plan)
        self.assertEqual(environment["COLI_PLAN_CAP"], str(cap))
        self.assertEqual(environment["COLI_CUDA"], "1")
        # qwen36_tier.c reads CUDA_EXPERT_GB as GiB for the card, trunk included.
        # This card shares the host's memory: it gets the plan's budget with the
        # trunk back in, in GiB. A card of its own sizes itself; the user's wins.
        # Every expert fits: the room the engine needs beside them (its trunk, the arena's rounding, a prompt chunk's
        # slots) goes with them, the dense bytes past the trunk and at least a GB, within the pool.
        vram_tier = plan["tiers"]["vram"]
        self.assertGreaterEqual(vram_tier["budget_bytes"], plan["model"]["expert_bytes"])
        self.assertEqual(vram_tier["card_extra_bytes"], plan["tiers"]["ram"]["dense_bytes"] - 2 * MiB + GB)
        tier = vram_tier["budget_bytes"] + 2 * MiB + vram_tier["card_extra_bytes"]
        self.assertEqual(environment["CUDA_EXPERT_GB"], f"{tier / (1 << 30):.3f}")
        # the engines on the shared tier take the experts' number in GB, with the arena's rounding beside them (at least a GB,
        # within the pool) and not the trunk (their chain sizes itself apart)
        self.assertEqual(vram_tier["card_round_bytes"], GB)
        other = dict(plan, model=dict(plan["model"], family_id="glm53"))
        self.assertEqual(environment_for_plan(other)["CUDA_EXPERT_GB"], f"{(vram_tier['budget_bytes'] + GB) / GB:.3f}")
        # the units, at a size where GB and GiB differ: 20 GB and a 3 GiB trunk
        vram = dict(plan["tiers"]["vram"], budget_bytes=20 * GB, trunk_bytes=3 << 30, card_extra_bytes=0)
        big = dict(plan, tiers=dict(plan["tiers"], vram=vram))
        self.assertEqual(environment_for_plan(big)["CUDA_EXPERT_GB"], "21.626")
        own = build_plan(self.model, context=64, available_memory=16 * GB, available_disk=16 * GB,
                         gpus=[dict(gpu, unified_memory=False)])
        self.assertGreater(own["tiers"]["vram"]["budget_bytes"], 0)
        self.assertNotIn("CUDA_EXPERT_GB", environment_for_plan(own))
        self.assertEqual(environment_for_plan(own, {"CUDA_EXPERT_GB": "6"})["CUDA_EXPERT_GB"], "6")
        self.assertEqual(environment_for_plan(plan, {"CUDA_EXPERT_GB": "6"})["CUDA_EXPERT_GB"], "6")   # and where it shares memory
        # DeepSeek V4 on a shared pool that holds every expert: its RAM cache at its least (the engine preloads the
        # experts onto the device through it); on a card of its own, or with experts left off the card, its own size
        mm = dict(plan, model=dict(plan["model"], family_id="mimo"))   # MiMo on CUDA: int8 dense, the chain's form
        self.assertEqual(environment_for_plan(mm)["MIMO_DENSE_BITS"], "8")
        self.assertEqual(environment_for_plan(mm, {"MIMO_DENSE_BITS": "0"})["MIMO_DENSE_BITS"], "0")
        self.assertNotIn("MIMO_DENSE_BITS", environment_for_plan(mm, cuda_enabled=False))
        ds = dict(plan, model=dict(plan["model"], family_id="deepseek_v4"))
        self.assertEqual(environment_for_plan(ds)["COLI_V4_EXPERT_SLOTS"], "22")
        self.assertEqual(environment_for_plan(ds)["COLI_CUDA_MOE_BATCH"], "1")
        self.assertEqual(environment_for_plan(ds)["COLI_CUDA_ATTN_BATCH"], "1")
        self.assertEqual(environment_for_plan(ds, {"COLI_V4_EXPERT_SLOTS": "40"})["COLI_V4_EXPERT_SLOTS"], "40")
        ds_own = dict(own, model=dict(own["model"], family_id="deepseek_v4"))
        self.assertNotIn("COLI_V4_EXPERT_SLOTS", environment_for_plan(ds_own))
        short = dict(ds, tiers=dict(ds["tiers"], vram=dict(ds["tiers"]["vram"], budget_bytes=ds["model"]["expert_bytes"] - 1)))
        self.assertNotIn("COLI_V4_EXPERT_SLOTS", environment_for_plan(short))
        # a checkpoint's experts on the CUDA tier there (MXFP4 blocks, the chain's frame), not the engine's FP4 tier; a
        # GGUF's (gguf.json beside them) and a pool that holds too few keep theirs, and the user's word wins
        self.assertEqual(environment_for_plan(ds)["DSV4_CUDA"], "0")
        self.assertEqual(environment_for_plan(ds, {"DSV4_CUDA": "1"})["DSV4_CUDA"], "1")
        self.assertNotIn("DSV4_CUDA", environment_for_plan(short))
        self.assertNotIn("DSV4_CUDA", environment_for_plan(ds_own))
        with tempfile.TemporaryDirectory() as gdir:
            (Path(gdir) / "gguf.json").write_text("{}", encoding="utf-8")
            gg = dict(ds, model=dict(ds["model"], path=gdir))
            self.assertNotIn("DSV4_CUDA", environment_for_plan(gg))
        self.assertEqual(environment["COLI_GPU"], "0")
        for variable in ("Q38_NATIVE_FP8", "Q38_NATIVE_BF16"):
            with self.subTest(variable=variable), self.assertRaisesRegex(
                    ValueError, "requires native expert storage"):
                environment_for_plan(plan, {variable: "0"})
        plan["tiers"]["ram"]["cache_slots_per_layer"] = 0
        with self.assertRaisesRegex(ValueError, "one expert slot"):
            environment_for_plan(plan)
        selected = build_plan(self.model, context=64, gpu_indices=[0], available_memory=16 * GB,
                              available_disk=16 * GB, gpus=[gpu])
        self.assertEqual([device["index"] for device in selected["tiers"]["vram"]["devices"]], [0])
        capped = build_plan(self.model, context=64, vram_gb=4, available_memory=16 * GB,
                            available_disk=16 * GB, gpus=[gpu])
        self.assertLessEqual(capped["tiers"]["vram"]["budget_bytes"], 4 * GB - 2 * MiB)
        self.assertEqual(capped["tiers"]["vram"]["trunk_bytes"], 2 * MiB)
        # A budget too small for the trunk leaves it on the CPU: experts only.
        tiny = build_plan(self.model, context=64, vram_gb=0.001, available_memory=16 * GB,
                          available_disk=16 * GB, gpus=[gpu])
        self.assertEqual(tiny["tiers"]["vram"]["trunk_bytes"], 0)

    def test_qwen38_plan_holds_the_trunk_as_int8_rows(self):
        # q38_trunk_cpu_int8 (on by default) keeps the trunk's large matrices as
        # int8 rows: the plan's RAM is the checkpoint's BF16 less those bytes.
        self.write_qwen38()
        MiB = 1 << 20
        analysis = analyze_model(self.model)
        kwargs = dict(context=64, available_memory=16 * GB, available_disk=16 * GB, gpus=[])
        plan = build_plan(self.model, env={}, **kwargs)
        self.assertEqual(plan["tiers"]["ram"]["dense_bytes"], analysis["dense_bytes"] - 2 * MiB + 4 * 1024)
        bf16 = build_plan(self.model, env={"Q38_TRUNK_CPU_INT8": "0"}, **kwargs)
        self.assertEqual(bf16["tiers"]["ram"]["dense_bytes"], analysis["dense_bytes"])

    def test_qwen38_cpu_int8_selection_is_recomputed_for_each_plan(self):
        self.write_qwen38()
        kwargs = dict(context=64, available_memory=16 * GB, available_disk=16 * GB, gpus=[])
        baseline = analyze_model(self.model)["dense_bytes"]
        # Every call after the scan hits the same cache. These knobs must still
        # affect RAM: neither the GPU inventory nor a cached default is the CPU table.
        for env in ({"Q38_TRUNK_SKIP": "dnqkv"},
                    {"Q38_TRUNK_SKIP": "router,dnqkv,attnq"},
                    {"Q38_TRUNK_MIN_KB": "999999999"},
                    {"Q38_TRUNK_MIN_KB": "-1"}):
            with self.subTest(env=env):
                plan = build_plan(self.model, env=env, **kwargs)
                self.assertEqual(plan["tiers"]["ram"]["dense_bytes"], baseline)
        regular = build_plan(self.model, env={}, **kwargs)
        no_gpu = build_plan(self.model, env={"Q38_TRUNK_GPU": "0"}, **kwargs)
        self.assertEqual(regular["tiers"]["ram"]["dense_bytes"],
                         no_gpu["tiers"]["ram"]["dense_bytes"])
        self.assertLess(regular["tiers"]["ram"]["dense_bytes"], baseline)

    def test_qwen38_cpu_int8_threshold_includes_scales_and_loaded_dtype(self):
        self.write_qwen38()
        kwargs = dict(context=64, available_memory=16 * GB, available_disk=16 * GB, gpus=[])
        rows, cols = 256, 4092
        # At exactly 1 MiB including row scales, but below 1 MiB of values.
        # F16 is expanded to F32 by q38_load_weight, BF16 remains native.
        for dtype, width, loaded_width in (("BF16", 2, 2), ("F16", 2, 4), ("F32", 4, 4)):
            with self.subTest(dtype=dtype):
                write_shard(self.model / "model.safetensors", [
                    ("model.layers.0.linear_attn.in_proj_qkv.weight", rows * cols * width,
                     dtype, [rows, cols]),
                    # Embedding and PLE are never CPU-int8 trunk candidates,
                    # even when they meet its size threshold.
                    ("model.embed_tokens.weight", rows * cols * 2, "BF16", [rows, cols]),
                    ("model.layers.1.ple.key_proj.weight", rows * cols * 2, "BF16", [rows, cols]),
                ])
                before = build_plan(self.model, env={"Q38_TRUNK_CPU_INT8": "0"}, **kwargs)
                after = build_plan(self.model, env={}, **kwargs)
                self.assertEqual(before["tiers"]["ram"]["dense_bytes"] - after["tiers"]["ram"]["dense_bytes"],
                                 rows * cols * loaded_width - (rows * cols + 4 * rows))
                above = build_plan(self.model, env={"Q38_TRUNK_MIN_KB": "1025"}, **kwargs)
                self.assertEqual(above["tiers"]["ram"]["dense_bytes"], before["tiers"]["ram"]["dense_bytes"])

    def test_vulkan_device_only_reserves_cpu_components_and_unknown_matrices(self):
        self.write_qwen38()
        write_shard(self.model / "retained.safetensors", [
            ("model.layers.0.input_layernorm.weight", 32, "BF16", [16]),
            ("model.layers.0.linear_attn.conv1d.weight", 256, "BF16", [4, 4, 8]),
            ("model.layers.0.unknown_projection.weight", 2048, "F32", [16, 32]),
        ])
        kwargs = dict(context=64, ram_gb=4, available_memory=16 * GB,
                      available_disk=16 * GB, gpus=[],
                      vulkan={"type": "discrete", "budget_bytes": 16 * GB})
        on = {"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1"}
        kept = build_plan(self.model, env=dict(on, COLI_VK_DENSE_HOST="1"), **kwargs)["tiers"]["ram"]
        dropped = build_plan(self.model, env=dict(on, COLI_VK_DENSE_HOST="0"), **kwargs)["tiers"]["ram"]
        # Small BF16 vectors/conv weights expand to F32 in this loader.
        retained = 256 + 32 * 2 + 256 * 2 + 2048
        self.assertEqual(dropped["dense_bytes"], retained)
        self.assertEqual(dropped["dense_on_device_bytes"], kept["dense_bytes"] - retained)
        self.assertEqual(dropped["expert_cache_bytes"] - kept["expert_cache_bytes"],
                         dropped["dense_on_device_bytes"])

    def test_qwen36_vulkan_credit_keeps_vision_vectors_and_unsupported_storage(self):
        model = self._qwen_dense_model()
        write_shard(model / "model.safetensors", [
            ("model.language_model.embed_tokens.weight", 8192, "BF16", [64, 64]),
            ("model.language_model.layers.0.self_attn.q_proj.weight", 8192, "BF16", [64, 64]),
            ("model.language_model.layers.0.linear_attn.in_proj_a.weight", 8192, "BF16", [64, 64]),
            ("model.language_model.layers.0.mlp.shared_expert_gate.weight", 128, "BF16", [64]),
            ("model.visual.blocks.0.attn.qkv.weight", 8192, "BF16", [64, 64]),
            ("model.language_model.layers.0.self_attn.k_proj.weight", 2048, "U8", [64, 32]),
        ])
        kwargs = dict(context=32, available_memory=16 * GB, available_disk=16 * GB, gpus=[],
                      vulkan={"type": "discrete", "budget_bytes": 16 * GB})
        on = {"COLI_VULKAN": "1", "COLI_VK_DENSE_HOST": "0"}
        for bits, credit in (("8", 4096), ("4", 2048), ("16", 0)):
            with self.subTest(bits=bits):
                # the host copy at the same width (_q36_dense_tensors prices the int8 trunk's)
                host = build_plan(model, env=dict(on, COLI_VK_DENSE_HOST="1", COLI_DENSE_BITS=bits),
                                  **kwargs)["tiers"]["ram"]
                ram = build_plan(model, env=dict(on, COLI_DENSE_BITS=bits), **kwargs)["tiers"]["ram"]
                self.assertEqual(ram["dense_on_device_bytes"], credit)
                self.assertEqual(ram["dense_bytes"], host["dense_bytes"] - credit)

    def test_vulkan_device_only_dense_leaves_the_embedding_in_ram(self):
        # COLI_VULKAN=1 with the dense weights on the device only: the RAM budget
        # holds the embedding table alone, and the experts' cache takes the rest.
        self.write_qwen38()
        MiB = 1 << 20
        kwargs = dict(context=64, ram_gb=4, available_memory=16 * GB,
                      available_disk=16 * GB, gpus=[])
        # Model the device explicitly: a CPU-only runner must exercise the same
        # placement policy without relying on an installed Vulkan driver.
        dgpu = {"type": "discrete", "budget_bytes": 16 * GB}
        host = build_plan(self.model, env={"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1",
                                           "COLI_VK_DENSE_HOST": "1"}, vulkan=dgpu, **kwargs)
        only = build_plan(self.model, env={"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1",
                                           "COLI_VK_DENSE_HOST": "0"}, vulkan=dgpu, **kwargs)
        self.assertEqual(only["tiers"]["ram"]["dense_bytes"], 256)
        self.assertEqual(only["tiers"]["ram"]["dense_on_device_bytes"],
                         host["tiers"]["ram"]["dense_bytes"] - 256)
        self.assertEqual(host["tiers"]["ram"]["dense_on_device_bytes"], 0)
        self.assertGreater(only["tiers"]["ram"]["expert_cache_bytes"],
                           host["tiers"]["ram"]["expert_cache_bytes"])
        self.assertIn("on the Vulkan device only", format_plan(only))
        self.assertNotIn("on the Vulkan device only", format_plan(host))
        # unset: an integrated GPU holds them when the chain is on (no host copy:
        # the same RAM twice); a discrete one when they fit its free memory
        igpu = build_plan(self.model, env={"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1"},
                          vulkan={"type": "integrated"}, **kwargs)
        self.assertEqual(igpu["tiers"]["ram"]["dense_bytes"], 256)
        small = build_plan(self.model, env={"COLI_VULKAN": "1"},
                           vulkan={"type": "discrete", "budget_bytes": GB + MiB}, **kwargs)
        self.assertEqual(small["tiers"]["ram"]["dense_bytes"], host["tiers"]["ram"]["dense_bytes"])
        # without COLI_VULKAN nothing changes
        cpu = build_plan(self.model, env={"COLI_VK_DENSE_HOST": "0"}, **kwargs)
        self.assertEqual(cpu["tiers"]["ram"]["dense_bytes"], host["tiers"]["ram"]["dense_bytes"])

    def test_vulkan_without_a_device_keeps_dense_weights_in_ram(self):
        self.write_qwen38()
        kwargs = dict(context=64, ram_gb=4, available_memory=16 * GB,
                      available_disk=16 * GB, gpus=[])
        cpu = build_plan(self.model, env={}, **kwargs)["tiers"]["ram"]
        with mock.patch("setup_hw.detect_vulkan", return_value={"devices": []}):
            for host in (None, "0", "1"):
                with self.subTest(dense_host=host):
                    env = {"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1"}
                    if host is not None:
                        env["COLI_VK_DENSE_HOST"] = host
                    ram = build_plan(self.model, env=env, **kwargs)["tiers"]["ram"]
                    self.assertEqual(ram["dense_on_device_bytes"], 0)
                    self.assertEqual(ram["dense_bytes"], cpu["dense_bytes"])
                    self.assertEqual(ram["expert_cache_bytes"], cpu["expert_cache_bytes"])

    def test_vulkan_plan_sizes_the_device_coli_vk_dev_names(self):
        """#2127: two discrete GPUs, the small one enumerated first. The engine opens
        COLI_VK_DEV's device; the plan sized the ranking's first discrete one."""
        self.write_qwen38()
        MiB = 1 << 20
        kwargs = dict(context=64, ram_gb=4, available_memory=16 * GB,
                      available_disk=16 * GB, gpus=[])
        small = {"name": "RTX 3050", "type": "discrete", "budget_bytes": GB + MiB}
        large = {"name": "RTX 5060 Ti", "type": "discrete", "budget_bytes": 16 * GB}
        with mock.patch("setup_hw.detect_vulkan", return_value={"devices": [small, large]}):
            ranked = build_plan(self.model, env={"COLI_VULKAN": "1"}, **kwargs)
            chosen = build_plan(self.model, env={"COLI_VULKAN": "1", "COLI_VK_DEV": "1"}, **kwargs)
            ignored = build_plan(self.model, env={"COLI_VULKAN": "1", "COLI_VK_DEV": "2"}, **kwargs)
        self.assertEqual(ranked["vulkan"]["name"], "RTX 3050")
        self.assertEqual(ranked["tiers"]["ram"]["dense_on_device_bytes"], 0)
        self.assertEqual(chosen["vulkan"]["name"], "RTX 5060 Ti")
        self.assertGreater(chosen["tiers"]["ram"]["dense_on_device_bytes"], 0)
        self.assertIn("Vulkan · RTX 5060 Ti", format_plan(chosen))
        # out of range: the engine ignores it and ranks, and so does the plan
        self.assertEqual(ignored["vulkan"]["name"], "RTX 3050")

    def test_vulkan_device_only_decision_follows_the_engine_rule(self):
        from resource_plan import vk_dense_device_only
        on = {"COLI_VULKAN": "1"}
        igpu, dgpu = {"type": "integrated"}, {"type": "discrete", "budget_bytes": 16 * GB}
        cases = [
            ({}, dgpu, 1, False),                                     # no Vulkan
            (dict(on), dgpu, 5 * GB, True),                           # discrete, fits
            (dict(on), dgpu, 15.5 * GB, False),                       # discrete, 1 GiB short
            (dict(on, COLI_VK_DENSE_HOST="1"), dgpu, 1, False),       # copies kept
            (dict(on, COLI_VK_CHAIN="0", COLI_VK_DENSE="0"), dgpu, 1, False),  # dense on the CPU
            (dict(on), igpu, 1, False),                               # qwen38's chain is off there
            (dict(on, COLI_VK_CHAIN="1"), igpu, 1, True),
            (dict(on, COLI_VK_DENSE="1"), igpu, 1, True),
            (dict(on, COLI_VK_DENSE_HOST="0", COLI_VK_CHAIN="1"), {"type": "cpu"}, 1, True),
            (dict(on, COLI_VK_CHAIN="1"), {"type": "cpu"}, 1, False),  # Lavapipe keeps them
        ]
        for env, device, dense, want in cases:
            with self.subTest(env=env, device=device["type"], dense=dense):
                self.assertEqual(vk_dense_device_only(dense, "qwen38", env, device)[0], want)
        # qwen36 and olmoe run the chain by default on an integrated GPU
        self.assertTrue(vk_dense_device_only(1, "qwen36", dict(on), igpu)[0])

    def test_vulkan_host_copies_use_free_budget_and_supported_engine(self):
        from resource_plan import vk_dense_device_only
        GiB = 1 << 30
        on = {"COLI_VULKAN": "1"}
        device = {"type": "discrete", "budget_bytes": 8 * GiB,
                  "heaps": [{"device_local": True, "usage": 4 * GiB}]}
        self.assertFalse(vk_dense_device_only(4 * GiB, "qwen38", on, device)[0])
        self.assertTrue(vk_dense_device_only(3 * GiB, "qwen38", on, device)[0])
        self.assertFalse(vk_dense_device_only(3 * GiB + 1, "qwen38", on, device)[0])
        forced = dict(on, COLI_VK_DENSE_HOST="0")
        for family in ("laya", "gliner_decide", "qwen_image", None):
            with self.subTest(family=family):
                self.assertFalse(vk_dense_device_only(1, family, forced, device)[0])
        self.assertFalse(vk_dense_device_only(
            1, "qwen38", dict(forced, COLI_CUDA="1"), device)[0])
        igpu = {"type": "integrated"}
        # COLI_VK_DENSE=0 keeps the default chain off too (coli_vk_chain_decide),
        # and COLI_VK_CHAIN=1 turns it back on.
        self.assertFalse(vk_dense_device_only(
            1, "qwen36", dict(on, COLI_VK_DENSE="0"), igpu)[0])
        self.assertTrue(vk_dense_device_only(
            1, "qwen36", dict(on, COLI_VK_DENSE="0", COLI_VK_CHAIN="1"), igpu)[0])
        self.assertTrue(vk_dense_device_only(
            1, "qwen38", dict(on, COLI_VK_CHAIN="0", COLI_VK_TIER="0"), igpu)[0])
        for gpu in (device, igpu):
            with self.subTest(glm_device=gpu["type"]):
                off = dict(on, COLI_VK_CHAIN="0", COLI_VK_TIER="0")
                self.assertFalse(vk_dense_device_only(1, "glm", off, gpu)[0])
                self.assertTrue(vk_dense_device_only(1, "glm", dict(off, COLI_VK_DENSE="1"), gpu)[0])

    def test_vulkan_integrated_dense_copy_is_still_physical_ram(self):
        self.write_qwen38()
        kwargs = dict(context=64, ram_gb=4, available_memory=16 * GB,
                      available_disk=16 * GB, gpus=[], vulkan={"type": "integrated"})
        cpu = build_plan(self.model, env={}, **kwargs)
        on = {"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1"}
        kept = build_plan(self.model, env=dict(on, COLI_VK_DENSE_HOST="1"), **kwargs)
        dropped = build_plan(self.model, env=dict(on, COLI_VK_DENSE_HOST="0"), **kwargs)
        cpu_ram, kept_ram, dropped_ram = (p["tiers"]["ram"] for p in (cpu, kept, dropped))
        device_copy = dropped_ram["dense_on_device_bytes"]
        self.assertGreater(device_copy, 0)
        self.assertEqual(dropped_ram["shared_device_dense_bytes"], device_copy)
        self.assertEqual(kept_ram["shared_device_dense_bytes"], device_copy)
        self.assertEqual(dropped_ram["runtime_bytes"], cpu_ram["runtime_bytes"] + device_copy)
        self.assertEqual(kept_ram["runtime_bytes"], dropped_ram["runtime_bytes"])
        # One GPU copy replaces one CPU copy, so dropping the duplicate recovers
        # exactly its bytes without pretending that the weights vanished from RAM.
        self.assertEqual(dropped_ram["expert_cache_bytes"], cpu_ram["expert_cache_bytes"])
        self.assertEqual(dropped_ram["expert_cache_bytes"] - kept_ram["expert_cache_bytes"],
                         device_copy)
        self.assertTrue(dropped["memory"]["unified"])

    def test_qwen38_int4_sidecar_prices_the_cache_with_its_records(self):
        # tools/convert_qwen38_experts_int4.py's index for this geometry
        # (2 layers, 2 experts, hidden 8, moe_intermediate 4): codes 16+16+16
        # bytes, scales (4+4+8) floats -> 112 bytes per expert.
        self.write_qwen38()
        sidecar = self.model / "experts-int4g64"
        sidecar.mkdir()
        index = {"format": "colibri.qwen38.experts-int4g64", "version": 1, "complete": True,
                 "layers": 2, "experts": 2, "hidden_size": 8, "moe_intermediate_size": 4,
                 "record_bytes": 112}
        (sidecar / "index.json").write_text(json.dumps(index))
        gpu = {"index": 0, "name": "unrelated", "total_bytes": 16 * GB,
               "free_bytes": 14 * GB, "unified_memory": True}
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("Q38_EXPERT_INT4", None)
            plan = build_plan(self.model, context=64, available_memory=16 * GB,
                              available_disk=16 * GB, gpus=[gpu])
            model = plan["model"]
            self.assertTrue(model["qwen38_int4_experts"])
            self.assertEqual((model["per_cap_bytes"], model["expert_bytes"],
                              model["expert_fixed_bytes"]), (112, 224, 0))
            self.assertEqual(model["qwen38_sidecar"], "int4g64")
            # the engine's CUDA tier takes a whole int4-g64 sidecar (its int4 mode): the card
            # is planned as for the FP8 experts, and the environment names it
            self.assertEqual([device["index"] for device in plan["tiers"]["vram"]["devices"]], [0])
            self.assertEqual(environment_for_plan(plan)["COLI_CUDA"], "1")
            selected = build_plan(self.model, context=64, gpu_indices=[0], available_memory=16 * GB,
                                  available_disk=16 * GB, gpus=[gpu])
            self.assertEqual([device["index"] for device in selected["tiers"]["vram"]["devices"]], [0])
            # what the engine would not use is not priced: FP8 forced, or a
            # conversion still running
            os.environ["Q38_EXPERT_INT4"] = "0"
            forced = build_plan(self.model, context=64, available_memory=16 * GB,
                                available_disk=16 * GB, gpus=[])
            self.assertEqual(forced["model"]["per_cap_bytes"], 384)
            os.environ.pop("Q38_EXPERT_INT4")
            (sidecar / "index.json").write_text(json.dumps(dict(index, complete=False)))
            partial = build_plan(self.model, context=64, available_memory=16 * GB,
                                 available_disk=16 * GB, gpus=[])
            self.assertNotIn("qwen38_int4_experts", partial["model"])
            self.assertEqual(partial["model"]["per_cap_bytes"], 384)

    def test_qwen38_int2_sidecar_is_priced_when_the_engine_takes_it(self):
        # Q38_EXPERT_INT2=1 makes qwen38 load experts-int2g32/ (int2_g32.h) instead of
        # the int4 one: its records are what the cache holds, and nothing else
        self.write_qwen38()
        geometry = {"version": 1, "complete": True, "layers": 2, "experts": 2,
                    "hidden_size": 8, "moe_intermediate_size": 4}
        for name, fmt, record in (("experts-int4g64", "colibri.qwen38.experts-int4g64", 112),
                                  ("experts-int2g32", "colibri.qwen38.experts-int2g32", 60)):
            (self.model / name).mkdir()
            (self.model / name / "index.json").write_text(json.dumps(dict(geometry, format=fmt, record_bytes=record)))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("Q38_EXPERT_INT4", None)
            os.environ.pop("Q38_EXPERT_INT2", None)
            plan = build_plan(self.model, context=64, available_memory=16 * GB, available_disk=16 * GB, gpus=[])
            self.assertEqual(plan["model"]["per_cap_bytes"], 112)
            os.environ["Q38_EXPERT_INT2"] = "1"
            plan = build_plan(self.model, context=64, available_memory=16 * GB, available_disk=16 * GB, gpus=[])
            self.assertTrue(plan["model"]["qwen38_int4_experts"])
            self.assertEqual((plan["model"]["per_cap_bytes"], plan["model"]["expert_bytes"]), (60, 120))
            # the CUDA tier stays off with a low-bit sidecar: no card is planned, and asking for one is refused
            gpu = {"index": 0, "name": "unrelated", "total_bytes": 16 * GB,
                   "free_bytes": 14 * GB, "unified_memory": True}
            plan = build_plan(self.model, context=64, available_memory=16 * GB, available_disk=16 * GB, gpus=[gpu])
            self.assertEqual(plan["tiers"]["vram"]["devices"], [])
            self.assertNotIn("COLI_CUDA", environment_for_plan(plan))
            with self.assertRaisesRegex(ValueError, "int2g32 experts .* run on the CPU"):
                build_plan(self.model, context=64, gpu_indices=[0], available_memory=16 * GB,
                           available_disk=16 * GB, gpus=[gpu])
            os.environ.pop("Q38_EXPERT_INT2")
            (self.model / "experts-int3g16").mkdir()
            (self.model / "experts-int3g16" / "index.json").write_text(
                json.dumps(dict(geometry, format="colibri.qwen38.experts-int3g16", record_bytes=86)))
            with mock.patch.dict(os.environ, {"Q38_EXPERT_LOWBIT": "int3g16"}):
                plan = build_plan(self.model, context=64, available_memory=16 * GB, available_disk=16 * GB, gpus=[])
            self.assertEqual(plan["model"]["per_cap_bytes"], 86)
            # the vector formats, and any name with a complete index of its own: priced by its
            # record, never by the FP8 bytes (vq2 on the release once got a cap for 4.9 MB experts)
            for name, record in (("vq2g32", 53), ("vq1g64", 33), ("newfmt7", 41)):
                (self.model / f"experts-{name}").mkdir()
                (self.model / f"experts-{name}" / "index.json").write_text(
                    json.dumps(dict(geometry, format=f"colibri.qwen38.experts-{name}", record_bytes=record)))
                with mock.patch.dict(os.environ, {"Q38_EXPERT_LOWBIT": name}):
                    plan = build_plan(self.model, context=64, available_memory=16 * GB, available_disk=16 * GB, gpus=[])
                self.assertEqual((name, plan["model"]["per_cap_bytes"]), (name, record))
            with mock.patch.dict(os.environ, {"Q38_EXPERT_LOWBIT": "nosidecar"}):   # no index: not priced as one (the engine refuses it)
                plan = build_plan(self.model, context=64, available_memory=16 * GB, available_disk=16 * GB, gpus=[])
            self.assertNotIn("qwen38_int4_experts", plan["model"])
            os.environ["Q38_EXPERT_INT2"] = "1"
            # the int2 index of another format or still being written is not priced
            (self.model / "experts-int2g32" / "index.json").write_text(
                json.dumps(dict(geometry, format="colibri.qwen38.experts-int2g32", record_bytes=60, complete=False)))
            plan = build_plan(self.model, context=64, available_memory=16 * GB, available_disk=16 * GB, gpus=[])
            self.assertEqual(plan["model"]["per_cap_bytes"], 384)

    def test_qwen38_sidecar_only_checkpoint_prices_every_layer(self):
        # A checkpoint whose shards carry no routed experts, the sidecar being their only copy:
        # its layers come from the index. Priced by the shards' layers (none) the cap came out
        # 0 with the MTP head off, and with the head on it was the head's record alone.
        self.write_qwen38()
        write_shard(self.model / "model.safetensors",
                    [("model.embed_tokens.weight", 256, "BF16", [16, 8]),
                     ("model.layers.0.mlp.gate.weight", 1024, "BF16", [2, 256])])
        geometry = {"version": 1, "complete": True, "layers": 2, "experts": 2,
                    "hidden_size": 8, "moe_intermediate_size": 4, "record_bytes": 53}
        (self.model / "experts-vq2g32").mkdir()
        (self.model / "experts-vq2g32" / "index.json").write_text(
            json.dumps(dict(geometry, format="colibri.qwen38.experts-vq2g32")))
        with mock.patch.dict(os.environ, {"Q38_EXPERT_LOWBIT": "vq2g32", "Q38_MTP": "0"}):
            os.environ.pop("Q38_EXPERT_INT4", None)
            plan = build_plan(self.model, context=64, available_memory=16 * GB, available_disk=16 * GB, gpus=[])
        model = plan["model"]
        self.assertTrue(model["qwen38_int4_experts"])
        self.assertEqual((model["per_cap_bytes"], model["expert_bytes"]), (106, 212))
        self.assertEqual(plan["tiers"]["ram"]["cache_slots_per_layer"], 2)
        self.assertNotIn("RAM budget cannot hold one expert slot per sparse layer", plan["warnings"])

    def test_cli_emits_versioned_json(self):
        run = subprocess.run(cli_with_memory("plan", "--model", str(self.model), "--gpu", "none", "--json"),
                             text=True, capture_output=True, check=True)
        plan = json.loads(run.stdout)
        self.assertEqual(plan["version"], 2)
        self.assertEqual(plan["model"]["expert_count"], 2)

    def test_applies_plan_without_overriding_explicit_settings(self):
        gpus = [
            {"index": 0, "name": "a", "total_bytes": 12 * GB, "free_bytes": 10 * GB},
            {"index": 1, "name": "b", "total_bytes": 12 * GB, "free_bytes": 10 * GB},
        ]
        plan = build_plan(self.model, ram_gb=16, available_memory=32 * GB,
                          available_disk=1, gpus=gpus, cpu_sockets=2)
        env = environment_for_plan(plan, {"RAM_GB": "12", "PIN": "stats.txt",
                                               "COLI_GPUS": "1"})
        self.assertEqual(env["RAM_GB"], "12")
        self.assertEqual(env["COLI_CUDA"], "1")
        self.assertEqual(env["COLI_GPUS"], "1")
        # the plan's team: the physical cores, a hybrid CPU's performance cores
        self.assertEqual(env["OMP_NUM_THREADS"], str(plan["cpu"]["team_threads"]))
        self.assertEqual(env["COLI_OMP_TEAM_AUTO"], "1")   # ours, so the engine's team probe may lower it
        self.assertLessEqual(plan["cpu"]["team_threads"], plan["cpu"]["physical_cores"])
        # The plan must NOT set OMP_PROC_BIND / OMP_PLACES on any platform:
        # the engine's own hot-thread tuning owns affinity (it prefers
        # OMP_PROC_BIND=close for the back-to-back per-expert matmuls). Setting
        # spread + cores here ran before the engine's overwrite=0 setenv and so
        # won, collapsing the team to one CPU on some libgomp topologies (#325).
        self.assertNotIn("OMP_PROC_BIND", env)
        self.assertNotIn("OMP_PLACES", env)
        self.assertEqual(env["PIN_GB"], env["CUDA_EXPERT_GB"])
        # GLM's engine reads the plan's budget as it is: GB for all the cards
        self.assertEqual(env["CUDA_EXPERT_GB"], f"{plan['tiers']['vram']['budget_bytes'] / GB:.3f}")
        # the unit, at a size where GB and GiB differ; the user's number stays
        vram = dict(plan["tiers"]["vram"], budget_bytes=20 * GB)
        big = dict(plan, tiers=dict(plan["tiers"], vram=vram))
        self.assertEqual(environment_for_plan(big)["CUDA_EXPERT_GB"], "20.000")
        self.assertEqual(environment_for_plan(plan, {"CUDA_EXPERT_GB": "6"})["CUDA_EXPERT_GB"], "6")

        explicit_threads = environment_for_plan(plan, {"OMP_NUM_THREADS": "7",
                                                        "OMP_PROC_BIND": "close"})
        self.assertEqual(explicit_threads["OMP_NUM_THREADS"], "7")
        self.assertNotIn("COLI_OMP_TEAM_AUTO", explicit_threads)   # the user's: left alone
        self.assertEqual(explicit_threads["OMP_PROC_BIND"], "close")

        if sys.platform.startswith("linux"):
            self.assertEqual(env["COLI_NUMA"], "1")
            explicit_numa = environment_for_plan(plan, {"COLI_NUMA": "0"})
            self.assertEqual(explicit_numa["COLI_NUMA"], "0")

    def test_single_socket_plan_does_not_enable_numa(self):
        plan = build_plan(self.model, available_memory=16 * GB, available_disk=1,
                          gpus=[], physical_cpus=8, cpu_sockets=1)
        self.assertNotIn("COLI_NUMA", environment_for_plan(plan))

    def test_auto_tune_mtp_off_when_compute_bound(self):
        # Tiny model with 64 GB RAM and no GPU: all experts fit in RAM with no
        # warm tier, so the plan classifies as compute-bound.
        plan = build_plan(self.model, ram_gb=64, available_memory=64 * GB,
                          available_disk=100 * GB, gpus=[], physical_cpus=24,
                          cpu_sockets=2)
        # With such a small model fully in RAM and no GPU, bottleneck is compute
        self.assertEqual(plan["bottleneck_class"], "compute")
        self.assertIn("DRAFT", plan["tune"])
        self.assertEqual(plan["tune"]["DRAFT"]["value"], "0")
        env = environment_for_plan(plan)
        self.assertEqual(env["DRAFT"], "0")
        explicit = environment_for_plan(plan, {"DRAFT": "3"})
        self.assertEqual(explicit["DRAFT"], "3")

    def test_auto_tune_mtp_off_when_disk_low_hit(self):
        # Use a model large enough that 8 GB RAM can't hold all experts.
        big = tempfile.TemporaryDirectory()
        bigmodel = Path(big.name)
        (bigmodel / "config.json").write_text(json.dumps({
            "model_type": "glm_moe_dsa",
            "num_hidden_layers": 2, "n_routed_experts": 4,
            "kv_lora_rank": 4, "qk_rope_head_dim": 2,
            "qk_nope_head_dim": 3, "v_head_dim": 5, "num_attention_heads": 2,
        }))
        expert_size = 3 * GB  # each expert 3 GB → 12 GB total, won't fit in 8 GB budget
        write_shard(bigmodel / "out-00000.safetensors", [
            ("model.embed_tokens.weight", 100),
            ("model.layers.0.self_attn.q_a_proj.weight", 200),
        ])
        for i in range(4):
            write_shard(bigmodel / f"out-{i+1:05d}.safetensors", [
                (f"model.layers.1.mlp.experts.{i}.gate_proj.weight", expert_size),
            ])
        plan = build_plan(bigmodel, ram_gb=0, available_memory=4 * GB,
                          available_disk=100 * GB, gpus=[], physical_cpus=8,
                          cpu_sockets=1)
        big.cleanup()
        self.assertEqual(plan["bottleneck_class"], "disk")
        self.assertLess(plan["projected_hit_rate"], 0.90)
        self.assertEqual(plan["tune"]["DRAFT"]["value"], "0")

    def test_auto_tune_pipe_multi_gpu(self):
        gpus = [
            {"index": 0, "name": "a", "total_bytes": 32 * GB, "free_bytes": 30 * GB},
            {"index": 1, "name": "b", "total_bytes": 32 * GB, "free_bytes": 30 * GB},
        ]
        plan = build_plan(self.model, ram_gb=16, available_memory=32 * GB,
                          available_disk=1, gpus=gpus, cpu_sockets=2)
        self.assertEqual(plan["tune"]["COLI_CUDA_PIPE"]["value"], "2")
        env = environment_for_plan(plan)
        self.assertEqual(env["COLI_CUDA_PIPE"], "2")

    def test_auto_tune_pipe_single_gpu(self):
        gpus = [{"index": 0, "name": "a", "total_bytes": 12 * GB, "free_bytes": 10 * GB}]
        plan = build_plan(self.model, ram_gb=16, available_memory=32 * GB,
                          available_disk=1, gpus=gpus, cpu_sockets=1)
        self.assertEqual(plan["tune"]["COLI_CUDA_PIPE"]["value"], "1")

    def test_auto_tune_numa_hint_for_cpu_only(self):
        plan = build_plan(self.model, ram_gb=64, available_memory=64 * GB,
                          available_disk=1, gpus=[], physical_cpus=64, cpu_sockets=2)
        self.assertIn("_numa_hint", plan["tune"])
        self.assertIn("numactl", plan["tune"]["_numa_hint"])
        self.assertIn("auto-tune", format_plan(plan))

    def test_format_plan_shows_tune_and_hit_rate(self):
        plan = build_plan(self.model, ram_gb=64, available_memory=64 * GB,
                          available_disk=100 * GB, gpus=[], physical_cpus=24,
                          cpu_sockets=1)
        text = format_plan(plan)
        self.assertIn("hit", text)
        self.assertIn("auto-tune", text)
        self.assertIn("DRAFT", text)

    def test_cpu_binary_does_not_apply_gpu_tier(self):
        plan = build_plan(self.model, available_memory=16 * GB, available_disk=1,
                          gpus=[{"index": 0, "name": "a", "total_bytes": 8 * GB,
                                 "free_bytes": 8 * GB}])
        env = environment_for_plan(plan, cuda_enabled=False)
        self.assertIn("RAM_GB", env)
        self.assertNotIn("COLI_CUDA", env)
        disabled = environment_for_plan(plan, {"COLI_CUDA": "0"}, cuda_enabled=True)
        self.assertNotIn("COLI_GPU", disabled)
        self.assertNotIn("CUDA_EXPERT_GB", disabled)

    def test_rejects_unknown_policy_and_marks_experimental_policy(self):
        with self.assertRaisesRegex(ValueError, "unknown policy"):
            build_plan(self.model, available_memory=16 * GB, available_disk=1,
                       gpus=[], policy="fast-ish")
        plan = build_plan(self.model, available_memory=16 * GB, available_disk=1,
                          gpus=[], policy="experimental-fast")
        self.assertFalse(plan["policy"]["quality_preserving"])
        self.assertFalse(plan["policy"]["preserve_router"])

    def test_balanced_policy_enables_lossless_live_repin(self):
        plan = build_plan(self.model, available_memory=16 * GB, available_disk=1,
                          gpus=[], policy="balanced")
        env = environment_for_plan(plan)
        self.assertEqual(env["COLI_POLICY"], "balanced")
        self.assertEqual(env["REPIN"], "64")
        explicit = environment_for_plan(plan, {"REPIN": "0"})
        self.assertEqual(explicit["REPIN"], "0")

    def test_plan_explains_hot_warm_and_cold_placement(self):
        plan = build_plan(self.model, ram_gb=4, vram_gb=0,
                          available_memory=4 * GB, available_disk=1, gpus=[])
        self.assertEqual([item["target"] for item in plan["decisions"]],
                         ["VRAM", "RAM", "Disk"])
        self.assertIn("quality-preserving yes", format_plan(plan))
        self.assertIn("expected_bottleneck", plan)

    def test_disk_plan_requires_probe_and_recommends_measured_tuning(self):
        info = analyze_model(self.model)
        info.update(expert_bytes=40 * GB, typical_expert_bytes=1 * GB,
                    max_expert_bytes=1 * GB, per_cap_bytes=2 * GB)
        with mock.patch("resource_plan.ssd_probe_state",
                        return_value=("missing", None)), \
             mock.patch("resource_plan.analyze_model", return_value=info):
            plan = build_plan(self.model, ram_gb=4, available_memory=4 * GB,
                              available_disk=1, gpus=[])
        self.assertEqual([action["id"] for action in plan["next_actions"]],
                         ["measure-storage", "measure-residency"])
        self.assertEqual(plan["next_actions"][0]["priority"], "required")
        text = format_plan(plan)
        self.assertIn("next actions:", text)
        self.assertIn("coli tune --model <model>", text)
        action = plan["next_actions"][0]
        self.assertIn('iobench "<model-shard>" 19 64 8 1', action["command"])
        self.assertIn(action["command"], text)
        self.assertIn("existing model weight file of at least 38 MiB", text)

    def test_trusted_storage_probe_removes_probe_action(self):
        info = analyze_model(self.model)
        info.update(expert_bytes=40 * GB, typical_expert_bytes=1 * GB,
                    max_expert_bytes=1 * GB, per_cap_bytes=2 * GB)
        with mock.patch("resource_plan.ssd_probe_state",
                        return_value=("trusted", 7.5)), \
             mock.patch("resource_plan.analyze_model", return_value=info):
            plan = build_plan(self.model, ram_gb=4, available_memory=4 * GB,
                              available_disk=1, gpus=[])
        self.assertEqual([action["id"] for action in plan["next_actions"]],
                         ["measure-residency"])

    def test_resident_plan_recommends_kernel_measurement(self):
        plan = build_plan(self.model, ram_gb=64, available_memory=64 * GB,
                          available_disk=1, gpus=[])
        self.assertEqual(plan["bottleneck_class"], "compute")
        self.assertEqual(plan["next_actions"][0]["id"], "measure-kernels")


class VulkanPartialChainTest(unittest.TestCase):
    """The partial chain (docs/vulkan.md, "A partial chain"): resource_plan.vk_chain_fit
    predicts the engine's N with vkc_fit's rule from the device's budget, and the plan
    credits only the N layers' host copies."""

    CONFIG = {
        "architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4",
        "hidden_size": 128, "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 32,
        "q_lora_rank": 128, "qk_rope_head_dim": 16, "o_groups": 1, "o_lora_rank": 128,
        "sliding_window": 8, "index_n_heads": 2, "index_head_dim": 32, "index_topk": 2,
        "n_routed_experts": 4, "num_experts_per_tok": 2, "n_shared_experts": 1,
        "moe_intermediate_size": 128, "num_hash_layers": 1, "num_nextn_predict_layers": 1,
        "hc_mult": 2, "hc_sinkhorn_iters": 3, "vocab_size": 128, "max_position_embeddings": 128,
        "rms_norm_eps": 1e-06, "hc_eps": 1e-06, "routed_scaling_factor": 1.5, "swiglu_limit": 10.0,
        "rope_theta": 10000.0, "compress_rope_theta": 40000.0,
        "rope_scaling": {"type": "yarn", "factor": 1.0, "original_max_position_embeddings": 128,
                         "beta_fast": 32, "beta_slow": 1},
    }

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.model = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write_v4(self, ratios):
        """The tiny DeepSeek V4 fixture's geometry (tools/make_deepseek_v4_tiny.py) with
        len(ratios) layers: every tensor coli_v4_layer_plan names, and its experts."""
        c = dict(self.CONFIG, num_hidden_layers=len(ratios), compress_ratios=list(ratios) + [0])
        (self.model / "config.json").write_text(json.dumps(c))
        width = {"F8_E4M3": 1, "F8_E8M0": 1, "BF16": 2, "F32": 4, "I64": 8, "I8": 1}
        tensors = []

        def add(name, dtype, *shape):
            count = 1
            for n in shape:
                count *= n
            tensors.append((name, count * width[dtype], dtype, list(shape)))

        def fp8(name, rows, cols):
            add(name + ".weight", "F8_E4M3", rows, cols)
            add(name + ".scale", "F8_E8M0", -(-rows // 128), -(-cols // 128))
        add("embed.weight", "BF16", 128, 128)
        add("head.weight", "BF16", 128, 128)
        add("norm.weight", "BF16", 128)
        add("hc_head_fn", "F32", 2, 256)
        for i, r in enumerate(ratios):
            p = f"layers.{i}."
            add(p + "attn.attn_sink", "F32", 4)
            add(p + "attn.kv_norm.weight", "BF16", 32)
            add(p + "attn.q_norm.weight", "BF16", 128)
            for name, rows, cols in (("wkv", 32, 128), ("wo_a", 128, 128), ("wo_b", 128, 128),
                                     ("wq_a", 128, 128), ("wq_b", 128, 128)):
                fp8(p + "attn." + name, rows, cols)
            add(p + "attn_norm.weight", "BF16", 128)
            if r:
                proj = (2 if r == 4 else 1) * 32
                add(p + "attn.compressor.ape", "F32", r, proj)
                add(p + "attn.compressor.norm.weight", "BF16", 32)
                add(p + "attn.compressor.wgate.weight", "BF16", proj, 128)
                add(p + "attn.compressor.wkv.weight", "BF16", proj, 128)
            if r == 4:
                add(p + "attn.indexer.compressor.ape", "F32", 4, 64)
                add(p + "attn.indexer.compressor.norm.weight", "BF16", 32)
                add(p + "attn.indexer.compressor.wgate.weight", "BF16", 64, 128)
                add(p + "attn.indexer.compressor.wkv.weight", "BF16", 64, 128)
                add(p + "attn.indexer.weights_proj.weight", "BF16", 2, 128)
                fp8(p + "attn.indexer.wq_b", 64, 128)
            add(p + "ffn.gate.weight", "BF16", 4, 128)
            if i == 0:
                add(p + "ffn.gate.tid2eid", "I64", 128, 2)
            else:
                add(p + "ffn.gate.bias", "F32", 4)
            for name in ("w1", "w2", "w3"):
                fp8(p + "ffn.shared_experts." + name, 128, 128)
            add(p + "ffn_norm.weight", "BF16", 128)
            for site in ("attn", "ffn"):
                add(p + f"hc_{site}_base", "F32", 8)
                add(p + f"hc_{site}_fn", "F32", 8, 256)
                add(p + f"hc_{site}_scale", "F32", 3)
            for e in range(4):
                for name in ("w1", "w2", "w3"):
                    add(p + f"ffn.experts.{e}.{name}.scale", "F8_E8M0", 128, 4)
                    add(p + f"ffn.experts.{e}.{name}.weight", "I8", 128, 64)
        write_shard(self.model / "model.safetensors", tensors)
        return analyze_model(self.model)

    def test_deepseek_v4_plans_without_a_gpu_below_its_cuda_floor(self):
        """#1906: a Quadro P2000 (sm_61) was planned as GPU compute for V4, whose CUDA
        tier is built for sm_80 and newer by default."""
        self.write_v4([0, 4])

        def plan_with(cap):
            gpu = {"index": 0, "name": "Quadro P2000", "total_bytes": 5 * GB, "free_bytes": 5 * GB,
                   "unified_memory": False, "compute_cap": cap}
            return build_plan(self.model, ram_gb=16, available_memory=64 * GB, available_disk=1,
                              gpus=[gpu], physical_cpus=32, cpu_sockets=1)
        old = plan_with((6, 1))
        self.assertEqual(old["tiers"]["vram"]["budget_bytes"], 0)
        self.assertNotIn("GPU", old["expected_bottleneck"])
        self.assertTrue(any("sm_61" in w and "portable-pre-ampere" in w for w in old["warnings"]))
        new = plan_with((8, 6))
        self.assertGreater(new["tiers"]["vram"]["budget_bytes"], 0)
        self.assertFalse(any("sm_86" in w for w in new["warnings"]))

    def test_deepseek_v4_layout_is_the_engines(self):
        # The numbers the engine printed for tools/make_deepseek_v4_tiny.py's fixture on
        # Lavapipe ("[VK] deepseek_v4 chain fit: ... the engine's 1891840 B ..., layers
        # 159720 278760 192104 B"): the same per-layer bytes and fixed bytes here.
        from resource_plan import vk_chain_fit, vk_fit_pools
        info = self.write_v4([0, 4, 8])
        env = {"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1"}
        fit = vk_chain_fit(info, "deepseek_v4", env, {"type": "cpu", "budget_bytes": 64 * GB})
        self.assertEqual(fit["layers"], [159720, 278760, 192104])
        self.assertEqual(fit["fixed"] - vk_fit_pools(0), 1891840)
        self.assertEqual(fit["n"], 3)
        # COLI_VK_CHAIN_ROWS lowers the chunk the fit counts (the window rings, the scratch)
        small = vk_chain_fit(info, "deepseek_v4", dict(env, COLI_VK_CHAIN_ROWS="3"), {"type": "cpu", "budget_bytes": 64 * GB})
        self.assertLess(small["fixed"], fit["fixed"])
        self.assertTrue(all(a < b for a, b in zip(small["layers"], fit["layers"])))

    def test_n_follows_the_engines_rule(self):
        from resource_plan import VkChainLayout, vk_chain_fit, vk_fit_pools
        MiB, GiB = 1 << 20, 1 << 30
        layout = VkChainLayout([100 * MiB, 200 * MiB, 300 * MiB, 400 * MiB], 50 * MiB, 70 * MiB)
        on = {"COLI_VULKAN": "1"}
        pools = vk_fit_pools(0)
        fixed = 50 * MiB + pools
        with mock.patch.dict("resource_plan._VK_CHAIN_LAYOUT", {"deepseek_v4": lambda info, env, vk: layout}):
            def fit(free, env=on, kind="discrete", heaps=()):
                return vk_chain_fit({}, "deepseek_v4", env, {"type": kind, "budget_bytes": free,
                                                             "heaps": list(heaps)})
            room = GiB + fixed   # free = reserve + fixed + what the layers may take
            self.assertEqual((fit(room + 1000 * MiB + 70 * MiB)["n"], fit(room + 1000 * MiB + 70 * MiB)["tail"]), (4, True))
            self.assertEqual((fit(room + 1000 * MiB)["n"], fit(room + 1000 * MiB)["tail"]), (4, False))
            self.assertEqual(fit(room + 1000 * MiB - 1)["n"], 3)
            self.assertEqual(fit(room + 600 * MiB)["n"], 3)
            self.assertEqual(fit(room + 300 * MiB - 1)["n"], 1)
            self.assertEqual(fit(room + 99 * MiB)["n"], 0)
            self.assertEqual(fit(GiB // 2)["n"], 0)
            # the heaps' usage is taken off the budget, as coli_vk_free_bytes does
            self.assertEqual(fit(room + 600 * MiB, heaps=[{"device_local": True, "usage": 300 * MiB}])["n"], 2)
            # the reserve is COLI_VK_TIER_RESERVE_GB
            self.assertEqual(fit(fixed + 600 * MiB, dict(on, COLI_VK_TIER_RESERVE_GB="0"))["n"], 3)
            # COLI_VK_CHAIN_LAYERS forces N, capped at L; the tail goes up with every layer
            for want, n, tail in (("2", 2, False), ("0", 0, False), ("9", 4, True), ("auto", 3, False)):
                got = fit(room + 600 * MiB, dict(on, COLI_VK_CHAIN_LAYERS=want))
                self.assertEqual((got["n"], got["tail"], got["forced"]), (n, tail, want != "auto"))
            # COLI_VK_DEVICE_CAP_MB: the device is the cap, with small pool blocks
            cap = 2 * GiB
            capped = fit(64 * GiB, dict(on, COLI_VK_DEVICE_CAP_MB=str(cap // MiB)))
            self.assertEqual(capped["free"], cap)
            self.assertLess(capped["fixed"], fixed)
            self.assertEqual(capped["n"], 3)
            # no chain, no fit: the plan as before
            self.assertIsNone(fit(64 * GiB, dict(on, COLI_VK_CHAIN="0")))
            self.assertIsNone(fit(64 * GiB, {}))

    def test_device_only_credits_the_layers_on_the_device(self):
        from resource_plan import vk_chain_fit, vk_fit_pools
        info = self.write_v4([0, 4, 8, 0, 0, 4])
        kwargs = dict(context=64, ram_gb=4, available_memory=16 * GB, available_disk=16 * GB, gpus=[])
        on = {"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1", "COLI_VK_DENSE_HOST": "0",
              "COLI_VK_TIER_RESERVE_GB": "0"}
        layers = vk_chain_fit(info, "deepseek_v4", on, {"type": "discrete", "budget_bytes": 64 * GB})["layers"]
        # what the device can drop for the first k layers: fp8 matrices and the compressors'
        # bf16 projections (coli_v4_dense_device_only_tensor)
        def droppable(k):
            total = 0
            for t in info["dense_tensors"]:
                parts = t["name"].split(".")
                if parts[0] != "layers" or int(parts[1]) >= k or len(t["shape"]) != 2:
                    continue
                if t["dtype"] == "F8_E4M3" or (t["dtype"] == "BF16" and t["name"].endswith(
                        ("compressor.wkv.weight", "compressor.wgate.weight"))):
                    total += t["size"]
            return total
        full = build_plan(self.model, env=on, vulkan={"type": "discrete", "budget_bytes": 64 * GB}, **kwargs)
        self.assertEqual(full["tiers"]["ram"]["dense_on_device_bytes"], droppable(6))
        self.assertEqual(full["tiers"]["ram"]["vk_chain_layers"]["on_device"], 6)
        for k in (1, 3, 5):
            free = vk_fit_pools(0) + vk_chain_fit(info, "deepseek_v4", on, {"type": "discrete", "budget_bytes": 64 * GB})["fixed"] \
                - vk_fit_pools(0) + sum(layers[:k]) + layers[k] // 2
            device = {"type": "discrete", "budget_bytes": free}
            with self.subTest(k=k):
                plan = build_plan(self.model, env=on, vulkan=device, **kwargs)
                ram = plan["tiers"]["ram"]
                self.assertEqual(ram["vk_chain_layers"]["on_device"], k)
                self.assertEqual(ram["dense_on_device_bytes"], droppable(k))
                self.assertEqual(full["tiers"]["ram"]["dense_bytes"] + droppable(6) - droppable(k), ram["dense_bytes"])
                self.assertIn(f"the first {k} of 6 layers", format_plan(plan))
                # forced, the same credit
                forced = build_plan(self.model, env=dict(on, COLI_VK_CHAIN_LAYERS=str(k)),
                                    vulkan={"type": "discrete", "budget_bytes": 64 * GB}, **kwargs)
                self.assertEqual(forced["tiers"]["ram"]["dense_on_device_bytes"], droppable(k))
        # no layer fits: nothing on the device, the host copies stay
        none = build_plan(self.model, env=on, vulkan={"type": "discrete", "budget_bytes": 1 << 20}, **kwargs)
        self.assertEqual(none["tiers"]["ram"]["dense_on_device_bytes"], 0)
        self.assertEqual(none["tiers"]["ram"]["vk_chain_layers"]["on_device"], 0)
        # host copies kept: no credit whatever N
        kept = build_plan(self.model, env=dict(on, COLI_VK_DENSE_HOST="1", COLI_VK_CHAIN_LAYERS="3"),
                          vulkan={"type": "discrete", "budget_bytes": 64 * GB}, **kwargs)
        self.assertEqual(kept["tiers"]["ram"]["dense_on_device_bytes"], 0)
        # an integrated GPU's device copy (physical RAM, priced once) is the N layers' alone
        igpu = {"type": "integrated", "budget_bytes": 64 * GB}
        two = build_plan(self.model, env=dict(on, COLI_VK_CHAIN_LAYERS="2"), vulkan=igpu, **kwargs)["tiers"]["ram"]
        every = build_plan(self.model, env=on, vulkan=igpu, **kwargs)["tiers"]["ram"]
        self.assertEqual(two["dense_on_device_bytes"], droppable(2))
        self.assertEqual(every["dense_on_device_bytes"], droppable(6))
        self.assertGreaterEqual(two["shared_device_dense_bytes"], droppable(2))
        self.assertLess(two["shared_device_dense_bytes"], every["shared_device_dense_bytes"])


class VulkanPartialChainQwenOlmoeTest(unittest.TestCase):
    """The partial chain's layouts of qwen36 and olmoe (_VK_CHAIN_LAYOUT): each layer's
    device bytes, the fixed bytes and the head as their engines' fit lines printed them
    for the tiny fixtures on Lavapipe, and the plan's credit for the first N layers."""

    LAYERS = ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.model = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write_qwen36(self, inter=32):
        """tools/make_qwen36_tiny.py's default geometry as tools/convert_qwen36.py writes
        it (--inter sets the routed and shared experts' width): 8 layers, attention at 3
        and 7, 8 experts, a shared expert with its gate, f16 dense tensors."""
        c = {"architectures": ["Qwen3_5MoeForCausalLM"], "model_type": "qwen3_5_moe_text", "head_dim": 16,
             "hidden_size": 64, "intermediate_size": 128, "layer_types": self.LAYERS, "linear_conv_kernel_dim": 4,
             "linear_key_head_dim": 8, "linear_num_key_heads": 4, "linear_num_value_heads": 8,
             "linear_value_head_dim": 8, "moe_intermediate_size": inter, "num_attention_heads": 4, "num_experts": 8,
             "num_experts_per_tok": 2, "num_hidden_layers": 8, "num_key_value_heads": 2,
             "partial_rotary_factor": 0.25, "shared_expert_intermediate_size": inter, "vocab_size": 320}
        meta = {"hidden": 64, "n_layers": 8, "layer_types": self.LAYERS, "num_experts": 8, "topk": 2,
                "moe_inter": inter, "shared_inter": inter, "partial_rotary_factor": 0.25, "q_heads": 4,
                "kv_heads": 2, "q_head_dim": 32, "k_head_dim": 16, "v_head_dim": 16, "o_in": 64, "head_dim": 16,
                "dn_vheads": 8, "dn_kheads": 4, "dn_kdim": 8, "dn_vdim": 8, "dn_convk": 4, "dn_conv_dim": 128}
        (self.model / "config.json").write_text(json.dumps(c))
        (self.model / "qwen36_meta.json").write_text(json.dumps(meta))
        tensors = []

        def add(name, dtype, *shape):
            count = 1
            for n in shape:
                count *= n
            tensors.append((name, count * {"F16": 2, "F32": 4, "I8": 1}[dtype], dtype, list(shape)))
        add("model.embed_tokens.weight", "F16", 320, 64)
        add("lm_head.weight", "F16", 320, 64)
        add("model.norm.weight", "F16", 64)
        for i, kind in enumerate(self.LAYERS):
            p = f"model.layers.{i}."
            add(p + "input_layernorm.weight", "F16", 64)
            add(p + "post_attention_layernorm.weight", "F16", 64)
            if kind == "full_attention":
                for name, rows in (("q_proj", 128), ("k_proj", 32), ("v_proj", 32)):
                    add(p + f"self_attn.{name}.weight", "F16", rows, 64)
                add(p + "self_attn.o_proj.weight", "F16", 64, 64)
                add(p + "self_attn.q_norm.weight", "F16", 16)
                add(p + "self_attn.k_norm.weight", "F16", 16)
            else:
                add(p + "linear_attn.A_log", "F16", 8)
                add(p + "linear_attn.dt_bias", "F16", 8)
                add(p + "linear_attn.conv1d.weight", "F16", 128, 1, 4)
                add(p + "linear_attn.in_proj_a.weight", "F16", 8, 64)
                add(p + "linear_attn.in_proj_b.weight", "F16", 8, 64)
                add(p + "linear_attn.in_proj_qkv.weight", "F16", 128, 64)
                add(p + "linear_attn.in_proj_z.weight", "F16", 64, 64)
                add(p + "linear_attn.norm.weight", "F16", 8)
                add(p + "linear_attn.out_proj.weight", "F16", 64, 64)
            add(p + "mlp.gate.weight", "F16", 8, 64)
            add(p + "mlp.shared_expert.gate_proj.weight", "F16", inter, 64)
            add(p + "mlp.shared_expert.up_proj.weight", "F16", inter, 64)
            add(p + "mlp.shared_expert.down_proj.weight", "F16", 64, inter)
            add(p + "mlp.shared_expert_gate.weight", "F16", 1, 64)
            for e in range(8):
                add(p + f"mlp.experts.{e}.merged_weight", "I8", 3 * inter * 64)
                add(p + f"mlp.experts.{e}.qs", "F32", 2 * inter + 64)
        write_shard(self.model / "model.safetensors", tensors)
        return analyze_model(self.model)

    def write_olmoe(self, f32_fill=NOT_BF16):
        """tools/make_olmoe_tiny.py's geometry as tools/convert_olmoe_merged.py writes it."""
        c = {"architectures": ["OlmoeForCausalLM"], "model_type": "olmoe", "hidden_size": 64,
             "intermediate_size": 32, "num_attention_heads": 4, "num_key_value_heads": 4, "num_experts": 8,
             "num_experts_per_tok": 2, "num_hidden_layers": 4, "vocab_size": 128, "norm_topk_prob": True}
        (self.model / "config.json").write_text(json.dumps(c))
        tensors = [("model.embed_tokens.weight", 128 * 64 * 4, "F32", [128, 64]),
                   ("lm_head.weight", 128 * 64 * 4, "F32", [128, 64]), ("model.norm.weight", 256, "F32", [64])]
        for i in range(4):
            p = f"model.layers.{i}."
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                tensors.append((p + f"self_attn.{name}.weight", 64 * 64 * 4, "F32", [64, 64]))
            for name in ("q_norm", "k_norm"):
                tensors.append((p + f"self_attn.{name}.weight", 256, "F32", [64]))
            for name in ("input_layernorm", "post_attention_layernorm"):
                tensors.append((p + f"{name}.weight", 256, "F32", [64]))
            tensors.append((p + "mlp.gate.weight", 8 * 64 * 4, "F32", [8, 64]))
            for e in range(8):
                tensors.append((p + f"mlp.experts.{e}.merged_weight", 3 * 32 * 64, "I8", [3 * 32 * 64]))
                tensors.append((p + f"mlp.experts.{e}.qs", (2 * 32 + 64) * 4, "F32", [2 * 32 + 64]))
        write_shard(self.model / "model.safetensors", tensors, f32_fill=f32_fill)
        return analyze_model(self.model)

    def test_qwen36_dense_weights_priced_as_the_engine_holds_them(self):
        # qwen36.c's int8 trunk: load_tq's matrices as int8 rows and a float32 scale a row,
        # the vectors and the small matrices (in_proj_a/b, conv taps, the shared expert's
        # gate) in float32, the embedding read in place; the fixture is F16
        import resource_plan
        on_linux = mock.patch.object(resource_plan.sys, "platform", "linux")   # macOS keeps the old pricing (below)
        on_linux.start()
        self.addCleanup(on_linux.stop)
        info = self.write_qwen36()
        attention = (8192 + 512) + 2 * (2048 + 128) + (4096 + 256) + 2 * 16 * 4   # q, k, v, o, q/k norms
        deltanet = (2 * 8 + 512 + 2 * 512 + 8) * 4 + (8192 + 512) + 2 * (4096 + 256)   # vectors, taps, a/b; qkv, z, out
        mlp = (512 + 32) + 2 * (2048 + 128) + (2048 + 256) + 64 * 4   # router, shared gate/up/down, its gate
        held = (20480 + 1280) + 64 * 4 + 8 * 2 * 64 * 4 + 2 * attention + 6 * deltanet + 8 * mlp
        kwargs = dict(context=64, available_memory=16 * GB, available_disk=16 * GB, gpus=[])
        cpu = build_plan(self.model, env={}, **kwargs)
        self.assertEqual(cpu["model"]["dense_bytes"], held)
        self.assertEqual(cpu["model"]["embed_bytes"], 0)
        self.assertLess(held, info["dense_disk_bytes"])
        # a Vulkan run keeps the float32 table; another trunk keeps the checkpoint's bytes
        vk = build_plan(self.model, env={"COLI_VULKAN": "1", "COLI_VK_DENSE_HOST": "1"}, **kwargs)
        self.assertEqual(vk["model"]["embed_bytes"], 320 * 64 * 4)
        for env in ({"COLI_DENSE_I8": "0"}, {"COLI_DENSE_BITS": "16"}, {"COLI_KEEP_F32": "1"}):
            with self.subTest(env=env):
                self.assertEqual(build_plan(self.model, env=env, **kwargs)["model"]["dense_bytes"],
                                 info["dense_bytes"])
        # the Metal graph reads the checkpoint's dense weights in place: macOS keeps the checkpoint's bytes
        with mock.patch.object(resource_plan.sys, "platform", "darwin"):
            self.assertEqual(build_plan(self.model, env={}, **kwargs)["model"]["dense_bytes"], info["dense_bytes"])
        # what the held bytes give back goes to the experts' cache
        f32 = build_plan(self.model, env={"COLI_DENSE_I8": "0"}, **kwargs)
        self.assertEqual(cpu["tiers"]["ram"]["expert_cache_bytes"] - f32["tiers"]["ram"]["expert_cache_bytes"],
                         info["dense_bytes"] - held)

    def test_qwen36_kv_priced_as_float16_unless_q36_kv_f32(self):
        # kv16.h: K and V as float16 by default; the default context keeps its float32 steps where
        # CUDA runs the model (#2900), and counts the halves elsewhere (#3436)
        self.write_qwen36()
        kwargs = dict(context=4096, available_memory=16 * GB, available_disk=16 * GB, gpus=[])
        half = build_plan(self.model, env={}, **kwargs)["tiers"]["ram"]
        full = build_plan(self.model, env={"Q36_KV": "f32"}, **kwargs)["tiers"]["ram"]
        self.assertEqual(2 * half["sequence_state_bytes"], full["sequence_state_bytes"])
        self.assertEqual(full["runtime_bytes"] - half["runtime_bytes"], half["sequence_state_bytes"])
        for avail in (8 * GB, 32 * GB):
            self.assertEqual(chat_context(self.model, env={"COLI_CUDA": "1"}, available=avail),
                             chat_context(self.model, env={"Q36_KV": "f32"}, available=avail))
            self.assertGreaterEqual(chat_context(self.model, env={}, available=avail)[0] or 0,
                                    chat_context(self.model, env={"Q36_KV": "f32"}, available=avail)[0] or 0)

    def test_cuda_plan_leaves_qwen36_tier_to_size_each_card(self):
        # qwen36_tier.c reads CUDA_EXPERT_GB as GiB for each card: the plan's GB
        # for both cards would give each of them the total
        self.write_qwen36()
        gpus = [{"index": i, "name": "card", "total_bytes": 24 * GB, "free_bytes": 22 * GB} for i in (0, 1)]
        plan = build_plan(self.model, context=64, available_memory=16 * GB,
                          available_disk=16 * GB, gpus=gpus)
        self.assertGreater(plan["tiers"]["vram"]["budget_bytes"], 0)
        env = environment_for_plan(plan)
        self.assertEqual(env["COLI_CUDA"], "1")
        self.assertEqual(env["COLI_GPUS"], "0,1")
        self.assertNotIn("CUDA_EXPERT_GB", env)

    def test_olmoe_matrices_that_are_bf16_go_up_as_bf16(self):
        """backend_vulkan.c coli_vk_f32_fmt: an f32 matrix whose every value is a bf16
        widened goes up as bf16, fmt 11 (#2040), and the plan counts it so; zeros are,
        the fixture's 1.0000001 is not. q, k, v, o and the router save half their rows,
        lm_head is the tail at bf16."""
        from resource_plan import _VK_CHAIN_LAYOUT, vk_tensor_bytes
        cpu = {"type": "cpu", "budget_bytes": 64 * GB}
        on = {"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1"}
        info = self.write_olmoe(f32_fill=None)
        got = _VK_CHAIN_LAYOUT["olmoe"](info, on, cpu)
        saved = (4 * (vk_tensor_bytes(10, 64, 64) - vk_tensor_bytes(11, 64, 64)) +
                 vk_tensor_bytes(10, 64, 8) - vk_tensor_bytes(11, 64, 8))
        self.assertEqual((got.layers, got.tail), ([168192 - saved] * 4, vk_tensor_bytes(11, 64, 128)))

    def test_half_fmt_reads_the_dtype_and_the_values(self):
        """backend_vulkan.c coli_vk_f32_fmt's rule from the checkpoint: bf16 (11) when every
        value is a bf16, f16 (14) when every value is an f16, f32 (None) otherwise; a BF16
        or F16 tensor from its header, an F32 one from its values."""
        from resource_plan import _half_fmt
        values = {"bf16": struct.pack("<4f", 1.0, -2.5, 0.0, 3.0),
                  "f16": struct.pack("<4f", 1.0, 999 / 1024, 2.0 ** -20, -65504.0),
                  "f32": struct.pack("<4f", 1.0, -2.5, 0.0, 1.0000001),
                  "big": struct.pack("<4f", 1.0, 999 / 1024, 0.0, 70000.0)}
        header, blob = {}, b""
        for name, data in values.items():
            header[f"{name}.weight"] = {"dtype": "F32", "shape": [4],
                                        "data_offsets": [len(blob), len(blob) + len(data)]}
            blob += data
        for name, dtype in (("half", "BF16"), ("fp16", "F16"), ("fp8", "F8_E4M3")):
            header[f"{name}.weight"] = {"dtype": dtype, "shape": [4], "data_offsets": [len(blob), len(blob) + 8]}
            blob += b"\1" * 8
        raw = json.dumps(header).encode()
        (self.model / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + blob)
        info = {"path": str(self.model),
                "dense_tensors": [{"name": n, "dtype": h["dtype"]} for n, h in header.items()]}
        self.assertEqual([_half_fmt(info, f"{n}.weight") for n in ("bf16", "f16", "f32", "big")],
                         [11, 14, None, None])
        self.assertEqual([_half_fmt(info, f"{n}.weight") for n in ("half", "fp16", "fp8", "missing")],
                         [11, 14, None, None])   # from the header alone

    def test_layouts_are_the_engines(self):
        # "[VK] qwen36 chain fit: ... fixed X B (the engine's E B, ...), tail T B, layers ..." and
        # olmoe's, printed on Lavapipe for the tiny fixtures in each dense format
        from resource_plan import _VK_CHAIN_LAYOUT
        cpu = {"type": "cpu", "budget_bytes": 64 * GB}
        on = {"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1"}
        attn = [3, 7]
        def q36(lin, full):
            return [full if i in attn else lin for i in range(8)]
        info = self.write_qwen36()
        for env, fixed, tail, layers in (({"COLI_DENSE_I8": "0"}, 1448960, 82176, q36(105056, 144512)),
                                         ({}, 1448960, 21760, q36(36192, 75648)),
                                         ({"COLI_DENSE_BITS": "16"}, 1448960, 41216, q36(58976, 98432)),
                                         ({"COLI_DENSE_I8": "0", "COLI_VK_CHAIN_ROWS": "3"}, 20480, 82176, q36(105056, 144512))):
            with self.subTest(engine="qwen36", env=env):
                got = _VK_CHAIN_LAYOUT["qwen36"](info, dict(on, **env), cpu)
                self.assertEqual((got.layers, got.fixed, got.tail), (layers, fixed, tail))
        # COLI_DENSE_BITS=4 on the --inter 64 fixture: int4 in groups of 64
        self.tmp.cleanup(); self.tmp = tempfile.TemporaryDirectory(); self.model = Path(self.tmp.name)
        got = _VK_CHAIN_LAYOUT["qwen36"](self.write_qwen36(inter=64), dict(on, COLI_DENSE_BITS="4"), cpu)
        self.assertEqual((got.layers, got.fixed, got.tail), (q36(27744, 67200), 1547264, 11520))
        self.tmp.cleanup(); self.tmp = tempfile.TemporaryDirectory(); self.model = Path(self.tmp.name)
        info = self.write_olmoe()
        for env, fixed in (({}, 886016), ({"PILOT": "1", "COLI_VK_CHAIN_ROWS": "3"}, 12800)):
            with self.subTest(engine="olmoe", env=env):
                got = _VK_CHAIN_LAYOUT["olmoe"](info, dict(on, **env), cpu)
                self.assertEqual((got.layers, got.fixed, got.tail), ([168192] * 4, fixed, 33024))

    def test_device_only_credits_the_layers_on_the_device(self):
        from resource_plan import vk_chain_fit, vk_fit_pools
        kwargs = dict(context=64, ram_gb=4, available_memory=16 * GB, available_disk=16 * GB, gpus=[])
        for engine, write, L in (("qwen36", self.write_qwen36, 8), ("olmoe", self.write_olmoe, 4)):
            with self.subTest(engine=engine):
                self.tmp.cleanup(); self.tmp = tempfile.TemporaryDirectory(); self.model = Path(self.tmp.name)
                info = write()
                on = {"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1", "COLI_VK_DENSE_HOST": "0",
                      "COLI_VK_TIER_RESERVE_GB": "0", "COLI_DENSE_I8": "0"}
                fit = vk_chain_fit(info, engine, on, {"type": "discrete", "budget_bytes": 64 * GB})
                self.assertEqual(fit["n"], L)
                # what each engine drops: the chain's matrices of the first k layers (not the
                # DeltaNet's a/b rows, the shared expert's gate, norms or the head)
                def released(k):
                    plan = build_plan(self.model, env=dict(on, COLI_VK_CHAIN_LAYERS=str(k)),
                                      vulkan={"type": "discrete", "budget_bytes": 64 * GB}, **kwargs)
                    return plan["tiers"]["ram"]["dense_on_device_bytes"]
                per = released(1)
                self.assertGreater(per, 0)
                self.assertEqual(released(0), 0)
                for k in range(1, L):
                    free = fit["fixed"] + sum(fit["layers"][:k]) + fit["layers"][k] // 2
                    plan = build_plan(self.model, env=on, vulkan={"type": "discrete", "budget_bytes": free}, **kwargs)
                    ram = plan["tiers"]["ram"]
                    self.assertEqual(ram["vk_chain_layers"]["on_device"], k)
                    self.assertEqual(ram["dense_on_device_bytes"], released(k))
                    self.assertIn(f"the first {k} of {L} layers", format_plan(plan))
                # every layer but no room for the head: the layers' copies alone; with room
                # for it (or every layer forced) the head's copy goes too
                from resource_plan import _VK_CHAIN_LAYOUT
                tail = _VK_CHAIN_LAYOUT[engine](info, on, {"type": "discrete"}).tail
                free = fit["fixed"] + sum(fit["layers"]) + tail // 2
                no_head = build_plan(self.model, env=on, vulkan={"type": "discrete", "budget_bytes": free}, **kwargs)
                full = build_plan(self.model, env=on, vulkan={"type": "discrete", "budget_bytes": 64 * GB}, **kwargs)
                self.assertEqual((no_head["tiers"]["ram"]["vk_chain_layers"]["on_device"],
                                  no_head["tiers"]["ram"]["vk_chain_layers"]["tail"]), (L, False))
                self.assertEqual(full["tiers"]["ram"]["vk_chain_layers"]["tail"], True)
                self.assertLess(no_head["tiers"]["ram"]["dense_on_device_bytes"],
                                full["tiers"]["ram"]["dense_on_device_bytes"])
                self.assertEqual(full["tiers"]["ram"]["dense_on_device_bytes"], released(L))


class Qwen38PartialChainTest(unittest.TestCase):
    """qwen38 on the partial chain: resource_plan's layout (_q38_chain_layout) is the
    engine's fit (q38c_fit_layer, q38c_fit_fixed, q38c_fit_tail in qwen38_chain.h), and
    the plan credits the first N layers' host copies only."""

    # tools/make_qwen38_tiny.py's geometry (the config it writes, the fields the engine reads)
    CONFIG = {
        "architectures": ["Qwen4ExpForCausalLM"], "model_type": "qwen4_exp_text",
        "attention_bias": False, "hidden_act": "silu", "output_gate_type": "sigmoid",
        "tie_word_embeddings": False, "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
        "hidden_size": 32, "num_hidden_layers": 4, "vocab_size": 64, "max_position_embeddings": 128,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "rms_norm_eps": 1e-06,
        "partial_rotary_factor": 0.5,
        "rope_parameters": {"partial_rotary_factor": 0.5, "rope_theta": 10000.0, "rope_type": "default"},
        "layer_types": ["linear_attention", "qwen_sparse_attention", "linear_attention", "qwen_sparse_attention"],
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 4, "linear_num_key_heads": 2,
        "linear_num_value_heads": 4, "linear_value_head_dim": 4,
        "hc_count": 4, "hc_lowrank": 8, "ngram_size": 3, "heads_per_ngram": 2, "ngram_vocab_size_base": 31,
        "make_ngram_vocab_size_divisible_by": 4, "split_ngram_parts": 2, "ple_layer_ids": [1],
        "ple_embed_dim": 32, "ple_conv_kernel_size": 4, "indexer_n_heads": 2, "indexer_kv_heads": 1,
        "indexer_head_dim": 4, "indexer_budget": 4, "indexer_compress_ratio": 2, "num_experts": 4,
        "num_experts_per_tok": 2, "moe_intermediate_size": 8, "shared_expert_intermediate_size": 8,
        "norm_topk_prob": True,
    }

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.model = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write_q38(self, ple_layer=1):
        """Every tensor of the tiny fixture (BF16), the PLE at ple_layer (one-based)."""
        c = dict(self.CONFIG, ple_layer_ids=[ple_layer])
        (self.model / "config.json").write_text(json.dumps(c))
        H, W, R, V = 32, 128, 8, 64
        tensors = []

        def add(name, *shape):
            count = 1
            for n in shape:
                count *= n
            tensors.append((name, 2 * count, "BF16", list(shape)))
        add("lm_head.weight", V, H)
        add("model.embed_tokens.weight", V, H)
        add("model.hyper_connection_mixer.hc_norm.weight", W)
        add("model.hyper_connection_mixer.input_mix_weight_down.weight", R, W)
        add("model.hyper_connection_mixer.input_mix_weight_up.weight", W, R)
        for i, kind in enumerate(c["layer_types"]):
            p = f"model.layers.{i}."
            for block in ("attn", "mlp"):
                add(p + block + "_hyper_connection.block_inject_weight.weight", 4, W)
                add(p + block + "_hyper_connection.hc_norm.weight", W)
                add(p + block + "_hyper_connection.input_mix_weight_down.weight", R, W)
                add(p + block + "_hyper_connection.input_mix_weight_up.weight", W, R)
            if kind == "linear_attention":
                add(p + "linear_attn.A_log", 4)
                add(p + "linear_attn.conv1d.weight", 32, 1, 4)
                add(p + "linear_attn.dt_bias", 4)
                add(p + "linear_attn.in_proj_a.weight", 4, H)
                add(p + "linear_attn.in_proj_b.weight", 4, H)
                add(p + "linear_attn.in_proj_qkv.weight", 32, H)
                add(p + "linear_attn.in_proj_z.weight", 16, H)
                add(p + "linear_attn.norm.weight", 4)
                add(p + "linear_attn.out_proj.weight", H, 16)
            else:
                add(p + "self_attn.indexer.index_qk_proj.weight", 12, H)
                add(p + "self_attn.indexer.k_layernorm.weight", 4)
                add(p + "self_attn.indexer.q_layernorm.weight", 4)
                add(p + "self_attn.k_norm.weight", 8)
                add(p + "self_attn.k_proj.weight", 16, H)
                add(p + "self_attn.o_proj.weight", H, H)
                add(p + "self_attn.q_norm.weight", 8)
                add(p + "self_attn.q_proj.weight", 64, H)
                add(p + "self_attn.v_proj.weight", 16, H)
            add(p + "mlp.gate.weight", 4, H)
            add(p + "mlp.shared_expert.down_proj.weight", H, 8)
            add(p + "mlp.shared_expert.gate_proj.weight", 8, H)
            add(p + "mlp.shared_expert.up_proj.weight", 8, H)
            add(p + "mlp.shared_expert_gate.weight", 1, H)
            for e in range(4):
                add(p + f"mlp.experts.{e}.down_proj.weight", H, 8)
                add(p + f"mlp.experts.{e}.gate_proj.weight", 8, H)
                add(p + f"mlp.experts.{e}.up_proj.weight", 8, H)
            if i == ple_layer - 1:
                add(p + "ple.conv1d.weight", W, 1, 4)
                add(p + "ple.key_proj.weight", W, 32)
                for norm in ("norm_conv", "norm_key", "norm_query"):
                    add(p + f"ple.{norm}.weight", W)
                add(p + "ple.ple_embedding.ngram_embedding.shard_0.weight", 76, 8)
                add(p + "ple.ple_embedding.ngram_embedding.shard_1.weight", 76, 8)
                add(p + "ple.value_proj.weight", H, 32)
        write_shard(self.model / "model.safetensors", tensors)
        return analyze_model(self.model)

    def test_qwen38_layout_is_the_engines(self):
        # The numbers qwen38 printed for these geometries on Lavapipe ("[VK] qwen38 chain
        # fit: ... the engine's 1528848 B ..., tail 8960 B, layers 47664 92768 24112 92768 B";
        # 1529872 before the QSA scores went to one float a block a row, #2116):
        # bf16 by default, the int8 trunk (Q38_TRUNK_MIN_KB=0), f32, the PLE at layer 2, and
        # the MTP head's matrices in the tail.
        from resource_plan import vk_chain_fit, vk_fit_pools
        on = {"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1"}
        device = {"type": "cpu", "budget_bytes": 64 * GB}
        cases = (
            (1, {}, [47664, 92768, 24112, 92768], 8960),
            (1, {"Q38_TRUNK_MIN_KB": "0"}, [40240, 83040, 16688, 83040], 6912),
            (1, {"Q38_TRUNK_CPU_INT8": "0", "Q38_NATIVE_BF16": "0"}, [74544, 113760, 40752, 113760], 17152),
            (3, {}, [24112, 92768, 47664, 92768], 8960),
        )
        for ple, env, layers, tail in cases:
            with self.subTest(ple=ple, env=env):
                info = self.write_q38(ple)
                fit = vk_chain_fit(info, "qwen38", dict(on, **env), device)
                self.assertEqual(fit["layers"], layers)
                self.assertEqual(fit["fixed"] - vk_fit_pools(0), 1528848)
                self.assertEqual(fit["n"], 4)
                self.assertTrue(fit["tail"])
        # the MTP head goes with the tail under Q38_MTP=1 (43008 B in bf16, 27392 B as int8 rows)
        from resource_plan import _q38_chain_layout
        info = self.write_q38(1)
        c = dict(self.CONFIG, mtp_num_hidden_layers=1)
        (self.model / "config.json").write_text(json.dumps(c))
        info = dict(info, config=c)
        self.assertEqual(_q38_chain_layout(info, {"Q38_MTP": "1"}, device).tail, 43008)
        self.assertEqual(_q38_chain_layout(info, {"Q38_MTP": "1", "Q38_TRUNK_MIN_KB": "0"}, device).tail, 27392)
        self.assertEqual(_q38_chain_layout(info, {}, device).tail, 8960)
        # a device whose memory the plan does not know: no prediction unless N is forced
        self.assertIsNone(_q38_chain_layout(info, {}, {"type": "integrated"}))
        self.assertIsNotNone(_q38_chain_layout(info, {"COLI_VK_CHAIN_LAYERS": "2"}, {"type": "integrated"}))
        # COLI_VK_CHAIN_ROWS lowers the chunk the fit counts: the scratch and the attention
        # layers' read-back rows
        small = vk_chain_fit(info, "qwen38", dict(on, COLI_VK_CHAIN_ROWS="3"), device)
        self.assertLess(small["fixed"], vk_chain_fit(info, "qwen38", on, device)["fixed"])
        self.assertEqual([a < b for a, b in zip(small["layers"], [47664, 92768, 24112, 92768])],
                         [False, True, False, True])

    def test_qwen38_keeps_the_lm_head_on_the_host_for_the_draft_list(self):
        from resource_plan import _vk_released_tensor_bytes
        head = {"name": "lm_head.weight", "dtype": "BF16", "shape": [320, 64], "size": 320 * 64 * 2,
                "resident": 320 * 64 + 4 * 320}
        self.assertEqual(_vk_released_tensor_bytes(head, "qwen38", {}), 0)
        for off in ({"Q38_MTP": "0"}, {"Q38_MTP_VOCAB": "0"}):
            with self.subTest(env=off):
                self.assertEqual(_vk_released_tensor_bytes(head, "qwen38", off), head["resident"])
        # the engine drops the list when its counts file is the expert history, in any spelling
        for same in ({"COLI_VOCAB_USAGE": "u", "COLI_USAGE": "./u"},
                     {"COLI_USAGE": "/model/.coli_vocab"},
                     {"COLI_VOCAB_USAGE": "/model/./.coli_usage.decode"},
                     {"COLI_VOCAB_USAGE": "/model/./.coli_usage", "Q38_HIST_PROMPT": "1"}):
            with self.subTest(env=same):
                self.assertEqual(_vk_released_tensor_bytes(head, "qwen38", same, "/model"), head["resident"])
        self.assertEqual(_vk_released_tensor_bytes(head, "qwen38", {"COLI_USAGE": "/model/.coli_vocab"}, "/other"), 0)
        # the decode's history is .coli_usage.decode: the old .coli_usage is another file
        self.assertEqual(_vk_released_tensor_bytes(head, "qwen38", {"COLI_VOCAB_USAGE": "/model/.coli_usage"}, "/model"), 0)

    def test_qwen38_device_only_credits_the_layers_on_the_device(self):
        from resource_plan import vk_chain_fit, _vk_released_tensor_bytes
        info = self.write_q38(1)
        kwargs = dict(context=64, ram_gb=4, available_memory=16 * GB, available_disk=16 * GB, gpus=[])
        on = {"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1", "COLI_VK_DENSE_HOST": "0", "COLI_VK_TIER_RESERVE_GB": "0"}
        big = {"type": "discrete", "budget_bytes": 64 * GB}
        fit = vk_chain_fit(info, "qwen38", on, big)

        def credit(k, head):
            total = 0
            for t in info["dense_tensors"]:
                name = t["name"]
                if name.startswith("model.layers."):
                    if int(name.split(".")[2]) >= k:
                        continue
                elif not head:
                    continue
                total += _vk_released_tensor_bytes(t, "qwen38", on)
            return total
        full = build_plan(self.model, env=on, vulkan=big, **kwargs)
        self.assertEqual(full["tiers"]["ram"]["vk_chain_layers"]["on_device"], 4)
        self.assertEqual(full["tiers"]["ram"]["dense_on_device_bytes"], credit(4, True))
        for k in (1, 2, 3):
            # a device holding k layers and half of the next: the plan's N is k
            free = fit["fixed"] + sum(fit["layers"][:k]) + fit["layers"][k] // 2
            with self.subTest(k=k):
                plan = build_plan(self.model, env=on, vulkan={"type": "discrete", "budget_bytes": free}, **kwargs)
                ram = plan["tiers"]["ram"]
                self.assertEqual(ram["vk_chain_layers"]["on_device"], k)
                self.assertEqual(ram["dense_on_device_bytes"], credit(k, False))
                self.assertIn(f"the first {k} of 4 layers", format_plan(plan))
                forced = build_plan(self.model, env=dict(on, COLI_VK_CHAIN_LAYERS=str(k)), vulkan=big, **kwargs)
                self.assertEqual(forced["tiers"]["ram"]["dense_on_device_bytes"], credit(k, False))
        # every layer but no room for the head: the layers' copies only
        free = fit["fixed"] + sum(fit["layers"])
        plan = build_plan(self.model, env=on, vulkan={"type": "discrete", "budget_bytes": free}, **kwargs)
        self.assertEqual(plan["tiers"]["ram"]["vk_chain_layers"]["on_device"], 4)
        self.assertEqual(plan["tiers"]["ram"]["dense_on_device_bytes"], credit(4, False))
        # COLI_VK_CHAIN_LAYERS=0: the chain off, every host copy stays
        off = build_plan(self.model, env=dict(on, COLI_VK_CHAIN_LAYERS="0"), vulkan=big, **kwargs)
        self.assertEqual(off["tiers"]["ram"]["dense_on_device_bytes"], 0)


class VulkanPartialChainGlm53Test(unittest.TestCase):
    """glm53's partial chain in the plan: _glm53_chain_layout is g53c_fit_plan
    (glm53_chain.h), and the device-only credit is the N layers' matrices alone."""

    # tests/vulkan_partial_glm.sh's six-layer GLM-5.3: KDA and MLA layers alternating,
    # the first MLP dense
    TEXT = {
        "vocab_size": 128, "hidden_size": 128, "intermediate_size": 256, "moe_intermediate_size": 128,
        "num_hidden_layers": 6, "num_attention_heads": 4, "num_key_value_heads": 4, "n_shared_experts": 1,
        "n_routed_experts": 4, "num_experts_per_tok": 2, "kv_lora_rank": 64, "q_lora_rank": 128,
        "qk_rope_head_dim": 0, "qk_nope_head_dim": 32, "v_head_dim": 32, "max_position_embeddings": 128,
        "layer_types": ["linear_attention", "deepseek_sparse_attention"] * 3,
        "mlp_layer_types": ["dense"] + ["sparse"] * 5, "indexer_types": ["full"] * 6,
        "index_topk": 4, "index_kpool": 2, "index_head_dim": 32, "index_n_heads": 2,
        "hc_mult": 2, "hc_sinkhorn_iters": 3, "hc_eps": 1e-06, "rms_norm_eps": 1e-05,
        "routed_scaling_factor": 2.5, "swiglu_limit": 10.0, "tie_word_embeddings": False,
        "model_type": "glm5_next_text", "num_nextn_predict_layers": 0,
        "linear_attn_config": {"num_heads": 4, "head_dim": 32, "short_conv_kernel_size": 4,
                               "gate_lower_bound": -5.0, "kda_layers": [0, 2, 4]},
    }

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.model = Path(self.tmp.name)
        (self.model / "config.json").write_text(json.dumps({
            "architectures": ["Glm5NextForConditionalGeneration"], "model_type": "glm5_next",
            "text_config": self.TEXT}))
        tensors = []

        def add(name, *shape, dtype="F32"):
            count = 1
            for n in shape:
                count *= n
            tensors.append((name, count * (1 if dtype == "U8" else 4), dtype, list(shape)))
        P = "model.language_model."
        add("lm_head.weight", 128, 128)
        add(P + "embed_tokens.weight", 128, 128)
        add(P + "norm.weight", 128)
        for i, kind in enumerate(self.TEXT["layer_types"]):
            p = f"{P}layers.{i}."
            for site in ("attn", "ffn"):
                add(p + f"hc_{site}_base", 8)
                add(p + f"hc_{site}_fn", 8, 256)
                add(p + f"hc_{site}_scale", 3)
            add(p + "input_layernorm.weight", 128)
            add(p + "post_attention_layernorm.weight", 128)
            a = p + "self_attn."
            if kind == "linear_attention":
                for name in ("q", "k", "v", "o"):
                    add(a + f"{name}_proj.weight", 128, 128)
                for name in ("q", "k", "v"):
                    add(a + f"{name}_conv1d.weight", 128, 1, 4)
                add(a + "A_log", 4); add(a + "dt_bias", 128); add(a + "o_norm.weight", 32)
                add(a + "b_proj.weight", 4, 128)
                for name in ("f", "g"):
                    add(a + f"{name}_a_proj.weight", 32, 128)
                    add(a + f"{name}_b_proj.weight", 128, 32)
            else:
                add(a + "q_a_proj.weight", 128, 128); add(a + "q_a_layernorm.weight", 128)
                add(a + "q_b_proj.weight", 128, 128)
                add(a + "kv_a_proj_with_mqa.weight", 64, 128); add(a + "kv_a_layernorm.weight", 64)
                add(a + "kv_b_proj.weight", 256, 64)
                add(a + "o_proj.weight", 128, 128)
                ix = a + "indexer."
                add(ix + "wq_b.weight", 64, 128); add(ix + "wk.weight", 32, 128)
                add(ix + "weights_proj.weight", 2, 128); add(ix + "index_kpool_compress_gate", 32, 128)
                add(ix + "index_kpool_compress_ape", 2, 32)
                add(ix + "k_norm.weight", 32); add(ix + "k_norm.bias", 32)
            if i == 0:
                add(p + "mlp.gate_proj.weight", 256, 128); add(p + "mlp.up_proj.weight", 256, 128)
                add(p + "mlp.down_proj.weight", 128, 256)
                continue
            add(p + "mlp.gate.weight", 4, 128); add(p + "mlp.gate.e_score_correction_bias", 4)
            for name in ("gate", "up", "down"):
                add(p + f"mlp.shared_experts.{name}_proj.weight", *((128, 128)))
            for e in range(4):
                for name in ("gate", "up", "down"):
                    add(p + f"mlp.experts.{e}.{name}_proj.weight", 8192, dtype="U8")
                    add(p + f"mlp.experts.{e}.{name}_proj.weight.qs", 256)
        write_shard(self.model / "model.safetensors", tensors, f32_fill=NOT_BF16)
        self.info = analyze_model(self.model)

    def tearDown(self):
        self.tmp.cleanup()

    def test_layout_is_the_engines(self):
        # The numbers glm53 printed for the fixture on Lavapipe ("[VK] glm53 chain fit: ...
        # the engine's 4847872 B ..., tail 65792 B, layers 773352 728408 ... B"), at each
        # GLM53_BITS, and with a chunk of 7 rows and a 300-position slot (155904 B)
        from resource_plan import vk_chain_fit, vk_fit_pools
        device = {"type": "cpu", "budget_bytes": 64 * GB}
        want = {"32": ([773352, 728408, 576744, 728408, 576744, 728408], 65792),
                "8": ([234472, 312408, 184296, 312408, 184296, 312408], 16896),
                "4": ([153832, 250456, 126184, 250456, 126184, 250456], 9216)}
        # those numbers are the engine's 256-row first mirror in float32: COLI_KV_PLAN=0 and COLI_VK_KV16=0 (the plan's
        # case and the float16 latent's below)
        for bits, (layers, tail) in want.items():
            with self.subTest(bits=bits):
                env = {"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1", "GLM53_BITS": bits, "COLI_KV_PLAN": "0", "COLI_VK_KV16": "0"}
                fit = vk_chain_fit(self.info, "glm53", env, device)
                self.assertEqual(fit["layers"], layers)
                self.assertEqual(fit["fixed"] - vk_fit_pools(0), 4847872)
                self.assertEqual((fit["n"], fit["tail"]), (6, True))
        from resource_plan import vk_buf_bytes
        kvl, ID, pool = 64, 32, 2
        # a chunk of 7 rows: the index keys and gates for a window of two pools past them (g53c_icap,
        # COLI_VK_IDX_WINDOW, on) instead of the mirror's 256 positions; COLI_VK_IDX_WINDOW=0 the 256
        window = 2 * (vk_buf_bytes(256 * ID * 4) - vk_buf_bytes((2 * pool + 7) * ID * 4))
        for on in ("1", "0"):
            with self.subTest(chunk=7, window=on):
                small = vk_chain_fit(self.info, "glm53", {"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1", "GLM53_BITS": "4",
                                                          "COLI_VK_CHAIN_ROWS": "7", "GLM53_MAXT": "300", "COLI_KV_PLAN": "0",
                                                          "COLI_VK_KV16": "0", "COLI_VK_IDX_WINDOW": on}, device)
                self.assertEqual(small["fixed"] - vk_fit_pools(0), 155904)
                self.assertEqual(small["layers"], [x - window if i % 2 and on == "1" else x for i, x in enumerate(want["4"][0])])
        # planned (COLI_KV_PLAN, the default): an MLA layer's mirror at the serve slot's context (GLM53_MAXT, 8192),
        # its latent rows at most 32768, the index keys and gates at most two pools past the 8192 rows a step takes,
        # as glm53_chain.h's g53c_fit_plan counts it; every other byte the same

        def mirror(ctx, lat=4):
            return (vk_buf_bytes(min(ctx, 32768) * kvl * lat) + 2 * vk_buf_bytes(min(ctx, 2 * pool + 8192) * ID * 4) +
                    vk_buf_bytes((ctx // pool + 1) * ID * 4))
        for maxt in (None, "300", "40000"):
            for kv16 in ("0", None):   # the latent in float32, then in float16 (COLI_VK_KV16, the default)
                with self.subTest(planned=maxt, kv16=kv16):
                    env = {"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1", "GLM53_BITS": "32"}
                    if maxt:
                        env["GLM53_MAXT"] = maxt
                    if kv16:
                        env["COLI_VK_KV16"] = kv16
                    more = mirror(int(maxt or 8192), 4 if kv16 else 2) - mirror(256)
                    fit = vk_chain_fit(self.info, "glm53", env, device)
                    self.assertEqual(fit["layers"], [x + more if i % 2 else x for i, x in enumerate(want["32"][0])])

    def test_device_only_credits_the_layers_on_the_device(self):
        from resource_plan import _glm53_dense_tensors, _vk_layer_index, _vk_released_tensor_bytes, vk_chain_fit
        kwargs = dict(context=64, ram_gb=4, available_memory=16 * GB, available_disk=16 * GB, gpus=[])
        on = {"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1", "COLI_VK_DENSE_HOST": "0", "COLI_VK_TIER_RESERVE_GB": "0",
              "GLM53_BITS": "32"}
        big = {"type": "discrete", "budget_bytes": 64 * GB}
        fit = vk_chain_fit(self.info, "glm53", on, big)

        tensors = _glm53_dense_tensors(self.info, on)["dense_tensors"]   # resident at GLM53_BITS=32

        def droppable(k):   # the matrices g53_dho_layer drops, of layers 0..k-1
            return sum(_vk_released_tensor_bytes(t, "glm53", on) for t in tensors
                       if _vk_layer_index(t["name"]) is not None and _vk_layer_index(t["name"]) < k)
        for k in (1, 3, 5):
            with self.subTest(k=k):
                free = fit["fixed"] + sum(fit["layers"][:k]) + fit["layers"][k] // 2
                plan = build_plan(self.model, env=on, vulkan={"type": "discrete", "budget_bytes": free}, **kwargs)
                ram = plan["tiers"]["ram"]
                self.assertEqual(ram["vk_chain_layers"]["on_device"], k)
                self.assertEqual(ram["dense_on_device_bytes"], droppable(k))
                self.assertIn(f"the first {k} of 6 layers", format_plan(plan))
                forced = build_plan(self.model, env=dict(on, COLI_VK_CHAIN_LAYERS=str(k)), vulkan=big, **kwargs)
                self.assertEqual(forced["tiers"]["ram"]["dense_on_device_bytes"], droppable(k))
        self.assertGreater(droppable(3), droppable(1))
        none = build_plan(self.model, env=on, vulkan={"type": "discrete", "budget_bytes": 1 << 20}, **kwargs)
        self.assertEqual(none["tiers"]["ram"]["dense_on_device_bytes"], 0)
        self.assertEqual(none["tiers"]["ram"]["vk_chain_layers"]["on_device"], 0)


class VulkanPartialChainDskTest(unittest.TestCase):
    """The partial chain's layouts of DeepSeek V4.1 Flash (deepseek_v41) and Kimi K3
    (kimi): resource_plan.vk_chain_fit counts each layer, the fixed bytes and the tail as
    the engine's fit prints them for its tiny fixture (tools/make_dsv41_tiny.py,
    tools/make_kimi_k3_tiny.py), and the plan credits only the N layers' host copies."""

    V41 = {
        "architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41",
        "text_config": {
            "vocab_size": 256, "dim": 128, "moe_inter_dim": 64, "n_layers": 6, "n_heads": 4, "head_dim": 64,
            "rope_head_dim": 16, "q_lora_rank": 64, "o_lora_rank": 32, "o_groups": 2, "n_routed_experts": 8,
            "n_shared_experts": 1, "n_activated_experts": 2, "window_size": 8, "compress_ratios": [0, 2, 2, 1, 1, 0],
            "kv_source_layers": [1, 3], "index_source_layers": [1, 3, 4], "index_n_heads": 4, "index_head_dim": 32,
            "index_topk": 4, "candidate_source_layer": 3, "candidate_topk_blocks": 2, "candidate_block_size": 2,
            "hc_mult": 4, "engram_layer_ids": [1, 4], "dspark_block_size": 3, "dspark_target_layer_ids": [3, 4, 5],
            "max_position_embeddings": 256, "model_type": "deepseek_v41_text", "hidden_size": 128,
            "num_hidden_layers": 6, "num_attention_heads": 4, "moe_intermediate_size": 64, "num_experts_per_tok": 2,
            "sliding_window": 8, "rope_theta": 10000.0, "original_seq_len": 32},
    }
    K3 = {
        "model_type": "kimi_linear", "architectures": ["KimiLinearForCausalLM"], "hidden_size": 128,
        "num_hidden_layers": 6, "vocab_size": 320, "first_k_dense_replace": 2, "intermediate_size": 64,
        "num_attention_heads": 4, "num_key_value_heads": 4, "q_lora_rank": 32, "kv_lora_rank": 32,
        "qk_nope_head_dim": 16, "qk_rope_head_dim": 8, "v_head_dim": 16, "num_experts": 8,
        "num_experts_per_token": 2, "moe_intermediate_size": 32, "routed_expert_hidden_size": 32,
        "num_shared_experts": 1, "attn_res_block_size": 2, "max_position_embeddings": 256,
        "linear_attn_config": {"num_heads": 2, "head_dim": 16, "short_conv_kernel_size": 4,
                               "kda_layers": [1, 3], "full_attn_layers": [2, 4, 5, 6]},
    }

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.model = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, config, tensors):
        (self.model / "config.json").write_text(json.dumps(config))
        write_shard(self.model / "model.safetensors", tensors, f32_fill=NOT_BF16)
        return analyze_model(self.model)

    def write_v41(self):
        """The tiny V4.1 fixture's trunk: every matrix the chain or the device-only
        placement takes, the router, the norms, the experts."""
        t = []
        width = {"F8_E4M3": 1, "BF16": 2, "F32": 4, "I8": 1, "U8": 1}

        def add(name, dtype, *shape):
            n = 1
            for d in shape:
                n *= d
            t.append((name, n * width[dtype], dtype, list(shape)))
        add("embed.weight", "BF16", 256, 128)
        add("head.weight", "BF16", 256, 128)
        for i, r in enumerate([0, 2, 2, 1, 1, 0]):
            p = f"layers.{i}."
            for name, rows, cols in (("attn.wq_a", 64, 128), ("attn.wq_b", 256, 64), ("attn.wkv", 64, 128),
                                     ("attn.wo_a", 64, 128), ("attn.wo_b", 128, 64), ("ffn.shared_experts.w1", 64, 128),
                                     ("ffn.shared_experts.w3", 64, 128), ("ffn.shared_experts.w2", 128, 64)):
                add(p + name + ".weight", "F8_E4M3", rows, cols)
            add(p + "ffn.gate.weight", "BF16", 8, 128)
            add(p + "attn_norm.weight", "BF16", 128)
            add(p + "hc_attn_fn", "F32", 24, 512)
            if i in (1, 3):
                add(p + "attn.compressor.wkv.weight", "BF16", 64, 128)
                if r > 1:
                    add(p + "attn.compressor.wgate.weight", "BF16", 64, 128)
                add(p + "attn.indexer.wk.weight", "BF16", 32, 64)
            if i in (1, 3, 4):
                add(p + "attn.indexer.wq_b.weight", "F8_E4M3", 128, 64)
                add(p + "attn.indexer.weights_proj.weight", "BF16", 4, 128)
            if i in (1, 4):
                add(p + "engram.wkv.weight", "F8_E4M3", 640, 192)
            for e in range(8):
                add(p + f"ffn.experts.{e}.w1.weight", "I8", 64, 64)
        return self.write(self.V41, t)

    def write_k3(self, dtype="F32"):
        """The tiny Kimi K3 fixture's matrices (f32 as the generator writes them)."""
        t = []
        c = self.K3

        def add(name, *shape):
            n = 1
            for d in shape:
                n *= d
            t.append((name, n * 4, dtype, list(shape)))
        add("model.embed_tokens.weight", 320, 128)
        add("lm_head.weight", 320, 128)
        for i in range(6):
            p = f"model.layers.{i}."
            add(p + "input_layernorm.weight", 128)
            if i in (0, 2):
                for part in ("q", "k", "v", "g"):
                    add(p + f"self_attn.{part}_proj.weight", 32, 128)
                add(p + "self_attn.o_proj.weight", 128, 32)
                add(p + "self_attn.f_a_proj.weight", 16, 128)
                add(p + "self_attn.f_b_proj.weight", 32, 16)
                add(p + "self_attn.b_proj.weight", 2, 128)
            else:
                add(p + "self_attn.q_a_proj.weight", 32, 128)
                add(p + "self_attn.q_b_proj.weight", 96, 32)
                add(p + "self_attn.kv_a_proj_with_mqa.weight", 40, 128)
                add(p + "self_attn.kv_b_proj.weight", 128, 32)
                add(p + "self_attn.o_proj.weight", 128, 64)
                add(p + "self_attn.g_proj.weight", 64, 128)
            if i >= c["first_k_dense_replace"]:
                m = p + "block_sparse_moe."
                add(m + "gate.weight", 8, 128)
                add(m + "routed_expert_down_proj.weight", 32, 128)
                add(m + "routed_expert_up_proj.weight", 128, 32)
                add(m + "shared_experts.gate_proj.weight", 32, 128)
                add(m + "shared_experts.up_proj.weight", 32, 128)
                add(m + "shared_experts.down_proj.weight", 128, 32)
            else:
                add(p + "mlp.gate_proj.weight", 64, 128)
                add(p + "mlp.up_proj.weight", 64, 128)
                add(p + "mlp.down_proj.weight", 128, 64)
        return self.write(c, t)

    def test_deepseek_v41_layout_is_the_engines(self):
        # "[VK] deepseek_v41 chain fit: ... fixed ... (the engine's E B, ...), tail T B, layers
        # b0 .. B" for dsv41_tiny on Lavapipe, per configuration
        from resource_plan import vk_chain_fit, vk_fit_pools
        info = self.write_v41()
        cpu = {"type": "cpu", "budget_bytes": 64 * GB}
        on = {"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1"}
        for env, layers, fixed, tail in (
                (on, [318696, 634472, 318696, 571752, 471528, 318696], 12124416, 0),
                (dict(on, COLI_VK_DENSE="1"), [318696, 634472, 318696, 571752, 471528, 318696], 12124416, 79616),
                # prompts only, device only: wo_a per output group as well; chunks of 7 rows
                (dict(on, COLI_VK_CHAIN="2", COLI_VK_DENSE_HOST="0", COLI_VK_CHAIN_ROWS="7"),
                 [198376, 417000, 198376, 257512, 351208, 198376], 137736, 0)):
            with self.subTest(env=env):
                fit = vk_chain_fit(info, "deepseek_v41", env, cpu)
                self.assertEqual(fit["layers"], layers)
                self.assertEqual(fit["fixed"] - vk_fit_pools(0), fixed)
                self.assertEqual(fit["n"], 6)
                self.assertEqual(fit["tail"], True)

    def test_kimi_layout_is_the_engines(self):
        # "[VK] kimi_k3 chain fit: ..." for kimi_k3_tiny on Lavapipe at each bit width: the
        # matrices go up in the forms the loader made of them (int4-g64, int8 rows, f32)
        from resource_plan import vk_chain_fit, vk_fit_pools
        info = self.write_k3()
        cpu = {"type": "cpu", "budget_bytes": 64 * GB}
        on = {"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1"}
        for bits, layers, tail in (
                ({}, [47048, 133120, 53832, 139904, 139904, 139904], 42240),
                ({"K3_BITS": "32", "K3_MLA_BITS": "32", "K3_HEAD_BITS": "32"}, [201672, 315904, 190280, 304512, 304512, 304512], 164096),
                ({"K3_BITS": "4", "K3_MLA_BITS": "4", "K3_HEAD_BITS": "4"}, [47048, 120832, 53832, 127616, 127616, 127616], 23040),
                ({"K3_BITS": "8"}, [67016, 144896, 68168, 146048, 146048, 146048], 42240)):
            with self.subTest(bits=bits):
                fit = vk_chain_fit(info, "kimi", dict(on, **bits), cpu)
                self.assertEqual(fit["layers"], layers)
                self.assertEqual(fit["fixed"] - vk_fit_pools(0), 2715904)
                self.assertEqual(vk_chain_fit(info, "kimi", dict(on, COLI_VK_CHAIN_LAYERS="6", **bits), cpu)["tail"], True)
                # the head is the tail: a device with room for every layer but not it
                room = (1 << 30) + fit["fixed"] + sum(layers)
                short = vk_chain_fit(info, "kimi", dict(on, **bits), {"type": "discrete", "budget_bytes": room + tail - 1})
                self.assertEqual((short["n"], short["tail"]), (6, False))

    def credit(self, info, family, k):
        from resource_plan import _vk_released_tensor_bytes, _vk_layer_index
        return sum(_vk_released_tensor_bytes(t, family, {}) for t in info["dense_tensors"]
                   if (_vk_layer_index(t["name"]) if _vk_layer_index(t["name"]) is not None else 99) < k)

    def test_device_only_credits_the_layers_on_the_device(self):
        from resource_plan import vk_chain_fit
        kwargs = dict(context=64, ram_gb=4, available_memory=16 * GB, available_disk=16 * GB, gpus=[])
        on = {"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1", "COLI_VK_DENSE_HOST": "0", "COLI_VK_TIER_RESERVE_GB": "0"}
        big = {"type": "discrete", "budget_bytes": 64 * GB}
        for family, write in (("deepseek_v41", self.write_v41), ("kimi", self.write_k3)):
            info = write()
            fit = vk_chain_fit(info, family, on, big)
            layers, full_credit = fit["layers"], self.credit(info, family, 6)
            self.assertGreater(full_credit, self.credit(info, family, 5))
            full = build_plan(self.model, env=on, vulkan=big, **kwargs)["tiers"]["ram"]
            self.assertEqual(full["vk_chain_layers"]["on_device"], 6)
            for k in (1, 3, 5):
                device = {"type": "discrete", "budget_bytes": fit["fixed"] + sum(layers[:k]) + layers[k] // 2}
                with self.subTest(family=family, k=k):
                    self.assertEqual(vk_chain_fit(info, family, on, device)["n"], k)
                    plan = build_plan(self.model, env=on, vulkan=device, **kwargs)
                    ram = plan["tiers"]["ram"]
                    self.assertEqual(ram["vk_chain_layers"]["on_device"], k)
                    self.assertEqual(ram["dense_on_device_bytes"], self.credit(info, family, k))
                    self.assertIn(f"the first {k} of 6 layers", format_plan(plan))
                    forced = build_plan(self.model, env=dict(on, COLI_VK_CHAIN_LAYERS=str(k)), vulkan=big, **kwargs)
                    self.assertEqual(forced["tiers"]["ram"]["dense_on_device_bytes"], self.credit(info, family, k))
            none = build_plan(self.model, env=on, vulkan={"type": "discrete", "budget_bytes": 1 << 20}, **kwargs)["tiers"]["ram"]
            self.assertEqual((none["vk_chain_layers"]["on_device"], none["dense_on_device_bytes"]), (0, 0))


class VulkanPartialChainInklingMimoTest(unittest.TestCase):
    """inkling's and MiMo's partial chain in the planner: their layouts are the bytes the
    engines' fits printed for the tiny fixtures on Lavapipe (tests/vulkan_partial_inkling-mimo.sh
    runs the engines), and the plan credits only the first N layers' host copies."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.model = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write_inkling(self, container=False):
        """tools/make_tiny_inkling.py's geometry (8 layers, the global one at 5, layers 0
        and 1 dense), f32; container: the dense-int4g64 converter's output beside it
        (int4-g64 matrices, int8 down projections and lm_head, as the family converts it)."""
        c = {"architectures": ["InklingForCausalLM"], "model_type": "inkling", "hidden_size": 64,
             "num_hidden_layers": 8, "vocab_size": 256, "unpadded_vocab_size": 250,
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
             "swa_num_attention_heads": 4, "swa_num_key_value_heads": 4, "swa_head_dim": 16,
             "sliding_window_size": 8, "d_rel": 8, "rel_extent": 32, "conv_kernel_size": 4,
             "layer_types": ["hybrid_sliding"] * 5 + ["hybrid"] + ["hybrid_sliding"] * 2,
             "mlp_layer_types": ["dense"] * 2 + ["sparse"] * 6, "intermediate_size": 96,
             "moe_intermediate_size": 32, "n_routed_experts": 8, "n_shared_experts": 2,
             "num_experts_per_tok": 2, "rms_norm_eps": 1e-06, "max_position_embeddings": 4096}
        (self.model / "config.json").write_text(json.dumps(c))
        main, quant = [], []

        def add(name, *shape, q=None):
            count = 1
            for n in shape:
                count *= n
            main.append((name, 4 * count, "F32", list(shape)))
            if q == "int4":     # one f32 scale per 64 columns of a row
                quant.append((name, count // 2, "U8", [count // shape[-1], shape[-1] // 2]))
                quant.append((name + ".qs", 4 * (count // 64 or 1), "F32", [count // shape[-1], max(shape[-1] // 64, 1)]))
            elif q == "int8":
                quant.append((name, count, "I8", list(shape)))
                quant.append((name + ".qs", 4 * shape[0], "F32", [shape[0]]))
        add("model.embed_tokens.weight", 256, 64)
        add("model.norm.weight", 64)
        add("lm_head.weight", 256, 64, q="int8")
        for i in range(8):
            p = f"model.layers.{i}."
            kv = 64 if i != 5 else 32
            for name in ("input_layernorm", "post_attention_layernorm"):
                add(p + name + ".weight", 64)
            for name, rows in (("q_proj", 64), ("k_proj", kv), ("v_proj", kv), ("r_proj", 32), ("o_proj", 64)):
                add(p + "self_attn." + name + ".weight", rows, 64, q="int4")
            add(p + "self_attn.q_norm.weight", 16)
            add(p + "self_attn.k_norm.weight", 16)
            add(p + "self_attn.rel_logits_proj.proj", 8, 8)
            for name, width in (("self_attn.k_sconv", kv), ("self_attn.v_sconv", kv), ("attn_sconv", 64), ("mlp_sconv", 64)):
                add(p + name + ".conv1d.weight", width, 1, 4)
            if i < 2:
                add(p + "mlp.gate_proj.weight", 96, 64, q="int4")
                add(p + "mlp.up_proj.weight", 96, 64, q="int4")
                add(p + "mlp.down_proj.weight", 64, 96, q="int8")
                add(p + "mlp.global_scale", 1)
            else:
                add(p + "mlp.gate.weight", 10, 64)
                add(p + "mlp.gate.e_score_correction_bias", 8)
                add(p + "mlp.gate.global_scale", 1)
                add(p + "mlp.shared_experts.gate_proj", 2, 32, 64, q="int4")
                add(p + "mlp.shared_experts.up_proj", 2, 32, 64, q="int4")
                add(p + "mlp.shared_experts.down_proj", 2, 64, 32)
                add(p + "mlp.experts.gate_up_proj", 8, 64, 64)
                add(p + "mlp.experts.down_proj", 8, 64, 32)
        write_shard(self.model / "model.safetensors", main, f32_fill=NOT_BF16)
        if container:
            (self.model / "dense-int4g64").mkdir()
            write_shard(self.model / "dense-int4g64" / "dense.safetensors", quant)
        return analyze_model(self.model)

    def write_mimo(self):
        """tools/make_mimo_tiny.py's geometry: 6 layers (full attention at 0 and 3, sliding
        windows of 8 elsewhere, the dense layer 0), the release's FP8 and BF16 forms, the
        MXFP4 experts and the vision tower."""
        c = {"architectures": ["MiMoV2ForCausalLM"], "model_type": "mimo_v2", "vocab_size": 320,
             "hidden_size": 256, "intermediate_size": 256, "num_hidden_layers": 6,
             "hybrid_layer_pattern": [0, 1, 1, 0, 1, 1], "moe_layer_freq": [0, 1, 1, 1, 1, 1],
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 48, "v_head_dim": 32,
             "swa_num_attention_heads": 4, "swa_num_key_value_heads": 4, "swa_head_dim": 48,
             "swa_v_head_dim": 32, "sliding_window": 8, "add_full_attention_sink_bias": False,
             "add_swa_attention_sink_bias": True, "attention_value_scale": 0.707,
             "partial_rotary_factor": 0.334, "rope_theta": 10000000.0, "swa_rope_theta": 10000.0,
             "n_routed_experts": 16, "num_experts_per_tok": 4, "moe_intermediate_size": 64,
             "layernorm_epsilon": 1e-06, "max_position_embeddings": 256, "image_token_id": 300,
             "quantization_config": {"quant_method": "fp8", "store_dtype": "mxfp4", "mxfp4_block_size": 32,
                                     "weight_block_size": [128, 128]},
             "vision_config": {"depth": 6, "hidden_size": 64, "intermediate_size": 96, "num_heads": 4,
                               "num_key_value_heads": 2, "qk_channels": 16, "out_hidden_size": 256,
                               "patch_size": 16, "spatial_patch_size": 16, "temporal_patch_size": 2,
                               "spatial_merge_size": 2, "in_chans": 3}}
        (self.model / "config.json").write_text(json.dumps(c))
        width = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "U8": 1}
        tensors = []

        def add(name, dtype, *shape):
            count = 1
            for n in shape:
                count *= n
            tensors.append((name, count * width[dtype], dtype, list(shape)))

        def fp8(name, rows, cols):
            add(name + ".weight", "F8_E4M3", rows, cols)
            add(name + ".weight_scale_inv", "F32", -(-rows // 128), -(-cols // 128))
        add("model.embed_tokens.weight", "BF16", 320, 256)
        add("lm_head.weight", "BF16", 320, 256)
        add("model.norm.weight", "BF16", 256)
        for i in range(6):
            p, swa = f"model.layers.{i}.", c["hybrid_layer_pattern"][i]
            add(p + "input_layernorm.weight", "BF16", 256)
            add(p + "post_attention_layernorm.weight", "BF16", 256)
            fp8(p + "self_attn.qkv_proj", 352 if swa else 224, 256)
            add(p + "self_attn.o_proj.weight", "BF16", 256, 128)
            if swa:
                add(p + "self_attn.attention_sink_bias", "BF16", 4)
            if i == 0:
                for name, rows, cols in (("gate_proj", 256, 256), ("up_proj", 256, 256), ("down_proj", 256, 256)):
                    fp8(p + "mlp." + name, rows, cols)
                continue
            add(p + "mlp.gate.weight", "BF16", 16, 256)
            add(p + "mlp.gate.e_score_correction_bias", "F32", 16)
            for e in range(16):
                for name, rows, cols in (("gate_proj", 64, 128), ("up_proj", 64, 128), ("down_proj", 256, 32)):
                    add(p + f"mlp.experts.{e}.{name}.weight", "U8", rows, cols)
                    add(p + f"mlp.experts.{e}.{name}.weight_scale", "U8", rows, cols // 16)
        add("visual.patch_embed.proj.weight", "BF16", 64, 3, 2, 16, 16)
        for b in range(6):
            p = f"visual.blocks.{b}."
            for name, rows, cols in (("attn.qkv", 128, 64), ("attn.proj", 64, 64), ("mlp.gate_proj", 96, 64),
                                     ("mlp.up_proj", 96, 64), ("mlp.down_proj", 64, 96)):
                add(p + name + ".weight", "BF16", rows, cols)
                add(p + name + ".bias", "BF16", rows)
            add(p + "norm1.weight", "BF16", 64)
            add(p + "norm2.weight", "BF16", 64)
        add("visual.merger.ln_q.weight", "BF16", 64)
        add("visual.merger.mlp.0.weight", "BF16", 256, 256)
        add("visual.merger.mlp.2.weight", "BF16", 256, 256)
        write_shard(self.model / "model.safetensors", tensors)
        return analyze_model(self.model)

    def test_inkling_layout_is_the_engines(self):
        # "[VK] inkling chain fit: ... fixed X B (the engine's 1566464 B, ...), tail 64256 B,
        # layers 164736 164736 143744 ..." on tiny_inkling (f32), and with the dense-int4g64
        # container (tiny_inkling_q): its int4-g64 and int8 forms; lm_head's int8 rows carry
        # one scale a row of the padded vocabulary, a geometry inkling.c does not take, so
        # the head stays f32 there
        from resource_plan import vk_chain_fit, vk_fit_pools
        on = {"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1"}
        lavapipe = {"type": "cpu", "budget_bytes": 64 * GB}
        for container, layers in ((False, [164736, 164736, 143744, 143744, 143744, 123776, 143744, 143744]),
                                  (True, [39296, 39296, 50560, 50560, 50560, 44928, 50560, 50560])):
            with self.subTest(container=container):
                self.tearDown(); self.setUp()
                info = self.write_inkling(container)
                fit = vk_chain_fit(info, "inkling", on, lavapipe)
                self.assertEqual(fit["layers"], layers)
                self.assertEqual(fit["fixed"] - vk_fit_pools(0), 1566464)
                self.assertEqual((fit["n"], fit["tail"]), (8, True))
                small = vk_chain_fit(info, "inkling", dict(on, COLI_VK_CHAIN_ROWS="3"), lavapipe)
                self.assertLess(small["fixed"], fit["fixed"])
                self.assertEqual(small["layers"], layers)
        # a dtype the shaders do not take: no layout, the plan as before
        self.tearDown(); self.setUp()
        info = self.write_inkling()
        info["dense_tensors"] = [dict(t, dtype="F8_E4M3") if t["name"].endswith("q_proj.weight") else t
                                 for t in info["dense_tensors"]]
        self.assertIsNone(vk_chain_fit(info, "inkling", on, lavapipe))

    def test_mimo_layout_is_the_engines(self):
        # the "[VK] mimo chain fit:" lines of mimo_tiny on Lavapipe, per MIMO_DENSE_BITS, and
        # with the vision tower on the per-matrix path (COLI_VK_DENSE=1: the tail)
        from resource_plan import vk_chain_fit, vk_fit_pools
        info = self.write_mimo()
        lavapipe = {"type": "cpu", "budget_bytes": 64 * GB}
        cases = (("32", [1445120, 668176, 668176, 657920, 668176, 668176], 327936, None),
                 ("0", [527360, 213264, 213264, 324608, 213264, 213264], 164096, 999936),
                 ("8", [491008, 179216, 179216, 291328, 179216, 179216], 83200, 919040))
        for bits, layers, tail, tower in cases:
            with self.subTest(bits=bits):
                env = {"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1", "MIMO_DENSE_BITS": bits}
                fit = vk_chain_fit(info, "mimo", env, lavapipe)
                self.assertEqual(fit["layers"], layers)
                self.assertEqual(fit["fixed"] - vk_fit_pools(0), 929792)
                self.assertEqual(fit["n"], 6)
                layout = __import__("resource_plan")._VK_CHAIN_LAYOUT["mimo"](info, env, lavapipe)
                self.assertEqual(layout.tail, tail)
                if tower:
                    dense = __import__("resource_plan")._VK_CHAIN_LAYOUT["mimo"](info, dict(env, COLI_VK_DENSE="1"), lavapipe)
                    self.assertEqual(dense.tail, tower)
        # COLI_VK_KV_DEVICE_ROWS shrinks the full layers' mirrors (0 and 3), not the rings
        env = {"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1", "MIMO_DENSE_BITS": "32"}
        fewer = vk_chain_fit(info, "mimo", dict(env, COLI_VK_KV_DEVICE_ROWS="16"), lavapipe)["layers"]
        full = vk_chain_fit(info, "mimo", env, lavapipe)["layers"]
        self.assertEqual([a < b for a, b in zip(fewer, full)], [True, False, False, True, False, False])

    def test_mimo_credits_the_layers_on_the_device(self):
        from resource_plan import vk_chain_fit
        info = self.write_mimo()
        kwargs = dict(context=64, ram_gb=4, available_memory=16 * GB, available_disk=16 * GB, gpus=[])
        on = {"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1", "COLI_VK_DENSE_HOST": "0", "COLI_VK_TIER_RESERVE_GB": "0"}
        dgpu = {"type": "discrete", "budget_bytes": 64 * GB}

        def droppable(k, head):   # mimo's dho pass: qkv, o_proj, the dense MLP, the head
            total = 0
            for t in info["dense_tensors"]:
                name, shape = t["name"], t["shape"]
                if len(shape) != 2 or name.endswith(("_scale_inv", ".bias")) or ".gate." in name:
                    continue
                if name == "lm_head.weight":
                    total += min(t["resident"], shape[0] * shape[1]) if head else 0
                elif name.startswith("model.layers.") and int(name.split(".")[2]) < k:
                    total += min(t["resident"], shape[0] * shape[1])
            return total
        full = build_plan(self.model, env=on, vulkan=dgpu, **kwargs)["tiers"]["ram"]
        self.assertEqual(full["vk_chain_layers"]["on_device"], 6)
        self.assertEqual(full["dense_on_device_bytes"], droppable(6, True))
        fit = vk_chain_fit(info, "mimo", on, dgpu)
        for k in (1, 3, 5):
            with self.subTest(k=k):
                free = fit["fixed"] + sum(fit["layers"][:k]) + fit["layers"][k] // 2
                ram = build_plan(self.model, env=on, vulkan={"type": "discrete", "budget_bytes": free}, **kwargs)["tiers"]["ram"]
                self.assertEqual(ram["vk_chain_layers"]["on_device"], k)
                self.assertEqual(ram["dense_on_device_bytes"], droppable(k, False))
                forced = build_plan(self.model, env=dict(on, COLI_VK_CHAIN_LAYERS=str(k)), vulkan=dgpu, **kwargs)
                self.assertEqual(forced["tiers"]["ram"]["dense_on_device_bytes"], droppable(k, False))
        none = build_plan(self.model, env=dict(on, COLI_VK_CHAIN_LAYERS="0"), vulkan=dgpu, **kwargs)["tiers"]["ram"]
        self.assertEqual(none["dense_on_device_bytes"], 0)


class PerformanceCoreCountTest(unittest.TestCase):
    """A hybrid x86 CPU's OpenMP team: its performance cores (performance_core_count)."""

    @staticmethod
    def _windows_records(classes, cache_records=1):
        # SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX: Relationship, Size, then
        # PROCESSOR_RELATIONSHIP (Flags, EfficiencyClass, ...); 48 bytes a record
        out = b""
        for _ in range(cache_records):   # RelationCache: skipped
            out += (2).to_bytes(4, "little") + (48).to_bytes(4, "little") + bytes(40)
        for cls in classes:
            out += (0).to_bytes(4, "little") + (48).to_bytes(4, "little") + bytes([0, cls]) + bytes(38)
        return out

    def test_windows_counts_the_highest_efficiency_class(self):
        from resource_plan import _windows_performance_cores
        self.assertEqual(_windows_performance_cores(self._windows_records([1] * 6 + [0] * 8)), 6)
        self.assertEqual(_windows_performance_cores(self._windows_records([1] * 6 + [0] * 8 + [0] * 2)), 6)
        self.assertIsNone(_windows_performance_cores(self._windows_records([0] * 16)))
        self.assertIsNone(_windows_performance_cores(b"\0" * 7))

    def _sysfs(self, root, p, e, siblings):
        (root / "devices/cpu_core").mkdir(parents=True)
        (root / "devices/cpu_core/cpus").write_text(p + "\n", encoding="ascii")
        if e is not None:
            (root / "devices/cpu_atom").mkdir(parents=True)
            (root / "devices/cpu_atom/cpus").write_text(e + "\n", encoding="ascii")
        for cpu, sib in siblings.items():
            d = root / f"devices/system/cpu/cpu{cpu}/topology"
            d.mkdir(parents=True)
            (d / "thread_siblings_list").write_text(sib + "\n", encoding="ascii")

    def test_linux_counts_the_p_cores_once_per_sibling_list(self):
        from resource_plan import _linux_performance_cores
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)   # an i5-13500: P-cores 0-11 (SMT pairs), E-cores 12-19
            self._sysfs(root, "0-11", "12-19", {**{c: f"{c - c % 2}-{c - c % 2 + 1}" for c in range(12)},
                                                **{c: str(c) for c in range(12, 20)}})
            self.assertEqual(_linux_performance_cores(root), 6)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)   # one kind of core: no cpu_atom PMU
            self._sysfs(root, "0-7", None, {c: str(c) for c in range(8)})
            self.assertIsNone(_linux_performance_cores(root))
        self.assertIsNone(_linux_performance_cores(Path("/nonexistent-sysfs")))

    def test_team_falls_back_to_the_physical_cores(self):
        import resource_plan
        with mock.patch("resource_plan.performance_core_count", return_value=None), \
             mock.patch("resource_plan.physical_cpu_count", return_value=8), \
             mock.patch("resource_plan.cgroup_cpu_quota", return_value=None), \
             mock.patch("resource_plan.allowed_cpu_count", return_value=None):
            self.assertEqual(resource_plan.team_cpu_count(), 8)
        with mock.patch("resource_plan.performance_core_count", return_value=6), \
             mock.patch("resource_plan.physical_cpu_count", return_value=14), \
             mock.patch("resource_plan.cgroup_cpu_quota", return_value=None), \
             mock.patch("resource_plan.allowed_cpu_count", return_value=None):
            self.assertEqual(resource_plan.team_cpu_count(), 6)


class PhysicalCpuCountTest(unittest.TestCase):
    """Regression for #325: --auto-tier pinned decode to one core because
    physical_cpu_count() silently returned 1.

    Two root causes this locks down:
      1. lscpu -p prepends a CPU column, so `-p=core,socket` emits
         CPU,Core,Socket; counting rows counted logical SMT siblings.
      2. any probe failure fell through to ``os.cpu_count() or 1`` and the
         ``or 1`` could pin a constrained/cgroup'd box to a single core.
    """

    def _lscpu(self, stdout):
        return subprocess.CompletedProcess(args=[], returncode=0,
                                           stdout=stdout, stderr="")

    def _lscpu_topology(self, sockets, cores_per_socket, threads_per_core):
        # Real lscpu shape: socket-local core IDs repeat across sockets; the
        # CPU column (always prepended) is a unique logical-CPU index.
        rows, cpu = [], 0
        for sock in range(sockets):
            for core in range(cores_per_socket):
                for _ in range(threads_per_core):
                    rows.append(f"{cpu},{core},{sock}")
                    cpu += 1
        return "# CPU,Core,Socket\n" + "\n".join(rows)

    def test_freebsd_reads_kern_smp_cores(self):
        # FreeBSD has no lscpu: the cores come from the kern.smp.cores sysctl, which
        # counts a core once with SMT on (40 here, not the 80 logical CPUs)
        with mock.patch("resource_plan.subprocess.run", return_value=self._lscpu("40\n")) as run, \
             mock.patch.object(sys, "platform", "freebsd15"), \
             mock.patch("resource_plan.os.cpu_count", return_value=80):
            self.assertEqual(physical_cpu_count(), 40)
        self.assertEqual(run.call_args.args[0], ["sysctl", "-n", "kern.smp.cores"])

    def test_counts_physical_cores_not_smt_threads(self):
        blob = self._lscpu_topology(sockets=2, cores_per_socket=16, threads_per_core=2)
        with mock.patch("resource_plan.subprocess.run", return_value=self._lscpu(blob)), \
             mock.patch.object(sys, "platform", "linux"):
            self.assertEqual(physical_cpu_count(), 32)

    def test_single_socket_no_smt(self):
        blob = self._lscpu_topology(sockets=1, cores_per_socket=8, threads_per_core=1)
        with mock.patch("resource_plan.subprocess.run", return_value=self._lscpu(blob)), \
             mock.patch.object(sys, "platform", "linux"):
            self.assertEqual(physical_cpu_count(), 8)

    def test_skips_offline_core_socket_fields(self):
        # VMs / large NUMA boxes emit "-" for offline core or socket IDs; that
        # used to raise ValueError, discard the whole parse, and fall through
        # to the single-core fallback.
        blob = "# CPU,Core,Socket\n0,0,0\n1,-,0\n2,1,0\n3,1,0\n"
        with mock.patch("resource_plan.subprocess.run", return_value=self._lscpu(blob)), \
             mock.patch.object(sys, "platform", "linux"):
            self.assertEqual(physical_cpu_count(), 2)

    def test_lscpu_missing_falls_back_to_logical_not_silent_one(self):
        # The bug: lscpu absent -> os.cpu_count() or 1. On a constrained box
        # os.cpu_count() can be 1. We still must never silently pick 1 without
        # a warning, and when logical cores exist they must be used.
        import os
        with mock.patch("resource_plan.subprocess.run", side_effect=FileNotFoundError), \
             mock.patch.object(sys, "platform", "linux"), \
             mock.patch("resource_plan.os.cpu_count", return_value=16), \
             mock.patch("sys.stderr"):
            self.assertEqual(physical_cpu_count(), 16)

    def test_zero_logical_cores_warns_and_returns_one(self):
        # The genuine degenerate case: no probe works and os.cpu_count() is
        # None/1. Must return 1 (engine needs a positive team size) but warn.
        with mock.patch("resource_plan.subprocess.run", side_effect=FileNotFoundError), \
             mock.patch.object(sys, "platform", "linux"), \
             mock.patch("resource_plan.os.cpu_count", return_value=None), \
             mock.patch("sys.stderr"):
            self.assertEqual(physical_cpu_count(), 1)

    @staticmethod
    def _darwin(values):
        def sysctl(command, **kwargs):
            if command[-1] not in values:
                raise subprocess.CalledProcessError(1, command)
            return subprocess.CompletedProcess(args=command, returncode=0,
                                               stdout=f"{values[command[-1]]}\n", stderr="")
        return sysctl

    def test_apple_silicon_prefers_performance_cores(self):
        # an M1 Max: 8 P-cores and 2 E-cores, hw.physicalcpu 10
        values = {"hw.nperflevels": 2, "hw.perflevel0.logicalcpu": 8, "hw.perflevel1.logicalcpu": 2,
                  "hw.physicalcpu": 10}
        with mock.patch("resource_plan.subprocess.run", side_effect=self._darwin(values)), \
             mock.patch.object(sys, "platform", "darwin"):
            self.assertEqual(physical_cpu_count(), 8)

    def test_apple_silicon_three_tiers_takes_every_tier_but_efficiency(self):
        # #2194, an M6: 2 Super, 4 Performance, 6 Efficiency; perflevel0 alone gave 2
        values = {"hw.nperflevels": 3, "hw.perflevel0.logicalcpu": 2, "hw.perflevel1.logicalcpu": 4,
                  "hw.perflevel2.logicalcpu": 6, "hw.physicalcpu": 12}
        with mock.patch("resource_plan.subprocess.run", side_effect=self._darwin(values)), \
             mock.patch.object(sys, "platform", "darwin"):
            self.assertEqual(physical_cpu_count(), 6)

    def test_apple_tiers_are_picked_by_name(self):
        # #2938, an M5 Pro: Super and Performance, no efficiency tier; the last-tier rule gave 6
        m5_pro = {"hw.nperflevels": 2, "hw.perflevel0.logicalcpu": 6, "hw.perflevel0.name": "Super",
                  "hw.perflevel1.logicalcpu": 12, "hw.perflevel1.name": "Performance",
                  "hw.physicalcpu": 18}
        m1_max = {"hw.nperflevels": 2, "hw.perflevel0.logicalcpu": 8, "hw.perflevel0.name": "Performance",
                  "hw.perflevel1.logicalcpu": 2, "hw.perflevel1.name": "Efficiency", "hw.physicalcpu": 10}
        for values, want in ((m5_pro, 18), (m1_max, 8)):
            with mock.patch("resource_plan.subprocess.run", side_effect=self._darwin(values)), \
                 mock.patch.object(sys, "platform", "darwin"):
                self.assertEqual(physical_cpu_count(), want)

    def test_apple_team_rule_matches_omp_tune(self):
        # the cases tests/test_omp_tune.c holds coli_apple_team to
        from resource_plan import apple_team
        cases = [([(8, "Performance"), (2, "Efficiency")], 8),
                 ([(2, "Super"), (4, "Performance"), (6, "Efficiency")], 6),
                 ([(6, "Super"), (12, "Performance")], 18),
                 ([(6, None), (12, None)], 6),
                 ([(2, "Super"), (4, None), (6, "Efficiency")], 6),
                 ([(8, None)], 8),
                 ([(4, "Efficiency")], 4)]
        for tiers, want in cases:
            with self.subTest(tiers=tiers):
                self.assertEqual(apple_team(tiers), want)

    def test_apple_one_tier_is_every_core_and_older_macos_reads_perflevel0(self):
        one = {"hw.nperflevels": 1, "hw.perflevel0.logicalcpu": 8, "hw.physicalcpu": 8}
        old = {"hw.perflevel0.logicalcpu": 6, "hw.physicalcpu": 8}   # no hw.nperflevels
        for values, want in ((one, 8), (old, 6)):
            with mock.patch("resource_plan.subprocess.run", side_effect=self._darwin(values)), \
                 mock.patch.object(sys, "platform", "darwin"):
                self.assertEqual(physical_cpu_count(), want)


if __name__ == "__main__":
    unittest.main()


class WindowsCommitLimitTest(unittest.TestCase):
    """#1375: a 14 MB malloc failing on a 128 GB machine. Free physical memory
    is not what decides whether malloc succeeds on Windows; grantable commit
    is, and it can be far lower with a small page file."""

    def test_commit_caps_the_budget_when_lower_than_physical(self):
        self.assertEqual(windows_available_bytes(110 << 30, 40 << 30), 40 << 30)

    def test_physical_is_used_when_commit_is_larger_or_unknown(self):
        self.assertEqual(windows_available_bytes(110 << 30, 200 << 30), 110 << 30)
        self.assertEqual(windows_available_bytes(110 << 30, None), 110 << 30)

    def test_zero_commit_headroom_is_not_an_unknown_measurement(self):
        self.assertEqual(windows_available_bytes(110 << 30, 0), 0)
        self.assertEqual(windows_available_bytes(0, 40 << 30), 0)

    def test_memorystatusex_layout_is_the_documented_one(self):
        # Order matters for ctypes: a skipped field shifts every later one.
        self.assertEqual([n for n, _ in WINDOWS_MEMORYSTATUSEX_FIELDS], [
            "dwLength", "dwMemoryLoad", "ullTotalPhys", "ullAvailPhys",
            "ullTotalPageFile", "ullAvailPageFile", "ullTotalVirtual",
            "ullAvailVirtual", "ullAvailExtendedVirtual"])


def vm_stat_output(free, active, inactive, speculative, wired, purgeable, file_backed,
                   compressor, anonymous=0, page=16384):
    """vm_stat's output, in its order and its format (printf "%-30s %16llu.").
    Pages free is free_count - speculative_count, File-backed pages is
    external_page_count; no identity ties them to the queues (whether the
    external count holds the speculative pages depends on the macOS version)."""
    rows = (("Pages free", free), ("Pages active", active), ("Pages inactive", inactive),
            ("Pages speculative", speculative), ("Pages throttled", 0),
            ("Pages wired down", wired), ("Pages purgeable", purgeable),
            ('"Translation faults"', 412345678), ("Pages copy-on-write", 15071823),
            ("Pages zero filled", 165834917), ("Pages reactivated", 4196520),
            ("Pages purged", 2289932), ("File-backed pages", file_backed),
            ("Anonymous pages", anonymous), ("Pages stored in compressor", 3 * compressor),
            ("Pages occupied by compressor", compressor), ("Decompressions", 2973697),
            ("Compressions", 4876563), ("Pageins", 5524149), ("Pageouts", 98286),
            ("Swapins", 0), ("Swapouts", 0))
    return (f"Mach Virtual Memory Statistics: (page size of {page} bytes)\n" +
            "".join(f"{name + ':':<30} {count:>16}.\n" for name, count in rows))


# Synthetic fixtures: neither report posted vm_stat. From #2785: a 16 GB M1 Pro
# (2^20 pages of 16 KiB), and a dev figure (5.5 GB, a 4.84 GB budget) inside the
# 4.6-6.3 GB budget its `coli plan` saw. The rest is ours, chosen to show the
# mechanism: right after a run, 7 GB of the model's file pages are still in the
# active queue.
MAC16_AFTER_RUN = vm_stat_output(free=40000, active=577576, inactive=276000, speculative=15000,
                                 wired=110000, purgeable=5000, file_backed=626387,
                                 compressor=30000, anonymous=242189)
# The same synthetic Mac minutes later: 400000 of those pages have aged into the
# inactive queue.
MAC16_AGED = vm_stat_output(free=40000, active=177576, inactive=676000, speculative=15000,
                            wired=110000, purgeable=5000, file_backed=626387, compressor=30000,
                            anonymous=242189)
# From #1614 run 1: 48 GB, browsers open, 8.3 GiB in the compressor, free +
# inactive 32.5 GiB. The free/file-backed split is ours (the report has none):
# here most of the inactive queue is anonymous. Were it file-backed, the new
# figure would stay near 32 GiB.
MAC48_DIRTY = vm_stat_output(free=300000, active=271728, inactive=1830000, speculative=20000,
                             wired=180000, purgeable=10000, file_backed=450000,
                             compressor=544000, anonymous=1671728)
# Measured by a reviewer on a Mac mini M4, macOS 15.6. Pages free (36277 against
# free_count - speculative_count 36233), File-backed pages (225055 against
# external_page_count 224891: not external + speculative, 248700), Anonymous
# pages and the active + inactive + speculative total (325300) are vm_stat's;
# speculative 23809, inactive, active and purgeable 2 are derived from the
# reported host_statistics64 figures; wired and the compressor are ours, unread.
# The C rule on the raw counters gave 4278288384 bytes, 0.08% below this text.
MAC_M4_15_6 = vm_stat_output(free=36277, active=36487, inactive=265004, speculative=23809,
                             wired=150000, purgeable=2, file_backed=225055,
                             compressor=200000, anonymous=353884)


class DarwinAvailableMemoryTest(unittest.TestCase):
    """#2785, #1614: on macOS what can be planned is Pages free + File-backed
    pages + Pages purgeable. The inactive queue mixes file pages, which macOS
    can drop, with anonymous pages, which it can only compress or swap."""

    def available(self, vm_stat):
        """memory_available() on a Mac: no /proc/meminfo, vm_stat's output."""
        result = subprocess.CompletedProcess(args=["vm_stat"], returncode=0,
                                             stdout=vm_stat, stderr="")
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(sys, "platform", "darwin"), \
             mock.patch("resource_plan.subprocess.run", return_value=result) as run:
            available = memory_available(meminfo_path=Path(tmp) / "meminfo")
        self.assertEqual(run.call_args.args[0], ["vm_stat"])
        return available

    def test_free_file_backed_and_purgeable_pages(self):
        self.assertEqual(darwin_available_bytes(MAC16_AFTER_RUN), (40000 + 626387 + 5000) * 16384)
        self.assertEqual(darwin_available_bytes(MAC48_DIRTY), (300000 + 450000 + 10000) * 16384)
        # an Intel Mac's 4 KiB pages; no vm_stat output is no measurement
        self.assertEqual(darwin_available_bytes(vm_stat_output(1, 0, 0, 0, 0, 0, 0, 0, page=4096)),
                         4096)
        self.assertIsNone(darwin_available_bytes(""))

    def test_a_model_cache_still_active_is_available(self):
        # dev's free + inactive + speculative + purgeable reads 5.5 GB here, a
        # budget in the range #2785's `coli plan` saw. Its 0 slots came mostly
        # from the planner's runtime reserve; this fixture shows the active file
        # pages the old sum leaves out (our assumption, not measured on that Mac)
        self.assertEqual(self.available(MAC16_AFTER_RUN), 671387 * 16384)   # 11.0 GB

    def test_pages_aging_into_inactive_do_not_move_it(self):
        # the old sum goes from 5.5 to 12.1 GB as the pages age: our hypothesis
        # for #2785's automatic OLMoE cache of 42, 60 and 64 slots within minutes
        self.assertEqual(self.available(MAC16_AGED), self.available(MAC16_AFTER_RUN))

    def test_anonymous_inactive_pages_are_not_available(self):
        # #1614 run 1 accepted RAM_GB=32 at 32.5 GiB of free + inactive, then
        # compressed and swapped 3 GiB. Below 32 GiB here only because this
        # fixture's inactive queue is mostly anonymous; the report does not say
        self.assertEqual(self.available(MAC48_DIRTY), 760000 * 16384)   # 11.6 GiB
        self.assertLess(self.available(MAC48_DIRTY), 32 << 30)

    def test_speculative_pages_counted_at_most_once(self):
        # macOS 15.6: File-backed pages is external_page_count without the
        # speculative pages, and Pages free leaves them out too. The figure is
        # the reviewer's vm_stat rule to the byte, and Pages speculative is
        # never read, so no macOS version can count it twice
        self.assertEqual(self.available(MAC_M4_15_6), 4281696256)   # (36277 + 225055 + 2) pages
        moved = MAC_M4_15_6.replace(f"{23809:>16}.", f"{123809:>16}.")
        self.assertNotEqual(moved, MAC_M4_15_6)
        self.assertEqual(darwin_available_bytes(moved), 4281696256)


class LargestContextTest(unittest.TestCase):
    """resource_plan.largest_context: the context a refused Qwen3.8 launch can start with (#3436)."""

    @staticmethod
    def plans(slots_at):
        asked = []

        def build(context):
            asked.append(context)
            return {"tiers": {"ram": {"cache_slots_per_layer": slots_at(context)}}}
        return build, asked

    def test_the_largest_multiple_of_1024_with_a_slot(self):
        from resource_plan import largest_context
        # one slot while the context leaves 10000 of 100000: 89088 the last multiple of 1024
        build, asked = self.plans(lambda c: max(0, (100_000 - c) // 10_000))
        self.assertEqual(largest_context(build, 128000), 89088)
        self.assertLessEqual(len(asked), 9)   # 4096 first, then a bisection

    def test_none_when_not_even_the_floor_starts(self):
        from resource_plan import largest_context
        build, asked = self.plans(lambda c: 0)
        self.assertIsNone(largest_context(build, 128000))
        self.assertEqual(asked, [4096])
        build, asked = self.plans(lambda c: 5)
        self.assertIsNone(largest_context(build, 4096))   # nothing below the floor to offer
        self.assertEqual(asked, [])

    def test_a_slot_count_is_an_integer(self):
        from resource_plan import plan_has_cache_slot
        for slots, has in ((1, True), (0, False), (True, False), (None, False), (2.0, False)):
            with self.subTest(slots=slots):
                self.assertEqual(plan_has_cache_slot({"tiers": {"ram": {"cache_slots_per_layer": slots}}}), has)
