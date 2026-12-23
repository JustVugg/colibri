"""Unit tests for Qwen/Qwen4-35B-A3B (qwen4_moe) support across Colibri."""
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

C_DIR = Path(__file__).resolve().parent.parent
if str(C_DIR) not in sys.path:
    sys.path.insert(0, str(C_DIR))
if str(C_DIR / "tools") not in sys.path:
    sys.path.insert(0, str(C_DIR / "tools"))
if str(C_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(C_DIR / "tests"))

import doctor
import family_registry
import gguf_import
import openai_server as srv


def _qwen4_config():
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "image_token_id": 248056,
        "model_type": "qwen4_moe",
        "text_config": {
            "attention_bias": False,
            "bos_token_id": 248044,
            "eos_token_id": 248044,
            "full_attention_interval": 4,
            "hc_count": 4,
            "hc_lowrank": 256,
            "head_dim": 256,
            "heads_per_ngram": 8,
            "hidden_act": "silu",
            "hidden_size": 2048,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "layer_types": ["linear_attention" if (i + 1) % 4 else "full_attention" for i in range(40)],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "max_position_embeddings": 1048576,
            "model_type": "qwen4_moe_text",
            "moe_intermediate_size": 512,
            "mtp": {"hybrid": True, "layer_types": ["full_attention"], "num_hidden_layers": 1, "rope_theta": 10000000},
            "mtp_num_hidden_layers": 1,
            "ngram_size": 3,
            "num_attention_heads": 16,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 40,
            "num_key_value_heads": 2,
            "output_gate_type": "sigmoid",
            "partial_rotary_factor": 0.25,
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": 2048,
            "ple_layer_ids": [2],
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default",
            },
            "shared_expert_intermediate_size": 512,
            "split_ngram_parts": 128,
            "tie_word_embeddings": False,
            "vocab_size": 248320,
        },
        "vision_config": {
            "depth": 27,
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "model_type": "qwen4_moe_vision",
            "num_heads": 16,
            "num_position_embeddings": 2304,
            "out_hidden_size": 2048,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
    }


class TestQwen4MoeSupport(unittest.TestCase):
    def test_family_registry_resolves_qwen4_35b_a3b(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "config.json").write_text(json.dumps(_qwen4_config()), encoding="utf-8")
            resolved = family_registry.resolve_model(p)
            self.assertEqual(resolved.descriptor.id, "qwen38")
            self.assertEqual(resolved.family_config["model_type"], "qwen4_moe_text")
            self.assertEqual(family_registry.display_for(resolved), ("Qwen4-35B-A3B", "35B"))
            self.assertEqual(family_registry.default_model_id(resolved), "qwen4-35b-a3b-colibri")
            geom = family_registry.planner_geometry(resolved, 1048576)
            self.assertEqual(geom.configured_experts, 256)
            self.assertFalse(geom.dense)
            self.assertGreater(geom.context_state_bytes, 0)
            # served, K and V are kept as float16 (Q38Kv): their float32 bytes are halved_state_bytes,
            # the index keys stay float32; Q38_KV=f32 keeps the float32 state
            c = resolved.family_config
            full = sum(k != "linear_attention" for k in c["layer_types"])
            kv = full * 1048576 * 2 * c["num_key_value_heads"] * c["head_dim"] * 4
            self.assertEqual(geom.halved_state_bytes, kv)
            import resource_plan
            from resource_plan import _engine_state_bytes
            with patch.object(resource_plan.sys, "platform", "linux"):
                self.assertEqual(_engine_state_bytes("qwen38", geom.context_state_bytes, {}, geom.halved_state_bytes),
                                 geom.context_state_bytes - kv // 2)
            self.assertEqual(_engine_state_bytes("qwen38", geom.context_state_bytes, {"Q38_KV": "f32"},
                                                 geom.halved_state_bytes), geom.context_state_bytes)
            # a Mac's Metal attention reads float32 caches, so unset Q38_KV counts floats there (#3366)
            with patch.object(resource_plan.sys, "platform", "darwin"):
                self.assertEqual(_engine_state_bytes("qwen38", geom.context_state_bytes, {}, geom.halved_state_bytes),
                                 geom.context_state_bytes)
                for env in ({"COLI_METAL": "0"}, {"Q38_KV": "f16"}):
                    self.assertEqual(_engine_state_bytes("qwen38", geom.context_state_bytes, env, geom.halved_state_bytes),
                                     geom.context_state_bytes - kv // 2)

    def test_chat_context_counts_the_state_as_the_engine_holds_it(self):
        # #3436: a Radeon 780M box with about 10 GB free. 65536 is 3.0 GB of float32 state, more than a
        # quarter of it, and 1.7 GB as the served engine holds it (K and V as float16): 65536 for a
        # coding agent's prompt, not 32768. Where CUDA runs it, or with Q38_KV=f32, the float32 steps.
        # The box runs Linux: on a Mac the state counts as float32, Metal's (#3366), whatever runs the tests.
        import resource_plan
        from resource_plan import GB, chat_context
        with tempfile.TemporaryDirectory() as d, patch.object(resource_plan.sys, "platform", "linux"):
            (Path(d) / "config.json").write_text(json.dumps(_qwen4_config()), encoding="utf-8")
            context, why = chat_context(d, {"COLI_VULKAN": "1"}, available=10 * GB)
            self.assertEqual(context, 65536)
            self.assertIn("65536 tokens of context (1.7 GB of conversation state", why)
            self.assertEqual(chat_context(d, {"COLI_CUDA": "1"}, available=10 * GB)[0], 32768)
            self.assertEqual(chat_context(d, {"Q38_KV": "f32"}, available=10 * GB)[0], 32768)

    def test_detect_chat_flavor_qwen4_from_config_and_compat_template(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "config.json").write_text(json.dumps(_qwen4_config()), encoding="utf-8")
            self.assertEqual(srv.detect_chat_flavor("qwen38", str(p)), "qwen4")

        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "config.json").write_text(json.dumps({"model_type": "qwen4_exp_text"}), encoding="utf-8")
            (p / "tokenizer-compat").mkdir()
            (p / "tokenizer-compat" / "chat_template.jinja").write_text(
                "{#- Qwen4 Jinja chat template for compatibility only. -#}\n", encoding="utf-8"
            )
            self.assertEqual(srv.detect_chat_flavor("qwen38", str(p)), "qwen4")

    def test_render_chat_qwen4_and_tool_parsing(self):
        tool = {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        }
        prompt = srv.render_chat_qwen4(
            [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Rome?"},
            ],
            tools=[tool],
        )
        self.assertTrue(prompt.startswith("<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n"))
        self.assertIn("<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nRome?<|im_end|>\n", prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n<think>"))

        off = srv.render_chat_qwen4([{"role": "user", "content": "Hi"}], enable_thinking=False)
        self.assertTrue(off.startswith("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"))
        self.assertTrue(off.endswith("<|im_start|>assistant\n<think></think>"))

        with patch("openai_server.ARCH", "qwen38"), patch("openai_server.CHAT_FLAVOR", "qwen4"):
            self.assertEqual(srv.default_reasoning_effort(), "high")
            reply = "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>"
            text, calls = srv.parse_arch_tool_calls(reply, [tool])
            self.assertEqual(text, "")
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["function"]["name"], "get_weather")
            self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Rome"})
            # Qwen4 occasionally omits '>' on <parameter=key\n before HTML/XML '<' values
            missing_gt = "<tool_call>\n<function=get_weather>\n<parameter=city\nRome\n</parameter>\n</function>\n</tool_call>"
            text2, calls2 = srv.parse_arch_tool_calls(missing_gt, [tool])
            self.assertEqual(text2, "")
            self.assertEqual(len(calls2), 1)
            self.assertEqual(json.loads(calls2[0]["function"]["arguments"]), {"city": "Rome"})

    def test_gguf_import_qwen4_pre_tokenizer_and_config(self):
        pre = gguf_import.pre_tokenizer("qwen4")
        self.assertEqual(pre["type"], "Sequence")
        self.assertEqual(gguf_import.PRE_MODEL["qwen4"], {"ignore_merges": True})
        self.assertIn("qwen4moe", gguf_import.ARCHES)
        self.assertIn("qwen4moe", gguf_import.COPY_UNREAD)
        meta = {
            "general.basename": "Qwen4",
            "qwen4exp.block_count": 40,
            "qwen4exp.context_length": 1048576,
            "qwen4exp.embedding_length": 2048,
            "qwen4exp.attention.head_count": 16,
            "qwen4exp.attention.head_count_kv": 2,
            "qwen4exp.attention.key_length": 256,
            "qwen4exp.rope.dimension_count": 64,
            "qwen4exp.rope.freq_base": 10000000.0,
            "qwen4exp.hyper_connection.count": 4,
            "qwen4exp.hyper_connection.low_rank": 256,
            "qwen4exp.attention.indexer.head_count": 4,
            "qwen4exp.attention.indexer.key_length": 128,
            "qwen4exp.attention.indexer.top_k": 2048,
            "qwen4exp.attention.compress_ratios": [0, 0, 0, 4] * 10,
            "qwen4exp.attention.recurrent_layers": [1, 1, 1, 0] * 10,
            "qwen4exp.expert_count": 256,
            "qwen4exp.expert_used_count": 8,
            "qwen4exp.expert_feed_forward_length": 512,
            "qwen4exp.expert_shared_feed_forward_length": 512,
            "qwen4exp.ssm.conv_kernel": 4,
            "qwen4exp.ssm.state_size": 128,
            "qwen4exp.ssm.group_count": 16,
            "qwen4exp.ssm.time_step_rank": 32,
            "qwen4exp.ssm.inner_size": 4096,
            "qwen4exp.ple.layers": [1],
            "qwen4exp.ple.ngram_size": 3,
            "qwen4exp.ple.heads_per_ngram": 8,
            "qwen4exp.ple.conv_kernel": 4,
            "qwen4exp.embedding_length_per_layer_input": 128,
        }
        tensors = {
            "token_embd.weight": {"dims": [2048, 248320]},
            "blk.3.indexer.k_proj.weight": {"dims": [2048, 128]},
        }
        cfg, layers = gguf_import.qwen4exp_config(meta, tensors)
        self.assertEqual(layers, 40)
        self.assertEqual(cfg["model_type"], "qwen4_moe_text")
        self.assertEqual(cfg["max_position_embeddings"], 1048576)
        self.assertEqual(cfg["ple_layer_ids"], [2])
        # Unsloth GGUF sets general.name = "Qwen4-35B-A3B" without general.basename
        meta2 = dict(meta)
        meta2.pop("general.basename")
        meta2["general.name"] = "Qwen4-35B-A3B"
        cfg2, _ = gguf_import.qwen4exp_config(meta2, tensors)
        self.assertEqual(cfg2["model_type"], "qwen4_moe_text")

    def test_doctor_accepts_tokenizer_compat(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "config.json").write_text(json.dumps(_qwen4_config()), encoding="utf-8")
            (p / "tokenizer-compat").mkdir()
            (p / "tokenizer-compat" / "tokenizer.json").write_text("{}", encoding="utf-8")
            rep = doctor.run_doctor(str(p), engine_path=str(C_DIR / "qwen38.c"))
            checks = {c["id"]: c for c in rep["checks"]}
            self.assertEqual(checks["model.family"]["status"], "pass")
            self.assertEqual(checks["model.tokenizer"]["status"], "pass")


def _write_mmproj(path, projector="qwen3vl_merger", width=2048, deepstack=False, temporal=True):
    """A Qwen4 mmproj as llama.cpp writes it (qwen3vl_merger), tensors zero: the importer reads
    only its metadata and the tensors' names and shapes."""
    from gguf_fixture import (METADATA_STRING, METADATA_UINT32, _align, _encode_string,
                              _encode_value)
    hidden, inter = 64, 128
    kv = [(METADATA_STRING, "general.architecture", "clip"),
          (METADATA_STRING, "clip.vision.projector_type", projector),
          (METADATA_UINT32, "clip.vision.embedding_length", hidden),
          (METADATA_UINT32, "clip.vision.block_count", 2),
          (METADATA_UINT32, "clip.vision.feed_forward_length", inter),
          (METADATA_UINT32, "clip.vision.attention.head_count", 4),
          (METADATA_UINT32, "clip.vision.patch_size", 16),
          (METADATA_UINT32, "clip.vision.spatial_merge_size", 2),
          (METADATA_UINT32, "clip.vision.projection_dim", width)]
    shapes = {"v.patch_embd.weight": [16, 16, 3, hidden], "v.patch_embd.bias": [hidden],
              "v.position_embd.weight": [hidden, 36], "v.post_ln.weight": [hidden],
              "mm.0.weight": [4 * hidden, 4 * hidden], "mm.2.weight": [4 * hidden, width]}
    if temporal:
        shapes["v.patch_embd.weight.1"] = [16, 16, 3, hidden]
    if deepstack:
        shapes["v.deepstack.0.fc1.weight"] = [4 * hidden, 4 * hidden]
    out = b"GGUF" + struct.pack("<IQQ", 3, len(shapes), len(kv))
    for vt, key, value in kv:
        out += _encode_string(key) + struct.pack("<I", vt) + _encode_value(vt, value)
    infos, offset = b"", 0
    for name, dims in shapes.items():
        infos += _encode_string(name) + struct.pack("<I", len(dims))
        infos += b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", 0, offset)
        offset = _align(offset + 4 * math.prod(dims), 32)
    out += infos
    out += b"\x00" * (_align(len(out), 32) - len(out)) + b"\x00" * offset
    Path(path).write_bytes(out)


class TestQwen4VisionImport(unittest.TestCase):
    """coli import's mmproj link for qwen4exp/qwen4moe and the config.json qwen38 reads it with."""

    META = {"general.architecture": "qwen4exp",
            "tokenizer.ggml.tokens": ["a", "b", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]}

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        # the text part as the importer writes it: head_dim 256, 64 rotary dimensions
        cfg = {"model_type": "qwen4_moe_text", "hidden_size": 2048, "head_dim": 256,
               "partial_rotary_factor": 0.25,
               "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25}}
        (self.root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    def tearDown(self):
        self.dir.cleanup()

    def mmproj(self, **kw):
        path = self.root / "mmproj-F32.gguf"
        _write_mmproj(path, **kw)
        return path

    def config(self):
        return json.loads((self.root / "config.json").read_text(encoding="utf-8"))

    def test_projector_table_names_the_merger(self):
        for arch in ("qwen4exp", "qwen4moe"):
            self.assertEqual(gguf_import.MMPROJ_PROJECTORS[arch], "qwen3vl_merger")

    def test_mmproj_of_accepts_the_qwen4_tower(self):
        self.assertEqual(gguf_import.mmproj_of(self.mmproj(), "qwen4exp"), (True, ""))
        self.assertEqual(gguf_import.mmproj_of(self.mmproj(), "qwen4moe"), (True, ""))

    def test_mmproj_of_refuses_deepstack_and_other_projectors(self):
        ok, why = gguf_import.mmproj_of(self.mmproj(deepstack=True), "qwen4exp")
        self.assertFalse(ok)
        self.assertIn("deepstack", why)
        ok, why = gguf_import.mmproj_of(self.mmproj(projector="lfm3vl"), "qwen4exp")
        self.assertFalse(ok)
        self.assertIn("'lfm3vl'", why)
        ok, why = gguf_import.mmproj_of(self.root / "missing.gguf", "qwen4exp")
        self.assertFalse(ok)

    def test_vision_config_from_the_mmproj(self):
        self.assertIsNone(gguf_import.write_qwen_vision_config(self.root, self.mmproj(), self.META))
        cfg = self.config()
        vc = cfg["vision_config"]
        self.assertEqual((vc["depth"], vc["hidden_size"], vc["intermediate_size"], vc["num_heads"]), (2, 64, 128, 4))
        self.assertEqual((vc["patch_size"], vc["spatial_merge_size"], vc["temporal_patch_size"]), (16, 2, 2))
        self.assertEqual((vc["out_hidden_size"], vc["num_position_embeddings"]), (2048, 36))
        self.assertEqual(vc["deepstack_visual_indexes"], [])
        self.assertEqual(cfg["image_token_id"], 3)
        self.assertEqual(cfg["rope_parameters"]["mrope_section"], [11, 11, 10])
        self.assertTrue(cfg["rope_parameters"]["mrope_interleaved"])
        self.assertEqual(cfg["model_type"], "qwen4_moe_text")   # the text part is untouched

    def test_single_frame_patch_embedding(self):
        self.assertIsNone(gguf_import.write_qwen_vision_config(self.root, self.mmproj(temporal=False), self.META))
        self.assertEqual(self.config()["vision_config"]["temporal_patch_size"], 1)

    def test_sections_come_from_the_model_metadata(self):
        meta = dict(self.META, **{"qwen4exp.rope.dimension_sections": [12, 10, 10, 0]})
        self.assertIsNone(gguf_import.write_qwen_vision_config(self.root, self.mmproj(), meta))
        self.assertEqual(self.config()["rope_parameters"]["mrope_section"], [12, 10, 10])

    def test_mismatches_leave_the_tower_out_without_raising(self):
        cases = [({"width": 2560}, self.META, "2560 wide"),
                 ({}, {"general.architecture": "qwen4exp", "tokenizer.ggml.tokens": ["a"]}, "<|image_pad|>"),
                 ({}, dict(self.META, **{"qwen4exp.rope.dimension_sections": [16, 16, 16, 0]}), "rotary")]
        before = (self.root / "config.json").read_text(encoding="utf-8")
        for kw, meta, needle in cases:
            with self.subTest(needle=needle):
                why = gguf_import.write_qwen_vision_config(self.root, self.mmproj(**kw), meta)
                self.assertIn(needle, why)
                # nothing written: the directory stays a text model
                self.assertEqual((self.root / "config.json").read_text(encoding="utf-8"), before)


if __name__ == "__main__":
    unittest.main()
