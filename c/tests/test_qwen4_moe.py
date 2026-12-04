"""Unit tests for Qwen/Qwen4-35B-A3B (qwen4_moe) support across Colibri."""
import json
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


if __name__ == "__main__":
    unittest.main()
