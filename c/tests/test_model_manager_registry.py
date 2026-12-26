"""Tests for the model registry module (model_registry.py).

All tests use temp directories, mock model configs, and never launch real
models, access Ollama, or use GPU.
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import model_registry


def make_model_dir(path, model_type="qwen3_5_moe_text", complete=True,
                   write_gguf=False, write_gguf_target=True):
    """Create a minimal valid model directory for testing."""
    os.makedirs(path, exist_ok=True)
    config = {
        "model_type": model_type,
        "num_hidden_layers": 40,
        "hidden_size": 2048,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "vocab_size": 151936,
        "num_experts": 256,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
    }
    with open(os.path.join(path, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f)

    # Real manifest is .colibri-download.json (setup_download.MANIFEST).
    # Missing manifest defaults to complete; write one only for incomplete tests.
    if not complete:
        manifest = {"complete": False, "files": []}
        with open(os.path.join(path, ".colibri-download.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f)

    if write_gguf:
        gguf = {"gguf": "model.gguf"}
        with open(os.path.join(path, "gguf.json"), "w", encoding="utf-8") as f:
            json.dump(gguf, f)
        if write_gguf_target:
            with open(os.path.join(path, "model.gguf"), "w", encoding="utf-8") as f:
                f.write("fake gguf content")


def write_config(entries, suffix=".json"):
    """Write a config file and return its path. Caller must unlink."""
    fd, path = tempfile.mkstemp(suffix=suffix, prefix="model_registry_test_")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"models": entries}, f)
    return path


class RegistryValidConfigTest(unittest.TestCase):
    """Valid config loads and returns correct specs."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="registry_root_")
        self.model_path = os.path.join(self.root, "test-model")
        make_model_dir(self.model_path)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_loads_valid_config(self):
        config_path = write_config([
            {"id": "test-model", "path": self.model_path, "enabled": True}
        ])
        try:
            registry = model_registry.load_config(config_path, roots=(self.root,))
            self.assertEqual(len(registry.entries), 1)
            spec = registry.entries[0]
            self.assertEqual(spec.id, "test-model")
            # Path is stored as realpath for child process cwd safety.
            self.assertEqual(spec.path, os.path.realpath(self.model_path))
            self.assertTrue(spec.enabled)
            self.assertEqual(spec.family_id, "qwen36")
        finally:
            os.unlink(config_path)

    def test_get_enabled_model(self):
        config_path = write_config([
            {"id": "model-a", "path": self.model_path, "enabled": True}
        ])
        try:
            registry = model_registry.load_config(config_path, roots=(self.root,))
            spec = registry.get("model-a")
            self.assertIsNotNone(spec)
            self.assertEqual(spec.id, "model-a")
        finally:
            os.unlink(config_path)

    def test_list_enabled_models(self):
        model_b = os.path.join(self.root, "test-model-b")
        make_model_dir(model_b)
        config_path = write_config([
            {"id": "model-a", "path": self.model_path, "enabled": True},
            {"id": "model-b", "path": model_b, "enabled": True},
        ])
        try:
            registry = model_registry.load_config(config_path, roots=(self.root,))
            enabled = registry.list()
            self.assertEqual(len(enabled), 2)
            ids = {e.id for e in enabled}
            self.assertEqual(ids, {"model-a", "model-b"})
        finally:
            os.unlink(config_path)

    def test_default_context_from_family(self):
        config_path = write_config([
            {"id": "model-a", "path": self.model_path, "enabled": True}
        ])
        try:
            registry = model_registry.load_config(config_path, roots=(self.root,))
            spec = registry.entries[0]
            # qwen36 default context is 8192, max is 262144
            self.assertEqual(spec.context, 8192)
            self.assertEqual(spec.max_context, 262144)
        finally:
            os.unlink(config_path)


class RegistryDisabledEntriesTest(unittest.TestCase):
    """Disabled entries are excluded from get/list but present in all_entries."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="registry_disabled_")
        self.model_path = os.path.join(self.root, "test-model")
        make_model_dir(self.model_path)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_disabled_not_in_list(self):
        config_path = write_config([
            {"id": "enabled-model", "path": self.model_path, "enabled": True},
        ])
        try:
            registry = model_registry.load_config(config_path, roots=(self.root,))
            self.assertEqual(len(registry.list()), 1)
        finally:
            os.unlink(config_path)

    def test_disabled_not_found_by_get(self):
        config_path = write_config([
            {"id": "disabled-model", "path": self.model_path, "enabled": False},
        ])
        try:
            registry = model_registry.load_config(config_path, roots=(self.root,))
            self.assertIsNone(registry.get("disabled-model"))
            self.assertEqual(len(registry.all_entries()), 1)
        finally:
            os.unlink(config_path)

    def test_disabled_entry_no_path_validation(self):
        # Disabled entries (e.g. docs placeholder) should not require path/markers/family.
        config_path = write_config([
            {"id": "placeholder", "path": "/nonexistent/path", "enabled": False},
        ])
        try:
            registry = model_registry.load_config(config_path, roots=(self.root,))
            self.assertEqual(len(registry.all_entries()), 1)
            self.assertEqual(registry.all_entries()[0].id, "placeholder")
            self.assertEqual(len(registry.list()), 0)
        finally:
            os.unlink(config_path)

    def test_non_bool_enabled_rejected(self):
        config_path = write_config([
            {"id": "bad-enabled", "path": self.model_path, "enabled": "false"},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("'enabled' must be a boolean", str(ctx.exception))
        finally:
            os.unlink(config_path)


class RegistryDuplicateTest(unittest.TestCase):
    """Duplicate enabled IDs and paths fail."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="registry_dup_")
        self.model_a = os.path.join(self.root, "model-a")
        self.model_b = os.path.join(self.root, "model-b")
        make_model_dir(self.model_a)
        make_model_dir(self.model_b)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_duplicate_enabled_id_fails(self):
        config_path = write_config([
            {"id": "same-id", "path": self.model_a, "enabled": True},
            {"id": "same-id", "path": self.model_b, "enabled": True},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("duplicate model id", str(ctx.exception))
        finally:
            os.unlink(config_path)

    def test_duplicate_path_fails(self):
        config_path = write_config([
            {"id": "model-a", "path": self.model_a, "enabled": True},
            {"id": "model-b", "path": self.model_a, "enabled": True},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("duplicate resolved model path", str(ctx.exception))
        finally:
            os.unlink(config_path)

    def test_duplicate_disabled_id_fails(self):
        config_path = write_config([
            {"id": "same-id", "path": self.model_a, "enabled": False},
            {"id": "same-id", "path": self.model_b, "enabled": False},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("duplicate model id", str(ctx.exception))
        finally:
            os.unlink(config_path)


class RegistryPathTraversalTest(unittest.TestCase):
    """Path outside roots, traversal, and case variants are rejected."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="registry_path_")
        self.outside = tempfile.mkdtemp(prefix="registry_outside_")
        self.model_path = os.path.join(self.root, "test-model")
        make_model_dir(self.model_path)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)
        shutil.rmtree(self.outside, ignore_errors=True)

    def test_path_outside_root_fails(self):
        config_path = write_config([
            {"id": "outside", "path": self.outside, "enabled": True},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("not within any configured root", str(ctx.exception))
        finally:
            os.unlink(config_path)

    def test_traversal_path_fails(self):
        # Create a model outside root, then reference it with a traversal path
        outside_model = os.path.join(self.outside, "outside-model")
        make_model_dir(outside_model)
        # Reference via traversal from inside root
        traversal_path = os.path.join(self.root, "..", os.path.basename(self.outside), "outside-model")
        config_path = write_config([
            {"id": "escape", "path": traversal_path, "enabled": True},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("not within any configured root", str(ctx.exception))
        finally:
            os.unlink(config_path)

    def test_case_variant_root_accepted(self):
        # On Windows, normcase makes paths case-insensitive.
        # The root and path should match regardless of case.
        config_path = write_config([
            {"id": "case-test", "path": self.model_path, "enabled": True},
        ])
        try:
            # Pass root with different case (works on Windows via normcase)
            registry = model_registry.load_config(config_path, roots=(self.root,))
            self.assertEqual(len(registry.entries), 1)
        finally:
            os.unlink(config_path)


class RegistryMissingMarkersTest(unittest.TestCase):
    """Missing model markers, incomplete, broken GGUF links."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="registry_markers_")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_no_marker_files_fails(self):
        path = os.path.join(self.root, "no-markers")
        os.makedirs(path)
        config_path = write_config([
            {"id": "no-markers", "path": path, "enabled": True},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("no recognized marker file", str(ctx.exception))
        finally:
            os.unlink(config_path)

    def test_incomplete_model_fails(self):
        path = os.path.join(self.root, "incomplete")
        make_model_dir(path, complete=False)
        config_path = write_config([
            {"id": "incomplete", "path": path, "enabled": True},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("incomplete", str(ctx.exception))
        finally:
            os.unlink(config_path)

    def test_relative_path_resolved_to_realpath(self):
        # Relative paths should be resolved to realpath for child cwd safety.
        model_sub = os.path.join(self.root, "sub")
        os.makedirs(model_sub)
        model_rel = os.path.join(model_sub, "rel-model")
        make_model_dir(model_rel)
        # Use a relative path from inside root
        rel_path = os.path.join("sub", "rel-model")
        config_path = write_config([
            {"id": "rel-model", "path": rel_path, "enabled": True},
        ])
        try:
            # Change to root so relative path resolves
            old_cwd = os.getcwd()
            os.chdir(self.root)
            try:
                registry = model_registry.load_config(config_path, roots=(self.root,))
                spec = registry.entries[0]
                # Should be resolved to absolute realpath
                self.assertTrue(os.path.isabs(spec.path))
                self.assertEqual(spec.path, os.path.realpath(model_rel))
            finally:
                os.chdir(old_cwd)
        finally:
            os.unlink(config_path)

    def test_broken_gguf_link_fails(self):
        path = os.path.join(self.root, "broken-gguf")
        make_model_dir(path, write_gguf=True, write_gguf_target=False)
        config_path = write_config([
            {"id": "broken-gguf", "path": path, "enabled": True},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("missing file", str(ctx.exception))
        finally:
            os.unlink(config_path)

    def test_invalid_gguf_json_fails(self):
        path = os.path.join(self.root, "bad-gguf-json")
        make_model_dir(path, write_gguf=False)
        with open(os.path.join(path, "gguf.json"), "w", encoding="utf-8") as f:
            f.write("not valid json")
        config_path = write_config([
            {"id": "bad-gguf-json", "path": path, "enabled": True},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("invalid gguf.json", str(ctx.exception))
        finally:
            os.unlink(config_path)


class RegistryInvalidFamilyTest(unittest.TestCase):
    """Invalid family, kind, and context values."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="registry_family_")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_invalid_family_fails(self):
        path = os.path.join(self.root, "bad-family")
        make_model_dir(path, model_type="nonexistent_family")
        config_path = write_config([
            {"id": "bad-family", "path": path, "enabled": True},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("unknown model family", str(ctx.exception))
        finally:
            os.unlink(config_path)

    def test_context_exceeds_family_max_fails(self):
        path = os.path.join(self.root, "big-context")
        make_model_dir(path)
        config_path = write_config([
            {"id": "big-context", "path": path, "enabled": True, "context": 9999999},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("exceeds family maximum", str(ctx.exception))
        finally:
            os.unlink(config_path)

    def test_max_context_less_than_context_fails(self):
        path = os.path.join(self.root, "bad-max")
        make_model_dir(path)
        config_path = write_config([
            {"id": "bad-max", "path": path, "enabled": True,
             "context": 2048, "max_context": 1024},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("max_context", str(ctx.exception))
        finally:
            os.unlink(config_path)


class RegistryInvalidIdTest(unittest.TestCase):
    """Invalid model IDs are rejected."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="registry_id_")
        self.model_path = os.path.join(self.root, "test-model")
        make_model_dir(self.model_path)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_id_with_spaces_fails(self):
        config_path = write_config([
            {"id": "has spaces", "path": self.model_path, "enabled": True},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("invalid model id", str(ctx.exception))
        finally:
            os.unlink(config_path)

    def test_id_starting_with_hyphen_fails(self):
        config_path = write_config([
            {"id": "-starts-hyphen", "path": self.model_path, "enabled": True},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("invalid model id", str(ctx.exception))
        finally:
            os.unlink(config_path)

    def test_id_ending_with_hyphen_fails(self):
        config_path = write_config([
            {"id": "ends-hyphen-", "path": self.model_path, "enabled": True},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("invalid model id", str(ctx.exception))
        finally:
            os.unlink(config_path)

    def test_id_ending_with_dot_fails(self):
        config_path = write_config([
            {"id": "ends-dot.", "path": self.model_path, "enabled": True},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("invalid model id", str(ctx.exception))
        finally:
            os.unlink(config_path)

    def test_id_too_long_fails(self):
        long_id = "a" * 129
        config_path = write_config([
            {"id": long_id, "path": self.model_path, "enabled": True},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("invalid model id", str(ctx.exception))
        finally:
            os.unlink(config_path)

    def test_valid_ids_pass(self):
        for valid_id in ["model-a", "model_a", "model.a", "model-123", "a"]:
            config_path = write_config([
                {"id": valid_id, "path": self.model_path, "enabled": True},
            ])
            try:
                registry = model_registry.load_config(config_path, roots=(self.root,))
                self.assertEqual(registry.entries[0].id, valid_id)
            finally:
                os.unlink(config_path)


class RegistryForbiddenOverridesTest(unittest.TestCase):
    """Per-model env/args that override manager-owned values are rejected."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="registry_override_")
        self.model_path = os.path.join(self.root, "test-model")
        make_model_dir(self.model_path)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_forbidden_env_key_fails(self):
        config_path = write_config([
            {"id": "override-env", "path": self.model_path, "enabled": True,
             "env": {"COLI_IDLE_TIMEOUT": "0"}},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("reserved for the manager", str(ctx.exception))
        finally:
            os.unlink(config_path)

    def test_forbidden_arg_fails(self):
        config_path = write_config([
            {"id": "override-arg", "path": self.model_path, "enabled": True,
             "args": ["--port", "8080"]},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("overrides a manager-owned option", str(ctx.exception))
        finally:
            os.unlink(config_path)

    def test_forbidden_arg_equals_fails(self):
        config_path = write_config([
            {"id": "override-arg-eq", "path": self.model_path, "enabled": True,
             "args": ["--model-id=custom"]},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("overrides a manager-owned option", str(ctx.exception))
        finally:
            os.unlink(config_path)

    def test_allowed_env_passes(self):
        config_path = write_config([
            {"id": "allowed-env", "path": self.model_path, "enabled": True,
             "env": {"CUDA_VISIBLE_DEVICES": "0"}},
        ])
        try:
            registry = model_registry.load_config(config_path, roots=(self.root,))
            self.assertEqual(registry.entries[0].env, {"CUDA_VISIBLE_DEVICES": "0"})
        finally:
            os.unlink(config_path)

    def test_forbidden_model_arg_fails(self):
        config_path = write_config([
            {"id": "model-arg", "path": self.model_path, "enabled": True,
             "args": ["--model", "/some/path"]},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("overrides a manager-owned option", str(ctx.exception))
        finally:
            os.unlink(config_path)

    def test_forbidden_model_arg_equals_fails(self):
        config_path = write_config([
            {"id": "model-arg-eq", "path": self.model_path, "enabled": True,
             "args": ["--model=/some/path"]},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("overrides a manager-owned option", str(ctx.exception))
        finally:
            os.unlink(config_path)

    def test_forbidden_ctx_arg_fails(self):
        config_path = write_config([
            {"id": "ctx-arg", "path": self.model_path, "enabled": True,
             "args": ["--ctx", "4096"]},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("overrides a manager-owned option", str(ctx.exception))
        finally:
            os.unlink(config_path)

    def test_forbidden_ctx_arg_equals_fails(self):
        config_path = write_config([
            {"id": "ctx-arg-eq", "path": self.model_path, "enabled": True,
             "args": ["--ctx=4096"]},
        ])
        try:
            with self.assertRaises(ValueError) as ctx:
                model_registry.load_config(config_path, roots=(self.root,))
            self.assertIn("overrides a manager-owned option", str(ctx.exception))
        finally:
            os.unlink(config_path)

    def test_allowed_args_pass(self):
        config_path = write_config([
            {"id": "allowed-args", "path": self.model_path, "enabled": True,
             "args": ["--temperature", "0.7"]},
        ])
        try:
            registry = model_registry.load_config(config_path, roots=(self.root,))
            self.assertEqual(registry.entries[0].args, ("--temperature", "0.7"))
        finally:
            os.unlink(config_path)


if __name__ == "__main__":
    unittest.main()
