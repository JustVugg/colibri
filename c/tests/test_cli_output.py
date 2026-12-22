import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr
from importlib.machinery import SourceFileLoader
from pathlib import Path
from unittest import mock


HERE = Path(__file__).resolve().parent.parent
CLI = HERE / "coli"


class CliOutputLanguageTest(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(CLI), *args],
            cwd=HERE,
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=False,
            timeout=10,
        )

    def test_help_is_english(self):
        result = self.run_cli("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("run GLM-5.2 locally", result.stdout)
        self.assertIn("automatically apply the RAM/VRAM plan", result.stdout)
        self.assertNotIn("modello", result.stdout.lower())
        self.assertNotIn("motore", result.stdout.lower())

    def test_serve_help_includes_allowed_host(self):
        result = self.run_cli("serve", "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--allowed-host", result.stdout)

    def test_attachment_flags_are_mutually_exclusive(self):
        for command in ("chat", "tui"):
            with self.subTest(command=command):
                result = self.run_cli(command, "--attach", "--no-attach")
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("not allowed with argument", result.stderr)

    def test_tune_help_describes_measured_safe_profile(self):
        result = self.run_cli("tune", "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("fastest quality-preserving execution profile", result.stdout)
        self.assertIn("--min-gain", result.stdout)

    def test_info_status_is_english(self):
        with tempfile.TemporaryDirectory() as model:
            result = self.run_cli("info", "--model", model)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("config.json is missing", result.stdout)
        self.assertIn("disk", result.stdout)
        self.assertIn("engine", result.stdout)

    def test_info_without_config_names_no_engine(self):
        """A directory of shards without config.json used to show the GLM engine
        as if it were the one to run: the family is unknown, so the engine is
        unknown, and the line must say what to copy where."""
        with tempfile.TemporaryDirectory() as model:
            for i in (1, 2):
                (Path(model) / f"model-0000{i}-of-00002.safetensors").write_bytes(b"\0" * 8)
            result = self.run_cli("info", "--model", model)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("unknown until config.json is present", result.stdout)
        self.assertIn("2 shard(s) found here", result.stdout)
        self.assertIn("model.safetensors.index.json", result.stdout)
        self.assertNotIn("ready", result.stdout)
        self.assertNotIn("not built", result.stdout)

    def test_chat_without_config_says_what_to_copy(self):
        with tempfile.TemporaryDirectory() as model:
            (Path(model) / "tokenizer.json").write_text("{}", encoding="utf-8")
            result = self.run_cli("run", "--model", model, "hello")
        self.assertNotEqual(result.returncode, 0)
        out = result.stdout + result.stderr
        self.assertIn("cannot read config.json", out)
        self.assertIn("coli picks the engine from config.json", out)

    def test_info_reads_registered_nested_text_config(self):
        with tempfile.TemporaryDirectory() as model:
            (Path(model) / "config.json").write_text(json.dumps({
                "model_type": "qwen4_exp",
                "text_config": {
                    "model_type": "qwen4_exp_text",
                    "hidden_size": 2560,
                    "num_hidden_layers": 48,
                    "num_experts": 512,
                    "num_experts_per_tok": 10,
                },
            }), encoding="utf-8")
            result = self.run_cli("info", "--model", model)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("hidden 2560 · 48 layer · 512 expert/layer · top-10",
                      result.stdout)
        self.assertNotIn("hidden None", result.stdout)

    def test_missing_model_error_is_english(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_model = str(Path(directory) / "missing-model")
            result = self.run_cli("run", "--model", missing_model, "hello")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("model not found", result.stderr)
        self.assertIn("set COLI_MODEL or use --model", result.stderr)


class InteractivePromptTest(unittest.TestCase):
    """Pasted prompts stay intact and render predictably in the TUI box."""

    @classmethod
    def setUpClass(cls):
        loader = SourceFileLoader("coli_prompt_under_test", str(CLI))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        cls.coli = importlib.util.module_from_spec(spec)
        loader.exec_module(cls.coli)

    def test_prompt_box_preserves_newlines_and_indentation(self):
        lines = self.coli.prompt_box_lines("int main() {\n  return 0;\n}", 20)
        self.assertEqual(lines, ["int main() {", "  return 0;", "}"])

    def test_prompt_box_wraps_long_lines_without_collapsing_whitespace(self):
        lines = self.coli.prompt_box_lines("    return a_long_name;", 10)
        self.assertEqual(lines, ["    return", " a_long_na", "me;"])

    def test_prompt_input_rows_accounts_for_explicit_lines(self):
        self.assertEqual(self.coli.prompt_input_rows("one\ntwo", 80), 2)
        self.assertEqual(self.coli.prompt_input_rows("x" * 80, 80), 2)

    def test_read_prompt_collects_lines_already_queued_after_first(self):
        import io
        import select

        stream = io.StringIO("second\nthird\n")
        with mock.patch.object(self.coli, "TTY", True), \
             mock.patch.object(self.coli.sys, "platform", "freebsd"), \
             mock.patch("builtins.input", return_value="first"), \
             mock.patch.object(self.coli.sys, "stdin", stream), \
             mock.patch.object(select, "select", side_effect=(
                 ([stream], [], []), ([stream], [], []), ([], [], []),
             )):
            self.assertEqual(self.coli.read_prompt(), "first\nsecond\nthird")


class ChatCapForwardingTest(unittest.TestCase):
    """#379/#386 r2 (F9): `coli chat` on a non-glm model spawns openai_server
    as its local server. An explicit --cap must ride along on that command
    line (it was silently eaten for years -- keeping it is a DISCLOSED
    behavior change: a long-ignored `coli chat --cap 32` now takes effect),
    and an absent --cap must stay absent so openai_server's arch-keyed
    default (cap_for_arch) applies. This drives the real cmd_chat with the
    process boundary faked, and pins the argv it builds."""

    @classmethod
    def setUpClass(cls):
        loader = SourceFileLoader("coli_cli_under_test", str(CLI))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        cls.coli = importlib.util.module_from_spec(spec)
        loader.exec_module(cls.coli)

    def _chat_server_cmd(self, cap):
        coli = self.coli
        captured = {}

        class FakeProc:
            def __init__(self, cmd, **_kw):
                captured["cmd"] = cmd
                Path(cmd[cmd.index("--ready-file") + 1]).write_text(
                    json.dumps({"port": 49152}), encoding="utf-8")
            def poll(self):
                return None
            def terminate(self):
                pass
            def wait(self, timeout=None):
                return 0
            def kill(self):
                pass

        class FakeSpinner:
            def __init__(self, *_a, **_k):
                pass
            def start(self):
                pass
            def stop(self):
                pass

        model = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, model, ignore_errors=True)
        (Path(model) / "config.json").write_text(json.dumps({"model_type": "inkling"}))
        args = types.SimpleNamespace(model=model, cap=cap, ngen=256, api_key=None,
                                     no_attach=False, attach=None)
        with mock.patch.object(coli, "need_model"), \
             mock.patch.object(coli, "banner"), \
             mock.patch.object(coli, "engine_for", return_value="/stub/inkling"), \
             mock.patch.object(coli, "env_for_engine", return_value={}), \
             mock.patch.object(coli, "server_probe", side_effect=AssertionError("unexpected probe")), \
             mock.patch.object(coli, "chat_attached") as attached, \
             mock.patch.object(coli, "Spinner", FakeSpinner), \
             mock.patch("subprocess.Popen", FakeProc):
            coli.cmd_chat(args)
        attached.assert_called_once_with(args, "http://127.0.0.1:49152", "inkling-colibri")
        return captured["cmd"]

    def test_explicit_cap_rides_along(self):
        cmd = self._chat_server_cmd(cap=32)
        self.assertIn("--cap", cmd)
        self.assertEqual(cmd[cmd.index("--cap") + 1], "32")
        self.assertEqual(cmd[cmd.index("--arch") + 1], "inkling")

    def test_explicit_cap_zero_rides_along(self):
        # explicit 0 = upstream RAM-auto for inkling, by request (#386 r2, F8)
        cmd = self._chat_server_cmd(cap=0)
        self.assertEqual(cmd[cmd.index("--cap") + 1], "0")

    def test_absent_cap_stays_absent(self):
        cmd = self._chat_server_cmd(cap=None)
        self.assertNotIn("--cap", cmd)

    def test_private_gateway_does_not_reuse_the_public_port(self):
        cmd = self._chat_server_cmd(cap=None)
        self.assertEqual(cmd[cmd.index("--port") + 1], "0")
        self.assertIn("--ready-file", cmd)


class ChatAttachmentPolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        loader = SourceFileLoader("coli_attachment_under_test", str(CLI))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        cls.coli = importlib.util.module_from_spec(spec)
        loader.exec_module(cls.coli)

    def arguments(self, **overrides):
        values = dict(model="requested-model", cap=None, ngen=16,
                      api_key="private-test-key", no_attach=False, attach=None)
        values.update(overrides)
        return types.SimpleNamespace(**values)

    def test_default_chat_never_probes_an_existing_listener(self):
        coli = self.coli
        args = self.arguments()
        with mock.patch.object(coli, "server_probe", return_value="other-model") as probe, \
             mock.patch.object(coli, "server_restarting") as restarting, \
             mock.patch.object(coli, "server_model_entry", return_value={}), \
             mock.patch.object(coli, "chat_attached") as attached, \
             mock.patch.object(coli, "banner"), \
             mock.patch.object(coli, "need_model", side_effect=SystemExit("private path")) as need:
            with self.assertRaisesRegex(SystemExit, "private path"):
                coli.cmd_chat(args)
        need.assert_called_once_with("requested-model")
        probe.assert_not_called()
        restarting.assert_not_called()
        attached.assert_not_called()

    def test_no_attach_remains_compatible(self):
        coli = self.coli
        with mock.patch.object(coli, "server_probe") as probe, \
             mock.patch.object(coli, "need_model", side_effect=SystemExit("private path")):
            with self.assertRaisesRegex(SystemExit, "private path"):
                coli.cmd_chat(self.arguments(no_attach=True))
        probe.assert_not_called()

    def test_explicit_chat_attachment_keeps_the_selected_server(self):
        coli = self.coli
        for base in ("http://127.0.0.1:8000", "https://chosen.example"):
            with self.subTest(base=base):
                args = self.arguments(attach=base)
                with mock.patch.object(coli, "server_probe", return_value="chosen-model") as probe, \
                     mock.patch.object(coli, "server_model_entry", return_value={}), \
                     mock.patch.object(coli, "chat_attached") as attached, \
                     mock.patch.object(coli, "need_model") as need, \
                     mock.patch.object(coli, "banner"):
                    coli.cmd_chat(args)
                probe.assert_called_once_with(base, "private-test-key")
                attached.assert_called_once_with(args, base, "chosen-model")
                need.assert_not_called()

    def test_missing_explicit_server_does_not_fall_back_to_another_model(self):
        coli = self.coli
        with mock.patch.object(coli, "server_probe", return_value=None), \
             mock.patch.object(coli, "server_restarting", return_value=False), \
             mock.patch.object(coli, "need_model") as need:
            with self.assertRaisesRegex(SystemExit, "--attach: no coli serve"):
                coli.cmd_chat(self.arguments(attach="http://127.0.0.1:8000"))
        need.assert_not_called()

    def test_default_tui_never_probes_an_existing_listener(self):
        coli = self.coli
        with mock.patch.object(coli, "tui_binary", return_value=str(CLI)), \
             mock.patch.object(coli, "server_probe", return_value="other-model") as probe, \
             mock.patch.object(coli, "run_tui") as run, \
             mock.patch.object(coli, "need_model", side_effect=SystemExit("private path")):
            with self.assertRaisesRegex(SystemExit, "private path"):
                coli.cmd_tui(self.arguments())
        probe.assert_not_called()
        run.assert_not_called()

    def test_explicit_tui_attachment_still_works(self):
        coli = self.coli
        args = self.arguments(attach="http://127.0.0.1:8000")
        with mock.patch.object(coli, "tui_binary", return_value=str(CLI)), \
             mock.patch.object(coli, "server_probe", return_value="chosen-model") as probe, \
             mock.patch.object(coli, "run_tui", return_value=0) as run:
            with self.assertRaises(SystemExit) as stopped:
                coli.cmd_tui(args)
        self.assertEqual(stopped.exception.code, 0)
        probe.assert_called_once_with(args.attach, args.api_key)
        run.assert_called_once_with(args, args.attach)

    def test_private_tui_uses_its_childs_readiness_and_cleans_up(self):
        coli = self.coli
        args = self.arguments()
        process = mock.Mock()
        process.poll.return_value = None
        captured = {}
        family = coli.family_by_id("inkling")
        resolved = types.SimpleNamespace(descriptor=family)

        def start(cmd, **kwargs):
            captured["cmd"] = cmd
            ready = Path(cmd[cmd.index("--ready-file") + 1])
            captured["ready"] = ready
            ready.write_text('{"port": 49153}', encoding="utf-8")
            return process

        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(coli, "tui_binary", return_value=str(CLI)), \
             mock.patch.object(coli, "need_model"), \
             mock.patch.object(coli, "resolve_model", return_value=resolved), \
             mock.patch("family_registry.default_model_id", return_value="private-model"), \
             mock.patch.object(coli, "engine_for", return_value="unused"), \
             mock.patch.object(coli, "env_for_engine", return_value={}), \
             mock.patch.object(coli, "server_probe", side_effect=AssertionError("unexpected probe")), \
             mock.patch.object(coli, "run_tui", return_value=0) as run, \
             mock.patch.object(coli, "Spinner"), \
             mock.patch.object(coli.tempfile, "gettempdir", return_value=directory), \
             mock.patch.object(coli.subprocess, "Popen", side_effect=start), \
             mock.patch("builtins.print"):
            with self.assertRaises(SystemExit) as stopped:
                coli.cmd_tui(args)
        self.assertEqual(stopped.exception.code, 0)
        self.assertEqual(captured["cmd"][captured["cmd"].index("--port") + 1], "0")
        run.assert_called_once_with(args, "http://127.0.0.1:49153")
        process.terminate.assert_called_once()
        process.wait.assert_called_once_with(timeout=10)
        self.assertFalse(captured["ready"].parent.exists())

    def test_private_server_address_requires_a_valid_readiness_record(self):
        with tempfile.TemporaryDirectory() as directory:
            ready = Path(directory) / "ready.json"
            self.assertIsNone(self.coli.private_server_base(ready))
            ready.write_text('{"port":', encoding="utf-8")
            self.assertIsNone(self.coli.private_server_base(ready))
            for value in (0, 65536, True, "8000", None):
                with self.subTest(value=value):
                    ready.write_text(json.dumps({"port": value}), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "invalid port"):
                        self.coli.private_server_base(ready)
            ready.write_text('{"port": 49152}', encoding="utf-8")
            self.assertEqual(self.coli.private_server_base(ready), "http://127.0.0.1:49152")


class BannerModelLineTest(unittest.TestCase):
    """The banner's third line must describe the model that is loaded.

    It said "GLM-5.2 · 744B MoE · int4 · streaming CPU" for every checkpoint,
    because model_arch() answers "glm" for anything it does not recognise --
    the right default for choosing an engine, and a wrong statement of fact.
    """

    @classmethod
    def setUpClass(cls):
        loader = SourceFileLoader("coli_banner_under_test", str(CLI))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        cls.coli = importlib.util.module_from_spec(spec)
        loader.exec_module(cls.coli)

    def make_model(self, config, shard_bytes=0):
        directory = Path(tempfile.mkdtemp(prefix="coli-banner-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(directory, ignore_errors=True))
        (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
        if shard_bytes:
            # An empty file: the size is reported by the getsize patch in
            # line(). truncate() to the real size would be sparse on ext4 and
            # APFS but NOT on NTFS, where it allocates -- the first revision of
            # this test asked a Windows runner for 372 GB and got
            # "OSError: [Errno 28] No space left on device".
            (directory / "model-00001.safetensors").write_bytes(b"")
        return directory

    def line(self, config, shard_bytes=0):
        directory = self.make_model(config, shard_bytes)
        if not shard_bytes:
            return self.coli.model_banner_line(str(directory))
        real_getsize = os.path.getsize

        def fake_getsize(path):
            return shard_bytes if str(path).endswith(".safetensors") else real_getsize(path)

        with mock.patch.object(self.coli.os.path, "getsize", fake_getsize):
            return self.coli.model_banner_line(str(directory))

    def test_each_engine_names_itself(self):
        for model_type, expected in (
            ("glm_moe_dsa", "GLM-5.2"),
            ("inkling", "Inkling"),
            ("kimi_k3", "Kimi K3"),
            ("deepseek_v4", "DeepSeek V4 Flash"),
            ("olmoe", "OLMoE"),
        ):
            with self.subTest(model_type=model_type):
                line = self.line({"model_type": model_type, "n_routed_experts": 8})
                self.assertTrue(line.startswith(expected), line)

    def test_qwen_checkpoints_are_named_by_geometry(self):
        """One model_type, two sizes: the banner must not call a 2.4T a 35B (#1045)."""
        thirty_five = {"model_type": "qwen3_5_moe_text", "num_hidden_layers": 40,
                       "num_experts": 256, "hidden_size": 2048}
        two_point_four = {"model_type": "qwen3_5_moe_text", "num_hidden_layers": 92,
                          "num_experts": 512, "hidden_size": 8192}
        self.assertTrue(self.line(thirty_five).startswith("Qwen3.6-35B-A3B · 35B MoE"),
                        self.line(thirty_five))
        line = self.line(two_point_four)
        self.assertTrue(line.startswith("Qwen3.8-2.4T-A95B · 2.4T MoE"), line)
        self.assertNotIn("35B", line)
        # the HF repo nests the text config under text_config; the family
        # config, not the root, is what carries the geometry
        wrapped = {"model_type": "qwen3_5_moe", "text_config": two_point_four}
        self.assertTrue(self.line(wrapped).startswith("Qwen3.8-2.4T-A95B"), self.line(wrapped))
        # a geometry the registry does not recognise names itself, with its
        # own numbers -- a tiny fixture is not "Qwen3.6-35B-A3B"
        tiny = {"model_type": "qwen3_5_moe_text", "num_hidden_layers": 8,
                "num_experts": 8, "hidden_size": 64}
        line = self.line(tiny)
        self.assertTrue(line.startswith("qwen3_5_moe_text · 8L x 8E MoE"), line)
        self.assertNotIn("35B", line)

    def test_deepseek_v4_is_not_read_as_glm(self):
        """The regression this exists for: a non-GLM checkpoint said GLM-5.2."""
        line = self.line({"model_type": "deepseek_v4", "n_routed_experts": 256})
        self.assertNotIn("GLM", line)
        self.assertNotIn("744B", line)

    def test_unknown_model_states_its_own_type(self):
        """No forcing into the roster: an unknown checkpoint speaks for itself."""
        line = self.line({"model_type": "mixtral", "num_hidden_layers": 48,
                          "n_routed_experts": 128})
        self.assertIn("mixtral", line)
        self.assertIn("48L x 128E", line)
        self.assertNotIn("GLM", line)

    def test_missing_model_type_does_not_invent_one(self):
        line = self.line({"num_hidden_layers": 32})
        self.assertIn("unknown model", line)
        self.assertNotIn("GLM-5.2", line)

    def test_a_pruned_checkpoint_is_not_announced_with_the_reference_size(self):
        """#1310 made the REAP-pruned DeepSeek V4 Flash load: same model_type,
        same 43 layers, 132 routed experts instead of 256, 150B instead of
        284B. The family's display_scale is the reference checkpoint's number,
        so printing it here is #1367 again -- except that this time the config
        can tell the two apart, so the banner must."""
        reap = self.line({"model_type": "deepseek_v4", "num_hidden_layers": 43,
                          "n_routed_experts": 132})
        self.assertIn("DeepSeek V4 Flash", reap)
        self.assertNotIn("284B", reap, "a 150B checkpoint announced as 284B")
        self.assertIn("43L x 132E", reap)

    def test_the_reference_checkpoint_keeps_its_declared_size(self):
        official = self.line({"model_type": "deepseek_v4", "num_hidden_layers": 43,
                              "n_routed_experts": 256})
        self.assertIn("284B", official)
        self.assertNotIn("43L x 256E", official)

    def test_no_model_keeps_the_generic_tagline(self):
        """What matters is that a tagline comes back and that it names no
        model. It used to assert the substring "GLM-5.2", which pinned the
        example rather than the property: the tagline named the flagship
        family, and #1367 renamed that family out from under it."""
        line = self.coli.model_banner_line(None)
        self.assertTrue(line.strip())
        self.assertIn("model families", line)
        for family in self.coli.all_families():
            self.assertNotIn(family.display_name, line,
                             "the generic tagline names a specific model; it is "
                             "printed when no model was given")

    def test_unreadable_model_falls_back_instead_of_raising(self):
        """`coli info` banners before validating the path; it must not crash."""
        self.assertEqual(self.coli.model_banner_line("/nonexistent/xyz"),
                         self.coli.model_banner_line(None))

    def test_size_is_reported_without_rounding_to_zero(self):
        small = self.line({"model_type": "olmoe"}, shard_bytes=4_200_000_000)
        self.assertIn("4.2 GB on disk", small)
        large = self.line({"model_type": "glm_moe_dsa"}, shard_bytes=372_000_000_000)
        self.assertIn("372 GB on disk", large)
        tiny = self.line({"model_type": "olmoe"}, shard_bytes=3_000_000)
        self.assertIn("MB on disk", tiny)

    def test_model_is_keyword_only(self):
        """banner(sub, x) must not read x as a path: other PRs add arguments."""
        with self.assertRaises(TypeError):
            self.coli.banner("run", True)


class OmpThreadsForEveryEngineTest(unittest.TestCase):
    """Launchers size shared engines; V4 delegates to its loader-aware runtime.

    #805's physical-core default still covers the memory-bound sister engines.
    DeepSeek V4 sizes its own team in v4_omp_reserve_loader_cpus() (the physical
    cores with SMT, the loaders on the siblings; else the logical CPUs less its
    expert-loader workers), unless the operator overrides or disables it.
    """

    @classmethod
    def setUpClass(cls):
        loader = SourceFileLoader("coli_omp_under_test", str(CLI))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        cls.coli = importlib.util.module_from_spec(spec)
        loader.exec_module(cls.coli)

    def args(self):
        return types.SimpleNamespace(model="/x", ram=None, ctx=None, ngen=None,
                                     temp=None, cap=None)

    def test_other_engines_get_physical_cores(self):
        with mock.patch("resource_plan.physical_cpu_count", return_value=6), \
             mock.patch("resource_plan.performance_core_count", return_value=None), \
             mock.patch("resource_plan.cgroup_cpu_quota", return_value=None), \
             mock.patch("resource_plan.allowed_cpu_count", return_value=None):
            for arch in ("inkling", "kimi", "olmoe"):
                with self.subTest(arch=arch):
                    env = self.coli.env_for_engine(self.args(), arch)
                    self.assertEqual(env.get("OMP_NUM_THREADS"), "6")

    def test_a_hybrid_cpu_gets_its_performance_cores(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch("resource_plan.physical_cpu_count", return_value=14), \
             mock.patch("resource_plan.performance_core_count", return_value=6), \
             mock.patch("resource_plan.cgroup_cpu_quota", return_value=None), \
             mock.patch("resource_plan.allowed_cpu_count", return_value=None):
            for arch in ("inkling", "kimi", "olmoe"):
                with self.subTest(arch=arch):
                    env = self.coli.env_for_engine(self.args(), arch)
                    self.assertEqual(env.get("OMP_NUM_THREADS"), "6")

    def test_v4_delegates_thread_team_to_runtime(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch("resource_plan.physical_cpu_count",
                        side_effect=AssertionError("V4 launcher sized the team")):
            env = self.coli.env_for_engine(self.args(), "deepseek_v4")
        self.assertNotIn("OMP_NUM_THREADS", env)

    def test_v4_gets_memory_bound_affinity_defaults(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch.object(self.coli.sys, "platform", "linux"):
            env = self.coli.env_for_engine(self.args(), "deepseek_v4")
        self.assertEqual(env.get("OMP_PROC_BIND"), "close")
        self.assertEqual(env.get("OMP_PLACES"), "cores")
        self.assertEqual(env.get("OMP_WAIT_POLICY"), "active")
        self.assertEqual(env.get("GOMP_SPINCOUNT"), "200000")
        self.assertEqual(env.get("OMP_DYNAMIC"), "FALSE")

    def test_v4_libomp_team_sleeps_when_idle_on_windows(self):
        # OMP_WAIT_POLICY=active alone makes LLVM's libomp spin forever (#341, #2286)
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch.object(self.coli.sys, "platform", "win32"):
            env = self.coli.env_for_engine(self.args(), "deepseek_v4")
        self.assertEqual(env.get("OMP_WAIT_POLICY"), "active")
        self.assertEqual(env.get("KMP_BLOCKTIME"), "200")
        self.assertNotIn("OMP_PROC_BIND", env)

    def test_v4_blocktime_only_for_an_active_team_on_windows(self):
        # libomp gives passive its blocktime 0 only while KMP_BLOCKTIME is unset;
        # macOS's libomp is left as it was (#707)
        for platform, environ in (("win32", {"OMP_WAIT_POLICY": " Passive"}),
                                  ("darwin", {}), ("linux", {})):
            with self.subTest(platform=platform), \
                 mock.patch.dict(os.environ, environ, clear=True), \
                 mock.patch.object(self.coli.sys, "platform", platform):
                env = self.coli.env_for_engine(self.args(), "deepseek_v4")
                self.assertNotIn("KMP_BLOCKTIME", env)

    def test_explicit_setting_still_wins(self):
        with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "3"}, clear=True), \
             mock.patch("resource_plan.physical_cpu_count",
                        side_effect=AssertionError("V4 launcher sized the team")):
            env = self.coli.env_for_engine(self.args(), "deepseek_v4")
        self.assertEqual(env["OMP_NUM_THREADS"], "3")

    def test_kill_switch_is_honoured(self):
        with mock.patch.dict(os.environ, {"COLI_NO_OMP_TUNE": "1"}, clear=True):
            env = self.coli.env_for_engine(self.args(), "deepseek_v4")
        for key in ("OMP_NUM_THREADS", "OMP_WAIT_POLICY", "GOMP_SPINCOUNT", "KMP_BLOCKTIME",
                    "OMP_DYNAMIC", "OMP_PROC_BIND", "OMP_PLACES"):
            self.assertNotIn(key, env)

    def test_qwen38_gpu_flags_need_the_cuda_build(self):
        """qwen38 has a GPU path now (expert tier, dense trunk), so --gpu and
        --vram are no longer refused up front as "CPU only". On a CPU-only
        binary they fail the way every accelerated engine's do: by asking for
        the CUDA build. cuda_binary() is mocked so the test does not depend on
        what happens to be built next to it; vulkan_binary() too, since a VK=1
        build takes --gpu (#2127)."""
        with mock.patch.object(self.coli, "cuda_binary", return_value=None), \
             mock.patch.object(self.coli, "vulkan_binary", return_value=False):
            gpu_args = self.args();gpu_args.gpu="0";gpu_args.vram=0
            with self.assertRaisesRegex(SystemExit, "--gpu needs a GPU build:.*no CUDA or Vulkan backend"):
                self.coli.env_for_engine(gpu_args, "qwen38")
            vram_args = self.args();vram_args.gpu=None;vram_args.vram=4
            with self.assertRaisesRegex(SystemExit, "--vram needs the CUDA build:.*CPU-only"):
                self.coli.env_for_engine(vram_args, "qwen38")

    def vulkan_engine(self):
        """A VK=1 engine without CUDA: the Vulkan loader's names compiled in (what
        doctor.cuda_linkage reads, #2081), no CUDA runtime or backend DLL."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        engine = Path(directory.name, "engine.exe")
        engine.write_bytes(b"MZ ... [VK] ... vulkan-1.dll ... libvulkan.so.1 ...")
        return str(engine)

    def vulkan_env(self, arch, gpu, environ=None, **fields):
        """env_for_engine for that engine (the GLM path through env_for)."""
        a = self.args(); a.gpu = gpu; a.vram = 0
        for key, value in fields.items(): setattr(a, key, value)
        engine = self.vulkan_engine()
        with mock.patch.dict(os.environ, environ or {}, clear=True), \
             mock.patch("resource_plan.physical_cpu_count", return_value=6), \
             mock.patch("resource_plan.performance_core_count", return_value=None), \
             mock.patch("doctor.vulkan_loader_present", return_value=True), \
             mock.patch.object(self.coli, "engine_for", return_value=engine), \
             mock.patch.object(self.coli, "GLM", engine):
            return self.coli.env_for_engine(a, arch)

    def test_gpu_on_a_vulkan_build_selects_the_vulkan_device(self):
        """#2127: a VK=1 engine without CUDA refused `--gpu 1` as "the engine binary
        is CPU-only", so the only way to the second card was COLI_VK_DEV=1 by hand.
        --gpu now selects the Vulkan device (a second index: COLI_VK_DEV2) and sets
        none of the CUDA variables; --gpu none turns Vulkan off as well."""
        glm = dict(policy="quality", topp=0, topk=0, repin=0, auto_tier=False)
        for arch, fields in (("qwen36", {}), ("glm", glm)):
            with self.subTest(arch=arch):
                one = self.vulkan_env(arch, "1", **fields)
                self.assertEqual((one["COLI_VULKAN"], one["COLI_VK_DEV"]), ("1", "1"))
                for key in ("COLI_VK_DEV2", "COLI_CUDA", "COLI_GPUS", "CUDA_DENSE"):
                    self.assertNotIn(key, one)
                two = self.vulkan_env(arch, "1,0", {"COLI_VK_DEV": "0"}, **fields)
                self.assertEqual((two["COLI_VK_DEV"], two["COLI_VK_DEV2"]), ("1", "0"))
                auto = self.vulkan_env(arch, "auto", {"COLI_VK_DEV": "0", "COLI_VK_DEV2": "auto"}, **fields)
                self.assertEqual(auto["COLI_VULKAN"], "1")
                self.assertNotIn("COLI_VK_DEV", auto)
                self.assertNotIn("COLI_VK_DEV2", auto)
                off = self.vulkan_env(arch, "none", {"COLI_VULKAN": "1"}, **fields)
                self.assertEqual((off["COLI_VULKAN"], off["COLI_CUDA"]), ("0", "0"))
                with self.assertRaisesRegex(SystemExit, "one or two device indices"):
                    self.vulkan_env(arch, "0,1,2", **fields)
                with self.assertRaisesRegex(SystemExit, "second device must differ"):
                    self.vulkan_env(arch, "0,0", **fields)
                with self.assertRaisesRegex(SystemExit, "--vram needs the CUDA build:.*COLI_VK_TIER_GB"):
                    self.vulkan_env(arch, None, vram=4, **fields)

    def test_glm_auto_tier_on_a_vulkan_build(self):
        """#2127, GLM with --auto-tier: --vram set CUDA_EXPERT_GB, which a Vulkan engine
        never reads, where the same flag without --auto-tier is refused; and the plan line
        said "CPU" while --gpu ran the expert tier on the Vulkan card."""
        glm = dict(policy="quality", topp=0, topk=0, repin=0, auto_tier=True,
                   no_tune_profile=True, kv_slots=1)
        with self.assertRaisesRegex(SystemExit, "--vram needs the CUDA build:.*COLI_VK_TIER_GB"):
            self.vulkan_env("glm", "0", vram=4, **glm)
        # a device without a name (a vulkaninfo record with none) reads "device"
        for name, label in (("Test GPU", "· Vulkan Test GPU"), (None, "· Vulkan device")):
            plan = {"vulkan": {"name": name, "type": "discrete"},
                    "tiers": {"ram": {"budget_bytes": 8 << 30, "cache_slots_per_layer": 8},
                              "vram": {"devices": [], "budget_bytes": 0}}}
            err = io.StringIO()
            with mock.patch.object(self.coli, "resource_request", return_value=(0, 4096, [0], 0)), \
                 mock.patch("resource_plan.build_plan", return_value=plan), \
                 mock.patch("resource_plan.environment_for_plan", side_effect=lambda p, e, *x, **k: e), \
                 redirect_stderr(err):
                env = self.vulkan_env("glm", "0", **glm)
            self.assertEqual((env["COLI_VULKAN"], env["COLI_VK_DEV"]), ("1", "0"))
            self.assertNotIn("CUDA_EXPERT_GB", env)
            self.assertIn(label, err.getvalue())

    def test_a_cuda_vulkan_build_without_its_dll_takes_gpu_on_vulkan(self):
        """A Windows VK=1 engine that also loads a CUDA backend DLL runs on Vulkan when
        that DLL is missing, but --gpu refused it: a CUDA_DLL=1 VK=1 build without
        coli_cuda.dll ("no CUDA or Vulkan backend"), and the main archive's
        deepseek_v4.exe without coli_cuda_dsv4*.dll ("build coli_cuda_dsv4.dll")."""
        for arch, image in (("qwen36", b"MZ ... coli_cuda.dll ... [VK] ... vulkan-1.dll ..."),
                            ("deepseek_v4", b"MZ ... [DSV4 CUDA] ... [VK] ... vulkan-1.dll ...")):
            with self.subTest(arch=arch):
                directory = tempfile.TemporaryDirectory()
                self.addCleanup(directory.cleanup)
                engine = Path(directory.name, "engine.exe")
                engine.write_bytes(image)
                a = self.args(); a.gpu = "0"; a.vram = 0
                with mock.patch("sys.platform", "win32"), \
                     mock.patch.dict(os.environ, {}, clear=True), \
                     mock.patch("resource_plan.physical_cpu_count", return_value=6), \
                     mock.patch("resource_plan.performance_core_count", return_value=None), \
                     mock.patch("doctor.vulkan_loader_present", return_value=True), \
                     mock.patch.object(self.coli, "engine_for", return_value=str(engine)):
                    self.assertFalse(self.coli.cuda_binary(str(engine)))
                    self.assertTrue(self.coli.vulkan_binary(str(engine)))
                    env = self.coli.env_for_engine(a, arch)
                    # --vram names the Vulkan tier's budget, not the CUDA build
                    vram_args = self.args(); vram_args.gpu = None; vram_args.vram = 4
                    with self.assertRaisesRegex(SystemExit, "--vram needs the CUDA build:.*COLI_VK_TIER_GB"):
                        self.coli.env_for_engine(vram_args, arch)
                self.assertEqual((env["COLI_VULKAN"], env["COLI_VK_DEV"]), ("1", "0"))
                self.assertNotIn("COLI_CUDA", env)
        # the image fallback is Windows only: on Linux a CUDA build without its runtime
        # does not start at all, so it stays refused
        with mock.patch("sys.platform", "linux"), \
             mock.patch("doctor._runtime_linkage", return_value={"linked": False, "missing": True}):
            self.assertFalse(self.coli.vulkan_binary(str(engine)))

    def test_auto_tier_plans_the_vulkan_device_gpu_selects(self):
        """#2127: the plan behind --auto-tier sized the first discrete Vulkan card and
        a CUDA tier on nvidia-smi's index 1; it sizes COLI_VK_DEV's device, no CUDA tier."""
        seen = []
        def plan(*args, **kwargs):
            seen.append((args[3], kwargs.get("env") or {}))
            return {}
        fields = dict(auto_tier=True, no_tune_profile=True, policy="quality", kv_slots=1)
        with mock.patch.object(self.coli, "resource_request", return_value=(0, 4096, [1], 0)), \
             mock.patch("resource_plan.build_plan", side_effect=plan), \
             mock.patch("resource_plan.environment_for_plan", side_effect=lambda p, e, **k: e):
            env = self.vulkan_env("qwen36", "1", {"COLI_VULKAN": "1"}, **fields)
            self.vulkan_env("qwen36", "none", {"COLI_VULKAN": "1"}, **fields)
        self.assertEqual(env["COLI_VK_DEV"], "1")
        (devices, plan_env), (_, off_env) = seen
        self.assertEqual(devices, [])
        self.assertEqual((plan_env["COLI_VULKAN"], plan_env["COLI_VK_DEV"]), ("1", "1"))
        self.assertEqual(off_env["COLI_VULKAN"], "0")

    def test_tune_plans_the_vulkan_device_gpu_selects(self):
        """#2127: `coli tune --gpu 1` built its plan before the launch environment,
        from the CUDA inventory and the first discrete Vulkan card."""
        seen = []
        def plan(*args, **kwargs):
            seen.append((args[3], kwargs.get("env") or {}))
            raise ValueError("planned")
        with tempfile.TemporaryDirectory() as model:
            Path(model, "config.json").write_text(json.dumps({"model_type": "qwen3_5_text"}),
                                                  encoding="utf-8")
            a = types.SimpleNamespace(model=model, gpu="1", vram=0, ram=0, ctx=0, policy="quality",
                                      kv_slots=1, tokens=16, timeout=900, min_gain=0.03)
            with mock.patch.dict(os.environ, {}, clear=True), \
                 mock.patch.object(self.coli, "need_model"), \
                 mock.patch.object(self.coli, "resource_request", return_value=(0, 4096, [1], 0)), \
                 mock.patch("doctor.vulkan_loader_present", return_value=True), \
                 mock.patch.object(self.coli, "engine_for", return_value=self.vulkan_engine()), \
                 mock.patch("resource_plan.build_plan", side_effect=plan):
                with self.assertRaisesRegex(SystemExit, "cannot create tuning plan.*planned"):
                    self.coli.cmd_tune(a)
        [(devices, plan_env)] = seen
        self.assertEqual(devices, [])
        self.assertEqual((plan_env["COLI_VULKAN"], plan_env["COLI_VK_DEV"]), ("1", "1"))


class ServerRestartingTest(unittest.TestCase):
    """#2290: a coli serve whose engine died answers /health 503 "restarting" while it
    starts the engine again; coli chat waits for that server instead of starting a second."""

    @classmethod
    def setUpClass(cls):
        loader = SourceFileLoader("coli_restart_under_test", str(CLI))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        cls.coli = importlib.util.module_from_spec(spec)
        loader.exec_module(cls.coli)

    def _health_server(self, code, status):
        import http.server
        import threading

        class Health(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps({"status": status}).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass
        server = http.server.HTTPServer(("127.0.0.1", 0), Health)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}"

    def test_only_a_503_restarting_counts(self):
        for code, status, expected in ((503, "restarting", True), (503, "engine_down", False),
                                       (200, "ok", False)):
            with self.subTest(code=code, status=status):
                self.assertIs(self.coli.server_restarting(self._health_server(code, status)),
                              expected)
        # nothing listening: no server, not a restarting one
        import socket
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.assertFalse(self.coli.server_restarting(f"http://127.0.0.1:{port}", timeout=0.5))

    def test_explicit_chat_waits_for_a_restarting_server_and_attaches(self):
        coli = self.coli

        class FakeSpinner:
            def __init__(self, *_a, **_k):
                pass
            def start(self):
                pass
            def stop(self):
                pass
        args = types.SimpleNamespace(model=None, api_key=None, no_attach=False,
                                     attach="http://127.0.0.1:8000")
        with mock.patch.object(coli, "server_probe", side_effect=[None, None, "flint-colibri"]), \
             mock.patch.object(coli, "server_restarting", side_effect=[True, True, True]), \
             mock.patch.object(coli, "server_model_entry", return_value={}), \
             mock.patch.object(coli, "banner"), \
             mock.patch.object(coli, "chat_attached") as attached, \
             mock.patch.object(coli, "Spinner", FakeSpinner), \
             mock.patch.object(coli.time, "sleep"):
            coli.cmd_chat(args)
        attached.assert_called_once_with(args, "http://127.0.0.1:8000", "flint-colibri")


class ContextFlagHonestyTest(unittest.TestCase):
    """#1376: `--ctx` above what a family supports was accepted, then clamped
    by the engine in silence. A flag that appears to work and does not is
    worse than one refused with the number."""

    @classmethod
    def setUpClass(cls):
        loader = SourceFileLoader("coli_ctx_under_test", str(CLI))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        cls.coli = importlib.util.module_from_spec(spec)
        loader.exec_module(cls.coli)

    class Args(types.SimpleNamespace):
        """env_for_engine reads whatever flags the family cares about; every
        one not set here reads as "not given", which is what argparse yields."""
        def __getattr__(self, name):
            return None

    def args(self, ctx):
        return self.Args(ctx=ctx, ram=0)

    def test_ctx_above_the_family_maximum_is_refused_with_the_number(self):
        family = self.coli.family_by_id("qwen36")
        too_big = family.limits.max_context + 1
        with self.assertRaises(SystemExit) as stop:
            self.coli.env_for_engine(self.args(too_big), "qwen36")
        self.assertIn(str(family.limits.max_context), str(stop.exception))

    def test_ctx_within_the_maximum_reaches_the_engine_variable(self):
        family = self.coli.family_by_id("qwen36")
        env = self.coli.env_for_engine(self.args(65536), "qwen36")
        self.assertEqual(env.get(family.limits.context_env), "65536")


if __name__ == "__main__":
    unittest.main()
