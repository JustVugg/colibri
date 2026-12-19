"""Every model type the launcher NAMES, the launcher must also DISPATCH.

#879: `coli` printed "OLMoE · 7B" in its banner and then handed the request to
the GLM engine, because `_BANNER_MODELS` knew about `olmoe` and `model_arch()`
did not. The engine binary shipped in the release archive the whole time; the
launcher structurally could not select it.

The release check that was supposed to catch this (#868, "coli would not
resolve these next to itself") asserted the binary was PRESENT next to `coli`.
It passed. Presence is not dispatch, and a green test that proves the weaker
property is worse than no test, because it is read as proving the stronger one.

So the invariant is stated once, here, over the launcher's own table:

    for every model_type in _BANNER_MODELS:
        model_arch() must classify it, and engine_for() must resolve it to a
        binary name that is not merely the GLM fallback by accident

It is self-updating. Adding a family to the banner roster without teaching the
dispatcher about it fails this file, rather than shipping and being found by
someone who downloaded a release.
"""
import contextlib
import importlib.machinery
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from family_registry import all_families


HERE = Path(__file__).resolve().parent.parent
CLI = HERE / "coli"


def load_cli():
    loader = importlib.machinery.SourceFileLoader("coli_dispatch_test", str(CLI))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


class LauncherDispatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cli = load_cli()

    def _model_dir(self, model_type):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        (root / "config.json").write_text(
            json.dumps({"model_type": model_type}), encoding="utf-8")
        (root / "tokenizer.json").write_text("{}", encoding="utf-8")
        return str(root)

    def test_every_named_model_type_is_classified(self):
        for family in all_families():
            for model_type in family.model_types:
                with self.subTest(model_type=model_type):
                    self.assertEqual(self.cli.model_arch(self._model_dir(model_type)),
                                     family.id)

    def test_every_named_model_type_resolves_to_a_distinct_engine(self):
        """Two families must not resolve to the same binary. That is the shape
        the bug took: everything unrecognised quietly became the GLM engine."""
        for family in all_families():
            model_type = family.model_types[0]
            with self.subTest(model_type=model_type):
                engine = os.path.basename(
                    self.cli.engine_for(self._model_dir(model_type)))
                self.assertEqual(engine, family.engine_artifact + self.cli._EXE)

    def test_engine_for_has_a_branch_for_every_arch_model_arch_can_return(self):
        """engine_for() indexes a dict with model_arch()'s return value. A value
        model_arch can produce and the dict lacks is a KeyError at runtime, on
        the user's machine, after the banner has already printed."""
        for family in all_families():
            model_type = family.model_types[0]
            with self.subTest(model_type=model_type):
                try:
                    self.cli.engine_for(self._model_dir(model_type))
                except KeyError as error:
                    self.fail(f"{family.display_name}: engine_for raised KeyError({error}) -- "
                              f"model_arch() classifies this family and the "
                              f"engine dict has no entry for it")

    def test_the_roster_is_not_empty(self):
        """Guards the whole file: if _BANNER_MODELS is ever renamed or emptied,
        the loops above pass vacuously and this suite proves nothing."""
        self.assertGreaterEqual(len(all_families()), 5)


class ProjectPythonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cli = load_cli()

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_bench_and_convert_use_windows_project_python(self):
        python = self.root / "mio_env" / "Scripts" / "python.exe"
        python.parent.mkdir(parents=True)
        python.write_bytes(b"")
        data = self.root / "data"
        data.mkdir()
        (data / "hellaswag.jsonl").write_text("", encoding="utf-8")

        bench = types.SimpleNamespace(
            model="model", tasks=["hellaswag"], data=str(data), limit=1, ram=None)
        convert = types.SimpleNamespace(
            model="output", repo="repo", ebits=4, io_bits=4,
            group_size=128, xbits=None, no_mtp=True)

        glm = next(family for family in all_families() if family.id == "glm")
        with mock.patch.object(self.cli, "HERE", str(self.root)), \
             mock.patch.object(self.cli.sys, "platform", "win32"), \
             mock.patch.object(self.cli, "require_model"), \
             mock.patch.object(self.cli, "need_model"), \
             mock.patch.object(self.cli, "resolve_model",
                               return_value=types.SimpleNamespace(descriptor=glm)), \
             mock.patch.object(self.cli, "banner"), \
             mock.patch.object(self.cli, "env_for", return_value={}), \
             mock.patch.object(self.cli.subprocess, "call", return_value=0) as call:
            with self.assertRaisesRegex(SystemExit, "0"):
                self.cli.cmd_bench(bench)
            self.assertEqual(call.call_args.args[0][0], str(python))

            call.reset_mock()
            with self.assertRaisesRegex(SystemExit, "0"):
                self.cli.cmd_convert(convert)
            self.assertEqual(call.call_args.args[0][0], str(python))

    def test_posix_project_python_is_unchanged(self):
        python = self.root / "mio_env" / "bin" / "python3"
        python.parent.mkdir(parents=True)
        python.write_bytes(b"")
        with mock.patch.object(self.cli, "HERE", str(self.root)), \
             mock.patch.object(self.cli.sys, "platform", "linux"):
            self.assertEqual(self.cli.project_python(), str(python))

    def test_missing_project_python_falls_back_to_current_interpreter(self):
        with mock.patch.object(self.cli, "HERE", str(self.root)), \
             mock.patch.object(self.cli.sys, "platform", "win32"):
            self.assertEqual(self.cli.project_python(), sys.executable)


class BenchDispatchTest(unittest.TestCase):
    """`coli bench` scores GLM through its engine and every other text family whose
    engine reads out every prompt position (logprobs_echo) through its gateway.

    tools/eval_glm.py drives the `colibri` binary through the log-likelihood
    scoring protocol only that engine speaks. cmd_bench handed it every model,
    so `coli bench` on an OLMoE container printed the OLMoE banner, started the
    GLM engine on it and died on "this engine requires n_group=1 (GLM-5.2)":
    the shape #898 fixed for `coli tune`. A family without the echo is still
    refused by name, before any engine runs, and so are image and decision models,
    which have no answer's likelihood to read.
    """

    @classmethod
    def setUpClass(cls):
        cls.cli = load_cli()

    def test_a_non_glm_model_is_refused_before_the_glm_engine_runs(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        model = root / "olmoe"
        model.mkdir()
        (model / "config.json").write_text(
            json.dumps({"model_type": "olmoe"}), encoding="utf-8")
        (model / "tokenizer.json").write_text("{}", encoding="utf-8")
        data = root / "data"
        data.mkdir()
        (data / "hellaswag.jsonl").write_text("", encoding="utf-8")
        bench = types.SimpleNamespace(
            model=str(model), tasks=["hellaswag"], data=str(data), limit=1, ram=None)

        with mock.patch.object(self.cli, "need_model"), \
             mock.patch.object(self.cli, "banner"), \
             mock.patch.object(self.cli, "env_for", return_value={}), \
             mock.patch.object(self.cli.subprocess, "call", return_value=0) as call:
            with self.assertRaises(SystemExit) as exited:
                self.cli.cmd_bench(bench)
        self.assertIn("coli bench is not wired for OLMoE", str(exited.exception.code))
        self.assertIn("logprobs_echo", str(exited.exception.code))
        call.assert_not_called()

    def test_every_family_is_either_scored_or_told_why_not(self):
        for family in all_families():
            gap = self.cli.bench_gap(family)
            with self.subTest(family=family.id):
                scored = family.id == "glm" or (
                    family.modality == "text" and family.has_gateway_adapter
                    and family.capabilities.logprobs_echo)
                self.assertEqual(gap is None, scored, gap)
                if family.modality in ("image", "decision"):
                    self.assertIn("measures nothing for", gap)
        for family_id in ("qwen36", "mimo", "ergo"):
            self.assertIsNone(self.cli.bench_gap(self.cli.family_by_id(family_id)))

    def _bench(self, family_id, tasks, **patches):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        data = root / "data"
        data.mkdir()
        bench = types.SimpleNamespace(model=str(root), tasks=tasks, data=str(data), limit=3,
                                      ram=0, cap=None, ngen=None, gpu="2")
        family = self.cli.family_by_id(family_id)
        resolved = types.SimpleNamespace(descriptor=family)
        with mock.patch.object(self.cli, "resolve_model", return_value=resolved), \
             mock.patch.object(self.cli, "banner"), \
             mock.patch.object(self.cli, "project_python", return_value="py"), \
             mock.patch.object(self.cli, "engine_for", return_value="engine"), \
             mock.patch.object(self.cli.subprocess, "call", return_value=0) as call:
            stack = [mock.patch.object(self.cli, name, value) for name, value in patches.items()]
            for patch in stack:
                patch.start()
            try:
                with self.assertRaises(SystemExit) as exited:
                    self.cli.cmd_bench(bench)
            finally:
                for patch in stack:
                    patch.stop()
        return exited.exception.code, call, bench

    def test_an_image_or_decision_model_is_told_before_any_engine_check(self):
        refuse = mock.Mock(side_effect=AssertionError("need_model ran"))
        for family_id in ("qwen_image", "laya", "gliner_decide"):
            with self.subTest(family=family_id):
                code, call, _bench = self._bench(family_id, ["smoke"], need_model=refuse)
                self.assertIn("measures nothing for", str(code))
                call.assert_not_called()
        refuse.assert_not_called()

    def test_a_qwen36_sweep_on_a_card_holds_lookup_and_promotion_still(self):
        """On a card, qwen36's lookup drafts and its expert promotion change the tokens
        from one run to the next; the sweep compares candidates by their tokens, so it
        holds both still unless the user set them. A CPU plan and other engines: nothing."""
        card = {"tiers": {"vram": {"devices": [{"index": 0}]}}}
        cpu = {"tiers": {"vram": {"devices": []}}}
        self.assertEqual(self.cli.tune_sweep_holds("qwen36", card, {}),
                         {"COLI_LOOKUP": "0", "COLI_CUDA_CHAIN_PROMOTE": "0"})
        self.assertEqual(self.cli.tune_sweep_holds("qwen36", card, {"COLI_LOOKUP": "1"}),
                         {"COLI_CUDA_CHAIN_PROMOTE": "0"})
        self.assertEqual(self.cli.tune_sweep_holds("qwen36", cpu, {}), {})
        self.assertEqual(self.cli.tune_sweep_holds("qwen38", card, {}), {})
        self.assertEqual(self.cli.tune_sweep_holds("glm", card, {}), {})

    def test_coli_run_through_the_gateway_reports_its_speed(self):
        """A `coli run` the gateway drives printed no speed; the footer gives the answer's tokens
        (exact from the server's usage block), the time, tok/s and the first token's wait, in
        the chat's modes."""
        a = types.SimpleNamespace(stats=None)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("COLI_CHAT_STATS", None)
            full = self.cli.run_stats_footer(a, "x" * 400, 5.0, exact_tokens=400, first_token=0.5)
            self.assertEqual(full, "400 tok · 5s · 80.00 tok/s · first token 0.50s")
            estimated = self.cli.run_stats_footer(a, "x" * 400, 5.0)
            self.assertEqual(estimated, "~100 tok · 5s · ~20.00 tok/s")
            a.stats = "compact"
            self.assertEqual(self.cli.run_stats_footer(a, "", 5.0, exact_tokens=400, first_token=0.5),
                             "400 tok · 80.00 tok/s")
            a.stats = "off"
            self.assertEqual(self.cli.run_stats_footer(a, "", 5.0, exact_tokens=400), "")
            a.stats = None
            os.environ["COLI_CHAT_STATS"] = "compact"
            self.assertEqual(self.cli.run_stats_footer(a, "", 2.0, exact_tokens=100, interrupted=True),
                             "100 tok · 50.00 tok/s · ⏹ interrupted")

    def test_a_qwen36_model_is_scored_through_its_private_gateway(self):
        opened = []

        @contextlib.contextmanager
        def gateway(a, family, engine, kv_slots=None):
            opened.append((a, family.id, engine, kv_slots))
            yield "http://127.0.0.1:5", "qwen3.6-colibri"

        code, call, bench = self._bench("qwen36", ["smoke"], need_model=mock.Mock(),
                                        private_gateway=gateway)
        self.assertEqual(code, 0)
        self.assertEqual(opened, [(bench, "qwen36", "engine", 1)])
        # smoke is the harness's own set: nothing to fetch, one call, the harness
        self.assertEqual(call.call_count, 1)
        cmd = call.call_args.args[0]
        self.assertEqual(cmd[0], "py")
        self.assertTrue(cmd[1].endswith("eval_glm.py"))
        self.assertEqual(cmd[cmd.index("--server") + 1], "http://127.0.0.1:5")
        self.assertEqual(cmd[cmd.index("--model-id") + 1], "qwen3.6-colibri")
        self.assertEqual(cmd[cmd.index("--tasks") + 1], "smoke")
        self.assertNotIn("--glm", cmd)

    def test_glm_keeps_its_engine_harness(self):
        gateway = mock.Mock(side_effect=AssertionError("GLM went to the gateway"))
        code, call, _bench = self._bench("glm", ["smoke"], need_model=mock.Mock(),
                                         private_gateway=gateway, env_for=mock.Mock(return_value={}))
        self.assertEqual(code, 0)
        cmd = call.call_args.args[0]
        self.assertIn("--glm", cmd)
        self.assertNotIn("--server", cmd)


class PrivateGatewayTest(unittest.TestCase):
    """The server coli run and coli bench start: the engine's environment, the
    requested KV slots, and stopped on the way out whatever happened inside."""

    @classmethod
    def setUpClass(cls):
        cls.cli = load_cli()

    def test_kv_slots_reach_the_server_and_it_is_stopped(self):
        process = mock.Mock()
        process.poll.return_value = None
        family = self.cli.family_by_id("qwen36")
        args = types.SimpleNamespace(model="model", cap=None, ngen=None)
        resolved = types.SimpleNamespace(descriptor=family)
        with mock.patch.object(self.cli, "resolve_model", return_value=resolved), \
             mock.patch("family_registry.default_model_id", return_value="qwen3.6-colibri"), \
             mock.patch.object(self.cli, "env_for_engine", return_value={"COLI_GPUS": "2"}) as env, \
             mock.patch.object(self.cli, "server_probe", return_value="qwen3.6-colibri"), \
             mock.patch.object(self.cli.subprocess, "Popen", return_value=process) as popen:
            with self.assertRaises(RuntimeError):
                with self.cli.private_gateway(args, family, "engine", kv_slots=1) as (base, model_id):
                    self.assertTrue(base.startswith("http://127.0.0.1:"))
                    self.assertEqual(model_id, "qwen3.6-colibri")
                    raise RuntimeError("the harness failed")
        cmd = popen.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--kv-slots") + 1], "1")
        self.assertEqual(cmd[cmd.index("--engine") + 1], "engine")
        self.assertEqual(popen.call_args.kwargs["env"], {"COLI_GPUS": "2"})
        env.assert_called_once_with(args, "qwen36")
        process.terminate.assert_called_once_with()


class ToolsDirectoryTest(unittest.TestCase):
    """bench, convert and mirror run scripts from TOOLS. A source tree that built
    only a sibling engine (make qwen36) has no GLM binary beside the launcher; it
    sent them to the installed layout's libexec/colibri/tools, which is not there."""

    def load_copy(self, launcher_dir):
        os.makedirs(launcher_dir, exist_ok=True)
        launcher = os.path.join(launcher_dir, "coli")
        with open(launcher, "wb") as f:
            f.write(CLI.read_bytes())
        loader = importlib.machinery.SourceFileLoader("coli_tools_dir_test", launcher)
        spec = importlib.util.spec_from_loader(loader.name, loader)
        module = importlib.util.module_from_spec(spec)
        with mock.patch.dict(os.environ, {}, clear=False), mock.patch.object(sys, "path", list(sys.path)):
            os.environ.pop("COLI_ENGINE", None)
            loader.exec_module(module)
        return module

    def test_a_tree_with_only_a_sibling_engine_finds_its_own_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, "c")
            os.makedirs(os.path.join(source, "tools"))
            open(os.path.join(source, "qwen36"), "w").close()
            cli = self.load_copy(source)
            self.assertEqual(cli.TOOLS, os.path.join(cli.HERE, "tools"))

    def test_an_installed_launcher_still_uses_libexec(self):
        with tempfile.TemporaryDirectory() as tmp:
            cli = self.load_copy(os.path.join(tmp, "bin"))
            self.assertEqual(cli.TOOLS, os.path.join(os.path.dirname(cli.HERE), "libexec", "colibri", "tools"))


if __name__ == "__main__":
    unittest.main()
