import argparse
import importlib.machinery
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock


HERE = Path(__file__).resolve().parent.parent
CLI = HERE / "coli"


def load_cli():
    loader = importlib.machinery.SourceFileLoader("coli_v4_cli_test", str(CLI))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


class V4CliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cli = load_cli()

    def make_model(self, model_type="deepseek_v4"):
        directory = tempfile.TemporaryDirectory()
        root = Path(directory.name)
        (root / "config.json").write_text(
            json.dumps({"model_type": model_type}), encoding="utf-8"
        )
        (root / "tokenizer.json").write_text("{}", encoding="utf-8")
        return directory, root

    def test_model_arch_detects_deepseek_v4(self):
        directory, root = self.make_model()
        try:
            self.assertEqual(self.cli.model_arch(str(root)), "deepseek_v4")
        finally:
            directory.cleanup()

    def test_engine_for_selects_deepseek_v4_binary(self):
        directory, root = self.make_model()
        try:
            expected = "deepseek_v4.exe" if os.name == "nt" else "deepseek_v4"
            self.assertEqual(Path(self.cli.engine_for(str(root))).name, expected)
        finally:
            directory.cleanup()

    def test_model_arch_selects_olmoe(self):
        directory, root = self.make_model("olmoe")
        try:
            self.assertEqual(self.cli.model_arch(str(root)), "olmoe")
        finally:
            directory.cleanup()

    def test_engine_for_selects_olmoe_binary(self):
        directory, root = self.make_model("olmoe")
        try:
            expected = "olmoe.exe" if os.name == "nt" else "olmoe"
            self.assertEqual(Path(self.cli.engine_for(str(root))).name, expected)
        finally:
            directory.cleanup()

    def test_olmoe_environment_enters_chat_mode(self):
        args = argparse.Namespace(ngen=32, temp=0.25, ram=0, ctx=0)
        env = self.cli.env_for_engine(args, "olmoe")
        self.assertEqual(env["CHAT"], "1")
        self.assertEqual(env["MAX_NEW"], "32")
        # #509 for olmoe: the engine reads COLI_TEMP like every other arch.
        # The legacy TEMP channel double-poisoned on Windows: it overrode the
        # child's %TEMP% directory with "0.25", while a real %TEMP% path read
        # back as atof("C:\...") == 0.0 and silently forced greedy decoding.
        # env starts from os.environ, so TEMP may be inherited — the launcher
        # must simply never write the temperature there.
        self.assertEqual(env["COLI_TEMP"], "0.25")
        self.assertNotEqual(env.get("TEMP"), "0.25")

    def test_olmoe_run_uses_its_engine_and_writes_one_prompt_line(self):
        directory, root = self.make_model("olmoe")
        args = argparse.Namespace(
            model=str(root), prompt=["hello", "world"], ngen=32, ram=0,
            temp=0.25, ctx=0, cap=None,
        )
        captured = {}

        def fake_run(command, **kwargs):
            captured["command"] = command
            captured.update(kwargs)
            return argparse.Namespace(returncode=0)

        try:
            with mock.patch.object(self.cli, "engine_for", return_value="/engines/olmoe"), \
                 mock.patch.object(self.cli, "need_model"), \
                 mock.patch.object(self.cli, "banner"), \
                 mock.patch("resource_plan.physical_cpu_count", return_value=6), \
                 mock.patch.object(self.cli.subprocess, "run", side_effect=fake_run):
                with self.assertRaises(SystemExit) as stopped:
                    self.cli.cmd_run(args)
            self.assertEqual(stopped.exception.code, 0)
            self.assertEqual(captured["command"], ["/engines/olmoe", "16", "8"])
            self.assertEqual(captured["input"], b"hello world\n")
            self.assertNotIn("text", captured)
            self.assertEqual(captured["env"]["CHAT"], "1")
            self.assertEqual(captured["env"]["MAX_NEW"], "32")
            self.assertEqual(captured["env"]["SNAP"], os.path.abspath(str(root)))
        finally:
            directory.cleanup()

    def test_v4_engine_environment_forwards_ram_and_context(self):
        args = argparse.Namespace(ngen=8, temp=0.0, ram=64, ctx=4096)
        env = self.cli.env_for_engine(args, "deepseek_v4")
        self.assertEqual(env["NGEN"], "8")
        self.assertEqual(env["RAM_GB"], "64")
        self.assertEqual(env["CTX"], "4096")

    def test_sister_engines_get_snap_from_the_model_flag(self):
        """#1501 / #1600: `coli run` handed olmoe (and every non-GLM engine) an
        environment without SNAP, so the engine exited with "started without
        a model" while chat and serve, which set it elsewhere, worked.
        SNAP is the model directory, same as env_for() for glm: --model wins
        over a leftover SNAP in the parent environment."""
        from family_registry import family_ids
        for arch in [f for f in family_ids() if f != "glm"]:
            args = argparse.Namespace(ngen=8, temp=None, ram=0, ctx=None, model="models/demo")
            env = self.cli.env_for_engine(args, arch)
            self.assertEqual(env.get("SNAP"), os.path.abspath(args.model), arch)
        with mock.patch.dict(os.environ, {"SNAP": "/elsewhere"}):
            args = argparse.Namespace(ngen=8, temp=None, ram=0, ctx=None, model="models/demo")
            self.assertEqual(
                self.cli.env_for_engine(args, "olmoe")["SNAP"],
                os.path.abspath(args.model),
            )

    def test_v41_ram_flag_overrides_inherited_budget(self):
        args = argparse.Namespace(ngen=8, temp=None, ram=96, ctx=4096)
        with mock.patch.dict(os.environ, {"RAM_GB": "32"}):
            env = self.cli.env_for_engine(args, "deepseek_v41")
        self.assertEqual(env["RAM_GB"], "96")
        self.assertEqual(env["CTX"], "4096")

    def test_kimi_engine_environment_forwards_ram(self):
        """#855: `--ram` reached the environment for deepseek_v4 only, so on Kimi
        K3 it was set and never read -- the flag a user reaches for to bound
        memory did nothing, and the reported session ran itself out of RAM with
        it apparently in effect. kimi_k3 reads RAM_GB now, so coli must send it.
        """
        args = argparse.Namespace(ngen=8, temp=0.0, ram=242, ctx=0)
        env = self.cli.env_for_engine(args, "kimi")
        self.assertEqual(env["RAM_GB"], "242")

    def test_kimi_without_ram_stays_unset(self):
        """Absent --ram, the engine budgets from MemAvailable itself. Sending an
        empty or zero RAM_GB would read as an explicit ceiling of zero."""
        args = argparse.Namespace(ngen=8, temp=0.0, ram=0, ctx=0)
        env = self.cli.env_for_engine(args, "kimi")
        self.assertNotIn("RAM_GB", env)

    def test_qwen_ram_flag_reaches_gateway_planner(self):
        """Qwen's gateway resolves RAM_GB into its positional expert-cache cap.
        A launch budget must reach that planner even though the engine itself
        receives the resolved cap rather than RAM_GB as its cache control."""
        args = argparse.Namespace(ngen=8, temp=None, ram=6, ctx=0)
        for arch in ("qwen36", "qwen38"):
            with self.subTest(arch=arch), mock.patch.dict(os.environ, {"RAM_GB": "12"}, clear=True):
                env = self.cli.env_for_engine(args, arch)
                self.assertEqual(env["RAM_GB"], "6")

    def test_auto_tier_applies_saved_profile_to_sibling_engine(self):
        """#1196 saved sibling profiles, but only GLM's env_for() loaded them.
        A measured V4 lane winner must reach the real chat/serve child, while
        an explicit environment override remains authoritative."""
        directory, root = self.make_model()
        args = argparse.Namespace(
            model=str(root), ngen=8, temp=0.0, ram=0, ctx=0,
            gpu=None, vram=0, auto_tier=True, no_tune_profile=False,
            policy="quality", kv_slots=1,
        )
        measured = {
            "gain": 0.20,
            "winner": {"env": {"V4_LOADER_LANES": "3", "RAM_GB": "32.000"}},
        }
        planned = {"sentinel": "same plan used by tune and launch"}
        def passthrough(_plan, env, cuda_enabled):
            result = dict(env)
            result.setdefault("OMP_NUM_THREADS", "16")
            return result
        try:
            with mock.patch.dict(os.environ, {}, clear=True), \
                 mock.patch("resource_plan.environment_for_plan",
                            side_effect=passthrough), \
                 mock.patch("autotune.load_profile", return_value=measured), \
                 mock.patch.object(self.cli, "engine_for",
                                   return_value="/engines/deepseek_v4"):
                env = self.cli.env_for_engine(args, "deepseek_v4", plan=planned)
            self.assertEqual(env["V4_LOADER_LANES"], "3")
            self.assertEqual(env["RAM_GB"], "32.000")
            self.assertNotIn("OMP_NUM_THREADS", env)

            with mock.patch.dict(os.environ, {"V4_LOADER_LANES": "12"}, clear=True), \
                 mock.patch("resource_plan.environment_for_plan",
                            side_effect=passthrough), \
                 mock.patch("autotune.load_profile", return_value=measured), \
                 mock.patch.object(self.cli, "engine_for",
                                   return_value="/engines/deepseek_v4"):
                env = self.cli.env_for_engine(args, "deepseek_v4", plan=planned)
            self.assertEqual(env["V4_LOADER_LANES"], "12")

            args.ram = 64
            with mock.patch.dict(os.environ, {}, clear=True), \
                 mock.patch("resource_plan.environment_for_plan",
                            side_effect=passthrough), \
                 mock.patch("autotune.load_profile", return_value=measured), \
                 mock.patch.object(self.cli, "engine_for",
                                   return_value="/engines/deepseek_v4"):
                env = self.cli.env_for_engine(args, "deepseek_v4", plan=planned)
            self.assertEqual(env["RAM_GB"], "64")
        finally:
            directory.cleanup()

    def backend_env(self, arch, environ=None, hybrid_cpu=False, profile=None, gguf=True, **flags):
        """env_for_engine on a CUDA build, with the flags that pick the backend.
        hybrid_cpu: 6 performance cores of 14; profile: a saved measured profile;
        gguf: the model is a GGUF import (its gguf.json), not a safetensors checkpoint."""
        values = dict(model="/models/m", ngen=8, temp=0.0, ram=0, ctx=0, gpu=None,
                      vram=0, auto_tier=False, no_tune_profile=profile is None,
                      policy="quality", kv_slots=1)
        values.update(flags)
        args = argparse.Namespace(**values)
        def plan_env(_plan, env, cuda_enabled):
            # a plan with a qualified card and a VRAM budget: the CUDA tier goes in
            result = dict(env)
            if cuda_enabled and result.get("COLI_CUDA") != "0":
                result.setdefault("COLI_CUDA", "1")
            return result
        with mock.patch.dict(os.environ, environ or {}, clear=True), \
             mock.patch.object(self.cli, "dsv4_cuda_available", return_value=True), \
             mock.patch.object(self.cli, "cuda_binary", return_value=True), \
             mock.patch.object(self.cli, "vulkan_binary", return_value=False), \
             mock.patch.object(self.cli, "engine_for", return_value="/engines/x"), \
             mock.patch.object(self.cli, "v4_gguf_checkpoint", return_value=gguf), \
             mock.patch("resource_plan.environment_for_plan", side_effect=plan_env), \
             mock.patch("resource_plan.performance_core_count",
                        return_value=6 if hybrid_cpu else 0), \
             mock.patch("resource_plan.physical_cpu_count", return_value=14), \
             mock.patch("resource_plan.cgroup_cpu_quota", return_value=None), \
             mock.patch("resource_plan.allowed_cpu_count", return_value=14), \
             mock.patch("resource_plan.team_cpu_count", return_value=6), \
             mock.patch("autotune.load_profile", return_value=profile):
            return self.cli.env_for_engine(args, arch, plan={"sentinel": True})

    def test_v4_cuda_recipe_follows_the_backend_the_flags_choose(self):
        """#3235: the V4 CUDA recipe was installed before --gpu, --vram and
        --auto-tier set COLI_CUDA, so those launches went without it, and
        --gpu none under an inherited COLI_CUDA=1 kept it."""
        for flags in ({"gpu": "auto"}, {"vram": 4}, {"auto_tier": True}):
            with self.subTest(**flags):
                env = self.backend_env("deepseek_v4", **flags)
                self.assertEqual(env["COLI_CUDA"], "1")
                self.assertEqual(env["COLI_V4_EXPERT_SLOTS"], "22")
                self.assertEqual(env["COLI_VK_TIER_PROMOTE_PARTIAL"], "4")
                self.assertEqual(env["COLI_VK_HYBRID_SPLIT"], "512")
        env = self.backend_env("deepseek_v4", {"COLI_CUDA": "1"}, gpu="none")
        self.assertEqual(env["COLI_CUDA"], "0")
        for name in ("COLI_V4_EXPERT_SLOTS", "COLI_VK_TIER_PROMOTE_PARTIAL",
                     "COLI_VK_HYBRID_SPLIT"):
            self.assertNotIn(name, env)
        env = self.backend_env("deepseek_v4", {"COLI_V4_EXPERT_SLOTS": "64"}, gpu="auto")
        self.assertEqual(env["COLI_V4_EXPERT_SLOTS"], "64")
        # the 22-slot cap is the GGUF's (#3394): a safetensors checkpoint keeps its cache, the rest of the recipe applies
        env = self.backend_env("deepseek_v4", gguf=False, gpu="auto")
        self.assertNotIn("COLI_V4_EXPERT_SLOTS", env)
        self.assertEqual(env["COLI_VK_TIER_PROMOTE_PARTIAL"], "4")
        self.assertEqual(env["COLI_VK_HYBRID_SPLIT"], "512")
        env = self.backend_env("deepseek_v4")
        self.assertNotIn("COLI_V4_EXPERT_SLOTS", env)

    def test_v41_and_glm53_cuda_recipe_follows_the_backend_the_flags_choose(self):
        for arch in ("deepseek_v41", "glm53"):
            for flags in ({"gpu": "auto"}, {"vram": 4}, {"auto_tier": True}):
                with self.subTest(arch=arch, **flags):
                    env = self.backend_env(arch, **flags)
                    self.assertEqual(env["COLI_CUDA"], "1")
                    self.assertEqual(env["COLI_VK_HYBRID_SPLIT"], "512")
                    self.assertEqual(env["COLI_VK_TIER_PROMOTE_PARTIAL"], "4")
            with self.subTest(arch=arch, gpu="none"):
                env = self.backend_env(arch, {"COLI_CUDA": "1"}, gpu="none")
                self.assertNotIn("COLI_VK_HYBRID_SPLIT", env)
                self.assertNotIn("COLI_VK_TIER_PROMOTE_PARTIAL", env)

    def test_cuda_recipes_respect_the_tier_opt_outs(self):
        """The engines read COLI_VK_TIER, COLI_VK_TIER_HOST, COLI_VK_TIER_EXCLUSIVE and
        COLI_VK_HYBRID as off when they start with 0 (#3238 review)."""
        recipe = ("COLI_V4_EXPERT_SLOTS", "COLI_VK_TIER_PROMOTE_PARTIAL", "COLI_VK_HYBRID_SPLIT")
        for value in ("0", "0off"):
            env = self.backend_env("deepseek_v4", {"COLI_VK_TIER": value}, gpu="auto")
            for name in recipe:
                self.assertNotIn(name, env)
            env = self.backend_env("glm53", {"COLI_VK_TIER": value})
            self.assertNotIn("COLI_VK_TIER_PROMOTE_PARTIAL", env)
        env = self.backend_env("deepseek_v4", {"COLI_VK_TIER": "0",
                                               "COLI_V4_EXPERT_SLOTS": "32"}, gpu="auto")
        self.assertEqual(env["COLI_V4_EXPERT_SLOTS"], "32")
        for name in ("COLI_VK_TIER_HOST", "COLI_VK_TIER_EXCLUSIVE"):
            # no host pool to leave the RAM to: V4 keeps its cache
            env = self.backend_env("deepseek_v4", {name: "0"}, gpu="auto")
            self.assertNotIn("COLI_V4_EXPERT_SLOTS", env)
            self.assertEqual(env["COLI_VK_TIER_PROMOTE_PARTIAL"], "4")

    def test_hybrid_team_needs_the_host_pool_and_hybrid_lane(self):
        env = self.backend_env("deepseek_v41", gpu="auto", hybrid_cpu=True)
        self.assertEqual(env["OMP_NUM_THREADS"], "14")
        self.assertEqual(env["COLI_VK_HYBRID_SCHED"], "dynamic")
        self.assertNotIn("COLI_OMP_TEAM_AUTO", env)
        for name in ("COLI_VK_TIER_HOST", "COLI_VK_TIER_EXCLUSIVE", "COLI_VK_HYBRID"):
            with self.subTest(opt_out=name):
                env = self.backend_env("deepseek_v41", {name: "0"}, gpu="auto",
                                       hybrid_cpu=True)
                self.assertEqual(env["OMP_NUM_THREADS"], "6")
                self.assertEqual(env["COLI_OMP_TEAM_AUTO"], "1")
                self.assertNotIn("COLI_VK_HYBRID_SCHED", env)
                self.assertEqual(env["COLI_VK_HYBRID_SPLIT"], "512")
        env = self.backend_env("deepseek_v41", {"OMP_NUM_THREADS": "8"}, gpu="auto",
                               hybrid_cpu=True)
        self.assertEqual(env["OMP_NUM_THREADS"], "8")
        self.assertNotIn("COLI_VK_HYBRID_SCHED", env)

    def test_measured_team_keeps_the_hybrid_schedule(self):
        """#3238 review: a measured profile that picks the team comes after the
        recipes, so it keeps its team and the schedule stays the default."""
        measured = {"gain": 0.1, "winner": {"env": {"OMP_NUM_THREADS": "10"}}}
        env = self.backend_env("deepseek_v41", auto_tier=True, hybrid_cpu=True,
                               profile=measured)
        self.assertEqual(env["COLI_CUDA"], "1")
        self.assertEqual(env["OMP_NUM_THREADS"], "10")
        self.assertEqual(env["COLI_VK_HYBRID_SCHED"], "dynamic")
        self.assertNotIn("COLI_OMP_TEAM_AUTO", env)
        env = self.backend_env("deepseek_v41", {"OMP_NUM_THREADS": "8"}, auto_tier=True,
                               hybrid_cpu=True, profile=measured)
        self.assertEqual(env["OMP_NUM_THREADS"], "8")

    def test_measured_cap_is_private_and_never_overrides_cli_cap(self):
        measured = {"winner": {"env": {"OMP_NUM_THREADS": "4"}, "cap": 12}}
        env = self.cli.apply_measured_profile({}, measured, set(), None)
        self.assertEqual(env["COLI_PROFILE_CAP"], "12")
        self.assertEqual(env["OMP_NUM_THREADS"], "4")
        explicit = self.cli.apply_measured_profile({}, measured, set(), 7)
        self.assertNotIn("COLI_PROFILE_CAP", explicit)
        self.assertEqual(self.cli.cap_for_launch(None, env, 8), 12)
        self.assertEqual(self.cli.cap_for_launch(7, env, 8), 7)
        self.assertEqual(self.cli.cap_for_launch(
            None, {"COLI_PROFILE_CAP": "12", "COLI_PLAN_CAP": "20"}, 8), 12)
        self.assertEqual(self.cli.cap_for_launch(
            None, {"COLI_PLAN_CAP": "20"}, 8), 20)
        with mock.patch.dict(os.environ, {"CAP": "9"}, clear=True):
            args = argparse.Namespace(cap=None)
            self.assertEqual(self.cli.operator_cap(args, "glm"), 9)
            explicit_env = self.cli.apply_measured_profile(
                {}, measured, set(), self.cli.operator_cap(args, "glm"))
            self.assertNotIn("COLI_PROFILE_CAP", explicit_env)

    def test_ngen_default_differs_for_interactive_commands(self):
        """#889: `coli web` passed --max-tokens 1024, and openai_server clamps a
        request to that ceiling (#260), so the browser's own "max output tokens"
        control silently did nothing above 1024. One-shot runs keep 1024; a
        session where the user has a control gets a ceiling that is not in the
        way. An explicit --ngen always wins."""
        run = argparse.Namespace(ngen=None)
        self.assertEqual(self.cli.ngen_for(run), 1024)
        self.assertEqual(self.cli.ngen_for(run, interactive=True), 16384)
        explicit = argparse.Namespace(ngen=300)
        self.assertEqual(self.cli.ngen_for(explicit), 300)
        self.assertEqual(self.cli.ngen_for(explicit, interactive=True), 300)

    def test_served_sessions_leave_the_ceiling_to_the_context(self):
        """#382: coli serve, web and chat hand the gateway 0 without --ngen, which it
        reads as the context the engine holds; a reasoning model's turn is its reasoning
        plus its answer, and the family's fixed 16384 (8192 for Qwen) cut some short."""
        self.assertEqual(self.cli.serve_max_tokens(argparse.Namespace(ngen=None)), 0)
        self.assertEqual(self.cli.serve_max_tokens(argparse.Namespace(ngen=300)), 300)

    def test_one_shot_env_still_carries_the_historic_ngen(self):
        """The default moved to None so the two cases can be told apart. These
        sites must not become "unset": before, NGEN was always exported."""
        args = argparse.Namespace(ngen=None, temp=None, ram=0, ctx=0)
        env = self.cli.env_for_engine(args, "deepseek_v4")
        self.assertEqual(env["NGEN"], "1024")

    def test_kimi_context_uses_its_registered_environment_channel(self):
        args = argparse.Namespace(ngen=8, temp=0.0, ram=242, ctx=4096)
        env = self.cli.env_for_engine(args, "kimi")
        self.assertNotIn("CTX", env)
        self.assertEqual(env["K3_MAXT"], "4096")
        self.assertNotIn("V4_MTP", env)

    def test_windows_v4_run_passes_chinese_prompt_as_utf8_file(self):
        directory, root = self.make_model()
        prompt = "请用中文解释：存储、内存和显存如何协同推理？"
        args = argparse.Namespace(
            model=str(root), prompt=[prompt], ngen=10, ram=0,
            temp=None, ctx=0,
        )
        captured = {}

        def fake_call(command, env):
            prompt_index = command.index("--prompt-file") + 1
            prompt_path = Path(command[prompt_index])
            captured["command"] = list(command)
            captured["path"] = prompt_path
            captured["bytes"] = prompt_path.read_bytes()
            return 0

        try:
            with mock.patch.object(self.cli.sys, "platform", "win32"), \
                 mock.patch.object(self.cli, "engine_for",
                                   return_value="deepseek_v4.exe"), \
                 mock.patch.object(self.cli, "need_model"), \
                 mock.patch.object(self.cli, "banner"), \
                 mock.patch("resource_plan.physical_cpu_count", return_value=8), \
                 mock.patch.object(self.cli.subprocess, "call",
                                   side_effect=fake_call):
                with self.assertRaises(SystemExit) as stopped:
                    self.cli.cmd_run(args)
            self.assertEqual(stopped.exception.code, 0)
            self.assertEqual(captured["bytes"], prompt.encode("utf-8"))
            self.assertNotIn(prompt, captured["command"])
            self.assertFalse(captured["path"].exists())
        finally:
            directory.cleanup()

    def test_v4_one_shot_translates_profiled_ram_to_cli_memory_limit(self):
        directory, root = self.make_model()
        args = argparse.Namespace(
            model=str(root), prompt=["hello"], ngen=4, ram=0,
            temp=None, ctx=0,
        )
        captured = {}

        def fake_call(command, env):
            captured["command"] = command
            captured["env"] = env
            return 0

        try:
            with mock.patch.object(self.cli.sys, "platform", "linux"), \
                 mock.patch.object(self.cli, "engine_for",
                                   return_value="/engines/deepseek_v4"), \
                 mock.patch.object(self.cli, "need_model"), \
                 mock.patch.object(self.cli, "banner"), \
                 mock.patch.object(self.cli, "env_for_engine",
                                   return_value={"RAM_GB": "32.000"}), \
                 mock.patch.object(self.cli.subprocess, "call",
                                   side_effect=fake_call):
                with self.assertRaises(SystemExit) as stopped:
                    self.cli.cmd_run(args)
            self.assertEqual(stopped.exception.code, 0)
            at = captured["command"].index("--memory-gb")
            self.assertEqual(captured["command"][at + 1], "32.000")
        finally:
            directory.cleanup()

    def test_openai_renderer_uses_native_v4_multiturn_template(self):
        import openai_server

        prompt = openai_server.render_chat_v4(
            [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi!"},
                {"role": "user", "content": "Again"},
            ],
            enable_thinking=True,
        )
        self.assertEqual(
            prompt,
            "<\uff5cbegin\u2581of\u2581sentence\uff5c>Be concise."
            "<\uff5cUser\uff5c>Hello<\uff5cAssistant\uff5c></think>Hi!"
            "<\uff5cend\u2581of\u2581sentence\uff5c>"
            "<\uff5cUser\uff5c>Again<\uff5cAssistant\uff5c><think>",
        )

    def test_openai_renderer_scaffolds_v4_tools(self):
        import openai_server

        prompt = openai_server.render_chat_v4(
            [{"role": "user", "content": "hello"}],
            tools=[{"type": "function", "function": {
                "name": "get_weather",
                "description": "current weather",
                "parameters": {"type": "object", "properties": {
                    "city": {"type": "string"}}, "required": ["city"]}}}],
        )
        self.assertIn("## Tools", prompt)
        self.assertIn('"get_weather"', prompt)
        # Sanity: tool_choice="none" suppresses the declaration.
        no_tools = openai_server.render_chat_v4(
            [{"role": "user", "content": "hello"}],
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
            tool_choice="none",
        )
        self.assertNotIn("## Tools", no_tools)

    def test_v4_cuda_expert_slots_default_follows_resolved_backend_and_host_pool(self):
        """#3235 & #3244: COLI_V4_EXPERT_SLOTS=22 must be decided after --gpu /
        --vram / --auto-tier resolve COLI_CUDA, skipped when COLI_VK_TIER_HOST=0
        disables the host pool, and never overwrite an explicit user value."""
        directory, root = self.make_model()
        # the cap is a GGUF import's (#3394): the model here counts as one
        gguf = mock.patch.object(self.cli, "v4_gguf_checkpoint", return_value=True)
        gguf.start()
        self.addCleanup(gguf.stop)
        base = dict(
            model=str(root), ngen=8, temp=None, ram=0, ctx=0,
            gpu=None, vram=0, auto_tier=False, no_tune_profile=True,
            policy="quality", kv_slots=1,
        )
        try:
            # 1. --gpu auto (CUDA available) resolves COLI_CUDA=1 and injects 22.
            args = argparse.Namespace(**{**base, "gpu": "auto"})
            with mock.patch.dict(os.environ, {}, clear=True), \
                 mock.patch.object(self.cli, "vulkan_gpu", return_value=False), \
                 mock.patch.object(self.cli, "dsv4_cuda_available", return_value=True):
                env = self.cli.env_for_engine(args, "deepseek_v4")
            self.assertEqual(env.get("COLI_CUDA"), "1")
            self.assertEqual(env.get("COLI_V4_EXPERT_SLOTS"), "22")
            self.assertEqual(env.get("COLI_VK_TIER_PROMOTE_PARTIAL"), "4")
            self.assertEqual(env.get("COLI_VK_HYBRID_SPLIT"), "512")

            # 2. --vram 4 (CUDA available) resolves COLI_CUDA=1 and injects 22.
            args = argparse.Namespace(**{**base, "vram": 4})
            with mock.patch.dict(os.environ, {}, clear=True), \
                 mock.patch.object(self.cli, "vulkan_gpu", return_value=False), \
                 mock.patch.object(self.cli, "dsv4_cuda_available", return_value=True):
                env = self.cli.env_for_engine(args, "deepseek_v4")
            self.assertEqual(env.get("COLI_CUDA"), "1")
            self.assertEqual(env.get("COLI_V4_EXPERT_SLOTS"), "22")

            # 3. --auto-tier (CUDA available) resolves COLI_CUDA=1 via plan and injects 22.
            args = argparse.Namespace(**{**base, "auto_tier": True})
            def enable_cuda(_plan, cur_env, cuda_enabled):
                out = dict(cur_env)
                if cuda_enabled:
                    out["COLI_CUDA"] = "1"
                return out
            with mock.patch.dict(os.environ, {}, clear=True), \
                 mock.patch.object(self.cli, "vulkan_gpu", return_value=False), \
                 mock.patch.object(self.cli, "dsv4_cuda_available", return_value=True), \
                 mock.patch("resource_plan.environment_for_plan", side_effect=enable_cuda):
                env = self.cli.env_for_engine(args, "deepseek_v4", plan={"sentinel": True})
            self.assertEqual(env.get("COLI_CUDA"), "1")
            self.assertEqual(env.get("COLI_V4_EXPERT_SLOTS"), "22")

            # 4. --gpu none overrides inherited COLI_CUDA=1 and does NOT inject 22.
            args = argparse.Namespace(**{**base, "gpu": "none"})
            with mock.patch.dict(os.environ, {"COLI_CUDA": "1"}, clear=True), \
                 mock.patch.object(self.cli, "vulkan_gpu", return_value=False):
                env = self.cli.env_for_engine(args, "deepseek_v4")
            self.assertEqual(env.get("COLI_CUDA"), "0")
            self.assertNotIn("COLI_V4_EXPERT_SLOTS", env)
            self.assertNotIn("COLI_VK_TIER_PROMOTE_PARTIAL", env)
            self.assertNotIn("COLI_VK_HYBRID_SPLIT", env)

            # 5a. COLI_VK_TIER_HOST=0 disables auto-injection of COLI_V4_EXPERT_SLOTS=22.
            args = argparse.Namespace(**{**base, "gpu": "auto"})
            with mock.patch.dict(os.environ, {"COLI_VK_TIER_HOST": "0"}, clear=True), \
                 mock.patch.object(self.cli, "vulkan_gpu", return_value=False), \
                 mock.patch.object(self.cli, "dsv4_cuda_available", return_value=True):
                env = self.cli.env_for_engine(args, "deepseek_v4")
            self.assertEqual(env.get("COLI_CUDA"), "1")
            self.assertNotIn("COLI_V4_EXPERT_SLOTS", env)

            # 5b. Explicit COLI_V4_EXPERT_SLOTS is always preserved.
            for extra in ({}, {"COLI_VK_TIER_HOST": "0"}):
                with self.subTest(extra=extra), \
                     mock.patch.dict(os.environ, {"COLI_V4_EXPERT_SLOTS": "128", **extra}, clear=True), \
                     mock.patch.object(self.cli, "vulkan_gpu", return_value=False), \
                     mock.patch.object(self.cli, "dsv4_cuda_available", return_value=True):
                    env = self.cli.env_for_engine(args, "deepseek_v4")
                self.assertEqual(env.get("COLI_V4_EXPERT_SLOTS"), "128")
        finally:
            directory.cleanup()


if __name__ == "__main__":
    unittest.main()
