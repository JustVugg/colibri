"""env_for: default Windows misurati (DIRECT/PIPE/PILOT_REAL + blocco OMP).

Carica `coli` come modulo (ha la guardia __main__) e verifica il contratto:
- win32: i tre default I/O e il blocco OMP sono setdefault
- un override esplicito dell'utente vince sempre
- COLI_NO_OMP_TUNE spegne SOLO il blocco OMP, non i default I/O
- non-win32: env_for non tocca nulla di tutto questo
"""
import contextlib
import importlib.machinery
import importlib.util
import io
import os
import json
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

_loader = importlib.machinery.SourceFileLoader("coli_cli", str(HERE / "coli"))
_spec = importlib.util.spec_from_loader("coli_cli", _loader)
coli = importlib.util.module_from_spec(_spec)
_loader.exec_module(coli)

_MODEL_DIR = tempfile.TemporaryDirectory()
_MODEL = Path(_MODEL_DIR.name)
(_MODEL / "config.json").write_text(
    json.dumps({"model_type": "glm_moe_dsa"}), encoding="utf-8")


def args(**over):
    base = dict(model=str(_MODEL), policy="quality", ram=0, ngen=0, topp=0, topk=0,
                temp=None, repin=0, ctx=0, auto_tier=False, gpu=None, vram=0)
    base.update(over)
    return types.SimpleNamespace(**base)


class V4GgufCheckpointTest(unittest.TestCase):
    """The DeepSeek V4 CUDA recipe's 22-slot RAM-cache cap is for a GGUF checkpoint's tier
    (a directory tools/gguf_import.py made, with its gguf.json), not for safetensors."""

    def test_gguf_import_directory(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(coli.v4_gguf_checkpoint(d))
            (Path(d) / "gguf.json").write_text('{"gguf": "x.gguf"}', encoding="utf-8")
            self.assertTrue(coli.v4_gguf_checkpoint(d))

    def test_no_model(self):
        self.assertFalse(coli.v4_gguf_checkpoint(None))
        self.assertFalse(coli.v4_gguf_checkpoint(""))

    def _slots(self, gguf, environ=None):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "config.json").write_text(json.dumps({"model_type": "deepseek_v4"}), encoding="utf-8")
            if gguf:
                (Path(d) / "gguf.json").write_text('{"gguf": "x.gguf"}', encoding="utf-8")
            env = dict({"COLI_CUDA": "1", "COLI_NO_OMP_TUNE": "1"}, **(environ or {}))
            with mock.patch.dict(os.environ, env, clear=True):
                return coli.env_for_engine(args(model=d), "deepseek_v4").get("COLI_V4_EXPERT_SLOTS")

    def test_the_cap_follows_the_checkpoint(self):
        self.assertEqual(self._slots(gguf=True), "22")
        self.assertIsNone(self._slots(gguf=False))

    def test_a_value_the_user_set_wins(self):
        self.assertEqual(self._slots(gguf=True, environ={"COLI_V4_EXPERT_SLOTS": "64"}), "64")


class EnvDefaultsTest(unittest.TestCase):
    def env_for_with(self, environ, platform, cuda=False):
        """Run env_for on a bare-chat args() under a faked env + platform.

        cuda=False by default so the existing default-I/O tests stay
        deterministic: the Windows auto-enable branch calls cuda_binary() and
        (if True) discover_gpus(), both of which reach the real machine — faking
        False keeps these tests independent of the host's GPU."""
        with mock.patch.dict(os.environ, environ, clear=True), \
             mock.patch.object(sys, "platform", platform), \
             mock.patch.object(coli, "cuda_binary", return_value=cuda), \
             mock.patch("resource_plan.physical_cpu_count", return_value=8):
            return coli.env_for(args())

    def test_win32_sets_measured_defaults(self):
        e = self.env_for_with({}, "win32")
        self.assertEqual(e["DIRECT"], "1")
        self.assertEqual(e["PIPE"], "1")
        self.assertEqual(e["PILOT_REAL"], "1")
        self.assertEqual(e["OMP_WAIT_POLICY"], "active")
        self.assertEqual(e["KMP_BLOCKTIME"], "200")  # libomp (clang): no endless idle spin
        self.assertNotIn("OMP_PROC_BIND", e)  # MinGW libgomp: niente affinity

    def test_passive_keeps_libomp_blocktime_zero(self):
        # libomp gives passive its blocktime 0 only while KMP_BLOCKTIME is unset
        e = self.env_for_with({"OMP_WAIT_POLICY": "passive"}, "win32")
        self.assertNotIn("KMP_BLOCKTIME", e)

    def test_explicit_override_wins(self):
        e = self.env_for_with({"DIRECT": "0", "PIPE": "0"}, "win32")
        self.assertEqual(e["DIRECT"], "0")
        self.assertEqual(e["PIPE"], "0")
        self.assertEqual(e["PILOT_REAL"], "1")  # non overridden -> default

    def test_kill_switch_scope_is_omp_only(self):
        e = self.env_for_with({"COLI_NO_OMP_TUNE": "1"}, "win32")
        self.assertNotIn("OMP_WAIT_POLICY", e)
        self.assertNotIn("KMP_BLOCKTIME", e)
        self.assertNotIn("OMP_NUM_THREADS", e)
        self.assertEqual(e["DIRECT"], "1")   # i default I/O restano attivi
        self.assertEqual(e["PIPE"], "1")

    def test_non_windows_untouched(self):
        e = self.env_for_with({}, "linux")
        for k in ("DIRECT", "PIPE", "PILOT_REAL", "OMP_WAIT_POLICY", "KMP_BLOCKTIME"):
            self.assertNotIn(k, e)


class GpuNoneTest(unittest.TestCase):
    """--gpu none is the CPU on every backend: a Metal build of qwen36 or qwen38 runs on the
    Apple GPU unless COLI_METAL=0, so a COLI_METAL=1 left in the environment kept it (#3668)."""

    def setUp(self):
        from tests.test_resource_plan import ResourcePlanTest
        self.fixture = ResourcePlanTest()
        self.fixture.setUp()
        self.fixture.write_qwen38()
        self.addCleanup(self.fixture.tearDown)

    def test_serve_turns_every_gpu_off(self):
        opts = args(model=str(self.fixture.model), ctx=128, gpu="none", port=8080,
                    cap=None, auto_tier=False, no_tune_profile=True)
        with mock.patch.object(sys, "platform", "darwin"), \
             mock.patch.dict(os.environ, {"COLI_METAL": "1", "COLI_NO_OMP_TUNE": "1"}, clear=True):
            env = coli._serve_engine_env(opts, "qwen38")
        self.assertEqual([env.get(k) for k in ("COLI_CUDA", "COLI_VULKAN", "COLI_METAL")], ["0", "0", "0"])

    def test_the_plan_sees_the_cpu_too(self):
        with mock.patch.dict(os.environ, {"COLI_METAL": "1"}, clear=True):
            env = coli.vulkan_plan_env(args(gpu="none"), None)
            self.assertEqual((env["COLI_VULKAN"], env["COLI_METAL"]), ("0", "0"))
            self.assertEqual(coli.vulkan_plan_env(args(gpu=None), None)["COLI_METAL"], "1")   # no --gpu: as set


class AutoTierKillSwitchTest(unittest.TestCase):
    """--auto-tier on the GLM path: the plan's team under COLI_NO_OMP_TUNE.

    env_for sets no team of its own under the kill switch (above), and the
    sibling launcher takes the plan's team out again under it. The model is the
    smallest one build_plan reads; the machine is 48 cores under a CPU quota of
    7.65, so the launcher's team and the plan's are both 7. Its free memory is
    given too: under the Windows platform a host with no /proc/meminfo would
    otherwise be asked through the Windows API."""

    def team(self, environ, windows_gpu=False):
        """OMP_NUM_THREADS as the engine gets it. `windows_gpu`: no --auto-tier, the
        plan a bare Windows launch builds when it finds a card for its CUDA build."""
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            (model / "config.json").write_text(json.dumps({
                "model_type": "glm_moe_dsa", "num_hidden_layers": 2, "n_routed_experts": 2,
                "kv_lora_rank": 4, "qk_rope_head_dim": 2, "qk_nope_head_dim": 3,
                "v_head_dim": 5, "num_attention_heads": 2}), encoding="utf-8")
            header, end = {}, 0
            for name, size in (("model.embed_tokens.weight", 100),
                               ("model.layers.0.self_attn.q_a_proj.weight", 200),
                               ("model.layers.1.mlp.experts.0.gate_proj.weight", 30),
                               ("model.layers.1.mlp.experts.0.up_proj.weight", 30)):
                header[name] = {"dtype": "U8", "shape": [size], "data_offsets": [end, end + size]}
                end += size
            raw = json.dumps(header).encode()
            (model / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(end))
            launch = args(model=str(model), auto_tier=not windows_gpu,
                          gpu=None if windows_gpu else "none", kv_slots=1,
                          no_tune_profile=True, cap=None)
            card = {"index": 0, "name": "card", "total_bytes": 16 << 30, "free_bytes": 15 << 30}
            with mock.patch.dict(os.environ, {"HOME": tmp, **environ}, clear=True), \
                 mock.patch.object(sys, "platform", "win32" if windows_gpu else "linux"), \
                 mock.patch.object(coli, "cuda_binary", return_value=windows_gpu), \
                 mock.patch.object(coli, "vulkan_binary", return_value=False), \
                 mock.patch("resource_plan.discover_gpus", return_value=[card]), \
                 mock.patch("resource_plan.memory_available", return_value=64 << 30), \
                 mock.patch("resource_plan.performance_core_count", return_value=None), \
                 mock.patch("resource_plan.physical_cpu_count", return_value=48), \
                 mock.patch("resource_plan.cgroup_cpu_quota", return_value=7.65), \
                 mock.patch("resource_plan.allowed_cpu_count", return_value=None), \
                 contextlib.redirect_stderr(io.StringIO()):
                return coli.env_for(launch).get("OMP_NUM_THREADS")

    def test_the_kill_switch_keeps_the_plan_from_choosing_a_team(self):
        self.assertIsNone(self.team({"COLI_NO_OMP_TUNE": "1"}))

    def test_without_the_kill_switch_the_team_is_set(self):
        self.assertEqual(self.team({}), "7")

    def test_a_team_asked_for_by_name_stays_under_the_kill_switch(self):
        self.assertEqual(self.team({"COLI_NO_OMP_TUNE": "1", "OMP_NUM_THREADS": "24"}), "24")

    def test_the_kill_switch_holds_for_the_plan_of_a_bare_windows_launch(self):
        self.assertIsNone(self.team({"COLI_NO_OMP_TUNE": "1"}, windows_gpu=True))


class SiblingPlanRefusalTest(unittest.TestCase):
    """A sibling auto-tier refusal is a launcher diagnostic, never a traceback
    or a child started with an implicit over-budget cache."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.model = Path(self.directory.name)
        (self.model / "config.json").write_text(
            json.dumps({"model_type": "qwen4_exp_text"}), encoding="utf-8")

    def tearDown(self):
        self.directory.cleanup()

    def refusal_args(self, **overrides):
        values = dict(
            model=str(self.model), policy="quality", ram=0, ngen=8, topp=0,
            topk=0, temp=None, repin=0, ctx=0, auto_tier=True, gpu=None,
            vram=0, kv_slots=1, no_tune_profile=True, cap=None,
            no_attach=True, attach=None, api_key=None,
        )
        values.update(overrides)
        return types.SimpleNamespace(**values)

    def plan_refusal(self):
        return mock.patch(
            "resource_plan.build_plan",
            return_value={"model": {"family_id": "qwen38"}},
        ), mock.patch(
            "resource_plan.environment_for_plan",
            side_effect=ValueError(
                "Qwen3.8 RAM budget cannot hold one expert slot per loaded layer"
            ),
        )

    def test_chat_refuses_before_popen_without_traceback(self):
        build_plan, environment = self.plan_refusal()
        with mock.patch.object(coli, "need_model"), \
             mock.patch.object(coli, "engine_for", return_value="/engines/qwen38"), \
             mock.patch.object(coli, "resource_request", return_value=(0, 0, [], 0)), \
             mock.patch("resource_plan.physical_cpu_count", return_value=8), \
             mock.patch.object(coli, "banner"), build_plan, environment, \
             mock.patch.object(coli.subprocess, "Popen") as popen:
            with self.assertRaises(SystemExit) as stopped:
                coli.cmd_chat(self.refusal_args())
        message = str(stopped.exception)
        self.assertIn("invalid resource plan", message)
        self.assertIn("one expert slot", message)
        self.assertNotIn("Traceback", message)
        popen.assert_not_called()

    def test_serve_refuses_without_starting_or_leaving_pidfile(self):
        build_plan, environment = self.plan_refusal()
        pidfile = self.model / "serve.pid"
        arguments = self.refusal_args(
            port=9123, host="127.0.0.1", model_id=None,
            cluster_coordinator=None, cluster_workers=None,
        )
        with mock.patch.object(coli, "need_model"), \
             mock.patch.object(coli, "engine_for", return_value="/engines/qwen38"), \
             mock.patch.object(coli, "resource_request", return_value=(0, 0, [], 0)), \
             mock.patch("resource_plan.physical_cpu_count", return_value=8), \
             mock.patch.object(coli, "serve_pidfile", return_value=str(pidfile)), \
             mock.patch.object(coli, "banner"), build_plan, environment, \
             mock.patch("openai_server.ARCH", "glm"), \
             mock.patch("openai_server.serve") as serve:
            with self.assertRaises(SystemExit) as stopped:
                coli.cmd_serve(arguments)
        self.assertIn("invalid resource plan", str(stopped.exception))
        serve.assert_not_called()
        self.assertFalse(pidfile.exists())

    def test_the_refusal_names_the_context_that_starts(self):
        # #3436: --ctx 128000 left Qwen4's expert cache no slot. A plan stands in whose state takes
        # 50 KB a token of what the RAM gives the cache; the refusal names the largest --ctx (in
        # 1024s) that leaves one slot, planned on the refused plan's memory, disk and devices.
        import resource_plan
        GB = resource_plan.GB
        seen = []

        def plan_at(model, ram, ctx, devices, vram, **kw):
            seen.append((ctx, kw.get("available_memory"), kw.get("available_disk"), kw.get("gpus")))
            room = 6 * GB - ctx * 50_000
            return {"model": {"family_id": "qwen38"}, "memory": {"available_bytes": 11 * GB},
                    "tiers": {"disk": {"available_bytes": 200 * GB},
                              "vram": {"devices": [{"index": 0, "name": "igpu", "free_bytes": 2 * GB,
                                                    "reserve_bytes": GB, "usable_bytes": GB}]},
                              "ram": {"budget_bytes": 9 * GB, "dense_bytes": int(2.8 * GB),
                                      "sequence_state_bytes": ctx * 50_000,
                                      "cache_slots_per_layer": max(0, room // (100 << 20))}}}

        environment = mock.patch("resource_plan.environment_for_plan", side_effect=ValueError(
            "Qwen3.8 RAM budget cannot hold one expert slot per loaded layer"))
        with mock.patch.object(coli, "need_model"), \
             mock.patch.object(coli, "engine_for", return_value="/engines/qwen38"), \
             mock.patch.object(coli, "resource_request", return_value=(0, 128000, None, 0)), \
             mock.patch("resource_plan.physical_cpu_count", return_value=8), \
             mock.patch.object(coli, "banner"), mock.patch("resource_plan.build_plan", side_effect=plan_at), \
             environment, mock.patch.object(coli.subprocess, "Popen") as popen:
            with self.assertRaises(SystemExit) as stopped:
                coli.cmd_chat(self.refusal_args(ctx=128000))
        message = str(stopped.exception)
        popen.assert_not_called()
        # one slot (100 MiB) a layer while the state leaves it
        fit = max(c for c in range(4096, 128000, 1024) if 6 * GB - c * 50_000 >= 100 << 20)
        self.assertIn(f"--ctx {fit} is the most that starts now", message)
        self.assertIn("128000 tokens of context take 6.4 GB of conversation state: in the 9.0 GB of RAM "
                      "the plan has now (2.8 GB of it the dense part) the expert cache gets no slot.", message)
        self.assertEqual(seen[0][0], 128000)
        self.assertTrue(all(s[1:3] == (11 * GB, 200 * GB) for s in seen[1:]))
        self.assertTrue(all(s[3] == [{"index": 0, "name": "igpu", "free_bytes": 2 * GB}] for s in seen[1:]))
        self.assertLess(len(seen), 12)   # a bisection, not a walk


class CudaAutoEnableTest(unittest.TestCase):
    """Windows bare `coli chat` (no --gpu/--vram/--auto-tier) used to ALWAYS run
    CPU-only even on a CUDA build with a GPU present. env_for now auto-enables
    CUDA on win32 when cuda_binary() is True and a GPU is discoverable; falls
    back to CPU with a warning if nvidia-smi (discover_gpus) is missing; stays
    silent on a CPU build; and never touches the Linux path."""

    def _env_for(self, platform, cuda, gpus, plan=None):
        # Patch discover_gpus / build_plan / environment_for_plan at the
        # resource_plan module (env_for imports them lazily on each call, so the
        # patches are live when those imports run). Stubbing the planner keeps
        # the test independent of a real model dir (args().model == "X").
        import resource_plan
        a = args()
        GPB = 1024 ** 3
        if plan is None:
            plan = {"tiers": {"ram": {"budget_bytes": 16 * GPB, "cache_slots_per_layer": 4},
                              "vram": {"budget_bytes": int(8.0 * GPB), "devices": gpus}}}

        def fake_environment_for_plan(p, env, cuda_enabled=True):
            # Mirror the real contract: size CUDA_EXPERT_GB from the plan's VRAM
            # budget (this is the value env_for propagates into the engine env).
            r = dict(env)
            if cuda_enabled and p["tiers"]["vram"]["devices"] and p["tiers"]["vram"]["budget_bytes"] > 0:
                r["CUDA_EXPERT_GB"] = f"{p['tiers']['vram']['budget_bytes'] / GPB:.3f}"
            return r

        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch.object(sys, "platform", platform), \
             mock.patch.object(coli, "cuda_binary", return_value=cuda), \
             mock.patch.object(resource_plan, "discover_gpus", return_value=gpus), \
             mock.patch.object(resource_plan, "physical_cpu_count", return_value=8), \
             mock.patch.object(resource_plan, "build_plan", return_value=plan), \
             mock.patch.object(resource_plan, "environment_for_plan",
                               side_effect=fake_environment_for_plan):
            return coli.env_for(a)

    def _fake_gpu(self, index=0, name="NVIDIA GeForce RTX 5070 Ti",
                  total_mib=16384, free_mib=15000):
        return {"index": index, "name": name,
                "total_bytes": total_mib * 1024 * 1024,
                "free_bytes": free_mib * 1024 * 1024}

    def test_win32_auto_enables_cuda_when_gpu_present(self):
        e = self._env_for("win32", cuda=True, gpus=[self._fake_gpu()])
        self.assertEqual(e["COLI_CUDA"], "1")
        self.assertEqual(e["COLI_GPUS"], "0")
        # VRAM budget is sized from free VRAM by build_plan (real minus reserve),
        # so it must be present and positive — never a guess or zero.
        self.assertIn("CUDA_EXPERT_GB", e)
        self.assertGreater(float(e["CUDA_EXPERT_GB"]), 0.0)
        # No dense size in this plan: dense placement is not decided here.
        self.assertNotIn("CUDA_DENSE", e)

    def test_win32_puts_the_dense_trunk_on_a_card_that_holds_it(self):
        """#1409: a 5090 (30.7 GB tier) with a 12.5 GB dense trunk ran the trunk
        on the CPU because the auto path never set CUDA_DENSE. When the plan says
        the trunk fits with room for experts, it goes on the card and its bytes
        leave the expert budget, or the lazy dense uploads fail against a full
        tier (#687)."""
        GPB = 1024 ** 3
        gpus = [self._fake_gpu(name="NVIDIA GeForce RTX 5090", total_mib=34000, free_mib=33000)]
        plan = {"tiers": {"ram": {"budget_bytes": 120 * GPB, "cache_slots_per_layer": 62,
                                  "dense_bytes": int(12.5 * GPB)},
                          "vram": {"budget_bytes": int(30.7 * GPB), "devices": gpus}}}
        e = self._env_for("win32", cuda=True, gpus=gpus, plan=plan)
        self.assertEqual(e["CUDA_DENSE"], "1")
        self.assertAlmostEqual(float(e["CUDA_EXPERT_GB"]), 30.7 - 12.5, places=2)

    def test_win32_keeps_the_dense_trunk_on_cpu_when_the_card_is_too_small(self):
        GPB = 1024 ** 3
        gpus = [self._fake_gpu(total_mib=16384, free_mib=15000)]
        plan = {"tiers": {"ram": {"budget_bytes": 64 * GPB, "cache_slots_per_layer": 8,
                                  "dense_bytes": int(12.5 * GPB)},
                          "vram": {"budget_bytes": int(13.0 * GPB), "devices": gpus}}}
        e = self._env_for("win32", cuda=True, gpus=gpus, plan=plan)
        self.assertNotIn("CUDA_DENSE", e)          # 0.5 GB left for experts: not worth it
        self.assertAlmostEqual(float(e["CUDA_EXPERT_GB"]), 13.0, places=2)

    def test_win32_preserves_explicit_expert_budget_before_dense_placement(self):
        """Automatic dense placement must not resize an explicit expert tier.

        Exercise the real environment_for_plan: it preserves the user's value,
        so env_for must not overwrite it afterwards or add an unbudgeted trunk.
        Device discovery and the size plan are synthetic; no GPU is required.
        """
        import resource_plan
        GPB = 1024 ** 3
        gpus = [self._fake_gpu(total_mib=34000, free_mib=33000)]
        for requested in ("20.000", "auto", "0"):
            with self.subTest(CUDA_EXPERT_GB=requested):
                budget = 20.0 if requested == "20.000" else 30.7
                plan = {"policy": {"name": "quality"},
                        "cpu": {"physical_cores": 8},
                        "tiers": {"ram": {"budget_bytes": 120 * GPB,
                                          "cache_slots_per_layer": 62,
                                          "dense_bytes": int(12.5 * GPB)},
                                  "vram": {"budget_bytes": int(budget * GPB),
                                           "devices": gpus}}}
                with mock.patch.dict(os.environ, {"CUDA_EXPERT_GB": requested}, clear=True), \
                     mock.patch.object(sys, "platform", "win32"), \
                     mock.patch.object(coli, "cuda_binary", return_value=True), \
                     mock.patch.object(resource_plan, "discover_gpus", return_value=gpus), \
                     mock.patch.object(resource_plan, "physical_cpu_count", return_value=8), \
                     mock.patch.object(resource_plan, "build_plan", return_value=plan):
                    e = coli.env_for(args())
                self.assertEqual(e["CUDA_EXPERT_GB"], requested)
                self.assertNotIn("CUDA_DENSE", e)

    def test_win32_falls_back_to_cpu_when_nvidia_smi_missing(self):
        # coli_cuda.dll present (cuda=True) but nvidia-smi absent (no GPUs found)
        # -> warn + CPU-only, never crash, never set COLI_CUDA.
        e = self._env_for("win32", cuda=True, gpus=[])
        self.assertNotIn("COLI_CUDA", e)
        self.assertNotIn("COLI_GPUS", e)
        self.assertNotIn("CUDA_EXPERT_GB", e)

    def test_win32_does_not_auto_enable_an_unqualified_gpu(self):
        # A device whose free memory is not qualified as a placement budget
        # (free_bytes is None -- a Windows AMD part found through hipInfo) is
        # discovered and worth reporting, but auto-enable is an automatic
        # placement decision and must not be made from it. Bare `coli chat`
        # stays on the CPU path, exactly as if nothing had been found.
        identity_only = {"index": 0, "name": "AMD Radeon(TM) 8060S Graphics",
                         "arch": "gfx1151", "total_bytes": 78 * 1024 ** 3,
                         "free_bytes": None, "unified_memory": True}
        e = self._env_for("win32", cuda=True, gpus=[identity_only])
        self.assertNotIn("COLI_CUDA", e)
        self.assertNotIn("COLI_GPUS", e)
        self.assertNotIn("CUDA_EXPERT_GB", e)

    def test_win32_cpu_build_stays_silent(self):
        # No coli_cuda.dll (cuda=False) -> CPU build, nothing GPU-related emitted.
        e = self._env_for("win32", cuda=False, gpus=[self._fake_gpu()])
        self.assertNotIn("COLI_CUDA", e)
        self.assertNotIn("COLI_GPUS", e)

    def test_linux_bare_chat_not_auto_enabled(self):
        # The auto-enable is scoped to win32: a Linux bare chat with a GPU
        # present must NOT turn CUDA on (Linux keeps the explicit-flag UX).
        e = self._env_for("linux", cuda=True, gpus=[self._fake_gpu()])
        self.assertNotIn("COLI_CUDA", e)
        self.assertNotIn("CUDA_EXPERT_GB", e)


class CudaDeviceOrderTest(unittest.TestCase):
    """#2887: --gpu and the setup name nvidia-smi's indices (the PCI bus order); the CUDA runtime counts
    the fastest device first unless CUDA_DEVICE_ORDER says otherwise, so on two V100s beside a Quadro
    P2000 --gpu 1,2 opened a V100 and the P2000. Every engine's environment asks for the bus order."""

    def test_the_bus_order_unless_the_user_set_one(self):
        self.assertEqual(coli.cuda_device_order({})["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        self.assertEqual(coli.cuda_device_order({"CUDA_DEVICE_ORDER": "FASTEST_FIRST"})["CUDA_DEVICE_ORDER"],
                         "FASTEST_FIRST")

    def test_glm_engine_environment(self):
        e = CudaAutoEnableTest()._env_for("win32", cuda=True, gpus=[
            {"index": 1, "name": "Tesla V100-SXM2-16GB", "total_bytes": 16 << 30, "free_bytes": 15 << 30},
            {"index": 2, "name": "Tesla V100-SXM2-16GB", "total_bytes": 16 << 30, "free_bytes": 15 << 30}])
        self.assertEqual(e["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        self.assertEqual(e["COLI_GPUS"], "1,2")

    def test_sibling_engine_environment(self):
        a = args(cluster_workers=None, cluster_coordinator=None)
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(coli.env_for_engine(a, "glm53")["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        with mock.patch.dict(os.environ, {"CUDA_DEVICE_ORDER": "FASTEST_FIRST"}, clear=True):
            self.assertEqual(coli.env_for_engine(a, "glm53")["CUDA_DEVICE_ORDER"], "FASTEST_FIRST")


class Dsv4CudaDetectTest(unittest.TestCase):
    """dsv4_cuda_available: the Windows check is a DLL next to the engine, but
    Linux links the tier straight into the binary (nvcc, -lcudart), so the DLL
    probe there rejected every valid `make deepseek-v4 CUDA=1` build (#1219)."""

    def _detect(self, platform, ldd_stdout=None, dll=False, engine_exists=True,
                ldd_error=None, dll_name="coli_cuda_dsv4.dll"):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        eng = Path(tmp.name) / "deepseek"
        if engine_exists:
            eng.write_bytes(b"")
        if dll:
            (Path(tmp.name) / dll_name).write_bytes(b"")
        fake_run = mock.Mock(return_value=types.SimpleNamespace(stdout=ldd_stdout or ""),
                             side_effect=ldd_error)
        with mock.patch.object(sys, "platform", platform), \
             mock.patch.object(coli, "engine_for", return_value=str(eng)), \
             mock.patch.object(coli.subprocess, "run", fake_run):
            return coli.dsv4_cuda_available(str(_MODEL))

    def test_linux_cuda_link_detected(self):
        out = "\tlibcudart.so.12 => /opt/cuda/lib64/libcudart.so.12 (0x00007f)\n"
        self.assertTrue(self._detect("linux", ldd_stdout=out))

    def test_linux_hip_link_is_dsv4_cuda(self):
        # The native V4 tier is a HIP build too (libamdhip64).
        out = "\tlibamdhip64.so.6 => /opt/rocm/lib/libamdhip64.so.6 (0x00007f)\n"
        self.assertTrue(self._detect("linux", ldd_stdout=out))

    def test_linux_cpu_build_rejected(self):
        out = "\tlibc.so.6 => /usr/lib/libc.so.6 (0x00007f)\n"
        self.assertFalse(self._detect("linux", ldd_stdout=out))

    def test_linux_broken_link_rejected(self):
        out = "\tlibcudart.so.12 => not found\n"
        self.assertFalse(self._detect("linux", ldd_stdout=out))

    def test_linux_missing_engine_rejected(self):
        self.assertFalse(self._detect("linux", engine_exists=False))

    def test_linux_ldd_failures_are_rejected(self):
        for error in (FileNotFoundError("ldd"),
                      subprocess.TimeoutExpired(["ldd", "deepseek"], 3)):
            with self.subTest(error=type(error).__name__):
                self.assertFalse(self._detect("linux", ldd_error=error))

    def test_unexpected_ldd_errors_are_not_hidden(self):
        with self.assertRaises(RuntimeError):
            self._detect("linux", ldd_error=RuntimeError("test bug"))

    def test_win32_dll_detected(self):
        self.assertTrue(self._detect("win32", dll=True))

    def test_win32_deepgemm_dll_alone_detected(self):
        # backend_loader_dsv4.c tries coli_cuda_dsv4_dg.dll first and
        # coli_cuda_dsv4.dll second, and `coli doctor` accepts either. --gpu
        # refused an install that had only the DeepGEMM build next to it.
        self.assertTrue(self._detect("win32", dll=True,
                                     dll_name="coli_cuda_dsv4_dg.dll"))

    def test_win32_unrelated_dll_rejected(self):
        self.assertFalse(self._detect("win32", dll=True, dll_name="coli_cuda.dll"))

    def test_win32_missing_dll_rejected(self):
        self.assertFalse(self._detect("win32", dll=False))

    def test_macos_has_no_dsv4_cuda_tier(self):
        self.assertFalse(self._detect("darwin", ldd_stdout="libcudart.so"))

    def test_build_hint_names_the_right_build(self):
        with mock.patch.object(sys, "platform", "linux"):
            self.assertIn("make deepseek-v4 CUDA=1", coli.dsv4_cuda_build_hint())
        with mock.patch.object(sys, "platform", "win32"):
            self.assertIn("coli_cuda_dsv4.dll", coli.dsv4_cuda_build_hint())
        with mock.patch.object(sys, "platform", "darwin"):
            hint = coli.dsv4_cuda_build_hint()
            self.assertIn("only on Linux and Windows", hint)
            self.assertNotIn("CUDA=1", hint)



class DefaultOmpTeamTest(unittest.TestCase):
    """The launcher's OMP_NUM_THREADS is a default the engine may still lower (omp_tune.h's team
    probe), and says so; a user's is left alone and unmarked."""

    def test_the_default_is_marked_and_a_users_team_is_not(self):
        import resource_plan
        env = {}
        resource_plan.default_omp_team(env, 24)
        self.assertEqual(env, {"OMP_NUM_THREADS": "24", "COLI_OMP_TEAM_AUTO": "1"})
        env = {"OMP_NUM_THREADS": "8"}
        resource_plan.default_omp_team(env, 24)
        self.assertEqual(env, {"OMP_NUM_THREADS": "8"})


if __name__ == "__main__":
    unittest.main()


class ClusterWorkerCapTest(unittest.TestCase):
    """`coli cluster worker` must hand the engine a number, never "None".

    --cap comes from the shared parser and defaults to None, meaning "auto".
    The worker used to stringify it straight into argv, so a launch without an
    explicit --cap died on the engine's own argument check with
    `cache/layer: expected a whole number, got "None"` (#1452). Every other
    direct-engine launcher resolves it through cap_for_launch; this one now
    does too.
    """

    def _worker_argv(self, cap):
        captured = {}

        def fake_call(cmd, env=None, **kwargs):
            captured["cmd"] = cmd
            return 0

        a = args(cap=cap, ebits=8, dbits=8, port=9100, layers="0-1",
                 coordinator=None, advertise_host=None, node_id=None)
        with mock.patch.object(coli, "need_worker_model", return_value="/tmp/engine"), \
             mock.patch.object(coli.subprocess, "call", fake_call):
            coli.cmd_cluster_worker(a)
        return captured["cmd"]

    def test_auto_cap_becomes_a_number(self):
        argv = self._worker_argv(None)
        self.assertNotIn("None", argv)
        int(argv[1])                       # raises if it is not a whole number

    def test_explicit_cap_is_passed_through(self):
        self.assertEqual(self._worker_argv(24)[1], "24")

    def test_glm53_serve_env_carries_cluster_workers(self):
        """`coli serve --cluster-workers` on a glm53 model must reach the
        engine: env_for_engine, not env_for, builds glm53's environment."""
        a = args(cluster_workers="10.0.0.2:9100,10.0.0.3:9100", cluster_coordinator=None)
        with mock.patch.dict(os.environ, {}, clear=True):
            env = coli.env_for_engine(a, "glm53")
        self.assertEqual(env["CLUSTER_WORKERS"], "10.0.0.2:9100,10.0.0.3:9100")

    def test_glm53_worker_gets_its_own_argv(self):
        """glm53 reads every bare number as the cache/layer cap, so the
        colibri.c `cap ebits dbits` triple would leave dbits as the cap; it
        gets the cap and --model instead, and the family check lets it in."""
        with tempfile.TemporaryDirectory() as model:
            Path(model, "config.json").write_text(
                json.dumps({"model_type": "glm5_next"}), encoding="utf-8")
            captured = {}
            a = args(model=model, cap=24, ebits=8, dbits=8, port=9100, layers="0-1",
                     coordinator=None, advertise_host=None, node_id=None)
            with mock.patch.object(coli, "require_model"), \
                 mock.patch.object(coli, "engine_for", return_value="/tmp/glm53"), \
                 mock.patch.object(coli.subprocess, "call",
                                   lambda cmd, env=None, **kw: captured.update(cmd=cmd, env=env) or 0):
                coli.cmd_cluster_worker(a)
        self.assertEqual(captured["cmd"], ["/tmp/glm53", "24", "--model", os.path.abspath(model)])
        self.assertEqual(captured["env"]["EXPERT_WORKER"], "1")
        self.assertEqual(captured["env"]["CLUSTER_WORKER_PORT"], "9100")
