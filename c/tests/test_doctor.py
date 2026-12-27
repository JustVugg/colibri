import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from doctor import (
    _tensor_layout,
    deep_container_report,
    missing_core_roles,
    cuda_linkage,
    exit_code,
    format_doctor,
    run_doctor,
)
from resource_plan import GB


def write_shard(path, tensors):
    offset = 0
    header = {}
    payload = b""
    for name, size in tensors:
        header[name] = {"dtype": "U8", "shape": [size],
                        "data_offsets": [offset, offset + size]}
        payload += b"\0" * size
        offset += size
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)


class DoctorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.model = self.root / "model"
        self.model.mkdir()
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
        (self.model / "tokenizer.json").write_text("{}")
        write_shard(self.model / "model.safetensors", [
            ("model.embed_tokens.weight", 100),
            ("model.norm.weight", 8),
            ("lm_head.weight", 100),
            ("model.layers.0.self_attn.q_a_proj.weight", 200),
            ("model.layers.1.mlp.experts.0.gate_proj.weight", 30),
            ("model.layers.1.mlp.experts.0.up_proj.weight", 30),
            ("model.layers.1.mlp.experts.1.gate_proj.weight", 30),
            ("model.layers.1.mlp.experts.1.up_proj.weight", 30),
        ])
        self.engine = self.root / "glm"
        self.engine.write_text("#!/bin/sh\nexit 0\n")
        self.engine.chmod(0o755)

    def tearDown(self):
        self.tmp.cleanup()

    def report(self, **overrides):
        arguments = {
            "model": self.model,
            "ram_gb": 16,
            "context": 32,
            "gpu_indices": [],
            "vram_gb": 0,
            "engine_path": self.engine,
            "available_memory": 32 * GB,
            "available_disk": 100 * GB,
            "gpus": [],
            "linkage": {"linked": False, "missing": False},
        }
        arguments.update(overrides)
        return run_doctor(**arguments)

    @staticmethod
    def checks_by_id(report):
        return {check["id"]: check for check in report["checks"]}

    def test_healthy_cpu_install_has_versioned_report(self):
        report = self.report()
        checks = self.checks_by_id(report)

        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["mode"], "standard")
        self.assertEqual(report["status"], "ok")
        self.assertIsNotNone(report["plan"])
        self.assertEqual(checks["accelerator.gpu"]["status"], "skip")
        self.assertEqual(checks["memory.ram"]["status"], "pass")
        self.assertEqual(checks["model.shards"]["details"]["shards"], 1)
        self.assertEqual(exit_code(report), 0)

    def test_glm_rejects_compat_only_tokenizer(self):
        compat = self.model / "tokenizer-compat"
        compat.mkdir()
        (self.model / "tokenizer.json").rename(compat / "tokenizer.json")
        checks = self.checks_by_id(self.report())
        self.assertEqual(checks["model.family"]["details"]["family_id"], "glm")
        self.assertEqual(checks["model.tokenizer"]["status"], "fail")

    def test_missing_model_collects_failures_instead_of_stopping_early(self):
        report = self.report(model=self.root / "missing")
        checks = self.checks_by_id(report)

        self.assertEqual(report["status"], "error")
        self.assertEqual(checks["model.path"]["status"], "fail")
        self.assertEqual(checks["model.config"]["status"], "fail")
        self.assertEqual(checks["model.tokenizer"]["status"], "fail")
        self.assertEqual(checks["model.shards"]["status"], "fail")
        self.assertEqual(checks["storage.disk"]["status"], "skip")
        self.assertIsNone(report["plan"])
        self.assertEqual(exit_code(report), 1)

    def test_non_executable_engine_and_excessive_ram_budget_fail(self):
        self.engine.chmod(0o644)
        report = self.report(ram_gb=40)
        checks = self.checks_by_id(report)

        # On Windows chmod(0o644) does not remove executability (NTFS has no
        # execute bit; os.access(X_OK) is always True for existing files), so
        # the engine.binary check stays "pass" there. The excessive-RAM check
        # (memory.ram) is platform-independent and must still fail. (#141)
        if sys.platform == "win32":
            self.assertEqual(checks["engine.binary"]["status"], "pass")
        else:
            self.assertEqual(checks["engine.binary"]["status"], "fail")
        self.assertEqual(checks["memory.ram"]["status"], "fail")
        self.assertEqual(report["status"], "error")

    def test_requested_missing_gpu_is_a_failure(self):
        report = self.report(gpu_indices=[1])
        check = self.checks_by_id(report)["accelerator.gpu"]

        self.assertEqual(check["status"], "fail")
        self.assertEqual(check["details"], {"requested": [1], "detected": []})
        self.assertEqual(exit_code(report), 1)

    def test_vulkan_engine_is_a_gpu_engine(self):
        """#2081: a VK=1 engine opens the Vulkan loader at run time, so ldd shows no GPU
        runtime and doctor called a working Vulkan build CPU-only. The loader's name in
        the binary says what it is; the plan is a COLI_VULKAN=1 run's."""
        self.engine.write_bytes(b"\x7fELF ... [VK] ... libvulkan.so.1 ... libvulkan.so ...")
        self.engine.chmod(0o755)
        with mock.patch("doctor.vulkan_loader_present", return_value=True):
            self.assertEqual(cuda_linkage(self.engine), {"linked": True, "missing": False, "vulkan": True})
        with mock.patch("doctor.vulkan_loader_present", return_value=False):
            self.assertEqual(cuda_linkage(self.engine), {"linked": False, "missing": True, "vulkan": True})
        device = {"name": "Fixture GPU", "type": "discrete"}
        with mock.patch("setup_hw.detect_vulkan", return_value={"devices": [device]}):
            report = self.report(gpu_indices=None, linkage={"linked": True, "missing": False, "vulkan": True})
        check = self.checks_by_id(report)["accelerator.gpu"]
        self.assertEqual(check["status"], "pass")
        self.assertIn("Vulkan", check["summary"])
        self.assertEqual(report["plan"]["vulkan"], device)
        from resource_plan import format_plan
        self.assertIn("VRAM   Vulkan · Fixture GPU (discrete)", format_plan(report["plan"]))
        report = self.report(gpu_indices=None, linkage={"linked": False, "missing": True, "vulkan": True})
        self.assertEqual(self.checks_by_id(report)["accelerator.gpu"]["status"], "fail")

    def test_sycl_engine_is_a_gpu_engine(self):
        """A SYCL=1 engine (an Intel card) links libsycl: doctor called it CPU-only beside
        the Level Zero checks that ran it on the card, and planned no card."""
        self.engine.write_bytes(b"\x7fELF")
        self.engine.chmod(0o755)
        linked = "\tlibsycl.so.9 => /opt/intel/oneapi/compiler/2026.2/lib/libsycl.so.9 (0x7f)\n"
        for out, want in ((linked, {"linked": True, "missing": False}),
                          ("\tlibsycl.so.9 => not found\n", {"linked": False, "missing": True}),
                          ("\tlibm.so.6 => /lib/libm.so.6 (0x7f)\n", {"linked": False, "missing": False})):
            with mock.patch("doctor.os.name", "posix"), mock.patch("doctor.sys.platform", "linux"), \
                    mock.patch("doctor.subprocess.run", return_value=mock.Mock(stdout=out)):
                self.assertEqual(cuda_linkage(self.engine), want, out)
        card = {"index": 1, "name": "Intel(R) Arc(TM) Pro B60 Graphics", "total_bytes": 24 * GB,
                "free_bytes": 23 * GB, "backend": "sycl"}
        report = self.report(gpu_indices=[1], gpus=[card], linkage={"linked": True, "missing": False})
        check = self.checks_by_id(report)["accelerator.gpu"]
        self.assertEqual((check["status"], check["summary"]), ("pass", "GPU engine and devices are available"))
        self.assertNotIn("CPU-only", json.dumps(report))

    def test_metal_engine_is_a_gpu_engine(self):
        """#2921: a METAL=1 engine links Metal.framework and macOS has no ldd, so doctor
        found no GPU runtime and called a working Metal build "GPU detected but the
        engine is CPU-only". backend_metal.o's messages in the binary say what it is;
        the plan shows the Apple GPU as unified memory, not CUDA's VRAM."""
        self.engine.chmod(0o755)
        qwen36 = {"linked": True, "missing": False, "metal": True, "metal_engine": "qwen36",
                  "metal_default": True, "metal_switch": "COLI_METAL"}
        glm = dict(qwen36, metal_engine="other", metal_default=False)
        kimi = dict(glm, metal_engine="kimi_k3", metal_switch="K3_METAL")
        inkling = dict(glm, metal_engine="inkling", inkling2_cpu_build=True)
        with mock.patch("doctor._runtime_linkage", return_value={"linked": False, "missing": False}):
            for image, want in (
                    (b"\xcf\xfa\xed\xfe ... [metal] pipeline failed\n ... [qwen36-metal] kernel", qwen36),
                    # coli_env.h's table puts the name K3_METAL in every engine
                    (b"\xcf\xfa\xed\xfe ... [metal] shader compile failed: %s\n COLI_METAL K3_METAL", glm),
                    (b"\xcf\xfa\xed\xfe ... [metal] pipeline failed\n ... [K3-METAL] init OK", kimi),
                    (b"\xcf\xfa\xed\xfe ... [metal] pipeline failed\n ... [inkling2] Inkling-2 runs on "
                     b"the CPU in this build\n", inkling),
                    (b"\xcf\xfa\xed\xfe ... [metal] pipeline failed\n ... [inkling2] INK2_MTP\n",
                     dict(inkling, inkling2_cpu_build=False)),
                    # neither marker nor a Vulkan loader: a CPU build, as before
                    (b"\xcf\xfa\xed\xfe ... [OMP] ...", {"linked": False, "missing": False})):
                self.engine.write_bytes(image)
                self.assertEqual(cuda_linkage(self.engine), want, image)
        apple = {"index": 0, "name": "Apple M5", "total_bytes": 0, "free_bytes": None,
                 "unified_memory": True, "backend": "metal"}
        from resource_plan import format_plan

        def gpu_check(linkage, env, **kw):
            with mock.patch.dict(os.environ, env):
                for name in ("COLI_METAL", "K3_METAL", "KV_SLOTS", "NOGPU", "INK2_METAL"):
                    if name not in env:
                        os.environ.pop(name, None)
                report = self.report(**dict(dict(gpu_indices=None, gpus=[apple], linkage=linkage), **kw))
            return self.checks_by_id(report)["accelerator.gpu"], report

        # qwen36's Metal graph is on unless COLI_METAL=0
        check, report = gpu_check(qwen36, {})
        self.assertEqual(check["status"], "pass")
        self.assertEqual(check["summary"], "Metal engine on the Apple GPU (unified memory)")
        self.assertEqual(check["details"], {"devices": [0], "unified": True, "switch": "COLI_METAL"})
        self.assertIn("Metal  0:Apple M5 · unified memory", format_plan(report["plan"]))
        self.assertEqual(report["plan"]["tiers"]["vram"]["budget_bytes"], 0)
        check, report = gpu_check(qwen36, {"COLI_METAL": "0"})
        self.assertEqual(check["status"], "warn")
        self.assertIn("COLI_METAL=0 keeps it on the CPU", check["summary"])
        self.assertEqual(report["plan"]["tiers"]["vram"]["devices"], [])
        # the other engines run Metal only when asked: as the engines read it, atoi()
        for env, on in (({}, False), ({"COLI_METAL": "0"}, False), ({"COLI_METAL": "1"}, True),
                        ({"COLI_METAL": " 2"}, True), ({"COLI_METAL": "yes"}, False)):
            check, report = gpu_check(glm, env)
            self.assertEqual(check["status"], "pass" if on else "warn", env)
            self.assertEqual(bool(report["plan"]["tiers"]["vram"]["devices"]), on, env)
            if not on:
                self.assertIn("COLI_METAL=1 runs it on the Apple GPU", check["summary"])
        check, _ = gpu_check(kimi, {"COLI_METAL": "1"})
        self.assertEqual(check["status"], "warn")
        self.assertIn("K3_METAL=1", check["summary"])
        self.assertEqual(gpu_check(kimi, {"K3_METAL": "1"})[0]["status"], "pass")
        # qwen36's graph and Kimi K3 keep one conversation's state on the GPU: KV_SLOTS > 1 is the CPU
        for linkage, env, kw in ((qwen36, {"KV_SLOTS": "2"}, {}), (qwen36, {}, {"kv_slots": 3}),
                                 (kimi, {"K3_METAL": "1", "KV_SLOTS": "2"}, {})):
            check, report = gpu_check(linkage, env, **kw)
            self.assertEqual(check["status"], "warn", (linkage["metal_engine"], env, kw))
            self.assertIn("KV_SLOTS=", check["summary"])
            self.assertEqual(report["plan"]["tiers"]["vram"]["devices"], [])
        self.assertEqual(gpu_check(glm, {"COLI_METAL": "1", "KV_SLOTS": "2"})[0]["status"], "pass")
        # Inkling reads COLI_METAL's first character, and NOGPU keeps it on the CPU
        for env, on in (({"COLI_METAL": "1"}, True), ({"COLI_METAL": "2"}, False),
                        ({"COLI_METAL": " 1"}, False), ({"COLI_METAL": "1", "NOGPU": "1"}, False)):
            self.assertEqual(gpu_check(inkling, env)[0]["status"], "pass" if on else "warn", env)
        # an Inkling-2 model: never Metal in a build without CUDA or Vulkan, else INK2_METAL=1 too
        config = json.loads((self.model / "config.json").read_text())
        (self.model / "config.json").write_text(json.dumps(dict(config, text_config={"model_type": "inkling2_loop"})))
        check, _ = gpu_check(inkling, {"COLI_METAL": "1", "INK2_METAL": "1"})
        self.assertEqual(check["status"], "warn")
        self.assertIn("Inkling-2 runs on the CPU", check["summary"])
        gpu_build = dict(inkling, inkling2_cpu_build=False)
        check, _ = gpu_check(gpu_build, {"COLI_METAL": "1"})
        self.assertEqual(check["status"], "warn")
        self.assertIn("INK2_METAL=1", check["summary"])
        self.assertEqual(gpu_check(gpu_build, {"COLI_METAL": "1", "INK2_METAL": "1"})[0]["status"], "pass")
        (self.model / "config.json").write_text(json.dumps(config))
        # --gpu none on a Metal build: no GPU, and a CPU plan
        check, report = gpu_check(qwen36, {}, gpu_indices=[])
        self.assertEqual(check["status"], "skip")
        self.assertEqual(report["plan"]["tiers"]["vram"]["devices"], [])
        # a Metal build where no Metal GPU was found says so rather than passing
        check, _ = gpu_check(qwen36, {}, gpus=[])
        self.assertEqual(check["status"], "warn")
        self.assertIn("no Metal GPU", check["summary"])
        # a CPU build on the same Mac keeps its warning
        check, _ = gpu_check({"linked": False, "missing": False}, {})
        self.assertIn("CPU-only", check["summary"])

    def test_vulkan_engine_gpu_index_is_the_vulkan_device(self):
        """#2127: on a Vulkan build --gpu 1 is Vulkan device 1, the one COLI_VK_DEV=1
        opens. doctor checked it against the CUDA inventory and sized the plan from the
        first discrete card (an RTX 3050 beside the RTX 5060 Ti the engine ran on)."""
        small = {"name": "RTX 3050", "type": "discrete"}
        large = {"name": "RTX 5060 Ti", "type": "discrete"}
        vulkan = {"linked": True, "missing": False, "vulkan": True}
        from resource_plan import format_plan
        with mock.patch("setup_hw.detect_vulkan", return_value={"devices": [small, large]}), \
                mock.patch.dict(os.environ, {"COLI_VK_DEV": ""}):
            report = self.report(gpu_indices=[1], linkage=vulkan)
            check = self.checks_by_id(report)["accelerator.gpu"]
            self.assertEqual(check["status"], "pass")
            self.assertEqual(check["details"]["devices"], [1])
            self.assertEqual(report["plan"]["vulkan"], large)
            self.assertIn("VRAM   Vulkan · RTX 5060 Ti (discrete)", format_plan(report["plan"]))
            check = self.checks_by_id(self.report(gpu_indices=[2], linkage=vulkan))["accelerator.gpu"]
            self.assertEqual(check["status"], "fail")
            self.assertEqual(check["details"], {"requested": [2], "detected": [0, 1]})
            # coli refuses the same device twice, and more than two, on a Vulkan build
            for indices in ([1, 1], [0, 1, 0], [0, 1, 2]):
                check = self.checks_by_id(self.report(gpu_indices=indices, linkage=vulkan))["accelerator.gpu"]
                self.assertEqual(check["status"], "fail", indices)
                self.assertIn("two different ones", check["summary"])
            self.assertEqual(self.checks_by_id(self.report(gpu_indices=[1, 0], linkage=vulkan))
                             ["accelerator.gpu"]["status"], "pass")
            # COLI_VK_DEV set by hand, no --gpu: the same device
            with mock.patch.dict(os.environ, {"COLI_VK_DEV": "1"}):
                self.assertEqual(self.report(gpu_indices=None, linkage=vulkan)["plan"]["vulkan"], large)
            self.assertEqual(self.report(gpu_indices=None, linkage=vulkan)["plan"]["vulkan"], small)

    def test_vulkan_plan_respects_explicit_cpu_selection(self):
        device = {'name': 'Fixture GPU', 'type': 'discrete'}
        with mock.patch('setup_hw.detect_vulkan', return_value={'devices': [device]}):
            report = self.report(gpu_indices=[], linkage={
                'linked': True, 'missing': False, 'vulkan': True})
        self.assertEqual(self.checks_by_id(report)['accelerator.gpu']['status'], 'skip')
        self.assertIsNone(report['plan']['vulkan'])

    def test_cpu_binary_does_not_inherit_vulkan_placement_from_environment(self):
        device = {'name': 'Fixture GPU', 'type': 'discrete'}
        with mock.patch.dict(os.environ, {'COLI_VULKAN': '1'}), \
                mock.patch('setup_hw.detect_vulkan', return_value={'devices': [device]}):
            report = self.report(gpu_indices=None, linkage={'linked': False, 'missing': False})
        self.assertIsNone(report['plan']['vulkan'])

    def test_cpu_engine_with_detected_gpu_is_only_a_warning(self):
        gpu = {"index": 0, "name": "fixture", "total_bytes": 12 * GB,
               "free_bytes": 10 * GB}
        report = self.report(gpu_indices=[0], vram_gb=8, gpus=[gpu])
        check = self.checks_by_id(report)["accelerator.gpu"]

        self.assertEqual(check["status"], "warn")
        self.assertEqual(report["plan"]["tiers"]["vram"]["devices"], [])
        self.assertEqual(report["plan"]["tiers"]["vram"]["budget_bytes"], 0)
        self.assertEqual(report["plan"]["warnings"], [])
        self.assertNotIn("COLI_CUDA_PIPE", report["plan"]["tune"])
        self.assertNotIn("GPU", report["plan"]["expected_bottleneck"])
        self.assertEqual(report["status"], "warning")
        self.assertEqual(exit_code(report), 0)

    def test_gpu_engine_with_detected_gpu_keeps_vram_plan(self):
        gpu = {"index": 0, "name": "fixture", "total_bytes": 12 * GB,
               "free_bytes": 10 * GB}
        report = self.report(gpu_indices=None, gpus=[gpu],
                             linkage={"linked": True, "missing": False})

        self.assertGreater(report["plan"]["tiers"]["vram"]["budget_bytes"], 0)
        self.assertEqual(report["plan"]["tiers"]["vram"]["devices"], [
            {**gpu, "reserve_bytes": 2 * GB, "usable_bytes": 8 * GB},
        ])
        self.assertIn("COLI_CUDA_PIPE", report["plan"]["tune"])

    def test_gpu_check_uses_backend_neutral_identifier(self):
        gpu = {"index": 0, "name": "Intel Arc B570", "total_bytes": 10 * GB,
               "free_bytes": 9 * GB}
        report = self.report(gpu_indices=None, gpus=[gpu])
        checks = self.checks_by_id(report)
        self.assertIn("accelerator.gpu", checks)
        self.assertNotIn("accelerator.cuda", checks)

    def test_missing_cuda_runtime_is_a_failure(self):
        gpu = {"index": 0, "name": "fixture", "total_bytes": 12 * GB,
               "free_bytes": 10 * GB}
        report = self.report(gpu_indices=[0], gpus=[gpu],
                             linkage={"linked": False, "missing": True})

        self.assertEqual(
            self.checks_by_id(report)["accelerator.gpu"]["summary"],
            "GPU runtime library is missing",
        )
        self.assertEqual(report["status"], "error")

    # #379: doctor surfaces the cached F_NOCACHE probe read-only (S4) -- it
    # never re-measures storage itself, only reflects what colibri.c already wrote.
    # --- Windows backend-artifact linkage ---------------------------------
    # c/backend_loader.c compiles exactly one backend basename into the host:
    # COLI_BACKEND_DLL is "coli_hip.dll" under COLI_HIP_DLL and "coli_cuda.dll"
    # otherwise. So the binary states which artifact it will LoadLibrary, and
    # doctor can check for that one instead of assuming CUDA. This validates the
    # host/artifact contract only -- it says nothing about the runtime binding
    # or about any GPU actually computing.

    def _win_engine(self, backend_dll, artifacts=()):
        engine = self.root / "colibri.exe"
        engine.write_bytes(b"...[CUDA] mode: routed experts..."
                           + backend_dll.encode() + b"...")
        for artifact in artifacts:
            (self.root / artifact).write_bytes(b"")
        return engine

    def _win_linkage(self, engine):
        # Only sys.platform is faked. Faking os.name as well would make
        # pathlib build a WindowsPath from the POSIX fixture path, which does
        # not resolve on Linux/macOS, so cuda_linkage would bail at its
        # is_file() guard before reaching the backend-marker logic and every
        # assertion below would compare against a false negative.
        with mock.patch.object(sys, "platform", "win32"):
            return cuda_linkage(engine)

    def test_windows_cuda_host_accepts_its_own_backend(self):
        engine = self._win_engine("coli_cuda.dll", ["coli_cuda.dll"])
        self.assertEqual(self._win_linkage(engine),
                         {"linked": True, "missing": False})

    def test_windows_hip_host_accepts_its_own_backend(self):
        engine = self._win_engine("coli_hip.dll", ["coli_hip.dll"])
        self.assertEqual(self._win_linkage(engine),
                         {"linked": True, "missing": False})

    def test_windows_hip_host_is_not_satisfied_by_the_cuda_backend(self):
        engine = self._win_engine("coli_hip.dll", ["coli_cuda.dll"])
        self.assertEqual(self._win_linkage(engine),
                         {"linked": False, "missing": True})

    def test_windows_cuda_host_is_not_satisfied_by_the_hip_backend(self):
        engine = self._win_engine("coli_cuda.dll", ["coli_hip.dll"])
        self.assertEqual(self._win_linkage(engine),
                         {"linked": False, "missing": True})

    def test_windows_missing_backend_artifact_still_fails(self):
        engine = self._win_engine("coli_hip.dll")
        self.assertEqual(self._win_linkage(engine),
                         {"linked": False, "missing": True})

    def test_windows_cpu_only_engine_is_not_a_gpu_build(self):
        engine = self.root / "colibri.exe"
        engine.write_bytes(b"a plain CPU build with no backend loader")
        self.assertEqual(self._win_linkage(engine),
                         {"linked": False, "missing": False})

    def test_windows_kimi_cuda_host_without_glm_banner(self):
        """Kimi K3 CUDA_DLL=1 never prints [CUDA] mode: routed experts.
        The loader still compiles coli_cuda.dll into the host, and that is
        the artifact doctor must require -- the same pair cuda_binary uses."""
        engine = self.root / "kimi_k3.exe"
        engine.write_bytes(b"MZ [K3-CUDA] MXFP4 routed experts coli_cuda.dll")
        (self.root / "coli_cuda.dll").write_bytes(b"")
        self.assertEqual(self._win_linkage(engine),
                         {"linked": True, "missing": False})

    def test_windows_kimi_cuda_host_missing_dll_is_missing(self):
        engine = self.root / "kimi_k3.exe"
        engine.write_bytes(b"MZ [K3-CUDA] MXFP4 routed experts coli_cuda.dll")
        self.assertEqual(self._win_linkage(engine),
                         {"linked": False, "missing": True})

    def test_hip_host_with_its_backend_reports_gpu_available(self):
        # End-to-end: the same host that previously reported a hard error
        # ("GPU runtime library is missing") now passes, with #903's
        # backend-neutral wording preserved.
        engine = self._win_engine("coli_hip.dll", ["coli_hip.dll"])
        report = self.report(gpu_indices=None, engine_path=engine,
                             gpus=[{"index": 0, "name": "AMD Radeon(TM) 8060S Graphics",
                                    "total_bytes": 78 * GB, "free_bytes": None,
                                    "unified_memory": True}],
                             linkage=self._win_linkage(engine))
        check = self.checks_by_id(report)["accelerator.gpu"]
        self.assertEqual(check["status"], "pass")
        self.assertNotIn("CUDA", check["summary"])
        self.assertNotIn("NVIDIA", check["summary"])

    def test_ssd_probe_check_skips_when_not_yet_cached(self):
        checks = self.checks_by_id(self.report())
        self.assertEqual(checks["storage.ssd_probe"]["status"], "skip")

    def test_ssd_probe_check_passes_and_reports_cached_value(self):
        # byte-exact (write_bytes): Windows text mode would CRLF-translate and the
        # strict reader would (correctly) reject the fixture as garbage
        (self.model / ".coli_ssd").write_bytes(f"v2 14.3 {os.stat(self.model).st_dev}\n".encode("ascii"))
        checks = self.checks_by_id(self.report())
        self.assertEqual(checks["storage.ssd_probe"]["status"], "pass")
        self.assertEqual(checks["storage.ssd_probe"]["details"]["gbs"], 14.3)

    def test_ssd_probe_wording_names_why_a_cache_is_pending(self):
        # #386 r2, F10: "no cached probe yet" is a lie when a file exists --
        # each untrusted state names what will actually happen instead.
        cases = (  # byte-exact fixtures: no text-mode CRLF on Windows
            (b"14.3\n", "legacy cache pending engine upgrade"),
            (f"v2 14.3 {os.stat(self.model).st_dev + 1}\n".encode("ascii"), "cache from another volume"),
            (b"not-a-number\n", "unreadable cache"),
        )
        for content, expected in cases:
            (self.model / ".coli_ssd").write_bytes(content)
            check = self.checks_by_id(self.report())["storage.ssd_probe"]
            self.assertEqual(check["status"], "skip", content)
            self.assertIn(expected, check["summary"], content)
            self.assertNotIn("no cached probe yet", check["summary"], content)
        (self.model / ".coli_ssd").unlink()
        check = self.checks_by_id(self.report())["storage.ssd_probe"]
        self.assertIn("no cached probe yet", check["summary"])

    def test_ssd_probe_check_never_emits_json_infinity(self):
        # float("inf") used to sail through the old reader; json.dumps renders
        # it as the bare literal Infinity, which is not JSON -- machine
        # consumers of `coli doctor --json` would then fail to parse the whole
        # report. The strict v2 grammar bans inf/nan outright (#386 fix round).
        (self.model / ".coli_ssd").write_bytes(b"inf\n")
        report = self.report()
        checks = self.checks_by_id(report)
        self.assertEqual(checks["storage.ssd_probe"]["status"], "skip")
        encoded = json.dumps(report, indent=2, allow_nan=False)  # raises on inf/nan
        json.loads(encoded)

    def test_text_format_contains_checks_plan_and_result(self):
        output = format_doctor(self.report())

        self.assertIn("model.path", output)
        self.assertIn("disk   0.0 GB cold experts", output)
        self.assertTrue(output.endswith("result ok"))

    def test_cli_json_is_machine_readable_without_loading_model(self):
        cli = Path(__file__).parents[1] / "coli"
        run = subprocess.run([
            sys.executable, str(cli), "doctor", "--model", str(self.model),
            "--gpu", "none", "--ram", "16", "--ctx", "32", "--json",
        ], text=True, capture_output=True, check=False)

        # The repository engine may be absent; doctor must still return one complete JSON report.
        self.assertIn(run.returncode, (0, 1))
        report = json.loads(run.stdout)
        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(Path(report["model"]), self.model.resolve())
        self.assertIn(report["status"], ("ok", "warning", "error"))
        self.assertNotIn("\033", run.stdout)
        self.assertTrue(run.stdout.lstrip().startswith("{"))
        self.assertTrue(run.stdout.rstrip().endswith("}"))

    def test_deep_check_validates_every_tensor_layout(self):
        report = self.report(deep=True)
        checks = self.checks_by_id(report)

        self.assertEqual(report["mode"], "deep")
        self.assertEqual(checks["model.container"]["status"], "pass")
        self.assertEqual(checks["model.container"]["details"]["shards"], 1)
        self.assertEqual(checks["model.container"]["details"]["tensors"], 8)
        self.assertFalse(checks["model.container"]["details"]["payload_hashing"])
        self.assertEqual(checks["model.shard_sequence"]["status"], "skip")
        self.assertEqual(checks["model.required"]["status"], "pass")
        self.assertEqual(checks["model.index"]["status"], "skip")
        self.assertEqual(checks["storage.mirror"]["status"], "skip")

    def test_tensor_layout_accepts_engine_supported_dtypes(self):
        # I64 (Hash-MoE tid2eid) and F8 dtypes are read by the engine (st.h
        # st_dtype_code) but were absent from the validator's table; --deep must
        # accept them at the byte sizes st_dtype_esz reports (I64/U64 -> 8, F8 -> 1).
        cases = {
            "I64": (8, 4),
            "U64": (8, 4),
            "F8_E4M3": (1, 4),
            "F8_E4M3FN": (1, 4),
            "float8_e4m3fn": (1, 4),
            "F8_E8M0": (1, 4),
            "F8_E8M0FNU": (1, 4),
        }
        for dtype, (size, elements) in cases.items():
            span = size * elements
            meta = {"dtype": dtype, "shape": [elements], "data_offsets": [0, span]}
            self.assertEqual(_tensor_layout(meta, span), (0, span))
            bad = {"dtype": dtype, "shape": [elements], "data_offsets": [0, span - 1]}
            with self.assertRaises(ValueError):
                _tensor_layout(bad, span)

    def test_deep_check_rejects_overlapping_tensor_ranges(self):
        header = {
            "first": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
            "second": {"dtype": "U8", "shape": [4], "data_offsets": [2, 6]},
        }
        raw = json.dumps(header).encode()
        shard = self.model / "model.safetensors"
        shard.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 6)

        checks = self.checks_by_id(self.report(deep=True))

        self.assertEqual(checks["model.container"]["status"], "fail")
        self.assertIn("overlap", checks["model.container"]["summary"])

    def test_deep_check_rejects_duplicate_tensor_names_across_shards(self):
        write_shard(self.model / "second.safetensors", [
            ("model.embed_tokens.weight", 1),
        ])

        checks = self.checks_by_id(self.report(deep=True))

        self.assertEqual(checks["model.container"]["status"], "fail")
        self.assertIn("duplicate tensor", checks["model.container"]["summary"])

    def test_deep_check_rejects_gap_in_converter_shard_sequence(self):
        write_shard(self.model / "out-00000.safetensors", [("zero.weight", 1)])
        write_shard(self.model / "out-00002.safetensors", [("two.weight", 1)])

        checks = self.checks_by_id(self.report(deep=True))

        self.assertEqual(checks["model.container"]["status"], "pass")
        self.assertEqual(checks["model.shard_sequence"]["status"], "fail")
        self.assertEqual(checks["model.shard_sequence"]["details"]["missing_shards"], 1)

    def test_deep_check_rejects_converter_sequence_not_starting_at_zero(self):
        write_shard(self.model / "out-00005.safetensors", [("five.weight", 1)])
        write_shard(self.model / "out-00006.safetensors", [("six.weight", 1)])

        checks = self.checks_by_id(self.report(deep=True))

        self.assertEqual(checks["model.container"]["status"], "pass")
        self.assertEqual(checks["model.shard_sequence"]["status"], "fail")
        self.assertEqual(checks["model.shard_sequence"]["details"]["first_shard"], 5)
        self.assertEqual(checks["model.shard_sequence"]["details"]["missing_shards"], 5)

    def test_deep_check_handles_sparse_large_converter_index(self):
        write_shard(self.model / "out-1000000000000.safetensors", [
            ("sparse.weight", 1),
        ])

        checks = self.checks_by_id(self.report(deep=True))
        sequence = checks["model.shard_sequence"]

        self.assertEqual(sequence["status"], "fail")
        self.assertEqual(sequence["details"]["last_shard"], 1_000_000_000_000)
        self.assertEqual(sequence["details"]["missing_shards"], 1_000_000_000_000)

    def test_deep_check_rejects_mixed_shard_filename_schemes(self):
        write_shard(self.model / "model-00001-of-00001.safetensors", [
            ("hf.weight", 1),
        ])
        write_shard(self.model / "out-00000.safetensors", [("out.weight", 1)])

        checks = self.checks_by_id(self.report(deep=True))

        self.assertEqual(checks["model.container"]["status"], "pass")
        self.assertEqual(checks["model.shard_sequence"]["status"], "fail")
        self.assertIn("mixes", checks["model.shard_sequence"]["summary"])

    def test_deep_check_rejects_missing_core_tensor(self):
        write_shard(self.model / "model.safetensors", [
            ("model.embed_tokens.weight", 1),
        ])

        checks = self.checks_by_id(self.report(deep=True))

        self.assertEqual(checks["model.container"]["status"], "pass")
        self.assertEqual(checks["model.required"]["status"], "fail")
        # Roles, not names (#1365). The shard above holds only an embedding,
        # so what is genuinely absent is a final norm and an output head --
        # true whatever prefix the family puts in front of them.
        self.assertEqual(checks["model.required"]["details"]["missing_roles"], [
            "final norm",
            "output head",
        ])

    def test_deep_check_reports_runtime_equivalent_partial_mirror(self):
        mirror = self.root / "mirror"
        mirror.mkdir()
        primary = self.model / "model.safetensors"
        (mirror / primary.name).write_bytes(primary.read_bytes())

        checks = self.checks_by_id(self.report(deep=True, mirror_dir=mirror))
        mirror_check = checks["storage.mirror"]

        self.assertEqual(mirror_check["status"], "pass")
        self.assertEqual(mirror_check["details"]["accepted_shards"], 1)
        self.assertEqual(mirror_check["details"]["divergent_shards"], 0)
        self.assertTrue(mirror_check["details"]["partial_mirror_allowed"])

    def test_deep_check_warns_when_mirror_header_diverges(self):
        mirror = self.root / "mirror"
        mirror.mkdir()
        write_shard(mirror / "model.safetensors", [("different.weight", 620)])

        checks = self.checks_by_id(self.report(deep=True, mirror_dir=mirror))
        mirror_check = checks["storage.mirror"]

        self.assertEqual(mirror_check["status"], "warn")
        self.assertEqual(mirror_check["details"]["accepted_shards"], 0)
        self.assertEqual(mirror_check["details"]["divergent_shards"], 1)

    def test_deep_check_validates_model_index(self):
        tensors = [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
            "model.layers.0.self_attn.q_a_proj.weight",
            "model.layers.1.mlp.experts.0.gate_proj.weight",
            "model.layers.1.mlp.experts.0.up_proj.weight",
            "model.layers.1.mlp.experts.1.gate_proj.weight",
            "model.layers.1.mlp.experts.1.up_proj.weight",
        ]
        (self.model / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {name: "model.safetensors" for name in tensors},
        }))

        checks = self.checks_by_id(self.report(deep=True))

        self.assertEqual(checks["model.index"]["status"], "pass")
        self.assertEqual(checks["model.index"]["details"]["indexed_tensors"], len(tensors))

    def test_deep_check_reports_non_object_model_index(self):
        (self.model / "model.safetensors.index.json").write_text("[]")

        checks = self.checks_by_id(self.report(deep=True))

        self.assertEqual(checks["model.container"]["status"], "pass")
        self.assertEqual(checks["model.index"]["status"], "fail")
        self.assertIn("not a JSON object", checks["model.index"]["summary"])

    def test_deep_check_bounds_model_index_read(self):
        (self.model / "model.safetensors.index.json").write_text("{}")

        with mock.patch("doctor.MODEL_INDEX_MAX_BYTES", 1):
            checks = self.checks_by_id(self.report(deep=True))

        self.assertEqual(checks["model.container"]["status"], "pass")
        self.assertEqual(checks["model.index"]["status"], "fail")
        self.assertIn("exceeds 1 bytes", checks["model.index"]["summary"])

    def test_cli_deep_json_is_machine_readable(self):
        cli = Path(__file__).parents[1] / "coli"
        run = subprocess.run([
            sys.executable, str(cli), "doctor", "--model", str(self.model),
            "--gpu", "none", "--ram", "16", "--ctx", "32", "--deep", "--json",
        ], text=True, capture_output=True, check=False)

        report = json.loads(run.stdout)
        checks = self.checks_by_id(report)
        self.assertEqual(report["mode"], "deep")
        self.assertIn("model.container", checks)


class CoreTensorRoleTest(unittest.TestCase):
    """#1365: `coli doctor` reported "2 required core tensor(s) are missing"
    for every GLM-5.3-Flash checkpoint, converted locally or downloaded
    pre-converted. Nothing was missing. The check held three literal tensor
    names taken from GLM-5.2, and Flash nests its language model under the
    vision wrapper, so two of the three names did not match a healthy model.

    The reporter tried both sources before asking, which is the cost of a
    check that says a number instead of what it looked for."""

    FLASH = [
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
        "lm_head.weight",
        "model.visual.post_layernorm.weight",
        "model.language_model.layers.0.input_layernorm.weight",
        "model.language_model.layers.0.shared_head.norm.weight",
    ]
    FLAT = [
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
        "model.layers.0.input_layernorm.weight",
    ]

    def test_the_nested_layout_that_started_this_is_complete(self):
        self.assertEqual(missing_core_roles(self.FLASH), [])

    def test_the_flat_layout_is_still_complete(self):
        self.assertEqual(missing_core_roles(self.FLAT), [])

    def test_a_prefix_nobody_has_written_yet_also_works(self):
        """The property that makes this hold for future families is that the
        rule is prefix-agnostic, so assert the property rather than a list of
        the prefixes we happen to know today. Every engine already discovers
        its prefix at load time; qwen38.c probes the nested name and falls
        back to the flat one. Only the doctor assumed a constant."""
        invented = [
            "backbone.text_tower.v2.embed_tokens.weight",
            "backbone.text_tower.v2.norm.weight",
            "backbone.lm_head.weight",
        ]
        self.assertEqual(missing_core_roles(invented), [])

    def test_a_truncated_download_still_fails(self):
        # The check must keep doing its job: this is the same nested model
        # with the embedding shard absent.
        truncated = [n for n in self.FLASH if "embed_tokens" not in n]
        self.assertEqual(missing_core_roles(truncated), ["token embedding"])

    def test_a_block_norm_does_not_stand_in_for_the_final_norm(self):
        only_block_norms = [
            "model.embed_tokens.weight",
            "model.layers.0.shared_head.norm.weight",
            "lm_head.weight",
        ]
        self.assertEqual(missing_core_roles(only_block_norms), ["final norm"])

    def test_a_vision_tower_layernorm_does_not_either(self):
        """`model.visual.post_layernorm.weight` ends in "norm.weight" and sits
        outside the layer stack, so a tail match alone would accept it as the
        language model's final norm and pass a checkpoint that is missing one."""
        vision_only = [
            "model.language_model.embed_tokens.weight",
            "model.visual.post_layernorm.weight",
            "lm_head.weight",
        ]
        self.assertEqual(missing_core_roles(vision_only), ["final norm"])

    def test_deepseek_v4_spells_the_roles_its_own_way(self):
        """#1593: `embed.weight` and `head.weight` are what deepseek_v4.c looks
        up, at four call sites. Both roles were reported missing for a container
        the engine loads and generates from, while model.index, scanning the
        same tensors, came back green."""
        # Flat names throughout, which is the shape of that container. The
        # exact final-norm spelling is not in the issue (the report shows that
        # role already filled), so this asserts the flat form the other two use.
        v4 = ["embed.weight", "norm.weight", "head.weight"]
        self.assertEqual(missing_core_roles(v4), [])

    def test_the_v4_head_companions_do_not_stand_in_for_the_head(self):
        """`hc_head_base`, `hc_head_fn` and `hc_head_scale` sit beside the real
        head in the same container. A checkpoint carrying them and no head is
        missing one."""
        companions = ["embed.weight", "norm.weight",
                      "hc_head_base", "hc_head_fn", "hc_head_scale"]
        self.assertEqual(missing_core_roles(companions), ["output head"])

    def test_a_positional_embedding_does_not_stand_in_for_the_token_embedding(self):
        """The reason the V4 spellings are matched on the component rather than
        the tail: "pos_embed.weight".endswith("embed.weight") is True, and so is
        the vision tower's patch_embed.weight. Accepting either would trade this
        bug for its mirror image, passing a checkpoint that really has no token
        embedding."""
        for stand_in in ("pos_embed.weight", "model.visual.patch_embed.weight"):
            with self.subTest(name=stand_in):
                self.assertEqual(
                    missing_core_roles([stand_in, "model.norm.weight", "lm_head.weight"]),
                    ["token embedding"])

    def test_a_head_inside_the_layer_stack_is_not_the_output_head(self):
        """Same rule the final norm already applies: what is under `.layers.`
        belongs to the block, not to the model."""
        in_stack = ["model.embed_tokens.weight", "model.norm.weight",
                    "model.layers.0.mlp.head.weight"]
        self.assertEqual(missing_core_roles(in_stack), ["output head"])

    def test_tied_embeddings_need_no_output_head(self):
        tied = [
            "model.embed_tokens.weight",
            "model.norm.weight",
        ]
        self.assertEqual(missing_core_roles(tied, {"tie_word_embeddings": True}), [])
        self.assertEqual(missing_core_roles(tied, {"tie_word_embeddings": False}),
                         ["output head"])
        self.assertEqual(missing_core_roles(tied, None), ["output head"])

    def test_the_report_names_the_roles_it_could_not_fill(self):
        """A count sends someone to re-download. A name sends them to the
        right question."""
        model = Path(self.tmp.name) / "nested"
        model.mkdir()
        (model / "config.json").write_text(json.dumps({"model_type": "glm5_next"}))
        write_shard(model / "model.safetensors",
                    [(name, 8) for name in self.FLASH])
        report = deep_container_report(model)
        required = next(c for c in report if c["id"] == "model.required") \
            if isinstance(report, list) else report["required"]
        self.assertEqual(required["status"], "pass", required["summary"])

        write_shard(model / "model.safetensors",
                    [(n, 8) for n in self.FLASH if "embed_tokens" not in n])
        required = deep_container_report(model)["required"]
        self.assertEqual(required["status"], "fail")
        self.assertIn("token embedding", required["summary"])
        self.assertEqual(required["details"]["missing_roles"], ["token embedding"])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)


if __name__ == "__main__":
    unittest.main()
