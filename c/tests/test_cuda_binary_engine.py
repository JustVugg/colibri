"""#1533: cuda_binary() must inspect the engine that will run, not always the
GLM binary. On Windows a CUDA_DLL/HIP_DLL host is recognised by the backend
basename compiled into the loader, plus that file next to the engine. The
GLM/Qwen banner is not required: Kimi K3 CUDA_DLL builds link the same
loader without printing it, and a HIP host loads coli_hip.dll."""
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

CLI = Path(__file__).resolve().parent.parent / "coli"


def load_cli():
    loader = importlib.machinery.SourceFileLoader("coli_cuda_binary_t", str(CLI))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    argv = sys.argv
    sys.argv = ["coli"]
    try:
        loader.exec_module(module)
    finally:
        sys.argv = argv
    return module


class CudaBinaryEngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_cli()

    def test_windows_probe_reads_the_given_engine(self):
        with tempfile.TemporaryDirectory() as d:
            qwen = Path(d) / "qwen36.exe"
            qwen.write_bytes(b"MZ...[CUDA] mode: routed experts (qwen36 VRAM tier)...")
            (Path(d) / "coli_cuda.dll").write_bytes(b"MZ")
            glm = Path(d) / "colibri.exe"
            glm.write_bytes(b"MZ cpu only")
            with mock.patch.object(self.m.sys, "platform", "win32"), \
                 mock.patch.object(self.m, "GLM", str(glm)):
                self.assertTrue(self.m.cuda_binary(str(qwen)))
                self.assertFalse(self.m.cuda_binary())          # the default is still the GLM binary
                self.assertFalse(self.m.cuda_binary(str(glm)))
            (Path(d) / "coli_cuda.dll").unlink()
            with mock.patch.object(self.m.sys, "platform", "win32"):
                self.assertFalse(self.m.cuda_binary(str(qwen)), "no DLL next to the engine")

    def test_windows_kimi_cuda_dll_without_glm_banner(self):
        """Kimi K3 CUDA_DLL=1 links backend_loader.o and prints [K3-CUDA], not
        the GLM routed-experts banner. --gpu used to refuse that install."""
        with tempfile.TemporaryDirectory() as d:
            eng = Path(d) / "kimi_k3.exe"
            eng.write_bytes(b"MZ [K3-CUDA] MXFP4 routed experts coli_cuda.dll")
            (Path(d) / "coli_cuda.dll").write_bytes(b"MZ")
            with mock.patch.object(self.m.sys, "platform", "win32"):
                self.assertTrue(self.m.cuda_binary(str(eng)))
            (Path(d) / "coli_cuda.dll").unlink()
            with mock.patch.object(self.m.sys, "platform", "win32"):
                self.assertFalse(self.m.cuda_binary(str(eng)))

    def test_windows_hip_host_accepts_coli_hip_dll(self):
        """backend_loader.c under HIP_DLL=1 loads coli_hip.dll. Requiring
        coli_cuda.dll refused a working HIP host that doctor already accepted."""
        with tempfile.TemporaryDirectory() as d:
            eng = Path(d) / "colibri.exe"
            eng.write_bytes(b"MZ [CUDA] mode: routed experts coli_hip.dll")
            (Path(d) / "coli_hip.dll").write_bytes(b"MZ")
            with mock.patch.object(self.m.sys, "platform", "win32"):
                self.assertTrue(self.m.cuda_binary(str(eng)))
            (Path(d) / "coli_cuda.dll").write_bytes(b"MZ")
            (Path(d) / "coli_hip.dll").unlink()
            with mock.patch.object(self.m.sys, "platform", "win32"):
                self.assertFalse(self.m.cuda_binary(str(eng)),
                                 "a stray CUDA DLL must not satisfy a HIP host")

    def test_missing_engine_is_false(self):
        self.assertFalse(self.m.cuda_binary("/no/such/engine"))

    def test_kimi_gpu_flag_sets_k3_cuda(self):
        """--gpu writes COLI_CUDA=1. Kimi reads K3_CUDA, so the flag used to
        pass the build check and still leave experts on the CPU."""
        with tempfile.TemporaryDirectory() as d:
            model = Path(d)
            (model / "config.json").write_text(
                json.dumps({"model_type": "kimi_linear"}), encoding="utf-8")
            a = types.SimpleNamespace(
                model=str(model), gpu="0", vram=None, ram=0, ctx=None,
                ngen=None, temp=None, cap=None, auto_tier=False)
            with mock.patch.dict(os.environ, {}, clear=True), \
                 mock.patch.object(self.m, "cuda_binary", return_value=True):
                env = self.m.env_for_engine(a, "kimi")
            self.assertEqual(env["COLI_CUDA"], "1")
            self.assertEqual(env["K3_CUDA"], "1")

    def test_kimi_gpu_none_clears_k3_cuda(self):
        with tempfile.TemporaryDirectory() as d:
            model = Path(d)
            (model / "config.json").write_text(
                json.dumps({"model_type": "kimi_linear"}), encoding="utf-8")
            a = types.SimpleNamespace(
                model=str(model), gpu="none", vram=None, ram=0, ctx=None,
                ngen=None, temp=None, cap=None, auto_tier=False)
            with mock.patch.dict(os.environ, {"K3_CUDA": "1"}, clear=True):
                env = self.m.env_for_engine(a, "kimi")
            self.assertEqual(env["COLI_CUDA"], "0")
            self.assertEqual(env["K3_CUDA"], "0")

    def test_inkling_gpu_flag_names_its_devices(self):
        """Inkling and GLM-5.3 read GPU_DEV, not COLI_GPUS: --gpu 1 left them on device 0. A second
        index is the expert tier's second card (COLI_VK_DEV2), whose experts their chain runs there."""
        with tempfile.TemporaryDirectory() as d:
            for arch, gpu, dev, dev2 in (("inkling", "1", "1", None), ("inkling", "0,1", "0", "1"),
                                         ("inkling", "1,0", "1", "0"), ("glm53", "0,1", "0", "1")):
                a = types.SimpleNamespace(
                    model=d, gpu=gpu, vram=None, ram=0, ctx=None,
                    ngen=None, temp=None, cap=None, auto_tier=False)
                with mock.patch.dict(os.environ, {"GPU_DEV": "3", "COLI_VK_DEV2": "2"}, clear=True), \
                     mock.patch.object(self.m, "cuda_binary", return_value=True):
                    env = self.m.env_for_engine(a, arch)
                self.assertEqual(env["COLI_CUDA"], "1")
                self.assertEqual(env["GPU_DEV"], dev)
                self.assertEqual(env.get("COLI_VK_DEV2"), dev2)
            for gpu in ("0,0", "0,1,2"):
                a = types.SimpleNamespace(
                    model=d, gpu=gpu, vram=None, ram=0, ctx=None,
                    ngen=None, temp=None, cap=None, auto_tier=False)
                with mock.patch.dict(os.environ, {}, clear=True), \
                     mock.patch.object(self.m, "cuda_binary", return_value=True), \
                     self.assertRaises(SystemExit):
                    self.m.env_for_engine(a, "inkling")

    def sycl_args(self, d, **kw):
        model = Path(d)
        (model / "config.json").write_text(json.dumps({"model_type": "kimi_linear"}), encoding="utf-8")
        base = dict(model=str(model), gpu="0,1", vram=None, ram=0, ctx=None, ngen=None, temp=None, cap=None,
                    auto_tier=False)
        base.update(kw)
        return types.SimpleNamespace(**base)

    def test_a_sycl_engine_gets_the_sycl_names(self):
        """On a SYCL build the launcher sets COLI_SYCL=1 (and SYCL_*, COLI_SYCL_*), never COLI_CUDA*; the cards stay
        COLI_GPUS. A CUDA build keeps COLI_CUDA*."""
        with tempfile.TemporaryDirectory() as d:
            a = self.sycl_args(d, vram=12)
            with mock.patch.dict(os.environ, {"COLI_CUDA_CHAIN": "0"}, clear=True), \
                 mock.patch.object(self.m, "cuda_binary", return_value=True), \
                 mock.patch.object(self.m, "sycl_binary", return_value=True):
                env = self.m.env_for_engine(a, "kimi")
            self.assertEqual(env["COLI_SYCL"], "1")
            self.assertEqual(env["SYCL_EXPERT_GB"], "12")
            self.assertNotIn("SYCL_DENSE", env)
            self.assertEqual(env["COLI_SYCL_CHAIN"], "0")
            self.assertEqual(env["COLI_GPUS"], "0,1")
            self.assertEqual([k for k in env if k.startswith(("COLI_CUDA", "CUDA_")) and k != "CUDA_DEVICE_ORDER"], [])
            with mock.patch.dict(os.environ, {"COLI_CUDA_CHAIN": "0"}, clear=True), \
                 mock.patch.object(self.m, "cuda_binary", return_value=True), \
                 mock.patch.object(self.m, "sycl_binary", return_value=False):
                env = self.m.env_for_engine(a, "kimi")
            self.assertEqual(env["COLI_CUDA"], "1")
            self.assertEqual(env["CUDA_EXPERT_GB"], "12")
            self.assertEqual(env["COLI_CUDA_CHAIN"], "0")
            self.assertFalse([k for k in env if k.startswith(("COLI_SYCL", "SYCL_"))])

    def test_a_users_sycl_names_are_read_by_the_launcher(self):
        """COLI_SYCL=0 in the user's environment is the card off, as COLI_CUDA=0 is; COLI_SYCL_* is read as COLI_CUDA_*."""
        with tempfile.TemporaryDirectory() as d:
            a = self.sycl_args(d, gpu=None)
            with mock.patch.dict(os.environ, {"COLI_SYCL": "0", "COLI_SYCL_CHAIN": "0"}, clear=True), \
                 mock.patch.object(self.m, "sycl_binary", return_value=True):
                env = self.m.env_for_engine(a, "kimi")
                self.assertEqual(env["COLI_SYCL"], "0")
                self.assertEqual(env["COLI_SYCL_CHAIN"], "0")
                self.assertEqual(env["K3_CUDA"], "0")
                self.assertNotIn("COLI_CUDA", env)
                self.assertEqual(self.m.cuda_env(os.environ, "COLI_CUDA"), "0")

    def test_the_plans_auto_tune_names_follow_the_build(self):
        import resource_plan
        sycl = {"tiers": {"vram": {"devices": [{"index": 0, "name": "Arc", "total_bytes": 24 << 30,
                                                "free_bytes": 24 << 30, "backend": "sycl"}]}},
                "tune": {"COLI_CUDA_PIPE": {"value": "1", "reason": "single GPU"}}}
        cuda = {"tiers": {"vram": {"devices": [{"index": 0, "name": "RTX", "total_bytes": 24 << 30,
                                                "free_bytes": 24 << 30}]}}, "tune": sycl["tune"]}
        self.assertTrue(resource_plan.plan_is_sycl(sycl))
        self.assertFalse(resource_plan.plan_is_sycl(cuda))
        self.assertEqual(resource_plan.sycl_env_name("COLI_CUDA_PIPE"), "COLI_SYCL_PIPE")
        self.assertEqual(resource_plan.sycl_env_name("COLI_CUDA_PROFILE"), "COLI_SYCL_TIMING")    # COLI_SYCL_PROFILE is the device profile
        self.assertEqual(resource_plan.cuda_env_name("COLI_SYCL_TIMING"), "COLI_CUDA_PROFILE")
        self.assertEqual(resource_plan.cuda_env_name("COLI_SYCL_PROFILE"), "COLI_SYCL_PROFILE")
        self.assertEqual(resource_plan.env_to_sycl({"COLI_CUDA_PROFILE": "1"}), {"COLI_SYCL_TIMING": "1"})
        self.assertEqual(resource_plan.env_from_sycl({"COLI_SYCL_TIMING": "1"}), {"COLI_CUDA_PROFILE": "1"})
        self.assertEqual(resource_plan.sycl_env_name("COLI_GPUS"), "COLI_GPUS")
        self.assertEqual(resource_plan.cuda_env_name("COLI_SYCL_XMX"), "COLI_SYCL_XMX")           # its own row
        self.assertEqual(resource_plan.env_from_sycl({"COLI_SYCL": "1", "COLI_CUDA": "0"}), {"COLI_CUDA": "0"})   # COLI_CUDA wins

    def ldd(self, line):
        out = "\tlinux-vdso.so.1 (0x00007ffd)\n\t" + line + "\n\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6\n"
        real = self.m.subprocess.run
        def run(cmd, *args, **kwargs):   # only ldd is faked: the CPU probes stay real
            if cmd and cmd[0] == "ldd":
                return types.SimpleNamespace(stdout=out, returncode=0)
            return real(cmd, *args, **kwargs)
        return mock.patch.object(self.m.subprocess, "run", side_effect=run)

    def test_a_sycl_build_reads_as_a_gpu_build_once_its_runtime_resolves(self):
        with tempfile.TemporaryDirectory() as d:
            engine = Path(d) / "qwen36"
            engine.write_bytes(b"\x7fELF")
            with mock.patch.object(self.m.sys, "platform", "linux"):
                with self.ldd("libsycl.so.9 => /opt/intel/oneapi/compiler/lib/libsycl.so.9 (0x7f00)"):
                    self.assertTrue(self.m.cuda_binary(str(engine)))
                    self.assertIsNone(self.m.gpu_runtime_unresolved(str(engine)))
                with self.ldd("libsycl.so.9 => not found"):
                    self.assertFalse(self.m.cuda_binary(str(engine)))
                    self.assertEqual(self.m.gpu_runtime_unresolved(str(engine)), "libsycl.so.9")
                with self.ldd("libm.so.6 => /lib/x86_64-linux-gnu/libm.so.6"):
                    self.assertIsNone(self.m.gpu_runtime_unresolved(str(engine)))

    def test_gpu_on_a_sycl_build_without_the_oneapi_environment_says_so(self):
        """Without setvars.sh the loader finds no libsycl: --gpu said the engine had
        no CUDA or Vulkan backend, on an Intel GPU build."""
        with tempfile.TemporaryDirectory() as d:
            engine = Path(d) / "qwen36"
            engine.write_bytes(b"\x7fELF")
            a = types.SimpleNamespace(
                model=d, gpu="2", vram=None, ram=0, ctx=None,
                ngen=None, temp=None, cap=None, auto_tier=False)
            with mock.patch.object(self.m.sys, "platform", "linux"), \
                 mock.patch.dict(os.environ, {}, clear=True), \
                 mock.patch.object(self.m, "engine_for_gpu_check", return_value=str(engine)), \
                 mock.patch.object(self.m, "vulkan_gpu", return_value=False), \
                 self.ldd("libsycl.so.9 => not found"):
                with self.assertRaisesRegex(SystemExit, r"libsycl\.so\.9.*setvars\.sh"):
                    self.m.env_for_engine(a, "qwen36")
                with self.ldd("libcudart.so.12 => not found"), \
                     self.assertRaises(SystemExit) as refused:
                    self.m.env_for_engine(a, "qwen36")
                self.assertIn("libcudart.so.12", str(refused.exception))
                self.assertNotIn("setvars", str(refused.exception))


if __name__ == "__main__":
    unittest.main()
