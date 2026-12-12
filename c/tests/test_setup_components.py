"""setup_components.py: which engine package a machine takes, and a package fetched from an index, checked and
installed (tools/release_components.py packing fake engines)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

C_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, C_DIR)

import setup_components as sc  # noqa: E402


class Family:
    def __init__(self, fid, name="Qwen4"):
        self.id = fid
        self.display_name = name


CUDA_PKG = {"platform": "linux-x86_64", "flavor": "cuda13", "backends": ["cuda", "vulkan", "cpu"],
            "archs": ["sm_80", "sm_86", "sm_89", "sm_90", "sm_120", "sm_121", "compute_120"],
            "min_driver": {"nvidia": "580.65"}, "archive": "colibri-engine-1-linux-x86_64-cuda13.tar.gz"}
VK_PKG = {"platform": "linux-x86_64", "flavor": "vulkan", "backends": ["vulkan", "cpu"], "archs": [], "min_driver": {},
          "archive": "colibri-engine-1-linux-x86_64-vulkan.tar.gz"}
WIN_VK = dict(VK_PKG, platform="windows-x86_64", archive="w.zip")
WIN_CUDA = dict(CUDA_PKG, platform="windows-x86_64", flavor="cuda", archive="wc.zip")
MAC = {"platform": "macos-arm64", "flavor": "metal", "backends": ["metal", "cpu"], "archive": "m.tar.gz"}
INDEX = {"schema_version": 1, "version": "1", "engines": [CUDA_PKG, VK_PKG, WIN_VK, WIN_CUDA, MAC]}


def hw(nvidia=None, vulkan=None):
    return {"gpu": {"nvidia": nvidia or [], "vulkan": vulkan}}


CARD = {"name": "NVIDIA RTX PRO 4500 Blackwell", "compute_cap": "12.0", "driver": "595.112.07"}
VK = {"name": "NVIDIA RTX PRO 4500 Blackwell", "type": "discrete"}


def choose(h, platform, requested="auto", fid="qwen38"):
    return sc.choose(INDEX, h, Family(fid), requested, platform=platform, cuda_engines=("qwen38", "qwen36"),
                     igpu_measured=("qwen36", "qwen38"))


class Choose(unittest.TestCase):
    def test_linux_nvidia_takes_cuda(self):
        pick = choose(hw([CARD], VK), "linux-x86_64")
        self.assertEqual((pick["entry"]["flavor"], pick["backend"]), ("cuda13", "cuda"))

    def test_linux_old_driver_takes_vulkan(self):
        pick = choose(hw([dict(CARD, driver="550.54")], VK), "linux-x86_64")
        self.assertEqual(pick["backend"], "vulkan")
        self.assertIn("580.65", pick["reason"])

    def test_linux_turing_card_has_no_sass_or_ptx_below(self):   # compute_120 PTX does not run on sm_75
        pick = choose(hw([dict(CARD, compute_cap="7.5")], VK), "linux-x86_64")
        self.assertEqual(pick["backend"], "vulkan")

    def test_future_card_runs_the_ptx(self):
        pick = choose(hw([dict(CARD, compute_cap="13.0")], VK), "linux-x86_64")
        self.assertEqual(pick["backend"], "cuda")

    def test_engine_without_cuda_path_takes_vulkan(self):
        pick = choose(hw([CARD], VK), "linux-x86_64", fid="laya")
        self.assertEqual(pick["backend"], "vulkan")

    def test_windows_prefers_vulkan_unless_asked(self):
        pick = choose(hw([CARD], VK), "windows-x86_64")
        self.assertEqual(pick["backend"], "vulkan")
        # the CUDA package runs both: the two are timed before the start
        self.assertEqual((pick["entry"]["flavor"], pick["candidates"]), ("cuda", ["vulkan", "cuda"]))
        pick = choose(hw([CARD], VK), "windows-x86_64", requested="cuda")
        self.assertEqual((pick["entry"]["flavor"], pick["backend"]), ("cuda", "cuda"))

    def test_cpu_only_machine(self):
        pick = choose(hw(), "linux-x86_64")
        self.assertEqual(pick["backend"], "cpu")
        self.assertIn("cpu", pick["entry"]["backends"])

    def test_integrated_gpu_only_for_measured_engines(self):
        igpu = {"name": "Intel Iris Xe", "type": "integrated"}
        pick = choose(hw(None, igpu), "windows-x86_64", fid="qwen36")
        self.assertEqual((pick["backend"], pick["candidates"]), ("vulkan", ["vulkan", "cpu"]))
        pick = choose(hw(None, igpu), "windows-x86_64", fid="laya")
        self.assertEqual((pick["backend"], pick["candidates"]), ("cpu", ["cpu", "vulkan"]))
        self.assertIn("vulkan", pick["entry"]["backends"])   # the package that runs both

    def test_discrete_gpu_is_not_measured(self):
        self.assertEqual(choose(hw([CARD], VK), "linux-x86_64")["candidates"], [])

    def test_mac(self):
        self.assertEqual(choose(hw(), "macos-arm64")["entry"]["flavor"], "metal")

    def test_no_package_for_the_system(self):
        self.assertIsNone(choose(hw(), "linux-riscv64")["entry"])

    def test_split_packages_pick_the_models_engine(self):
        split = [dict(CUDA_PKG, package=f"1-linux-x86_64-cuda13-{e}", engines=[e], archive=f"{e}.tar.gz")
                 for e in ("qwen36", "qwen38")]
        index = dict(INDEX, engines=split + [dict(VK_PKG, engines=["qwen36", "qwen38"])])
        pick = sc.choose(index, hw([CARD], VK), Family("qwen38"), platform="linux-x86_64",
                         cuda_engines=("qwen38",), engine="qwen38")
        self.assertEqual((pick["backend"], pick["entry"]["archive"]), ("cuda", "qwen38.tar.gz"))
        pick = sc.choose(index, hw([CARD], VK), Family("qwen38"), platform="linux-x86_64",
                         cuda_engines=("qwen38",), engine="glm53")   # no package carries it
        self.assertIsNone(pick["entry"])

    def test_cuda_asked_where_none_runs(self):
        with self.assertRaises(sc.ComponentError):
            choose(hw([dict(CARD, driver="500.1")], VK), "linux-x86_64", requested="cuda")


class Measure(unittest.TestCase):
    """setup_flow.measure_backends with the server faked: the faster candidate is kept, one that does not start is
    passed over, and the CPU's run keeps a CUDA engine off the card."""

    def run_measure(self, speeds, start_fails=()):
        import setup_flow as sf
        started = []
        saved = {k: getattr(sf, k) for k in ("start_server", "server_status", "stop_server", "_measure_answer")}

        def start(cfg, **_k):
            started.append((cfg["backend"], dict(cfg["env"])))

        def status(cfg):
            ok = cfg["backend"] not in start_fails
            return {"state": "ready" if ok else "stopped", "model_id": "m"}

        sf.start_server, sf.server_status = start, status
        sf.stop_server = lambda cfg, out=None: {"stopped": True}
        sf._measure_answer = lambda base, model, prompt, timeout=600: speeds[started[-1][0]]
        try:
            ui = sf.UI(False, quiet=True)
            family = sf.family_by_id("qwen36")
            cfg = {"engine": "/x/qwen36", "model_dir": "/m", "host": "127.0.0.1", "port": 18000, "backend": "cpu",
                   "env": {}, "args": [], "gpu": None}
            hwinfo = {"gpu": {"vulkan": {"name": "Intel Iris Xe", "type": "integrated"}}, "cpu": {}}
            return sf.measure_backends(ui, cfg, ["cpu", "vulkan"], family, hwinfo), started
        finally:
            for k, v in saved.items():
                setattr(sf, k, v)

    def test_faster_kept(self):
        cfg, started = self.run_measure({"cpu": 9.5, "vulkan": 6.1})
        self.assertEqual((cfg["backend"], cfg["measured"]), ("cpu", {"cpu": 9.5, "vulkan": 6.1}))
        self.assertEqual(cfg["env"].get("COLI_CUDA"), "0")
        self.assertNotIn("COLI_VULKAN", cfg["env"])
        self.assertEqual([b for b, _ in started], ["cpu", "vulkan"])
        self.assertEqual(started[1][1].get("COLI_VULKAN"), "1")

    def test_gpu_kept_when_faster(self):
        cfg, _ = self.run_measure({"cpu": 6.0, "vulkan": 9.9})
        self.assertEqual((cfg["backend"], cfg["env"].get("COLI_VULKAN"), cfg["gpu"]), ("vulkan", "1", "Intel Iris Xe"))

    def test_one_that_does_not_start_is_passed_over(self):
        cfg, _ = self.run_measure({"cpu": 6.0, "vulkan": 9.9}, start_fails=("vulkan",))
        self.assertEqual((cfg["backend"], cfg["measured"]), ("cpu", {"cpu": 6.0, "vulkan": None}))


class MeasureAnswer(unittest.TestCase):
    """setup_flow._measure_answer against a local server that streams a token every 20 ms: the rate, and an answer
    cut at its time budget read from the tokens that came"""

    def serve(self, tokens, delay):
        import http.server
        import threading
        import time as _t

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    for i in range(tokens):
                        chunk = {"choices": [{"delta": {"content": f"t{i} "}}]}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                        self.wfile.flush()
                        _t.sleep(delay)
                    self.wfile.write(b"data: [DONE]\n\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def test_rate(self):
        import setup_flow as sf
        rate = sf._measure_answer(self.serve(20, 0.02), "m", "q", budget=30)
        self.assertGreater(rate, 25)
        self.assertLess(rate, 55)

    def test_cut_at_the_budget(self):
        import setup_flow as sf
        import time as _t
        started = _t.perf_counter()
        rate = sf._measure_answer(self.serve(400, 0.02), "m", "q", budget=0.5)
        self.assertLess(_t.perf_counter() - started, 3)
        self.assertGreater(rate, 25)


class Install(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = self.tmp.name
        self.bins = os.path.join(root, "bins")
        os.makedirs(os.path.join(self.bins, "shaders"))
        for name in ("qwen38", "qwen36"):
            with open(os.path.join(self.bins, name), "wb") as f:
                f.write(b"\x7fELF fake engine " + name.encode())
        with open(os.path.join(self.bins, "shaders", "qmatmul.spv"), "wb") as f:
            f.write(b"spv")
        self.dist = os.path.join(root, "dist")
        tool = os.path.join(C_DIR, "tools", "release_components.py")
        subprocess.run([sys.executable, tool, "engine", "--platform", "linux-x86_64", "--flavor", "vulkan",
                        "--backends", "vulkan,cpu", "--version", "9.9.9", "--bin-dir", self.bins, "--out", self.dist],
                       check=True, capture_output=True)
        subprocess.run([sys.executable, tool, "index", "--version", "9.9.9", "--dir", self.dist], check=True, capture_output=True)
        self.home = os.path.join(root, "home")

    def tearDown(self):
        self.tmp.cleanup()

    def test_index_install_and_verify(self):
        os.environ["COLIBRI_FEED"] = self.dist
        try:
            index, base = sc.load_index("9.9.9")
        finally:
            del os.environ["COLIBRI_FEED"]
        self.assertEqual(index["version"], "9.9.9")
        entry = index["engines"][0]
        self.assertEqual(sorted(entry["engines"]), ["qwen36", "qwen38"])
        folder = sc.install(entry, base, self.home, "9.9.9", out=lambda *_: None)
        self.assertTrue(os.path.isfile(os.path.join(folder, "qwen38")))
        self.assertTrue(os.path.isfile(os.path.join(folder, "shaders", "qmatmul.spv")))
        self.assertEqual(sc.current_engine_dir(self.home), folder)
        # a damaged file is found, and the next install fetches the package again
        with open(os.path.join(folder, "qwen38"), "ab") as f:
            f.write(b"x")
        with self.assertRaises(sc.ComponentError):
            sc.verify_package(folder)
        again = sc.install(entry, base, self.home, "9.9.9", out=lambda *_: None)
        sc.verify_package(again)

    def test_archive_not_the_index_is_refused(self):
        os.environ["COLIBRI_FEED"] = self.dist
        try:
            index, base = sc.load_index("9.9.9")
        finally:
            del os.environ["COLIBRI_FEED"]
        entry = dict(index["engines"][0], sha256="0" * 64)
        with self.assertRaises(sc.ComponentError):
            sc.install(entry, base, self.home, "9.9.9", out=lambda *_: None)

    def test_split_install_and_find(self):
        tool = os.path.join(C_DIR, "tools", "release_components.py")
        dist = os.path.join(self.tmp.name, "split")
        subprocess.run([sys.executable, tool, "engine", "--platform", "linux-x86_64", "--flavor", "cuda13",
                        "--backends", "cuda,vulkan,cpu", "--version", "9.9.9", "--bin-dir", self.bins, "--out", dist,
                        "--split"], check=True, capture_output=True)
        subprocess.run([sys.executable, tool, "index", "--version", "9.9.9", "--dir", dist], check=True, capture_output=True)
        os.environ["COLIBRI_FEED"] = dist
        try:
            index, base = sc.load_index("9.9.9")
        finally:
            del os.environ["COLIBRI_FEED"]
        self.assertEqual(sorted(e["package"] for e in index["engines"]),
                         ["9.9.9-linux-x86_64-cuda13-qwen36", "9.9.9-linux-x86_64-cuda13-qwen38"])
        for entry in index["engines"]:
            sc.install(entry, base, self.home, "9.9.9", out=lambda *_: None)
        orig = sc.platform_name
        sc.platform_name = lambda *a, **k: "linux-x86_64"
        try:
            found = sc.find_engine("qwen36", self.home, exe="")
        finally:
            sc.platform_name = orig
        self.assertEqual(found, os.path.join(sc.components_root(self.home), "9.9.9-linux-x86_64-cuda13-qwen36", "qwen36"))

    def test_manifest_lists_every_file(self):
        archive = os.path.join(self.dist, "colibri-engine-9.9.9-linux-x86_64-vulkan.tar.gz")
        with open(archive + ".json", encoding="utf-8") as f:
            side = json.load(f)
        self.assertEqual(side["kind"], "engine")
        self.assertEqual(side["entry"]["sha256"], sc.sha256_file(archive))


if __name__ == "__main__":
    unittest.main()
