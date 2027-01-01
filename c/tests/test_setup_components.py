"""setup_components.py: which engine package a machine takes, and a package fetched from an index, checked and
installed (tools/release_components.py packing fake engines)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
import zipfile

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

    def test_windows_package_without_vulkan_takes_cuda(self):
        # nemochonk's package: CUDA through its own library and no Vulkan path, nothing to measure against (#3558)
        nc = dict(WIN_CUDA, package="1-windows-x86_64-cuda-nemochonk", backends=["cuda", "cpu"], engines=["nemochonk"],
                  archive="nc.zip")
        index = dict(INDEX, engines=[nc, dict(WIN_VK, engines=["qwen38", "nemochonk"])])
        pick = sc.choose(index, hw([CARD], VK), Family("nemochonk"), platform="windows-x86_64",
                         cuda_engines=("nemochonk",), engine="nemochonk")
        self.assertEqual((pick["entry"]["archive"], pick["backend"], pick["candidates"]), ("nc.zip", "cuda", []))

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

    def test_no_cuda_machine_takes_the_package_without_cuda(self):
        # 2.5.0's index lists the split CUDA packages first, and they run Vulkan and the CPU too: a laptop with an
        # Iris Xe took Qwen3.6's CUDA package (0.13 GB) where the Vulkan one (0.02 GB) does the same
        split = [dict(CUDA_PKG, package=f"1-linux-x86_64-cuda13-{e}", engines=[e], archive=f"{e}.tar.gz")
                 for e in ("qwen36", "qwen38")]
        index = dict(INDEX, engines=split + [dict(VK_PKG, engines=["qwen36", "qwen38"])])
        igpu = {"name": "Intel Iris Xe", "type": "integrated"}
        old = dict(CARD, driver="550.54")
        for name, machine, backend in (("CPU only", hw(), "cpu"), ("integrated GPU", hw(None, igpu), "vulkan"),
                                       ("discrete Vulkan GPU", hw(None, VK), "vulkan"),
                                       ("NVIDIA driver too old", hw([old], VK), "vulkan")):
            with self.subTest(name):
                pick = sc.choose(index, machine, Family("qwen36"), platform="linux-x86_64",
                                 cuda_engines=("qwen36",), igpu_measured=("qwen36",), engine="qwen36")
                self.assertEqual((pick["backend"], pick["entry"]["flavor"]), (backend, "vulkan"))
        pick = sc.choose(index, hw([CARD], VK), Family("qwen36"), platform="linux-x86_64",
                         cuda_engines=("qwen36",), engine="qwen36")
        self.assertEqual((pick["backend"], pick["entry"]["archive"]), ("cuda", "qwen36.tar.gz"))
        # an engine only the CUDA package carries still runs from it on the CPU
        pick = sc.choose(dict(index, engines=split), hw(), Family("qwen36"), platform="linux-x86_64",
                         cuda_engines=("qwen36",), engine="qwen36")
        self.assertEqual((pick["backend"], pick["entry"]["archive"]), ("cpu", "qwen36.tar.gz"))

    def test_radeon_measures_hip_against_vulkan(self):
        # the ROCm package where the HIP runtime answers, Linux (libamdhip64) and Windows (the driver's
        # amdhip64_7.dll) alike; without it the Vulkan package
        radeon = {"name": "AMD Radeon(TM) 8060S Graphics", "type": "integrated"}
        for platform, vk in (("linux-x86_64", VK_PKG), ("windows-x86_64", WIN_VK)):
            rocm = dict(vk, flavor="rocm", backends=["hip", "vulkan", "cpu"], archive=f"{platform}-rocm")
            index = dict(INDEX, engines=[rocm, vk])
            with self.subTest(platform=platform):
                with unittest.mock.patch.object(sc, "rocm_runtime", return_value=True):
                    pick = sc.choose(index, hw(None, radeon), Family("qwen38"), platform=platform,
                                     cuda_engines=("qwen38",))
                self.assertEqual((pick["entry"]["archive"], pick["backend"], pick["candidates"]),
                                 (f"{platform}-rocm", "cuda", ["cuda", "vulkan"]))
                with unittest.mock.patch.object(sc, "rocm_runtime", return_value=False):
                    pick = sc.choose(index, hw(None, radeon), Family("qwen38"), platform=platform,
                                     cuda_engines=("qwen38",), igpu_measured=("qwen38",))
                self.assertEqual((pick["entry"]["flavor"], pick["backend"]), ("vulkan", "vulkan"))

    def test_windows_hip_runtime_is_the_drivers(self):
        with tempfile.TemporaryDirectory() as root:
            system = os.path.join(root, "System32")
            os.makedirs(system)
            env = {"SystemRoot": root}
            with unittest.mock.patch.dict(os.environ, env, clear=False):
                os.environ.pop("COLI_HIP_RUNTIME_DIR", None)
                self.assertIsNone(sc.windows_hip_runtime_dir())
                open(os.path.join(system, "amdhip64_7.dll"), "wb").close()
                self.assertEqual(sc.windows_hip_runtime_dir(), system)
                named = os.path.join(root, "sdk")
                os.makedirs(named)
                open(os.path.join(named, "amdhip64_7.dll"), "wb").close()
                os.environ["COLI_HIP_RUNTIME_DIR"] = named   # the one the person named comes first
                self.assertEqual(sc.windows_hip_runtime_dir(), named)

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

    def test_a_server_for_the_network_is_measured_on_this_machine(self):
        """A launch for the network sets the setup up on 0.0.0.0, and its key only after: a trial there refused to
        start (no COLI_API_KEY), and no backend was ever measured. The trials listen on loopback; the run keeps the
        launch's host."""
        import setup_flow as sf
        hosts = []
        saved = {k: getattr(sf, k) for k in ("start_server", "server_status", "stop_server", "_measure_answer")}
        sf.start_server = lambda cfg, **_k: hosts.append((cfg["host"], cfg["args"][cfg["args"].index("--host") + 1]))
        sf.server_status = lambda cfg: {"state": "ready", "model_id": "m"}
        sf.stop_server = lambda cfg, out=None: {"stopped": True}
        sf._measure_answer = lambda base, model, prompt, timeout=600: 5.0
        try:
            cfg = {"engine": "/x/qwen36", "model_dir": "/m", "host": "0.0.0.0", "port": 18000, "backend": "cpu",
                   "env": {}, "args": [], "gpu": None}
            out = sf.measure_backends(sf.UI(False, quiet=True), cfg, ["cpu", "vulkan"], sf.family_by_id("qwen36"),
                                      {"gpu": {"vulkan": {"name": "Intel Iris Xe", "type": "integrated"}}, "cpu": {}})
        finally:
            for k, v in saved.items():
                setattr(sf, k, v)
        self.assertEqual(hosts, [("127.0.0.1", "127.0.0.1")] * 2)
        self.assertEqual((out["host"], out["args"][out["args"].index("--host") + 1]), ("0.0.0.0", "0.0.0.0"))


class MeasureAnswer(unittest.TestCase):
    """setup_flow._measure_answer against a local server that streams a token every 20 ms: the rate, and an answer
    cut at its time budget read from the tokens that came"""

    def serve(self, tokens, delay):
        import http.server
        import threading
        import time as _t
        sent = self.sent = []   # when each token left: a macOS runner stretches the sleeps (8 tokens a second, not 50)

        class H(http.server.BaseHTTPRequestHandler):
            # each token its own packet at once: with Nagle a small write waits for the ACK of the one before, which
            # macOS delays (about 100 ms), and the stream came at 8 tokens a second instead of 50
            disable_nagle_algorithm = True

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
                        sent.append(_t.perf_counter())
                        _t.sleep(delay)
                    self.wfile.write(b"data: [DONE]\n\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def sent_rate(self, n):
        """the rate the server wrote its first n tokens at"""
        return (n - 1) / (self.sent[n - 1] - self.sent[0])

    def test_rate(self):
        import setup_flow as sf
        rate = sf._measure_answer(self.serve(20, 0.02), "m", "q", budget=30)
        self.assertAlmostEqual(rate, self.sent_rate(20), delta=0.3 * self.sent_rate(20))
        self.assertLess(rate, 55)

    def test_cut_at_the_budget(self):
        import setup_flow as sf
        import time as _t
        started = _t.perf_counter()
        rate = sf._measure_answer(self.serve(400, 0.02), "m", "q", budget=0.5)
        self.assertLess(_t.perf_counter() - started, 3)
        self.assertLess(len(self.sent), 400)   # cut: the answer left before its end
        self.assertIsNotNone(rate)
        self.assertGreater(rate, 0.5 * self.sent_rate(len(self.sent)))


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
        self.key = os.path.join(root, "test.key")
        with open(self.key, "w") as f:
            f.write("11" * 32)
        subprocess.run([sys.executable, tool, "index", "--version", "9.9.9", "--dir", self.dist, "--sign-key", self.key],
                       check=True, capture_output=True)
        import sig_ed25519
        self.saved = {k: os.environ.get(k) for k in ("COLIBRI_FEED_KEY", "COLIBRI_FEED_UNSIGNED")}
        os.environ["COLIBRI_FEED_KEY"] = sig_ed25519.public_key(bytes.fromhex("11" * 32)).hex()
        os.environ.pop("COLIBRI_FEED_UNSIGNED", None)
        self.home = os.path.join(root, "home")

    def tearDown(self):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def _load(self):
        os.environ["COLIBRI_FEED"] = self.dist
        try:
            return sc.load_index("9.9.9", out=lambda *_: None)
        finally:
            del os.environ["COLIBRI_FEED"]

    def test_signed_index_is_taken(self):
        index, _ = self._load()
        self.assertEqual(index["version"], "9.9.9")
        with open(os.path.join(self.dist, "colibri-terminals.txt")) as f:
            self.assertEqual(f.read(), "")   # no terminal bundle in this feed: the list is empty, not missing

    def test_index_changed_after_signing_is_refused(self):
        path = os.path.join(self.dist, "colibri-components.json")
        with open(path) as f:
            data = json.load(f)
        data["engines"][0]["sha256"] = "0" * 64
        with open(path, "w") as f:
            json.dump(data, f, indent=1)
        with self.assertRaises(sc.ComponentError) as caught:
            self._load()
        self.assertIn("changed after it was signed", str(caught.exception))

    def test_unknown_key_is_refused(self):
        os.environ["COLIBRI_FEED_KEY"] = "22" * 32
        with self.assertRaises(sc.ComponentError) as caught:
            self._load()
        self.assertIn("does not trust", str(caught.exception))

    def test_unsigned_index_only_when_asked(self):
        os.remove(os.path.join(self.dist, "colibri-components.json.sig"))
        with self.assertRaises(sc.ComponentError):
            self._load()
        os.environ["COLIBRI_FEED_UNSIGNED"] = "1"
        index, _ = self._load()
        self.assertEqual(index["version"], "9.9.9")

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
        # the package is linux-x86_64's: current_engine_dir looks for this system's, so the test names that system
        orig = sc.platform_name
        sc.platform_name = lambda *a, **k: "linux-x86_64"
        try:
            self.assertEqual(sc.current_engine_dir(self.home), folder)
        finally:
            sc.platform_name = orig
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
        subprocess.run([sys.executable, tool, "index", "--version", "9.9.9", "--dir", dist, "--sign-key", self.key],
                       check=True, capture_output=True)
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

    def test_windows_split_packages_carry_their_engines_library(self):
        """coli_cuda*.dll beside every engine that loads it, nemochonk_cuda.dll beside nemochonk alone, whose package
        lists no Vulkan (#3558)"""
        sys.path.insert(0, os.path.join(C_DIR, "tools"))
        try:
            import release_components as rc
            import setup_flow
        finally:
            sys.path.pop(0)
        self.assertEqual(set(rc.NO_VULKAN), set(setup_flow.NO_VULKAN_ENGINES))
        self.assertIn("nemochonk", rc.ENGINES)
        bins = os.path.join(self.tmp.name, "winbins")
        os.makedirs(os.path.join(bins, "shaders"))
        for f in ("qwen38.exe", "nemochonk.exe", "coli_cuda.dll", "coli_cuda_dsv4.dll", "nemochonk_cuda.dll",
                  "shaders/qmatmul.spv"):
            with open(os.path.join(bins, f), "wb") as out:
                out.write(b"MZ " + f.encode())
        dist = os.path.join(self.tmp.name, "windist")
        subprocess.run([sys.executable, os.path.join(C_DIR, "tools", "release_components.py"), "engine",
                        "--platform", "windows-x86_64", "--flavor", "cuda", "--backends", "cuda,vulkan,cpu",
                        "--version", "9.9.9", "--bin-dir", bins, "--out", dist, "--split"], check=True, capture_output=True)
        seen = {}
        for e in ("qwen38", "nemochonk"):
            with open(os.path.join(dist, f"colibri-engine-9.9.9-windows-x86_64-cuda-{e}.zip.json"), encoding="utf-8") as f:
                entry = json.load(f)["entry"]
            with zipfile.ZipFile(os.path.join(dist, entry["archive"])) as z:
                seen[e] = (entry["backends"], sorted(os.path.basename(n) for n in z.namelist() if n.endswith(".dll")),
                           any("/shaders/" in n for n in z.namelist()))
        self.assertEqual(seen["qwen38"], (["cuda", "vulkan", "cpu"], ["coli_cuda.dll", "coli_cuda_dsv4.dll"], True))
        self.assertEqual(seen["nemochonk"], (["cuda", "cpu"], ["nemochonk_cuda.dll"], False))

    def test_windows_rocm_package_carries_coli_hip(self):
        """a Windows ROCm package: the engine, coli_hip.dll beside it (HIP_DLL=1), and Vulkan's shaders"""
        bins = os.path.join(self.tmp.name, "hipbins")
        os.makedirs(os.path.join(bins, "shaders"))
        for f in ("qwen38.exe", "coli_hip.dll", "shaders/qmatmul.spv"):
            with open(os.path.join(bins, f), "wb") as out:
                out.write(b"MZ " + f.encode())
        dist = os.path.join(self.tmp.name, "hipdist")
        subprocess.run([sys.executable, os.path.join(C_DIR, "tools", "release_components.py"), "engine",
                        "--platform", "windows-x86_64", "--flavor", "rocm", "--backends", "hip,vulkan,cpu",
                        "--archs", "gfx1151,gfx1201", "--version", "9.9.9", "--bin-dir", bins, "--out", dist, "--split"],
                       check=True, capture_output=True)
        with open(os.path.join(dist, "colibri-engine-9.9.9-windows-x86_64-rocm-qwen38.zip.json"), encoding="utf-8") as f:
            entry = json.load(f)["entry"]
        with zipfile.ZipFile(os.path.join(dist, entry["archive"])) as z:
            names = sorted(os.path.basename(n) for n in z.namelist())
        self.assertEqual((entry["backends"], entry["archs"]), (["hip", "vulkan", "cpu"], ["gfx1151", "gfx1201"]))
        self.assertIn("coli_hip.dll", names)
        self.assertIn("qmatmul.spv", names)

    def test_manifest_lists_every_file(self):
        archive = os.path.join(self.dist, "colibri-engine-9.9.9-linux-x86_64-vulkan.tar.gz")
        with open(archive + ".json", encoding="utf-8") as f:
            side = json.load(f)
        self.assertEqual(side["kind"], "engine")
        self.assertEqual(side["entry"]["sha256"], sc.sha256_file(archive))



class BackendLibraries(unittest.TestCase):
    """The libraries an engine package carries beside its engines (release_components.backend_lib)."""
    def setUp(self):
        sys.path.insert(0, os.path.join(C_DIR, "tools"))
        self.addCleanup(sys.path.remove, os.path.join(C_DIR, "tools"))
        import release_components
        self.lib = release_components.backend_lib

    def test_mac_nemochonk_carries_its_metal_library(self):
        self.assertTrue(self.lib("libnemochonk_metal.dylib", ["qwen38", "nemochonk"], "macos-arm64"))
        self.assertFalse(self.lib("libnemochonk_metal.dylib", ["qwen38"], "macos-arm64"))
        self.assertFalse(self.lib("libomp.dylib", ["nemochonk"], "macos-arm64"))   # (bundle_libomp's)

    def test_windows_libraries_as_before(self):
        self.assertTrue(self.lib("nemochonk_cuda.dll", ["nemochonk"], "windows-x86_64"))
        self.assertFalse(self.lib("nemochonk_cuda.dll", ["qwen38"], "windows-x86_64"))
        self.assertTrue(self.lib("coli_cuda.dll", ["qwen38"], "windows-x86_64"))
        self.assertFalse(self.lib("coli_cuda.dll", ["nemochonk"], "windows-x86_64"))
        self.assertFalse(self.lib("libnemochonk_metal.dylib", ["nemochonk"], "windows-x86_64"))

    def test_linux_carries_none(self):
        self.assertFalse(self.lib("libnemochonk_metal.dylib", ["nemochonk"], "linux-x86_64"))
        self.assertFalse(self.lib("coli_cuda.dll", ["qwen38"], "linux-x86_64"))

if __name__ == "__main__":
    unittest.main()


class IndexChecks(unittest.TestCase):
    """What load_index refuses beyond the signature: an index served at a version's address that is another
    version, and archive or package names with a folder in them."""

    def setUp(self):
        import sig_ed25519
        self.tmp = tempfile.TemporaryDirectory()
        self.seed = bytes.fromhex("33" * 32)
        self.saved = {k: os.environ.get(k) for k in ("COLIBRI_FEED_KEY", "COLIBRI_FEED", "COLIBRI_FEED_UNSIGNED", "COLI_SETUP_HOME")}
        os.environ["COLIBRI_FEED_KEY"] = sig_ed25519.public_key(self.seed).hex()
        os.environ["COLI_SETUP_HOME"] = self.tmp.name
        for k in ("COLIBRI_FEED", "COLIBRI_FEED_UNSIGNED"):
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def served(self, by_url):
        """fetch(): url -> bytes, each index signed with the test key"""
        import base64
        import sig_ed25519
        files = {}
        for url, index in by_url.items():
            raw = json.dumps(index).encode()
            files[url] = raw
            files[url + sc.SIGNATURE_SUFFIX] = (f"ed25519 {sig_ed25519.public_key(self.seed).hex()} "
                                                f"{base64.b64encode(sig_ed25519.sign(self.seed, raw)).decode()}").encode()

        def fetch(url):
            if url not in files:
                raise OSError(f"404 {url}")
            return files[url]
        return fetch

    def index(self, version, archive="colibri-engine-x.tar.gz", package=None):
        entry = {"archive": archive, "platform": "linux-x86_64", "sha256": "0" * 64, "bytes": 1}
        if package:
            entry["package"] = package
        return {"schema_version": 1, "version": version, "engines": [entry], "terminals": []}

    def test_an_older_index_at_a_version_s_address_is_refused(self):
        tag = f"{sc.RELEASE_DOWNLOAD}/download/v2.5.0/{sc.INDEX_NAME}"
        latest = f"{sc.RELEASE_DOWNLOAD}/latest/download/{sc.INDEX_NAME}"
        fetch = self.served({tag: self.index("2.4.0"), latest: self.index("2.4.0")})
        index, _ = sc.load_index("2.5.0", fetch=fetch)       # the tag's is refused; the latest one is what it is
        self.assertEqual(index["version"], "2.4.0")
        with self.assertRaises(sc.ComponentError) as caught:
            sc.load_index("2.5.0", fetch=self.served({tag: self.index("2.4.0")}))
        self.assertIn("not 2.5.0", str(caught.exception))
        index, _ = sc.load_index("v2.5.0", fetch=self.served({tag: self.index("2.5.0")}))
        self.assertEqual(index["version"], "2.5.0")

    def test_names_with_a_folder_are_refused(self):
        latest = f"{sc.RELEASE_DOWNLOAD}/latest/download/{sc.INDEX_NAME}"
        for archive, package in (("../evil.tar.gz", None), ("sub/x.tar.gz", None), ("..\\x.zip", None),
                                 ("ok.tar.gz", "../../outside"), ("ok.tar.gz", "..")):
            with self.assertRaises(sc.ComponentError, msg=(archive, package)) as caught:
                sc.load_index("latest", fetch=self.served({latest: self.index("2.5.0", archive, package)}))
            self.assertIn("plain file name", str(caught.exception))
        index, _ = sc.load_index("latest", fetch=self.served({latest: self.index("2.5.0", "ok.tar.gz", "2.5.0-x")}))
        self.assertEqual(index["engines"][0]["package"], "2.5.0-x")


class ReplayFloor(IndexChecks):
    """A signed index from GitHub older than the newest this computer took is refused, unless asked for by number."""

    def test_an_older_release_served_again_is_refused(self):
        latest = f"{sc.RELEASE_DOWNLOAD}/latest/download/{sc.INDEX_NAME}"
        sc.load_index("latest", fetch=self.served({latest: self.index("2.5.0")}))
        self.assertEqual(sc.update_state()["accepted"], "2.5.0")
        with self.assertRaises(sc.ComponentError) as caught:
            sc.load_index("latest", fetch=self.served({latest: self.index("2.4.0")}))
        self.assertIn("older than 2.5.0", str(caught.exception))
        index, _ = sc.load_index("latest", fetch=self.served({latest: self.index("2.4.0")}), allow_older=True)
        self.assertEqual(index["version"], "2.4.0")
        self.assertEqual(sc.update_state()["accepted"], "2.5.0")   # going back by request does not lower the floor
        sc.load_index("latest", fetch=self.served({latest: self.index("2.6.0")}))
        self.assertEqual(sc.update_state()["accepted"], "2.6.0")

    def test_a_feed_of_your_own_has_no_floor(self):
        sc.save_update_state({"accepted": "9.0.0"})
        folder = os.path.join(self.tmp.name, "feed")
        os.makedirs(folder)
        fetch = self.served({"x": self.index("2.4.0")})
        with open(os.path.join(folder, sc.INDEX_NAME), "wb") as f:
            f.write(fetch("x"))
        with open(os.path.join(folder, sc.INDEX_NAME + sc.SIGNATURE_SUFFIX), "wb") as f:
            f.write(fetch("x" + sc.SIGNATURE_SUFFIX))
        os.environ["COLIBRI_FEED"] = folder
        index, _ = sc.load_index("latest")
        self.assertEqual(index["version"], "2.4.0")
        self.assertEqual(sc.update_state()["accepted"], "9.0.0")
