"""coli speedtest against a stand-in server: the numbers it reports, and that the report and
the issue link carry nothing that names the machine or its owner."""
import importlib.util
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.machinery import SourceFileLoader
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import setup_hw  # noqa: E402
import speedtest  # noqa: E402

HARDWARE = {"os": "Windows 11 (build 26300)", "arch": "amd64", "cpu": "Test CPU 9000",
            "cores": 8, "threads": 16, "features": ["avx2"], "ram_gb": 64, "ram_speed": "DDR5-5600",
            "nvidia": [{"name": "Test GPU", "vram_gb": 8.0, "driver": "600.1", "cc": "8.9"}]}


class Handler(BaseHTTPRequestHandler):
    profile = []

    def log_message(self, *args):
        pass

    def send(self, payload):
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self.send({"status": "ok", "arch": "qwen38", "context_tokens": 32768, "kv_slots": 1,
                       "tiers": {"vram": 700, "ram": 9500, "disk": 0, "vram_gb": 3.0, "ram_gb": 30.0},
                       "knobs": {"COLI_CUDA_CHAIN_ROWS": "512"},
                       "model_info": {"name": "Qwen4-35B-A3B", "format": "gguf", "gb": 36.8},
                       "system": {"gpus": [{"mem_used_gb": 5.5, "temp": 70}]}})
        elif self.path == "/v1/models":
            self.send({"data": [{"id": "qwen-test"}]})
        elif self.path == "/profile":
            self.send({"seq": len(Handler.profile), "turns": Handler.profile[-120:]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = sum(len(m["content"]) for m in body["messages"]) // 4
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def event(payload):
            self.wfile.write(b"data: " + json.dumps(payload).encode() + b"\n\n")
            self.wfile.flush()
        event({"choices": [{"delta": {"role": "assistant"}}]})
        event({"choices": [{"delta": {"reasoning_content": ""}}]})   # a keepalive is no token
        time.sleep(prompt / 200000)                                   # reads 200k tok/s
        for _ in range(body["max_tokens"]):
            event({"choices": [{"delta": {"content": "word "}}]})
            time.sleep(0.001)
        event({"choices": [], "usage": {"prompt_tokens": prompt, "completion_tokens": body["max_tokens"]}})
        self.wfile.write(b"data: [DONE]\n\n")
        Handler.profile.append({"wall_s": 1.0, "expert_disk_s": 0.0, "expert_wait_s": 0.2,
                                "expert_matmul_s": 0.5, "attention_s": 0.1, "lm_head_s": 0.05})


class SpeedtestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def test_public_knobs_keep_only_numbers_and_switches(self):
        env = {"COLI_CUDA_CHAIN_ROWS": "512", "CUDA_EXPERT_GB": "3", "COLI_LOOKUP": "0",
               "Q38_MTP": "on", "OMP_NUM_THREADS": "6", "CUDA_VISIBLE_DEVICES": "0,1",
               "COLI_API_KEY": "123456", "COLI_SETUP_HOME": r"C:\Users\someone\x",
               "COLI_CLUSTER_HOST": "10.0.0.5", "COLI_PEER": "192.168.1.5", "SNAP": "/home/someone/m",
               "USERNAME": "someone", "PATH": "/usr/bin", "NUMBER_OF_PROCESSORS": "20",
               "COLI_MODEL_ID": "7", "COLI_NOTE": "my laptop"}
        self.assertEqual(speedtest.public_knobs(env),
                         {"COLI_CUDA_CHAIN_ROWS": "512", "COLI_LOOKUP": "0", "CUDA_EXPERT_GB": "3",
                          "CUDA_VISIBLE_DEVICES": "0,1", "OMP_NUM_THREADS": "6", "Q38_MTP": "on"})

    def test_model_summary_counts_a_linked_gguf_without_naming_it(self):
        with tempfile.TemporaryDirectory() as root:
            source = os.path.join(root, "secret-name.gguf")
            with open(source, "wb") as handle:
                handle.truncate(2_000_000_000)
            model = os.path.join(root, "model")
            os.mkdir(model)
            with open(os.path.join(model, "config.json"), "w") as handle:
                json.dump({"colibri_gguf": {"mode": "link", "source": source}}, handle)
            self.assertEqual(speedtest.model_summary(model), {"format": "gguf", "gb": 2.0})
            os.remove(os.path.join(model, "config.json"))
            with open(os.path.join(model, "config.json"), "w") as handle:
                json.dump({}, handle)
            with open(os.path.join(model, "model-00001.safetensors"), "wb") as handle:
                handle.truncate(1_500_000_000)
            self.assertEqual(speedtest.model_summary(model), {"format": "safetensors", "gb": 1.5})
            self.assertIsNone(speedtest.model_summary(os.path.join(root, "missing")))

    def test_windows_11_is_named_from_its_build(self):
        self.assertEqual(setup_hw.windows_name("10", 26300), "Windows 11 (build 26300)")
        self.assertEqual(setup_hw.windows_name("10", 19045), "Windows 10 (build 19045)")

    def test_filler_is_the_same_on_every_machine(self):
        self.assertEqual(speedtest.filler(500), speedtest.filler(500))
        self.assertGreater(len(speedtest.filler(3000).split()), 3000)

    def run_test(self, full):
        Handler.profile = []
        with mock.patch.object(speedtest, "hardware", return_value=HARDWARE), \
                mock.patch.object(speedtest, "colibri_version", return_value={"version": "2.3.0", "commit": None}):
            return speedtest.run(self.base, full=full, load_s=19.2, progress=lambda message: None)

    def test_quick_run_reports_the_medians(self):
        report = self.run_test(full=False)
        short, long_ = report["tests"]
        self.assertEqual((short["runs"], short["tokens"]), (3, 128))
        self.assertGreater(short["write_tps"], 50)
        self.assertEqual((long_["runs"], long_["tokens"]), (2, 64))
        self.assertGreater(long_["prompt_tokens"], 3000)
        self.assertGreater(long_["read_tps"], 1000)
        self.assertEqual(report["time_split"], {"experts from disk": 0, "waiting on experts": 20,
                                                "expert matmuls": 50, "attention": 10,
                                                "output layer": 5, "other": 15})
        self.assertEqual(report["peak"]["vram_gb"], 5.5)
        self.assertEqual((report["model"]["id"], report["model"]["arch"]), ("qwen-test", "qwen38"))

    def test_a_server_on_another_machine_is_refused(self):
        # coli chat --attach http://gpu-box:8000, then /benchmark: the report would put this
        # machine's CPU, RAM and GPU next to the other machine's speed
        resolve, gpu_box = socket.getaddrinfo, [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.10", 0))]
        for base in ("http://192.0.2.10:8000", "http://[2001:db8::1]:8000", "http://gpu-box:8000"):
            with mock.patch.object(speedtest.Server, "get", side_effect=AssertionError("asked " + base)), \
                    mock.patch.object(socket, "getaddrinfo",
                                      side_effect=lambda host, *a, **k: gpu_box if host == "gpu-box" else resolve(host, *a, **k)), \
                    self.assertRaisesRegex(speedtest.NotThisMachine, "on this machine"):
                speedtest.run(base, progress=lambda message: None)
        # loopback, and the addresses a serve on one of this machine's interfaces listens on
        for base in ("http://localhost:8000", "http://127.0.0.1:8000", "http://127.0.0.2:8000",
                     "http://[::1]:8000", "http://LOCALHOST:8000/", "http://0.0.0.0:8000"):
            self.assertTrue(speedtest.on_this_machine(base), base)

    def test_chat_mentions_the_cache_unless_the_test_was_refused(self):
        # /benchmark in coli chat says the engine's cache was used when print_speedtest returns True:
        # not after a refusal, which sent nothing, but after a test that stopped partway
        loader = SourceFileLoader("coli_speedtest", str(Path(__file__).resolve().parent.parent / "coli"))
        coli = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
        loader.exec_module(coli)
        for error, used_cache in ((speedtest.NotThisMachine("elsewhere"), False), (OSError("dropped"), True)):
            with mock.patch.object(speedtest, "run", side_effect=error), mock.patch.object(coli, "print", create=True):
                self.assertIs(coli.print_speedtest("http://127.0.0.1:8000", None, False), used_cache)

    def test_full_run_goes_as_deep_as_the_context(self):
        report = self.run_test(full=True)
        depths = [t["prompt_tokens"] for t in report["tests"][1:]]
        self.assertEqual(len(depths), 3)
        self.assertTrue(14000 < depths[1] < 16384 < depths[2] < 32768 - 1024, depths)

    def test_report_and_issue_link_name_nothing_private(self):
        report = self.run_test(full=False)
        text = speedtest.render(report)
        for needle in ("Test CPU 9000", "DDR5-5600", "Test GPU", "COLI_CUDA_CHAIN_ROWS=512",
                       "Model: Qwen4-35B-A3B (qwen-test) on the qwen38 engine · GGUF 36.8 GB", "700 on the GPU", "Loaded in 19 s", "| short prompt | 3 |"):
            self.assertIn(needle, text)
        url = speedtest.issue_url(report)
        self.assertLess(len(url), 8000)
        fields = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        self.assertEqual(fields["template"], ["performance_report.yml"])
        self.assertEqual(fields["commit"], ["v2.3.0 (release)"])
        for field in ("hardware", "software", "command", "results"):
            self.assertTrue(fields[field][0].strip())
        blob = text + url
        for private in (os.environ.get("USERNAME"), os.environ.get("USER"), os.environ.get("COMPUTERNAME"),
                        os.path.expanduser("~"), "127.0.0.1"):
            if private:
                self.assertNotIn(private, blob)


class ChatPageBenchTest(unittest.TestCase):
    """ui/server.py's /bench, which the chat page's /benchmark calls: only the page, and a stream."""
    def test_bench_route(self):
        import http.client
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ui"))
        import server as ui
        up = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=up.serve_forever, daemon=True).start()
        page = ThreadingHTTPServer(("127.0.0.1", 0), ui.Handler)
        saved = (ui.Handler.backend, ui.Handler.port)
        ui.Handler.backend = urllib.parse.urlparse("http://127.0.0.1:%d" % up.server_port)
        ui.Handler.port = page.server_port
        threading.Thread(target=page.serve_forever, daemon=True).start()
        host = "127.0.0.1:%d" % page.server_port
        try:
            def post(headers):
                # a body the handler must read before it answers: left unread, the closed connection is reset and
                # the answer lost (it was 2 bytes, and only macOS lost it now and then)
                conn = http.client.HTTPConnection(host, timeout=60)
                conn.request("POST", "/bench", body=b"{}" + b" " * 262144, headers={"Host": host, **headers})
                r = conn.getresponse()
                return r.status, r.read().decode()
            self.assertEqual(post({"Origin": "http://evil.example"})[0], 403)
            self.assertEqual(post({})[0], 403)
            with mock.patch.object(speedtest, "hardware", return_value=HARDWARE):
                status, body = post({"X-Colibri-UI": "1", "Content-Type": "application/json"})
            self.assertEqual(status, 200)
            events = [json.loads(line[6:]) for line in body.split("\n\n") if line.startswith("data: ")]
            self.assertTrue(any("progress" in e for e in events))
            self.assertIn("**colibri speedtest**", events[-1]["text"])
            self.assertTrue(events[-1]["url"].startswith(speedtest.ISSUE_NEW))
        finally:
            ui.Handler.backend, ui.Handler.port = saved
            page.shutdown()
            up.shutdown()


if __name__ == "__main__":
    unittest.main()
