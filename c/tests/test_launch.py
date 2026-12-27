"""colibri launch and its neighbours: the Ed25519 check, the models and their versions (launch_models.py), the
launch's own settings, presets and words (launch.py), the apps' settings (connect.py). No network: the Hub's
answers are written into the cache the modules read."""
import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

C_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, C_DIR)
sys.path.insert(0, os.path.join(C_DIR, "tools"))

import connect  # noqa: E402
import launch  # noqa: E402
import launch_models as lm  # noqa: E402
import sig_ed25519 as ed  # noqa: E402


class Ed25519(unittest.TestCase):
    # RFC 8032, section 7.1, tests 1 to 3
    VECTORS = [
        ("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
         "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "",
         "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"),
        ("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
         "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", "72",
         "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"),
        ("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
         "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025", "af82",
         "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"),
    ]

    def test_rfc8032(self):
        for sk, pk, msg, sig in self.VECTORS:
            sk, pk, msg, sig = map(bytes.fromhex, (sk, pk, msg, sig))
            self.assertEqual(ed.public_key(sk), pk)
            self.assertEqual(ed.sign(sk, msg), sig)
            self.assertTrue(ed.verify(pk, msg, sig))

    def test_tampering_fails(self):
        sk, pk, msg, sig = map(bytes.fromhex, self.VECTORS[2])
        self.assertFalse(ed.verify(pk, msg + b"!", sig))
        bad = bytearray(sig)
        bad[40] ^= 1
        self.assertFalse(ed.verify(pk, msg, bytes(bad)))
        self.assertFalse(ed.verify(pk, msg, sig[:63]))
        self.assertFalse(ed.verify(b"\xff" * 32, msg, sig))


def gguf_header(arch, extra_first=True):
    """A GGUF's first bytes: a string, an array of strings and a number before general.architecture."""
    def s(text):
        b = text.encode()
        return struct.pack("<Q", len(b)) + b
    kv = []
    if extra_first:
        kv.append(s("general.name") + struct.pack("<I", 8) + s("a model"))
        kv.append(s("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + s("a") + s("bc"))
        kv.append(s("general.file_type") + struct.pack("<II", 4, 15))
    kv.append(s("general.architecture") + struct.pack("<I", 8) + s(arch))
    return b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(kv)


class Models(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = os.environ.get("COLI_SETUP_HOME")
        os.environ["COLI_SETUP_HOME"] = self.tmp.name

    def tearDown(self):
        if self.saved is None:
            os.environ.pop("COLI_SETUP_HOME", None)
        else:
            os.environ["COLI_SETUP_HOME"] = self.saved
        self.tmp.cleanup()

    def put_tree(self, repo, files):
        """The Hub's answer for `repo`'s files, as the cache keeps it."""
        path = lm._cache_path("tree-" + repo)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"at": time.time(), "data": [[p, n] for p, n in files]}, f)

    def test_every_importer_architecture_has_an_engine(self):
        import gguf_import
        self.assertEqual(set(lm.ARCH_FAMILY), set(gguf_import.ARCHES))
        self.assertEqual(lm.VISION_ARCHES, set(gguf_import.MMPROJ_PROJECTORS))
        import family_registry
        known = {d.id for d in family_registry.all_families()}
        self.assertLessEqual(set(lm.ARCH_FAMILY.values()), known)
        self.assertLessEqual({s.family for s in lm.SOURCES}, known)

    def test_source_keys_and_also_entries_exist(self):
        import setup_catalog
        keys = [s.key for s in lm.SOURCES]
        self.assertEqual(len(keys), len(set(keys)))
        for s in lm.SOURCES:
            for cid, _ in s.also:
                setup_catalog.by_id(cid)

    def test_read_architecture(self):
        self.assertEqual(lm._read_arch(gguf_header("qwen35moe")), "qwen35moe")
        self.assertEqual(lm._read_arch(gguf_header("glm-dsa", extra_first=False)), "glm-dsa")
        self.assertIsNone(lm._read_arch(gguf_header("olmoe")[:40]))   # ends before the key
        with self.assertRaises(lm.HubError):
            lm._read_arch(b"NOPE" + b"\0" * 40)

    def test_versions_group_folders_parts_and_extras(self):
        src = lm.Source("t", "qwen38", "Test", "org/Test-GGUF", "", "UD-Q4_K_XL", vision=True)
        self.put_tree(src.repo, [
            ("UD-Q4_K_XL/Test-UD-Q4_K_XL-00001-of-00002.gguf", 10 * 10**9),
            ("UD-Q4_K_XL/Test-UD-Q4_K_XL-00002-of-00002.gguf", 5 * 10**9),
            ("Test-Q8_0-00001-of-00002.gguf", 20 * 10**9), ("Test-Q8_0-00002-of-00002.gguf", 10 * 10**9),
            ("Test-IQ2_XXS.gguf", 6 * 10**9),
            ("mmproj-BF16.gguf", 10**9), ("mmproj-F16.gguf", 10**9), ("MTP/mtp-Test-Q4_0.gguf", 10**8),
            ("MTP/dflash-Test-Q4_K_M.gguf", 2 * 10**9), ("imatrix_unsloth.gguf", 10**8), ("README.md", 100)])
        vs = lm.versions(src)
        self.assertEqual([v["label"] for v in vs], ["IQ2_XXS", "UD-Q4_K_XL", "Q8_0"])
        q4 = vs[1]
        self.assertEqual(q4["include"], ["UD-Q4_K_XL/*"])
        self.assertEqual(q4["bytes"], 15 * 10**9)
        self.assertEqual(vs[2]["include"], ["Test-Q8_0-*-of-00002.gguf"])
        self.assertEqual(q4["extras"]["vision"], ["mmproj-F16.gguf"])     # F16 first
        self.assertEqual(q4["extras"]["mtp"], ["MTP/mtp-Test-Q4_0.gguf"])  # not the dflash drafter
        self.assertEqual(lm.default_version(src, vs)["label"], "UD-Q4_K_XL")
        e = lm.entry_for(src, q4, vision=False, save=False)
        self.assertEqual(e.include, ("UD-Q4_K_XL/*", "MTP/mtp-Test-Q4_0.gguf"))
        self.assertEqual(e.post_install, (("gguf_link", "gguf.json"),))
        self.assertAlmostEqual(e.disk_gb, 15.1, places=1)
        with_vision = lm.entry_for(src, q4, vision=True, save=False)
        self.assertIn("mmproj-F16.gguf", with_vision.include)

    def test_a_chosen_version_joins_the_catalog(self):
        import setup_catalog
        src = lm.Source("t2", "olmoe", "Tiny", "org/Tiny-GGUF", "", "Q4_K_M")
        self.put_tree(src.repo, [("Tiny-Q4_K_M.gguf", 4 * 10**9)])
        e = lm.entry_for(src, lm.versions(src)[0])
        found = setup_catalog.by_id(e.id)
        self.assertEqual(found.include, ("Tiny-Q4_K_M.gguf",))
        self.assertEqual(found.post_install, (("gguf_link", "gguf.json"),))

    def test_catalog_version_is_the_catalog_entry(self):
        src = next(s for s in lm.SOURCES if s.key == "qwen4-gguf")
        v = {"label": "UD-Q4_K_XL", "include": ["UD-Q4_K_XL/*"], "bytes": 1, "files": 1,
             "extras": {"vision": [], "mtp": []}, "extra_bytes": {"vision": 0, "mtp": 0}}
        self.assertEqual(lm.entry_for(src, v, save=False).id, "qwen4-35b")

    def test_search_scores(self):
        item = {"name": "GLM-5.3-Flash", "search": "glm-5.3-flash glm53 unsloth/glm-5.3-flash-gguf z.ai gguf"}
        self.assertEqual(lm.score(item, "glm"), 3)
        self.assertEqual(lm.score(item, "flash"), 3)
        self.assertEqual(lm.score(item, "unsloth"), 1)
        self.assertEqual(lm.score(item, "glm qwen"), 0)


class LaunchWords(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = os.environ.get("COLI_SETUP_HOME")
        os.environ["COLI_SETUP_HOME"] = self.tmp.name

    def tearDown(self):
        if self.saved is None:
            os.environ.pop("COLI_SETUP_HOME", None)
        else:
            os.environ["COLI_SETUP_HOME"] = self.saved
        self.tmp.cleanup()

    def test_sizes(self):
        self.assertEqual(launch.parse_size("32k"), 32768)
        self.assertEqual(launch.parse_size("1M"), 1 << 20)
        self.assertEqual(launch.parse_size("auto"), 0)
        self.assertEqual(launch.parse_size("200000"), 200000)
        with self.assertRaises(launch.LaunchError):
            launch.parse_size("lots")
        self.assertEqual(launch.ctx_label(131072), "128K")
        self.assertEqual(launch.ctx_label(0), "automatic")

    def test_presets(self):
        launch.save_preset("Work Box", {"model": "olmoe", "context": 32768, "api_key": "k", "save_preset": "x", "_own": 1})
        p = launch.load_preset("work box")
        self.assertEqual(p["choice"], {"model": "olmoe", "context": 32768, "api_key": "k"})
        launch.delete_preset("WORK BOX")
        with self.assertRaises(launch.LaunchError):
            launch.load_preset("work box")

    def test_tuning_is_asked_once_and_not_kept(self):
        # the Tuning screen comes before Save, No first; a preset does not tune at every start
        self.assertEqual(launch.flow_for({"model": "olmoe"})[-2:], ["tune", "save"])
        launch.save_preset("t", {"model": "olmoe", "tune": True})
        self.assertNotIn("tune", launch.load_preset("t")["choice"])
        self.assertIn("tune", [k for k, _ in launch.STAGES])
        cuda = launch.tune_args({"model_dir": "/m", "backend": "cuda", "ctx": 32768})
        self.assertEqual(cuda, ["tune", "--model", "/m", "--gpu", "auto", "--ctx", "32768"])
        self.assertEqual(launch.tune_args({"model_dir": "/m", "backend": "vulkan", "ctx": 0}), ["tune", "--model", "/m"])

    def test_tune_here_reads_the_verdict(self):
        fake = os.path.join(self.tmp.name, "coli")
        with open(fake, "w") as f:
            f.write("import sys\nprint('  · omp-4: 10.0 tok/s')\n"
                    "print('\\x1b[32m✓ accepted\\x1b[0m omp-4: 9.00 → 10.00 tok/s (+11.1%)')\n"
                    "print('  profile: /p.json')\nsys.exit(int(sys.argv[-1] == 'fail'))\n")
        seen = []
        cfg = {"launcher": fake, "model_dir": "/m", "backend": "cpu", "env": {"COLI_X": "1"}}
        ok, words = launch.tune_here(cfg, seen.append)
        self.assertTrue(ok)
        self.assertEqual(words, "tuned for this computer: accepted omp-4: 9.00 → 10.00 tok/s (+11.1%)")
        self.assertIn("  · omp-4: 10.0 tok/s".strip(), seen)
        with mock.patch.object(launch, "tune_args", return_value=["tune", "fail"]):
            ok, words = launch.tune_here(cfg)
        self.assertFalse(ok)
        self.assertEqual(words, "profile: /p.json")

    def test_presets_whose_names_slug_alike_stay_apart(self):
        names = ["\u6a21\u578b", "\u6d4b\u8bd5", "Mod\u00e8le", "Mod-le", "Work Box", "work-box"]
        for i, n in enumerate(names):
            launch.save_preset(n, {"model": "m%d" % i})
        self.assertEqual(sorted(p["name"] for p in launch.list_presets()), sorted(names))
        for i, n in enumerate(names):
            self.assertEqual(launch.load_preset(n)["choice"]["model"], "m%d" % i)
        launch.delete_preset("\u6a21\u578b")
        self.assertEqual(sorted(p["name"] for p in launch.list_presets()), sorted(names[1:]))
        launch.touch_preset("Work Box")
        self.assertEqual(len(launch.list_presets()), len(names) - 1)

    def test_a_preset_file_saved_by_an_older_version_is_still_found(self):
        os.makedirs(launch.presets_dir())
        with open(os.path.join(launch.presets_dir(), "Work-Box.json"), "w", encoding="utf-8") as f:
            json.dump({"name": "Work Box", "choice": {"model": "olmoe"}}, f)
        launch.save_preset("Work Box", {"model": "qwen4"})
        self.assertEqual(os.listdir(launch.presets_dir()), ["Work-Box.json"])
        launch.delete_preset("Work Box")
        self.assertEqual(os.listdir(launch.presets_dir()), [])

    def test_a_tunnel_always_takes_a_key(self):
        with self.assertRaises(launch.LaunchError) as caught:
            launch.launch({"access": "cloudflare", "api_key": None, "model": "olmoe"}, tui=False, out=lambda *_: None)
        self.assertIn("always takes an API key", str(caught.exception))

    def test_keyless_beyond_this_computer_is_said(self):
        cfg = {"port": 8000}
        lines = launch.access_lines(cfg, {"access": "lan", "api_key": None}, tunnel=False)
        self.assertTrue(any("no API key" in l for l in lines))
        lines = launch.access_lines(cfg, {"access": "lan", "api_key": "colibri-abc"}, tunnel=False)
        self.assertFalse(any("no API key" in l for l in lines))
        self.assertFalse(any("no API key" in l for l in launch.access_lines(cfg, {"access": "local"}, tunnel=False)))

    def test_positional_words(self):
        launch.save_preset("work", {"model": "olmoe"})
        gguf = os.path.join(self.tmp.name, "m.gguf")
        open(gguf, "w").close()
        for word, field, value in (("work", "preset", "work"), (gguf, "model_path", gguf), ("qwen4", "model", "qwen4")):
            a = argparse.Namespace(model_pos=word, version_pos="Q8_0", version=None, preset=None, model_path=None, model=None)
            launch.positional(a)
            self.assertEqual(getattr(a, field), value)
            self.assertEqual(a.version, "Q8_0")

    def test_choice_into_the_run_configuration(self):
        cfg = {"env": {"COLI_VULKAN": "1", "OLD": "x"}, "args": ["web", "--port", "8000", "--kv-slots", "2"]}
        out = launch.apply_choice(cfg, {"api_key": "secret", "parallel": 4, "settings": ["COLI_KV_FP8=1", "OLD=off"],
                                        "_key_set": True}, "0.0.0.0")
        self.assertEqual(out["env"]["COLI_API_KEY"], "secret")
        self.assertEqual(out["args"].count("--kv-slots"), 1)
        self.assertEqual(out["args"][-2:], ["--kv-slots", "4"])
        self.assertEqual(out["env"]["COLI_KV_FP8"], "1")
        self.assertNotIn("OLD", out["env"])
        self.assertIn(launch.lan_address(), out["env"]["COLI_ALLOWED_HOSTS"].split(","))
        self.assertNotIn("_key_set", out["launch"])
        open_ = launch.apply_choice(cfg, {"api_key": None, "parallel": 1}, "0.0.0.0")
        self.assertEqual(open_["env"]["COLI_ALLOW_INSECURE_BIND"], "1")
        local = launch.apply_choice(cfg, {"api_key": None, "parallel": 1}, "127.0.0.1")
        self.assertNotIn("COLI_ALLOW_INSECURE_BIND", local["env"])
        self.assertNotIn("COLI_ALLOWED_HOSTS", local["env"])

    def test_stage_words(self):
        class View:
            def __init__(self):
                self.calls = []

            def stage(self, key, text=None, pct=None, done=False, warn=False):
                self.calls.append((key, pct, done))

            def say(self, line):
                pass
        v = View()
        ui = launch.StageUI(v)
        ui.say("Measured: RAM 27 GB at 40 GB/s")          # the machine's measure is not the Measure stage
        self.assertEqual(ui.current, "engine")
        ui.say("  engine ready: /x/qwen36 (vulkan, built)")
        ui.say("Download: org/x (1.2 GB); safe to interrupt, rerun to continue")
        ui.progress("  [######..................]  25.0%  0.3 GB/1.2 GB  4 MB/s  3 min left")
        ui.say("Plan: 2 GB resident")
        ui.say("Measured before: Vulkan 8 tok/s, CPU 6 tok/s; using Vulkan")
        self.assertEqual([c[0] for c in v.calls], ["engine", "model", "model", "settings", "measure"])
        self.assertEqual(v.calls[2][1], 25.0)
        self.assertTrue(v.calls[0][2])


class Tunnel(unittest.TestCase):
    """stop_tunnel() stops the cloudflared start_tunnel() started, and nothing else (#3572)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        env = mock.patch.dict(os.environ, {"COLI_SETUP_HOME": self.dir})
        env.start()
        self.addCleanup(env.stop)
        os.makedirs(launch.presets_dir())

    def other_process(self):
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)
        return proc

    def write_pid(self, pid, written=None):
        with open(launch.tunnel_pidfile(), "w") as f:
            f.write(str(pid))
        if written is not None:
            os.utime(launch.tunnel_pidfile(), (written, written))

    def test_a_reused_pid_is_left_alone(self):
        proc = self.other_process()
        self.write_pid(proc.pid, time.time() - 3600)   # the tunnel's, an hour before this process started
        self.assertFalse(launch.stop_tunnel())
        self.assertIsNone(proc.poll())
        self.assertFalse(os.path.exists(launch.tunnel_pidfile()))

    @unittest.skipIf(os.name == "nt", "Windows goes by the process's start time")
    def test_a_process_that_is_not_cloudflared_is_left_alone(self):
        proc = self.other_process()
        self.write_pid(proc.pid)
        self.assertFalse(launch.stop_tunnel())
        self.assertIsNone(proc.poll())

    def test_a_tunnel_that_is_gone(self):
        proc = self.other_process()
        proc.kill()
        proc.wait()
        self.write_pid(proc.pid)
        self.assertFalse(launch.stop_tunnel())
        self.assertFalse(os.path.exists(launch.tunnel_pidfile()))

    @unittest.skipIf(os.name == "nt", "the stand-in is a script with a #! line")
    def test_the_running_tunnel_is_stopped(self):
        exe = os.path.join(self.dir, "cloudflared")
        with open(exe, "w") as f:
            f.write(f"#!{sys.executable}\nimport time\n"
                    "print('https://a-b.trycloudflare.com', flush=True)\ntime.sleep(60)\n")
        os.chmod(exe, 0o755)
        started = []
        popen = subprocess.Popen

        def record(*args, **kw):
            started.append(popen(*args, **kw))
            self.addCleanup(started[-1].wait)
            self.addCleanup(started[-1].kill)
            return started[-1]
        with mock.patch.object(launch.shutil, "which", lambda name: exe), \
                mock.patch.object(launch.subprocess, "Popen", record):
            self.assertEqual(launch.start_tunnel(8000), ("https://a-b.trycloudflare.com", None))
        self.assertTrue(launch.stop_tunnel())
        self.assertEqual(started[0].wait(10), -15)
        self.assertFalse(os.path.exists(launch.tunnel_pidfile()))


class Connect(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = connect.HOME
        connect.HOME = self.tmp.name

    def tearDown(self):
        connect.HOME = self.saved
        self.tmp.cleanup()

    def test_opencode_keeps_other_providers(self):
        path = os.path.join(self.tmp.name, ".config", "opencode", "opencode.json")
        os.makedirs(os.path.dirname(path))
        with open(path, "w") as f:
            json.dump({"provider": {"other": {"name": "x"}}, "theme": "dark"}, f)
        spec = connect.opencode("http://127.0.0.1:8000", "k", "m", 65536)
        data = json.loads(spec["files"][path])
        self.assertEqual(data["provider"]["other"], {"name": "x"})
        self.assertEqual(data["theme"], "dark")
        self.assertEqual(data["provider"]["colibri"]["options"]["baseURL"], "http://127.0.0.1:8000/v1")
        self.assertEqual(data["model"], "colibri/m")

    def test_pi(self):
        spec = connect.pi("http://h:1", None, "m", 4096)
        models = json.loads(spec["files"][os.path.join(self.tmp.name, ".pi", "agent", "models.json")])
        self.assertEqual(models["providers"]["colibri"]["api"], "openai-completions")
        self.assertEqual(models["providers"]["colibri"]["models"][0]["contextWindow"], 4096)

    def test_codex_block_replaced_not_repeated(self):
        path = os.path.join(self.tmp.name, ".codex", "config.toml")
        os.makedirs(os.path.dirname(path))
        with open(path, "w") as f:
            f.write('model = "x"\n\n[profiles.other]\nmodel = "y"\n')
        first = connect.codex("http://h:1", "k", "m", 1000)["files"][path]
        with open(path, "w") as f:
            f.write(first)
        second = connect.codex("http://h:1", "k", "m2", 1000)["files"][path]
        self.assertEqual(second.count("[model_providers.colibri]"), 1)
        self.assertIn('[profiles.other]', second)
        self.assertIn('model = "m2"', second)

    def test_bad_json_is_not_overwritten(self):
        path = os.path.join(self.tmp.name, ".config", "opencode", "opencode.json")
        os.makedirs(os.path.dirname(path))
        with open(path, "w") as f:
            f.write("{ not json")
        with self.assertRaises(connect.ConnectError):
            connect.opencode("http://h:1", None, "m", 1)


class MonitorPage(unittest.TestCase):
    """w in the monitor: the chat page in the browser, or why not."""

    def test_open_page(self):
        import socket
        from unittest.mock import patch
        import monitor
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)   # two probes wait unaccepted: with a backlog of 1 Windows and macOS refuse the second
        port = listener.getsockname()[1]
        url = f"http://127.0.0.1:{port}/"
        asked = []
        self.assertEqual(monitor.open_page(url, lambda u: asked.append(u) or True), f"opened {url} in the browser")
        self.assertEqual(asked, [url])
        self.assertIn(f"open {url} on this computer", monitor.open_page(url, lambda u: False))
        listener.close()
        # refused, as a port with nothing on it is: the freed port itself may be taken again at once by a
        # server another test runs in this process
        with patch("socket.create_connection", side_effect=ConnectionRefusedError):
            self.assertIn("not running", monitor.open_page(url, lambda u: asked.append(u) or True))
        self.assertEqual(asked, [url])

    def test_no_text_browser_without_a_display(self):
        """A Linux console: nothing is started in the monitor's terminal, the address is shown instead."""
        from unittest.mock import patch
        import monitor
        if os.name == "nt" or sys.platform == "darwin":
            self.skipTest("Linux only")
        env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
        with patch.dict(os.environ, env, clear=True), patch("platform.release", return_value="6.8.0-generic"), \
                patch("subprocess.Popen") as popen, patch("subprocess.call") as call:
            self.assertFalse(monitor.browser("http://127.0.0.1:8790/"))
        popen.assert_not_called()
        call.assert_not_called()


if __name__ == "__main__":
    unittest.main()
