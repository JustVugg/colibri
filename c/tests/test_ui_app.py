"""ui/app.py, what `colibri launch` does for the page (the desktop app's screens): a choice checked before anything
starts, the launch's stages kept for the page, the window's file saying which model to stop when it closes, the
apps' settings written, and the /app/ routes answered only to the page on this machine. No network and no engine:
the setup home is a temporary folder and the launch itself is a stand-in."""
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
UI = HERE.parent.parent / "ui"
sys.path.insert(0, str(UI))
sys.path.insert(0, str(HERE.parent))


class AppModule(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.env = mock.patch.dict(os.environ, {"COLI_SETUP_HOME": os.path.join(self.tmp, "home"),
                                                "COLIBRI_DESKTOP_OWNED": os.path.join(self.tmp, "owned.json")})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        import app
        self.app = app

    def test_a_choice_is_checked_before_anything_starts(self):
        clean = self.app.clean_choice
        with self.assertRaises(ValueError):
            clean({})
        with self.assertRaises(ValueError):
            clean({"model": "x", "access": "everyone"})
        with self.assertRaises(ValueError):
            clean({"model_path": os.path.join(self.tmp, "missing.gguf")})
        not_gguf = os.path.join(self.tmp, "notes.txt")
        open(not_gguf, "w").close()
        with self.assertRaises(ValueError):
            clean({"model_path": not_gguf})
        with self.assertRaises(ValueError):
            clean({"model": "x", "port": 70000})
        gguf = os.path.join(self.tmp, "m.gguf")
        open(gguf, "w").close()
        c = clean({"model_path": gguf, "context": "8192", "evil": "rm -rf", "parallel": 2})
        self.assertEqual((c["model_path"], c["context"], c["parallel"], c["access"]), (gguf, 8192, 2, "local"))
        self.assertNotIn("evil", c)
        self.assertNotIn("api_key", c)

    def test_keys(self):
        c = self.app.clean_choice({"model": "x", "access": "cloudflare"})
        self.assertTrue(c["api_key"].startswith("colibri-"), "a public address always takes a key")
        c = self.app.clean_choice({"model": "x", "access": "lan", "api_key": "new"})
        self.assertTrue(c["api_key"].startswith("colibri-"))
        with mock.patch.object(self.app, "configured_key", lambda: "colibri-the-one-now"):
            c = self.app.clean_choice({"model": "x", "access": "lan", "api_key": "keep"})
        self.assertEqual(c["api_key"], "colibri-the-one-now")

    def test_stages_kept_for_the_page_and_a_cancel(self):
        job = {"cancel": False}
        view = self.app.PageStages("Model", [("engine", "Engine"), ("model", "Model")], job)
        view.stage("engine", "/very/long/path/to/components/engine/2.4.0-linux/qwen36 (vulkan)", done=True)
        view.stage("model", "Download: 1.2 GB", pct=12.5)
        view.say("\x1b[1mlisting the files\x1b[0m")
        self.assertEqual([(s["key"], s["status"]) for s in job["stages"]], [("engine", "done"), ("model", "run")])
        self.assertEqual(job["stages"][0]["text"], "…/2.4.0-linux/qwen36 (vulkan)")
        self.assertEqual(job["stages"][1]["pct"], 12.5)
        self.assertEqual(job["log"], ["listing the files"])
        job["cancel"] = True
        with self.assertRaises(self.app.Cancelled):
            view.stage("model", "Download: 1.2 GB", pct=20.0)
        self.assertFalse(issubclass(self.app.Cancelled, Exception), "the setup's `except Exception` lets it through")

    def test_the_window_stops_what_the_page_started_unless_kept(self):
        owned = os.environ["COLIBRI_DESKTOP_OWNED"]
        self.app._write_owned(8123)
        self.assertEqual(json.load(open(owned)), {"port": 8123, "stop": True})
        self.app.save_settings(keep_serving=True)
        self.assertEqual(json.load(open(owned)), {"port": 8123, "stop": False})
        self.app.save_settings(keep_serving=False)
        self.assertEqual(json.load(open(owned))["stop"], True)

    def test_a_launch_runs_in_the_background_and_says_how_it_ended(self):
        def fake_launch(choice, **kw):
            view = kw["make_view"]("Tiny", [("engine", "Engine"), ("start", "Starting")])
            view.stage("engine", "engine ready", done=True)
            view.stage("start", "serving on port 8100", done=True)
            return 0
        moved = []
        with mock.patch.object(self.app.launch, "launch", fake_launch), \
                mock.patch.object(self.app.setup_flow, "load_config", lambda: {"port": 8100, "launch": {"api_key": "k"}}), \
                mock.patch.object(self.app, "ON_SERVER", lambda base, key: moved.append((base, key))):
            self.app.JOB["job"] = None
            self.app.start_launch({"model": "x"})
            for _ in range(100):
                if self.app.JOB["job"]["state"] != "running":
                    break
                time.sleep(0.05)
        j = self.app.job_view()
        self.assertEqual(j["state"], "done")
        self.assertEqual([s["status"] for s in j["stages"]], ["done", "done"])
        self.assertEqual(moved, [("http://127.0.0.1:8100", "k")])
        self.assertEqual(json.load(open(os.environ["COLIBRI_DESKTOP_OWNED"]))["port"], 8100)

    def test_a_failed_launch_says_why(self):
        def failing(choice, **kw):
            raise self.app.launch.LaunchError("the setup did not finish")
        with mock.patch.object(self.app.launch, "launch", failing):
            self.app.JOB["job"] = None
            self.app.start_launch({"model": "x"})
            for _ in range(100):
                if self.app.JOB["job"]["state"] != "running":
                    break
                time.sleep(0.05)
        self.assertEqual((self.app.job_view()["state"], self.app.job_view()["error"]), ("error", "the setup did not finish"))

    def test_an_app_s_settings_written_with_the_old_file_kept(self):
        import connect
        target = os.path.join(self.tmp, "cfg", "settings.json")
        os.makedirs(os.path.dirname(target))
        with open(target, "w") as f:
            f.write("old")
        said = []
        written = connect.write_files("x", {"files": {target: "new"}}, out=said.append)
        self.assertEqual(written, [target])
        self.assertEqual(open(target).read(), "new")
        backups = [n for n in os.listdir(os.path.dirname(target)) if ".colibri-backup-" in n]
        self.assertEqual(len(backups), 1)
        self.assertEqual(connect.write_files("x", {"files": {target: "new"}}, out=said.append), [], "unchanged")

    def test_a_server_started_elsewhere_says_from_where(self):
        """The pidfile names the server's process, and its arguments the colibri folder it runs from and its --host."""
        other = os.path.join(self.tmp, "other colibri", "c")
        os.makedirs(other)
        coli = os.path.join(other, "coli")
        with open(coli, "w") as f:
            f.write("import time\ntime.sleep(60)\n")
        proc = subprocess.Popen([sys.executable, coli, "serve", "--host", "0.0.0.0", "--port", "1"])
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)
        port = free_port()
        with mock.patch("tempfile.tempdir", self.tmp):
            with open(os.path.join(self.tmp, f"coli-serve-{port}.pid"), "w") as f:
                f.write(f"{proc.pid} {self.tmp}")
            if sys.platform.startswith("linux"):
                self.assertEqual(self.app._origin(port), {"origin_dir": os.path.dirname(other), "origin_ours": False,
                                                          "origin_host": "0.0.0.0"})
            # Windows says the command line as one string, its paths quoted when they hold a space
            line = '"C:\\Program Files\\py\\python.exe" "C:\\Users\\a b\\colibri\\app\\coli" web --host 127.0.0.1'
            ran = mock.Mock(return_value=mock.Mock(stdout=line.encode()))
            with mock.patch.object(sys, "platform", "win32"), mock.patch("subprocess.run", ran):
                self.assertEqual(self.app._argv(proc.pid, "w"), ["C:\\Program Files\\py\\python.exe",
                                 "C:\\Users\\a b\\colibri\\app\\coli", "web", "--host", "127.0.0.1"])
                self.app._argv(proc.pid, "w")
            self.assertEqual(ran.call_count, 1, "read once per process")
        self.assertEqual(self.app._origin(free_port()), {}, "no pidfile: nothing said")


class AppUpdate(unittest.TestCase):
    """The app's own update: the release's installer for this platform and kind, from a signed feed, checked as it
    lands; the script for the window to run once it has closed; the engine package of the new version at its first
    look. The feed is a folder (COLIBRI_FEED) signed with a test key, its installer a few bytes."""

    def setUp(self):
        import setup_components as sc
        import sig_ed25519
        self.plat = sc.platform_name()
        if not self.plat:
            self.skipTest("no release platform here")
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        bins, self.dist = os.path.join(self.tmp, "bins"), os.path.join(self.tmp, "feed")
        os.makedirs(bins)
        # release_components.py packs the engines as the platform names them: qwen36.exe on Windows
        with open(os.path.join(bins, "qwen36" + (".exe" if self.plat.startswith("windows") else "")), "wb") as f:
            f.write(b"fake engine")
        tool = str(HERE.parent / "tools" / "release_components.py")
        run = lambda *args: subprocess.run([sys.executable, tool] + list(args), check=True, capture_output=True)
        run("engine", "--platform", self.plat, "--flavor", "cpu", "--backends", "cpu", "--version", "9.9.9",
            "--bin-dir", bins, "--out", self.dist)
        self.installer = os.path.join(self.dist, f"colibri-9.9.9-{self.plat}-setup.exe")
        with open(self.installer, "wb") as f:
            f.write(b"MZ a new colibri " * 1000)
        run("installer", "--platform", self.plat, "--kind", "nsis", "--file", self.installer)
        key = os.path.join(self.tmp, "test.key")
        with open(key, "w") as f:
            f.write("11" * 32)
        run("index", "--version", "9.9.9", "--dir", self.dist, "--sign-key", key)
        self.target, self.folder = os.path.join(self.tmp, "installed"), os.path.join(self.tmp, "update")
        env = mock.patch.dict(os.environ, {
            "COLI_SETUP_HOME": os.path.join(self.tmp, "home"), "COLIBRI_FEED": self.dist,
            "COLIBRI_FEED_KEY": sig_ed25519.public_key(bytes.fromhex("11" * 32)).hex(),
            "COLIBRI_DESKTOP_INSTALL": "nsis", "COLIBRI_DESKTOP_INSTALL_PATH": self.target,
            "COLIBRI_DESKTOP_UPDATE": self.folder})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("COLIBRI_FEED_UNSIGNED", None)
        import app
        self.app = app
        app.UPDATE.update(state=None, version=None, done=0, total=0, error=None)

    def wait(self):
        for _ in range(200):
            if self.app.UPDATE["state"] not in ("downloading", "stopping"):
                return self.app.update_view()
            time.sleep(0.05)
        self.fail("the update did not end")

    def test_the_release_and_its_installer_are_seen(self):
        d = self.app.update_check()
        self.assertTrue(d["newer"], d)
        self.assertEqual((d["release"], d["kind"]), ("9.9.9", "nsis"))
        self.assertEqual(d["installer"]["archive"], os.path.basename(self.installer))
        self.assertTrue(self.app.state()["update"]["newer"], "the page's bar says so from the last check on")
        with mock.patch.dict(os.environ, {"COLIBRI_DESKTOP_INSTALL": "dmg"}):
            self.assertIsNone(self.app.update_check()["installer"], "no installer of that kind in the release")

    def test_the_installer_is_checked_then_the_window_is_told(self):
        self.app.update_install()
        v = self.wait()
        self.assertEqual((v["state"], v["version"]), ("ready", "9.9.9"), v)
        with open(os.path.join(self.folder, "ready.json"), encoding="utf-8") as f:
            ready = json.load(f)
        self.assertEqual(os.path.dirname(ready["script"]), self.folder, "the window runs scripts from there only")
        with open(ready["script"], encoding="utf-8-sig") as f:
            script = f.read()
        self.assertIn(os.path.join(self.folder, os.path.basename(self.installer)), script)
        self.assertIn("'/D=" + self.target + "'", script)
        self.assertIn("Wait-Process -Id $Window", script)
        self.assertEqual(self.app.settings()["updated_from"], self.app._version())

    def test_an_installer_that_is_not_the_index_s_is_refused(self):
        with open(self.installer, "ab") as f:
            f.write(b"!")
        self.app.update_install()
        v = self.wait()
        self.assertEqual(v["state"], "error")
        self.assertIn("SHA-256", v["error"])
        self.assertFalse(os.path.exists(os.path.join(self.folder, "ready.json")), "nothing for the window to run")
        self.assertEqual(os.listdir(self.folder), [], "and the download is not kept")

    @unittest.skipUnless(os.name == "posix", "folder modes")
    def test_an_update_folder_others_may_write_in_is_refused(self):
        """the window runs the update's script from that folder: one others may write in is not used (#3616)"""
        os.makedirs(self.folder)
        os.chmod(self.folder, 0o777)
        self.app.update_install()
        v = self.wait()
        self.assertEqual(v["state"], "error")
        self.assertIn("not a folder of this user's alone", v["error"])
        self.assertEqual(os.listdir(self.folder), [], "nothing downloaded or written there")

    @unittest.skipUnless(os.name == "posix", "folder modes")
    def test_the_update_folder_is_this_user_s_alone(self):
        self.app.update_install()
        self.assertEqual(self.wait()["state"], "ready")
        self.assertEqual(os.stat(self.folder).st_mode & 0o777, 0o700)

    def test_no_update_without_an_installer_behind_the_app(self):
        with mock.patch.dict(os.environ, {"COLIBRI_DESKTOP_INSTALL": ""}):
            with self.assertRaises(ValueError):
                self.app.update_install()

    def test_the_scripts_of_the_other_systems(self):
        os.makedirs(self.folder)
        for kind, target in (("dmg", "/Applications/colibri.app"), ("appimage", "/home/u/My Apps/colibri.AppImage"),
                             ("deb", "/usr/bin/colibri-desktop")):
            path = self.app.update_script(kind, target, os.path.join(self.folder, "new file"), self.folder, "9.9.9")
            with open(path, encoding="utf-8") as f:
                text = f.read()
            self.assertIn('kill -0 "$1"', text, kind)
            self.assertIn("'" + os.path.join(self.folder, "new file") + "'", text, f"{kind}: paths quoted")
            if shutil.which("sh"):
                self.assertEqual(subprocess.run(["sh", "-n", path]).returncode, 0, kind)

    def test_the_new_version_takes_its_engine_once(self):
        self.app.save_settings(updated_from="0.0.1")
        done = subprocess.CompletedProcess([], 0, stdout="  now using colibri-engine-9.9.9\n", stderr="")
        with mock.patch.object(self.app.subprocess, "run", return_value=done) as ran:
            first = self.app.after_update()
            for _ in range(100):
                if self.app.UPDATE["state"] != "engine":
                    break
                time.sleep(0.05)
        self.assertEqual(first, {"from": "0.0.1", "to": self.app._version()})
        self.assertEqual(ran.call_args[0][0][-2:], ["update", "--restart"])
        self.assertEqual(self.app.UPDATE["state"], "engine-done")
        self.assertIsNone(self.app.after_update(), "once")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Routes(unittest.TestCase):
    """ui/server.py with ui/app.py, a real process: the routes answer the page on this machine only."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.port = free_port()
        env = dict(os.environ, COLI_SETUP_HOME=os.path.join(cls.tmp, "home"), PYTHONUNBUFFERED="1",
                   HF_HUB_OFFLINE="1", HF_ENDPOINT="http://127.0.0.1:9")   # no Hub: the machine's rows say why
        cls.proc = subprocess.Popen([sys.executable, str(UI / "server.py"), "--port", str(cls.port),
                                     "--backend", f"http://127.0.0.1:{free_port()}"],
                                    env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", cls.port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.1)

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        cls.proc.wait(timeout=10)
        cls.proc.stdout.close()
        shutil.rmtree(cls.tmp, True)

    def call(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        h = {"Host": f"127.0.0.1:{self.port}"}
        h.update(headers or {})
        c.request(method, path, body=json.dumps(body).encode() if body is not None else None, headers=h)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, json.loads(data or b"{}")

    def test_state_with_nothing_set_up(self):
        code, st = self.call("GET", "/app/state")
        self.assertEqual(code, 200)
        self.assertTrue(st["app"])
        self.assertIsNone(st["setup"])
        self.assertIsNone(st["job"])

    def test_start_with_nothing_set_up(self):
        """The Start of a setup the app did not launch: nothing to start says so, and the page still talks to its
        gateway (the route once ran the module's setup function by its name)."""
        code, r = self.call("POST", "/app/start", {}, headers={"Content-Type": "application/json", "X-Colibri-UI": "1"})
        self.assertEqual((code, r.get("started"), r.get("output")), (200, False, "nothing is set up"))
        code, st = self.call("GET", "/app/state")
        self.assertEqual(code, 200)

    def test_a_setup_whose_launcher_is_gone_is_out_of_date(self):
        """A setup an older colibri made in the same home, its folder gone since: not ready, and said so."""
        import setup_flow
        home = os.path.join(self.tmp, "home")
        gone = os.path.join(self.tmp, "colibri-2.0", "c")
        with mock.patch.dict(os.environ, {"COLI_SETUP_HOME": home}):
            setup_flow.save_config({"status": "ready", "model": {"name": "Old"}, "model_dir": self.tmp,
                                    "port": free_port(), "host": "127.0.0.1", "launcher": os.path.join(gone, "coli"),
                                    "engine": os.path.join(gone, "qwen36"), "args": ["web", "--model", self.tmp]})
            self.addCleanup(os.remove, setup_flow.config_path())
        code, st = self.call("GET", "/app/state")
        self.assertEqual(code, 200)
        self.assertEqual((st["setup"]["ready"], st["setup"]["stale"]), (False, True))
        self.assertEqual(st["server"]["state"], "stopped")

    def test_only_this_page(self):
        code, _ = self.call("GET", "/app/state", headers={"Host": "evil.example"})
        self.assertEqual(code, 403, "another name (DNS rebinding)")
        code, _ = self.call("GET", "/app/state", headers={"Origin": "http://evil.example"})
        self.assertEqual(code, 403, "another site")
        code, _ = self.call("POST", "/app/stop", {}, headers={"Content-Type": "application/json"})
        self.assertEqual(code, 403, "a POST without the page's own header")
        code, _ = self.call("POST", "/app/launch", {"choice": {}},
                            headers={"Content-Type": "application/json", "X-Colibri-UI": "1"})
        self.assertEqual(code, 400, "the page's own POST reaches the check")

    def test_the_page_has_the_screens(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request("GET", "/", headers={"Host": f"127.0.0.1:{self.port}"})
        page = c.getresponse().read().decode("utf-8")
        c.close()
        for marker in ('id="view-launch"', 'id="view-share"', 'id="st-srv"', 'data-view="launch"', "/app/state"):
            self.assertIn(marker, page)


if __name__ == "__main__":
    unittest.main()
