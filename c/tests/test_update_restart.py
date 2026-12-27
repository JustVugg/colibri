"""colibri update after the engine and terminal are fetched: the model serving starts again on them (asked, or
--restart), older engine packages of the same kind go but the one before (the rollback's), and the install
script's colibri command hands over to the new terminal when the update exits 75. No network, no engine."""
import argparse
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

C_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(C_DIR)
sys.path.insert(0, C_DIR)

import commands  # noqa: E402
import launch  # noqa: E402
import setup_components as sc  # noqa: E402
import setup_flow  # noqa: E402

KIND = {"platform": "linux-x86_64", "flavor": "vulkan", "engines": ["qwen38"]}


class Packages(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = self.tmp.name
        self.saved = {k: os.environ.get(k) for k in ("COLI_SETUP_HOME", "COLIBRI_SHIM")}
        os.environ["COLI_SETUP_HOME"] = self.home
        os.environ.pop("COLIBRI_SHIM", None)
        self.v = {ver: self.package(ver) for ver in ("2.4.0", "2.5.0", "2.6.0")}
        self.other = self.package("2.4.0", flavor="cuda13", engines=["glm53"])

    def tearDown(self):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def package(self, version, flavor="vulkan", engines=("qwen38",)):
        folder = os.path.join(sc.components_root(self.home), f"{version}-linux-x86_64-{flavor}-{'-'.join(engines)}")
        os.makedirs(folder)
        for e in engines:
            with open(os.path.join(folder, e), "w") as f:
                f.write("#!/bin/sh\n")
        with open(os.path.join(folder, sc.MANIFEST_NAME), "w") as f:
            json.dump(dict(KIND, flavor=flavor, engines=list(engines), version=version, files=[]), f)
        return folder

    def left(self):
        return sorted(os.listdir(sc.components_root(self.home)))


class Prune(Packages):
    def test_only_older_ones_of_the_same_kind_go(self):
        os.makedirs(os.path.join(sc.components_root(self.home), ".trash-left-over"))
        gone = sc.prune(self.home, dict(KIND), [self.v["2.6.0"], self.v["2.5.0"]], out=lambda *_: None)
        self.assertEqual(gone, [self.v["2.4.0"]])
        self.assertEqual(self.left(), sorted(os.path.basename(p) for p in (self.v["2.5.0"], self.v["2.6.0"], self.other)))

    def test_a_package_in_use_stays_and_is_named(self):
        said = []
        real = os.rename

        def busy(src, dst):
            if src == self.v["2.4.0"]:
                raise PermissionError("in use")
            return real(src, dst)
        with unittest.mock.patch("os.rename", side_effect=busy):
            gone = sc.prune(self.home, dict(KIND), [self.v["2.6.0"]], out=said.append)
        self.assertEqual(gone, [self.v["2.5.0"]])
        self.assertIn(os.path.basename(self.v["2.4.0"]), self.left())
        self.assertTrue(any("in use" in s for s in said))


class UpdateRestart(Packages):
    def setUp(self):
        super().setUp()
        setup_flow.save_config({"engine": os.path.join(self.v["2.5.0"], "qwen38"),
                                "previous_engine": os.path.join(self.v["2.4.0"], "qwen38"),
                                "port": 18999, "launch": {"model": "qwen4"}})
        self.calls = []
        entry = dict(KIND, archive="x.tar.gz", sha256="0" * 64, bytes=1)
        index = {"schema_version": 1, "version": "2.6.0", "engines": [entry], "terminals": []}
        self.serving = "ready"
        self.staged = True
        self.terminal = "2.5.0"
        patches = [
            unittest.mock.patch.object(sc, "load_index", lambda *a, **k: (index, "base")),
            unittest.mock.patch.object(sc, "install", lambda *a, **k: self.v["2.6.0"]),
            unittest.mock.patch.object(commands, "engine_test", lambda *a: (True, "qwen38 2.6.0")),
            unittest.mock.patch.object(commands, "_version", lambda: self.terminal),
            unittest.mock.patch.object(commands, "update_terminal", lambda *a: self.staged),
            unittest.mock.patch.object(setup_flow, "server_status", lambda cfg: {"state": self.serving}),
            unittest.mock.patch.object(setup_flow, "stop_server", lambda cfg, out=None: self.calls.append("stop")),
            unittest.mock.patch.object(launch, "relaunch", lambda **k: self.calls.append("relaunch")),
            unittest.mock.patch.object(launch, "stop_tunnel", lambda: self.calls.append("tunnel")),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def update(self, **flags):
        a = argparse.Namespace(rollback=False, version=None, check=False, output="human", force=False,
                               restart=False, no_restart=False)
        for k, v in flags.items():
            setattr(a, k, v)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = commands.cmd_update(a)
        self.printed = out.getvalue()
        return rc

    def engines(self):
        cfg = setup_flow.load_config()
        return os.path.dirname(cfg["engine"]), os.path.dirname(cfg["previous_engine"])

    def test_nothing_serving_the_old_ones_go_at_once(self):
        self.serving = "stopped"
        self.assertEqual(self.update(), 0)
        self.assertEqual(self.engines(), (self.v["2.6.0"], self.v["2.5.0"]))
        self.assertNotIn(os.path.basename(self.v["2.4.0"]), self.left())
        self.assertIn(os.path.basename(self.other), self.left())   # another engine's package is not this one's
        self.assertEqual(self.calls, [])

    def test_kept_running_when_told_so_and_nothing_goes(self):
        self.assertEqual(self.update(no_restart=True), 0)
        self.assertIn("colibri launch --again", self.printed)
        self.assertIn(os.path.basename(self.v["2.4.0"]), self.left())   # it may still be the one running
        self.assertEqual(self.calls, [])

    def test_with_a_new_terminal_it_stops_and_hands_over(self):
        os.environ["COLIBRI_SHIM"] = "2"
        self.assertEqual(self.update(restart=True), commands.RELAUNCH)
        self.assertEqual(self.calls, ["stop", "tunnel"])
        self.assertNotIn(os.path.basename(self.v["2.4.0"]), self.left())

    def test_an_old_colibri_command_is_not_handed_over(self):
        self.assertEqual(self.update(restart=True), 0)   # no COLIBRI_SHIM: nobody would start it again
        self.assertEqual(self.calls, [])
        self.assertIn("colibri launch --again", self.printed)

    def test_engine_alone_restarts_here(self):
        self.terminal = "2.6.0"   # the terminal is the newest: only the engine changed
        self.staged = False
        self.assertEqual(self.update(restart=True), 0)
        self.assertEqual(self.calls, ["relaunch"])
        self.assertNotIn(os.path.basename(self.v["2.4.0"]), self.left())
        self.assertEqual(self.engines(), (self.v["2.6.0"], self.v["2.5.0"]))

    def test_a_rolled_back_engine_is_not_offered_again(self):
        self.serving = "stopped"
        self.assertEqual(self.update(), 0)                       # 2.5.0 -> 2.6.0
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(commands.rollback(self.home), 0)    # back to 2.5.0: 2.6.0 is skipped
        self.assertEqual(sc.update_state(self.home)["skipped"], ["2.6.0"])
        self.assertEqual(self.engines()[0], self.v["2.5.0"])
        # the setup (colibri launch) keeps the rolled-back package, of that kind only
        self.assertEqual(sc.pinned_for(dict(KIND), self.home), self.v["2.5.0"])
        self.assertIsNone(sc.pinned_for(dict(KIND, flavor="cuda13"), self.home))
        self.assertEqual(self.update(), 0)
        self.assertIn("rolled back here", self.printed)
        self.assertEqual(self.engines()[0], self.v["2.5.0"])
        self.assertEqual(self.update(force=True), 0)
        self.assertEqual(self.engines()[0], self.v["2.6.0"])
        self.assertIsNone(sc.pinned_for(dict(KIND), self.home))   # an installed update ends the pin

    def test_rollback_survives_a_launch_rewriting_the_setup(self):
        self.serving = "stopped"
        self.update()
        cfg = setup_flow.load_config()
        cfg.pop("previous_engine")            # what the setup of `colibri launch --again` leaves
        setup_flow.save_config(cfg)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(commands.rollback(self.home), 0)
        self.assertEqual(self.engines()[0], self.v["2.5.0"])

    def test_no_rollback_to_another_kind(self):
        sc.save_update_state({"previous": self.other}, self.home)
        cfg = setup_flow.load_config()
        cfg.pop("previous_engine")
        setup_flow.save_config(cfg)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(commands.rollback(self.home), 1)

    def test_asked_only_at_a_terminal(self):
        with unittest.mock.patch("sys.stdin.isatty", return_value=False):
            self.assertFalse(commands.want_restart(argparse.Namespace(restart=False, no_restart=False)))
        self.assertTrue(commands.want_restart(argparse.Namespace(restart=True, no_restart=False)))


class RelaunchTrial(Packages):
    """The first start on an engine an update installed: if the model does not start, the one before is taken back."""

    def setUp(self):
        super().setUp()
        setup_flow.save_config({"engine": os.path.join(self.v["2.6.0"], "qwen38"),
                                "previous_engine": os.path.join(self.v["2.5.0"], "qwen38"),
                                "port": 18999, "launch": {"model": "qwen4"}})
        sc.save_update_state({"unproven": self.v["2.6.0"]}, self.home)
        self.starts = []

    def run_relaunch(self, failures):
        def fake_launch(info, **kw):
            self.starts.append(os.path.dirname(setup_flow.load_config()["engine"]))
            if len(self.starts) <= failures:
                raise launch.LaunchError("the server stopped while loading the model")
        with unittest.mock.patch.object(launch, "launch", fake_launch), contextlib.redirect_stdout(io.StringIO()):
            return launch.relaunch()

    def test_a_new_engine_that_cannot_start_the_model_is_left(self):
        self.assertEqual(self.run_relaunch(failures=1), 0)
        self.assertEqual(self.starts, [self.v["2.6.0"], self.v["2.5.0"]])
        state = sc.update_state(self.home)
        self.assertNotIn("unproven", state)
        self.assertEqual(state["pinned"], self.v["2.5.0"])
        self.assertEqual(state["skipped"], ["2.6.0"])

    def test_one_that_starts_it_is_kept(self):
        self.assertEqual(self.run_relaunch(failures=0), 0)
        self.assertEqual(self.starts, [self.v["2.6.0"]])
        self.assertEqual(sc.update_state(self.home), {})

    def test_failing_on_both_says_so(self):
        with self.assertRaises(launch.LaunchError):
            self.run_relaunch(failures=2)
        self.assertEqual(len(self.starts), 2)


@unittest.skipIf(os.name == "nt" or not shutil.which("sh"), "the POSIX colibri command")
class ShimHandOver(unittest.TestCase):
    def test_exit_75_swaps_the_terminal_in_and_launches_again(self):
        with open(os.path.join(REPO, "install.sh"), encoding="utf-8") as f:
            text = f.read()
        start = text.index('cat > "$bindir/colibri" <<SHIM')
        end = text.index("\nSHIM\n", start) + len("\nSHIM\n")
        with tempfile.TemporaryDirectory() as tmp:
            home, bindir, log = os.path.join(tmp, "home"), os.path.join(tmp, "bin"), os.path.join(tmp, "log")
            os.makedirs(bindir)
            for which, body in (("terminal", 'echo "old $COLIBRI_SHIM $*" >> "$LOG"\n'
                                             '[ "$1" = update ] && cp -r "$NEXT" "$COLI_SETUP_HOME/terminal.next" && exit 75\nexit 0\n'),
                                ("next", 'echo "new $*" >> "$LOG"\nexit 0\n')):
                os.makedirs(os.path.join(tmp, which, "bin"))
                path = os.path.join(tmp, which, "bin", "colibri")
                with open(path, "w") as f:
                    f.write("#!/bin/sh\n" + body)
                os.chmod(path, 0o755)
            os.makedirs(home)
            shutil.move(os.path.join(tmp, "terminal"), os.path.join(home, "terminal"))
            subprocess.run(["sh", "-c", f'home="{home}"; bindir="{bindir}"\n' + text[start:end]], check=True)
            os.chmod(os.path.join(bindir, "colibri"), 0o755)   # install.sh's chmod after the shim
            env = dict(os.environ, LOG=log, NEXT=os.path.join(tmp, "next"))
            rc = subprocess.run([os.path.join(bindir, "colibri"), "update"], env=env).returncode
            self.assertEqual(rc, 0)
            with open(log) as f:
                self.assertEqual(f.read().splitlines(), ["old 2 update", "new launch --again"])
            self.assertFalse(os.path.exists(os.path.join(home, "terminal.next")))


@unittest.skipUnless(os.name == "nt" and shutil.which("powershell"), "the Windows colibri command")
class ShimHandOverWindows(unittest.TestCase):
    def test_a_home_with_any_name_and_exit_75(self):
        """install.ps1's colibri.cmd, written as the installer writes it (ASCII), under a folder whose name has an
        accent and Chinese letters: it finds its home from its own place, so the name never goes through the ASCII
        file or cmd's code page (#3567), and it still swaps a staged terminal in and launches again"""
        with open(os.path.join(REPO, "install.ps1"), encoding="utf-8") as f:
            text = f.read()
        start = text.index('$shim = @"\n') + len('$shim = @"\n')
        shim = text[start:text.index('\n"@', start)]
        self.assertNotIn("$", shim, "nothing of the installer's is written into it")
        with tempfile.TemporaryDirectory() as tmp:
            home = os.path.join(tmp, "Jos\u00e9 \u6d4b\u8bd5", "colibri")
            bindir, log = os.path.join(home, "bin"), os.path.join(tmp, "log.txt")
            for which, body in (("terminal", 'echo old %COLIBRI_SHIM% %*>> "%LOG%"\r\n'
                                             'echo %COLI_SETUP_HOME%>> "%LOG%"\r\n'
                                             'if "%1"=="update" (xcopy /e /i /q "%NEXT%" "%COLI_SETUP_HOME%\\terminal.next" > nul & exit /b 75)\r\n'
                                             "exit /b 0\r\n"),
                                ("next", 'echo new %*>> "%LOG%"\r\nexit /b 0\r\n')):
                where = os.path.join(home if which == "terminal" else tmp, which, "bin")
                os.makedirs(where)
                with open(os.path.join(where, "colibri.cmd"), "w", encoding="ascii", newline="") as f:
                    f.write("@echo off\r\n" + body)
            os.makedirs(bindir)
            ps = os.path.join(tmp, "write.ps1")
            with open(ps, "w", encoding="utf-8-sig") as f:
                f.write("$shim = @\"\n" + shim + "\n\"@\nSet-Content -Path $args[0] -Value $shim -Encoding ASCII\n")
            subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ps,
                            os.path.join(bindir, "colibri.cmd")], check=True)
            env = dict(os.environ, LOG=log, NEXT=os.path.join(tmp, "next"))
            rc = subprocess.run(["cmd", "/c", os.path.join(bindir, "colibri.cmd"), "update"], env=env).returncode
            self.assertEqual(rc, 0)
            with open(log, encoding="mbcs", errors="replace") as f:
                lines = [l.strip() for l in f.read().splitlines() if l.strip()]
            self.assertEqual(lines[0], "old 2 update")
            self.assertEqual(lines[-1], "new launch --again")
            self.assertFalse(os.path.exists(os.path.join(home, "terminal.next")))
            self.assertTrue(os.path.isfile(os.path.join(home, "terminal", "bin", "colibri.cmd")))


if __name__ == "__main__":
    unittest.main()
