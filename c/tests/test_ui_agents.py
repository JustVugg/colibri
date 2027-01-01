"""ui/agents.py with the UI on Windows itself (coli ui from a Windows prompt, the desktop
window): WSL's agents found and opened through wsl.exe, a folder checked as Windows has it.
wsl.exe and the window are stand-ins; the distribution's share is a temporary directory."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

UI = Path(__file__).resolve().parent.parent.parent / "ui"
sys.path.insert(0, str(UI))
import agents  # noqa: E402

FOUND = ("COLI_AGENT claude=/home/u/.local/bin/claude\nCOLI_AGENT pi=not-a-path\n"
         "COLI_HOME=/home/u\nCOLI_DISTRO=Ubuntu\nCOLI_SHARE=%s\n")


class WindowsHost(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.share = os.path.join(self.tmp, "share")
        self.folder = os.path.join(self.tmp, "Desktop")
        os.makedirs(self.folder)
        self.calls, self.started, self.reach = [], [], "ok"
        self.found = FOUND
        agents._cache.update(t=0.0, v=None)
        agents._last_launch[0] = 0.0

        def run(cmd, timeout=20):
            self.calls.append(cmd)
            if cmd[:4] == ["wsl.exe", "-e", "bash", "-lic"]:
                return self.found % self.share
            if "wslpath" in cmd:
                return "/mnt/c/Users/u/Desktop\n"
            if "-c" in cmd and "/dev/tcp/" in cmd[-1]:
                return self.reach
            return ""

        patches = [mock.patch.object(agents, "ON_WIN", True), mock.patch.object(agents, "_run", run),
                   mock.patch.object(agents.shutil, "which", lambda n: "C:\\Windows\\system32\\" + n if n == "wsl.exe" else None),
                   mock.patch.object(agents, "_models", lambda backend, key="": {"q38": 65536}),
                   mock.patch.object(agents, "_wslpath", lambda p, to_unix=True: self.folder if p == "C:\\Users\\u\\Desktop" else None),
                   mock.patch.object(agents, "_start", lambda win, agent, title, command: (self.started.append(command), (True, None))[1])]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_wsl_agents_found_through_wsl_exe(self):
        info = agents.detect(force=True)
        claude = next(a for a in info["agents"] if a["id"] == "claude")
        self.assertEqual((claude["installed"], claude["where"], claude["path"]), (True, "wsl", "/home/u/.local/bin/claude"))
        self.assertFalse(next(a for a in info["agents"] if a["id"] == "pi")["installed"], "a line that is not a path")
        self.assertEqual(info["wsl"], {"distro": "Ubuntu", "home": "/home/u", "share": self.share})
        self.assertNotIn('"', agents._WSL_FIND, "one argument of wsl.exe's command line")

    def test_claude_in_wsl_opens_in_the_folder_as_wsl_has_it(self):
        ok, msg = agents.launch("claude", "q38", "C:\\Users\\u\\Desktop", "", "http://127.0.0.1:8000", "http://127.0.0.1:18790")
        self.assertTrue(ok, msg)
        self.assertEqual(self.started, ["wsl.exe -d Ubuntu -- bash -l /home/u/.cache/colibri-agents/claude.sh"])
        with open(os.path.join(self.share, "home", "u", ".cache", "colibri-agents", "claude.sh"), "rb") as f:
            script = f.read().decode()
        self.assertNotIn("\r", script)
        self.assertIn("cd '/mnt/c/Users/u/Desktop' || exit 1", script)
        self.assertIn("export ANTHROPIC_BASE_URL='http://127.0.0.1:8000'", script)
        self.assertIn(["wsl.exe", "-d", "Ubuntu", "-e", "chmod", "700", "/home/u/.cache/colibri-agents",
                       "/home/u/.cache/colibri-agents/claude.sh"], self.calls)

    def test_a_server_wsl_cannot_reach_is_said_before_any_window(self):
        self.reach = ""
        ok, msg = agents.launch("claude", "q38", "C:\\Users\\u\\Desktop", "", "http://127.0.0.1:8000", "http://127.0.0.1:18790")
        self.assertFalse(ok)
        self.assertIn("networkingMode=mirrored", msg)
        self.assertEqual(self.started, [])

    def test_a_missing_folder(self):
        ok, msg = agents.launch("claude", "q38", "C:\\Users\\u\\NonEsiste", "", "http://127.0.0.1:8000", "http://127.0.0.1:18790")
        self.assertFalse(ok)
        self.assertIn("non esiste", msg)

    def test_pi_reports_a_bad_models_file_and_can_retry_after_a_correction(self):
        self.found = FOUND.replace("pi=not-a-path", "pi=/home/u/bin/pi")
        path = Path(self.share, "home", "u", ".pi", "agent", "models.json")
        path.parent.mkdir(parents=True)
        backend = "http://127.0.0.1:8000"
        provider = {"baseUrl": backend + "/v1"}

        def launch():
            return agents.launch("pi", "q38", "C:\\Users\\u\\Desktop", "", backend, "http://127.0.0.1:18790")

        for bad in ('{"providers": {},}', '[]', '{"providers": null}',
                    json.dumps({"providers": {"colibri": {**provider, "models": None}}})):
            with self.subTest(bad=bad):
                path.write_text(bad, encoding="utf-8")
                ok, msg = launch()
                self.assertFalse(ok)
                self.assertIn("models.json", msg)
                self.assertEqual(path.read_text(encoding="utf-8"), bad)
                self.assertEqual([p.name for p in path.parent.iterdir()], [path.name])   # no temporary file left
                self.assertEqual(self.started, [])

        path.write_text(json.dumps({"providers": {"local": provider}}), encoding="utf-8")
        ok, msg = launch()
        self.assertTrue(ok, msg)
        self.assertEqual(len(self.started), 1)
        models = json.loads(path.read_text(encoding="utf-8"))["providers"]["local"]["models"]
        self.assertEqual([m["id"] for m in models], ["q38"])


def _bash_major():
    """bash's major version, 0 without bash; aliases are read through BASH_ALIASES, bash 4 on
    (WSL's distributions have 5; macOS's /bin/bash is 3.2)"""
    if not shutil.which("bash"):
        return 0
    out = subprocess.run(["bash", "-c", "echo ${BASH_VERSINFO[0]}"], capture_output=True, text=True, timeout=30).stdout
    return int(out.strip() or 0)


@unittest.skipUnless(os.name != "nt" and _bash_major() >= 4, "WSL's side: bash 4 or later")
class WslFind(unittest.TestCase):
    def test_an_alias_to_an_installed_program_counts(self):
        with tempfile.TemporaryDirectory() as home:
            prog = os.path.join(home, ".claude", "local", "claude")
            os.makedirs(os.path.dirname(prog))
            with open(prog, "w") as f:
                f.write("#!/bin/sh\n")
            os.chmod(prog, 0o755)
            script = "alias claude='~/.claude/local/claude --x'; alias codex='/nonexistent/codex'; " + agents._WSL_FIND
            out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30,
                                 env={"HOME": home, "PATH": "/usr/bin:/bin"}).stdout
        self.assertIn("COLI_AGENT claude=%s\n" % prog, out)
        self.assertNotIn("COLI_AGENT codex", out)
        self.assertIn("COLI_HOME=%s\n" % home, out)


@unittest.skipIf(os.name == "nt", "macOS's side: POSIX paths and file modes")
class MacHost(unittest.TestCase):
    """the UI on macOS: agents from the login shell's PATH, opened in Terminal through a
    .command script; the shell and `open` are stand-ins, HOME a temporary directory"""
    def setUp(self):
        self.home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.home, True)
        self.folder = os.path.join(self.home, "progetto")
        os.makedirs(self.folder)
        self.bin = os.path.join(self.home, ".local", "bin")
        os.makedirs(self.bin)
        self.claude = os.path.join(self.bin, "claude")
        with open(self.claude, "w") as f:
            f.write("#!/bin/sh\n")
        os.chmod(self.claude, 0o755)
        self.opened = []
        agents._cache.update(t=0.0, v=None)
        agents._last_launch[0] = 0.0
        shell_out = ("COLI_AGENT claude=%s\nCOLI_AGENT pi=/nonexistent/pi\nalias opencode=x\n"
                     "COLI_PATH=/login/bin:/usr/bin\n" % self.claude)

        def opened(cmd, **kw):
            self.opened.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "", "")

        patches = [mock.patch.object(agents, "ON_WIN", False), mock.patch.object(agents, "ON_MAC", True),
                   mock.patch.dict(os.environ, {"HOME": self.home, "PATH": self.folder, "SHELL": "/bin/zsh"}),
                   mock.patch.object(agents, "_MAC_DIRS", ()),
                   mock.patch.object(agents, "_run", lambda cmd, timeout=20: shell_out if cmd[1:2] == ["-lic"] else ""),
                   mock.patch.object(agents, "_models", lambda backend, key="": {"q38": 65536}),
                   mock.patch.object(agents.subprocess, "run", opened)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_agents_found_on_the_login_shells_path(self):
        info = agents.detect(force=True)
        by = {a["id"]: a for a in info["agents"]}
        self.assertEqual((by["claude"]["installed"], by["claude"]["where"], by["claude"]["path"]), (True, "mac", self.claude))
        self.assertFalse(by["pi"]["installed"], "a program that is not there")
        self.assertFalse(by["opencode"]["installed"], "an alias line is not a path")
        self.assertEqual(info["mac"], {"home": self.home})
        self.assertEqual(agents._cache["mac_path"], "/login/bin:/usr/bin")

    def test_finds_local_install_when_login_shell_prints_nothing(self):
        with mock.patch.object(agents, "_run", return_value=""), mock.patch.object(agents, "_MAC_DIRS", ("~/.local/bin",)):
            found, path = agents._detect_mac()
        self.assertEqual(found, {"claude": self.claude})
        self.assertIsNone(path)

    def test_claude_opens_in_terminal_in_the_folder(self):
        ok, msg = agents.launch("claude", "q38", "~/progetto", "", "http://127.0.0.1:8000", "http://127.0.0.1:18790")
        self.assertTrue(ok, msg)
        script = os.path.join(self.home, ".cache", "colibri-agents", "claude.command")
        self.assertEqual(self.opened, [["open", "-a", "Terminal", script]])
        with open(script) as f:
            text = f.read()
        self.assertIn("cd '%s' || exit 1" % os.path.realpath(self.folder), text)
        self.assertIn("export PATH='%s':'/login/bin:/usr/bin'" % self.bin, text)
        self.assertIn("export ANTHROPIC_BASE_URL='http://127.0.0.1:8000'", text)
        self.assertEqual(os.stat(script).st_mode & 0o777, 0o700)

    def _opencode(self, version):
        prog = os.path.join(self.bin, "opencode")
        with open(prog, "w") as f:
            f.write("#!/bin/sh\n")
        os.chmod(prog, 0o755)
        found = "COLI_AGENT opencode=%s\nCOLI_PATH=/usr/bin\n" % prog
        run = lambda cmd, timeout=20: found if cmd[1:2] == ["-lic"] else (version if cmd[1:] == ["--version"] else "")
        with mock.patch.object(agents, "_run", run):
            agents._cache.update(t=0.0, v=None)
            ok, msg = agents.launch("opencode", "q38", self.folder, "", "http://127.0.0.1:8000", "http://127.0.0.1:18790")
        self.assertTrue(ok, msg)
        with open(os.path.join(self.home, ".cache", "colibri-agents", "opencode.command")) as f:
            return f.read().splitlines()[-2]

    def test_opencode_2_gets_a_private_server_and_its_model_from_the_config(self):
        # opencode 2 has no -m on its main command; its background service never sees the env
        self.assertTrue(self._opencode("opencode v2.4.4\n").endswith("/opencode' '--standalone'"))

    def test_opencode_1_keeps_the_model_flag(self):
        self.assertTrue(self._opencode("1.14.2\n").endswith("/opencode' '-m' 'colibri-ui/q38'"))

    def test_a_windows_path_or_a_missing_folder_is_refused(self):
        ok, msg = agents.launch("claude", "q38", "C:\\Users\\u", "", "http://127.0.0.1:8000", "http://127.0.0.1:18790")
        self.assertFalse(ok)
        self.assertIn("/Users/nome/progetto", msg)
        ok, msg = agents.launch("claude", "q38", "/nonexistent/dir", "", "http://127.0.0.1:8000", "http://127.0.0.1:18790")
        self.assertFalse(ok)
        self.assertIn("non esiste", msg)
        self.assertEqual(self.opened, [])


if __name__ == "__main__":
    unittest.main()
