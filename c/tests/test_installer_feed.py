"""Exercise the installers with a tiny terminal and offline release downloads."""
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "c"))
import setup_components as sc  # noqa: E402


class InstallerFeed(unittest.TestCase):
    def test_default_reinstall_clears_trial_feed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            home, feed = root / "home", root / "trial feed"
            feed.mkdir()
            (feed / sc.INDEX_NAME).write_text("{}")
            (feed / (sc.INDEX_NAME + ".sig")).write_text("fixture")
            env = dict(os.environ, COLI_SETUP_HOME=str(home), COLIBRI_HOME=str(home),
                       HOME=str(root), COLIBRI_NO_LAUNCH="1", FIXTURE=str(feed))
            env.pop("COLIBRI_FEED", None)
            if sys.platform == "win32":
                target = "windows-x86_64"
                archive = feed / "terminal.zip"
                with zipfile.ZipFile(archive, "w") as z:
                    z.writestr("terminal/bin/colibri.cmd", "@exit /b 0\r\n")
                env["INSTALLER"] = str(ROOT / "install.ps1")
                command = [shutil.which("pwsh") or "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                           "function Invoke-WebRequest($Uri,$OutFile,$Headers,[switch]$UseBasicParsing) { "
                           "Copy-Item (Join-Path $env:FIXTURE ($Uri.Split('/')[-1])) $OutFile }; "
                           "& ([scriptblock]::Create((Get-Content -Raw -LiteralPath $env:INSTALLER))) -NoShortcuts -NoLaunch"]
            else:
                os_name = "macos" if sys.platform == "darwin" else "linux"
                arch = platform.machine()
                if arch == "arm64" and os_name == "linux":
                    arch = "aarch64"
                target = f"{os_name}-{arch}"
                if target not in ("macos-arm64", "linux-x86_64", "linux-aarch64"):
                    self.skipTest("unsupported terminal platform")
                archive = feed / "terminal.tar.gz"
                terminal = root / "colibri"
                terminal.write_text("#!/bin/sh\nexit 0\n")
                terminal.chmod(0o755)
                with tarfile.open(archive, "w:gz") as tar:
                    tar.add(terminal, "terminal/bin/colibri")
                curl = root / "curl"
                curl.write_text('#!/bin/sh\nwhile [ "$#" -gt 0 ] && [ "$1" != -o ]; do shift; done\ncp "$FIXTURE/${3##*/}" "$2"\n')
                curl.chmod(0o755)
                env["PATH"] = str(root) + os.pathsep + env["PATH"]
                command = ["sh", str(ROOT / "install.sh")]
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            (feed / "colibri-terminals.txt").write_bytes(f"{target} {archive.name} {digest}\n".encode())

            def install(**extra):
                subprocess.run(command, cwd=root, env=dict(env, **extra), check=True,
                               stdout=subprocess.PIPE, timeout=30)

            with patch.dict(os.environ, env, clear=True):
                install(COLIBRI_FEED=feed.name)
                saved = sc.feed_location("latest")
                install(COLIBRI_FEED="https://example.invalid/trial")
                self.assertEqual(sc.feed_location("latest"), ["https://example.invalid/trial"])
                install()
                self.assertEqual(sc.feed_location("latest"),
                                 [f"{sc.RELEASE_DOWNLOAD}/latest/download/{sc.INDEX_NAME}"])
                # the folder as an absolute path: MSYS2's Python names it with "/", the installer saves it with "\\"
                self.assertEqual(len(saved), 1)
                self.assertTrue(Path(saved[0]).is_absolute(), saved)
                self.assertTrue(Path(saved[0]).samefile(feed), saved)
