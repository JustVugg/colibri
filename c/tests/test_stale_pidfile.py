"""coli stop / coli start do not trust a pidfile whose PID was reused (#3383).

The pidfile outlives a serve killed with SIGKILL or by the OOM killer. A process that
later gets the same PID started after the pidfile was written, so it cannot be the serve
that wrote it: `coli stop` must not kill it, `coli start` / status must not report it as
a running server. Real processes, on every platform (Windows reads the creation time).
"""
import contextlib
import importlib.machinery
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

C_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(C_DIR))
import setup_flow  # noqa: E402

loader = importlib.machinery.SourceFileLoader("coli_stale_pidfile", str(C_DIR / "coli"))
spec = importlib.util.spec_from_loader(loader.name, loader)
coli = importlib.util.module_from_spec(spec)
loader.exec_module(coli)


class StalePidfile(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.pidfile = os.path.join(tmp.name, "coli-serve-9123.pid")
        self.process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(self.process.wait, 10)
        self.addCleanup(self.process.kill)

    def write_pidfile(self, age):
        """the pidfile naming the process, as written `age` seconds ago"""
        Path(self.pidfile).write_text(f"{self.process.pid} /models/a\n")
        then = time.time() - age
        os.utime(self.pidfile, (then, then))

    def test_start_time_is_read_here(self):
        started = setup_flow._process_start_time(self.process.pid)
        self.assertIsNotNone(started)
        self.assertLess(abs(started - time.time()), 30)

    def test_a_pidfile_written_after_the_start_names_its_serve(self):
        self.write_pidfile(age=0)
        self.assertFalse(setup_flow.pidfile_outlived_its_serve(self.pidfile, self.process.pid))

    def test_a_process_started_after_the_pidfile_is_not_its_serve(self):
        self.write_pidfile(age=600)
        self.assertTrue(setup_flow.pidfile_outlived_its_serve(self.pidfile, self.process.pid))

    def test_status_does_not_call_a_reused_pid_loading(self):
        cfg = {"port": 9123, "host": "127.0.0.1"}
        with mock.patch.object(setup_flow, "serve_pidfile", return_value=self.pidfile), \
             mock.patch.object(setup_flow, "_get_json", return_value=(None, None)):
            self.write_pidfile(age=600)
            status = setup_flow.server_status(cfg)
            self.assertEqual((status["state"], status["pid"]), ("stopped", None))
            self.write_pidfile(age=0)
            status = setup_flow.server_status(cfg)
            self.assertEqual((status["state"], status["pid"]), ("loading", self.process.pid))

    def stop(self, dry_run):
        out = io.StringIO()
        with mock.patch.object(coli, "banner"), \
             mock.patch.object(coli, "serve_pidfile", return_value=self.pidfile), \
             mock.patch.object(coli, "_stop_proc_table", return_value=[]), \
             contextlib.redirect_stdout(out):
            coli.cmd_stop(types.SimpleNamespace(port=9123, dry_run=dry_run))
        return out.getvalue()

    def test_stop_leaves_a_reused_pid_alone_and_drops_the_pidfile(self):
        self.write_pidfile(age=600)
        said = self.stop(dry_run=False)
        self.assertIn("nothing running", said)
        self.assertNotIn(f"stopping {self.process.pid}", said)
        self.assertIsNone(self.process.poll(), "coli stop killed a process that reused the PID")
        self.assertFalse(os.path.exists(self.pidfile))

    def test_stop_still_targets_the_serve_that_wrote_the_pidfile(self):
        self.write_pidfile(age=0)
        said = self.stop(dry_run=True)
        self.assertIn(f"would stop {self.process.pid}: coli serve (pidfile, port 9123)", said)


if __name__ == "__main__":
    unittest.main()
