"""A server in a Windows console turns the console's QuickEdit off while it runs (#3164).

With QuickEdit a click in the console starts a selection, and every program writing to the
console waits until it ends: the gateway and the chat UI log a line a request, so the chat page
stopped at its next poll and its chat request was never sent. These tests drive the helper with
a fake kernel32: the mode it sets, the mode it puts back at exit, and the cases it leaves alone.
"""
import atexit
import ctypes
import importlib.util
import pathlib
import unittest
from importlib.machinery import SourceFileLoader
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parents[1]
loader = SourceFileLoader("coli_console_quickedit_test", str(HERE / "coli"))
spec = importlib.util.spec_from_loader(loader.name, loader)
cli = importlib.util.module_from_spec(spec)
loader.exec_module(cli)

QUICK_EDIT, EXTENDED = 0x0040, 0x0080


class Fn:
    """a kernel32 entry point: argtypes/restype settable, calls forwarded"""

    def __init__(self, impl):
        self.impl = impl

    def __call__(self, *args):
        return self.impl(*args)


class FakeKernel32:
    def __init__(self, mode, console=True):
        self.mode, self.console, self.sets = mode, console, []
        self.CreateFileW = Fn(self._create)
        self.GetConsoleMode = Fn(self._get)
        self.SetConsoleMode = Fn(self._set)

    def _create(self, name, *rest):
        assert name == "CONIN$"
        return 7 if self.console else ctypes.c_void_p(-1).value

    def _get(self, h, out):
        out._obj.value = self.mode
        return 1

    def _set(self, h, mode):
        self.sets.append(mode)
        self.mode = mode
        return 1


class ConsoleQuickEditTests(unittest.TestCase):
    def run_helper(self, k32):
        registered = []
        with mock.patch.object(cli.sys, "platform", "win32"), \
             mock.patch.object(ctypes, "WinDLL", lambda *a, **k: k32, create=True), \
             mock.patch.object(atexit, "register", lambda fn, *a: registered.append((fn, a))), \
             mock.patch("builtins.print"):
            cli.console_quickedit_off()
        return registered

    def test_quickedit_turned_off_and_restored_at_exit(self):
        k32 = FakeKernel32(0x1F7)                     # conhost's default: QuickEdit on
        registered = self.run_helper(k32)
        self.assertEqual(k32.sets, [(0x1F7 | EXTENDED) & ~QUICK_EDIT])
        self.assertFalse(k32.mode & QUICK_EDIT)
        self.assertEqual(len(registered), 1)
        fn, args = registered[0]
        fn(*args)                                     # what atexit runs
        self.assertEqual(k32.mode, 0x1F7)

    def test_quickedit_already_off_is_left_alone(self):
        k32 = FakeKernel32(0x1B7)
        self.assertEqual(self.run_helper(k32), [])
        self.assertEqual(k32.sets, [])

    def test_no_console_is_left_alone(self):
        k32 = FakeKernel32(0x1F7, console=False)
        self.assertEqual(self.run_helper(k32), [])
        self.assertEqual(k32.sets, [])

    def test_other_platforms_do_nothing(self):
        with mock.patch.object(cli.sys, "platform", "linux"), \
             mock.patch.object(ctypes, "WinDLL", side_effect=AssertionError("touched"), create=True):
            cli.console_quickedit_off()

    def test_servers_call_it(self):
        src = (HERE / "coli").read_text(encoding="utf-8")
        for fn in ("def cmd_serve(a):", "def cmd_ui(a):"):
            body = src.split(fn, 1)[1].split("\ndef ", 1)[0]
            self.assertIn("console_quickedit_off()", body, fn)


if __name__ == "__main__":
    unittest.main()
