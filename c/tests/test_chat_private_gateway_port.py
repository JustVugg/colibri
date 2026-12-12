"""coli chat / coli tui start their private gateway on a free port (#3373).

It used to be the hard-coded :8000: with another coli serve there (an image model, one
still loading, one wanting a key) the loading probe attached to that server. Now the
gateway gets a port nothing listens on, only that port is probed, and only a server
reporting the model id asked for counts as up.
"""
import importlib.util
import json
import shutil
import sys
import tempfile
import types
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
loader = SourceFileLoader("coli_private_gateway_port", str(HERE / "coli"))
spec = importlib.util.spec_from_loader(loader.name, loader)
coli = importlib.util.module_from_spec(spec)
loader.exec_module(coli)
from family_registry import default_model_id  # noqa: E402


class Quiet:
    def __init__(self, *_a, **_k): pass
    def start(self): pass
    def stop(self): pass


class PrivateGatewayPort(unittest.TestCase):
    def launch(self, command, on_8000):
        model = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, model, ignore_errors=True)
        (Path(model) / "config.json").write_text(json.dumps({"model_type": "inkling"}))
        model_id = default_model_id(coli.resolve_model(model))
        launched, probed = {}, []

        class FakeProc:
            def __init__(self, cmd, **_kw): launched["cmd"] = cmd
            def poll(self): return None
            def terminate(self): pass
            def wait(self, timeout=None): return 0
            def kill(self): pass

        # `on_8000` is what the default address answers (an image model, or nothing yet
        # from a serve still loading); the private port first answers with another
        # server's id (someone took the port), then with ours.
        private_answers = iter(["qwen-image-colibri", model_id])

        def probe(base, api_key=None, timeout=1.5):
            probed.append(base)
            return on_8000 if base.endswith(":8000") else next(private_answers)

        args = types.SimpleNamespace(model=model, cap=None, ngen=256, api_key=None,
                                     no_attach=False, attach=None)
        with mock.patch.object(coli, "need_model"), \
             mock.patch.object(coli, "banner"), \
             mock.patch.object(coli, "engine_for", return_value="/stub/inkling"), \
             mock.patch.object(coli, "env_for_engine", return_value={}), \
             mock.patch.object(coli, "server_probe", side_effect=probe), \
             mock.patch.object(coli, "server_model_entry",
                               return_value={"capabilities": ["image_generation"]}), \
             mock.patch.object(coli, "tui_binary", return_value=sys.executable), \
             mock.patch.object(coli, "chat_attached") as chat, \
             mock.patch.object(coli, "run_tui", return_value=0) as tui, \
             mock.patch.object(coli, "Spinner", Quiet), \
             mock.patch.object(coli.time, "sleep"), \
             mock.patch("builtins.print"), \
             mock.patch("subprocess.Popen", FakeProc):
            try:
                getattr(coli, command)(args)
            except SystemExit as stop:
                self.assertIn(stop.code, (None, 0))
        cmd = launched["cmd"]
        port = cmd[cmd.index("--port") + 1]
        self.assertNotEqual(port, "8000")
        private = f"http://127.0.0.1:{port}"
        # after the launch only the private port is probed, until it reports our model
        self.assertEqual(probed[probed.index(private):], [private, private])
        return args, private, model_id, chat, tui

    def test_chat_attaches_only_to_its_own_gateway(self):
        args, private, model_id, chat, _ = self.launch("cmd_chat", "qwen-image-colibri")
        chat.assert_called_once_with(args, private, model_id)

    def test_tui_attaches_only_to_its_own_gateway(self):
        _, private, _, chat, tui = self.launch("cmd_tui", None)
        tui.assert_called_once()
        self.assertEqual(tui.call_args.args[1], private)
        chat.assert_not_called()

    def test_free_local_port_is_bindable(self):
        import socket
        port = coli.free_local_port()
        self.assertNotEqual(port, 8000)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))


if __name__ == "__main__":
    unittest.main()
