"""CLI, parser, preflight and wiring tests for `coli gateway` (S4).

Uses only temp fixtures and mocks: no real models, weights, GPU or network.
"""

import contextlib
import dataclasses
import importlib.machinery
import importlib.util
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

C_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(C_DIR))

import model_backend
import model_gateway
import model_manager
import model_registry
from model_manager import ModelSupervisor
from model_registry import ModelRegistry, ModelSpec

COLI = C_DIR / "coli"
_loader = importlib.machinery.SourceFileLoader(
    "coli_model_manager_cli", str(COLI))
_spec = importlib.util.spec_from_loader(_loader.name, _loader)
coli = importlib.util.module_from_spec(_spec)
_loader.exec_module(coli)


def make_model_dir(path, model_type="qwen3_5_moe_text", complete=True,
                   write_gguf=False, write_gguf_target=True):
    os.makedirs(path, exist_ok=True)
    config = {
        "model_type": model_type,
        "num_hidden_layers": 40,
        "hidden_size": 2048,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "vocab_size": 151936,
        "num_experts": 256,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
    }
    with open(os.path.join(path, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f)
    # Real manifest is .colibri-download.json (setup_download.MANIFEST).
    # Missing manifest defaults to complete; write one only for incomplete tests.
    if not complete:
        with open(os.path.join(path, ".colibri-download.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"complete": False, "files": []}, f)
    if write_gguf:
        with open(os.path.join(path, "gguf.json"), "w", encoding="utf-8") as f:
            json.dump({"gguf": "model.gguf"}, f)
        if write_gguf_target:
            with open(os.path.join(path, "model.gguf"), "w",
                      encoding="utf-8") as f:
                f.write("fake")


def gateway_args(**overrides):
    values = dict(
        cmd="gateway",
        config="",
        models_dir=[],
        host="127.0.0.1",
        port=8000,
        api_key=None,
        idle_timeout=600.0,
        max_queue=8,
        queue_timeout=300.0,
        load_timeout=900.0,
        drain_timeout=45.0,
        log_dir=None,
        allowed_host=[],
        cors_origin=None,
    )
    values.update(overrides)
    return types.SimpleNamespace(**values)


class FakeGatewayServer:
    def __init__(self, address=("127.0.0.1", 8123), serve_exc=None):
        self.server_address = address
        self.serve_exc = serve_exc
        self.serve_calls = 0
        self.shutdown_calls = 0
        self.close_calls = 0

    def serve_forever(self, poll_interval=0.2):
        self.serve_calls += 1
        if self.serve_exc is not None:
            raise self.serve_exc

    def shutdown(self):
        self.shutdown_calls += 1

    def server_close(self):
        self.close_calls += 1


class BlockingGatewayServer:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.shutdown_calls = 0
        self.close_calls = 0

    def serve_forever(self, poll_interval=0.2):
        self.started.set()
        self.release.wait(3.0)

    def shutdown(self):
        self.shutdown_calls += 1
        self.release.set()

    def server_close(self):
        self.close_calls += 1


class FakeSupervisor:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.shutdown_calls = 0

    def shutdown(self):
        self.shutdown_calls += 1


class GatewayParserTest(unittest.TestCase):
    def test_gateway_help_lists_all_options(self):
        result = subprocess.run(
            [sys.executable, str(COLI), "gateway", "--help"],
            capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        for token in ("--config", "--models-dir", "--host", "--port",
                      "--api-key", "--idle-timeout", "--max-queue",
                      "--queue-timeout", "--load-timeout", "--drain-timeout",
                      "--log-dir", "--allowed-host", "--cors-origin"):
            self.assertIn(token, result.stdout)

    def test_gateway_parse_defaults_and_explicit_flags(self):
        with mock.patch.dict(os.environ, {"COLI_API_KEY": "env-key",
                                          "COLI_POLICY": "bad-policy"},
                             clear=True):
            ns = coli.parse_cli_args(["gateway", "--config", "cfg.json"])
        self.assertEqual(ns.cmd, "gateway")
        self.assertEqual(ns.config, "cfg.json")
        self.assertEqual(ns.models_dir, [])
        self.assertEqual(ns.host, "127.0.0.1")
        self.assertEqual(ns.port, 8000)
        self.assertEqual(ns.api_key, "env-key")
        self.assertEqual(ns.idle_timeout, 600.0)
        self.assertEqual(ns.max_queue, 8)
        self.assertEqual(ns.queue_timeout, 300.0)
        self.assertEqual(ns.load_timeout, 900.0)
        self.assertEqual(ns.drain_timeout, 45.0)
        self.assertIsNone(ns.log_dir)
        self.assertEqual(ns.policy, "quality")

        with mock.patch.dict(os.environ, {"COLI_API_KEY": "env-key",
                                          "COLI_IDLE_TIMEOUT": "0",
                                          "COLI_MAX_QUEUE": "99"},
                             clear=True):
            ns2 = coli.parse_cli_args([
                "gateway", "--config", "cfg.json",
                "--models-dir", "/m1", "--models-dir", "/m2",
                "--host", "127.0.0.1", "--port", "9001",
                "--api-key", "flag-key", "--idle-timeout", "0",
                "--max-queue", "2", "--queue-timeout", "12.5",
                "--load-timeout", "60", "--drain-timeout", "7",
                "--log-dir", "/logs",
                "--allowed-host", "gateway.internal",
                "--cors-origin", "https://app.example",
            ])
        self.assertEqual(ns2.models_dir, ["/m1", "/m2"])
        self.assertEqual(ns2.port, 9001)
        self.assertEqual(ns2.api_key, "flag-key")
        self.assertEqual(ns2.idle_timeout, 0.0)
        self.assertEqual(ns2.max_queue, 2)
        self.assertEqual(ns2.queue_timeout, 12.5)
        self.assertEqual(ns2.load_timeout, 60.0)
        self.assertEqual(ns2.drain_timeout, 7.0)
        self.assertEqual(ns2.log_dir, "/logs")
        self.assertEqual(ns2.allowed_host, ["gateway.internal"])
        self.assertEqual(ns2.cors_origin, ["https://app.example"])

    def test_gateway_env_defaults_and_malformed_env(self):
        env = {
            "COLI_MAX_QUEUE": "3",
            "COLI_QUEUE_TIMEOUT": "12.5",
            "COLI_IDLE_TIMEOUT": "0",
            "COLI_LOAD_TIMEOUT": "77",
            "COLI_DRAIN_TIMEOUT": "8",
            "COLI_POLICY": "not-a-policy",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            ns = coli.parse_cli_args(["gateway", "--config", "cfg.json"])
        self.assertEqual(ns.max_queue, 3)
        self.assertEqual(ns.queue_timeout, 12.5)
        self.assertEqual(ns.idle_timeout, 0.0)
        self.assertEqual(ns.load_timeout, 77.0)
        self.assertEqual(ns.drain_timeout, 8.0)

        for name, value in (("COLI_MAX_QUEUE", "bad"),
                            ("COLI_LOAD_TIMEOUT", "nope")):
            with self.subTest(name=name), \
                    mock.patch.dict(os.environ, {name: value}, clear=True):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    with self.assertRaises(SystemExit) as ctx:
                        coli.parse_cli_args(["gateway", "--config", "cfg.json"])
                self.assertEqual(ctx.exception.code, 2)
                self.assertIn(name, stderr.getvalue())

    def test_gateway_requires_config(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as ctx:
                    coli.parse_cli_args(["gateway"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("--config", stderr.getvalue())

    def test_gateway_stop_signal_handlers_set_event_and_restore(self):
        stop = threading.Event()
        calls = []

        def fake_signal(sig, handler):
            calls.append((sig, handler))
            return ("old", sig)

        with mock.patch.object(coli.signal, "signal",
                               side_effect=fake_signal):
            restore = coli._install_gateway_stop_signals(stop)
            installed = {sig: handler for sig, handler in calls
                         if callable(handler)}
            self.assertIn(signal.SIGTERM, installed)
            if hasattr(signal, "SIGBREAK"):
                self.assertIn(signal.SIGBREAK, installed)
            self.assertFalse(stop.is_set())
            installed[signal.SIGTERM](None, None)
            self.assertTrue(stop.is_set())
            before = len(calls)
            restore()
        restores = calls[before:]
        self.assertTrue(restores)
        for sig, handler in restores:
            self.assertEqual(handler, ("old", sig))

    def test_serve_gateway_stops_on_event_and_keyboard_interrupt(self):
        stop = threading.Event()
        server = BlockingGatewayServer()
        timer = threading.Timer(0.05, stop.set)
        timer.daemon = True
        timer.start()
        started = time.monotonic()
        coli._serve_gateway(server, stop)
        timer.cancel()
        self.assertLess(time.monotonic() - started, 2.0)
        self.assertTrue(server.started.is_set())
        self.assertGreaterEqual(server.shutdown_calls, 1)
        self.assertEqual(server.close_calls, 1)

        server2 = FakeGatewayServer(serve_exc=KeyboardInterrupt())
        coli._serve_gateway(server2, threading.Event())
        self.assertGreaterEqual(server2.shutdown_calls, 1)
        self.assertEqual(server2.close_calls, 1)


class PreflightTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="gateway_preflight_")
        self.addCleanup(shutil.rmtree, self.root, True)
        self.model_path = os.path.join(self.root, "models", "model-a")
        make_model_dir(self.model_path)
        self.config_path = os.path.join(self.root, "registry.json")
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump({"models": [{
                "id": "model-a",
                "path": self.model_path,
                "enabled": True,
                "context": 8192,
            }]}, f)
        self.registry = model_registry.load_config(
            self.config_path, roots=(self.root,))
        self.spec = self.registry.get("model-a")

    def test_preflight_success_and_engine_artifact(self):
        seen = []

        def engine_exists(artifact):
            seen.append(artifact)
            return True

        self.assertIs(self.registry.preflight(self.spec,
                                              engine_exists=engine_exists),
                      self.spec)
        self.assertEqual(seen, ["qwen36"])
        self.assertIs(self.registry.preflight("model-a",
                                              engine_exists=lambda a: True),
                      self.spec)
        with self.assertRaises(ValueError):
            self.registry.preflight("missing")

    def test_preflight_rechecks_markers_manifest_gguf(self):
        with open(os.path.join(self.model_path, ".colibri-download.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"complete": False, "files": []}, f)
        with self.assertRaises(ValueError) as ctx:
            self.registry.preflight(self.spec)
        self.assertIn("incomplete", str(ctx.exception))
        with open(os.path.join(self.model_path, ".colibri-download.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"complete": True, "files": []}, f)

        with open(os.path.join(self.model_path, "gguf.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"gguf": "missing.gguf"}, f)
        with self.assertRaises(ValueError) as ctx:
            self.registry.preflight(self.spec)
        self.assertIn("points to missing file", str(ctx.exception))
        os.unlink(os.path.join(self.model_path, "gguf.json"))

        os.unlink(os.path.join(self.model_path, "config.json"))
        with self.assertRaises(ValueError) as ctx:
            self.registry.preflight(self.spec)
        self.assertIn("no recognized marker file", str(ctx.exception))

    def test_preflight_family_context_engine_and_root_checks(self):
        with self.assertRaises(ValueError) as ctx:
            self.registry.preflight(dataclasses.replace(
                self.spec, family_id="other"))
        self.assertIn("family changed", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            self.registry.preflight(dataclasses.replace(
                self.spec, context=999999, max_context=999999))
        self.assertIn("exceeds family maximum", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            self.registry.preflight(dataclasses.replace(
                self.spec, context=8192, max_context=4096))
        self.assertIn("max_context", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            self.registry.preflight(self.spec,
                                    engine_exists=lambda artifact: False)
        self.assertIn("engine artifact 'qwen36'", str(ctx.exception))

        def broken_engine(artifact):
            raise RuntimeError("resolver failed")

        with self.assertRaises(ValueError) as ctx:
            self.registry.preflight(self.spec,
                                    engine_exists=broken_engine)
        self.assertIn("cannot verify engine artifact", str(ctx.exception))

        other = tempfile.mkdtemp(prefix="gateway_other_")
        self.addCleanup(shutil.rmtree, other, True)
        other_model = os.path.join(other, "model-x")
        make_model_dir(other_model)
        with self.assertRaises(ValueError) as ctx:
            model_registry.preflight_spec(
                dataclasses.replace(self.spec, path=other_model),
                roots=(self.root,))
        self.assertIn("not within any configured root", str(ctx.exception))

        disabled = dataclasses.replace(self.spec, enabled=False)
        with self.assertRaises(ValueError) as ctx:
            self.registry.preflight(disabled)
        self.assertIn("disabled", str(ctx.exception))

    def test_cli_preflight_closure_checks_engine_for_path(self):
        preflight = coli._gateway_preflight(self.registry)
        engine = os.path.join(self.root, "qwen36")
        with open(engine, "w", encoding="utf-8") as f:
            f.write("")
        with mock.patch.object(coli, "engine_for",
                               return_value=engine) as resolve:
            preflight(self.spec)
        resolve.assert_called_once_with(self.spec.path)
        with mock.patch.object(coli, "engine_for",
                               return_value=os.path.join(self.root, "missing")):
            with self.assertRaises(ValueError) as ctx:
                preflight(self.spec)
        self.assertIn("engine artifact 'qwen36'", str(ctx.exception))


class GatewayWiringTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="gateway_wiring_")
        self.addCleanup(shutil.rmtree, self.root, True)
        self.model_path = os.path.join(self.root, "models", "model-a")
        make_model_dir(self.model_path)
        self.config_path = os.path.join(self.root, "registry.json")
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump({"models": [{
                "id": "model-a",
                "path": self.model_path,
                "enabled": True,
                "context": 8192,
            }]}, f)
        self.registry = model_registry.load_config(
            self.config_path, roots=(self.root,))
        self.spec = self.registry.get("model-a")
        self.engine_path = os.path.join(self.root, "qwen36")
        with open(self.engine_path, "w", encoding="utf-8") as f:
            f.write("")

    def _run_wired(self, args, server=None):
        server = server or FakeGatewayServer()
        captured = {}

        def fake_factory(**kwargs):
            captured["factory_kwargs"] = kwargs
            return "FACTORY"

        def fake_supervisor(*pargs, **kwargs):
            supervisor = FakeSupervisor(*pargs, **kwargs)
            captured["supervisor"] = supervisor
            return supervisor

        with mock.patch.object(model_registry, "load_config",
                               return_value=self.registry) as load, \
                mock.patch.object(model_backend, "ServeBackendFactory",
                                  side_effect=fake_factory), \
                mock.patch.object(model_manager, "ModelSupervisor",
                                  side_effect=fake_supervisor), \
                mock.patch.object(model_gateway, "create_gateway_server",
                                  return_value=server) as create, \
                mock.patch.object(coli, "engine_for",
                                  return_value=self.engine_path), \
                mock.patch("builtins.print"):
            result = coli.cmd_gateway(args)
        captured["load"] = load
        captured["create"] = create
        captured["server"] = server
        return result, captured

    def test_cmd_gateway_wires_registry_factory_supervisor_and_server(self):
        log_dir = os.path.join(self.root, "logs")
        args = gateway_args(
            config=self.config_path,
            models_dir=[self.root],
            host="127.0.0.1",
            port=8123,
            api_key="edge-key",
            idle_timeout=0.0,
            max_queue=2,
            queue_timeout=9.0,
            load_timeout=11.0,
            drain_timeout=4.0,
            log_dir=log_dir,
        )
        result, captured = self._run_wired(args)
        self.assertEqual(result, 0)

        load = captured["load"]
        load.assert_called_once()
        self.assertEqual(load.call_args.args[0], os.path.abspath(self.config_path))
        self.assertEqual(load.call_args.kwargs["roots"], (self.root,))
        self.assertEqual(captured["factory_kwargs"], {"log_dir": log_dir})

        supervisor = captured["supervisor"]
        self.assertIs(supervisor.args[0], self.registry)
        self.assertEqual(supervisor.args[1], "FACTORY")
        kwargs = supervisor.kwargs
        self.assertEqual(kwargs["idle_timeout"], 0.0)
        self.assertEqual(kwargs["max_queue"], 2)
        self.assertEqual(kwargs["queue_timeout"], 9.0)
        self.assertEqual(kwargs["load_timeout"], 11.0)
        self.assertEqual(kwargs["drain_timeout"], 4.0)
        self.assertTrue(callable(kwargs["preflight"]))
        with mock.patch.object(coli, "engine_for",
                               return_value=self.engine_path):
            kwargs["preflight"](self.spec)

        create = captured["create"]
        self.assertIs(create.call_args.args[0], self.registry)
        self.assertIs(create.call_args.args[1], supervisor)
        self.assertEqual(create.call_args.kwargs["host"], "127.0.0.1")
        self.assertEqual(create.call_args.kwargs["port"], 8123)
        self.assertEqual(create.call_args.kwargs["api_key"], "edge-key")
        self.assertEqual(create.call_args.kwargs["allowed_hosts"], ())
        self.assertIsNone(create.call_args.kwargs["cors_origins"])

        server = captured["server"]
        self.assertEqual(server.serve_calls, 1)
        self.assertGreaterEqual(server.shutdown_calls, 1)
        self.assertEqual(server.close_calls, 1)

    def test_cmd_gateway_default_models_dir_is_cwd(self):
        args = gateway_args(config=self.config_path, models_dir=[])
        with mock.patch("os.getcwd", return_value="/placeholder/cwd"):
            result, captured = self._run_wired(args)
        self.assertEqual(result, 0)
        self.assertEqual(
            captured["load"].call_args.kwargs["roots"],
            ("/placeholder/cwd",))

    def test_cmd_gateway_keyboard_interrupt_clean_shutdown(self):
        server = FakeGatewayServer(serve_exc=KeyboardInterrupt())
        result, captured = self._run_wired(
            gateway_args(config=self.config_path, models_dir=[self.root]),
            server=server)
        self.assertEqual(result, 0)
        self.assertGreaterEqual(server.shutdown_calls, 1)
        self.assertEqual(server.close_calls, 1)

    def test_cmd_gateway_failures_happen_before_serving(self):
        # Missing config file.
        with mock.patch.object(model_registry, "load_config") as load:
            with self.assertRaises(SystemExit) as ctx:
                coli.cmd_gateway(gateway_args(
                    config=os.path.join(self.root, "missing.json")))
            load.assert_not_called()
        self.assertIn("gateway config not found", str(ctx.exception))

        # Non-loopback bind without a key is refused before loading config.
        with mock.patch.object(model_registry, "load_config") as load:
            with self.assertRaises(SystemExit) as ctx:
                coli.cmd_gateway(gateway_args(
                    config=self.config_path, host="0.0.0.0", api_key=None))
            load.assert_not_called()
        self.assertIn("refusing to bind", str(ctx.exception))

        # Invalid numeric options are refused before loading config.
        for bad in ({"port": -1}, {"max_queue": 0}, {"queue_timeout": 0},
                    {"load_timeout": 0}, {"drain_timeout": -1},
                    {"idle_timeout": -1}):
            with self.subTest(bad=bad), \
                    mock.patch.object(model_registry, "load_config") as load:
                with self.assertRaises(SystemExit):
                    coli.cmd_gateway(gateway_args(
                        config=self.config_path, **bad))
                load.assert_not_called()

        # Invalid registry config.
        with mock.patch.object(model_registry, "load_config",
                               side_effect=ValueError("bad registry")), \
                mock.patch.object(model_backend, "ServeBackendFactory") as factory:
            with self.assertRaises(SystemExit) as ctx:
                coli.cmd_gateway(gateway_args(
                    config=self.config_path, models_dir=[self.root]))
            factory.assert_not_called()
        self.assertIn("invalid model manager config", str(ctx.exception))
        self.assertIn("bad registry", str(ctx.exception))

        # No enabled entries.
        empty = ModelRegistry(entries=[], roots=(self.root,))
        with mock.patch.object(model_registry, "load_config",
                               return_value=empty), \
                mock.patch.object(model_backend, "ServeBackendFactory") as factory:
            with self.assertRaises(SystemExit) as ctx:
                coli.cmd_gateway(gateway_args(
                    config=self.config_path, models_dir=[self.root]))
            factory.assert_not_called()
        self.assertIn("no enabled models", str(ctx.exception))

        # Bind/start failure shuts down the supervisor worker cleanly.
        created = {}

        def fake_supervisor(*args, **kwargs):
            supervisor = FakeSupervisor(*args, **kwargs)
            created["supervisor"] = supervisor
            return supervisor

        with mock.patch.object(model_registry, "load_config",
                               return_value=self.registry), \
                mock.patch.object(model_backend, "ServeBackendFactory",
                                  return_value="FACTORY"), \
                mock.patch.object(model_manager, "ModelSupervisor",
                                  side_effect=fake_supervisor), \
                mock.patch.object(model_gateway, "create_gateway_server",
                                  side_effect=OSError("address in use")):
            with self.assertRaises(SystemExit) as ctx:
                coli.cmd_gateway(gateway_args(
                    config=self.config_path, models_dir=[self.root]))
        self.assertIn("gateway cannot start", str(ctx.exception))
        self.assertEqual(created["supervisor"].shutdown_calls, 1)


class DummyBackend:
    def __init__(self, model_id):
        self.model_id = model_id
        self.alive = True

    def wait_ready(self, timeout, should_stop):
        pass

    def main_exited(self):
        return not self.alive

    def is_alive(self):
        return self.alive

    def is_busy(self):
        return False

    def close(self):
        self.alive = False


class BackendForAccessorTest(unittest.TestCase):
    def test_backend_for_ready_draining_and_unknown(self):
        specs = [ModelSpec(id="model-a", path="/fake/a", enabled=True,
                           context=8192, max_context=262144,
                           family_id="qwen36"),
                 ModelSpec(id="model-b", path="/fake/b", enabled=True,
                           context=8192, max_context=262144,
                           family_id="qwen36")]
        registry = ModelRegistry(entries=specs, roots=("/fake",))
        created = {}

        def factory(spec):
            backend = DummyBackend(spec.id)
            created[spec.id] = backend
            return backend

        sup = ModelSupervisor(registry, factory, idle_timeout=0.0,
                              poll_interval=0.005)
        self.addCleanup(sup.shutdown, 2.0)
        self.assertIsNone(sup.backend_for("model-a"))

        lease_a = sup.acquire("model-a")
        self.assertIs(sup.backend_for("model-a"), created["model-a"])
        self.assertIsNone(sup.backend_for("model-b"))
        self.assertIsNone(sup.backend_for("missing"))

        outcome = {}

        def acquire_b():
            try:
                outcome["lease"] = sup.acquire("model-b")
            except Exception as exc:  # noqa: BLE001
                outcome["error"] = exc

        thread = threading.Thread(target=acquire_b, daemon=True)
        thread.start()
        deadline = time.monotonic() + 3.0
        while sup.state != "DRAINING" and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(sup.state, "DRAINING")
        # Existing lease holders still resolve the old backend mid-switch.
        self.assertIs(sup.backend_for("model-a"), created["model-a"])
        lease_a.release()
        thread.join(3.0)
        self.assertNotIn("error", outcome)
        self.assertIsNone(sup.backend_for("model-a"))
        self.assertIs(sup.backend_for("model-b"), created["model-b"])
        outcome["lease"].release()


if __name__ == "__main__":
    unittest.main()
