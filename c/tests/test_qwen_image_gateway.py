"""POST /v1/images/generations, end to end against the stub engine.

A real ImageEngine drives tools/qwenimage_stub.py over its serve protocol, and
a real APIServer answers HTTP on a free port: nothing between the socket and
the engine's stdin is mocked. The stub draws a synthetic picture that is a
pure function of (prompt, seed, size), which is what lets these tests pin
determinism, the size actually drawn and the PNG framing.
"""
import base64
import http.client
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qwen_image_fixture import STUB, make_fake_pipeline, stub_env  # noqa: E402
import safetensors_edit  # noqa: E402

import image_engine  # noqa: E402
from openai_server import APIServer  # noqa: E402

MODEL_ID = "qwen-image-2.1-colibri"
KEY = "secret"
C_DIR = Path(__file__).resolve().parent.parent
EDIT_TINY = os.environ.get("QWENIMAGE_EDIT_TINY")
EDIT_ENGINE = C_DIR / ("qwenimage.exe" if sys.platform == "win32" else "qwenimage")


class GatewayHarness:
    """One stub engine behind one API server, torn down in reverse order."""

    def __init__(self, delay=0.0, max_queue=8, api_key=KEY, *, engine_path=STUB,
                 model=None, env=None, **stub):
        self.tmp = tempfile.TemporaryDirectory()
        self.model = model or make_fake_pipeline(Path(self.tmp.name) / "qwen-image")
        self.engine = image_engine.ImageEngine(engine_path, self.model,
                                               env=env if env is not None else stub_env(delay, **stub),
                                               on_log=lambda _m: None)
        self.server = APIServer(("127.0.0.1", 0), self.engine, MODEL_ID, api_key, 16,
                                max_queue=max_queue, queue_timeout=30)
        self.thread = threading.Thread(target=self.server.serve_forever, args=(0.01,),
                                       daemon=True)
        self.thread.start()
        self.port = self.server.server_port

    def close(self):
        self.server.scheduler.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self.engine.close(timeout=5)
        self.tmp.cleanup()

    def request(self, path, body=None, headers=None, method=None, key=KEY):
        all_headers = {"Content-Type": "application/json"}
        if key:
            all_headers["Authorization"] = f"Bearer {key}"
        all_headers.update(headers or {})
        data = None if body is None else json.dumps(body).encode()
        req = Request(f"http://127.0.0.1:{self.port}{path}", data=data, headers=all_headers,
                      method=method)
        try:
            with urlopen(req, timeout=30) as response:
                return response.status, dict(response.headers), response.read()
        except HTTPError as error:
            return error.code, dict(error.headers), error.read()

    def generate(self, **body):
        body.setdefault("model", MODEL_ID)
        return self.request("/v1/images/generations", body)

    def stream(self, **body):
        body.setdefault("model", MODEL_ID)
        body["stream"] = True
        status, headers, raw = self.request("/v1/images/generations", body)
        return status, headers, parse_sse(raw.decode("utf-8"))


def parse_sse(text):
    """[(event, data)] in order; `data: [DONE]` appears as (None, "[DONE]")."""
    events = []
    for block in text.split("\n\n"):
        name, data = None, []
        for line in block.split("\n"):
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].strip())
        if data:
            payload = "\n".join(data)
            events.append((name, payload if payload == "[DONE]" else json.loads(payload)))
    return events


def png_pixels(b64):
    return image_engine.decode_png(base64.b64decode(b64))


class ImagesEndpointTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gw = GatewayHarness()

    @classmethod
    def tearDownClass(cls):
        cls.gw.close()

    def error(self, status, raw):
        body = json.loads(raw)
        self.assertIn("error", body)
        return status, body["error"]

    def test_non_stream_returns_a_png_of_the_requested_size(self):
        status, headers, raw = self.gw.generate(prompt="a red fox", size="512x288", seed=7,
                                                steps=3)
        self.assertEqual(status, 200, raw)
        body = json.loads(raw)
        self.assertEqual(set(body), {"created", "data", "colibri"})
        self.assertIsInstance(body["created"], int)
        self.assertEqual(len(body["data"]), 1)
        self.assertIsNone(body["data"][0]["revised_prompt"])
        width, height, channels, pixels = png_pixels(body["data"][0]["b64_json"])
        self.assertEqual((width, height, channels), (512, 288, 4))
        self.assertEqual(len(pixels), 512 * 288 * 4)
        meta = body["colibri"]
        self.assertEqual((meta["width"], meta["height"], meta["seed"], meta["steps"]),
                         (512, 288, 7, 3))
        self.assertEqual(set(meta["timings"]), {"encode", "denoise", "decode"})
        self.assertIn("x-colibri-queue-wait-ms", {k.lower() for k in headers})

    def test_same_seed_same_image_other_seed_other_image(self):
        def pixels(seed):
            _s, _h, raw = self.gw.generate(prompt="a lighthouse", size="256x256", seed=seed,
                                           steps=2)
            return png_pixels(json.loads(raw)["data"][0]["b64_json"])[3]
        self.assertEqual(pixels(11), pixels(11))
        self.assertNotEqual(pixels(11), pixels(12))

    def test_width_and_height_fields_and_defaults(self):
        status, _h, raw = self.gw.generate(prompt="x", width=256, height=512, steps=2)
        self.assertEqual(status, 200, raw)
        self.assertEqual(json.loads(raw)["colibri"]["height"], 512)
        status, _h, raw = self.gw.generate(prompt="x", steps=2)
        meta = json.loads(raw)["colibri"]
        info = self.gw.engine.info
        self.assertEqual((meta["width"], meta["height"]),
                         (info["default_width"], info["default_height"]))
        # No seed given: the server draws one and reports it, so the image can
        # be reproduced.
        self.assertIsInstance(meta["seed"], int)

    def test_stream_event_order(self):
        status, headers, events = self.gw.stream(prompt="a red fox", size="512x256", seed=3,
                                                 steps=4)
        self.assertEqual(status, 200)
        self.assertTrue(headers.get("Content-Type", "").startswith("text/event-stream"))
        names = [name for name, _ in events]
        self.assertEqual(events[-1], (None, "[DONE]"))
        self.assertEqual(names[-2], "image_generation.completed")
        self.assertEqual(names[0], "image_generation.progress")
        progress = [data for name, data in events if name == "image_generation.progress"]
        for frame in progress:
            self.assertEqual(set(frame), {"stage", "step", "steps", "elapsed"})
        stages = [frame["stage"] for frame in progress]
        self.assertEqual(stages[0], "encode")
        self.assertEqual(stages[-1], "decode")
        denoise = [frame["step"] for frame in progress if frame["stage"] == "denoise"]
        self.assertEqual(denoise, sorted(denoise))
        self.assertEqual(denoise[0], 0)              # steps COMPLETED: 0 as the first starts
        self.assertEqual(progress[-1]["step"], 4)    # all of them at decode
        partial = [data for name, data in events if name == "image_generation.partial_image"]
        self.assertEqual([p["partial_image_index"] for p in partial], list(range(len(partial))))
        self.assertTrue(partial)
        for p in partial:
            self.assertEqual(set(p), {"b64_json", "partial_image_index"})
            w, h, ch, _px = png_pixels(p["b64_json"])
            self.assertEqual((w, h, ch), (512 // 16, 256 // 16, 3))
        completed = events[-2][1]
        self.assertEqual(set(completed), {"created", "data", "colibri"})
        self.assertEqual(completed["colibri"]["seed"], 3)
        self.assertEqual(png_pixels(completed["data"][0]["b64_json"])[:2], (512, 256))

    def test_stream_without_partial_images(self):
        _s, _h, events = self.gw.stream(prompt="x", size="256x256", steps=3, partial_images=0)
        self.assertNotIn("image_generation.partial_image", [name for name, _ in events])
        _s, _h, events = self.gw.stream(prompt="x", size="256x256", steps=6, partial_images=2)
        partial = [d for name, d in events if name == "image_generation.partial_image"]
        self.assertEqual(len(partial), 2)

    def test_bad_sizes_are_400(self):
        for body in ({"size": "500x256"}, {"size": "768x432"}, {"size": "128x128"},
                     {"size": "4096x256"}, {"size": "big"}, {"width": 250},
                     {"size": "256x256", "width": 256}):
            with self.subTest(body=body):
                status, _h, raw = self.gw.generate(prompt="x", **body)
                status, error = self.error(status, raw)
                self.assertEqual(status, 400)
                self.assertIn(error["param"], ("size", "width", "height"))

    def test_empty_prompt_is_400(self):
        for prompt in ("", "   ", None, 7):
            with self.subTest(prompt=prompt):
                status, _h, raw = self.gw.generate(prompt=prompt)
                status, error = self.error(status, raw)
                self.assertEqual((status, error["param"]), (400, "prompt"))

    def test_n_other_than_one_is_refused(self):
        for n in (2, 0, True):
            with self.subTest(n=n):
                status, _h, raw = self.gw.generate(prompt="x", n=n)
                status, error = self.error(status, raw)
                self.assertEqual((status, error["param"]), (400, "n"))

    def test_other_bad_parameters(self):
        # A prompt past MAX_PROMPT_BYTES is refused before it reaches the engine: a
        # 72 KB one used to be written as one GEN line the engine never answered.
        status, _h, raw = self.gw.generate(prompt="x" * 8193, size="256x256")
        status, error = self.error(status, raw)
        self.assertEqual((status, error["param"]), (400, "prompt"))
        for key, value in (("steps", 0), ("steps", 1), ("steps", 10**6), ("seed", -1), ("seed", "x"),
                           ("response_format", "url"), ("output_format", "jpeg"),
                           ("stream", "yes"), ("partial_images", -1)):
            with self.subTest(key=key, value=value):
                status, _h, raw = self.gw.generate(prompt="x", size="256x256", **{key: value})
                status, error = self.error(status, raw)
                self.assertEqual((status, error["param"]), (400, key))

    def test_chat_endpoints_are_refused_with_a_pointer(self):
        for path, body in (("/v1/chat/completions",
                            {"messages": [{"role": "user", "content": "hi"}]}),
                           ("/v1/completions", {"prompt": "hi"})):
            with self.subTest(path=path):
                status, _h, raw = self.gw.request(path, dict(body, model=MODEL_ID))
                status, error = self.error(status, raw)
                self.assertEqual(status, 400)
                self.assertIn("/v1/images/generations", error["message"])

    def test_models_advertise_image_generation(self):
        status, _h, raw = self.gw.request("/v1/models")
        self.assertEqual(status, 200)
        entry = json.loads(raw)["data"][0]
        self.assertEqual(entry["id"], MODEL_ID)
        self.assertEqual(entry["capabilities"], ["image_generation"])
        self.assertEqual(entry["image"]["multiple"], 32)
        self.assertEqual(entry["image"]["default_height"], 512)
        status, _h, raw = self.gw.request(f"/v1/models/{MODEL_ID}")
        self.assertEqual(json.loads(raw)["capabilities"], ["image_generation"])

    def test_generation_only_engine_refuses_edits(self):
        status, _h, raw = self.gw.request("/v1/images/edits",
                                          {"model": MODEL_ID, "prompt": "x", "image": "abcd"})
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(raw)["error"]["code"], "unsupported_endpoint")

    def test_auth_is_required(self):
        for key in (None, "wrong"):
            with self.subTest(key=key):
                status, _h, raw = self.gw.request(
                    "/v1/images/generations", {"model": MODEL_ID, "prompt": "x"}, key=key)
                self.assertEqual(status, 401, raw)
        status, _h, _raw = self.gw.request("/v1/models", key=None)
        self.assertEqual(status, 401)

    def test_host_guard_and_cors(self):
        status, _h, _raw = self.gw.request("/v1/images/generations",
                                           {"model": MODEL_ID, "prompt": "x"},
                                           headers={"Host": "evil.example"})
        self.assertEqual(status, 403)
        status, headers, _raw = self.gw.request(
            "/v1/images/generations",
            {"model": MODEL_ID, "prompt": "x", "size": "256x256", "steps": 2},
            headers={"Origin": "http://localhost:5173"})
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), "http://localhost:5173")

    def test_any_model_name_reaches_the_served_model(self):
        # one gateway serves one model (#3436): a client's own name for it, OpenAI's default
        # among them, is answered by it; a name that is not a string is refused
        status, _h, raw = self.gw.generate(prompt="x", model="gpt-image-1")
        self.assertEqual(status, 200, raw)
        status, _h, raw = self.gw.generate(prompt="x", model=7)
        status, error = self.error(status, raw)
        self.assertEqual(status, 400)
        self.assertIn("`model` must be a string", error["message"])

    def test_engine_error_before_any_frame_is_an_http_error(self):
        status, _h, raw = self.gw.generate(prompt="__stub_error__", size="256x256")
        status, error = self.error(status, raw)
        self.assertEqual(status, 500)
        self.assertIn("stub failure", error["message"])
        # Streaming too: the 200 is not committed before the engine's first frame.
        status, _h, raw = self.gw.request("/v1/images/generations",
                                          {"model": MODEL_ID, "prompt": "__stub_error__",
                                           "stream": True})
        self.assertEqual(status, 500)
        # And the engine is still serving.
        status, _h, _raw = self.gw.generate(prompt="fine", size="256x256", steps=2)
        self.assertEqual(status, 200)

    def test_prompt_the_engine_refuses_is_a_400(self):
        # #3480: under MAX_PROMPT_BYTES but past the engine's token limit: the client's error,
        # streaming too (the engine refuses it before its first frame)
        status, _h, raw = self.gw.generate(prompt="__stub_long__", size="256x256")
        status, error = self.error(status, raw)
        self.assertEqual((status, error["param"]), (400, "prompt"))
        self.assertIn("prompt too long", error["message"])
        status, _h, raw = self.gw.request("/v1/images/generations",
                                          {"model": MODEL_ID, "prompt": "__stub_long__", "stream": True})
        status, error = self.error(status, raw)
        self.assertEqual((status, error["param"]), (400, "prompt"))
        status, _h, _raw = self.gw.generate(prompt="fine", size="256x256", steps=2)
        self.assertEqual(status, 200)

    def test_stray_engine_output_does_not_break_the_protocol(self):
        status, _h, raw = self.gw.generate(prompt="__stub_garbage__ a boat", size="256x256",
                                           steps=2)
        self.assertEqual(status, 200, raw)


class ImagesFailureTest(unittest.TestCase):
    def test_engine_death_mid_stream_is_an_error_event_then_done(self):
        gw = GatewayHarness()
        try:
            status, _h, events = gw.stream(prompt="__stub_crash__", size="256x256", steps=4)
            self.assertEqual(status, 200)
            self.assertEqual(events[-1], (None, "[DONE]"))
            name, data = events[-2]
            self.assertEqual(name, "error")
            self.assertIn("message", data["error"])
            self.assertIn("type", data["error"])
            # The engine is gone: the next request is told so, not queued forever.
            status, _h, raw = gw.generate(prompt="x", size="256x256")
            self.assertEqual(status, 503, raw)
        finally:
            gw.close()

    def test_busy_past_the_queue_is_503(self):
        gw = GatewayHarness(delay=0.4, max_queue=0)
        try:
            first = threading.Thread(target=gw.generate,
                                     kwargs={"prompt": "slow", "size": "256x256", "steps": 4})
            first.start()
            deadline = time.time() + 10
            while gw.server.scheduler.snapshot()["active"] == 0 and time.time() < deadline:
                time.sleep(0.02)
            status, headers, raw = gw.generate(prompt="second", size="256x256", steps=2)
            self.assertEqual(status, 503, raw)
            self.assertEqual(json.loads(raw)["error"]["code"], "queue_full")
            first.join(timeout=20)
        finally:
            gw.close()

    def test_client_hangup_cancels_the_generation(self):
        gw = GatewayHarness(delay=0.3)
        try:
            body = json.dumps({"model": MODEL_ID, "prompt": "long", "size": "256x256",
                               "steps": 20, "stream": True}).encode()
            sock = socket.create_connection(("127.0.0.1", gw.port), timeout=10)
            sock.sendall(b"POST /v1/images/generations HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                         b"Authorization: Bearer secret\r\nContent-Type: application/json\r\n"
                         b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
            received = b""
            while b"image_generation.progress" not in received:
                chunk = sock.recv(4096)
                self.assertTrue(chunk, "stream closed before any progress")
                received += chunk
            sock.close()
            deadline = time.time() + 15
            while gw.server.scheduler.snapshot()["cancelled"] == 0 and time.time() < deadline:
                time.sleep(0.05)
            snapshot = gw.server.scheduler.snapshot()
            self.assertEqual(snapshot["cancelled"], 1, snapshot)
            self.assertEqual(snapshot["completed"], 0, snapshot)
            self.assertTrue(gw.engine.alive)
            # 20 steps at 0.3 s would be 6 s; the next request starts right away.
            started = time.time()
            status, _h, _raw = gw.generate(prompt="next", size="256x256", steps=2)
            self.assertEqual(status, 200)
            self.assertLess(time.time() - started, 5)
        finally:
            gw.close()


@unittest.skipUnless(image_engine.edit_decoder_available(), "image editing requires Pillow")
class EditsEndpointTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gw = GatewayHarness(QWENIMAGE_STUB_EDITS="1")

    @classmethod
    def tearDownClass(cls):
        cls.gw.close()

    def edit(self, image, **options):
        return self.gw.request("/v1/images/edits", {"model": MODEL_ID, "prompt": "blue fox",
                                                   "size": "256x256", "steps": 2, "seed": 7,
                                                   "image": image, **options})

    def test_models_advertise_editing_from_ready(self):
        status, _h, raw = self.gw.request("/v1/models")
        self.assertEqual(status, 200)
        entry = json.loads(raw)["data"][0]
        self.assertEqual(entry["capabilities"], ["image_generation", "image_editing"])
        self.assertEqual(entry["input_modalities"], ["text", "image"])
        self.assertIs(entry["image"]["supports_image_edits"], True)

    def test_rejects_paths_urls_multiple_images_and_img2img_options(self):
        cases = (("file:///etc/passwd", {}, "image"),
                 (self.gw.model, {}, "image"),
                 ("https://example.com/fox.png", {}, "image"),
                 (["abcd", "abcd"], {}, "image"),
                 ("data:text/plain;base64,YWJjZA==", {}, "image"),
                 ("abcd", {"mask": "abcd"}, "mask"),
                 ("abcd", {"strength": 0.5}, "strength"),
                 ("abcd", {"n": 2}, "n"))
        for value, extras, param in cases:
            with self.subTest(value=value, extras=extras):
                status, _h, raw = self.edit(value, **extras)
                self.assertEqual(status, 400)
                self.assertEqual(json.loads(raw)["error"]["param"], param)

    def test_inline_bytes_reach_protocol_in_both_response_modes(self):
        def sample(color):
            pixels = bytes([color, 0, 255, 255]) * 8
            return base64.b64encode(image_engine.encode_png(4, 2, pixels, 4)).decode("ascii")
        status, _h, raw = self.edit(sample(1))
        self.assertEqual(status, 200, raw)
        image = json.loads(raw)["data"][0]["b64_json"]
        status, _h, raw = self.edit("data:image/png;base64," + sample(1), stream=True)
        self.assertEqual(status, 200, raw)
        events = parse_sse(raw.decode())
        self.assertEqual(events[0][0], "image_edit.progress")
        self.assertEqual(events[-2][0], "image_edit.completed")
        self.assertEqual(events[-2][1]["data"][0]["b64_json"], image)
        self.assertEqual(events[-1], (None, "[DONE]"))
        status, _h, raw = self.edit(sample(2))
        self.assertEqual(status, 200, raw)
        self.assertNotEqual(json.loads(raw)["data"][0]["b64_json"], image)
        self.assertIsNone(self.gw.engine._reference_dir)

    def test_an_image_pillow_cannot_decode_is_a_client_error(self):
        # #3479: the zTXt one is a PNG Pillow refuses with ValueError, not OSError (it was a 500);
        # the broken one (OSError) stays a 400 beside it
        import struct
        import zlib

        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
        ihdr = chunk(b"IHDR", struct.pack(">IIBBBBB", 32, 32, 8, 2, 0, 0, 0))
        idat = chunk(b"IDAT", zlib.compress(b"\0" * (1 + 32 * 3) * 32))
        bomb = chunk(b"zTXt", b"k\0\0" + zlib.compress(b"x" * (64 << 20)))   # past Pillow's text limit
        pngs = {"ztxt": b"\x89PNG\r\n\x1a\n" + ihdr + bomb + idat + chunk(b"IEND", b""),
                "broken": b"\x89PNG\r\n\x1a\n" + ihdr + b"\0" * 40}
        for name, png in pngs.items():
            with self.subTest(name):
                status, _h, raw = self.edit(base64.b64encode(png).decode("ascii"))
                self.assertEqual(status, 400, raw)
                self.assertEqual(json.loads(raw)["error"]["param"], "image")

    def test_valid_base64_but_invalid_image_is_a_client_error(self):
        status, _h, raw = self.edit("YWJjZA==")
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(raw)["error"]["param"], "image")

    def test_legacy_pillow_resize_filter(self):
        decoder = image_engine._edit_decoder()
        legacy = SimpleNamespace(open=decoder.open, LANCZOS=3,
                                 DecompressionBombError=decoder.DecompressionBombError)
        pixel = bytes((20, 40, 80, 255))
        png = image_engine.encode_png(2, 2, pixel * 4, 4)
        with patch.object(image_engine, "_edit_decoder", return_value=legacy):
            width, height, rgba = image_engine.prepare_edit_reference(png)
        self.assertEqual((width, height), (1024, 1024))
        self.assertEqual(rgba[:4], pixel)


class EditsWithoutDecoderTest(unittest.TestCase):
    def test_missing_pillow_hides_editing_and_returns_503(self):
        with patch.dict(sys.modules, {"PIL": None}):
            gw = GatewayHarness(QWENIMAGE_STUB_EDITS="1")
            try:
                self.assertIs(gw.engine.info.get("supports_image_edits"), True)
                status, _h, raw = gw.request("/v1/models")
                self.assertEqual(status, 200)
                entry = json.loads(raw)["data"][0]
                self.assertEqual(entry["capabilities"], ["image_generation"])
                self.assertEqual(entry["input_modalities"], ["text"])
                self.assertNotIn("supports_image_edits", entry["image"])
                status, _h, raw = gw.request("/v1/images/edits", {
                    "model": MODEL_ID, "prompt": "x", "image": "eA==",
                })
                self.assertEqual(status, 503, raw)
                self.assertIn("Pillow", json.loads(raw)["error"]["message"])
                status, _h, raw = gw.generate(prompt="x", size="256x256", steps=2)
                self.assertEqual(status, 200, raw)
            finally:
                gw.close()


class TextModelImagesTest(unittest.TestCase):
    def test_a_chat_model_refuses_image_generation(self):
        class Chat:
            def generate(self, *args, **kwargs):
                raise AssertionError("never called")

        server = APIServer(("127.0.0.1", 0), Chat(), "text-model", None, 16)
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
            conn.request("POST", "/v1/images/generations",
                         json.dumps({"model": "text-model", "prompt": "x"}),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            body = json.loads(response.read())
            self.assertEqual(response.status, 400)
            self.assertIn("does not generate images", body["error"]["message"])
            conn.request("GET", "/v1/models")
            entry = json.loads(conn.getresponse().read())["data"][0]
            self.assertNotIn("image_generation", entry["capabilities"])
            self.assertEqual(entry["capabilities"], ["chat", "systemone"])
            conn.close()
        finally:
            server.scheduler.close()
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


@unittest.skipUnless(EDIT_TINY, "needs QWENIMAGE_EDIT_TINY")
class RealEngineEditsTest(unittest.TestCase):
    def setUp(self):
        self.assertTrue(EDIT_ENGINE.is_file(), "build qwenimage before setting QWENIMAGE_EDIT_TINY")
        self.env = dict(os.environ, COLI_ENGINE=str(EDIT_ENGINE), COLI_IMG_BITS="8",
                        COLI_IMG_ACT8="0", COLI_VULKAN="0", OMP_NUM_THREADS="2")

    def test_cli_and_http_edit_the_same_reference(self):
        gw = GatewayHarness(engine_path=EDIT_ENGINE, model=EDIT_TINY, env=self.env)
        self.addCleanup(gw.close)
        self.assertIs(gw.engine.info.get("supports_image_edits"), True)
        root = Path(gw.tmp.name)
        reference, output = root / "reference.png", root / "edit.png"
        first = image_engine.encode_png(32, 32, bytes((240, 20, 30, 255)) * 1024, 4)
        second = image_engine.encode_png(32, 32, bytes((30, 20, 240, 255)) * 1024, 4)
        reference.write_bytes(first)
        prompt = "replace the background with a beach"
        cli = subprocess.run(
            [sys.executable, str(C_DIR / "coli"), "run", "--model", EDIT_TINY,
             "--image", str(reference), "--size", "256x256", "--seed", "13",
             "--steps", "2", "--out", str(output), prompt],
            env=self.env, capture_output=True, text=True, timeout=180,
        )
        self.assertEqual(cli.returncode, 0, cli.stderr)
        cli_image = image_engine.decode_png(output.read_bytes())
        self.assertEqual(cli_image[:3], (256, 256, 4))

        def edit(png):
            status, _headers, raw = gw.request("/v1/images/edits", {
                "model": MODEL_ID, "prompt": prompt, "size": "256x256",
                "steps": 2, "seed": 13, "image": base64.b64encode(png).decode("ascii"),
            })
            self.assertEqual(status, 200, raw)
            return png_pixels(json.loads(raw)["data"][0]["b64_json"])

        self.assertEqual(edit(first), cli_image)
        self.assertNotEqual(edit(second)[3], cli_image[3],
                            "changing only the reference left the real engine output unchanged")

    def check_edits_disabled(self, model, *, check_generation=False):
        gw = GatewayHarness(engine_path=EDIT_ENGINE, model=model, env=self.env)
        try:
            self.assertNotIn("supports_image_edits", gw.engine.info)
            status, _headers, raw = gw.request("/v1/models")
            self.assertEqual(status, 200, raw)
            self.assertEqual(json.loads(raw)["data"][0]["capabilities"], ["image_generation"])
            status, _headers, raw = gw.request("/v1/images/edits", {
                "model": MODEL_ID, "prompt": "x", "image": "unused",
            })
            self.assertEqual(status, 400, raw)
            self.assertIn("does not support reference-image edits", json.loads(raw)["error"]["message"])
            if check_generation:
                status, _headers, raw = gw.generate(prompt="a red fox", size="256x256", steps=2, seed=13)
                self.assertEqual(status, 200, raw)
                self.assertEqual(png_pixels(json.loads(raw)["data"][0]["b64_json"])[:3], (256, 256, 4))
        finally:
            gw.close()

    def test_invalid_vision_markers_disable_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model"
            shutil.copytree(EDIT_TINY, model)
            tokenizer_path = model / "processor" / "tokenizer.json"
            original = tokenizer_path.read_text(encoding="utf-8")
            config = json.loads((model / "text_encoder" / "config.json").read_text(encoding="utf-8"))
            for kind in ("missing", "out of range", "vision collision", "chat collision",
                         "text collision", "template collision"):
                with self.subTest(kind=kind):
                    tokenizer = json.loads(original)
                    added = tokenizer["added_tokens"]
                    markers = {token["content"]: token for token in added}
                    end = markers["<|vision_end|>"]
                    if kind == "missing":
                        added.remove(end)
                    elif kind == "out of range":
                        end["id"] = config["text_config"]["vocab_size"]
                    elif kind == "vision collision":
                        end["id"] = markers["<|vision_start|>"]["id"]
                    elif kind == "chat collision":
                        end["id"] = markers["<|im_end|>"]["id"]
                    elif kind == "text collision":
                        end["id"] = tokenizer["model"]["vocab"]["A"]
                    else:
                        new_id = 1 + max(token["id"] for token in added)
                        self.assertLess(new_id, config["text_config"]["vocab_size"])
                        added.append(dict(end, id=new_id,
                                          content="<|vision_start|><|image_pad|><|vision_end|>"))
                    tokenizer_path.write_text(json.dumps(tokenizer), encoding="utf-8")
                    self.check_edits_disabled(model)

    def test_unreadable_vae_encoder_tensor_disables_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model"
            shutil.copytree(EDIT_TINY, model)
            # This encoder-only tensor is indexable as I32 but cannot be read as F32.
            tensor = "encoder.norm_out.gamma"
            shape = safetensors_edit.shape_of(model / "vae", tensor)
            safetensors_edit.put(model / "vae", tensor, "I32", shape, bytes(4 * math.prod(shape)))
            self.check_edits_disabled(model, check_generation=True)


if __name__ == "__main__":
    unittest.main()
