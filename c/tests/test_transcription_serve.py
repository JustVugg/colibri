"""POST /v1/audio/transcriptions: a speech-to-text engine (qwen3_asr) says so with
`CAPS transcribe=1 chat=0`, and the gateway hands it the upload as one TRANSCRIBE
frame, a JSON payload with the audio in base64; the engine answers with a TRANSCRIPT
frame (JSON) and DONE.

  TranscribeProtocol  the wire, against a fake engine process: the frame byte for
                      byte, the transcript back, the CAPS flags.
  TranscribeGateway   the HTTP route against a fake engine: multipart and JSON
                      bodies, the model names transcription clients send, the
                      response formats, /v1/models, and the routes such an engine
                      does not serve.

No weights: the engine itself is checked by `make test-qwen3-asr` (skipped without
the model) and tools/test_qwen3_asr_smoke.py.
"""
import base64
import json
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))
import openai_server  # noqa: E402
from family_registry import family_by_id  # noqa: E402
from openai_server import APIServer, Engine, READY  # noqa: E402
from test_openai_server import BlockingStream, FakeProcess  # noqa: E402

def pcm16_wav(rate=16000, channels=1, frames=64, width=2):
    import io
    import wave
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(bytes((i * 7) % 256 for i in range(frames * channels * width)))
    return out.getvalue()


AUDIO = pcm16_wav()


def asr_process(on_write):
    """A FakeProcess whose handshake is the one qwen3_asr.c prints."""
    process = FakeProcess(on_write)
    process.stdout = BlockingStream(READY + b"CAPS transcribe=1 chat=0\n"
                                    b"STAT 0 0.0 0.0 0.0 0 0\n")
    return process


class TranscribeProtocol(unittest.TestCase):
    def start(self, respond):
        process = asr_process(respond)
        with patch("openai_server.subprocess.Popen", return_value=process):
            engine = Engine("qwen3_asr", "model", family=family_by_id("qwen3_asr"))
        self.addCleanup(engine.close)
        return engine, process

    def test_caps_say_transcribe_and_no_chat(self):
        engine, _ = self.start(lambda process, frame: None)
        self.assertTrue(engine.transcribes)
        self.assertFalse(engine.chats)
        self.assertTrue(openai_server.engine_transcribes(engine))
        self.assertFalse(openai_server.engine_decides(engine))

    def test_round_trip_is_byte_exact(self):
        payload = json.dumps({"filename": "hello.wav",
                              "audio_b64": base64.b64encode(AUDIO).decode("ascii"),
                              "language": "en", "response_format": "json",
                              "temperature": 0.0},
                             ensure_ascii=False, separators=(",", ":")).encode()
        expected = f"TRANSCRIBE 1 0 {len(payload)}\n".encode() + payload + b"\n"
        reply = json.dumps({"text": "hello world", "language": "en"}).encode()

        def respond(process, frame):
            self.assertEqual(frame, expected)
            process.stdout.feed(f"TRANSCRIPT 1 {len(reply)}\n".encode() + reply +
                                b"\nDONE 1 STAT 0 0.0 0.0 0.0 0 0\n")

        engine, process = self.start(respond)
        out = engine.transcribe(AUDIO, "hello.wav",
                                {"language": "en", "response_format": "json", "temperature": 0})
        self.assertEqual(process.writes, [expected])
        self.assertEqual(out, {"text": "hello world", "language": "en"})

    def test_done_without_a_transcript_is_the_engines_failure(self):
        def respond(process, frame):
            process.stdout.feed(b"DONE 1 STAT 0 0.0 0.0 0.0 0 0\n")

        engine, _ = self.start(respond)
        with self.assertRaisesRegex(RuntimeError, "without a TRANSCRIPT"):
            engine.transcribe(AUDIO, "a.wav", {})

    def test_a_chat_engine_is_not_sent_a_transcribe(self):
        process = FakeProcess(lambda process, frame: self.fail("nothing is written"))
        with patch("openai_server.subprocess.Popen", return_value=process):
            engine = Engine("qwen36", "model", family=family_by_id("qwen36"))
        self.addCleanup(engine.close)
        self.assertFalse(engine.transcribes)
        with self.assertRaises(openai_server.APIError):
            engine.transcribe(AUDIO, "a.wav", {})
        self.assertEqual(process.writes, [])


class FakeAsrEngine:
    """A speech-to-text engine that answers every upload with the same text."""

    transcribes = True
    chats = False
    decides = False
    kv_slots = 1

    def __init__(self, text="hello world"):
        self.text = text
        self.calls = []

    def transcribe(self, audio, filename, opts, cancelled=None, cache_slot=0):
        self.calls.append((audio, filename, opts))
        return {"text": self.text, "language": "en", "duration": 1.5}

    def generate(self, *args, **kwargs):
        raise AssertionError("a speech-to-text engine is never asked to generate")

    def close(self):
        pass


class FakeChatEngine(FakeAsrEngine):
    transcribes = False
    chats = True

    def transcribe(self, *args, **kwargs):
        raise AssertionError("a chat engine is never asked to transcribe")


def multipart(fields, file_bytes, filename="hello.wav"):
    boundary = "colibriTestBoundary7"
    out = b""
    for name, value in fields.items():
        out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n"
                f"{value}\r\n").encode()
    out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
            f"filename=\"{filename}\"\r\nContent-Type: audio/wav\r\n\r\n").encode()
    out += file_bytes + f"\r\n--{boundary}--\r\n".encode()
    return out, f"multipart/form-data; boundary={boundary}"


class TranscribeGateway(unittest.TestCase):
    def serve(self, engine, model_id="qwen3-asr-1.7b-colibri"):
        self.engine = engine
        self.server = APIServer(("127.0.0.1", 0), engine, model_id)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def upload(self, fields, file_bytes=AUDIO):
        data, ctype = multipart(fields, file_bytes)
        request = Request(self.base + "/v1/audio/transcriptions", data=data,
                          headers={"Content-Type": ctype})
        with urlopen(request, timeout=10) as response:
            return response.read(), dict(response.headers)

    def error(self, path, data, ctype="application/json"):
        try:
            with urlopen(Request(self.base + path, data=data,
                                 headers={"Content-Type": ctype}), timeout=10):
                pass
        except HTTPError as error:
            return error.code, json.loads(error.read())
        self.fail("expected an error")

    def test_multipart_upload_reaches_the_engine_whole(self):
        self.serve(FakeAsrEngine())
        body, headers = self.upload({"model": "whisper-1", "language": "en"})
        self.assertEqual(json.loads(body), {"text": "hello world"})
        audio, filename, opts = self.engine.calls[0]
        self.assertEqual(audio, AUDIO)
        self.assertEqual(filename, "hello.wav")
        self.assertEqual(opts["language"], "en")
        self.assertIn("x-colibri-elapsed-ms", {k.lower() for k in headers})

    def test_the_names_transcription_clients_send(self):
        self.serve(FakeAsrEngine())
        for name in ("whisper-1", "whisper", "asr", "", "qwen3-asr-1.7b-colibri"):
            with self.subTest(model=name):
                body, _ = self.upload({"model": name})
                self.assertEqual(json.loads(body)["text"], "hello world")

    def test_response_formats(self):
        self.serve(FakeAsrEngine())
        body, headers = self.upload({"response_format": "text"})
        self.assertEqual(body, b"hello world")
        self.assertTrue(headers.get("Content-Type", "").startswith("text/plain"))
        body, _ = self.upload({"response_format": "verbose_json"})
        self.assertEqual(json.loads(body), {"text": "hello world", "language": "en",
                                            "duration": 1.5})
        data, ctype = multipart({"response_format": "srt"}, AUDIO)
        code, err = self.error("/v1/audio/transcriptions", data, ctype)
        self.assertEqual(code, 400)
        self.assertEqual(self.engine.calls[-1][2]["response_format"], "verbose_json")

    def test_only_16_bit_pcm_wav_reaches_the_engine(self):
        self.serve(FakeAsrEngine())
        body, _ = self.upload({}, pcm16_wav(rate=44100, channels=2))   # resampled by the engine
        self.assertEqual(json.loads(body)["text"], "hello world")
        for name, data in (("mp3", b"ID3\x04\x00\x00\x00\x00\x00\x00" + bytes(64)),
                           ("8-bit wav", pcm16_wav(width=1)),
                           ("float wav", pcm16_wav()[:20] + (3).to_bytes(2, "little") +
                            pcm16_wav()[22:34] + (32).to_bytes(2, "little") + pcm16_wav()[36:]),
                           ("riff without fmt", b"RIFF\x04\x00\x00\x00WAVE")):
            with self.subTest(audio=name):
                data_, ctype = multipart({}, data)
                code, err = self.error("/v1/audio/transcriptions", data_, ctype)
                self.assertEqual(code, 400)
                self.assertEqual(err["error"]["code"], "unsupported_audio_format")
                self.assertIn("pcm_s16le", err["error"]["message"])
        self.assertEqual(len(self.engine.calls), 1)

    def test_an_upload_without_a_file_is_the_callers_400(self):
        self.serve(FakeAsrEngine())
        boundary = "b0"
        data = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
                f"asr\r\n--{boundary}--\r\n").encode()
        code, err = self.error("/v1/audio/transcriptions", data,
                               f"multipart/form-data; boundary={boundary}")
        self.assertEqual(code, 400)
        self.assertEqual(self.engine.calls, [])

    def test_models_card_says_transcribe_only(self):
        self.serve(FakeAsrEngine())
        with urlopen(self.base + "/v1/models", timeout=10) as response:
            listing = json.loads(response.read())
        card = listing["data"][0]
        self.assertEqual(card["capabilities"], ["transcribe"])
        self.assertEqual(card["input_modalities"], ["audio"])
        self.assertIn("/v1/audio/transcriptions", listing["models"][0]["description"])
        self.assertNotIn("systemone", listing["models"][0]["description"])

    def test_text_routes_point_to_transcriptions(self):
        self.serve(FakeAsrEngine())
        for path, body in (("/v1/chat/completions",
                            {"messages": [{"role": "user", "content": "hi"}]}),
                           ("/v1/completions", {"prompt": "hi"}),
                           ("/v1/systemone", {"state": "hi", "questions": {}})):
            with self.subTest(path=path):
                code, err = self.error(path, json.dumps(body).encode())
                self.assertEqual(code, 400)
                self.assertIn("/v1/audio/transcriptions", json.dumps(err))

    def test_a_chat_engine_refuses_an_upload(self):
        self.serve(FakeChatEngine(), "qwen36-colibri")
        data, ctype = multipart({"model": "whisper-1"}, AUDIO)
        code, err = self.error("/v1/audio/transcriptions", data, ctype)
        self.assertEqual(code, 400)
        self.assertIn("does not support audio transcription", json.dumps(err))
        with urlopen(self.base + "/v1/models", timeout=10) as response:
            caps = json.loads(response.read())["data"][0]["capabilities"]
        self.assertNotIn("transcribe", caps)



class ColiRefusesToChat(unittest.TestCase):
    """coli chat and coli run on a Qwen3-ASR folder say where its audio goes, as they do
    for a decision model; the checks before the engine read only config.json and the
    tokenizer the registry names (vocab.json), so no weights are needed."""

    def test_chat_and_run_point_to_transcriptions(self):
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            (model / "config.json").write_text(json.dumps({
                "model_type": "qwen3_asr",
                "thinker_config": {
                    "text_config": {"num_hidden_layers": 28, "hidden_size": 2048,
                                    "num_key_value_heads": 8, "head_dim": 128},
                    "audio_config": {"encoder_layers": 24, "d_model": 1024}}}), encoding="utf-8")
            (model / "vocab.json").write_text("{}", encoding="utf-8")
            for command in (("chat", "--model", str(model), "--no-attach"),
                            ("run", "--model", str(model), "hello")):
                with self.subTest(command=command[0]):
                    out = subprocess.run([sys.executable, str(HERE / "coli"), *command],
                                         capture_output=True, text=True, timeout=120, cwd=str(HERE))
                    self.assertNotEqual(out.returncode, 0)
                    self.assertIn("speech-to-text model", out.stderr)
                    self.assertIn("/v1/audio/transcriptions", out.stderr)


if __name__ == "__main__":
    unittest.main()
