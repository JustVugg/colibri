"""Tests for array `prompt` support on /v1/completions (#1698)."""
import http.client
import json
import sys
import threading
import unittest
from pathlib import Path

C = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(C))
import openai_server as srv   # noqa: E402


class EchoPromptEngine:
    """Stub engine that echoes each prompt's tag so batch ordering is verified."""

    def __init__(self, supports_tok_ids=False):
        self.calls = []
        self.alive = True
        self.kv_slots = 1
        self.supports_logprobs_echo = False
        self.supports_tok_ids = supports_tok_ids

    def is_alive(self):
        return self.alive

    def generate(self, prompt, maximum, temperature, top_p, on_token, cache_slot,
                 is_disconnected, on_accept=None, **_kw):
        self.calls.append(prompt)
        if on_accept:
            on_accept()
        tag = f"ids:{prompt}" if isinstance(prompt, list) else f"reply:{prompt}"
        on_token(tag)
        ptok = len(prompt) if isinstance(prompt, list) else len(prompt.split())
        return {"prompt_tokens": ptok, "completion_tokens": 2, "length_limited": False}


class PromptArrayTest(unittest.TestCase):
    def _post(self, engine, body):
        server = srv.APIServer(("127.0.0.1", 0), engine, "test-model", max_tokens=64)
        port = server.server_port
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            raw = json.dumps(body).encode()
            conn.request("POST", "/v1/completions", body=raw, headers={
                "Host": f"127.0.0.1:{port}",
                "Content-Type": "application/json",
                "Content-Length": str(len(raw)),
            })
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()
            server.shutdown()
            server.server_close()

    def test_string_array_non_streaming(self):
        engine = EchoPromptEngine()
        status, data = self._post(engine, {
            "model": "test-model",
            "prompt": ["hello world", "second", "third prompt here"],
        })
        self.assertEqual(status, 200)
        reply = json.loads(data)
        self.assertEqual(reply["object"], "text_completion")
        self.assertEqual([c["index"] for c in reply["choices"]], [0, 1, 2])
        self.assertEqual([c["text"] for c in reply["choices"]],
                         ["reply:hello world", "reply:second", "reply:third prompt here"])
        self.assertTrue(all(c["finish_reason"] == "stop" for c in reply["choices"]))
        # prompt_tokens = 2 + 1 + 3 = 6; completion_tokens = 2 * 3 = 6
        self.assertEqual(reply["usage"], {"prompt_tokens": 6, "completion_tokens": 6, "total_tokens": 12})

    def test_single_element_string_array(self):
        engine = EchoPromptEngine()
        status, data = self._post(engine, {"model": "test-model", "prompt": ["solo"]})
        self.assertEqual(status, 200)
        reply = json.loads(data)
        self.assertEqual(len(reply["choices"]), 1)
        self.assertEqual(reply["choices"][0]["text"], "reply:solo")

    def test_string_array_streaming_with_usage(self):
        engine = EchoPromptEngine()
        status, data = self._post(engine, {
            "model": "test-model",
            "prompt": ["alpha", "beta gamma"],
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        self.assertEqual(status, 200)
        lines = [line[6:] for line in data.decode().splitlines() if line.startswith("data: ")]
        self.assertEqual(lines[-1], "[DONE]")
        events = [json.loads(item) for item in lines[:-1]]
        texts = {0: [], 1: []}
        finishes = {}
        usages = []
        for ev in events:
            if ev.get("usage") is not None:
                usages.append(ev["usage"])
            for ch in ev["choices"]:
                idx = ch["index"]
                if ch.get("text"):
                    texts[idx].append(ch["text"])
                if ch.get("finish_reason"):
                    finishes[idx] = ch["finish_reason"]
        self.assertEqual({k: "".join(v) for k, v in texts.items()}, {0: "reply:alpha", 1: "reply:beta gamma"})
        self.assertEqual(finishes, {0: "stop", 1: "stop"})
        self.assertEqual(usages, [{"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}])

    def test_nested_token_id_arrays_and_gate(self):
        engine_on = EchoPromptEngine(supports_tok_ids=True)
        status, data = self._post(engine_on, {"model": "test-model", "prompt": [[1, 2], [3, 4, 5]]})
        self.assertEqual(status, 200)
        reply = json.loads(data)
        self.assertEqual([c["text"] for c in reply["choices"]], ["ids:[1, 2]", "ids:[3, 4, 5]"])
        self.assertEqual(reply["usage"], {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9})

        engine_off = EchoPromptEngine(supports_tok_ids=False)
        for payload in ([1, 2, 3], [[1, 2], [3, 4]]):
            with self.subTest(payload=payload):
                status, data = self._post(engine_off, {"model": "test-model", "prompt": payload})
                self.assertEqual(status, 400)
                self.assertEqual(json.loads(data)["error"]["code"], "unsupported_parameter")

    def test_invalid_prompt_shapes_return_400(self):
        engine = EchoPromptEngine(supports_tok_ids=True)
        bad_cases = (
            [],
            ["ok", ""],
            ["ok", 123],
            [[1, 2], []],
            [[1, 2], ["bad"]],
            ["x"] * (srv.APIHandler.MAX_PROMPT_BATCH + 1),
            123,
            None,
        )
        for bad in bad_cases:
            with self.subTest(bad=bad):
                status, data = self._post(engine, {"model": "test-model", "prompt": bad})
                self.assertEqual(status, 400)
                err = json.loads(data)["error"]
                self.assertEqual(err["param"], "prompt")
                self.assertEqual(err["code"], "invalid_value")


if __name__ == "__main__":
    unittest.main()
