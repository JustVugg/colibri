"""Tests for multi-choice generation (`n > 1`) on OpenAI completion routes (#1698)."""
import http.client
import json
import sys
import threading
import unittest
from pathlib import Path

C = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(C))
import openai_server as srv   # noqa: E402


class SequenceEngine:
    """Stub engine returning a distinct reply on each generate() call."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.alive = True
        self.kv_slots = 1
        self.supports_logprobs_echo = False
        self.supports_tok_ids = False

    def is_alive(self):
        return self.alive

    def generate(self, prompt, maximum, temperature, top_p, on_token, cache_slot,
                 is_disconnected, on_accept=None, **_kw):
        idx = len(self.calls)
        self.calls.append((prompt, cache_slot))
        if on_accept:
            on_accept()
        reply = self.replies[idx % len(self.replies)]
        for ch in reply.split(" "):
            on_token(ch + " ")
        return {
            "prompt_tokens": 10,
            "completion_tokens": idx + 2,
            "length_limited": False,
        }


class MultiChoiceTest(unittest.TestCase):
    def _post(self, engine, path, body):
        server = srv.APIServer(("127.0.0.1", 0), engine, "test-model", max_tokens=64)
        port = server.server_port
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            raw = json.dumps(body).encode()
            conn.request("POST", path, body=raw, headers={
                "Host": f"127.0.0.1:{port}",
                "Content-Type": "application/json",
                "Content-Length": str(len(raw)),
            })
            resp = conn.getresponse()
            data = resp.read()
            return resp.status, data
        finally:
            conn.close()
            server.shutdown()
            server.server_close()

    def test_generation_options_validates_n_bounds(self):
        for valid in (None, 1, 3, srv.MAX_CHOICES):
            with self.subTest(valid=valid):
                srv.generation_options({"n": valid}, 16)
        for bad in (0, -1, srv.MAX_CHOICES + 1, True, 1.5, "2"):
            with self.subTest(bad=bad):
                with self.assertRaises(srv.APIError) as caught:
                    srv.generation_options({"n": bad}, 16)
                self.assertEqual((caught.exception.status, caught.exception.param,
                                  caught.exception.code), (400, "n", "invalid_value"))

    def test_chat_completions_non_streaming_n_choices(self):
        engine = SequenceEngine(["first answer", "second answer", "third answer"])
        status, data = self._post(engine, "/v1/chat/completions", {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "n": 3,
            "temperature": 0.7,
        })
        self.assertEqual(status, 200)
        reply = json.loads(data)
        choices = reply["choices"]
        self.assertEqual([c["index"] for c in choices], [0, 1, 2])
        self.assertEqual([c["message"]["content"].strip() for c in choices],
                         ["first answer", "second answer", "third answer"])
        self.assertTrue(all(c["finish_reason"] == "stop" for c in choices))
        # prompt counted once (10); completion summed across 3 choices (2 + 3 + 4 = 9)
        self.assertEqual(reply["usage"], {"prompt_tokens": 10, "completion_tokens": 9, "total_tokens": 19})
        # all 3 choices reused the same admitted KV slot
        self.assertEqual(len(engine.calls), 3)
        self.assertEqual(len({slot for _, slot in engine.calls}), 1)

    def test_completions_non_streaming_n_choices(self):
        engine = SequenceEngine(["alpha", "beta"])
        status, data = self._post(engine, "/v1/completions", {
            "model": "test-model",
            "prompt": "Complete:",
            "n": 2,
        })
        self.assertEqual(status, 200)
        reply = json.loads(data)
        self.assertEqual([c["index"] for c in reply["choices"]], [0, 1])
        self.assertEqual([c["text"].strip() for c in reply["choices"]], ["alpha", "beta"])
        self.assertEqual(reply["usage"], {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})

    def test_chat_completions_streaming_n_choices_with_usage(self):
        engine = SequenceEngine(["one", "two", "three"])
        status, data = self._post(engine, "/v1/chat/completions", {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "n": 3,
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        self.assertEqual(status, 200)
        lines = [line[6:] for line in data.decode().splitlines() if line.startswith("data: ")]
        self.assertEqual(lines[-1], "[DONE]")
        events = [json.loads(item) for item in lines[:-1]]
        texts = {0: [], 1: [], 2: []}
        roles = set()
        finishes = {}
        usage_events = []
        for ev in events:
            if ev.get("usage") is not None:
                usage_events.append(ev["usage"])
            for ch in ev["choices"]:
                idx = ch["index"]
                delta = ch.get("delta") or {}
                if delta.get("role") == "assistant":
                    roles.add(idx)
                if delta.get("content"):
                    texts[idx].append(delta["content"])
                if ch.get("finish_reason"):
                    finishes[idx] = ch["finish_reason"]
        self.assertEqual(roles, {0, 1, 2})
        self.assertEqual({k: "".join(v).strip() for k, v in texts.items()},
                         {0: "one", 1: "two", 2: "three"})
        self.assertEqual(finishes, {0: "stop", 1: "stop", 2: "stop"})
        self.assertEqual(usage_events, [{"prompt_tokens": 10, "completion_tokens": 9, "total_tokens": 19}])

    def test_completions_streaming_n_choices(self):
        engine = SequenceEngine(["foo", "bar"])
        status, data = self._post(engine, "/v1/completions", {
            "model": "test-model",
            "prompt": "Go:",
            "n": 2,
            "stream": True,
        })
        self.assertEqual(status, 200)
        lines = [line[6:] for line in data.decode().splitlines() if line.startswith("data: ")]
        self.assertEqual(lines[-1], "[DONE]")
        events = [json.loads(item) for item in lines[:-1]]
        texts = {0: [], 1: []}
        finishes = {}
        for ev in events:
            for ch in ev["choices"]:
                idx = ch["index"]
                if ch.get("text"):
                    texts[idx].append(ch["text"])
                if ch.get("finish_reason"):
                    finishes[idx] = ch["finish_reason"]
        self.assertEqual({k: "".join(v).strip() for k, v in texts.items()}, {0: "foo", 1: "bar"})
        self.assertEqual(finishes, {0: "stop", 1: "stop"})


if __name__ == "__main__":
    unittest.main()
