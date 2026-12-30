"""reasoning_effort "minimal" on a template whose thinking is only on or off.

Qwen3.6's, LFM3's, MiMo-V2.6's and Ergo's renderers take no effort: "minimal" turned thinking
on, and the model thought as long as at "high". LFM3-VL-2B with max_tokens 120 spent every
token thinking and answered nothing. There "minimal" now means no thinking; the templates with
levels keep rendering their lowest.
"""
import json
import threading
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen

from openai_server import APIServer, thinking_has_levels
from tests.test_anthropic_messages import FakeEngine

ON_OFF = (("qwen36", "lfm3"), ("qwen36", None), ("mimo", None), ("ergo", None))
LEVELS = (("qwen36", "qwen4"), ("qwen36", "qwen38"), ("glm", None), ("deepseek_v4", None))


class MinimalThinkingTest(unittest.TestCase):
    def setUp(self):
        self.engine = FakeEngine()
        self.server = APIServer(("127.0.0.1", 0), self.engine, "test-model", "secret", 64, kv_slots=2)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.scheduler.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def prompt(self, **extra):
        body = {"model": "test-model", "max_tokens": 16, "messages": [{"role": "user", "content": "Hi"}]}
        body.update(extra)
        head = {"Content-Type": "application/json", "Authorization": "Bearer secret"}
        urlopen(Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                        headers=head), timeout=3).close()
        return self.engine.prompts[-1]

    def test_which_templates_have_levels(self):
        for arch, flavor in ON_OFF + LEVELS:
            with self.subTest(arch=arch, flavor=flavor), patch("openai_server.ARCH", arch), \
                    patch("openai_server.CHAT_FLAVOR", flavor):
                self.assertEqual(thinking_has_levels(), (arch, flavor) in LEVELS)

    def test_minimal_is_off_where_thinking_has_no_levels(self):
        for arch, flavor in ON_OFF:
            with self.subTest(arch=arch, flavor=flavor), patch("openai_server.ARCH", arch), \
                    patch("openai_server.CHAT_FLAVOR", flavor):
                off = self.prompt(enable_thinking=False)
                self.assertEqual(self.prompt(reasoning_effort="minimal"), off)
                self.assertEqual(self.prompt(reasoning_effort="none"), off)
                # low still thinks, and an explicit enable_thinking still wins
                self.assertNotEqual(self.prompt(reasoning_effort="low"), off)
                self.assertNotEqual(self.prompt(reasoning_effort="minimal", enable_thinking=True), off)

    def test_minimal_still_thinks_where_thinking_has_levels(self):
        for arch, flavor in LEVELS:
            with self.subTest(arch=arch, flavor=flavor), patch("openai_server.ARCH", arch), \
                    patch("openai_server.CHAT_FLAVOR", flavor):
                self.assertNotEqual(self.prompt(reasoning_effort="minimal"),
                                    self.prompt(enable_thinking=False))


if __name__ == "__main__":
    unittest.main()
