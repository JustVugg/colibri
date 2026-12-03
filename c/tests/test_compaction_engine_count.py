"""Context compaction on the engine's count: a prompt the estimate lets through compacts anyway.

The gateway's pressure check estimates a prompt's tokens by its characters, at the ratio the
prompts it served measured. Code has more tokens a character than prose, so a conversation
that turns to code passed the check, and the engine cut the answer to what was left of the
context. The mock engine counts a token per four prompt bytes and one more for every `~`
(this test's code): after a turn of prose, a conversation with a block of `~` is estimated
to leave the answer its room, but the engine's ACCEPT counts more. The gateway turns that
prompt down at its accept (the turn cancelled, nothing streamed), summarizes the first
messages and answers on the summary, as it does for a prompt the engine refuses outright.
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

SERVER = Path(__file__).resolve().parent.parent / "openai_server.py"
CAPACITY = 600            # tokens
ANSWER = 120              # max_tokens asked: the room the answer is promised (under CAPACITY // 4)
SUMMARY = "SUMMARY: prose first, then a block of code."
CODE = "~" * 300          # the estimate counts 75 tokens, the engine 375

MOCK_ENGINE = r'''
import json, os, sys
out, inp = sys.stdout.buffer, sys.stdin.buffer
cap = int(os.environ["MOCK_CTX"])
out.write(b"\x01\x01READY\x01\x01\n" + b"STAT 0 0 0 0 0\n"); out.flush()

def log(entry):
    with open(os.environ["MOCK_LOG"], "a") as f:
        f.write(json.dumps(entry) + "\n")

while True:
    line = inp.readline()
    if not line: break
    f = line.decode().strip().split()
    if not f or f[0] != "SUBMIT": continue
    rid, plen, max_tok = f[1], int(f[3]), int(f[4])
    prompt = inp.read(plen).decode("utf-8", "replace"); inp.read(1)
    tokens = (len(prompt.encode()) + 3) // 4 + prompt.count("~")
    if tokens >= cap:
        log({"prompt": prompt, "tokens": tokens, "refused": True})
        out.write(("ERROR %s CONTEXT_EXCEEDED prompt_tokens=%d requested=%d capacity=%d\n"
                   % (rid, tokens, max_tok, cap)).encode()); out.flush()
        continue
    log({"prompt": prompt, "tokens": tokens, "refused": False, "max_tokens": max_tok})
    out.write(("ACCEPT %s %d\n" % (rid, tokens)).encode()); out.flush()
    text = (SUMMARY if "Summarize our conversation so far" in prompt
            else "Noted, turn answered.")
    data = text.encode()
    out.write(("DATA %s %d\n" % (rid, len(data))).encode() + data + b"\n")
    out.write(("DONE %s STAT %d 1.0 50.0 1.0 %d 0\n" % (rid, len(text.split()), tokens)).encode())
    out.flush()
'''.replace("SUMMARY", repr(SUMMARY))


def prose(topic):
    return f"Topic {topic}: " + ("lorem ipsum dolor sit amet " * 8).strip()


def conversation(topic):
    """two turns of prose, then code: about 600 characters before the code"""
    return [{"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prose(topic)},
            {"role": "assistant", "content": "Noted: " + prose(topic + 1)},
            {"role": "user", "content": "Write the function."},
            {"role": "assistant", "content": "```\n" + CODE + "\n```"},
            {"role": "user", "content": "Now fix the bug in it."}]


class CompactionOnTheEngineCount(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        (tmp / "config.json").write_text(json.dumps({"model_type": "glm_moe_dsa"}), encoding="utf-8")
        (tmp / "mock_engine.py").write_text(MOCK_ENGINE)
        if os.name == "posix":
            engine = tmp / "mock_engine"
            engine.write_text(f"#!{sys.executable}\n" + MOCK_ENGINE)
            engine.chmod(0o755)
        else:   # Windows runs no shebang: a batch file that starts the mock
            engine = tmp / "mock_engine.cmd"
            engine.write_text(f'@"{sys.executable}" "{tmp / "mock_engine.py"}" %*\r\n')
        cls.log = tmp / "prompts.jsonl"
        cls.log.touch()
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            cls.port = probe.getsockname()[1]
        env = dict(os.environ, MOCK_LOG=str(cls.log), MOCK_CTX=str(CAPACITY), CTX=str(CAPACITY))
        env.pop("COLI_API_KEY", None)
        env.pop("COLI_COMPACT", None)
        cls.server = subprocess.Popen(
            [sys.executable, str(SERVER), "--model", cls.tmp.name, "--engine", str(engine),
             "--port", str(cls.port), "--max-tokens", "256"],
            env=env, stderr=subprocess.DEVNULL)
        cls.base = f"http://127.0.0.1:{cls.port}/v1"
        for _ in range(100):
            try:
                with urllib.request.urlopen(cls.base + "/models", timeout=2) as resp:
                    cls.model = json.loads(resp.read())["data"][0]["id"]
                    break
            except OSError:
                if cls.server.poll() is not None:
                    raise RuntimeError("gateway exited during startup")
                time.sleep(0.1)
        else:
            raise RuntimeError("gateway did not come up")
        # a turn of prose: the gateway measures its tokens a character (a quarter)
        cls.post({"messages": [{"role": "system", "content": "You are a helpful assistant."},
                               {"role": "user", "content": prose(0) + " " + prose(1)}],
                  "max_tokens": 16})

    @classmethod
    def tearDownClass(cls):
        cls.server.terminate()
        cls.server.wait(timeout=5)
        cls.tmp.cleanup()

    @classmethod
    def post(cls, body, stream=False):
        body = dict(body, stream=stream, model=cls.model)
        req = urllib.request.Request(cls.base + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            if not stream:
                return json.loads(resp.read())
            return [json.loads(line[6:]) for line in (raw.decode().strip() for raw in resp)
                    if line.startswith("data: ") and line != "data: [DONE]"]

    def prompts(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def check(self, seen, topic):
        first = seen[0]
        # the estimate let the whole conversation through, and the engine took it ...
        self.assertFalse(first["refused"])
        self.assertIn(prose(topic), first["prompt"])
        # ... at a count that leaves the answer less than its room: turned down at the accept
        self.assertGreater(first["tokens"] + ANSWER, CAPACITY)
        asks = [p for p in seen if "Summarize our conversation so far" in p["prompt"]]
        self.assertTrue(asks, "the gateway never asked for a summary")
        final = seen[-1]
        self.assertIn(SUMMARY, final["prompt"])
        self.assertIn("Now fix the bug in it.", final["prompt"])
        self.assertNotIn(prose(topic), final["prompt"])      # summarized away
        self.assertLessEqual(final["tokens"] + ANSWER, CAPACITY)

    def test_compacts_on_the_engine_count(self):
        start = len(self.prompts())
        reply = self.post({"messages": conversation(10), "max_tokens": ANSWER,
                           "context_compaction": "auto"})
        self.assertEqual(reply["choices"][0]["message"]["content"], "Noted, turn answered.")
        self.assertEqual(reply["compaction"]["summary"], SUMMARY)
        self.check(self.prompts()[start:], 10)

    def test_streaming_compacts_before_anything_is_sent(self):
        start = len(self.prompts())
        events = self.post({"messages": conversation(20), "max_tokens": ANSWER,
                            "context_compaction": "auto"}, stream=True)
        marks = [e for e in events if "compaction" in e]
        self.assertEqual(len(marks), 1)
        self.assertEqual(marks[0]["compaction"]["summary"], SUMMARY)
        text = "".join(c["delta"].get("content", "") for e in events for c in e.get("choices", []))
        self.assertEqual(text, "Noted, turn answered.")     # one answer: the refused turn sent nothing
        self.check(self.prompts()[start:], 20)

    def test_without_compaction_the_engine_keeps_the_prompt(self):
        start = len(self.prompts())
        reply = self.post({"messages": conversation(30), "max_tokens": ANSWER})
        self.assertNotIn("compaction", reply)
        seen = self.prompts()[start:]
        self.assertEqual(len(seen), 1)
        self.assertIn(prose(30), seen[0]["prompt"])


if __name__ == "__main__":
    unittest.main()
