"""`thinking_budget`: a limit on reasoning tokens kept by the gateway.

The engine is never told about the budget. When the reasoning reaches it the gateway sends
STOP, and continues the turn with a second SUBMIT whose prompt is the first one, everything
the engine wrote, and the template's own end of the reasoning block. These tests read both
frames off the wire, and the replies both chat APIs build from them."""
import json
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import openai_server
from openai_server import APIError, Engine, ThinkingBudget, think_close, thinking_budget
from test_openai_server import FakeProcess, _error_body, _post_chat, _post_json, _spawn_test_server


class Turns:
    """An engine on the wire: each SUBMIT gets the next script. A script that is not finished
    when it runs out waits for the STOP, writes `late` (the tokens already on their way) and
    ends; a finished one ends by itself."""

    def __init__(self, *scripts):
        self.scripts = list(scripts)
        self.submits = []
        self.controls = []
        self.waiting = None

    def __call__(self, process, frame):
        head, _, rest = frame.partition(b"\n")
        fields = head.split()
        if fields[0] == b"SUBMIT":
            self.submits.append((head.decode(), rest[:int(fields[3])].decode()))
            script = self.scripts.pop(0)
            self._data(process, fields[1], script["text"])
            if script.get("late") is None:
                self._done(process, fields[1], len(script["text"]), script.get("limited", 0))
            else:
                self.waiting = script
        else:
            self.controls.append(fields[0].decode())
            script, self.waiting = self.waiting, None
            if script is not None:
                self._data(process, fields[1], script["late"])
                self._done(process, fields[1], len(script["text"]) + len(script["late"]), 0)

    @staticmethod
    def _data(process, request_id, pieces):
        for piece in pieces:
            data = piece if isinstance(piece, bytes) else piece.encode()
            process.stdout.feed(b"DATA " + request_id + b" %d\n" % len(data) + data + b"\n")

    @staticmethod
    def _done(process, request_id, tokens, limited):
        process.stdout.feed(b"DONE " + request_id + b" STAT %d 10.0 0 1.0 7 %d\n" % (tokens, limited))


class BudgetCase(unittest.TestCase):
    def engine(self, turns, arch="glm"):
        self.enterContext(patch("openai_server.ARCH", arch))
        self.enterContext(patch("openai_server.CHAT_FLAVOR", None))
        with patch("openai_server.subprocess.Popen", return_value=FakeProcess(turns)):
            engine = Engine("engine", "model")
        self.addCleanup(engine.close)
        return engine


class WireTest(BudgetCase):
    def run_turn(self, turns, limit=3, max_tokens=100, **kwargs):
        engine = self.engine(turns)
        out = []
        budget = ThinkingBudget(limit, "</think>") if limit else None
        stats = engine.generate("P<think>", max_tokens, 0.5, 0.9, out.append, think_budget=budget, **kwargs)
        return "".join(out), stats

    def test_reasoning_is_stopped_and_the_answer_continues_from_it(self):
        turns = Turns({"text": ["a", "b", "c"], "late": ["d"]}, {"text": ["ans", "wer"]})
        text, stats = self.run_turn(turns)
        self.assertEqual(text, "abcd</think>answer")
        self.assertEqual(turns.controls, ["STOP"])
        # 100 - the 4 tokens written - the 8 bytes that bound the marker's tokens
        self.assertEqual(turns.submits, [("SUBMIT 1 0 8 100 0.5 0.9", "P<think>"),
                                         ("SUBMIT 2 0 20 88 0.5 0.9", "P<think>abcd</think>")])
        self.assertEqual((stats["prompt_tokens"], stats["completion_tokens"]), (7, 6))
        self.assertFalse(stats["length_limited"])
        self.assertAlmostEqual(stats["tokens_per_second"], 10.0)

    def test_reasoning_that_ends_in_time_is_one_request(self):
        for pieces in (["a", "b", "</think>", "x", "y", "z", "w"], ["a", "b</th", "ink>", "x", "y", "z"]):
            with self.subTest(pieces=pieces):
                turns = Turns({"text": pieces})
                text, stats = self.run_turn(turns)
                self.assertEqual(text, "".join(pieces))
                self.assertEqual((len(turns.submits), turns.controls), (1, []))
                self.assertEqual(stats["completion_tokens"], len(pieces))

    def test_reasoning_that_ends_in_the_late_tokens_gets_no_second_marker(self):
        turns = Turns({"text": ["a", "b", "c"], "late": ["</think>", "Hi"]}, {"text": [" there"]})
        text, _stats = self.run_turn(turns)
        self.assertEqual(text, "abc</think>Hi there")
        self.assertEqual(turns.submits[1][1], "P<think>abc</think>Hi")

    def test_a_character_the_stop_cut_short_is_dropped(self):
        for late in ([b"\xe2\x82"], ["\ufffd"]):      # as the engine's bytes, or ended by the engine
            with self.subTest(late=late):
                turns = Turns({"text": ["a", "b", "c"], "late": ["d"] + late}, {"text": ["ok"]})
                text, _stats = self.run_turn(turns)
                self.assertEqual(text, "abcd</think>ok")
                self.assertEqual(turns.submits[1][1], "P<think>abcd</think>")

    def test_a_marker_the_stop_cut_short_is_completed(self):
        for late, ending in (("</thi", "nk>"), ("x <", "</think>")):
            with self.subTest(late=late):
                turns = Turns({"text": ["a", "b", "c"], "late": [late]}, {"text": ["ok"]})
                text, _stats = self.run_turn(turns)
                self.assertEqual(text, "abc" + late + ending + "ok")
        budget = ThinkingBudget(1, "\n</think>\n\n")
        budget.feed("a</th")
        self.assertEqual(budget.ending(), "ink>\n\n")

    def test_no_room_left_is_a_length_stop(self):
        turns = Turns({"text": ["a", "b", "c"], "late": ["d"]})
        text, stats = self.run_turn(turns, max_tokens=12)
        self.assertEqual((text, len(turns.submits)), ("abcd", 1))
        self.assertTrue(stats["length_limited"])

    def test_a_client_stop_in_the_late_tokens_ends_the_turn(self):
        turns = Turns({"text": ["a", "b", "c"], "late": ["END"]})
        seen = []
        engine = self.engine(turns)
        engine.generate("P", 100, 0.5, 0.9, seen.append, stopped=lambda: "END" in seen,
                        think_budget=ThinkingBudget(3, "</think>"))
        self.assertEqual(len(turns.submits), 1)

    def test_a_client_that_left_gets_no_second_request(self):
        turns = Turns({"text": ["a", "b", "c"], "late": ["d"]})
        with self.assertRaises(openai_server.ClientCancelled):
            self.run_turn(turns, cancelled=lambda: turns.controls == ["STOP"])
        self.assertEqual(len(turns.submits), 1)

    def test_without_a_budget_the_wire_is_unchanged(self):
        turns = Turns({"text": ["a"] * 9})
        text, _stats = self.run_turn(turns, limit=None)
        self.assertEqual(text, "a" * 9)
        self.assertEqual(turns.submits, [("SUBMIT 1 0 8 100 0.5 0.9", "P<think>")])
        self.assertEqual(turns.controls, [])

    def test_mistral_large4_is_read_and_closed_in_its_own_markers(self):
        turns = Turns({"text": ["[THINK]", "a", "b"], "late": ["c"]}, {"text": ["ok"]})
        engine = self.engine(turns)
        with patch("openai_server.CHAT_FLAVOR", "mistral_large4"):
            out = []
            engine.generate("P", 100, 0.5, 0.9, out.append,
                            think_budget=thinking_budget(3, "thinking_budget", True, True))
        self.assertEqual("".join(out), "<think>abc</think>ok")
        self.assertEqual(turns.submits[1][1], "P[THINK]abc[/THINK]")


class RequestTest(BudgetCase):
    def test_each_family_ends_its_reasoning_as_its_template_does(self):
        for arch, flavor, want in (
                ("glm", None, "</think>"), ("glm53", None, "</think>"), ("mimo", None, "</think>"),
                ("deepseek_v4", None, "</think>"), ("qwen38", "qwen4", "</think>"),
                ("qwen36", "lfm3", "</think>"), ("qwen38", None, "\n</think>\n\n"),
                ("qwen36", None, "\n</think>\n\n"), ("qwen36", "qwen38", "\n</think>\n\n"),
                ("hy4_flash", None, openai_server.HY4_THINK_CLOSE), ("ergo", None, "<ctrl2>"),
                ("glm", "mistral_large4", "[/THINK]"), ("inkling", None, None), ("kimi", None, None),
                ("qwen36", "muse", None), ("qwen36", "flint", None), ("olmoe", None, None),
                ("qwen36", "qwen3_coder", None)):
            with self.subTest(arch=arch, flavor=flavor), patch("openai_server.ARCH", arch), \
                    patch("openai_server.CHAT_FLAVOR", flavor):
                self.assertEqual(think_close(), want)

    def test_the_ending_is_the_one_the_thinking_off_prompt_is_rendered_with(self):
        for arch, flavor in (("glm", None), ("qwen38", "qwen4"), ("qwen38", None), ("qwen36", None),
                             ("mimo", None), ("qwen36", "lfm3")):
            with self.subTest(arch=arch, flavor=flavor), patch("openai_server.ARCH", arch), \
                    patch("openai_server.CHAT_FLAVOR", flavor):
                messages = [{"role": "user", "content": "q"}]
                closed = openai_server.render_chat_for_arch(messages, False, None)
                self.assertTrue(closed.endswith(think_close()), closed[-40:])

    def test_a_value_that_is_not_a_positive_integer_is_refused(self):
        for value in (0, -1, 1.5, "10", True):
            with self.subTest(value=value), self.assertRaises(APIError):
                thinking_budget(value, "thinking_budget", True, True)

    def test_the_server_default_applies_where_it_can(self):
        with patch.dict("os.environ", {"COLI_THINK_BUDGET": "5"}):
            self.assertEqual(thinking_budget(None, "thinking_budget", True, True).limit, 5)
            self.assertEqual(thinking_budget(9, "thinking_budget", True, True).limit, 9)
            self.assertIsNone(thinking_budget(None, "thinking_budget", True, False))
            self.assertIsNone(thinking_budget(None, "thinking_budget", True, True, logprobs=2))
            with patch("openai_server.ARCH", "kimi"):
                self.assertIsNone(thinking_budget(None, "thinking_budget", True, True))
        for value in ("", "0", "-3", "many"):
            with patch.dict("os.environ", {"COLI_THINK_BUDGET": value}):
                self.assertIsNone(thinking_budget(None, "thinking_budget", True, True))


class HttpTest(BudgetCase):
    def serve(self, *scripts, arch="glm"):
        self.turns = Turns(*scripts)
        return _spawn_test_server(self, self.engine(self.turns, arch), max_tokens=100)

    SCRIPTS = ({"text": ["r1", "r2"], "late": ["r3"]}, {"text": ["an", "swer"]})
    CHAT = {"model": "test-model", "messages": [{"role": "user", "content": "q"}], "enable_thinking": True}
    ANTHROPIC = {"model": "test-model", "max_tokens": 50, "messages": [{"role": "user", "content": "q"}],
                 "thinking": {"type": "enabled", "budget_tokens": 2}}

    def test_chat_completion(self):
        for body in ({"thinking_budget": 2}, {"chat_template_kwargs": {"thinking_budget": 2}}):
            with self.subTest(body=body):
                base = self.serve(*self.SCRIPTS)
                with _post_chat(base, dict(self.CHAT, **body)) as response:
                    reply = json.load(response)
                choice = reply["choices"][0]
                self.assertEqual(choice["message"]["reasoning_content"], "r1r2r3")
                self.assertEqual(choice["message"]["content"], "answer")
                self.assertEqual(choice["finish_reason"], "stop")
                self.assertEqual(reply["usage"]["completion_tokens"], 5)

    def test_chat_completion_stream(self):
        for tools in ({}, {"tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}]}):
            with self.subTest(tools=bool(tools)):
                base = self.serve(*self.SCRIPTS)
                with _post_chat(base, dict(self.CHAT, thinking_budget=2, stream=True, **tools)) as response:
                    events = [json.loads(line[6:]) for line in response.read().decode().splitlines()
                              if line.startswith("data: {")]
                deltas = [e["choices"][0]["delta"] for e in events if e["choices"]]
                self.assertEqual("".join(d.get("reasoning_content") or "" for d in deltas), "r1r2r3")
                self.assertEqual("".join(d.get("content") or "" for d in deltas), "answer")

    def test_anthropic_budget_tokens(self):
        base = self.serve(*self.SCRIPTS)
        with _post_json(base, "/v1/messages", self.ANTHROPIC) as response:
            reply = json.load(response)
        self.assertEqual([b.get("thinking") or b.get("text") for b in reply["content"]], ["r1r2r3", "answer"])
        self.assertEqual(reply["stop_reason"], "end_turn")
        self.assertEqual(reply["usage"]["output_tokens"], 5)

    def test_anthropic_stream(self):
        base = self.serve(*self.SCRIPTS)
        with _post_json(base, "/v1/messages", dict(self.ANTHROPIC, stream=True)) as response:
            events = [json.loads(line[6:]) for line in response.read().decode().splitlines()
                      if line.startswith("data: {")]
        deltas = [e["delta"] for e in events if e["type"] == "content_block_delta"]
        self.assertEqual("".join(d.get("thinking", "") for d in deltas), "r1r2r3")
        self.assertEqual("".join(d.get("text", "") for d in deltas), "answer")

    def test_refusals(self):
        base = self.serve()
        for body, param in (({"thinking_budget": 0}, "thinking_budget"),
                            ({"thinking_budget": 4, "logprobs": True, "top_logprobs": 1}, "thinking_budget")):
            with self.subTest(body=body):
                status, error = _error_body(self, lambda: _post_chat(base, dict(self.CHAT, **body)))
                self.assertEqual((status, error["param"]), (400, param))
        self.assertEqual(self.turns.submits, [])

    def test_a_family_whose_block_the_gateway_cannot_end(self):
        base = self.serve({"text": ["ok"]}, arch="inkling")
        status, error = _error_body(self, lambda: _post_chat(base, dict(self.CHAT, thinking_budget=4)))
        self.assertEqual((status, error["code"]), (400, "unsupported_parameter"))
        # the Anthropic API asks every thinking request for a budget: served without one, as before
        with _post_json(base, "/v1/messages", self.ANTHROPIC) as response:
            self.assertEqual(response.status, 200)


if __name__ == "__main__":
    unittest.main()
