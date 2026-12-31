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


class LoopTest(BudgetCase):
    """COLI_THINK_LOOP: reasoning that repeats itself word for word is ended with a sentence."""

    LOOP = "But maybe the offset is wrong. Let me check the header again, byte by byte. "

    def written(self, text, piece=5, budget=None):
        """The characters fed when the budget calls the block over, None if it never does."""
        budget = budget or ThinkingBudget(None, "</think>")
        for at in range(0, len(text), piece):
            budget.feed(text[at:at + piece])
            if budget.spent():
                return at + piece
        return None

    def test_three_exact_copies_over_a_long_stretch_are_a_loop(self):
        lead = "The file starts with a magic number, then the count of the entries. "
        long_block = "".join(f"Step {n}: read entry {n} and compare it. " for n in range(40))
        ruled = "Let me draw the table again.\n" + "-" * 99 + "\n"      # its last characters are the rule's, over and over
        for block, copies in ((self.LOOP, 40), (long_block, 4), ("Wait, ", 400), (ruled, 20)):
            for piece in (1, 5, 11):
                with self.subTest(block=block[:12], piece=piece):
                    end = self.written(lead + block * copies, piece)
                    self.assertIsNotNone(end)
                    seen = end - len(lead)
                    self.assertGreaterEqual(seen, max(3 * len(block), ThinkingBudget.LOOP_SPAN) - len(block))
                    self.assertLessEqual(seen, max(3 * len(block), ThinkingBudget.LOOP_SPAN) + len(block) + 400)

    def test_reasoning_that_only_looks_alike_is_left_alone(self):
        for text in (self.LOOP * 15,                                                    # too short a stretch
                     "".join(f"Row {n}: value {n * 7 % 13}, checked. " for n in range(400)),   # a table
                     "".join(self.LOOP + f"Try {n}. " for n in range(60)),               # a new word each time
                     (self.LOOP * 30)[:1200] + "Found it: the count is little endian. " * 2,
                     # no words in what repeats: a rule, blank lines, a dump, an empty table, a grid
                     "-" * 4000, "\n" * 4000, "00 " * 1500, "|   |   |   |\n" * 300, ("0 " * 30 + "\n") * 60):
            with self.subTest(text=text[-30:]):
                self.assertIsNone(self.written(text))

    def test_the_block_ends_with_the_sentence_and_the_answer_continues(self):
        loop = [self.LOOP] * 40
        for arch, head, close in (("glm", [], "</think>"), ("nemochonk", ["[THINK]"], "[/THINK]")):
            with self.subTest(arch=arch), patch.dict("os.environ", {"COLI_THINK_LOOP": "1"}):
                turns = Turns({"text": head + loop, "late": ["But "]}, {"text": ["Done."]})
                engine = self.engine(turns, arch)
                out = []
                engine.generate("P<think>", 90000, 0.5, 0.9, out.append,
                                think_budget=thinking_budget(None, "thinking_budget", True, True))
                self.assertEqual(turns.controls, ["STOP"])
                self.assertTrue("".join(out).endswith("But " + ThinkingBudget.LOOP_ESCAPE + "</think>Done."))
                self.assertTrue(turns.submits[1][1].endswith("But " + ThinkingBudget.LOOP_ESCAPE + close))
                # the same passage in the answer is the client's: it asked for it, or cuts it itself
                turns = Turns({"text": head + ["ok", close] + loop})
                engine = self.engine(turns, arch)
                engine.generate("P<think>", 90000, 0.5, 0.9, out.append,
                                think_budget=thinking_budget(None, "thinking_budget", True, True))
                self.assertEqual((len(turns.submits), turns.controls), (1, []))

    def test_a_loop_ends_the_block_before_its_limit_and_a_second_block_has_what_is_left(self):
        """A model that opens its own blocks may open another after the loop."""
        for limit, second in ((60, ["[THINK]"] + ["b"] * 40), (None, ["[THINK]"] + [self.LOOP] * 40)):
            with self.subTest(limit=limit), patch.dict("os.environ", {"COLI_THINK_LOOP": "1"}):
                turns = Turns({"text": ["[THINK]"] + [self.LOOP] * 40, "late": []},
                              {"text": second, "late": []}, {"text": ["Done."]})
                engine = self.engine(turns, "nemochonk")
                out = []
                engine.generate("P", 90000, 0.5, 0.9, out.append,
                                think_budget=thinking_budget(limit, "thinking_budget", True, True))
                self.assertEqual(turns.controls, ["STOP", "STOP"])
                self.assertEqual("".join(out).count(ThinkingBudget.LOOP_ESCAPE), 1 if limit else 2)
                self.assertTrue("".join(out).endswith("</think>Done."))
                self.assertEqual(turns.submits[2][1].count("[/THINK]"), 2)

    def test_a_loop_in_the_answer_is_not_the_budgets(self):
        budget = ThinkingBudget(None, "</think>")
        budget.feed("short</think>")
        self.assertIsNone(self.written(self.LOOP * 60, budget=budget))

    def test_a_limit_still_ends_the_block_without_the_sentence(self):
        budget = ThinkingBudget(4, "</think>")
        for piece in ("a", "b", "c", "d"):
            budget.feed(piece)
        self.assertTrue(budget.spent())
        self.assertEqual(budget.ending(), "</think>")

    def test_the_switch_covers_requests_without_a_budget(self):
        with patch("openai_server.ARCH", "glm"), patch("openai_server.CHAT_FLAVOR", None):
            for value, on in ((None, False), ("0", False), ("1", True)):
                env = {} if value is None else {"COLI_THINK_LOOP": value}
                with self.subTest(value=value), patch.dict("os.environ", env):
                    if value is None:
                        openai_server.os.environ.pop("COLI_THINK_LOOP", None)
                    budget = thinking_budget(None, "thinking_budget", True, True)
                    self.assertEqual(budget is not None, on)
                    named = thinking_budget(50, "thinking_budget", True, True)
                    self.assertEqual((named.limit, named.escapes), (50, on))
                    self.assertIsNone(thinking_budget(None, "thinking_budget", True, False))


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

    def test_nemochonk_is_read_and_closed_in_its_own_markers(self):
        def turn(turns, limit):
            engine = self.engine(turns, arch="nemochonk")
            out = []
            engine.generate("P", 100, 0.5, 0.9, out.append,
                            think_budget=thinking_budget(limit, "thinking_budget", True, True))
            return "".join(out)

        turns = Turns({"text": ["[THINK]", "a", "b"], "late": ["c"]}, {"text": ["ok"]})
        self.assertEqual(turn(turns, 3), "<think>abc</think>ok")
        self.assertEqual(turns.submits[1][1], "P[THINK]abc[/THINK]")
        # a block the model ends in time: the answer after it is not counted
        turns = Turns({"text": ["[THINK]", "a", "[/THINK]"] + ["x"] * 20})
        self.assertEqual(turn(turns, 5), "<think>a</think>" + "x" * 20)
        self.assertEqual((len(turns.submits), turns.controls), (1, []))

    def inkling2_turn(self, turns, limit=3, tools=False):
        engine = self.engine(turns, arch="inkling")
        self.enterContext(patch("openai_server.CHAT_FLAVOR", "inkling2"))
        out = []
        engine.generate("P", 100, 0.5, 0.9, out.append,
                        think_budget=thinking_budget(limit, "thinking_budget", True, True, tools=tools))
        return "".join(out)

    def test_inkling2_s_reasoning_part_is_ended_and_its_text_part_opened(self):
        """Inkling-2 opens its turn and its reasoning part itself: the budget counts from the part's
        marker on, and the turn continues where the template puts the answer, a text part."""
        head = ["<|message_model|>", "<|content_thinking|>"]
        turns = Turns({"text": head + ["a", "b"], "late": ["c"]},
                      {"text": ["ok", "<|end_message|>", "<|content_model_end_sampling|>"]})
        text = self.inkling2_turn(turns)
        ending = "<|end_message|><|message_model|><|content_text|>"
        self.assertEqual(text, "".join(head) + "abc" + ending + "ok<|end_message|><|content_model_end_sampling|>")
        self.assertEqual(turns.controls, ["STOP"])
        self.assertEqual(turns.submits[1][1], "P" + "".join(head) + "abc" + ending)
        self.assertEqual(openai_server.split_inkling2(text), ("ok", "abc"))

    def test_inkling2_s_reasoning_that_ends_by_itself_is_one_request(self):
        """Ended in time, the part may be followed by a tool call: nothing after it is counted."""
        for after in (["<|message_model|>", "<|content_text|>"] + ["x"] * 6,
                      ["<|message_model|>f", "<|content_invoke_tool_json|>"] + ["{}"] * 6):
            with self.subTest(after=after[1]):
                turns = Turns({"text": ["<|message_model|>", "<|content_thinking|>", "a",
                                        "<|end_message|>"] + after})
                self.inkling2_turn(turns)
                self.assertEqual((len(turns.submits), turns.controls), (1, []))

    def test_inkling2_with_tools_opens_the_next_part_itself(self):
        """With tools offered the reasoning part is ended and the model opens the next part: sent into
        a text part, Inkling-2-Mini said what it would look up and ended its turn without the call."""
        head = ["<|message_model|>", "<|content_thinking|>"]
        call = ["get_weather", "<|content_invoke_tool_json|>", '{"name":"get_weather","args":{}}', "<|end_message|>"]
        turns = Turns({"text": head + ["a", "b"], "late": ["c"]}, {"text": call})
        text = self.inkling2_turn(turns, tools=True)
        self.assertEqual(turns.controls, ["STOP"])
        self.assertEqual(turns.submits[1][1], "P" + "".join(head) + "abc<|end_message|><|message_model|>")
        self.assertTrue(text.endswith("abc<|end_message|><|message_model|>" + "".join(call)))

    def test_inkling2_with_tools_a_second_reasoning_part_is_ended_at_once(self):
        head = ["<|message_model|>", "<|content_thinking|>"]
        turns = Turns({"text": head + ["a", "b"], "late": ["c"]},
                      {"text": ["<|content_thinking|>", "more"], "late": ["x"]},
                      {"text": ["ok", "<|end_message|>"]})
        text = self.inkling2_turn(turns, tools=True)
        self.assertEqual(turns.controls, ["STOP", "STOP"])
        self.assertEqual(turns.submits[2][1], turns.submits[1][1] + "<|content_thinking|>morex"
                         + "<|end_message|><|message_model|><|content_text|>")
        self.assertEqual(openai_server.split_inkling2(text), ("ok", "abcmorex"))
        self.assertEqual(len(turns.submits), 3)

    def test_inkling2_s_turn_opened_as_text_is_not_counted(self):
        for prompt_opened in (False, True):   # thinking off: the prompt opened the text part
            with self.subTest(prompt_opened=prompt_opened):
                turns = Turns({"text": ([] if prompt_opened else ["<|message_model|>", "<|content_text|>"])
                                       + ["x"] * 9})
                self.inkling2_turn(turns)
                self.assertEqual((len(turns.submits), turns.controls), (1, []))


class RequestTest(BudgetCase):
    def test_each_family_ends_its_reasoning_as_its_template_does(self):
        for arch, flavor, want in (
                ("glm", None, "</think>"), ("glm53", None, "</think>"), ("mimo", None, "</think>"),
                ("deepseek_v4", None, "</think>"), ("qwen38", "qwen4", "</think>"),
                ("qwen36", "lfm3", "</think>"), ("qwen38", None, "\n</think>\n\n"),
                ("qwen36", None, "\n</think>\n\n"), ("qwen36", "qwen38", "\n</think>\n\n"),
                ("hy4_flash", None, openai_server.HY4_THINK_CLOSE), ("ergo", None, "<ctrl2>"),
                ("glm", "mistral_large4", "[/THINK]"), ("nemochonk", None, "[/THINK]"), ("inkling", None, None),
                ("inkling", "inkling2", "<|end_message|><|message_model|><|content_text|>"), ("kimi", None, None),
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

    def test_inkling2_chat_completion(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                base = self.serve({"text": ["<|message_model|>", "<|content_thinking|>", "r1", "r2"], "late": ["r3"]},
                                  {"text": ["an", "swer", "<|end_message|>", "<|content_model_end_sampling|>"]},
                                  arch="inkling")
                self.enterContext(patch("openai_server.CHAT_FLAVOR", "inkling2"))
                with _post_chat(base, dict(self.CHAT, thinking_budget=3, stream=stream)) as response:
                    if stream:
                        events = [json.loads(line[6:]) for line in response.read().decode().splitlines()
                                  if line.startswith("data: {")]
                        deltas = [e["choices"][0]["delta"] for e in events if e["choices"]]
                        got = ("".join(d.get("reasoning_content") or "" for d in deltas),
                               "".join(d.get("content") or "" for d in deltas))
                    else:
                        message = json.load(response)["choices"][0]["message"]
                        got = (message["reasoning_content"], message["content"])
                self.assertEqual(got, ("r1r2r3", "answer"))
                self.assertEqual(self.turns.controls, ["STOP"])
                self.assertTrue(self.turns.submits[1][1].endswith(
                    "<|content_thinking|>r1r2r3<|end_message|><|message_model|><|content_text|>"))

    def test_inkling2_tool_call_after_the_budget(self):
        base = self.serve({"text": ["<|message_model|>", "<|content_thinking|>", "r1", "r2"], "late": ["r3"]},
                          {"text": ["get_weather", "<|content_invoke_tool_json|>",
                                    '{"name":"get_weather","args":{"city":"Rome"}}', "<|end_message|>",
                                    "<|content_model_end_sampling|>"]}, arch="inkling")
        self.enterContext(patch("openai_server.CHAT_FLAVOR", "inkling2"))
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}}}}}]
        with _post_chat(base, dict(self.CHAT, thinking_budget=3, tools=tools)) as response:
            choice = json.load(response)["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["reasoning_content"], "r1r2r3")
        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"]))
                          for c in choice["message"]["tool_calls"]], [("get_weather", {"city": "Rome"})])
        self.assertTrue(self.turns.submits[1][1].endswith("r1r2r3<|end_message|><|message_model|>"))

    def test_a_family_whose_block_the_gateway_cannot_end(self):
        base = self.serve({"text": ["ok"]}, arch="inkling")
        status, error = _error_body(self, lambda: _post_chat(base, dict(self.CHAT, thinking_budget=4)))
        self.assertEqual((status, error["code"]), (400, "unsupported_parameter"))
        # the Anthropic API asks every thinking request for a budget: served without one, as before
        with _post_json(base, "/v1/messages", self.ANTHROPIC) as response:
            self.assertEqual(response.status, 200)


if __name__ == "__main__":
    unittest.main()
