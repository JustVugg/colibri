"""End-to-end DeepSeek V4.1 tool-calling test for the OpenAI gateway.

Mirrors test_openai_tools_v4_e2e.py against the deepseek_v41 arch: tool
declaration in the checkpoint's native DSML encoding (v41_dsml.py, vendored
from the DeepSeek-V4.1-Flash reference), DSML marker suppression in streamed
deltas, tool_calls in both response shapes, and the <tool_result> round trip.
Runs against a mock engine speaking the SERVE wire protocol; no real
checkpoint needed.

The second class needs no server at all: it renders the checkpoint's own
encoding test cases and compares them byte for byte with the vendor's expected
prompts, which is the only check that catches a tag name drifting by one
character.
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVER = HERE.parent / "openai_server.py"
sys.path.insert(0, str(HERE.parent))

ASSISTANT = "<｜Assistant｜>"

# Mock engine: replies are keyed on the prompt so one process covers every case.
# Prompts received are appended to MOCK_LOG for assertions on the rendering.
# Note the space inside every tag name: that is V4.1's format, not a typo.
MOCK_ENGINE = r'''#!/usr/bin/env python3
import sys, os
out, inp = sys.stdout.buffer, sys.stdin.buffer
out.write(b"\x01\x01READY\x01\x01\n" + b"STAT 0 0 0 0 0\n"); out.flush()

DSML = ("\n\n<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"get_weather\">\n"
        "<｜DSML｜ parameter name=\"location\" string=\"true\">Rome</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"unit\" string=\"true\">celsius</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>")

def reply(rid, text, chunks=1):
    data = text.encode("utf-8")
    n = max(1, len(data) // chunks)
    for i in range(0, len(data), n):
        part = data[i:i+n]
        out.write(("DATA %s %d\n" % (rid, len(part))).encode() + part + b"\n"); out.flush()
    out.write(("DONE %s STAT %d 1.0 50.0 10.0 42 0\n" % (rid, len(text.split()))).encode())
    out.flush()

while True:
    line = inp.readline()
    if not line: break
    f = line.decode().strip().split()
    if not f or f[0] != "SUBMIT": continue
    rid, plen = f[1], int(f[3])
    prompt = inp.read(plen).decode("utf-8", "replace"); inp.read(1)
    with open(os.environ["MOCK_LOG"], "a") as log:
        log.write(prompt + "\n\x00\n")
    if "<tool_result>" in prompt:
        reply(rid, "25 degrees and sunny in Rome.")
    elif "weather in Rome" in prompt:
        reply(rid, DSML, chunks=12)   # split across chunks: suppression must hold
    else:
        reply(rid, "Hello from the mock V4.1 engine.")
'''

TOOLS = [{"type": "function", "function": {
    "name": "get_weather",
    "description": "Current weather for a city",
    "parameters": {"type": "object",
                   "properties": {"location": {"type": "string"}, "unit": {"type": "string"}},
                   "required": ["location"]}}}]


@unittest.skipUnless(os.name == "posix",
                     "the mock engine is a shebang script the gateway execs directly")
class ToolCallingV41E2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        (Path(cls.tmp.name) / "config.json").write_text(
            json.dumps({"model_type": "deepseek_v41"}), encoding="utf-8")
        mock = Path(cls.tmp.name) / "mock_engine.py"
        mock.write_text(MOCK_ENGINE)
        mock.chmod(0o755)
        cls.mock_log = Path(cls.tmp.name) / "prompts.log"
        cls.mock_log.touch()
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            cls.port = probe.getsockname()[1]
        env = dict(os.environ, MOCK_LOG=str(cls.mock_log))
        env.pop("COLI_API_KEY", None)
        # This protocol mock has no weights to plan; choose its cap explicitly.
        cls.server = subprocess.Popen(
            [sys.executable, str(SERVER), "--model", cls.tmp.name,
             "--engine", str(mock), "--arch", "deepseek_v41", "--port", str(cls.port),
             "--cap", "8"],
            env=env, stderr=subprocess.DEVNULL)
        cls.base = f"http://127.0.0.1:{cls.port}/v1"
        for _ in range(100):
            try:
                with urllib.request.urlopen(cls.base + "/models", timeout=2):
                    pass
                return
            except OSError:
                if cls.server.poll() is not None:
                    raise RuntimeError("gateway exited during startup")
                import time
                time.sleep(0.1)
        raise RuntimeError("gateway did not come up")

    @classmethod
    def tearDownClass(cls):
        cls.server.terminate()
        cls.server.wait(timeout=5)
        cls.tmp.cleanup()

    def post(self, body, path="/chat/completions"):
        req = urllib.request.Request(
            self.base + path, json.dumps(body).encode(),
            {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())

    def model_id(self):
        with urllib.request.urlopen(self.base + "/models", timeout=5) as resp:
            return json.loads(resp.read())["data"][0]["id"]

    def test_tool_call_non_stream(self):
        out = self.post({"model": self.model_id(),
                         "messages": [{"role": "user", "content": "weather in Rome?"}],
                         "tools": TOOLS, "temperature": 0, "max_tokens": 128})
        choice = out["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        calls = choice["message"].get("tool_calls") or []
        self.assertEqual(len(calls), 1)
        fn = calls[0]["function"]
        self.assertEqual(fn["name"], "get_weather")
        self.assertEqual(json.loads(fn["arguments"]), {"location": "Rome", "unit": "celsius"})

    def test_tool_result_round_trip(self):
        mid = self.model_id()
        msgs = [{"role": "user", "content": "weather in Rome?"}]
        out = self.post({"model": mid, "messages": msgs, "tools": TOOLS,
                         "temperature": 0, "max_tokens": 128})
        calls = out["choices"][0]["message"]["tool_calls"]
        msgs.append({"role": "assistant", "content": None, "tool_calls": calls})
        msgs.append({"role": "tool", "tool_call_id": calls[0]["id"],
                     "content": json.dumps({"temp_c": 25})})
        out2 = self.post({"model": mid, "messages": msgs, "tools": TOOLS,
                          "temperature": 0, "max_tokens": 128})
        self.assertIn("25", out2["choices"][0]["message"]["content"] or "")
        prompts = self.mock_log.read_text()
        self.assertIn("## Tools", prompts)                         # DSML declaration
        self.assertIn("<｜DSML｜ calls>", prompts)         # native block syntax
        self.assertNotIn("<｜DSML｜calls>", prompts)       # V4 spelling, without the space
        self.assertIn("<tool_result>", prompts)                    # result merged into user turn

    def test_tool_call_streamed_markers_suppressed(self):
        req = urllib.request.Request(
            self.base + "/chat/completions",
            json.dumps({"model": self.model_id(),
                        "messages": [{"role": "user", "content": "weather in Rome?"}],
                        "tools": TOOLS, "temperature": 0, "max_tokens": 128,
                        "stream": True}).encode(),
            {"Content-Type": "application/json"})
        got_calls, leak = False, False
        with urllib.request.urlopen(req, timeout=30) as resp:
            for raw in resp:
                line = raw.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                for choice in json.loads(line[6:])["choices"]:
                    delta = choice.get("delta", {})
                    if delta.get("tool_calls"):
                        got_calls = True
                    elif "DSML" in (delta.get("content") or ""):
                        leak = True
        self.assertTrue(got_calls, "no tool_calls deltas streamed")
        self.assertFalse(leak, "DSML markers leaked into streamed content")

    def test_no_tools_plain_text(self):
        out = self.post({"model": self.model_id(),
                         "messages": [{"role": "user", "content": "hello"}],
                         "temperature": 0, "max_tokens": 64})
        self.assertEqual(out["choices"][0]["message"]["content"],
                         "Hello from the mock V4.1 engine.")

    def test_namespace_tool_with_non_string_function_description_generates(self):
        """The DSML adapter joined namespace.description to function.description.
        A number, list, or object in the latter raised TypeError and became HTTP 500."""
        for description in (5, ["search"], {"summary": "search"}):
            with self.subTest(description=description):
                tools = [{"type": "function",
                          "namespace": {"name": "browser", "description": "Browser tools"},
                          "function": {"name": "search", "description": description}}]
                out = self.post({"model": self.model_id(),
                                 "messages": [{"role": "user", "content": "hello"}],
                                 "tools": tools, "temperature": 0, "max_tokens": 64})
                self.assertEqual(out["choices"][0]["message"]["content"],
                                 "Hello from the mock V4.1 engine.")


class Dsv41VendorEncodingCases(unittest.TestCase):
    """The checkpoint's own encoding test cases, rendered by the gateway.

    fixtures/dsv41_encoding_caseN.json and .txt are copies of
    encoding/tests/test_input_N.json and test_output_N.txt from the
    DeepSeek-V4.1-Flash reference: a conversation and the exact prompt its
    encoder produces for it. A case that ends on an assistant turn is a
    finished conversation: the reference closes that turn with EOS and appends
    nothing, and the gateway renders it as the open turn of a continuation
    (add_generation_prompt=False), the same bytes without the EOS. Where such a
    case answers a plain user turn, the generation prompt is checked too: the
    trailing turn dropped, the assistant header plus the thinking cue the
    reference appends after the preceding user turn.

    Case 3 covers the `latest_reminder` role and tools declared on a
    mid-conversation system message, case 4 the `action` task token. Case 5
    carries multimodal content blocks, which the gateway expands into image
    placeholders upstream of the renderer (expand_dsv41_images), so its test
    runs the expander first.
    """

    @staticmethod
    def _case(number):
        payload = json.loads((HERE / f"fixtures/dsv41_encoding_case{number}.json")
                             .read_text(encoding="utf-8"))
        if isinstance(payload, list):
            payload = {"messages": payload}
        vendor = (HERE / f"fixtures/dsv41_encoding_case{number}.txt").read_text(encoding="utf-8")
        return payload, vendor

    def _assert_case(self, number, reasoning_effort=None):
        import openai_server

        payload, vendor = self._case(number)
        messages = payload["messages"]
        thinking = payload.get("thinking_mode") == "thinking"
        trailing = messages[-1].get("role") == "assistant"
        rendered = openai_server.render_chat_dsv41(
            messages, enable_thinking=thinking, reasoning_effort=reasoning_effort,
            tools=payload.get("tools"), add_generation_prompt=not trailing)
        self.assertEqual(rendered + (openai_server.DSV41_EOS if trailing else ""), vendor)
        if trailing and len(messages) > 1 and not messages[-2].get("task"):
            head = vendor.rfind(ASSISTANT) + len(ASSISTANT)
            self.assertEqual(openai_server.render_chat_dsv41(
                messages[:-1], enable_thinking=thinking, reasoning_effort=reasoning_effort,
                tools=payload.get("tools")), vendor[:head] + ("<think>" if thinking else "</think>"))

    def test_case1_tools_and_tool_result_in_thinking_mode(self):
        # two tools declared, an assistant turn with a DSML call, a tool result
        self._assert_case(1)

    def test_case2_plain_multi_turn_chat(self):
        self._assert_case(2)

    def test_case3_latest_reminder_and_tools_on_a_mid_system_message(self):
        self._assert_case(3)

    def test_case4_action_task(self):
        self._assert_case(4)

    def test_case5_image_blocks_through_the_image_expander(self):
        # three text parts around two images, in thinking mode at the reference's "max"
        # effort, which is the gateway's "xhigh": both are the budget 100
        from unittest import mock
        import openai_server

        payload, vendor = self._case(5)
        # The stub gives each image the shortest span, 2 placeholders. The reference
        # writes one placeholder per image, so the comparison folds each span to one.
        with mock.patch("openai_server._image_bytes_from_url", return_value=b""), \
                mock.patch("openai_server._preprocess_dsv41_image",
                           return_value=(None, 1, 1, 0, 0)):
            messages, images = openai_server.expand_dsv41_images(payload["messages"], None)
        self.assertEqual(len(images), 2)
        rendered = openai_server.render_chat_dsv41(
            messages, enable_thinking=payload["thinking_mode"] == "thinking",
            reasoning_effort="xhigh")
        image = openai_server.DSV41_IMAGE_PLACEHOLDER
        self.assertEqual(rendered.replace(image * 2, image), vendor)

    def test_non_string_tool_call_ids_do_not_break_the_reorder(self):
        """The parallel-call reorder keys a dict by tool-call id: an id that is an object
        or an array raised TypeError (unhashable), which do_POST answered with HTTP 500."""
        import openai_server

        call = {"type": "function", "function": {"name": "f", "arguments": "{}"}}
        for bad in ({"a": 1}, [None]):
            for messages in (
                    [{"role": "user", "content": "hi"},
                     {"role": "assistant", "content": None,
                      "tool_calls": [dict(call, id=bad), dict(call, id="c2")]},
                     {"role": "tool", "tool_call_id": "c2", "content": "two"},
                     {"role": "tool", "tool_call_id": "c1", "content": "one"}],
                    [{"role": "user", "content": "hi"},
                     {"role": "assistant", "content": None,
                      "tool_calls": [dict(call, id="c1"), dict(call, id="c2")]},
                     {"role": "tool", "tool_call_id": "c2", "content": "two"},
                     {"role": "tool", "tool_call_id": bad, "content": "one"}]):
                with self.subTest(bad=bad, where=messages[1]["tool_calls"][0]["id"]):
                    rendered = openai_server.render_chat_dsv41(messages)
                    self.assertIn("two", rendered)
                    self.assertIn("one", rendered)

    def test_tag_names_carry_the_leading_space(self):
        import v41_dsml

        self.assertEqual(v41_dsml.TOOL_CALLS_OPEN, "<｜DSML｜ calls>")
        self.assertEqual(v41_dsml.TOOL_CALL_PREFIX, "<｜DSML｜ invoke")
        block = v41_dsml.render_tool_calls(
            [{"type": "function",
              "function": {"name": "f", "arguments": json.dumps({"a": "x", "b": 2})}}])
        self.assertIn('<｜DSML｜ parameter name="a" string="true">x', block)
        self.assertIn('<｜DSML｜ parameter name="b" string="false">2', block)
        content, calls = v41_dsml.parse_completion_text("said it" + block)
        self.assertEqual(content, "said it")
        self.assertEqual(len(calls), 1)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"a": "x", "b": 2})

    def test_truncated_block_never_reaches_the_client(self):
        import openai_server

        openai_server.ARCH = "deepseek_v41"
        try:
            content, calls = openai_server.parse_dsv41_tool_calls(
                "here you go\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\"")
        finally:
            openai_server.ARCH = "glm"
        self.assertEqual(calls, [])
        self.assertEqual(content, "here you go")


class Dsv41ReferenceRenderRules(unittest.TestCase):
    """Rules of encoding.py's encoder that the five vendor cases do not pin down."""

    BOS, EOS = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"

    @staticmethod
    def effort_line(budget):
        return (f"Reasoning Effort: {budget} (range 1-100, the higher the value, the more "
                f"thorough the reasoning)\n\n")

    def render(self, *args, **kwargs):
        import openai_server
        return openai_server.render_chat_dsv41(*args, **kwargs)

    def test_effort_table_and_integer_budget(self):
        for effort, budget in ((None, 75), ("none", 75), ("minimal", 50), ("low", 50),
                               ("medium", 75), ("high", 75), ("max", 100), ("xhigh", 100),
                               (1, 1), (42, 42), (100, 100)):
            with self.subTest(effort=effort):
                self.assertEqual(
                    self.render([{"role": "user", "content": "question"}],
                                enable_thinking=True, reasoning_effort=effort),
                    self.BOS + "<｜System｜>" + self.effort_line(budget)
                    + "<｜User｜>question<｜Assistant｜><think>")

    def test_unknown_effort_is_a_400_in_both_modes(self):
        import openai_server
        for effort in (-1, 0, 101, "ultra", True, False, 1.5, ["high"]):
            for thinking in (True, False):
                with self.subTest(effort=effort, thinking=thinking):
                    with self.assertRaises(openai_server.APIError) as caught:
                        self.render([{"role": "user", "content": "q"}],
                                    enable_thinking=thinking, reasoning_effort=effort)
                    self.assertEqual((caught.exception.status, caught.exception.param),
                                     (400, "reasoning_effort"))

    def test_mid_conversation_system_message(self):
        prompt = self.render([
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "system", "content": "mid sys"},
        ], enable_thinking=True, reasoning_effort=88)
        self.assertEqual(prompt, self.BOS + "<｜System｜>" + self.effort_line(88)
                         + "sys<｜User｜>q1<｜Assistant｜></think>a1" + self.EOS
                         + "<｜System｜>mid sys<｜Assistant｜><think>")

    def test_tool_results_do_not_end_the_current_turn(self):
        # find_last_user_index skips a user turn made only of tool results, so the turn
        # that called the tool is still the current one and keeps its (empty) reasoning
        messages = [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "lookup", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "value"},
        ]
        prompt = self.render(messages, enable_thinking=True)
        self.assertIn("<｜User｜>q1<｜Assistant｜></think>a1" + self.EOS, prompt)
        self.assertIn("<｜User｜>q2<｜Assistant｜><think></think>", prompt)
        self.assertTrue(prompt.endswith("<tool_result>value</tool_result><｜Assistant｜><think>"))
        later = self.render(messages + [{"role": "user", "content": "q3"}], enable_thinking=True)
        self.assertIn("<｜User｜>q2<｜Assistant｜></think>", later)
        self.assertTrue(later.endswith("q3<｜Assistant｜><think>"))

    def test_no_think_tag_on_a_turn_the_reference_gives_no_header(self):
        # the transition follows a user turn only; an assistant turn right after the
        # leading system message carries neither <｜Assistant｜> nor </think>
        self.assertEqual(
            self.render([{"role": "system", "content": "sys"},
                         {"role": "assistant", "content": "hi"},
                         {"role": "user", "content": "q"}]),
            self.BOS + "<｜System｜>syshi" + self.EOS + "<｜User｜>q<｜Assistant｜></think>")

    def test_non_action_task_ends_on_its_token(self):
        for thinking, head in ((False, ""), (True, "<｜System｜>" + self.effort_line(75))):
            with self.subTest(thinking=thinking):
                prompt = self.render([{"role": "user", "content": "classify me", "task": "query"}],
                                     enable_thinking=thinking)
                self.assertEqual(prompt, self.BOS + head + "<｜User｜>classify me<｜query｜>")

    def test_trailing_reminder_sits_in_the_assistant_slot(self):
        for thinking, head, cue in ((True, "<｜System｜>" + self.effort_line(75), "<think>"),
                                    (False, "", "</think>")):
            with self.subTest(thinking=thinking):
                self.assertEqual(
                    self.render([{"role": "user", "content": "q"},
                                 {"role": "latest_reminder", "content": "R"}],
                                enable_thinking=thinking),
                    self.BOS + head + "<｜User｜>q<｜Assistant｜>" + cue + "<｜latest_reminder｜>R")
                # after an assistant turn no header is open: the generation cue is still due
                self.assertEqual(
                    self.render([{"role": "user", "content": "q"},
                                 {"role": "assistant", "content": "a"},
                                 {"role": "latest_reminder", "content": "R"}],
                                enable_thinking=thinking),
                    self.BOS + head + "<｜User｜>q<｜Assistant｜>" + cue
                    + ("</think>" if thinking else "") + "a" + self.EOS
                    + "<｜latest_reminder｜>R<｜Assistant｜>" + cue)

    def test_unknown_task_and_bad_message_tools_are_400s(self):
        import openai_server
        for messages, param in (
                ([{"role": "user", "content": "x", "task": "nope"}], "messages.0.task"),
                ([{"role": "user", "content": "x", "task": ["query"]}], "messages.0.task"),
                ([{"role": "system", "content": "s", "tools": 5},
                  {"role": "user", "content": "x"}], "messages.0.tools")):
            with self.subTest(param=param):
                with self.assertRaises(openai_server.APIError) as caught:
                    self.render(messages)
                self.assertEqual((caught.exception.status, caught.exception.param), (400, param))

    def test_text_parts_join_with_a_blank_line(self):
        prompt = self.render([{"role": "user", "content": [
            {"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}])
        self.assertEqual(prompt, self.BOS + "<｜User｜>a\n\nb<｜Assistant｜></think>")

    def test_image_placeholder_in_text_is_a_400(self):
        import openai_server
        placeholder = openai_server.DSV41_IMAGE_PLACEHOLDER
        for messages, param in (
                ([{"role": "user", "content": "x" + placeholder}], "messages.0.content"),
                ([{"role": "user", "content": [{"type": "text", "text": placeholder}]}],
                 "messages.0.content.0.text"),
                ([{"role": "assistant", "content": "a", "reasoning_content": placeholder}],
                 "messages.0.reasoning_content")):
            with self.subTest(param=param):
                with self.assertRaises(openai_server.APIError) as caught:
                    openai_server.expand_dsv41_images(messages, None)
                self.assertEqual((caught.exception.status, caught.exception.param), (400, param))


if __name__ == "__main__":
    unittest.main()
