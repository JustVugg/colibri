#!/usr/bin/env python3
"""The gateway's Ergo renderer, reasoning split and tool-call parser.

The expected prompts are written out by hand from the release's chat_template.jinja
(Amazon-FMR/Ergo), which is not vendored here: each turn `Label<ctrl0>...<ctrl100>`, turns
joined by a newline, the template's default system turn when the request has none, the
tool definitions as compact JSON at the end of the first system turn, every assistant turn
with its <ctrl1>reasoning<ctrl2> block and its <ctrl3>{json}<ctrl4> calls, tool results as
`CodeExecutor` turns in the order of the calls, and the cue `\\nAssistant<ctrl0><ctrl1>`
(`<ctrl1><ctrl2>` with thinking off). Stdlib only.
"""
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import openai_server  # noqa: E402
from family_registry import family_by_id, tuning_replay_prompt  # noqa: E402

DEFAULT_SYSTEM = ("System<ctrl0>You are Ergo, a model built by Amazon. You are a helpful agent that "
                  "is good at everything. Do not present yourself as a real human being; act as a "
                  "helpful assistant.")
WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Il meteo di una citta'",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}
SEARCH = {"type": "function", "function": {   # no root `type`: the template adds it first
    "name": "search", "parameters": {"properties": {"query": {"type": "string"}}}}}
NOW = {"type": "function", "function": {"name": "now"}}   # no parameters at all
TOOLS_JSON = ('\nThe tool definition is:\n\n```json\n'
              '[{"type":"function","function":{"name":"get_weather","description":"Il meteo di una '
              'citta\'","parameters":{"type":"object","properties":{"city":{"type":"string"},'
              '"days":{"type":"integer"}},"required":["city"]}}},'
              '{"type":"function","function":{"name":"search","description":"","parameters":'
              '{"type":"object","properties":{"query":{"type":"string"}}}}},'
              '{"type":"function","function":{"name":"now","description":"","parameters":'
              '{"type":"object","properties":{}}}}]\n```')


class ErgoRenderTest(unittest.TestCase):

    def setUp(self):
        self.saved_arch = openai_server.ARCH
        openai_server.ARCH = "ergo"

    def tearDown(self):
        openai_server.ARCH = self.saved_arch

    def render(self, messages, **kwargs):
        return openai_server.render_chat_ergo(messages, **kwargs)

    def test_default_system_turn_and_the_cue(self):
        messages = [{"role": "user", "content": "ciao"}]
        self.assertEqual(self.render(messages),
                         DEFAULT_SYSTEM + "<ctrl100>\nUser<ctrl0>ciao<ctrl100>\nAssistant<ctrl0><ctrl1>")
        self.assertEqual(self.render(messages, enable_thinking=False),
                         DEFAULT_SYSTEM + "<ctrl100>\nUser<ctrl0>ciao<ctrl100>\n"
                         "Assistant<ctrl0><ctrl1><ctrl2>")

    def test_a_system_or_developer_message_replaces_the_default(self):
        for role in ("system", "developer"):
            with self.subTest(role=role):
                got = self.render([{"role": role, "content": "Be brief."},
                                   {"role": "user", "content": [{"type": "text", "text": "h"},
                                                                {"type": "text", "text": "i"}]}])
                self.assertEqual(got, "System<ctrl0>Be brief.<ctrl100>\nUser<ctrl0>hi<ctrl100>\n"
                                      "Assistant<ctrl0><ctrl1>")

    def test_every_assistant_turn_carries_its_reasoning_block(self):
        got = self.render([{"role": "user", "content": "1+1?"},
                           {"role": "assistant", "content": "2", "reasoning_content": "one plus one"},
                           {"role": "user", "content": "2+2?"},
                           {"role": "assistant", "content": "4"},
                           {"role": "user", "content": "3+3?"}])
        self.assertEqual(got, DEFAULT_SYSTEM + "<ctrl100>\nUser<ctrl0>1+1?<ctrl100>\n"
                              "Assistant<ctrl0><ctrl1>one plus one<ctrl2>2<ctrl100>\n"
                              "User<ctrl0>2+2?<ctrl100>\nAssistant<ctrl0><ctrl1><ctrl2>4<ctrl100>\n"
                              "User<ctrl0>3+3?<ctrl100>\nAssistant<ctrl0><ctrl1>")

    def test_tools_go_at_the_end_of_the_first_system_turn(self):
        got = self.render([{"role": "user", "content": "weather?"}], tools=[WEATHER, SEARCH, NOW])
        self.assertEqual(got, DEFAULT_SYSTEM + TOOLS_JSON + "<ctrl100>\nUser<ctrl0>weather?<ctrl100>\n"
                              "Assistant<ctrl0><ctrl1>")
        got = self.render([{"role": "system", "content": "S"}, {"role": "user", "content": "x"},
                           {"role": "system", "content": "S2"}], tools=[WEATHER, SEARCH, NOW])
        self.assertEqual(got, "System<ctrl0>S" + TOOLS_JSON + "<ctrl100>\nUser<ctrl0>x<ctrl100>\n"
                              "System<ctrl0>S2<ctrl100>\nAssistant<ctrl0><ctrl1>")
        # tool_choice "none" offers none
        self.assertNotIn("tool definition", self.render([{"role": "user", "content": "x"}],
                                                        tools=[WEATHER], tool_choice="none"))

    def test_tool_results_follow_their_calls_in_call_order(self):
        got = self.render([
            {"role": "user", "content": "Rome and Milan"},
            {"role": "assistant", "content": "", "reasoning_content": "two calls", "tool_calls": [
                {"id": "a", "type": "function",
                 "function": {"name": "get_weather", "arguments": {"city": "Roma", "days": 3}}},
                {"id": "b", "type": "function",
                 "function": {"name": "get_weather", "arguments": '{"city": "Milano"}'}}]},
            {"role": "tool", "tool_call_id": "b", "content": "rain"},
            {"role": "tool", "tool_call_id": "zz", "content": "orphan"},
            {"role": "tool", "tool_call_id": "a", "content": "sun"},
            {"role": "assistant", "content": "Done."},
            {"role": "tool", "content": "stray"},
            {"role": "user", "content": "thanks"}], tools=[WEATHER])
        tools = TOOLS_JSON.split(',{"type":"function","function":{"name":"search"')[0] + "]\n```"
        self.assertEqual(got, DEFAULT_SYSTEM + tools + "<ctrl100>\nUser<ctrl0>Rome and Milan<ctrl100>\n"
                              "Assistant<ctrl0><ctrl1>two calls<ctrl2>"
                              '<ctrl3>{"name":"get_weather","arguments":{"city":"Roma","days":3}}<ctrl4>'
                              # a client's JSON string is written as it is, as the template does
                              '<ctrl3>{"name":"get_weather","arguments":{"city": "Milano"}}<ctrl4>'
                              "<ctrl100>\nCodeExecutor<ctrl0>sun<ctrl100>\nCodeExecutor<ctrl0>rain<ctrl100>\n"
                              "CodeExecutor<ctrl0>orphan<ctrl100>\nAssistant<ctrl0><ctrl1><ctrl2>Done.<ctrl100>\n"
                              "CodeExecutor<ctrl0>stray<ctrl100>\nUser<ctrl0>thanks<ctrl100>\n"
                              "Assistant<ctrl0><ctrl1>")

    def test_open_turn_is_the_past_turn_without_its_terminator(self):
        got = self.render([{"role": "user", "content": "Write"},
                           {"role": "assistant", "content": "Once upon", "reasoning_content": "story"}],
                          add_generation_prompt=False)
        self.assertEqual(got, DEFAULT_SYSTEM + "<ctrl100>\nUser<ctrl0>Write<ctrl100>\n"
                              "Assistant<ctrl0><ctrl1>story<ctrl2>Once upon")
        self.assertIn("ergo", openai_server.CONTINUATION_FAMILIES)

    def test_bad_requests_are_a_400(self):
        for messages in ([], [{"role": "narrator", "content": "x"}],
                         [{"role": "user", "content": "x"}, {"role": "assistant", "content": "",
                                                             "tool_calls": [{"function": {}}]}]):
            with self.subTest(messages=messages), self.assertRaises(openai_server.APIError):
                self.render(messages)

    def test_dispatch_and_the_tuning_cue_agree(self):
        prompt = openai_server.render_chat_for_arch([{"role": "user", "content": "hello"}],
                                                    enable_thinking=True)
        self.assertEqual(prompt, self.render([{"role": "user", "content": "hello"}]))
        self.assertEqual(tuning_replay_prompt(family_by_id("ergo"), "hello"), prompt)
        self.assertEqual(openai_server.default_reasoning_effort(), "high")   # the template thinks


class ErgoReplyTest(unittest.TestCase):

    def setUp(self):
        self.saved_arch = openai_server.ARCH
        openai_server.ARCH = "ergo"

    def tearDown(self):
        openai_server.ARCH = self.saved_arch

    def test_reasoning_markers_become_the_splitters_markers(self):
        out = []
        feed = openai_server.ml4_think_filter(out.append, (
            (openai_server.ERGO_THINK_OPEN, openai_server.THINK_OPEN),
            (openai_server.ERGO_THINK_CLOSE, openai_server.THINK_CLOSE)))
        for piece in ("thinking hard<ct", "rl2>The answer", " is <ctrl", "1>"):
            feed(piece)
        feed("", True)
        self.assertEqual("".join(out), "thinking hard</think>The answer is <think>")

    def test_calls_back_into_tool_calls(self):
        reply = ('Let me look.<ctrl3>{"name":"get_weather","arguments":{"city":"Roma","days":3}}<ctrl4>'
                 '<ctrl3>{"name": "search", "arguments": {"query": "è"}}<ctrl4>')
        text, calls = openai_server.parse_ergo_tool_calls(reply, [WEATHER, SEARCH])
        self.assertEqual(text, "Let me look.")
        self.assertEqual([c["function"]["name"] for c in calls], ["get_weather", "search"])
        # compact, as the template writes a call back: the resent history is the reply's bytes
        self.assertEqual(calls[0]["function"]["arguments"], '{"city":"Roma","days":3}')
        self.assertEqual(json.loads(calls[1]["function"]["arguments"]), {"query": "è"})
        self.assertTrue(calls[0]["id"].startswith("call_"))
        # the same through the family dispatch, and the streaming marker is the call opener
        self.assertEqual(len(openai_server.parse_arch_tool_calls(reply, [WEATHER, SEARCH])[1]), 2)
        self.assertEqual(openai_server._tool_stream_markers(), ("<ctrl3>",))

    def test_a_call_that_is_not_one_stays_text(self):
        for reply in ('<ctrl3>{"name":"get_weather","arguments":{"city":"Ro',            # cut short
                      '<ctrl3>{"name":"undeclared","arguments":{}}<ctrl4>',            # not declared
                      '<ctrl3>{"name":"get_weather","arguments":"Roma"}<ctrl4>',       # not an object
                      '<ctrl3>{"name":"get_weather","arguments":{"d":NaN}}<ctrl4>'):   # not JSON
            with self.subTest(reply=reply):
                text, calls = openai_server.parse_ergo_tool_calls(reply, [WEATHER])
                self.assertEqual(calls, [])
                self.assertEqual(text, reply)

    def test_round_trip_through_the_renderer(self):
        reply = '<ctrl3>{"name":"get_weather","arguments":{"city":"Roma","days":3}}<ctrl4>'
        _text, calls = openai_server.parse_ergo_tool_calls(reply, [WEATHER])
        prompt = openai_server.render_chat_ergo(
            [{"role": "user", "content": "x"},
             {"role": "assistant", "content": "", "tool_calls": calls}], tools=[WEATHER])
        self.assertIn("<ctrl1><ctrl2>" + reply + "<ctrl100>", prompt)


if __name__ == "__main__":
    unittest.main()
