#!/usr/bin/env python3
"""The gateway's Muse-Glimmer side: its chat format, its channels, its calls.

Muse-Glimmer (meta-models/Muse-Glimmer-30B) frames every turn as messages to recipients:
<|start|>assistant to=self<|message|>reasoning<|eom|>, to=commentary/to=user for visible text,
to=developer for messages that are dropped, and a function's name for a call written as an
<atem:invoke> inside an <atem:function_calls> block. Its parameters are typed by _muse_glimmer_value
alone (no schema): JSON when it reads as one, the raw string otherwise, with NaN/Infinity rejected.
<|eot|> ends the turn; <|eom|> is a message boundary and never a stop.
"""
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import openai_server  # noqa: E402

DATE = "2026-10-22"

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather of a city, in °C.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"},
        "units": {"type": "array", "items": {"type": "string"}}}, "required": ["city"]}}}


class MuseGlimmerGatewayTest(unittest.TestCase):

    def setUp(self):
        self.saved = (openai_server.ARCH, openai_server.CHAT_FLAVOR)
        openai_server.ARCH, openai_server.CHAT_FLAVOR = "qwen36", "muse_glimmer"

    def tearDown(self):
        openai_server.ARCH, openai_server.CHAT_FLAVOR = self.saved

    def test_its_calls_parse_into_a_dict_of_arguments(self):
        reply = ("Looking it up."
                 '<atem:function_calls>\n<atem:invoke name="get_weather">\n'
                 '<atem:parameter name="city">Rome &amp; co</atem:parameter>\n'
                 '<atem:parameter name="days">3</atem:parameter>\n'
                 '<atem:parameter name="units">["C", "mm"]</atem:parameter>\n'
                 "</atem:invoke>\n</atem:function_calls>")
        text, calls = openai_server.parse_arch_tool_calls(reply, [WEATHER])
        self.assertEqual(text, "Looking it up.")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["type"], "function")
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]),
                         {"city": "Rome &amp; co", "days": 3, "units": ["C", "mm"]})

    def test_an_unfinished_block_is_cut_off(self):
        reply = 'before <atem:function_calls>\n<atem:invoke name="now">\n'
        text, calls = openai_server.parse_arch_tool_calls(reply, [])
        self.assertEqual(text, "before")
        self.assertEqual(calls, [])

    def test_glimmer_value_reads_json_and_falls_back_to_the_raw_string(self):
        value = openai_server._muse_glimmer_value
        self.assertEqual(value("3"), 3)
        self.assertEqual(value("3.5"), 3.5)
        self.assertEqual(value("true"), True)
        self.assertEqual(value("false"), False)
        self.assertEqual(value("null"), None)
        self.assertEqual(value('{"a": 1}'), {"a": 1})
        self.assertEqual(value('["C", "mm"]'), ["C", "mm"])
        self.assertEqual(value("Rome"), "Rome")            # not JSON: the raw string
        self.assertEqual(value("12345"), 12345)            # a bare number is JSON

    def test_glimmer_value_rejects_non_finite_constants(self):
        """NaN/Infinity tokens raise in parse_constant, even nested, so the raw string is kept
        and json.dumps(allow_nan=False) downstream can never 500."""
        value = openai_server._muse_glimmer_value
        self.assertEqual(value("NaN"), "NaN")
        self.assertEqual(value("Infinity"), "Infinity")
        self.assertEqual(value("-Infinity"), "-Infinity")
        self.assertEqual(value("[NaN]"), "[NaN]")
        self.assertEqual(value('{"x": Infinity}'), '{"x": Infinity}')

    def test_developer_messages_are_dropped(self):
        reply = ("<|start|>assistant to=developer<|message|>internal note<|eom|>"
                 "<|start|>assistant to=user<|message|>Paris.<|eot|>")
        text, calls = openai_server.parse_arch_tool_calls(reply, [])
        self.assertEqual(text, "Paris.")
        self.assertEqual(calls, [])

    def test_self_reasoning_is_dropped_from_the_content(self):
        reply = ("<|start|>assistant to=self<|message|>The user asks for the capital.<|eom|>"
                 "<|start|>assistant to=user<|message|>Paris.<|eot|>")
        text, calls = openai_server.parse_arch_tool_calls(reply, [])
        self.assertEqual(text, "Paris.")

    def test_messages_read_back_with_developer_dropped(self):
        reply = (" to=self<|message|>The user asks for the capital.<|eom|>"
                 "<|start|>assistant to=developer<|message|>internal<|eom|>"
                 "<|start|>assistant to=commentary<|message|>Looking it up.<|eom|>"
                 "<|start|>assistant to=self<|message|>It is Paris.<|eom|>"
                 "<|start|>assistant to=user<|message|>Paris.<|eot|>ignored")
        for size in (1, 3, 7, len(reply)):
            out = []
            channels = openai_server.MuseGlimmerChannels(out.append)
            for i in range(0, len(reply), size):
                channels.feed(reply[i:i + size])
            channels.finish()
            self.assertEqual("".join(out), "\u0000thinkingThe user asks for the capital.\u0000"
                                            "Looking it up.\u0000thinkingIt is Paris.\u0000"
                                            "\n\nParis.<|eot|>", size)

    def test_turn_ends_on_eot_and_eom_is_never_a_stop(self):
        stops = openai_server.stop_policy({}, True)[0]
        self.assertEqual(stops, openai_server.MUSE_GLIMMER_STOP_SEQUENCES)
        self.assertEqual(stops, ("<|eot|>",))
        self.assertNotIn("<|eom|>", stops)

    def test_reasoning_strength_map(self):
        self.assertEqual(openai_server.MUSE_EFFORT,
                         {"low": 8, "medium": 32, "high": 256, "xhigh": 512})
        for effort, strength in (("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)):
            with self.subTest(effort=effort):
                prompt = openai_server.render_chat_muse_glimmer(
                    [{"role": "user", "content": "x"}], True, effort, current_date=DATE)
                self.assertIn(f"Reasoning strength: {strength}.", prompt)
        # thinking off is the lowest strength
        prompt = openai_server.render_chat_muse_glimmer(
            [{"role": "user", "content": "x"}], False, None, current_date=DATE)
        self.assertIn("Reasoning strength: 8.", prompt)

    def test_identity_and_cutoff(self):
        prompt = openai_server.render_chat_muse_glimmer(
            [{"role": "user", "content": "x"}], True, None, current_date=DATE)
        self.assertIn("Meta Superintelligence Labs", prompt)
        self.assertIn("Knowledge cutoff: 2026-02-28.", prompt)
        self.assertEqual(openai_server.MUSE_GLIMMER_CUTOFF, "2026-02-28")
        self.assertTrue(prompt.startswith("<|begin_of_text|><|start|>system<|message|>"))
        self.assertTrue(prompt.endswith("<|start|>assistant"))


if __name__ == "__main__":
    unittest.main()
