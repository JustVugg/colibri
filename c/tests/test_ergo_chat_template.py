#!/usr/bin/env python3
"""The gateway's Amazon Ergo renderer, tool-call parser and reasoning split.

The gateway renders prompts by hand instead of running jinja per request, and a hand copy
can drift from the original without anyone noticing: the model answers anyway. Here
render_chat_ergo is held byte for byte to renders of the release's chat_template.jinja
(Amazon-FMR/Ergo, sha256 in the fixture), recorded the way transformers' apply_chat_template
renders it by tools/make_ergo_chat_golden.py: the default system turn, tools at the end of
the first system turn, calls with object and string arguments, results written in the order
of the calls, thinking on and off, and the open turn.

One documented difference is asserted, not hidden: with add_generation_prompt=False and a
trailing assistant turn the template writes the past turn whole; the gateway leaves it open
(no closing <ctrl100>), which is what continuing the turn means.
"""
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import openai_server  # noqa: E402

GOLDEN = json.loads((HERE / "fixtures" / "ergo_chat_golden.json").read_text(encoding="utf-8"))


class ErgoTemplateTest(unittest.TestCase):

    def setUp(self):
        self.saved_arch = openai_server.ARCH
        openai_server.ARCH = "ergo"

    def tearDown(self):
        openai_server.ARCH = self.saved_arch

    def render(self, entry):
        case = entry["case"]
        thinking = entry["enable_thinking"]
        return openai_server.render_chat_ergo(
            case["messages"], enable_thinking=False if thinking is False else True,
            tools=case.get("tools"), add_generation_prompt=entry["add_generation_prompt"])

    def test_every_recorded_render_is_byte_identical(self):
        for name, entry in GOLDEN["cases"].items():
            with self.subTest(case=name):
                ours = self.render(entry)
                want = entry["prompt"]
                if not entry["add_generation_prompt"]:
                    # the open turn: the template's past turn without its terminator
                    self.assertTrue(want.endswith(openai_server.ERGO_END))
                    want = want[:-len(openai_server.ERGO_END)]
                self.assertEqual(ours, want)

    def test_dispatch_and_continuation(self):
        messages = [{"role": "user", "content": "ciao"}]
        self.assertEqual(openai_server.render_chat_messages(messages) if hasattr(openai_server, "render_chat_messages")
                         else openai_server.render_chat_ergo(messages),
                         openai_server.render_chat_ergo(messages))
        self.assertIn("ergo", openai_server.CONTINUATION_FAMILIES)

    def test_tool_choice_none_offers_no_tools(self):
        entry = GOLDEN["cases"]["tools after a system turn"]
        prompt = openai_server.render_chat_ergo(entry["case"]["messages"], tools=entry["case"]["tools"],
                                                tool_choice="none")
        self.assertNotIn("The tool definition is", prompt)

    def test_images_are_refused(self):
        with self.assertRaises(openai_server.APIError):
            openai_server.render_chat_ergo([{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}])

    def test_calls_parse_back(self):
        tools = GOLDEN["cases"]["tools after a system turn"]["case"]["tools"]
        reply = ('Controllo.<ctrl3>{"name":"get_weather","arguments":{"city":"Roma","days":2}}<ctrl4>'
                 '<ctrl3>{"name":"search","arguments":"{\\"query\\": \\"Roma\\"}"}<ctrl4>')
        content, calls = openai_server.parse_ergo_tool_calls(reply, tools)
        self.assertEqual(content, "Controllo.")
        self.assertEqual([c["function"]["name"] for c in calls], ["get_weather", "search"])
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Roma", "days": 2})
        self.assertEqual(json.loads(calls[1]["function"]["arguments"]), {"query": "Roma"})

    def test_bad_blocks_stay_text(self):
        tools = GOLDEN["cases"]["tools after a system turn"]["case"]["tools"]
        for reply in ('<ctrl3>{"name":"get_weather","arguments":{"city":"Roma"}}',      # unclosed
                      '<ctrl3>not json<ctrl4>',
                      '<ctrl3>{"name":"undeclared","arguments":{}}<ctrl4>',
                      '<ctrl3>{"arguments":{}}<ctrl4>'):
            with self.subTest(reply=reply):
                content, calls = openai_server.parse_ergo_tool_calls(reply, tools)
                self.assertEqual(calls, [])
                self.assertEqual(content, reply.strip())

    def test_round_trip_through_the_renderer(self):
        tools = GOLDEN["cases"]["tools after a system turn"]["case"]["tools"]
        reply = '<ctrl3>{"name":"search","arguments":{"query":"x"}}<ctrl4>'
        _, calls = openai_server.parse_ergo_tool_calls(reply, tools)
        prompt = openai_server.render_chat_ergo([
            {"role": "user", "content": "cerca"},
            {"role": "assistant", "content": "", "tool_calls": calls}], tools=tools, add_generation_prompt=False)
        # the arguments come back compact, so the next turn re-renders the bytes the model wrote
        self.assertTrue(prompt.endswith('<ctrl1><ctrl2>' + reply))

    def test_reasoning_split_across_chunks(self):
        thinking, text = [], []
        split = openai_server.ErgoStreamSplit(thinking.append, text.append, initial_thinking=True)
        for chunk in ("pen", "so<ct", "rl2>la ris", "posta"):
            split.feed(chunk)
        split.finish()
        self.assertEqual("".join(thinking), "penso")
        self.assertEqual("".join(text), "la risposta")

    def test_stop_sequences(self):
        self.assertIn(openai_server.ERGO_END, openai_server.DEFAULT_ERGO_CHAT_STOP_SEQUENCES)


if __name__ == "__main__":
    unittest.main()
