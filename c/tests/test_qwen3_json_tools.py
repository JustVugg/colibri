"""Original Qwen3 shares the qwen36 engine, but its tool protocol is JSON (#3654)."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import openai_server as server  # noqa: E402


INSTRUCTION = ("For each function call, return a json object with function name and arguments "
               "within <tool_call></tool_call> XML tags:")
WEATHER = {"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"],
    "additionalProperties": False}}}
CALL = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'


class Qwen3JsonTools(unittest.TestCase):
    def setUp(self):
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "chat_template.jinja").write_text(INSTRUCTION)
            flavor = server.detect_chat_flavor("qwen36", root)
        settings = patch.multiple(server, ARCH="qwen36", CHAT_FLAVOR=flavor)
        settings.start()
        self.addCleanup(settings.stop)

    def test_template_not_the_model_name_selects_the_format(self):
        with tempfile.TemporaryDirectory() as root:
            config = Path(root) / "tokenizer_config.json"
            config.write_text(json.dumps({"chat_template": INSTRUCTION}))
            self.assertEqual(server.detect_chat_flavor("qwen36", root), "qwen3_json")
            config.unlink()
            self.assertIsNone(server.detect_chat_flavor("qwen36", root))
            template = Path(root) / "chat_template.jinja"
            template.write_text(INSTRUCTION)
            self.assertEqual(server.detect_chat_flavor("qwen36", root), "qwen3_json")
            template.write_text("interact with a computer to solve tasks")
            self.assertEqual(server.detect_chat_flavor("qwen36", root), "qwen3_coder")

    def test_round_trip(self):
        content, calls = server.parse_arch_tool_calls("Checking.\n" + CALL, [WEATHER])
        self.assertEqual(content, "Checking.")
        self.assertEqual(calls[0]["function"], {"name": "get_weather",
                                                "arguments": '{"city": "Paris"}'})
        messages = [{"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Weather?"},
                    {"role": "assistant", "content": content, "tool_calls": calls},
                    {"role": "tool", "content": "Cloudy"}]
        prompt = server.render_chat_for_arch(messages, tools=[WEATHER], enable_thinking=True,
                                             preserve_thinking=True)
        self.assertTrue(prompt.startswith("<|im_start|>system\nBe concise.\n\n# Tools"))
        self.assertIn(INSTRUCTION, prompt)
        self.assertNotIn("<function=", prompt)
        self.assertIn("<|im_start|>assistant\nChecking.\n" + CALL + "<|im_end|>", prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n"))
        self.assertFalse(server.starts_in_reasoning(True))
        self.assertTrue(server.starts_in_reasoning(True, server.CONTINUE_IN_THINK))

    def test_disabled_tools_and_xml_flavors(self):
        user = [{"role": "user", "content": "Weather?"}]
        prompt = server.render_chat_for_arch(user, tools=[WEATHER], tool_choice="none")
        self.assertNotIn("<tools>", prompt)
        self.assertEqual(server.parse_arch_tool_calls(CALL, []), (CALL, []))
        for flavor in (None, "qwen3_coder"):
            with self.subTest(flavor=flavor), patch.object(server, "CHAT_FLAVOR", flavor):
                prompt = server.render_chat_for_arch(user, tools=[WEATHER])
                self.assertIn("<function=", prompt)
                self.assertNotIn(INSTRUCTION, prompt)
                self.assertEqual(server.parse_arch_tool_calls(CALL, [WEATHER]), (CALL, []))

    def test_strict_fills_only_nullable_fields(self):
        fn = json.loads(json.dumps(WEATHER["function"]))
        fn["strict"] = True
        params = fn["parameters"]
        params["properties"]["unit"] = {"type": ["string", "null"]}
        params["required"].append("unit")
        _, calls = server.parse_arch_tool_calls(CALL, [fn])
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Paris", "unit": None})
        missing = CALL.replace('{"city": "Paris"}', '{}')
        self.assertEqual(server.parse_arch_tool_calls(missing, [fn]), (missing, []))

    def test_stream_across_every_marker_and_multiple_calls(self):
        emitted = []
        stream = server.ToolTextStream(emitted.append, [WEATHER], None)
        for ch in "before" + CALL + CALL + "after":
            stream.feed(ch)
        calls = stream.finish()
        self.assertEqual("".join(emitted), "beforeafter")
        self.assertEqual([json.loads(c["function"]["arguments"]) for c in calls],
                         [{"city": "Paris"}] * 2)

    def test_invalid_or_incomplete_calls_remain_text(self):
        for reply in (CALL[:-1], CALL.replace("get_weather", "other"),
                      CALL.replace('"city"', '"state"'), CALL.replace('"Paris"', '42'),
                      CALL.replace('"Paris"', '"Paris", "city": "Tokyo"'),
                      CALL.replace('"Paris"', 'NaN'), CALL.replace('{"city": "Paris"}', '[]')):
            with self.subTest(reply=reply):
                self.assertEqual(server.parse_arch_tool_calls(reply, [WEATHER]), (reply, []))
        malformed = {"name": "get_weather", "parameters": {"properties": ["city"]}}
        self.assertEqual(server.parse_arch_tool_calls(CALL, [malformed]), (CALL, []))


if __name__ == "__main__":
    unittest.main()
