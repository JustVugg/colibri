#!/usr/bin/env python3
"""Unit tests for Hy4-Flash chat template rendering, reasoning stream splitting, and tool calling."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import openai_server as srv


SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "include_hourly": {"type": "boolean"},
                    "zip_code": {"type": "string"},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_query",
            "description": "Run a structured query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filters": {"type": "object"},
                    "tags": {"type": "array"},
                },
            },
        },
    },
]


class TestHy4FlashRenderChat(unittest.TestCase):
    def setUp(self):
        self._orig_arch = srv.ARCH
        self._orig_flavor = srv.CHAT_FLAVOR
        srv.ARCH = "hy4_flash"
        srv.CHAT_FLAVOR = None

    def tearDown(self):
        srv.ARCH = self._orig_arch
        srv.CHAT_FLAVOR = self._orig_flavor

    def test_single_turn_no_think_synthesized_system(self):
        prompt = srv.render_chat_hy4_flash(
            [{"role": "user", "content": "Hello"}],
            reasoning_effort="no_think",
        )
        expected = (
            f"{srv.HY4_START}system{srv.HY4_MIDDLE}"
            f"{srv.HY4_REASONING_MODE}reasoning_effort:no_think{srv.HY4_END}"
            f"{srv.HY4_START}user{srv.HY4_MIDDLE}Hello{srv.HY4_END}"
            f"{srv.HY4_START}assistant{srv.HY4_MIDDLE}{srv.HY4_THINK_OPEN}{srv.HY4_THINK_CLOSE}"
        )
        self.assertEqual(prompt, expected)

    def test_single_turn_high_reasoning_effort(self):
        prompt = srv.render_chat_hy4_flash(
            [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Solve 2+2."},
            ],
            reasoning_effort="high",
        )
        expected = (
            f"{srv.HY4_START}system{srv.HY4_MIDDLE}"
            f"You are helpful.{srv.HY4_REASONING_MODE}reasoning_effort:high{srv.HY4_END}"
            f"{srv.HY4_START}user{srv.HY4_MIDDLE}Solve 2+2.{srv.HY4_END}"
            f"{srv.HY4_START}assistant{srv.HY4_MIDDLE}{srv.HY4_THINK_OPEN}"
        )
        self.assertEqual(prompt, expected)

    def test_reasoning_effort_mappings_and_invalid(self):
        for effort_in, effort_out, opens_think in [
            ("no_think", "no_think", False),
            ("none", "no_think", False),
            ("minimal", "low", True),
            ("low", "low", True),
            ("medium", "high", True),
            ("high", "high", True),
            ("xhigh", "max", True),
            ("max", "max", True),
        ]:
            prompt = srv.render_chat_hy4_flash(
                [{"role": "user", "content": "Hi"}],
                reasoning_effort=effort_in,
            )
            self.assertIn(f"{srv.HY4_REASONING_MODE}reasoning_effort:{effort_out}", prompt)
            if opens_think:
                self.assertTrue(prompt.endswith(srv.HY4_THINK_OPEN))
            else:
                self.assertTrue(prompt.endswith(srv.HY4_THINK_OPEN + srv.HY4_THINK_CLOSE))

        with self.assertRaises(srv.APIError):
            srv.render_chat_hy4_flash([{"role": "user", "content": "Hi"}], reasoning_effort="turbo")

    def test_multi_turn_history_and_preserved_thinking(self):
        messages = [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "reasoning_content": "First thought", "content": "First answer"},
            {"role": "user", "content": "Second question"},
        ]
        # no_think strips history reasoning even if preserved_thinking=True
        p_no = srv.render_chat_hy4_flash(messages, reasoning_effort="no_think", preserved_thinking=True)
        self.assertNotIn("First thought", p_no)
        self.assertIn(f"{srv.HY4_THINK_OPEN}{srv.HY4_THINK_CLOSE}First answer{srv.HY4_END}", p_no)

        # high without tools defaults preserved_thinking=False -> history before last_user_index stripped
        p_high = srv.render_chat_hy4_flash(messages, reasoning_effort="high")
        self.assertNotIn("First thought", p_high)

        # high with preserved_thinking=True keeps history reasoning
        p_pres = srv.render_chat_hy4_flash(messages, reasoning_effort="high", preserved_thinking=True)
        self.assertIn(f"{srv.HY4_THINK_OPEN}First thought{srv.HY4_THINK_CLOSE}First answer{srv.HY4_END}", p_pres)

    def test_continuation_add_generation_prompt_false(self):
        messages = [
            {"role": "user", "content": "Count to 3"},
            {"role": "assistant", "content": "1, 2,"},
        ]
        prompt = srv.render_chat_hy4_flash(messages, reasoning_effort="no_think", add_generation_prompt=False)
        self.assertTrue(prompt.endswith(f"{srv.HY4_THINK_OPEN}{srv.HY4_THINK_CLOSE}1, 2,"))
        self.assertFalse(prompt.endswith(srv.HY4_END))

    def test_tool_definitions_calls_and_reordered_responses(self):
        tools = [
            SAMPLE_TOOLS[0],
            {"type": "function", "function": {"name": "hidden_tool", "defer_loading": True}},
        ]
        messages = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Weather in Paris and Rome?"},
            {
                "role": "assistant",
                "reasoning_content": "Need both cities.",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": json.dumps({"city": "Paris", "days": 3, "include_hourly": True}),
                        },
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": {"city": "Rome", "days": 1},
                        },
                    },
                ],
            },
            # Deliberately out of order relative to tool_calls
            {"role": "tool", "tool_call_id": "call_2", "content": "Rome: 24C"},
            {"role": "tool", "tool_call_id": "call_1", "content": "Paris: 18C"},
        ]
        prompt = srv.render_chat_hy4_flash(messages, tools=tools, reasoning_effort="high")

        # Tool definition present, defer_loading omitted, separated by \n\n from system content
        self.assertIn("# Tools\n\nYou may call one or more functions", prompt)
        self.assertIn('"name": "get_weather"', prompt)
        self.assertNotIn("hidden_tool", prompt)
        self.assertIn(f"{srv.HY4_TOOL_CALLS_CLOSE}\n\nBe concise.{srv.HY4_REASONING_MODE}reasoning_effort:high", prompt)

        # With tools, preserved_thinking defaults to True -> reasoning preserved
        self.assertIn(f"{srv.HY4_THINK_OPEN}Need both cities.{srv.HY4_THINK_CLOSE}", prompt)

        # Tool calls rendered with exact tags (string raw, int/bool JSON)
        self.assertIn(
            f"{srv.HY4_TOOL_CALLS_OPEN}"
            f"{srv.HY4_TOOL_CALL_OPEN}get_weather"
            f"{srv.HY4_ARG_KEY_OPEN}city{srv.HY4_ARG_KEY_CLOSE}{srv.HY4_ARG_VALUE_OPEN}Paris{srv.HY4_ARG_VALUE_CLOSE}"
            f"{srv.HY4_ARG_KEY_OPEN}days{srv.HY4_ARG_KEY_CLOSE}{srv.HY4_ARG_VALUE_OPEN}3{srv.HY4_ARG_VALUE_CLOSE}"
            f"{srv.HY4_ARG_KEY_OPEN}include_hourly{srv.HY4_ARG_KEY_CLOSE}{srv.HY4_ARG_VALUE_OPEN}true{srv.HY4_ARG_VALUE_CLOSE}"
            f"{srv.HY4_TOOL_CALL_CLOSE}"
            f"{srv.HY4_TOOL_CALL_OPEN}get_weather"
            f"{srv.HY4_ARG_KEY_OPEN}city{srv.HY4_ARG_KEY_CLOSE}{srv.HY4_ARG_VALUE_OPEN}Rome{srv.HY4_ARG_VALUE_CLOSE}"
            f"{srv.HY4_ARG_KEY_OPEN}days{srv.HY4_ARG_KEY_CLOSE}{srv.HY4_ARG_VALUE_OPEN}1{srv.HY4_ARG_VALUE_CLOSE}"
            f"{srv.HY4_TOOL_CALL_CLOSE}"
            f"{srv.HY4_TOOL_CALLS_CLOSE}",
            prompt,
        )

        # Consecutive tool messages clustered into one tool turn and reordered to call_1 then call_2
        expected_tool_turn = (
            f"{srv.HY4_START}tool{srv.HY4_MIDDLE}"
            f"{srv.HY4_TOOL_RESPONSE_OPEN}Paris: 18C{srv.HY4_TOOL_RESPONSE_CLOSE}"
            f"{srv.HY4_TOOL_RESPONSE_OPEN}Rome: 24C{srv.HY4_TOOL_RESPONSE_CLOSE}"
            f"{srv.HY4_END}"
        )
        self.assertIn(expected_tool_turn, prompt)

    def test_tool_choice_none_hides_tools(self):
        prompt = srv.render_chat_hy4_flash(
            [{"role": "user", "content": "Hi"}],
            tools=SAMPLE_TOOLS,
            tool_choice="none",
            reasoning_effort="no_think",
        )
        self.assertNotIn("<tools>", prompt)

    def test_render_chat_for_arch_and_stop_policy(self):
        prompt = srv.render_chat_for_arch(
            [{"role": "user", "content": "Ping"}],
            enable_thinking=True,
            reasoning_effort="high",
        )
        self.assertIn(f"{srv.HY4_REASONING_MODE}reasoning_effort:high", prompt)
        self.assertTrue(prompt.endswith(srv.HY4_THINK_OPEN))

        stops, ignore = srv.stop_policy({}, chat=True)
        self.assertEqual(stops, (srv.HY4_END,))
        self.assertFalse(ignore)

        explicit, _ = srv.stop_policy({"stop": ["DONE"]}, chat=True)
        self.assertEqual(explicit, ("DONE",))


class TestHy4FlashReasoningSplit(unittest.TestCase):
    def setUp(self):
        self._orig_arch = srv.ARCH
        self._orig_flavor = srv.CHAT_FLAVOR
        srv.ARCH = "hy4_flash"
        srv.CHAT_FLAVOR = None

    def tearDown(self):
        srv.ARCH = self._orig_arch
        srv.CHAT_FLAVOR = self._orig_flavor

    def test_stream_split_byte_by_byte_initial_thinking(self):
        raw = f"Step 1: compute 2+2=4.{srv.HY4_THINK_CLOSE}The answer is 4."
        thinking, text, ended = [], [], []
        split = srv.Hy4FlashStreamSplit(
            thinking.append,
            text.append,
            on_thinking_end=lambda: ended.append(True),
            initial_thinking=True,
        )
        for ch in raw:
            split.feed(ch)
        split.finish()

        self.assertEqual("".join(thinking), "Step 1: compute 2+2=4.")
        self.assertEqual("".join(text), "The answer is 4.")
        self.assertEqual(ended, [True])

    def test_stream_split_no_think_plain_and_unexpected_block(self):
        # Pure answer in no_think mode
        thinking, text = [], []
        split = srv.Hy4FlashStreamSplit(thinking.append, text.append, initial_thinking=False)
        for piece in ["Hel", "lo ", "world!"]:
            split.feed(piece)
        split.finish()
        self.assertEqual("".join(thinking), "")
        self.assertEqual("".join(text), "Hello world!")

        # Model emits <think:6124c78e>...</think:6124c78e> even when initial_thinking=False
        raw = f"Pre {srv.HY4_THINK_OPEN}inner thought{srv.HY4_THINK_CLOSE} post"
        thinking, text = [], []
        split = srv.Hy4FlashStreamSplit(thinking.append, text.append, initial_thinking=False)
        for i in range(0, len(raw), 3):
            split.feed(raw[i:i + 3])
        split.finish()
        self.assertEqual("".join(thinking), "inner thought")
        self.assertEqual("".join(text), "Pre  post")

    def test_non_streaming_split_thinking_reply_and_spans(self):
        raw = f"Thinking deeply{srv.HY4_THINK_CLOSE}Final answer"
        thinking, answer = srv.split_thinking_reply(raw, enable_thinking=True)
        self.assertEqual(thinking, "Thinking deeply")
        self.assertEqual(answer, "Final answer")

        thinking_s, answer_s, (t_spans, a_spans) = srv.split_thinking_reply_spans(raw, enable_thinking=True)
        self.assertEqual(thinking_s, "Thinking deeply")
        self.assertEqual(answer_s, "Final answer")
        self.assertTrue(t_spans)
        self.assertTrue(a_spans)
        # Reconstruct from spans
        self.assertEqual("".join(raw[b:e] for b, e, _ in t_spans), "Thinking deeply")
        self.assertEqual("".join(raw[b:e] for b, e, _ in a_spans), "Final answer")


class TestHy4FlashToolCallsParsing(unittest.TestCase):
    def setUp(self):
        self._orig_arch = srv.ARCH
        self._orig_flavor = srv.CHAT_FLAVOR
        srv.ARCH = "hy4_flash"
        srv.CHAT_FLAVOR = None

    def tearDown(self):
        srv.ARCH = self._orig_arch
        srv.CHAT_FLAVOR = self._orig_flavor

    def test_single_call_string_and_json_args_schema_aware(self):
        reply = (
            "Checking weather now.\n"
            f"{srv.HY4_TOOL_CALLS_OPEN}"
            f"{srv.HY4_TOOL_CALL_OPEN}get_weather"
            f"{srv.HY4_ARG_KEY_OPEN}city{srv.HY4_ARG_KEY_CLOSE}{srv.HY4_ARG_VALUE_OPEN}Paris{srv.HY4_ARG_VALUE_CLOSE}"
            f"{srv.HY4_ARG_KEY_OPEN}days{srv.HY4_ARG_KEY_CLOSE}{srv.HY4_ARG_VALUE_OPEN}3{srv.HY4_ARG_VALUE_CLOSE}"
            f"{srv.HY4_ARG_KEY_OPEN}include_hourly{srv.HY4_ARG_KEY_CLOSE}{srv.HY4_ARG_VALUE_OPEN}true{srv.HY4_ARG_VALUE_CLOSE}"
            f"{srv.HY4_ARG_KEY_OPEN}zip_code{srv.HY4_ARG_KEY_CLOSE}{srv.HY4_ARG_VALUE_OPEN}75001{srv.HY4_ARG_VALUE_CLOSE}"
            f"{srv.HY4_TOOL_CALL_CLOSE}"
            f"{srv.HY4_TOOL_CALLS_CLOSE}"
        )
        content, calls = srv.parse_hy4_flash_tool_calls(reply, SAMPLE_TOOLS)
        self.assertEqual(content, "Checking weather now.")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["type"], "function")
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        args = json.loads(calls[0]["function"]["arguments"])
        self.assertEqual(args["city"], "Paris")
        self.assertEqual(args["days"], 3)
        self.assertIs(args["include_hourly"], True)
        # zip_code is declared as string in schema, so "75001" stays a string!
        self.assertEqual(args["zip_code"], "75001")

    def test_multiple_calls_with_nested_json_args(self):
        reply = (
            f"{srv.HY4_TOOL_CALLS_OPEN}"
            f"{srv.HY4_TOOL_CALL_OPEN}get_weather"
            f"{srv.HY4_ARG_KEY_OPEN}city{srv.HY4_ARG_KEY_CLOSE}{srv.HY4_ARG_VALUE_OPEN}Tokyo{srv.HY4_ARG_VALUE_CLOSE}"
            f"{srv.HY4_TOOL_CALL_CLOSE}"
            f"{srv.HY4_TOOL_CALL_OPEN}run_query"
            f"{srv.HY4_ARG_KEY_OPEN}filters{srv.HY4_ARG_KEY_CLOSE}"
            f'{srv.HY4_ARG_VALUE_OPEN}{{"min_temp": 15, "clear": true}}{srv.HY4_ARG_VALUE_CLOSE}'
            f"{srv.HY4_ARG_KEY_OPEN}tags{srv.HY4_ARG_KEY_CLOSE}"
            f'{srv.HY4_ARG_VALUE_OPEN}["spring", "asia"]{srv.HY4_ARG_VALUE_CLOSE}'
            f"{srv.HY4_TOOL_CALL_CLOSE}"
            f"{srv.HY4_TOOL_CALLS_CLOSE}"
        )
        content, calls = srv.parse_arch_tool_calls(reply, SAMPLE_TOOLS)
        self.assertEqual(content, "")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Tokyo"})
        self.assertEqual(calls[1]["function"]["name"], "run_query")
        self.assertEqual(
            json.loads(calls[1]["function"]["arguments"]),
            {"filters": {"min_temp": 15, "clear": True}, "tags": ["spring", "asia"]},
        )

    def test_zero_arg_tool_call(self):
        reply = f"{srv.HY4_TOOL_CALLS_OPEN}{srv.HY4_TOOL_CALL_OPEN}ping{srv.HY4_TOOL_CALL_CLOSE}{srv.HY4_TOOL_CALLS_CLOSE}"
        content, calls = srv.parse_hy4_flash_tool_calls(reply)
        self.assertEqual(content, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "ping")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {})

    def test_malformed_fallbacks(self):
        # 1. Unclosed <tool_call>
        bad_unclosed = f"{srv.HY4_TOOL_CALLS_OPEN}{srv.HY4_TOOL_CALL_OPEN}get_weather"
        content, calls = srv.parse_hy4_flash_tool_calls(bad_unclosed, SAMPLE_TOOLS)
        self.assertEqual(calls, [])
        self.assertEqual(content, bad_unclosed)

        # 2. Unknown tool when tools list is provided
        bad_unknown = (
            f"{srv.HY4_TOOL_CALLS_OPEN}"
            f"{srv.HY4_TOOL_CALL_OPEN}not_a_tool{srv.HY4_TOOL_CALL_CLOSE}"
            f"{srv.HY4_TOOL_CALLS_CLOSE}"
        )
        content, calls = srv.parse_hy4_flash_tool_calls(bad_unknown, SAMPLE_TOOLS)
        self.assertEqual(calls, [])
        self.assertEqual(content, bad_unknown)

        # 3. Mismatched arg_key / arg_value tags
        bad_args = (
            f"{srv.HY4_TOOL_CALLS_OPEN}"
            f"{srv.HY4_TOOL_CALL_OPEN}get_weather"
            f"{srv.HY4_ARG_KEY_OPEN}city{srv.HY4_ARG_KEY_CLOSE}"
            f"{srv.HY4_ARG_VALUE_OPEN}Paris"
            f"{srv.HY4_TOOL_CALL_CLOSE}"
            f"{srv.HY4_TOOL_CALLS_CLOSE}"
        )
        content, calls = srv.parse_hy4_flash_tool_calls(bad_args, SAMPLE_TOOLS)
        self.assertEqual(calls, [])
        self.assertEqual(content, bad_args)

        # 4. Empty function name
        bad_empty = f"{srv.HY4_TOOL_CALLS_OPEN}{srv.HY4_TOOL_CALL_OPEN}   {srv.HY4_TOOL_CALL_CLOSE}{srv.HY4_TOOL_CALLS_CLOSE}"
        content, calls = srv.parse_hy4_flash_tool_calls(bad_empty)
        self.assertEqual(calls, [])
        self.assertEqual(content, bad_empty)

    def test_stream_tool_text_suppression_with_reasoning(self):
        full = (
            f"Let me check.{srv.HY4_THINK_CLOSE}"
            f"Calling tool...{srv.HY4_TOOL_CALLS_OPEN}"
            f"{srv.HY4_TOOL_CALL_OPEN}get_weather"
            f"{srv.HY4_ARG_KEY_OPEN}city{srv.HY4_ARG_KEY_CLOSE}{srv.HY4_ARG_VALUE_OPEN}Rome{srv.HY4_ARG_VALUE_CLOSE}"
            f"{srv.HY4_TOOL_CALL_CLOSE}{srv.HY4_TOOL_CALLS_CLOSE}"
        )
        streamed_reasoning = []
        streamed_content = []
        raw_answer = []
        sideband = srv.ToolSideband(False, [], False)
        tool_stream = srv.ToolTextStream(streamed_content.append, SAMPLE_TOOLS, sideband)

        def feed_answer(chunk):
            raw_answer.append(chunk)
            tool_stream.feed(chunk)

        think_split = srv.Hy4FlashStreamSplit(streamed_reasoning.append, feed_answer, initial_thinking=True)
        for ch in full:
            think_split.feed(ch)
        think_split.finish()
        tool_stream.finish()

        self.assertEqual("".join(streamed_reasoning), "Let me check.")
        self.assertEqual("".join(streamed_content), "Calling tool...")
        _content, calls = srv.parse_arch_tool_calls("".join(raw_answer), SAMPLE_TOOLS)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Rome"})


class Hy41OfficialDialectTests(unittest.TestCase):
    """The official Hy4.1 template (ISTA-DASLab's GSQ-RCO GGUFs): ':opensource' tokens, no_think and high."""

    def setUp(self):
        import tempfile
        self.dir = Path(tempfile.mkdtemp())
        (self.dir / "tokenizer.json").write_text(
            json.dumps({"added_tokens": [{"id": 120000, "content": "<｜hy_start:opensource｜>"}]}), encoding="utf-8")
        (self.dir / "tokenizer_config.json").write_text(json.dumps(
            {"chat_template": "{%- elif reasoning_effort not in ['no_think', 'high'] %}"}), encoding="utf-8")

    def tearDown(self):
        srv._hy4_set_tag(":6124c78e")
        srv.HY4_EFFORTS = ("no_think", "low", "high", "max")

    def test_tokens_and_levels_follow_the_checkpoint(self):
        self.assertIsNone(srv.detect_chat_flavor("hy4_flash", str(self.dir)))
        self.assertEqual(srv.HY4_START, "<｜hy_start:opensource｜>")
        self.assertEqual(srv.DEFAULT_HY4_FLASH_CHAT_STOP_SEQUENCES, ("<｜hy_end:opensource｜>",))
        self.assertEqual(srv.HY4_EFFORTS, ("no_think", "high"))
        self.assertEqual(srv.Hy4FlashStreamSplit(lambda t: None, lambda t: None).OPEN, "<think:opensource>")
        text = srv.render_chat_hy4_flash([{"role": "user", "content": "Ciao"}], enable_thinking=False)
        self.assertEqual(text, "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>"
                               "<｜reasoning_mode:opensource｜>reasoning_effort:no_think<｜hy_end:opensource｜>"
                               "<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Ciao<｜hy_end:opensource｜>"
                               "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>"
                               "<think:opensource></think:opensource>")

    def test_a_level_the_template_lacks_is_high(self):
        srv.detect_chat_flavor("hy4_flash", str(self.dir))
        for effort in ("low", "max", "xhigh"):
            text = srv.render_chat_hy4_flash([{"role": "user", "content": "Ciao"}], reasoning_effort=effort)
            self.assertIn("reasoning_effort:high<", text)


if __name__ == "__main__":
    unittest.main()


def _have_pillow():
    try:
        import numpy  # noqa: F401
        from PIL import Image  # noqa: F401
        return True
    except ImportError:
        return False


@unittest.skipUnless(_have_pillow(), "Pillow and numpy")
class TestHy4FlashPictures(unittest.TestCase):
    """The gateway's side of Hy4's pictures: Tencent's processor window and the template's tokens."""

    @staticmethod
    def _png(width, height):
        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (width, height), (200, 30, 40)).save(buf, "PNG")
        return buf.getvalue()

    def test_canvas_grid_and_normalization(self):
        pixels, grid_h, grid_w = srv._preprocess_hy4_image(self._png(640, 480))
        self.assertEqual((grid_h, grid_w), (30, 40))            # 480 x 640 already in multiples of 32
        self.assertEqual(pixels.shape, (480, 640, 3))
        self.assertEqual(str(pixels.dtype), "float32")
        self.assertAlmostEqual(float(pixels[0, 0, 0]), (200 / 255 - 0.5) / 0.5, places=5)

    def test_token_ceiling(self):
        _, grid_h, grid_w = srv._preprocess_hy4_image(self._png(4000, 3000), max_tokens=2048)
        self.assertLessEqual((grid_h // 2) * (grid_w // 2 + 1), 2048)
        self.assertEqual(grid_h % 2, 0)
        self.assertEqual(grid_w % 2, 0)

    def test_placeholders_between_start_and_end(self):
        import base64
        url = "data:image/png;base64," + base64.b64encode(self._png(640, 480)).decode()
        messages = [{"role": "user", "content": [{"type": "text", "text": "what is it?"},
                                                 {"type": "image_url", "image_url": {"url": url}}]}]
        rewritten, images = srv.expand_hy4_images(messages, 2048)
        text = rewritten[0]["content"]
        self.assertEqual(len(images), 1)
        self.assertEqual(text.count(srv.HY4_IMAGE_PAD), 15 * 21)   # (480/32) x (640/32 + 1)
        self.assertTrue(text.startswith("what is it?" + srv.HY4_IMAGE_START))
        self.assertTrue(text.endswith(srv.HY4_IMAGE_END))
