"""The shared strict-tool pass rejects missing required arguments in both reply paths."""
import contextlib
import io
import json
import types
import unittest
from unittest.mock import patch

import openai_server as gw


class StrictGatewayTest(unittest.TestCase):
    def test_strict_calls_reject_invalid_json_and_non_object_arguments(self):
        strict = [{"type": "function", "function": {"name": "f", "strict": True,
                   "parameters": {"type": "object", "additionalProperties": False,
                                  "properties": {"x": {"type": "string"}, "y": {"type": ["string", "null"]}},
                                  "required": ["x", "y"]}}}]
        bad_arguments = (
            ("{", "arguments are not valid JSON"),
            (None, "arguments are not valid JSON"),
            ('{"x": NaN}', "arguments are not valid JSON"),
            ("[]", "arguments must be a JSON object"),
            ('"text"', "arguments must be a JSON object"),
            ("null", "arguments must be a JSON object"),
            ('{"x": 1e999}', "arguments must contain only finite JSON values"),
        )
        calls = [{"id": f"bad-{i}", "type": "function",
                  "function": {"name": "f", "arguments": raw}}
                 for i, (raw, _reason) in enumerate(bad_arguments)]
        calls.append({"id": "valid", "type": "function",
                      "function": {"name": "f", "arguments": '{"x": "ok"}'}})

        log = io.StringIO()
        with contextlib.redirect_stderr(log):
            accepted = gw._strict_fill_calls(calls, strict)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(json.loads(accepted[0]["function"]["arguments"]), {"x": "ok", "y": None})
        for _raw, reason in bad_arguments:
            self.assertIn("not taken: " + reason, log.getvalue())
        self.assertEqual(log.getvalue().count("not taken:"), len(bad_arguments))

        plain = json.loads(json.dumps(strict))
        del plain[0]["function"]["strict"]
        unvalidated = [{"id": "plain", "type": "function",
                        "function": {"name": "f", "arguments": "[]"}}]
        log = io.StringIO()
        with contextlib.redirect_stderr(log):
            result = gw._strict_fill_calls(unvalidated, plain)
        self.assertIs(result, unvalidated)
        self.assertEqual(log.getvalue(), "")

    def test_common_pass_refuses_missing_required_and_preserves_valid_calls(self):
        strict = [{"type": "function", "function": {"name": "f", "strict": True,
                   "parameters": {"type": "object", "additionalProperties": False,
                                  "properties": {"x": {"type": "string"}, "y": {"type": ["string", "null"]}},
                                  "required": ["x", "y"]}}}]
        plain = json.loads(json.dumps(strict))
        del plain[0]["function"]["strict"]
        forms = ((None, "<tool_call>f</tool_call>",
                  "<tool_call>f<arg_key>x</arg_key><arg_value>first</arg_value></tool_call>",
                  "<tool_call>f<arg_key>x</arg_key><arg_value>last</arg_value>"
                  "<arg_key>y</arg_key><arg_value>value</arg_value></tool_call>"),
                 ("mistral_large4", "[TOOL_CALLS]f[ARGS]{}", '[TOOL_CALLS]f[ARGS]{"x":"first"}',
                  '[TOOL_CALLS]f[ARGS]{"x":"last","y":"value"}'))
        for flavor, invalid, valid, complete in forms:
            with patch.multiple(gw, ARCH="glm", CHAT_FLAVOR=flavor):
                for reply, tools, expected in (
                        (invalid, strict, []),
                        (valid, strict, [{"x": "first", "y": None}]),
                        (valid + invalid + complete, strict,
                         [{"x": "first", "y": None}, {"x": "last", "y": "value"}]),
                        (invalid, plain, [{}])):
                    with self.subTest(flavor=flavor, reply=reply, strict=tools is strict):
                        log = io.StringIO()
                        with contextlib.redirect_stderr(log):
                            _text, calls = gw.parse_arch_tool_calls(reply, tools)
                        self.assertEqual([json.loads(c["function"]["arguments"]) for c in calls], expected)
                        self.assertEqual("missing required 'x'" in log.getvalue(),
                                         tools is strict and invalid in reply)

    def test_glm_stream_suppresses_rejected_call_syntax_but_keeps_prose(self):
        strict = [{"type": "function", "function": {"name": "f", "strict": True,
                   "parameters": {"type": "object", "additionalProperties": False,
                                  "properties": {"x": {"type": "string"}, "y": {"type": ["string", "null"]}},
                                  "required": ["x", "y"]}}}]
        invalid = "<tool_call>f</tool_call>"
        for arch in ("glm", "glm53"):
            with patch.multiple(gw, ARCH=arch, CHAT_FLAVOR=None):
                for reply, expected_text in ((invalid, ""), ("Before " + invalid + " after", "Before  after")):
                    with self.subTest(arch=arch, reply=reply):
                        log = io.StringIO()
                        with contextlib.redirect_stderr(log):
                            whole, whole_calls = gw.parse_arch_tool_calls(reply, strict)
                            out = []
                            stream = gw.ToolTextStream(out.append, strict, types.SimpleNamespace(seen=False))
                            for char in reply:
                                stream.feed(char)
                            calls = stream.finish()
                        self.assertEqual(whole, expected_text)
                        self.assertEqual("".join(out), expected_text)
                        self.assertEqual(whole_calls, [])
                        self.assertEqual(calls, [])
                        self.assertNotIn("<tool_call>", "".join(out))

    def test_glm_stream_applies_the_common_pass(self):
        strict = [{"type": "function", "function": {"name": "f", "strict": True,
                   "parameters": {"type": "object", "additionalProperties": False,
                                  "properties": {"x": {"type": "string"}, "y": {"type": ["string", "null"]}},
                                  "required": ["x", "y"]}}}]
        plain = json.loads(json.dumps(strict))
        del plain[0]["function"]["strict"]
        invalid = "<tool_call>f</tool_call>"
        valid = "<tool_call>f<arg_key>x</arg_key><arg_value>ok</arg_value></tool_call>"
        for arch in ("glm", "glm53"):
            with patch.multiple(gw, ARCH=arch, CHAT_FLAVOR=None):
                for reply, tools, expected in ((invalid, strict, []),
                                              (valid, strict, [{"x": "ok", "y": None}]),
                                              (invalid, plain, [{}]),
                                              (valid + invalid, strict, [{"x": "ok", "y": None}])):
                    reply = "Before " + reply + " after"
                    with self.subTest(arch=arch, reply=reply, strict=tools is strict):
                        log = io.StringIO()
                        with contextlib.redirect_stderr(log):
                            whole, whole_calls = gw.parse_arch_tool_calls(reply, tools)
                            out = []
                            stream = gw.ToolTextStream(out.append, tools, types.SimpleNamespace(seen=False))
                            for char in reply:
                                stream.feed(char)
                            calls = stream.finish()
                        self.assertEqual("".join(out), whole)
                        self.assertEqual([json.loads(c["function"]["arguments"]) for c in whole_calls], expected)
                        self.assertEqual([json.loads(c["function"]["arguments"]) for c in calls], expected)


if __name__ == "__main__":
    unittest.main()
