import json
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import contextlib
import io

import openai_server
from openai_server import (APIServer, QwenToolStream, anthropic_tools, parse_arch_tool_calls,
                           parse_glm_tool_calls_strict, parse_mimo_tool_calls, parse_qwen_tool_calls)
from tests.test_openai_server import _ChunkEngine

TOOLS = [{"type": "function", "function": {
    "name": "edit", "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "edits": {"type": ["array", "null"]},
        "dry_run": {"type": "boolean"}}, "required": ["path", "edits"]}}}]
CALL = ('<function=edit>\n<parameter=path>\na.py\n</parameter>\n'
        '<parameter=edits>\n[{"line": 1}]\n</parameter>\n'
        '<parameter=dry_run>\nTrue\n</parameter>\n</function>')


class QwenToolValidationTest(unittest.TestCase):
    def test_complete_inner_blocks_recover_with_declared_types(self):
        for reply in (CALL, " \n" + CALL + "\n", CALL + "\n" + CALL,
                      "<tool_call>" + CALL + "</tool_call>"):
            with self.subTest(reply=reply):
                text, calls = parse_qwen_tool_calls(reply, TOOLS)
                self.assertEqual(text, "")
                self.assertEqual(len(calls), 2 if reply.count("<function=") == 2 else 1)
                for call in calls:
                    self.assertEqual(json.loads(call["function"]["arguments"]),
                                     {"path": "a.py", "edits": [{"line": 1}], "dry_run": True})

    def test_untrusted_or_incomplete_arguments_are_not_calls(self):
        for broken in (CALL.replace("edit>", "undeclared>"),
                       CALL.replace('<parameter=edits>\n[{"line": 1}]\n</parameter>\n', ''),
                       CALL.replace('[{"line": 1}]', 'not-json'),
                       CALL.replace('</function>', '')):
            for reply in (broken, "<tool_call>" + broken + "</tool_call>"):
                with self.subTest(reply=reply):
                    self.assertEqual(parse_qwen_tool_calls(reply, TOOLS), (reply.strip(), []))

    def test_prose_examples_and_missing_tool_declarations_are_not_recovered(self):
        for reply in ("Example: " + CALL, "```xml\n" + CALL + "\n```", CALL + " is an example"):
            self.assertEqual(parse_qwen_tool_calls(reply, TOOLS), (reply, []))
        self.assertEqual(parse_qwen_tool_calls(CALL), (CALL, []))

    def test_nullable_and_union_types(self):
        cases = [(["string", "null"], "null", None),
                 (["string", "null"], "None", None),
                 (["string", "null"], "hello", "hello"),
                 (["array", "null"], "None", None),
                 (["array", "null"], "[1]", [1]),
                 (["array", "object"], '{"x":1}', {"x": 1}),
                 ("boolean", "False", False), ("integer", "2", 2),
                 ("number", "1.5", 1.5), ("string", "null", "null")]
        for kind, raw, expected in cases:
            tools = [{"function": {"name": "f", "parameters": {
                "properties": {"x": {"type": kind}}, "required": ["x"]}}}]
            reply = f"<function=f><parameter=x>\n{raw}\n</parameter></function>"
            with self.subTest(kind=kind, raw=raw):
                text, calls = parse_qwen_tool_calls(reply, tools)
                self.assertEqual(text, "")
                self.assertEqual(len(calls), 1)
                self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"x": expected})

    def test_wrong_types_and_nonfinite_values_stay_text(self):
        for kind, raw in (("array", "123"), ("integer", "true"), ("boolean", "[]"),
                          ("integer", "1.5"), ("number", "NaN"), ("array", "[Infinity]")):
            tools = [{"function": {"name": "f", "parameters": {
                "properties": {"x": {"type": kind}}}}}]
            reply = f"<function=f><parameter=x>\n{raw}\n</parameter></function>"
            with self.subTest(kind=kind, raw=raw):
                self.assertEqual(parse_qwen_tool_calls(reply, tools), (reply, []))

    def test_types_declared_through_anyof_oneof_allof_and_ref(self):
        # what pydantic / FastMCP write for
        #   search(query: str, limit: int | None, filters: Filters | None, tags: list[str] | None,
        #          exact: bool | None, opts: Filters, old: Filters = ..., note: str | None)
        nullable = lambda spec: {"anyOf": [spec, {"type": "null"}], "default": None}
        ref = {"$ref": "#/$defs/Filters"}
        tools = [{"type": "function", "function": {"name": "search", "parameters": {
            "type": "object",
            "$defs": {"Filters": {"type": "object", "properties": {"lang": {"type": "string"}}}},
            "properties": {
                "query": {"type": "string"}, "limit": nullable({"type": "integer"}),
                "filters": nullable(ref), "tags": nullable({"type": "array", "items": {"type": "string"}}),
                "exact": {"oneOf": [{"type": "boolean"}, {"type": "null"}]}, "opts": ref,
                "old": {"allOf": [ref], "default": {}}, "note": nullable({"type": "string"}),
                "any": {"anyOf": [{"type": "integer"}, {}]}, "lost": {"$ref": "#/$defs/Missing"}},
            "required": ["query"]}}}]
        written = [("query", "colibri"), ("limit", "5"), ("filters", '{"lang": "en"}'),
                   ("tags", "['a', 'b']"), ("exact", "True"), ("opts", '{"lang": "it"}'),
                   ("old", "{}"), ("note", "null"), ("any", "7"), ("lost", "[1]")]
        expected = {"query": "colibri", "limit": 5, "filters": {"lang": "en"}, "tags": ["a", "b"],
                    "exact": True, "opts": {"lang": "it"}, "old": {}, "note": None,
                    "any": "7", "lost": "[1]"}   # the last two declare no type: text, as before
        qwen = "<function=search>\n" + "".join(
            f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in written) + "</function>"
        mimo = "<tool_call><function=search>" + "".join(
            f"<parameter={k}>{v}</parameter>" for k, v in written) + "</function></tool_call>"
        for parse, reply in ((parse_qwen_tool_calls, qwen), (parse_mimo_tool_calls, mimo)):
            with self.subTest(parse=parse.__name__):
                _, calls = parse(reply, tools)
                self.assertEqual(len(calls), 1)
                self.assertEqual(json.loads(calls[0]["function"]["arguments"]), expected)
            for key, raw in (("limit", "five"), ("filters", "[1]"), ("opts", "7")):
                with self.subTest(parse=parse.__name__, key=key, raw=raw):   # a wrong type is no call
                    bad = reply.replace(dict(written)[key], raw)
                    self.assertEqual(parse(bad, tools)[1], [])

    def test_a_ref_that_points_at_itself_is_untyped(self):
        tools = [{"function": {"name": "f", "parameters": {
            "$defs": {"A": {"$ref": "#/$defs/A"}}, "properties": {"x": {"$ref": "#/$defs/A"}}}}}]
        _, calls = parse_qwen_tool_calls("<function=f><parameter=x>\n5\n</parameter></function>", tools)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"x": "5"})

    def test_unparsed_body_and_duplicate_parameters_are_not_recovered(self):
        for reply in (CALL.replace("</function>", "unparsed text</function>"),
                      CALL.replace("</function>", "<parameter=path>\nb.py\n</parameter></function>"),
                      CALL + CALL.replace("edit>", "undeclared>")):
            self.assertEqual(parse_qwen_tool_calls(reply, TOOLS), (reply, []))

    def test_only_accepted_wrapped_calls_are_removed(self):
        accepted = "<tool_call>" + CALL + "</tool_call>"
        rejected = accepted.replace("edit>", "undeclared>")
        text, calls = parse_qwen_tool_calls(accepted + "\n" + rejected, TOOLS)
        self.assertEqual(text, rejected)
        self.assertEqual(len(calls), 1)

    def test_stream_release_and_recovery_at_every_split(self):
        examples = (CALL, "<tool_call>" + CALL + "</tool_call>", "Example: " + CALL,
                    "```xml\n" + CALL + "\n```", CALL + " is an example",
                    CALL.replace("edit>", "undeclared>"))
        for reply in examples:
            expected, calls = parse_qwen_tool_calls(reply, TOOLS)
            for split in range(1, len(reply)):
                with self.subTest(reply=reply, split=split):
                    output = []
                    stream = QwenToolStream(output.append, TOOLS)
                    stream.feed(reply[:split])
                    stream.feed(reply[split:])
                    actual_calls = stream.finish()
                    self.assertEqual("".join(output), expected)
                    self.assertEqual(len(actual_calls), len(calls))


class QwenToolHTTPTest(unittest.TestCase):
    def setUp(self):
        self.engine = _ChunkEngine([])
        self.server = APIServer(("127.0.0.1", 0), self.engine, "test-model")
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.thread.join, 2)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.server.scheduler.close)

    def request(self, endpoint, reply, stream):
        self.engine.chunks = list(reply)  # split every marker across engine frames
        body = {"model": "test-model", "messages": [{"role": "user", "content": "test"}],
                "max_tokens": 1024, "stream": stream}
        if endpoint == "/v1/messages":
            body["tools"] = [{"name": "edit", "input_schema": TOOLS[0]["function"]["parameters"]}]
            body["thinking"] = {"type": "disabled"}
        else:
            body["tools"] = TOOLS
            body["enable_thinking"] = False
        request = Request(f"http://127.0.0.1:{self.server.server_port}" + endpoint,
                          data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=5) as response:
            raw = response.read().decode()
        if not stream:
            result = json.loads(raw)
            if endpoint == "/v1/messages":
                blocks = result["content"]
                return ("".join(b["text"] for b in blocks if b["type"] == "text"),
                        sum(b["type"] == "tool_use" for b in blocks))
            message = result["choices"][0]["message"]
            return message.get("content") or "", len(message.get("tool_calls") or [])
        text, calls = [], 0
        for line in raw.splitlines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            if endpoint == "/v1/messages":
                if event.get("type") == "content_block_delta":
                    text.append(event["delta"].get("text", ""))
                if event.get("type") == "content_block_start":
                    calls += event["content_block"]["type"] == "tool_use"
            else:
                for choice in event["choices"]:
                    delta = choice.get("delta") or {}
                    text.append(delta.get("content") or "")
                    calls += len(delta.get("tool_calls") or [])
        return "".join(text), calls

    def test_invalid_required_entry_is_a_400_before_generation(self):
        with patch("openai_server.ARCH", "qwen36"):
            for endpoint in ("/v1/chat/completions", "/v1/messages"):
                for invalid in ({}, [], 3, None):
                    with self.subTest(endpoint=endpoint, invalid=invalid):
                        malformed = json.loads(json.dumps(TOOLS))
                        malformed[0]["function"]["parameters"]["required"] = [invalid]
                        with patch(__name__ + ".TOOLS", malformed), self.assertRaises(HTTPError) as ctx:
                            self.request(endpoint, "plain prose", False)
                        self.assertEqual(ctx.exception.code, 400)
                        ctx.exception.close()

    def test_streaming_and_nonstreaming_agree_on_calls_and_examples(self):
        replies = (CALL, "Example: " + CALL, CALL + " is an example",
                   "```xml\n" + CALL + "\n```", CALL.replace("edit>", "undeclared>"),
                   "<tool_call>" + CALL + "</tool_call>",
                   "<tool_call>" + CALL.replace("edit>", "undeclared>") + "</tool_call>")
        for arch in ("qwen36", "qwen38"):
            with patch.multiple("openai_server", ARCH=arch, CHAT_FLAVOR=None):
                for endpoint in ("/v1/chat/completions", "/v1/messages"):
                    for reply in replies:
                        with self.subTest(arch=arch, endpoint=endpoint, reply=reply):
                            expected, calls = parse_qwen_tool_calls(reply, TOOLS)
                            for stream in (False, True):
                                self.assertEqual(self.request(endpoint, reply, stream),
                                                 (expected, len(calls)))



def _nullable(kind):
    return {"anyOf": [{"type": kind}, {"type": "null"}]}


# OpenAI strict mode, as HolmesGPT declares its tools (#3184): every parameter required, the optional ones nullable
STRICT = [{"type": "function", "function": {
    "name": "list_prometheus_rules", "strict": True,
    "parameters": {"type": "object", "additionalProperties": False,
                   "properties": {"rule_name": _nullable("string"), "max_depth": _nullable("integer"),
                                  "jq": _nullable("string"), "match": {"type": ["string", "null"]},
                                  "scope": {"$ref": "#/$defs/Scope"}, "cluster": {"type": "string"}},
                   "$defs": {"Scope": {"anyOf": [{"type": "string", "enum": ["all", "firing"]}, {"type": "null"}]}},
                   "required": ["rule_name", "max_depth", "jq", "match", "scope"]}}}]
STRICT_CALL = ("<tool_call>\n<function=list_prometheus_rules>\n<parameter=rule_name>\nLogShippingStopped\n"
               "</parameter>\n<parameter=max_depth>\n4\n</parameter>\n<parameter=jq>\n"
               ".groups[].rules[] | {name, expr: .query}\n</parameter>\n</function>\n</tool_call>")
STRICT_ARGS = {"rule_name": "LogShippingStopped", "max_depth": 4, "jq": ".groups[].rules[] | {name, expr: .query}",
               "match": None, "scope": None}


class StrictToolsTest(unittest.TestCase):
    def parse(self, reply, tools):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            text, calls = parse_qwen_tool_calls(reply, tools)
        return text, calls, err.getvalue()

    def test_a_strict_tools_omitted_nullable_parameters_come_back_null(self):
        text, calls, log = self.parse(STRICT_CALL, STRICT)
        self.assertEqual(text, "")
        self.assertEqual(len(calls), 1, log)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), STRICT_ARGS)
        self.assertNotIn("not taken", log)

    def test_a_required_parameter_without_null_still_refuses_the_call(self):
        tools = json.loads(json.dumps(STRICT))
        params = tools[0]["function"]["parameters"]
        params["required"].append("cluster")
        text, calls, log = self.parse(STRICT_CALL, tools)
        self.assertEqual(calls, [])
        self.assertEqual(text, STRICT_CALL)
        self.assertIn("[api] qwen tool call to 'list_prometheus_rules' not taken: missing required 'cluster'", log)

    def test_without_strict_the_call_is_refused_as_before_and_says_why(self):
        tools = json.loads(json.dumps(STRICT))
        del tools[0]["function"]["strict"]
        text, calls, log = self.parse(STRICT_CALL, tools)
        self.assertEqual((text, calls), (STRICT_CALL, []))
        self.assertIn("not taken: missing required 'match', 'scope'", log)

    def test_a_second_call_refused_beside_one_that_parsed_is_said(self):
        tools = json.loads(json.dumps(STRICT))
        del tools[0]["function"]["strict"]
        tools += TOOLS
        reply = "<tool_call>" + CALL + "</tool_call>\n" + STRICT_CALL
        text, calls, log = self.parse(reply, tools)
        self.assertEqual([c["function"]["name"] for c in calls], ["edit"])
        self.assertEqual(text, STRICT_CALL)
        self.assertEqual(log.count("not taken"), 1, log)
        self.assertNotIn("no call parsed", log)

    def test_a_name_in_another_case_is_the_declared_tool(self):
        # pi declares "bash"; Qwen4 wrote "Bash" and the call stayed text
        bash = [{"type": "function", "function": {"name": "bash", "parameters": {
            "type": "object", "properties": {"command": {"type": "string"},
                                             "timeout": {"type": "number"}}, "required": ["command"]}}}]
        reply = ("<tool_call>\n<function=Bash>\n<parameter=command>\nls /root/ && pwd\n</parameter>\n"
                 "<parameter=description>\nList root directory contents\n</parameter>\n</function>\n</tool_call>")
        text, calls, log = self.parse(reply, bash)
        self.assertEqual(text, "")
        self.assertEqual([c["function"]["name"] for c in calls], ["bash"])
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]),
                         {"command": "ls /root/ && pwd", "description": "List root directory contents"})
        self.assertNotIn("not taken", log)
        out = []
        stream = QwenToolStream(out.append, bash)
        for piece in (reply[:25], reply[25:70], reply[70:]):
            stream.feed(piece)
        self.assertEqual([c["function"]["name"] for c in stream.finish()], ["bash"])
        self.assertEqual("".join(out), "")
        # two declared tools that differ only in case: the name is not guessed
        both = bash + [{"type": "function", "function": {"name": "BASH", "parameters": {
            "type": "object", "properties": {"command": {"type": "string"}}}}}]
        _text, calls, log = self.parse(reply, both)
        self.assertEqual(calls, [])
        self.assertIn("not taken: the request declares no such tool", log)

    def test_every_refusal_names_its_reason(self):
        for broken, why in ((CALL.replace("edit>", "undeclared>"), "the request declares no such tool"),
                            (CALL.replace("<parameter=path>", "stray <parameter=path>"), "text outside its parameters"),
                            (CALL.replace('[{"line": 1}]', 'not-json'), "parameter 'edits' does not match its declared type"),
                            (CALL.replace("</function>", "<parameter=path>\nb.py\n</parameter>\n</function>"),
                             "parameter 'path' twice")):
            with self.subTest(why=why):
                _text, calls, log = self.parse("<tool_call>" + broken + "</tool_call>", TOOLS)
                self.assertEqual(calls, [])
                self.assertIn("not taken: " + why, log)
        closed = [{"function": {"name": "f", "parameters": {"additionalProperties": False,
                                                             "properties": {"x": {"type": "string"}}}}}]
        _text, calls, log = self.parse("<function=f><parameter=y>\n1\n</parameter></function>", closed)
        self.assertEqual(calls, [])
        self.assertIn("parameter 'y' is not declared", log)

    def test_streamed_calls_fill_too(self):
        out = []
        stream = QwenToolStream(out.append, STRICT)
        for piece in (STRICT_CALL[:30], STRICT_CALL[30:90], STRICT_CALL[90:]):
            stream.feed(piece)
        with contextlib.redirect_stderr(io.StringIO()):
            calls = stream.finish()
        self.assertEqual("".join(out), "")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), STRICT_ARGS)

    def test_the_other_families_fill_through_the_common_pass(self):
        # GLM's form, through the dispatcher every family's reply takes
        glm = ("<tool_call>list_prometheus_rules<arg_key>rule_name</arg_key><arg_value>LogShippingStopped</arg_value>"
               "<arg_key>max_depth</arg_key><arg_value>4</arg_value>"
               "<arg_key>jq</arg_key><arg_value>.groups[].rules[] | {name, expr: .query}</arg_value></tool_call>")
        with patch.object(openai_server, "ARCH", "glm"), patch.object(openai_server, "CHAT_FLAVOR", None):
            _content, calls = parse_arch_tool_calls(glm, STRICT)
            self.assertEqual(json.loads(calls[0]["function"]["arguments"]), STRICT_ARGS)
            _content, calls = parse_glm_tool_calls_strict(glm, STRICT)   # the opt-in strict GLM parse
            self.assertEqual(json.loads(calls[0]["function"]["arguments"]), STRICT_ARGS)
            plain = json.loads(json.dumps(STRICT))
            del plain[0]["function"]["strict"]
            _content, calls = parse_arch_tool_calls(glm, plain)   # without strict: the arguments as written
            self.assertNotIn("match", json.loads(calls[0]["function"]["arguments"]))

    def test_anthropic_strict_tools_keep_their_flag(self):
        fn = STRICT[0]["function"]
        tools, _choice = anthropic_tools({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"name": fn["name"], "strict": True, "input_schema": fn["parameters"]}]})
        self.assertIs(tools[0]["function"]["strict"], True)
        text, calls, _log = self.parse(STRICT_CALL, tools)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), STRICT_ARGS)

    def test_qwen_xml_tolerates_closing_parameter_eq(self):
        tools = [{
            "type": "function",
            "function": {
                "name": "ws_write",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            },
        }]
        reply = (
            "<tool_call>\n"
            "<function=ws_write>\n"
            "<parameter=path>\n"
            "_tools/roundtrip.txt\n"
            "</parameter=\n"
            "<parameter=content>\n"
            "LINE1 const x = 1;\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        text, calls = parse_qwen_tool_calls(reply, tools)
        self.assertEqual(text, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "ws_write")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {
            "path": "_tools/roundtrip.txt",
            "content": "LINE1 const x = 1;",
        })

if __name__ == "__main__":
    unittest.main()
