"""tools/eval_glm.py --server: every family but GLM is scored through its gateway.

`coli bench` starts the private server `coli run` uses and hands the harness its
address. One POST /v1/completions per answer option, `echo` + `logprobs` + one
greedy token, and the option's log-likelihood is the sum over the tail of the
echoed prompt that spells the option. These tests drive the real harness against
a stand-in gateway on a local port: the request it sends, the positions it sums,
the accuracy it prints, and the refusals -- an echo that does not end with the
option, a position without a finite logprob, a gateway that turns every request
down -- that must never become an accuracy. No model and no `tokenizers`.
"""
import contextlib
import importlib.util
import io
import json
import pathlib
import re
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
TOOLS = HERE.parent / "tools"

_spec = importlib.util.spec_from_file_location("eval_gateway_under_test", TOOLS / "eval_glm.py")
EVAL = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EVAL)


def reply(tokens, values, prompt_tokens, tops=None):
    """A /v1/completions echo reply, the arrays the gateway builds."""
    if tops is None:
        tops = [{} if v is None else {t: v} for t, v in zip(tokens, values)]
    return {"choices": [{"text": "".join(tokens), "logprobs": {
                "tokens": tokens, "token_logprobs": values, "top_logprobs": tops,
                "text_offset": [sum(len(t) for t in tokens[:i]) for i in range(len(tokens))]}}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": len(tokens) - prompt_tokens,
                      "total_tokens": len(tokens)}}


class ContinuationTests(unittest.TestCase):
    def test_the_option_is_the_tail_of_the_echoed_prompt(self):
        r = reply(["The", " capital", " is", " Paris", "."], [None, -1.0, -2.0, -0.5, -3.0], 4)
        self.assertEqual(EVAL.gateway_continuation(r, " Paris"), (-0.5, 1, 1))

    def test_a_token_across_the_boundary_belongs_to_the_option(self):
        # "ab" + "cd" read as "a" | "bc" | "d": the longest common prefix of the context's
        # tokens is "a", so "bc" and "d" are the option's, as build_requests splits them
        r = reply(["<s>", "a", "bc", "d"], [None, -1.0, -2.0, -0.25], 4)
        self.assertEqual(EVAL.gateway_continuation(r, "cd"), (-2.25, 2, 1))

    def test_whatever_the_engine_put_in_front_is_context(self):
        r = reply(["<|startoftext|>", "2", " +", " 2", " =", " 4"],
                  [None, -9.0, -1.0, -1.0, -1.0, -0.125], 6)
        self.assertEqual(EVAL.gateway_continuation(r, " 4"), (-0.125, 1, 1))

    def test_a_codepoint_split_over_two_tokens_counts_both(self):
        r = reply(["x", "", "é"], [None, -1.0, -2.0], 3)
        self.assertEqual(EVAL.gateway_continuation(r, "é"), (-3.0, 2, 1))

    def test_greedy_only_when_every_position_is_its_top_candidate(self):
        tops = [{}, {"x": -0.1}, {" B": -0.5}]
        r = reply(["Q", " A", " B"], [None, -0.7, -0.5], 3, tops)
        self.assertEqual(EVAL.gateway_continuation(r, " A B"), (-1.2, 2, 0))
        self.assertEqual(EVAL.gateway_continuation(r, " B"), (-0.5, 1, 1))

    def test_refusals(self):
        cases = (
            ("no end", reply(["The", " sun"], [None, -1.0], 2), " moon", "does not end with"),
            ("no context", reply(["Paris"], [None], 1), "Paris", "no context token"),
            ("null value", reply(["a", " b"], [None, None], 2), " b", "no finite logprob"),
            ("positive", reply(["a", " b"], [None, 0.5], 2), " b", "no finite logprob"),
            ("arrays", reply(["a", " b", " c", " d"], [None, -1.0, -1.0, -1.0], 2), " b",
             "do not match"),
            ("empty option", reply(["a", " b"], [None, -1.0], 2), "", "does not end with"),
            ("no echo", {"choices": [{"text": "x", "logprobs": None}],
                         "usage": {"prompt_tokens": 1}}, "x", "no echoed logprobs"),
        )
        for name, r, cont, message in cases:
            with self.subTest(name):
                with self.assertRaisesRegex(EVAL.EvidenceError, message):
                    EVAL.gateway_continuation(r, cont)

    def test_the_request_reads_the_prompt_out_and_one_greedy_token(self):
        self.assertEqual(EVAL.gateway_score_body("m", "The sun"),
                         {"model": "m", "prompt": "The sun", "max_tokens": 1, "temperature": 0,
                          "logprobs": 1, "echo": True})


class FakeGateway:
    """A gateway on a local port that reads a prompt out word by word: position 0 has
    nothing before it (null), a word the `liked` set names costs -0.1, any other -4.0.
    `fail_from` answers every request from that index on with `fail_status`;
    `drop_echo` answers with an echo that lost the prompt's last character."""

    def __init__(self, case, liked=(), fail_from=None, fail_status=400, drop_echo=False):
        self.requests = []
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send(200, {"data": [{"id": "fixture-model"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                index = len(gateway.requests)
                gateway.requests.append((self.path, body))
                if fail_from is not None and index >= fail_from:
                    self._send(fail_status, {"error": {"message": "the engine said no",
                                                       "type": "invalid_request_error"}})
                    return
                prompt = body["prompt"][:-1] if drop_echo else body["prompt"]
                tokens = re.findall(r"\s*\S+|\s+", prompt)
                values = [None] + [-0.1 if t.strip() in liked else -4.0 for t in tokens[1:]]
                tops = [{}] + [{t: v} for t, v in zip(tokens[1:], values[1:])]
                self._send(200, reply(tokens + ["."], values + [-1.0], len(tokens),
                                      tops + [{".": -1.0}]))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        case.addCleanup(thread.join, 5)
        case.addCleanup(self.server.server_close)
        case.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_port}"


class GatewayRunTests(unittest.TestCase):
    def run_main(self, gateway, *extra, tasks="smoke"):
        out = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        out.close()
        self.addCleanup(pathlib.Path(out.name).unlink)
        argv = ["eval_glm.py", "--server", gateway.base, "--tasks", tasks, "--out", out.name, *extra]
        stdout, stderr = io.StringIO(), io.StringIO()
        # the gateway mode must not need `tokenizers`: an import of it fails here
        with mock.patch.object(sys, "argv", argv), mock.patch.dict(sys.modules, {"tokenizers": None}), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = EVAL.main()
        return code, stdout.getvalue(), stderr.getvalue(), pathlib.Path(out.name).read_text()

    def test_smoke_scores_every_option_and_prints_the_table(self):
        gateway = FakeGateway(self, liked={"Paris", "4", "east"})
        code, stdout, stderr, csv = self.run_main(gateway)
        self.assertEqual(code, 0, stderr)
        self.assertRegex(stdout, r"smoke\s+3\s+100\.0%\s+100\.0%")
        self.assertIn("MEAN acc_norm: 100.0% across 1 tasks", stdout)
        self.assertIn("(gateway: ", stderr)
        self.assertIn("9/9 scored, 9 continuation tokens", stderr)
        self.assertEqual(len(gateway.requests), 9)
        for path, body in gateway.requests:
            self.assertEqual(path, "/v1/completions")
            self.assertEqual(body["model"], "fixture-model")   # asked /v1/models
            self.assertEqual((body["echo"], body["logprobs"], body["max_tokens"], body["temperature"]),
                             (True, 1, 1, 0))
        self.assertEqual(gateway.requests[0][1]["prompt"], "The capital of France is Paris")
        rows = [line for line in csv.splitlines() if line and line[0].isdigit()]
        self.assertEqual(len(rows), 9)
        self.assertEqual(rows[0].split(","), ["0", "smoke", "0", "0", "1", "6", "0", "-0.1", "1"])
        self.assertIn("# finished: 9/9", csv)

    def test_a_wrong_answer_lowers_the_score(self):
        gateway = FakeGateway(self, liked={"Berlin", "4", "east"})
        code, stdout, _stderr, _csv = self.run_main(gateway, "--model-id", "named")
        self.assertEqual(code, 0)
        self.assertRegex(stdout, r"smoke\s+3\s+66\.7%")
        self.assertTrue(all(body["model"] == "named" for _path, body in gateway.requests))

    def test_multi_token_options_from_a_data_file(self):
        with tempfile.TemporaryDirectory() as data:
            pathlib.Path(data, "fixture.jsonl").write_text(json.dumps(
                {"ctx": "A man walks", "choices": [" into the bar", " out"], "gold": 0}) + "\n")
            gateway = FakeGateway(self, liked={"into", "the", "bar"})
            code, stdout, stderr, csv = self.run_main(gateway, "--data", data, tasks="fixture")
        self.assertEqual(code, 0, stderr)
        self.assertRegex(stdout, r"fixture\s+1\s+100\.0%")
        self.assertIn("2/2 scored, 4 continuation tokens", stderr)
        self.assertIn(",3,13,0,", csv)            # three tokens, thirteen characters

    def test_a_gateway_that_refuses_everything_reports_nothing(self):
        gateway = FakeGateway(self, fail_from=0)
        code, stdout, stderr, csv = self.run_main(gateway)
        self.assertEqual(code, 1)
        self.assertIn("EVIDENCE INCOMPLETE: nothing scored: HTTP 400", stderr)
        self.assertIn("the engine said no", stderr)
        self.assertNotIn("MEAN acc_norm", stdout)
        self.assertIn("# INCOMPLETE: 0/9", csv)
        self.assertEqual(len(gateway.requests), 1)   # stopped at the first refusal

    def test_a_gateway_that_fails_part_way_leaves_a_partial_table(self):
        gateway = FakeGateway(self, liked={"Paris", "4", "east"}, fail_from=4, fail_status=500)
        code, stdout, stderr, csv = self.run_main(gateway)
        self.assertEqual(code, 0)
        self.assertIn("WARNING: only 4/9 requests scored", stderr)
        self.assertIn("MEAN acc_norm", stdout)
        self.assertIn("# finished: 4/9", csv)
        self.assertIn("# INCOMPLETE: 4/9 requests scored", csv)

    def test_an_echo_that_is_not_the_prompt_is_never_an_accuracy(self):
        gateway = FakeGateway(self, liked={"Paris"}, drop_echo=True)
        code, stdout, stderr, csv = self.run_main(gateway)
        self.assertEqual(code, 1)
        self.assertIn("EVIDENCE INCOMPLETE: request 0: the echoed prompt does not end with", stderr)
        self.assertNotIn("MEAN acc_norm", stdout)
        self.assertIn("# INCOMPLETE: 0/9", csv)

    def test_dry_builds_the_prompts_and_calls_nothing(self):
        gateway = FakeGateway(self)
        code, _stdout, stderr, _csv = self.run_main(gateway, "--dry")
        self.assertEqual(code, 0)
        self.assertIn("The gateway was not called", stderr)
        self.assertEqual(gateway.requests, [])

    def test_neither_a_model_nor_a_gateway_is_a_usage_error(self):
        with mock.patch.object(sys, "argv", ["eval_glm.py", "--tasks", "smoke"]), \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as exited:
                EVAL.main()
        self.assertEqual(exited.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
