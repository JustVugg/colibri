"""`coli chat` surfaces the engine's CONTEXT_EXCEEDED refusal instead of an empty answer.

The legacy run_serve protocol has no ERROR frame: on an over-context turn the
engine emits an empty answer plus `STAT ... CONTEXT_EXCEEDED <cause>` (#2097).
The reason used to go only to the engine's stderr, which `coli chat` drains
into a temporary log and never shows, so the user saw empty answers until they
typed `:reset`, without being told to. The chat loop now reads the token on
the STAT line and prints the reason with the hint that actually fixes it.

The test runs the real cmd_chat in a child Python against a fake engine that
speaks the chat byte protocol. It checks visible refusal hints, complete UTF-8
transport, and recovery only after an explicit reset. No model or engine binary
is loaded; this does not test the engine's tokenizer or KV state.
"""
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

CLI = Path(__file__).resolve().parent.parent / "coli"

ENGINE = textwrap.dedent("""\
    import sys
    cause, trace = sys.argv[1:3]
    turns, reset = 0, False
    err, out = sys.stderr.buffer, sys.stdout.buffer
    out.write(b"\\x01\\x01READY\\x01\\x01\\n"); out.flush()
    out.write(b"STAT 0 0.00 0.0 1.00\\n"); out.flush()
    out.write(b"TIERS 0 0 0 0 0\\n"); out.flush()
    for line in sys.stdin.buffer:
        with open(trace, "a", encoding="ascii") as log:
            log.write(line.hex() + "\\n")
        if line.strip() == b"\\x02RESET":
            reset = True
            out.write(b"\\x01\\x01END\\x01\\x01\\n"); out.flush()
            out.write(b"STAT 0 0.00 0.0 1.00\\n"); out.flush()
            continue
        turns += 1
        if cause == "recover" and (turns == 1 or reset):
            out.write(b"accepted UTF-8: \\xe7\\x95\\x8c\\n\\x01\\x01END\\x01\\x01\\n")
            out.write(b"STAT 1 1.00 0.0 1.00\\n"); out.flush()
            continue
        # An over-context turn: empty answer, STAT refusal, no stderr reason
        # (the real engine's reason lives in the temp log the chat never shows).
        stat = b"STAT 0 0.00 0.0 1.00 99 0 CONTEXT_EXCEEDED"
        if cause:
            stat += b" " + (b"HISTORY_FULL" if cause == "recover" else cause.encode())
        out.write(b"\\n\\x01\\x01END\\x01\\x01\\n"); out.flush()
        out.write(stat + b"\\n"); out.flush()
""")

DRIVER = textwrap.dedent("""\
    import importlib.util, io, json, os, subprocess, sys, tempfile
    from importlib.machinery import SourceFileLoader
    from pathlib import Path
    from unittest import mock

    cli, engine, cause, prompts_file, trace = sys.argv[1:6]
    loader = SourceFileLoader("coli_chat_ctx", cli)
    spec = importlib.util.spec_from_loader(loader.name, loader)
    coli = importlib.util.module_from_spec(spec)
    loader.exec_module(coli)

    model = str(Path(engine).parent / "model")
    Path(model).mkdir()
    Path(model, "config.json").write_text('{"model_type": "glm_moe_dsa"}')
    real_popen = subprocess.Popen

    class Spinner:
        def __init__(self, label, tick=None): pass
        def start(self): pass
        def stop(self): pass

    prompts = iter(json.loads(Path(prompts_file).read_text(encoding="utf-8")))
    sent = []
    def fake_input(*_):
        try:
            sent.append(next(prompts)); return sent[-1]
        except StopIteration:
            raise EOFError

    args = coli.argparse.Namespace(model=model, cap=None, ngen=16, ram=0, topp=0, topk=0,
                                   no_attach=True, attach=None, api_key=None, stats="off",
                                   temp=None, think=None, effort=None, ctx=0)
    out = io.StringIO()
    with mock.patch.object(coli, "need_model"), \\
         mock.patch.object(coli, "banner"), \\
         mock.patch.object(coli, "env_for", return_value=dict(os.environ)), \\
         mock.patch.object(coli, "TTY", False), \\
         mock.patch.object(coli, "Spinner", Spinner), \\
         mock.patch.object(coli.subprocess, "Popen",
                           lambda cmd, **kw: real_popen([sys.executable, engine, cause, trace], **kw)), \\
         mock.patch("builtins.input", fake_input), \\
         mock.patch.object(sys, "stdout", out):
        try:
            coli.cmd_chat(args)
        except SystemExit:
            pass
    print(json.dumps({"output": out.getvalue(), "turns": len(sent)}, ensure_ascii=True))
""")


def chat(cause, prompts=None):
    with tempfile.TemporaryDirectory() as scratch:
        engine = Path(scratch, "engine.py")
        engine.write_text(ENGINE, encoding="utf-8")
        driver = Path(scratch, "driver.py")
        driver.write_text(DRIVER, encoding="utf-8")
        prompts_file = Path(scratch, "prompts.json")
        prompts_file.write_text(json.dumps(prompts if prompts is not None else
                                           ["first question", "second question"]),
                                encoding="utf-8")
        trace = Path(scratch, "frames.txt")
        try:
            result = subprocess.run([sys.executable, str(driver), str(CLI), str(engine), cause,
                                     str(prompts_file), str(trace)],
                                    capture_output=True, timeout=90)
        except subprocess.TimeoutExpired:
            raise AssertionError("`coli chat` hung talking to the refusing engine")
        frames = trace.read_text(encoding="ascii").splitlines() if trace.exists() else []
    if result.returncode:
        raise AssertionError(result.stderr.decode("utf-8", "replace")[-3000:])
    report = json.loads(result.stdout.decode("utf-8").strip().splitlines()[-1])
    report["frames"] = [bytes.fromhex(line) for line in frames]
    return report


class ChatContextExceededTest(unittest.TestCase):
    def test_refused_long_utf8_prompt_reaches_engine_whole_once(self):
        # More than the C render buffer: the CLI must leave the decision to
        # the engine, not cut the bytes or silently retry a shortened prompt.
        prompt = "界" * 24000 + " EXACT-TAIL-OF-REFUSED-PROMPT"
        self.assertGreater(len(prompt.encode("utf-8")), 65536)
        report = chat("RENDER_CLIPPED", [prompt])
        self.assertEqual(report["frames"], [prompt.encode("utf-8") + b"\n"])
        self.assertEqual(report["turns"], 1)
        self.assertIn("exceeded the 64KB render buffer", report["output"])

    def test_history_refusal_does_not_automatically_reset_or_replay(self):
        prompts = ["keep this history", "another complete question"]
        report = chat("HISTORY_FULL", prompts)
        self.assertEqual(report["frames"], [(p + "\n").encode() for p in prompts])
        self.assertEqual(report["output"].count("type :reset to clear it and continue"), 2)

    def test_explicit_reset_after_history_refusal_allows_next_answer(self):
        prompts = ["first question", "history is now full", ":reset", "new question 界"]
        report = chat("recover", prompts)
        self.assertEqual(report["frames"], [b"first question\n", b"history is now full\n",
                                            b"\x02RESET\n", "new question 界\n".encode()])
        self.assertEqual(report["output"].count("the conversation history no longer fits"), 1)
        self.assertEqual(report["output"].count("accepted UTF-8: 界"), 2)
        self.assertIn("memory cleared", report["output"])

    def test_history_full_names_the_reset_hint(self):
        report = chat("HISTORY_FULL")
        self.assertEqual(report["turns"], 2)
        self.assertIn("the conversation history no longer fits the context", report["output"])
        self.assertIn("type :reset to clear it and continue", report["output"])

    def test_prompt_too_long_says_shorten_or_raise_ctx(self):
        report = chat("PROMPT_TOO_LONG")
        self.assertIn("this turn does not fit the context", report["output"])
        self.assertIn("shorten the prompt or raise CTX", report["output"])

    def test_render_clipped_says_paste_shorter_chunks(self):
        report = chat("RENDER_CLIPPED")
        self.assertIn("exceeded the 64KB render buffer", report["output"])
        self.assertIn("paste it in shorter chunks", report["output"])

    def test_older_engine_without_a_cause_token_still_explains(self):
        report = chat("")
        self.assertIn("[context is full:", report["output"])
        self.assertIn("shorten the prompt or raise CTX", report["output"])


if __name__ == "__main__":
    unittest.main()
