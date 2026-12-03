#!/usr/bin/env python3
"""nemotron, started the way the gateway starts it, answers serve frames on a tiny checkpoint.

SNAP and SERVE=1 in the environment, the expert cache size as the only argument. It drives the engine
frame by frame and checks STOP and CANCEL the way the gateway uses them: during a turn they end that
turn only, between turns they change nothing (an earlier serve loop exited on any STOP and never
shortened a turn)."""
import os
import subprocess
import sys
import tempfile
import threading


def submit(rid, budget, prompt=b"hi"):
    # SUBMIT <id> <slot> <bytes> <max_tokens> <temperature> <top_p>\n<payload>\n (serve_codec.h)
    return b"SUBMIT %s 0 %d %d 0 1\n%s\n" % (rid.encode(), len(prompt), budget, prompt)


def main():
    binary = os.path.abspath(sys.argv[1])
    with tempfile.TemporaryDirectory() as td:
        fdir = os.path.join(td, "fix")
        subprocess.check_call([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools",
                                                            "make_nemotron_tiny.py"), "--output", fdir, "--quant", "mixed"])
        # openai_server.py: [executable, cap] with SNAP and SERVE=1 in the environment
        env = dict(os.environ, SNAP=fdir, SERVE="1", COLI_NEMOTRON_CPU="1")
        p = subprocess.Popen([binary, "64"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        watchdog = threading.Timer(120, p.kill)
        watchdog.start()
        try:
            def send(frames):
                p.stdin.write(frames)
                p.stdin.flush()

            def line():
                s = p.stdout.readline().decode("ascii").rstrip("\r\n")
                assert s, "engine closed its output (exit code %r)" % p.poll()
                return s

            head = [line(), line(), line()]
            assert head[:2] == ["\x01\x01READY\x01\x01", "CAPS vision=1"] and head[2].startswith("STAT 0 "), head

            # The fixture has no tokenizer, so each prompt is the BOS token alone and no DATA frame is written.
            # DONE <id> STAT <completion_tokens> <tok/s> <hit%> <rss> <prompt_tokens> <length_limited>
            def done(rid):
                f = line().split()
                assert f[:3] == ["DONE", rid, "STAT"], f
                return int(f[3]), f[8]

            send(b"NOISE x\n" + submit("r1", 4, b"hello"))
            assert done("r1") == (4, "1")
            # between turns: STOP/CANCEL for a finished or unknown id change nothing and the engine keeps serving
            send(b"STOP r1\nCANCEL zz\n" + submit("r2", 3))
            assert done("r2") == (3, "1")
            # baseline for the same greedy turn without STOP: the tiny model reaches EOS on its own before the
            # budget, so "fewer than the budget" alone would pass with STOP ignored
            send(submit("r3a", 60))
            n_free, _ = done("r3a")
            # STOP during the turn (already in the pipe when the turn starts): DONE early, not length limited
            send(submit("r3", 60) + b"STOP r3\n")
            n3, lim3 = done("r3")
            assert n3 < n_free and lim3 == "0", (n3, n_free, lim3)
            # CANCEL during the turn: ERROR CANCELLED and no DONE
            send(submit("r4", 60) + b"CANCEL r4\n")
            assert line() == "ERROR r4 CANCELLED"
            send(submit("r5", 3))
            assert done("r5") == (3, "1")
            p.stdin.close()
            rest = p.stdout.read()
            assert rest == b"", rest
            assert p.wait() == 0, p.returncode
        finally:
            watchdog.cancel()
            if p.poll() is None:
                p.kill()
    print("[PASS] serve: READY and CAPS, SUBMIT -> DONE, unknown line ignored, STOP/CANCEL between turns ignored, "
          "STOP during a turn -> early DONE, CANCEL during a turn -> ERROR CANCELLED, exit 0 on EOF")


if __name__ == "__main__":
    main()
