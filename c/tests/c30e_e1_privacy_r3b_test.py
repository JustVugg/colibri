#!/usr/bin/env python3
"""R3b production privacy qualification (model-free, synthetic canaries).

Exercises the actual production boundaries, never a schema helper alone:
  * openai_server._build_request_timings / _append_timings_log (the code
    with_timings delegates to), including its persisted JSONL sink;
  * c30d_workload.main() (the qualification client writer) over a stubbed
    urllib transport: success, HTTP-error and transport-error paths, plus
    --dry-run and the inherited-fd secret channel;
  * c30e_e1_supervised_runner.stale_processes() and
    c30e_e1_build_gated.stale() process-evidence serializers against a live
    dummy process carrying a canary argument.

No live server, model, credential or network is used. Canary values appear
only in memory and in the stubbed transport; every persisted file and every
captured stdout/stderr stream is asserted canary-free. This script prints
fixed PASS lines only.

Usage: test <outdir>
"""
import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "c"))
sys.path.insert(0, str(ROOT / "c" / "tools"))

CANARY = "R3BCANARY7f3a9"
C_CONTENT = CANARY + "-content-UNIQUE"
C_REASONING = CANARY + "-reasoning-UNIQUE"
C_KEY = CANARY + "-key-UNIQUE"
C_ERROR = CANARY + "-httperrorbody-UNIQUE"
C_TRANSPORT = CANARY + "-transport-UNIQUE"
C_ARGV = CANARY + "-argv-UNIQUE"
C_STR = CANARY + "-string-UNIQUE"
ALL_CANARIES = [C_CONTENT, C_REASONING, C_KEY, C_ERROR, C_TRANSPORT, C_ARGV, C_STR]

failures = []


def check(cond, label):
    if not cond:
        failures.append(label)
        print(f"FAIL {label}", file=sys.stderr)
    return cond


def check_no_canary(text, label):
    for canary in ALL_CANARIES:
        check(canary not in text, f"{label}: canary leaked")


# ---------------------------------------------------------------- production
def production_sink(outdir):
    import openai_server as gw

    stats = {
        "completion_tokens": 7,
        "prefill_s": 1.25,
        "prompt_tokens": 64,
        "exec_profile": 1,
        "exec_pre_attn_wall_s": 0.5,
        "exec_pre_attn_calls": 3,
        "exec_dec_moe_gu_body_s": 0.25,
        f"exec_{CANARY}_wall_s": 1.0,
        f"exec_pre_attn_{CANARY}": 2.0,
        "exec_canary_region_wall_s": 1.0,
        "prefix_reuse_source": "live_state",
        "prefix_reuse_miss": C_STR,
        "snapshot_restore_s": float("inf"),
        "prefill_moe_s": float("nan"),
        "decode_moe_s": True,
        "decode_step_s": "1.5",
        "unknown_field": C_STR,
        "prompt": C_STR,
    }
    timings = gw._build_request_timings(
        stats, request_started=100.0, generation_started=101.0, queue_wait=0.25,
        accepted=101.5, first_output=102.0, finished=104.0)
    check(timings.get("prefill_s") == 1.25, "prod prefill_s preserved")
    check(timings.get("prompt_tokens") == 64, "prod prompt_tokens preserved")
    check(timings.get("exec_profile") == 1, "prod exec_profile preserved")
    check(timings.get("exec_pre_attn_wall_s") == 0.5, "prod exec wall preserved")
    check(timings.get("exec_pre_attn_calls") == 3, "prod exec calls preserved")
    check(timings.get("exec_dec_moe_gu_body_s") == 0.25, "prod exec body preserved")
    check(timings.get("prefix_reuse_source") == "live_state", "prod reuse enum preserved")
    check(timings.get("engine_ttft_s") == 1.0, "prod computed ttft preserved")
    check(timings.get("decode_tokens_per_sec") == 3.5, "prod computed rate preserved")
    check("prefix_reuse_miss" not in timings, "prod free-string miss dropped")
    check("snapshot_restore_s" not in timings, "prod inf dropped")
    check("prefill_moe_s" not in timings, "prod nan dropped")
    check("decode_moe_s" not in timings, "prod bool dropped")
    check("decode_step_s" not in timings, "prod string number dropped")
    check("exec_canary_region_wall_s" not in timings, "prod fake region dropped")
    check(all(CANARY not in k for k in timings), "prod canary key dropped")
    check(all(v != C_STR for v in timings.values()), "prod canary value dropped")
    json.dumps(timings, allow_nan=False)  # must serialize strictly

    log = outdir / "timings-log.jsonl"
    gw._append_timings_log(str(log), stream=False,
                           completion_tokens=7, timings=timings)
    gw._append_timings_log(str(log), stream=True,
                           completion_tokens=C_STR, timings=timings)
    raw = log.read_text()
    check_no_canary(raw, "prod log sink")
    rows = [json.loads(line) for line in raw.splitlines()]
    check(len(rows) == 2 and rows[0]["completion_tokens"] == 7,
          "prod log count preserved")
    check(rows[1]["completion_tokens"] is None, "prod log bad count nulled")
    check(rows[0]["timings"].get("exec_pre_attn_wall_s") == 0.5,
          "prod log numeric preserved")

    blocker = outdir / "blocker"
    blocker.write_text("x")
    gw._append_timings_log(str(blocker / "child.jsonl"), stream=False,
                           completion_tokens=1, timings=timings)  # I/O failure: silent
    print("R3B production-sink PASS" if not failures else "R3B production-sink FAIL")


# ------------------------------------------------------------------ workload
def load_workload():
    path = ROOT / "researchLogs/logs/colibri-c12-workloads/c30d_workload.py"
    spec = importlib.util.spec_from_file_location("c30d_workload", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeResp:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode()

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def run_workload(wl, argv):
    old_argv = sys.argv
    sys.argv = argv
    out, err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = wl.main()
    finally:
        sys.argv = old_argv
    return rc, out.getvalue(), err.getvalue()


def key_fd():
    read_fd, write_fd = os.pipe()
    os.write(write_fd, C_KEY.encode())
    os.close(write_fd)
    return read_fd


def qualification_writer(outdir):
    wl = load_workload()
    seen_headers = []
    reply = {
        "choices": [{"message": {"content": C_CONTENT,
                                 "reasoning_content": C_REASONING},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                  "evil_" + CANARY: 42, "nested": {"detail": C_STR}},
    }

    def ok_urlopen(req, timeout=None):
        seen_headers.append(req.get_header("Authorization"))
        return FakeResp(reply)

    real_urlopen = urllib.request.urlopen
    try:
        urllib.request.urlopen = ok_urlopen
        rc, so, se = run_workload(wl, [
            "c30d_workload.py", "--out-dir", str(outdir / "on"),
            "--phase", "on", "--api-key-fd", str(key_fd())])
    finally:
        urllib.request.urlopen = real_urlopen
    check(rc == 0, "workload success rc")
    check(seen_headers and all(h == "Bearer " + C_KEY for h in seen_headers),
          "workload fd secret channel used")
    check_no_canary(so, "workload stdout")
    check_no_canary(se, "workload stderr")
    files = [p for p in (outdir / "on").rglob("*") if p.is_file()]
    check(len(files) >= 2, "workload wrote evidence")
    for path in files:
        check_no_canary(path.read_text(), f"workload persisted {path.name}")
    entry = json.loads(next(outdir.glob("on/req-*.json")).read_text())
    check(not ({"content", "reasoning", "request", "reply"} & entry.keys()),
          "workload payload fields absent")
    check(entry["content_chars"] == len(C_CONTENT), "workload content count kept")
    check(entry["reasoning_chars"] == len(C_REASONING), "workload reasoning count kept")
    check(entry["finish_reason"] == "stop", "workload finish enum kept")
    check(entry["usage"] == {"prompt_tokens": 10, "completion_tokens": 5,
                             "total_tokens": 15}, "workload usage sanitized")

    def http_error_urlopen(req, timeout=None):
        raise urllib.error.HTTPError(
            "http://127.0.0.1/never", 503, "unavailable", {},
            io.BytesIO(("body " + C_ERROR).encode()))

    urllib.request.urlopen = http_error_urlopen
    try:
        rc, so, se = run_workload(wl, [
            "c30d_workload.py", "--out-dir", str(outdir / "httpfail"),
            "--phase", "off", "--api-key-fd", str(key_fd())])
    finally:
        urllib.request.urlopen = real_urlopen
    check(rc == 2, "workload HTTP failure rc")
    check("HTTP 503" in se, "workload HTTP fixed-code output")
    check_no_canary(se, "workload HTTP stderr")
    check_no_canary(so, "workload HTTP stdout")

    def transport_urlopen(req, timeout=None):
        raise OSError(C_TRANSPORT)

    urllib.request.urlopen = transport_urlopen
    try:
        rc, so, se = run_workload(wl, [
            "c30d_workload.py", "--out-dir", str(outdir / "transfail"),
            "--phase", "off", "--api-key-fd", str(key_fd())])
    finally:
        urllib.request.urlopen = real_urlopen
    check(rc == 2 and "transport_error" in se, "workload transport fixed-code output")
    check_no_canary(se, "workload transport stderr")

    rc, so, se = run_workload(wl, [
        "c30d_workload.py", "--out-dir", str(outdir / "unused"),
        "--phase", "off", "--dry-run", "--api-key-fd", str(key_fd())])
    check(rc == 0, "workload dry-run rc")
    check("Session nonce" not in so, "workload dry-run prints no prompt")
    check_no_canary(so + se, "workload dry-run streams")
    print("R3B qualification-writer PASS" if not failures
          else "R3B qualification-writer FAIL")


# ----------------------------------------------------------- process evidence
def process_evidence(outdir):
    import c30e_e1_supervised_runner as supervised
    import c30e_e1_build_gated as build_gated

    # A copied system binary is SIGKILLed by AMFI on macOS, so build a tiny
    # native sleeper named like the engine; its comm matches the stale
    # needles while its argv carries only the canary.
    fake = outdir / "qwen36yes"
    src = outdir / "qwen36yes.c"
    src.write_text("#include <unistd.h>\nint main(void) { pause(); return 0; }\n")
    build = subprocess.run(["clang", "-O1", str(src), "-o", str(fake)],
                           capture_output=True, text=True, timeout=60)
    check(build.returncode == 0, "dummy sleeper compiled")
    proc = subprocess.Popen([str(fake), C_ARGV],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        lines, gated = [], []
        for _ in range(50):
            lines = supervised.stale_processes()
            gated = build_gated.stale()
            if lines and gated:
                break
            time.sleep(0.1)
        check(bool(lines), "supervised stale serializer saw dummy process")
        check(bool(gated), "build-gated stale serializer saw dummy process")
        for label, evidence in (("supervised", lines), ("build-gated", gated)):
            joined = "\n".join(str(x) for x in evidence)
            check(C_ARGV not in joined, f"{label} serializer leaked argv canary")
            check(CANARY not in joined, f"{label} serializer leaked canary")
    finally:
        proc.terminate()
        proc.wait(timeout=5)
    print("R3B process-evidence PASS" if not failures else "R3B process-evidence FAIL")


def main():
    if len(sys.argv) < 2:
        print("usage: test <outdir>", file=sys.stderr)
        return 2
    outdir = Path(sys.argv[1])
    outdir.mkdir(parents=True, exist_ok=True)
    production_sink(outdir)
    qualification_writer(outdir)
    process_evidence(outdir)
    if failures:
        print(f"R3B all FAIL checks={len(failures)}")
        return 1
    print("R3B all PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
