#!/usr/bin/env python3
"""R3b production privacy qualification (model-free, synthetic canaries).

Exercises the actual production boundaries, never a schema helper alone:
  * openai_server._build_request_timings / _append_timings_log (the code
    with_timings delegates to), including its persisted JSONL sink and
    malformed/unhashable enum inputs;
  * c30d_workload.main() (the qualification client writer) over a stubbed
    urllib transport: the required inherited-fd secret channel (argv keys
    rejected), success with safe-fields-only evidence (no model/URL/path
    values, no unsalted text hashes), authorized in-memory off/on content
    comparison plus c30d_compare.check_outputs, malformed-reply and
    writer failures with fixed diagnostics, HTTP/transport errors;
  * c30e_e1_supervised_runner.stale_processes(),
    c30e_e1_build_gated.stale() and c30e_e1_resource_runner.stale_processes()
    against direct, interpreter-launched and wrapper-script dummy
    processes: detection covers all three privately, while serialized
    proof is pid/ppid/etime plus a fixed classification only.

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
C_MODEL = CANARY + "-model-UNIQUE"
C_URL = CANARY + "-url-UNIQUE"
C_PATH = CANARY + "-path-UNIQUE"
ALL_CANARIES = [C_CONTENT, C_REASONING, C_KEY, C_ERROR, C_TRANSPORT, C_ARGV,
                C_STR, C_MODEL, C_URL, C_PATH]

failures = []


def check(cond, label):
    if not cond:
        failures.append(label)
        print(f"FAIL {label}", file=sys.stderr)
    return cond


def check_no_canary(text, label):
    for canary in ALL_CANARIES:
        check(canary not in text, f"{label}: canary leaked")


def check_clean_streams(so, se, label):
    check("Traceback" not in so + se, f"{label}: traceback leaked")
    check_no_canary(so, f"{label} stdout")
    check_no_canary(se, f"{label} stderr")


def check_files_clean(directory, label):
    files = [p for p in Path(directory).rglob("*") if p.is_file()]
    check(len(files) >= 2, f"{label}: evidence files present")
    for path in files:
        check_no_canary(path.read_text(), f"{label} persisted {path.name}")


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
    times = dict(request_started=100.0, generation_started=101.0, queue_wait=0.25,
                 accepted=101.5, first_output=102.0, finished=104.0)
    timings = gw._build_request_timings(stats, **times)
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

    # Malformed enum inputs: unhashable/non-str values are dropped after a
    # type check, never raised out of the builder or the log writer.
    bad_stats = dict(stats)
    bad_stats["prefix_reuse_source"] = ["live_state"]
    bad_stats["prefix_reuse_miss"] = {"detail": C_STR}
    bad_timings = gw._build_request_timings(bad_stats, **times)
    check("prefix_reuse_source" not in bad_timings, "prod list enum dropped")
    check("prefix_reuse_miss" not in bad_timings, "prod dict enum dropped")
    check(bad_timings.get("prefill_s") == 1.25, "prod numeric survives bad enums")

    log = outdir / "timings-log.jsonl"
    gw._append_timings_log(str(log), stream=False,
                           completion_tokens=7, timings=timings)
    gw._append_timings_log(str(log), stream=True,
                           completion_tokens=C_STR, timings=timings)
    gw._append_timings_log(str(log), stream=False, completion_tokens=1, timings={
        "prefix_reuse_source": [C_STR], "prefix_reuse_miss": {"x": C_STR},
        "engine_ttft_s": 2.0, "evil": C_STR, 7: C_STR})
    gw._append_timings_log(str(log), stream=False, completion_tokens=0,
                           timings=[C_STR])
    gw._append_timings_log(str(log), stream=False, completion_tokens=0,
                           timings=None)
    raw = log.read_text()
    check_no_canary(raw, "prod log sink")
    rows = [json.loads(line) for line in raw.splitlines()]
    check(len(rows) == 5 and rows[0]["completion_tokens"] == 7,
          "prod log count preserved")
    check(rows[1]["completion_tokens"] is None, "prod log bad count nulled")
    check(rows[0]["timings"].get("exec_pre_attn_wall_s") == 0.5,
          "prod log numeric preserved")
    check(rows[2]["timings"] == {"engine_ttft_s": 2.0},
          "prod log malformed enums dropped")
    check(rows[3]["timings"] == {} and rows[4]["timings"] == {},
          "prod log non-dict timings emptied")

    blocker = outdir / "blocker"
    blocker.write_text("x")
    gw._append_timings_log(str(blocker / "child.jsonl"), stream=False,
                           completion_tokens=1, timings=timings)  # I/O failure: silent
    print("R3B production-sink PASS" if not failures else "R3B production-sink FAIL")


# ------------------------------------------------------------------ workload
def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_workload():
    return load_module("c30d_workload",
                       ROOT / "researchLogs/logs/colibri-c12-workloads/c30d_workload.py")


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
            try:
                rc = wl.main()
            except SystemExit as exc:
                rc = exc.code if isinstance(exc.code, int) else 2
    finally:
        sys.argv = old_argv
    return rc, out.getvalue(), err.getvalue()


def key_fd():
    read_fd, write_fd = os.pipe()
    os.write(write_fd, C_KEY.encode())
    os.close(write_fd)
    return read_fd


def empty_fd():
    read_fd, write_fd = os.pipe()
    os.close(write_fd)
    return read_fd


def with_urlopen(fn, wl, argv):
    real = urllib.request.urlopen
    urllib.request.urlopen = fn
    try:
        return run_workload(wl, argv)
    finally:
        urllib.request.urlopen = real


def read_entries(directory):
    entries = {}
    for path in Path(directory).glob("req-*.json"):
        entry = json.loads(path.read_text())
        entries[entry["index"]] = entry
    return entries


def qualification_writer(outdir):
    wl = load_workload()
    compare = load_module("c30d_compare",
                          ROOT / "researchLogs/logs/colibri-c12-workloads/c30d_compare.py")
    seen_headers, seen_payloads, calls = [], [], []

    def make_ok(payload):
        def ok_urlopen(req, timeout=None):
            calls.append(1)
            seen_headers.append(req.get_header("Authorization"))
            seen_payloads.append(json.loads(json.dumps(payload)))
            return FakeResp(payload)
        return ok_urlopen

    reply = {
        "choices": [{"message": {"content": C_CONTENT,
                                 "reasoning_content": C_REASONING},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                  "evil_" + CANARY: 42, "nested": {"detail": C_STR}},
    }
    def argv_for(directory, phase, extra=()):
        return ["c30d_workload.py", "--out-dir", str(directory),
                "--phase", phase, "--model", C_MODEL,
                "--base-url", "http://user:" + C_URL + "@127.0.0.1:9",
                *extra]

    ok = make_ok(reply)
    on_dir = outdir / (C_PATH + "-on")
    rc, so, se = with_urlopen(ok, wl, argv_for(on_dir, "on", ("--api-key-fd", str(key_fd()))))
    check(rc == 0, "workload success rc")
    check(seen_headers and all(h == "Bearer " + C_KEY for h in seen_headers),
          "workload fd secret channel used")
    check_clean_streams(so, se, "workload success")
    check_files_clean(on_dir, "workload on")
    entry = json.loads((on_dir / "req-00-probe.json").read_text())
    check(set(entry) == {"index", "kind", "measured", "max_tokens", "prompt_chars",
                         "artifact_id", "content_chars", "reasoning_chars",
                         "finish_reason", "usage", "wall_s"},
          "workload entry safe fields only")
    check(entry["artifact_id"] == "req-00-probe", "workload artifact identity")
    check(entry["prompt_chars"] == len(wl.plan()[0]["prompt"]),
          "workload prompt count kept")
    check(entry["content_chars"] == len(C_CONTENT), "workload content count kept")
    check(entry["reasoning_chars"] == len(C_REASONING), "workload reasoning count kept")
    check(entry["finish_reason"] == "stop", "workload finish enum kept")
    check(entry["usage"] == {"prompt_tokens": 10, "completion_tokens": 5,
                             "total_tokens": 15}, "workload usage sanitized")
    manifest = json.loads((on_dir / "manifest.json").read_text())
    check(set(manifest) == {"phase", "started_utc", "finished_utc", "elapsed_s", "entries"},
          "workload manifest safe fields only")
    check(all(set(e) == set(entry) for e in manifest["entries"]),
          "workload manifest entries safe fields")

    # Authorized in-memory comparison: the same reply seen off and on must
    # be byte-identical in memory, and the safe persisted fields must match.
    off_payloads = seen_payloads[:]
    off_dir = outdir / (C_PATH + "-off")
    rc, so, se = with_urlopen(ok, wl, argv_for(off_dir, "off", ("--api-key-fd", str(key_fd()))))
    check(rc == 0, "workload off rc")
    check_clean_streams(so, se, "workload off")
    check_files_clean(off_dir, "workload off")
    check(len(seen_payloads) == 12 and seen_payloads[6:] == off_payloads,
          "workload in-memory off/on replies identical")
    a, b = read_entries(on_dir), read_entries(off_dir)
    strip = lambda es: {i: {k: v for k, v in e.items() if k != "wall_s"}
                        for i, e in es.items()}
    check(strip(a) == strip(b), "workload persisted safe fields match off/on")
    result = compare.check_outputs(str(off_dir), str(on_dir))
    check(result.get("compared") == 6 and result.get("problems") == [],
          "compare checks new safe schema")
    check(result.get("comparison_scope") == "safe_counts_enums_usage",
          "compare scope recorded")

    diff_reply = {"choices": [{"message": {"content": "x", "reasoning_content": ""},
                                "finish_reason": "stop"}],
                  "usage": dict(reply["usage"])}
    diff_dir = outdir / (C_PATH + "-diff")
    rc, so, se = with_urlopen(make_ok(diff_reply), wl,
                              argv_for(diff_dir, "off", ("--api-key-fd", str(key_fd()))))
    check(rc == 0, "workload diff rc")
    check(seen_payloads[-6:] != off_payloads, "workload diff replies differ in memory")
    diff_result = compare.check_outputs(str(off_dir), str(diff_dir))
    check(diff_result.get("compared") == 6 and bool(diff_result.get("problems")),
          "compare reports differing safe fields")
    check_no_canary(json.dumps(diff_result.get("problems")), "compare problems")

    # Malformed finish enum (unhashable) maps to None; numeric evidence kept.
    bad_finish = {"choices": [{"message": {"content": C_CONTENT,
                                            "reasoning_content": C_REASONING},
                                "finish_reason": [C_STR]}],
                  "usage": dict(reply["usage"])}
    finish_dir = outdir / (C_PATH + "-badfinish")
    rc, so, se = with_urlopen(make_ok(bad_finish), wl,
                              argv_for(finish_dir, "on", ("--api-key-fd", str(key_fd()))))
    check(rc == 0, "workload bad-finish rc")
    check_clean_streams(so, se, "workload bad finish")
    check_files_clean(finish_dir, "workload badfinish")
    check(all(e["finish_reason"] is None for e in read_entries(finish_dir).values()),
          "workload unhashable finish dropped")

    # Malformed replies: fixed diagnostics, no traceback, no requests wasted.
    malformed_dir = outdir / (C_PATH + "-malformed")
    rc, so, se = with_urlopen(make_ok([C_STR]), wl,
                              argv_for(malformed_dir, "off", ("--api-key-fd", str(key_fd()))))
    check(rc == 2 and "malformed_reply" in se, "workload malformed reply fixed code")
    check_clean_streams(so, se, "workload malformed reply")
    bad_content = {"choices": [{"message": {"content": {"x": C_STR},
                                             "reasoning_content": ""},
                                 "finish_reason": "stop"}], "usage": {}}
    rc, so, se = with_urlopen(make_ok(bad_content), wl,
                              argv_for(malformed_dir, "off", ("--api-key-fd", str(key_fd()))))
    check(rc == 2 and "malformed_reply" in se, "workload malformed content fixed code")
    check_clean_streams(so, se, "workload malformed content")

    # Descriptor channel is required on the qualification path: argv keys,
    # missing keys and bad/empty descriptors are rejected with fixed codes
    # and no transport call is made.
    def fresh_argv(directory, *extra):
        return argv_for(directory, "off", extra)

    before = len(calls)
    rc, so, se = with_urlopen(ok, wl, fresh_argv(outdir / "argvkey", "--api-key", C_KEY))
    check(rc == 2 and "api_key_fd_required" in se, "workload argv key rejected")
    check(len(calls) == before, "workload argv key made no request")
    check_clean_streams(so, se, "workload argv key")
    rc, so, se = with_urlopen(ok, wl, fresh_argv(
        outdir / "bothkey", "--api-key", C_KEY, "--api-key-fd", str(key_fd())))
    check(rc == 2 and "api_key_fd_required" in se, "workload argv+fd key rejected")
    check(len(calls) == before, "workload argv+fd made no request")
    rc, so, se = with_urlopen(ok, wl, fresh_argv(outdir / "nokey"))
    check(rc == 2 and "api_key_fd_required" in se, "workload missing key rejected")
    rc, so, se = with_urlopen(ok, wl, fresh_argv(
        outdir / "badfd", "--api-key-fd", "99999"))
    check(rc == 2 and "api_key_fd_unreadable" in se, "workload bad fd rejected")
    check_clean_streams(so, se, "workload bad fd")
    rc, so, se = with_urlopen(ok, wl, fresh_argv(
        outdir / "textfd", "--api-key-fd", C_STR))
    check(rc == 2 and "api_key_fd_invalid" in se, "workload text fd rejected")
    check_clean_streams(so, se, "workload text fd")
    rc, so, se = with_urlopen(ok, wl, fresh_argv(
        outdir / "emptyfd", "--api-key-fd", str(empty_fd())))
    check(rc == 2 and "api_key_fd_empty" in se, "workload empty fd rejected")
    check(len(calls) == before, "workload credential rejections made no request")

    # Writer failure: the out-dir is an existing file; fixed diagnostic.
    blocker = outdir / (C_PATH + "-writerblocked")
    blocker.write_text("x")
    rc, so, se = with_urlopen(ok, wl, argv_for(blocker, "off", ("--api-key-fd", str(key_fd()))))
    check(rc == 2 and "writer_error" in se, "workload writer failure fixed code")
    check_clean_streams(so, se, "workload writer failure")

    def http_error_urlopen(req, timeout=None):
        raise urllib.error.HTTPError(
            "http://127.0.0.1/never", 503, "unavailable", {},
            io.BytesIO(("body " + C_ERROR).encode()))

    rc, so, se = with_urlopen(http_error_urlopen, wl, argv_for(
        outdir / "httpfail", "off", ("--api-key-fd", str(key_fd()))))
    check(rc == 2, "workload HTTP failure rc")
    check("HTTP 503" in se, "workload HTTP fixed-code output")
    check_clean_streams(so, se, "workload HTTP")

    def transport_urlopen(req, timeout=None):
        raise OSError(C_TRANSPORT)

    rc, so, se = with_urlopen(transport_urlopen, wl, argv_for(
        outdir / "transfail", "off", ("--api-key-fd", str(key_fd()))))
    check(rc == 2 and "transport_error" in se, "workload transport fixed-code output")
    check_clean_streams(so, se, "workload transport")

    rc, so, se = run_workload(wl, argv_for(
        outdir / "unused", "off", ("--dry-run", "--api-key-fd", str(key_fd()))))
    check(rc == 0, "workload dry-run rc")
    check("Session nonce" not in so, "workload dry-run prints no prompt")
    check_clean_streams(so, se, "workload dry-run")
    print("R3B qualification-writer PASS" if not failures
          else "R3B qualification-writer FAIL")


# ----------------------------------------------------------- process evidence
PROCESS_CLASSES = {"engine", "supervised", "iq2_fixture", "brewer", "serve_one_turn"}


def process_evidence(outdir):
    import c30e_e1_supervised_runner as supervised
    import c30e_e1_build_gated as build_gated
    import c30e_e1_resource_runner as resource_runner

    # A copied system binary is SIGKILLed by AMFI on macOS, so build a tiny
    # native sleeper named like the engine; its comm matches directly.
    fake = outdir / "qwen36yes"
    src = outdir / "qwen36yes.c"
    src.write_text("#include <unistd.h>\nint main(void) { pause(); return 0; }\n")
    build = subprocess.run(["clang", "-O1", str(src), "-o", str(fake)],
                           capture_output=True, text=True, timeout=60)
    check(build.returncode == 0, "dummy sleeper compiled")
    # Interpreter-launched conflict: comm is the interpreter, the needle
    # appears only in the privately inspected command line.
    interp = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)", "serve_one_turn_dummy"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # Wrapper-script conflict: comm is again the interpreter; the engine
    # needle appears only in the script path argument.
    wrap = outdir / "qwen36wrap.py"
    wrap.write_text("import time\ntime.sleep(60)\n")
    scripted = subprocess.Popen([sys.executable, str(wrap), C_ARGV],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    direct = subprocess.Popen([str(fake), C_ARGV],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    procs = [direct, interp, scripted]
    try:
        lists = {"supervised": [], "build-gated": [], "resource": []}
        for _ in range(50):
            lists["supervised"] = supervised.stale_processes()
            lists["build-gated"] = build_gated.stale()
            lists["resource"] = resource_runner.stale_processes()
            classes = {r.get("class") for r in lists["supervised"]}
            if classes >= {"engine", "serve_one_turn"} \
                    and any(r.get("class") == "engine" for r in lists["build-gated"]) \
                    and any(r.get("pid") == scripted.pid for r in lists["supervised"]):
                break
            time.sleep(0.1)
        for label, evidence in lists.items():
            check(bool(evidence), f"{label} serializer saw dummy processes")
            check(all(set(r) == {"pid", "ppid", "etime", "class"} for r in evidence),
                  f"{label} serializer safe fields only")
            check(all(r["class"] in PROCESS_CLASSES for r in evidence),
                  f"{label} serializer fixed classes only")
            joined = json.dumps(evidence)
            check_no_canary(joined, f"{label} serializer")
            check("qwen36wrap" not in joined and "serve_one_turn_dummy" not in joined,
                  f"{label} serializer leaked private launch detail")
        sup_classes = {r["class"] for r in lists["supervised"]}
        sup_pids = {r["pid"] for r in lists["supervised"]}
        check({"engine", "serve_one_turn"} <= sup_classes,
              "supervised serializer covers direct and interpreter conflicts")
        check({direct.pid, interp.pid, scripted.pid} <= sup_pids,
              "supervised serializer saw all dummy pids")
        check(any(r.get("class") == "engine" for r in lists["build-gated"]),
              "build-gated serializer covers wrapper conflict")
        check(any(r.get("class") == "engine" for r in lists["resource"]),
              "resource serializer covers wrapper conflict")
    finally:
        for proc in procs:
            proc.terminate()
        for proc in procs:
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
