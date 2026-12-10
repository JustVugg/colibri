#!/usr/bin/env python3
"""Focused model-free controls for the R2/R3a preparation (one execution).

Controls (all synthetic/model-free, under the unchanged fixture gate):
  1. Synthetic-Model C control: actual q36_pcache_store/restore plus the
     new post-restore capture writer; output validated with the extended
     capture validator (route_rows=0) and compared byte-exactly across
     two independent runs. Refusal mode must exit(2) creating nothing.
  2. Comparator negative control: same-length captures with identical
     counts/sizes but one payload byte differing MUST compare unequal
     (safe counts never imply identity); diagnostics carry no canary.
     Identical pair and prefix_routes_absent_ok pair must compare equal.
  3. Accounting synthetics: fabricated exec/event streams reconcile for
     cold_on/warm_on/cold_off; mandatory-region/count violations, warm-with-
     prefill, unverified Metal bypasses and serial violations must fail;
     assertion enumeration has exactly 57 entries.
  4. Spec/readiness controls: a generated spec and ten-spec manifest validate;
     env/order/dependency/binary/hash mutations are rejected; `run` without
     --target-authorized refuses before touching any path.
  5. Pre-launch control: identity/freshness/ownership/storage/staleness
     problems are detected before any launch; a failing arm never calls
     run_monitored (monkeypatched sentinel, no engine, no model).
  6. Target-policy control: the frozen contract is relaxed pressure-aware;
     strict selection, WARN/CRITICAL pressure, failed pre-admission and a
     frozen strict gate are all refused.
  7. Effective-execution controls on synthetic logs: CPU exclusion, Metal
     conservation and cold-prefill D3 are required; warm must not claim
     prefill; missing teardown, device errors and an IQ2 marker alone fail.
  8. Comparison/order controls: the immediate comparison set matches finalize;
     finalize refuses incomplete or hash-unbound ledgers.
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import c30e_e1_cache_accounting as accounting
import c30e_e1_cache_compare as cache_compare
import c30e_e1_cache_execution as cache_execution
import c30e_e1_cache_runner as cache_runner
import c30e_e1_qual_capture as qual
from c30e_e1_memory import run_monitored
from c30e_e1_resource_runner import digest, free_pct, git_head, swap_mib
import c30e_e1_resource_policy as resource_policy

OMP = Path("/opt/homebrew/opt/libomp")
CANARY = b"CTRLCANARY7f3a9"
failures = []


def check(cond, label):
    if not cond:
        failures.append(label)
        print(f"CTRL FAIL {label}", file=sys.stderr)
    return cond


def section(name):
    print(f"CTRL {name} PASS" if not failures else f"CTRL {name} FAIL")


# ------------------------------------------------------------ synthetic C
TINY_SPEC = {"end": 64, "rows": 64, "route_rows": 0, "logit_rows": 1,
             "layers": 3, "topk": 2, "kv_heads": 3, "head_dim": 4,
             "kv_bytes": 2, "rec_cells": 12, "conv_cells": 10, "vocab": 8,
             "experts": 4, "attention_layers": [0, 1], "routed_layers": []}


def synthetic_control(out, env, gate):
    exe = out / "cache-qual-control"
    build_log = (out / "build.log").open("x")
    cmd = ["clang", "-O1", "-Wno-deprecated-declarations",
           "-DC30E_FIRST_DIVERGENCE", "-DC30E_CACHE_QUAL",
           "-Xpreprocessor", "-fopenmp", "-I" + str(OMP / "include"),
           "c/tests/c30e_e1_cache_qual_control.c",
           "-Wl,-dead_strip", "-L" + str(OMP / "lib"), "-lomp",
           "-framework", "Accelerate", "-lc++", "-lm", "-o", str(exe)]
    r = subprocess.run(cmd, cwd=REPO, env=env, stdout=build_log,
                       stderr=subprocess.STDOUT, timeout=300)
    build_log.close()
    check(r.returncode == 0, "synthetic control compiled")
    if r.returncode != 0:
        return
    posts = []
    for run in ("run1", "run2"):
        rundir = out / run
        rundir.mkdir()
        mon = run_monitored([str(exe), str(rundir)], env=env,
                            log=rundir / "fixture.log",
                            observations=rundir / "memory.jsonl",
                            arm=f"cache-qual-control-{run}", timeout=30,
                            swap_growth=gate["swap_growth"],
                            swap_limit=gate.get("swap_limit"),
                            admission_swap=gate["admission_swap"], policy=gate)
        lines = [ln for ln in (rundir / "fixture.log").read_text().splitlines()
                 if ln.startswith("CTRL")]
        check(mon["exit"] == 0 and mon["stop"] is None, f"{run} exit clean")
        check(lines == ["CTRL post-restore-state PASS",
                        "CTRL post-restore-capture PASS", "CTRL all PASS"],
              f"{run} lines")
        posts.append(rundir / "post.bin")
    if all(p.is_file() for p in posts):
        validated = qual.validate(posts[0], TINY_SPEC)
        check(validated["complete"], "post-restore capture validates")
        rep = cache_compare.compare_captures(posts[0], TINY_SPEC, posts[1], TINY_SPEC,
                                             routes="exact", label="ctrl-repeat")
        check(rep["equal"], "post-restore captures repeat-exact")
        check(not rep["mismatches"], "repeat no mismatches")
    # Refusal mode: kv_len==0 must exit(2) with the fixed event, no file.
    rundir = out / "refuse"
    rundir.mkdir()
    mon = run_monitored([str(exe), str(rundir), "refuse"], env=env,
                        log=rundir / "fixture.log",
                        observations=rundir / "memory.jsonl",
                        arm="cache-qual-control-refuse", timeout=30,
                        swap_growth=gate["swap_growth"],
                        swap_limit=gate.get("swap_limit"),
                        admission_swap=gate["admission_swap"], policy=gate)
    text = (rundir / "fixture.log").read_text()
    check(mon["exit"] == 2, "refuse exit 2")
    check("post_restore_capture_refused" in text, "refuse fixed event")
    check(not (rundir / "post.bin").exists(), "refuse created no capture")
    section("synthetic-post-restore-capture")


# ------------------------------------------------------------- comparator
def write_synthetic(path, spec, flip=None):
    """Deterministic payloads per record; flip=(kind,layer,row,offset)."""
    with open(path, "wb") as f:
        for kind, layer, row, size in qual.records(spec):
            f.write(qual.HEADER.pack(qual.MAGIC, kind, spec["end"], layer, row, size))
            payload = bytearray(bytes([(kind * 7 + layer + row) % 251]) * size)
            if kind == qual.K and size >= len(CANARY):
                payload[:len(CANARY)] = CANARY
            if flip and (kind, layer, row) == flip[:3]:
                payload[flip[3]] ^= 0xFF
            f.write(bytes(payload))


def comparator_controls(out):
    base = {"end": 8, "rows": 8, "logit_rows": 1, "layers": 3, "topk": 2,
            "kv_heads": 2, "head_dim": 4, "kv_bytes": 4, "rec_cells": 6,
            "conv_cells": 4, "vocab": 16, "experts": 8,
            "attention_layers": [0], "routed_layers": [1, 2]}
    a, b = out / "syn-a.bin", out / "syn-b.bin"
    write_synthetic(a, base)
    write_synthetic(b, base)
    rep = cache_compare.compare_captures(a, base, b, base, label="identical")
    check(rep["equal"], "identical captures equal")
    # Same length, same counts, ONE payload byte different in a K record.
    c = out / "syn-c.bin"
    write_synthetic(c, base, flip=(qual.K, 0, 0, 3))
    rep = cache_compare.compare_captures(a, base, c, base, label="one-byte-diff")
    check(not rep["equal"], "one-byte difference detected")
    check(any(m["kind"] == "K" and m["issue"] == "payload_differs"
              for m in rep["mismatches"]), "mismatch located by kind/coords")
    summary_text = json.dumps(cache_compare.safe_summary(rep))
    check(CANARY.decode() not in summary_text, "diagnostics carry no canary")
    check("255" not in summary_text and "CTRLCANARY" not in summary_text,
          "diagnostics carry no payload values")
    # Prefix pairing: cold routes present, warm post routes absent.
    post_spec = dict(base, route_rows=0)
    d = out / "syn-d.bin"
    write_synthetic(d, post_spec)
    rep = cache_compare.compare_captures(a, base, d, post_spec,
                                         routes="prefix_absent_ok", label="prefix")
    check(rep["equal"], "prefix absent-routes pairing equal")
    rep = cache_compare.compare_captures(a, base, d, post_spec, routes="exact",
                                         label="prefix-exact-mode")
    check(not rep["equal"], "exact mode rejects missing routes")
    section("comparator-exactness")


# ------------------------------------------------------------- accounting
def region(calls, serial=False, wall=1.0):
    if serial:
        return {"calls": calls, "wall_s": wall, "capacity_s": wall, "body_s": 0.0,
                "worker_min_s": 0.0, "worker_max_s": 0.0, "workers": 0,
                "team_min": 1, "team_max": 1}
    return {"calls": calls, "wall_s": wall, "capacity_s": wall, "body_s": wall * 0.5,
            "worker_min_s": wall * 0.4, "worker_max_s": wall * 0.5, "workers": 1,
            "team_min": 1, "team_max": 1}


def cold_regions():
    """Realistic one-prefill/two-decode counts (CPU path)."""
    return {
        "pre_attn": region(10), "pre_moe_whole": region(40, True, wall=2.0),
        "pre_moe_hold": region(20, True), "pre_moe": region(40),
        "dec_attn": region(20),
        "dec_moe_whole": region(80, True, wall=4.0),
        "dec_moe_hold": region(80, True),
        "dec_moe_gu": region(80), "dec_moe_down": region(80),
        "dec_dn_rec": region(60),
    }


def exec_line(regions):
    toks = ["exec_profile=1"]
    for reg, metrics in sorted(regions.items()):
        for k, v in sorted(metrics.items()):
            toks.append(f"exec_{reg}_{k}={v:g}" if isinstance(v, float) else
                        f"exec_{reg}_{k}={v}")
    return "STAT " + " ".join(toks)


def accounting_controls(out):
    enum = accounting.assertion_enumeration()
    check(len(enum) == 57, "assertion enumeration has 57 entries")
    check(len({e["id"] for e in enum}) == 57, "assertion ids unique")
    cold_events = [("pre_store_captured", 64, 64), ("store_done", 64, 64),
                   ("end65_captured", 65, 65), ("end66_captured", 66, 66)]
    text = exec_line(cold_regions()) + "\n[qwen36 c30e-e1-iq2] synthetic\n" + \
        "".join(f"C30E_CACHE_QUAL {n} {a} {b}\n" for n, a, b in cold_events)
    inst, regions = accounting.parse_exec(text)
    rep = accounting.reconcile("cold_on", inst, regions, accounting.parse_events(text),
                               iq2_present=True, arm="cpu", execution_qualified=True)
    check(rep["pass"], "synthetic cold_on reconciles")
    (out / "synthetic-cold-accounting.json").write_text(json.dumps(rep, indent=2))

    warm_regions = {k: v for k, v in cold_regions().items() if not k.startswith("pre_")}
    warm_events = [("restore_begin", 0, 64), ("restore_done", 64, 64),
                   ("post_restore_captured", 64, 64),
                   ("end65_captured", 65, 65), ("end66_captured", 66, 66)]
    rep = accounting.reconcile("warm_on", True, warm_regions, warm_events, iq2_present=True,
                               arm="cpu", execution_qualified=True)
    check(rep["pass"], "synthetic warm_on (no prefill) reconciles")
    warm_bad = dict(warm_regions, pre_attn=region(4))
    rep = accounting.reconcile("warm_on", True, warm_bad, warm_events, iq2_present=True,
                               arm="cpu", execution_qualified=True)
    check(not rep["pass"], "warm with prefill activity rejected")
    check(any(not c["pass"] for c in rep["checks"]
              if c["id"] == "cache_hit_prefill_absent"), "warm prefill check named")

    missing = dict(cold_regions()); missing.pop("dec_attn")
    rep = accounting.reconcile("cold_on", True, missing, cold_events, iq2_present=True,
                               arm="cpu", execution_qualified=True)
    check(not rep["pass"], "missing required region fails")
    check("missing:dec_attn" in rep.get("coverage_problems", []), "missing region named")
    bad_count = dict(cold_regions()); bad_count["dec_attn"] = region(19)
    rep = accounting.reconcile("cold_on", True, bad_count, cold_events, iq2_present=True,
                               arm="cpu", execution_qualified=True)
    check(not rep["pass"], "unexpected region count fails")
    check("unexpected_count:dec_attn" in rep.get("count_problems", []), "count named")

    # Metal legitimate bypasses: inner/gu/down may be absent only with positive
    # effective-execution evidence.
    metal_regions = {k: v for k, v in cold_regions().items()
                     if k not in ("pre_moe", "dec_moe_gu", "dec_moe_down")}
    rep = accounting.reconcile("cold_on", True, metal_regions, cold_events,
                               iq2_present=True, arm="metal", execution_qualified=True)
    check(rep["pass"], "verified Metal bypass reconciles")
    rep = accounting.reconcile("cold_on", True, metal_regions, cold_events,
                               iq2_present=True, arm="metal", execution_qualified=False)
    check(not rep["pass"], "unverified Metal bypass fails")
    check("unverified_metal_bypass:pre_moe" in rep.get("coverage_problems", []),
          "unverified bypass named")

    rep = accounting.reconcile("cold_off", False, {}, cold_events, iq2_present=True)
    check(rep["pass"], "synthetic cold_off reconciles")
    rep = accounting.reconcile("cold_off", True, cold_regions(), cold_events,
                               iq2_present=True)
    check(not rep["pass"], "cold_off with exec tokens rejected")

    bad_serial = cold_regions()
    bad_serial["pre_moe_whole"] = dict(bad_serial["pre_moe_whole"], capacity_s=3.0)
    rep = accounting.reconcile("cold_on", True, bad_serial, cold_events, iq2_present=True,
                               arm="cpu", execution_qualified=True)
    check(not rep["pass"], "serial capacity!=wall rejected (old rule)")
    section("accounting-synthetics")


# ------------------------------------------------------------------- specs
def spec_controls(out):
    root = out / "specroot"
    (root / "campaign").mkdir(parents=True)
    (root / "cache").mkdir()
    fake_bin = out / "fake-diag"
    fake_bin.write_bytes(b"synthetic-diag-binary")
    fake_snap = out / "fakesnap"
    fake_snap.mkdir()
    (fake_snap / "config.json").write_text("{}")
    prefix = out / "prefix66.json"
    prefix.write_text(json.dumps({"prompt_ids": list(range(64)),
                                  "full_ids": list(range(66))}))
    spec = cache_runner.build_spec(evidence_root=root, arm="cpu", idx=4,
                                   binary=fake_bin, snapshot=fake_snap,
                                   prefix_path=prefix)
    core, errors = cache_runner.validate_spec(spec)
    check(not errors and core is not None, "generated warm spec validates")
    mut = json.loads(json.dumps(spec))
    mut["env"]["EXTRA_KEY"] = "1"
    _, errors = cache_runner.validate_spec(mut)
    check(errors == ["environment mismatch"], "env mutation rejected")
    mut = json.loads(json.dumps(spec))
    mut["binary_sha256"] = "0" * 64
    _, errors = cache_runner.validate_spec(mut)
    check("binary identity mismatch" in errors, "binary mutation rejected")
    mut = json.loads(json.dumps(spec))
    mut["requires_all"] = []
    _, errors = cache_runner.validate_spec(mut)
    check("dependency mismatch" in errors, "dependency mutation rejected")
    mut = json.loads(json.dumps(spec))
    mut["order"] = 99
    _, errors = cache_runner.validate_spec(mut)
    check("arm/kind/order mismatch" in errors, "order mutation rejected")
    check(len(cache_runner.expected_sequence()) == 10, "exactly ten arms")
    kinds = [(s["arm"], s["kind"]) for s in cache_runner.expected_sequence()]
    check(kinds.count(("cpu", "warm_on")) == 2 and kinds.count(("metal", "cold_off")) == 1,
          "eight cache arms + two OFF controls")
    # run without authorization refuses before any spec/path handling.
    spec_path = out / "warm-spec.json"
    spec_path.write_text(json.dumps(spec))
    r = subprocess.run([sys.executable, "c/tools/c30e_e1_cache_runner.py", "run",
                        "--spec", str(spec_path), "--campaign", str(root / "campaign"),
                        "--readiness", str(out / "absent-readiness.json")],
                       cwd=REPO, capture_output=True, text=True, timeout=60)
    check(r.returncode == 2, "run refused without authorization")
    check("target-authorized" in r.stderr, "run refusal names the gate")
    check(not (root / "campaign" / "campaign.json").exists(), "refusal created no ledger")
    section("spec-validation")


# ------------------------------------------------------------- pre-launch
def fake_binding(out, name="prelaunch"):
    root = out / name
    (root / "campaign").mkdir(parents=True)
    (root / "cache").mkdir()
    (root / "arms").mkdir()
    binary = root / "diag-binary"
    binary.write_bytes(b"model-free diagnostic binding")
    snapshot = root / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}")
    prefix = root / "prefix66.json"
    prefix.write_text(json.dumps({"prompt_ids": list(range(64)),
                                  "full_ids": list(range(66))}))
    spec = cache_runner.build_spec(evidence_root=root, arm="cpu", idx=1,
                                   binary=binary, snapshot=snapshot, prefix_path=prefix)
    (root / "cache" / "r2r3a-cpu-cold-on-1").mkdir()
    readiness = {
        "evidence_root": str(root),
        "binaries": {"cpu": {"path": str(binary), "sha256": cache_runner.sha256(binary)}},
        "snapshot_sha256": spec["snapshot_sha256"],
        "prefix66_sha256": spec["prefix"]["sha256"],
        "capture_expected_bytes": {k: 1 for k in ("pre", "post", "end65", "end66")},
    }
    return root, spec, readiness


def prelaunch_controls(out):
    root, spec, readiness = fake_binding(out)
    core, errors = cache_runner.validate_spec(spec)
    check(not errors, "prelaunch base spec valid")
    outdir = root / "arms" / spec["run_id"]
    (outdir / "captures").mkdir(parents=True)
    check(cache_runner.prelaunch_problems(spec, core, outdir, readiness) == [],
          "prelaunch base clean")
    Path(spec["captures"]["pre"]).parent.mkdir(parents=True, exist_ok=True)
    Path(spec["captures"]["pre"]).write_bytes(b"x")
    check("capture path not fresh:pre" in cache_runner.prelaunch_problems(
        spec, core, outdir, readiness), "prelaunch rejects stale capture")
    Path(spec["captures"]["pre"]).unlink()
    (root / "cache" / "r2r3a-cpu-cold-on-1" / "junk").write_bytes(b"x")
    check("cold cache dir not fresh/owned" in cache_runner.prelaunch_problems(
        spec, core, outdir, readiness), "prelaunch rejects unowned cache")
    (root / "cache" / "r2r3a-cpu-cold-on-1" / "junk").unlink()
    mut = dict(spec, binary_sha256="0" * 64)
    check("binary identity not bound" in cache_runner.prelaunch_problems(
        mut, core, outdir, readiness), "prelaunch rejects unbound binary")
    real_disk = cache_runner.shutil.disk_usage

    class Small:
        free = 0
    cache_runner.shutil.disk_usage = lambda _path: Small()
    try:
        check("aggregate storage unavailable" in cache_runner.prelaunch_problems(
            spec, core, outdir, readiness), "prelaunch rejects storage shortfall")
    finally:
        cache_runner.shutil.disk_usage = real_disk
    real_stale = cache_runner.stale_processes
    cache_runner.stale_processes = lambda: [{"pid": 1, "class": "engine"}]
    try:
        check("stale process before launch" in cache_runner.prelaunch_problems(
            spec, core, outdir, readiness), "prelaunch rejects stale process")
    finally:
        cache_runner.stale_processes = real_stale

    # Warm cache ownership is bound to the cold-on-1 manifest object hash.
    warm = cache_runner.build_spec(evidence_root=root, arm="cpu", idx=3,
                                   binary=Path(spec["binary"]),
                                   snapshot=Path(spec["snapshot"]),
                                   prefix_path=Path(spec["prefix"]["path"]))
    wcore, werrors = cache_runner.validate_spec(warm)
    check(not werrors, "prelaunch warm spec valid")
    (root / "arms" / warm["run_id"] / "captures").mkdir(parents=True)
    source = warm["cache"]["source_run_id"]
    obj = Path(warm["cache"]["dir"]) / "cache-object"
    obj.write_bytes(b"cached")
    manifest = root / "arms" / source / "manifest.json"
    manifest.write_text(json.dumps({"run_id": source, "status": "valid",
                                   "cache_after": [{"name": obj.name,
                                                    "sha256": cache_runner.sha256(obj), "bytes": 6}]}))
    check(cache_runner.prelaunch_problems(warm, wcore, root / "arms" / warm["run_id"],
                                          readiness) == [], "warm cache bound clean")
    obj.write_bytes(b"changed")
    check("warm cache object not bound to source" in cache_runner.prelaunch_problems(
        warm, wcore, root / "arms" / warm["run_id"], readiness),
        "warm cache mutation rejected")

    # A failing prelaunch never calls run_monitored (no engine may be spawned).
    launched = []

    def sentinel(*a, **k):
        launched.append(True)
        raise AssertionError("engine would have been launched")
    real_mon = cache_runner.run_monitored
    cache_runner.run_monitored = sentinel
    no_launch_root, no_launch_spec, no_launch_ready = fake_binding(out, "nolaunch")
    no_launch_core, _ = cache_runner.validate_spec(no_launch_spec)
    (no_launch_root / "arms" / no_launch_spec["run_id"] / "captures").mkdir(parents=True)
    bad_path = out / "bad-spec.json"
    bad_path.write_text(json.dumps(no_launch_spec))
    bad_spec = dict(no_launch_spec, spec_path=str(bad_path),
                    captures={k: (v + ".stale" if k == "pre" else v)
                              for k, v in no_launch_spec["captures"].items()})
    Path(bad_spec["captures"]["pre"]).write_bytes(b"x")
    ledger = {"arms": [], "aborted": False}
    ledger_path = no_launch_root / "campaign" / "ledger.json"
    gate = {"name": "relaxed-darwin-experimental-20261209", "timeout": 120,
            "admission_swap": 4320, "swap_growth": 300}
    try:
        rc = cache_runner.run_arm(bad_spec, no_launch_core,
                                  no_launch_root / "arms" / "no-launch",
                                  no_launch_root / "campaign", ledger_path, gate, ledger,
                                  no_launch_ready)
        check(rc == 1 and not launched, "failing arm spawned no process")
        check(ledger["aborted"] is True and ledger["arms"][0]["status"] == "invalid",
              "failing arm aborted campaign")
        verdict = json.loads((no_launch_root / "arms" / "no-launch" / "verdict.json").read_text())
        check(verdict["engine_started"] is False, "prelaunch verdict records no launch")
    finally:
        cache_runner.run_monitored = real_mon
    section("prelaunch-gate")


# ------------------------------------------------------------ target policy
class Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


@contextmanager
def fake_observation(state="normal", available=True):
    yield Obj(state=state, available=available)


def policy_controls(out):
    source_hash = cache_runner.sha256(HERE_FILE("c30e_e1_resource_policy.py"))
    real_obs = cache_runner.resource_policy.pressure_observation
    real_stable = cache_runner.resource_policy.stable_pre_admission
    real_host = cache_runner.host
    real_select = cache_runner.resource_policy.select
    cache_runner.resource_policy.select = lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("strict selector must not be used"))
    cache_runner.host = lambda: {"free": 80, "swap": 0}
    cache_runner.resource_policy.stable_pre_admission = lambda *a, **k: {
        "ok": True, "samples": [{"free": 80, "swap": 0}], "pressure_states": ["normal"]}
    try:
        for state, available in (("warn", True), ("critical", True), ("normal", False)):
            cache_runner.resource_policy.pressure_observation = \
                lambda s=state, a=available: fake_observation(s, a)
            gate, decision = cache_runner.freeze_target_policy({}, lambda: None)
            check(gate is None, f"policy refuses state={state} available={available}")
        cache_runner.resource_policy.pressure_observation = lambda: fake_observation()
        ledger = {}
        gate, decision = cache_runner.freeze_target_policy(ledger, lambda: None)
        check(gate is not None and gate["name"] == resource_policy.RELAXED_DARWIN["name"]
              and gate["require_pressure_normal"] is True
              and gate["contract"] == cache_runner.TARGET_POLICY_CONTRACT
              and gate["swap_limit"] > 0, "frozen relaxed pressure-aware contract")
        check(ledger["resource_policy"]["policy_source_sha256"] == source_hash,
              "policy source bound")
        gate2, _ = cache_runner.freeze_target_policy(ledger, lambda: None)
        check(gate2 == gate, "frozen policy reused unchanged")
        bad = json.loads(json.dumps(ledger))
        bad["resource_policy"]["gate"]["require_pressure_normal"] = False
        check(cache_runner.freeze_target_policy(bad, lambda: None)[0] is None,
              "frozen strict-style gate refused")
        bad = json.loads(json.dumps(ledger))
        bad["resource_policy"]["observation_contract"] = "other"
        check(cache_runner.freeze_target_policy(bad, lambda: None)[0] is None,
              "foreign observation contract refused")
        cache_runner.resource_policy.stable_pre_admission = lambda *a, **k: {"ok": False}
        check(cache_runner.freeze_target_policy({}, lambda: None)[0] is None,
              "failed pre-admission refused")
    finally:
        cache_runner.resource_policy.pressure_observation = real_obs
        cache_runner.resource_policy.stable_pre_admission = real_stable
        cache_runner.host = real_host
        cache_runner.resource_policy.select = real_select
    section("target-policy-freeze")


def HERE_FILE(rel):
    return REPO / "c" / "tools" / rel


# ------------------------------------------------------ effective execution
class Log:
    def __init__(self, text):
        self.data = text.encode()

    def read_bytes(self):
        return self.data


def monitor_for(phases, pid=4242):
    return {"exit": 0, "stop": None, "engine_phases": list(phases),
            "cleanup": {"launched": True, "pid": pid, "signals": [],
                        "signal_errors": [], "children_before_cleanup": [],
                        "live_children_after_signals": []}}


def d3_line(units=100):
    inner = max(1, units // 4)
    rows = 2
    return ("[qwen36 c30e-e1-d3] phase=prefill layer=0 expert=0 rows=2 matrices=2 "
            f"inner={inner} commands=1 dispatches=2 submitted_units={units} "
            f"completed_units={units} published_units={units} consumed_units={units} "
            "cpu_fallback_units=0")


def iq2_line(phases, cpu=0, metal=True):
    out = f"[qwen36 c30e-e1-iq2] operations=100 invalid=0"
    if metal:
        out += (" registration_state=1 registration_intervals=2 "
                "registration_bytes=1024 registration_failed=0")
    for phase, g in phases.items():
        out += f" {phase}=GPU:{g}/CPU:{cpu}/DISCARDED_GPU:0"
    return out + " units=output_row_dot_products"


def v2_line(phases, consumed):
    counts_all = ("SUBMITTED:{s}/COMPLETED:{s}/PUBLISHED:{s}/CONSUMED:{c}/"
                  "DISCARDED_PUBLISHED:0/COMPLETED_UNPUBLISHED:0/ERROR:0/UNKNOWN:0/"
                  "SUBMISSION_UNKNOWN:0/PUBLICATION_UNKNOWN:0/PUBLISHED_SLICE_UNKNOWN:0/"
                  "CPU_DONE:0/CPU_RECOMPUTED:0/CPU_DIRECT:0/COMMANDS:1/INJECTED:0")
    out = ("[qwen36 c30e-e1-iq2-v2] operations=100 invalid=0 pending=0 "
           "pending_published=0 pending_consumer_unknown=0 "
           "coverage=bound_qwen_iq2_operations units=output_row_dot_products")
    for phase, n in phases.items():
        c = consumed if phase == "prefill" else n
        out += " " + phase + "=" + counts_all.format(s=n, c=c)
    return out


def verbose_line(metal=True, matrices=150, confirmed=150):
    if not metal:
        return "[qwen36 iq2] requested=0 backend=unavailable in this build"
    return ("[qwen36 iq2] requested=1 backend_initialized=1 registration_state=1 "
            f"eligible_matrices={matrices} eligible_cpu_fallback_completed_matrices=0 "
            f"confirmed_dispatched_completed_host_matrices={confirmed} pending_cpu=0 "
            "discarded_completed_gpu_row_dots=0")


def execution_log(kind, arm, *, warm_prefill=False, drop_teardown=False,
                  device_error=False, bad_consumed=False, omit_d3=False,
                  marker_only=False, cpu_with_v2=False):
    metal = arm == "metal"
    phases = ["loading"] + (["registration", "registered"] if metal else [])
    cold = kind != "warm_on" or warm_prefill
    if cold:
        phases += ["prefill", "prefill_complete"]
    phases += ["decode"]
    if not drop_teardown:
        phases += ["teardown"]
    lines = []
    if marker_only:
        return "\n".join([iq2_line({"decode": 50 if metal else 0},
                                   cpu=0 if metal else 100, metal=metal)] + lines) + "\n"
    for i, name in enumerate(phases, 1):
        lines.append(f"C30E_MEM {i*1000} 4242 {name} -")
    if cold and metal and not omit_d3:
        prefill_marker = "C30E_MEM 4000 4242 prefill -" if metal else \
            "C30E_MEM 2000 4242 prefill -"
        lines.insert(lines.index(prefill_marker) + 1, d3_line())
    # The KV capacity record is emitted during load, before the prefill phase.
    lines.insert(1, "[qwen36] KV cache: float16, 1.00 GiB at 66 positions")
    if device_error:
        lines.append("[metal] command buffer failed: synthetic device error")
    if cold:
        lines += ["C30E_CACHE_QUAL pre_store_captured 64 64",
                  "C30E_CACHE_QUAL store_done 64 64"]
    else:
        lines += ["C30E_CACHE_QUAL restore_done 64 64",
                  "C30E_CACHE_QUAL post_restore_captured 64 64"]
    lines += ["C30E_CACHE_QUAL end65_captured 65 65",
              "C30E_CACHE_QUAL end66_captured 66 66"]
    phases_gpu = ({"prefill": 100 if metal else 0, "decode": 50 if metal else 0}
                  if cold else {"decode": 50 if metal else 0})
    reports = [verbose_line(metal=metal),
               iq2_line(phases_gpu, cpu=0 if metal else 100, metal=metal)]
    if metal or cpu_with_v2:
        reports.append(v2_line({"prefill": 100, "decode": 50} if cold else {"decode": 50},
                               99 if bad_consumed else 100))
    # The report runs before teardown; the expert fallback line is atexit
    # output and therefore comes after it.
    teardown = "C30E_MEM " + str(len(phases) * 1000) + " 4242 teardown -"
    if teardown in lines:
        at = lines.index(teardown)
        lines[at:at] = reports
        if metal:
            lines.append("[qwen36] IQ2 expert path: attempts=150 gpu=150")
    else:
        lines.extend(reports)
        if metal:
            lines.append("[qwen36] IQ2 expert path: attempts=150 gpu=150")
    return "\n".join(lines) + "\n"


def exec_control(kind, arm, text, phases, expect_qualified, label):
    mon = monitor_for(phases)
    rep = cache_execution.evidence(Log(text), mon, arm=arm, kind=kind,
                                   binary_sha256="b" * 64,
                                   captures={"pre": "a" * 64}, positions=66)
    check(rep["qualified"] is expect_qualified, label)
    return rep


def execution_controls(out):
    metal_expected = ["loading", "registration", "registered", "prefill",
                      "prefill_complete", "decode", "teardown"]
    cpu_expected = ["loading", "prefill", "prefill_complete", "decode", "teardown"]
    warm_expected = ["loading", "registration", "registered", "decode", "teardown"]
    exec_control("cold_on", "metal", execution_log("cold_on", "metal"),
                 metal_expected, True, "cold Metal effective execution qualifies")
    exec_control("cold_on", "cpu", execution_log("cold_on", "cpu"),
                 cpu_expected, True, "cold CPU exclusion qualifies")
    rep = exec_control("warm_on", "metal", execution_log("warm_on", "metal"),
                       warm_expected, True, "warm Metal hit qualifies")
    check("warm_claims_prefill_execution" not in rep["problems"], "warm no false prefill claim")

    rep = exec_control("warm_on", "metal",
                       execution_log("warm_on", "metal", warm_prefill=True),
                       warm_expected, False, "warm prefill claim rejected")
    check("warm_claims_prefill_execution" in rep["problems"], "warm claim named")
    exec_control("cold_on", "metal", execution_log("cold_on", "metal", drop_teardown=True),
                 metal_expected, False, "missing teardown rejected")
    exec_control("cold_on", "metal", execution_log("cold_on", "metal", device_error=True),
                 metal_expected, False, "device error rejected")
    exec_control("cold_on", "metal", execution_log("cold_on", "metal", bad_consumed=True),
                 metal_expected, False, "consumption conservation rejected")
    exec_control("cold_on", "metal", execution_log("cold_on", "metal", omit_d3=True),
                 metal_expected, False, "cold Metal D3 required")
    exec_control("cold_on", "cpu", execution_log("cold_on", "cpu", cpu_with_v2=True),
                 cpu_expected, False, "CPU with Metal accounting rejected")
    exec_control("cold_on", "metal", execution_log("cold_on", "metal", marker_only=True),
                 metal_expected, False, "report marker alone rejected")
    section("effective-execution")


# ------------------------------------------------- readiness and comparison
def readiness_controls(out):
    root, spec, _ = fake_binding(out, "readiness")
    entries = []
    for i, entry in enumerate(cache_runner.expected_sequence()):
        rid = entry["run_id"]
        arm = entry["arm"]
        built = cache_runner.build_spec(
            evidence_root=root, arm=arm, idx=i % 5,
            binary=Path(spec["binary"]), snapshot=Path(spec["snapshot"]),
            prefix_path=Path(spec["prefix"]["path"]))
        path = root / "specs" / f"{rid}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(built, indent=2, sort_keys=True))
        entries.append({"run_id": rid, "arm": entry["arm"], "kind": entry["kind"],
                        "order": entry["order"], "spec": str(path),
                        "spec_sha256": cache_runner.sha256(path),
                        "env_sha256": hashlib.sha256(json.dumps(
                            built["env"], sort_keys=True).encode()).hexdigest()})
    doc = {"evidence_root": str(root), "campaign_id": "r2r3a-20261210",
           "readiness_contract": cache_runner.READINESS_CONTRACT,
           "target_policy_contract": cache_runner.TARGET_POLICY_CONTRACT,
           "comparison_labels": [p[0] for p in cache_runner.comparison_pairs()],
           "arms": entries, "order": cache_runner.expected_sequence(),
           "prefix66_sha256": cache_runner.sha256(root / "prefix66.json"),
           "snapshot": str(spec["snapshot"]),
           "snapshot_sha256": spec["snapshot_sha256"],
           "binaries": {a: {"path": str(spec["binary"]), "sha256": cache_runner.sha256(spec["binary"])}
                        for a in ("cpu", "metal")},
           "capture_expected_bytes": {k: 1 for k in ("pre", "post", "end65", "end66")}}
    path = out / "readiness.json"
    path.write_text(json.dumps(doc, indent=2, sort_keys=True))
    _, problems = cache_runner.load_readiness(path)
    check(not problems, "ten-spec readiness manifest validates")
    mut = json.loads(json.dumps(doc))
    mut["arms"][3]["spec_sha256"] = "0" * 64
    check(cache_runner.load_readiness(path, fresh=False)[1] == [] and
          _mutated_readiness(out, mut, "hash"), "readiness spec hash mutation rejected")
    mut = json.loads(json.dumps(doc))
    mut["order"] = list(reversed(mut["order"]))
    check(_mutated_readiness(out, mut, "order"), "readiness order mutation rejected")
    mut = json.loads(json.dumps(doc))
    mut["comparison_labels"] = []
    check(_mutated_readiness(out, mut, "labels"), "readiness comparison set rejected")
    # finalize refuses an incomplete / hash-unbound ledger.
    ledger = {"aborted": False, "arms": [], "comparisons": {},
              "resource_policy": {"observation_contract": cache_runner.TARGET_POLICY_CONTRACT}}
    check(cache_runner.finalize_problems(root, ledger, doc) != [],
          "finalize refuses missing ten arms")
    ledger["arms"] = [{"run_id": s["run_id"], "status": "valid", "verdict_sha256": "0" * 64}
                      for s in cache_runner.expected_sequence()]
    problems = cache_runner.finalize_problems(root, ledger, doc)
    check(any(p.startswith("arm not valid") for p in problems),
          "finalize refuses hash-unbound arms")
    check(any(p.startswith("comparison missing") for p in problems),
          "finalize refuses missing immediate comparisons")
    section("readiness-finalize")


def _mutated_readiness(out, doc, name):
    path = out / f"readiness-{name}.json"
    path.write_text(json.dumps(doc, indent=2, sort_keys=True))
    return bool(cache_runner.load_readiness(path, fresh=False)[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(REPO):
        ap.error("--out must be outside the checkout")
    out.mkdir(parents=True, exist_ok=False)
    env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin",
           "HOME": "/nonexistent", "OMP_NUM_THREADS": "1",
           "Q36_E1_ACCOUNTING": "0"}
    free, swap = free_pct(), swap_mib()
    with resource_policy.pressure_observation() as observation:
        gate, selection = resource_policy.select(
            "fixture", lambda: {"free": free_pct(), "swap": swap_mib()}, observation)
        pressure_state = observation.state
    result_path = out / "result.json"

    def save(extra=None):
        doc = {"fixture": "R2/R3a preparation controls (model-free)",
               "base_git_head": git_head(),
               "admission": {"free_pct": free, "swap_mib": swap, "policy": selection,
                             "pressure_state": pressure_state,
                             "gate": gate["name"] if gate else None},
               "valid": not failures and gate is not None,
               "failures": failures}
        if extra:
            doc.update(extra)
        result_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
        return doc

    if gate is None:
        save()
        print("CTRL all FAIL admission", file=sys.stderr)
        return 1
    synthetic_control(out, env, gate)
    comparator_controls(out)
    accounting_controls(out)
    spec_controls(out)
    prelaunch_controls(out)
    policy_controls(out)
    execution_controls(out)
    readiness_controls(out)
    doc = save({"inputs_sha256": {p: digest(REPO / p) for p in (
        "c/tests/c30e_e1_cache_qual_control.c", "c/tools/c30e_e1_cache_controls.py",
        "c/tools/c30e_e1_cache_runner.py", "c/tools/c30e_e1_cache_compare.py",
        "c/tools/c30e_e1_cache_accounting.py", "c/tools/c30e_e1_cache_execution.py",
        "c/tools/c30e_e1_qual_capture.py", "c/qwen36.c")}})
    if failures:
        print(f"CTRL all FAIL checks={len(failures)}")
        return 1
    print("CTRL all PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
