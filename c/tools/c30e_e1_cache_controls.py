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
     cold_on/warm_on/cold_off; warm-with-prefill and serial violations
     must fail; assertion enumeration has exactly 57 entries.
  4. Spec controls: a generated spec validates; env/order/dependency/
     binary mutations are rejected; `run` without --target-authorized
     refuses before touching any path (no target launch attempted).
"""
import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import c30e_e1_cache_accounting as accounting
import c30e_e1_cache_compare as cache_compare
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
    return {
        "pre_attn": region(20), "pre_moe_whole": region(80, True, wall=4.0),
        "pre_moe_hold": region(40, True), "pre_moe": region(80),
        "pre_dn_rec": region(80), "dec_attn": region(20),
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
                               iq2_present=True)
    check(rep["pass"], "synthetic cold_on reconciles")
    (out / "synthetic-cold-accounting.json").write_text(json.dumps(rep, indent=2))

    warm_regions = {k: v for k, v in cold_regions().items() if not k.startswith("pre_")}
    warm_events = [("restore_begin", 0, 64), ("restore_done", 64, 64),
                   ("post_restore_captured", 64, 64),
                   ("end65_captured", 65, 65), ("end66_captured", 66, 66)]
    rep = accounting.reconcile("warm_on", True, warm_regions, warm_events, iq2_present=True)
    check(rep["pass"], "synthetic warm_on (no prefill) reconciles")
    warm_bad = dict(warm_regions, pre_attn=region(4))
    rep = accounting.reconcile("warm_on", True, warm_bad, warm_events, iq2_present=True)
    check(not rep["pass"], "warm with prefill activity rejected")
    check(any(not c["pass"] for c in rep["checks"]
              if c["id"] == "cache_hit_prefill_absent"), "warm prefill check named")

    rep = accounting.reconcile("cold_off", False, {}, cold_events, iq2_present=True)
    check(rep["pass"], "synthetic cold_off reconciles")
    rep = accounting.reconcile("cold_off", True, cold_regions(), cold_events,
                               iq2_present=True)
    check(not rep["pass"], "cold_off with exec tokens rejected")

    bad_serial = cold_regions()
    bad_serial["pre_moe_whole"] = dict(bad_serial["pre_moe_whole"], capacity_s=2.0)
    rep = accounting.reconcile("cold_on", True, bad_serial, cold_events, iq2_present=True)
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
                        "--spec", str(spec_path), "--campaign", str(root / "campaign")],
                       cwd=REPO, capture_output=True, text=True, timeout=60)
    check(r.returncode == 2, "run refused without authorization")
    check("target-authorized" in r.stderr, "run refusal names the gate")
    check(not (root / "campaign" / "campaign.json").exists(), "refusal created no ledger")
    section("spec-validation")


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
    doc = save({"inputs_sha256": {p: digest(REPO / p) for p in (
        "c/tests/c30e_e1_cache_qual_control.c", "c/tools/c30e_e1_cache_controls.py",
        "c/tools/c30e_e1_cache_runner.py", "c/tools/c30e_e1_cache_compare.py",
        "c/tools/c30e_e1_cache_accounting.py", "c/tools/c30e_e1_qual_capture.py",
        "c/qwen36.c")}})
    if failures:
        print(f"CTRL all FAIL checks={len(failures)}")
        return 1
    print("CTRL all PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
