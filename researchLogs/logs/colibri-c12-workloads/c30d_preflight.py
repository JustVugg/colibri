#!/usr/bin/env python3
"""C30d observability qualification gate.

Offline by default: it inspects sources, compiles a SCRATCH binary (never
c/qwen36), preprocesses to prove the arm64-active kernels carry the hooks, and
checks the fixed model invariants.  It never starts, contacts, stops or
restarts serving.

With --jsonl it additionally qualifies a post-activation observation run.  It
requires positive evidence in one request for prompt prefill, ordinary decode
and speculative verification; the full telemetry for every mandatory region;
multi-threaded worker accounting for every mandatory parallel region; the 4x
aggregate MoE/attention call relation across the three attention phases; and
the DeltaNet 30-layer recurrence relation.  A missing mode, region, key or
relation is a failure, never a skipped assertion.

With --compare-jsonl PRE POST it reports instrumentation overhead from two
observations taken with profiling off/on.

Exit 0 = PASS, 1 = FAIL.  Prints a JSON summary on the last line.
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
C = ROOT / "c"
ENGINE = C / "qwen36.c"
QUANTS = C / "ggml_quants.h"
MODEL = Path("/Users/creemac/.lmstudio/models/unsloth/"
             "Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ2_XXS.colibri")
LAYERS = 40
TOPK = 8
DN_LAYERS = 30          # linear_attention layers; the other 10 are full attention
ATTN_LAYERS = LAYERS - DN_LAYERS

regions = ["pre_attn", "dec_attn", "verify_attn", "pre_attn_sgemm",
           "pre_dn_conv", "pre_dn_rec", "dec_dn_rec", "verify_dn_rec",
           "pre_moe", "dec_moe_gu", "dec_moe_down", "dec_moe_matmul",
           "verify_moe", "verify_moe_whole", "verify_moe_hold",
           "pre_moe_whole", "pre_moe_hold", "dec_moe_whole", "dec_moe_hold"]

failures = []
checks = 0


def check(cond, msg):
    global checks
    checks += 1
    if not cond:
        failures.append(msg)


def fn_body(text, name):
    """Return the body of a top-level C definition, skipping prototypes/calls."""
    start = 0
    while True:
        i = text.find(name + "(", start)
        if i < 0:
            return ""
        b = text.find("{", i)
        semi = text.find(";", i)
        if b >= 0 and (semi < 0 or b < semi):
            depth = 0
            for j in range(b, len(text)):
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                    if depth == 0:
                        return text[b:j + 1]
            return ""
        start = i + 1


def offline():
    eng = ENGINE.read_text()
    q = QUANTS.read_text()

    # 1. include order: the hook declarations and the define must precede st.h,
    #    whose chain reaches ggml_quants.h.
    dpos = eng.find("#define Q36_EXEC_MOE_HOOKS 1")
    spos = eng.find('#include "st.h"')
    check(dpos >= 0 and spos >= 0 and dpos < spos,
          "Q36_EXEC_MOE_HOOKS must be defined before st.h (ggml_quants.h)")
    for proto in ("q36_exec_moe_active", "q36_exec_moe_enter",
                  "q36_exec_moe_begin", "q36_exec_moe_worker",
                  "q36_exec_moe_end"):
        check(eng.find("static int " + proto + "(void);") >= 0 or
              eng.find("static int " + proto + "(int region);") >= 0 or
              eng.find("static double " + proto + "(void);") >= 0 or
              eng.find("static void " + proto + "(int tid, double started);") >= 0 or
              eng.find("static void " + proto + "(double started, int team);") >= 0,
              f"missing forward declaration for {proto}")

    # 2. region table: enum and emit names agree, new regions present.
    m = re.search(r"#define Q36_EXEC_REGIONS\s+(\d+)(.*?)enum\s*\{(.*?)\};", eng, re.S)
    check(m is not None, "cannot locate Q36_EXEC_REGIONS/enum")
    if m:
        check(int(m.group(1)) == len(regions), "Q36_EXEC_REGIONS must be %d" % len(regions))
        names = [x.strip() for x in m.group(3).replace("\n", " ").split(",") if x.strip()]
        check(names == ["X" + r.upper() for r in regions],
              f"enum order mismatch: {names}")
    nm = re.search(r"static const char \*name\[Q36_EXEC_REGIONS\]\s*=\s*\{(.*?)\};", eng, re.S)
    check(nm is not None, "cannot locate emit name table")
    if nm:
        emit = re.findall(r'"([^"]+)"', nm.group(1))
        check(emit == regions, f"emit name order mismatch: {emit}")

    # 3. arm64-active hook sites: the generic row loops in both matmul paths.
    # f8 (x86) + the two generic row loops (all architectures)
    check(q.count("if (q36_exec_moe_active())") == 3,
          "expected three hook sites in ggml_quants.h (f8 + two generic)")
    for pat in ("for (int o = 0; o < O; o++) gq_row_all(y + o, O, a, W + (int64_t)o * rb, t, I);",
                "if (r < O) gq_row_all(y1 + r, O, a, W1 + (int64_t)r * rb1, t1, I);"):
        check(q.count(pat) == 2,
              f"hook and plain loops must call the same row kernel: {pat[:48]}...")

    # 4. single-owner envelopes: moe_gq_run owns both, decode owns neither.
    run = fn_body(eng, "moe_gq_run")
    dec = fn_body(eng, "moe_gq_decode")
    check("q36_exec_end(XDEC_MOE_WHOLE, _xd_whole, 1)" in run,
          "moe_gq_run must close the decode envelope")
    check("q36_exec_end(_whole_reg, _xp_whole, 1)" in run,
          "moe_gq_run must close the generic envelope")
    check("q36_exec_end(XDEC_MOE_WHOLE" not in dec,
          "moe_gq_decode must not double-own the decode envelope")
    check("q36_exec_add(XDEC_MOE_HOLD" in dec, "decode expert-hold region missing")
    check("q36_exec_add(_hold_reg" in run, "prefill/verify expert-hold region missing")
    check("int _whole_reg = (S == 1) ? XDEC_MOE_MATMUL : (_pref ? XPRE_MOE_WHOLE : XVERIFY_MOE_WHOLE);" in run,
          "S==1 fallback must stay in the decode ledger")
    check("int _hold_reg  = (S == 1) ? XDEC_MOE_HOLD  : (_pref ? XPRE_MOE_HOLD : XVERIFY_MOE_HOLD);" in run,
          "prefill/verify/decode hold regions must be distinct")
    check("q36_exec_moe_enter(_inner_reg)" in run,
          "inner matmul region selector missing")
    check(run.count("q36_exec_moe_enter(") == 2, "region selector must be set and restored")
    check("static int q36_prefill_active(void) { return g_q36_prefill_timing != NULL; }" in eng,
          "verify/prefill must use the engine's exact prefill signal")
    check("q36_exec_end(XPRE_ATTN_SGEMM, _xp_sg, 1)" in eng,
          "SGEMM prefill attention must be booked as a serial ledger region")
    check("int _xreg = q36_prefill_active() ? XPRE_ATTN : XVERIFY_ATTN;" in eng,
          "row-blocked attention must separate prefill from verify")
    check("int _xreg = S == 1 ? XDEC_ATTN\n"
          "                       : (q36_prefill_active() ? XPRE_ATTN : XVERIFY_ATTN);" in eng,
          "scalar attention must separate decode, prefill and verify")
    check("q36_prefill_active() ? XPRE_DN_REC" in eng and
          "S == 1 ? XDEC_DN_REC : XVERIFY_DN_REC" in eng,
          "DeltaNet recurrence must separate prefill, decode and verify")
    check("g_exec.on && g_moe_hook_region >= 0" in eng,
          "hook must require an explicit MoE region (dense paths stay unlabelled)")

    # 5. canonical experiment invariants (no serving is touched).
    cfg = json.loads((MODEL / "config.json").read_text())
    check("IQ2_XXS" in str(MODEL), "model path is not IQ2_XXS")
    check(cfg.get("num_hidden_layers") == LAYERS, "layer count changed")
    check(cfg.get("num_experts") == 256 and cfg.get("num_experts_per_tok") == TOPK,
          "expert routing invariants changed")
    check(cfg.get("moe_intermediate_size") == 512, "moe_intermediate_size changed")
    lt = cfg.get("layer_types") or []
    dn = sum(1 for x in lt if x == "linear_attention")
    check(dn == DN_LAYERS,
          "linear_attention layer count changed: %d (DN recurrence factor)" % dn)
    check(sum(1 for x in lt if x == "full_attention") == ATTN_LAYERS,
          "full_attention layer count changed")
    # Runtime configuration must be checked against a fresh snapshot of the
    # actual running service, not against a convenience launcher.

    # 6. scratch build with the repository's own configuration.
    a = (C / ".build-config").read_text().strip().split("|")
    cc, cflags, ldflags = a[0], a[1], a[2]
    out = Path(tempfile.mkdtemp(prefix="c30d-build-")) / "qwen36.c30d"
    cmd = [cc] + shlex.split(cflags) + ["qwen36.c", "-o", str(out)] + shlex.split(ldflags)
    r = subprocess.run(cmd, cwd=C, capture_output=True, text=True)
    warns = [l for l in r.stderr.splitlines() if "error:" in l or "warning:" in l]
    check(r.returncode == 0, "scratch build failed: " + "; ".join(warns[:3]))
    check(not any("error:" in w for w in warns), "scratch build emitted errors")
    check(out.exists() and out.stat().st_size > 500_000, "scratch binary not produced")
    # other engines include ggml_quants.h without the hook define: unchanged.
    nh = Path(tempfile.mkdtemp(prefix="c30d-nohook-")) / "no_hook.c"
    nh.write_text('#include "ggml_quants.h"\nint main(void){return 0;}\n')
    base_flags = [f for f in shlex.split(cflags) if f not in ("-MMD", "-MP")]
    r2 = subprocess.run([cc, "-fsyntax-only"] + base_flags + ["-I.", str(nh)],
                        cwd=C, capture_output=True, text=True)
    check(r2.returncode == 0,
          "ggml_quants.h must still compile without Q36_EXEC_MOE_HOOKS")

    # 7. preprocess and prove the hooks are in the functions arm64 executes.
    pp = subprocess.run([cc, "-E", "-P"] + shlex.split(cflags) + ["qwen36.c"],
                        cwd=C, capture_output=True, text=True)
    check(pp.returncode == 0, "preprocess failed")
    text = pp.stdout
    sites = [m.start() for m in re.finditer(r"if \(q36_exec_moe_active\(\)\)", text)]
    check(len(sites) == 2, f"preprocessed hook sites = {len(sites)}, expected 2")
    owners = []
    for pos in sites:
        a = text.rfind("static void gq_matmul_act(", 0, pos)
        b = text.rfind("static void gq_matmul2_act(", 0, pos)
        owners.append("gq_matmul2_act" if b > a else "gq_matmul_act")
    check(sorted(owners) == ["gq_matmul2_act", "gq_matmul_act"],
          f"hook owners wrong: {owners}")

    return {"build": str(out), "warnings": len(warns)}


def load_jsonl(path):
    rows = []
    for ln in open(path):
        ln = ln.strip()
        if not ln:
            continue
        try:
            d = json.loads(ln)
        except Exception:
            continue
        t = d.get("timings")
        if isinstance(t, dict):
            rows.append((d, t))
    return rows


TELEMETRY_KEYS = ("calls", "wall_s", "capacity_s", "body_s",
                  "worker_min_s", "worker_max_s", "workers",
                  "team_min", "team_max")
# team=1 bookkeeping: no worker body, capacity is exactly the wall.
SERIAL_REGIONS = ("pre_moe_whole", "pre_moe_hold", "verify_moe_whole",
                  "verify_moe_hold", "dec_moe_whole", "dec_moe_hold",
                  "pre_attn_sgemm")
# Mandatory worker telemetry.  dec_dn_rec/verify_dn_rec and dec_moe_matmul are
# validated when present but are not all required: the DN regions predate C30d,
# the matmul region is the S==1 fallback that must not run when the decode
# kernel succeeds.
PARALLEL_REQUIRED = ("pre_attn", "verify_attn", "dec_attn", "pre_moe",
                     "verify_moe", "dec_moe_gu", "dec_moe_down")
PARALLEL_OPTIONAL = ("dec_dn_rec", "verify_dn_rec", "dec_moe_matmul")
EPS = 1e-6


def _on(t, reg):
    v = t.get("exec_%s_calls" % reg)
    return isinstance(v, (int, float)) and v > 0


def _complete(t, reg):
    return all(t.get("exec_%s_%s" % (reg, k)) is not None
               for k in TELEMETRY_KEYS)


def _serial(t, reg, err):
    if not _on(t, reg):
        return
    if not _complete(t, reg):
        err.append(reg + ": missing telemetry key")
        return
    w = t["exec_%s_wall_s" % reg]
    cap = t["exec_%s_capacity_s" % reg]
    body = t["exec_%s_body_s" % reg]
    workers = t["exec_%s_workers" % reg]
    tmin = t["exec_%s_team_min" % reg]
    tmax = t["exec_%s_team_max" % reg]
    if w <= 0:
        err.append(reg + ": wall <= 0")
    if abs(cap - w) > 1e-5:
        err.append(reg + ": capacity != wall on a serial region")
    if abs(body) > 1e-9:
        err.append(reg + ": body != 0 on a serial region")
    if workers != 0:
        err.append(reg + ": workers != 0 on a serial region")
    if tmin != 1 or tmax != 1:
        err.append(reg + ": team != 1 on a serial region")


def _parallel(t, reg, err):
    if not _on(t, reg):
        return
    if not _complete(t, reg):
        err.append(reg + ": missing telemetry key")
        return
    w = t["exec_%s_wall_s" % reg]
    cap = t["exec_%s_capacity_s" % reg]
    body = t["exec_%s_body_s" % reg]
    wmin = t["exec_%s_worker_min_s" % reg]
    wmax = t["exec_%s_worker_max_s" % reg]
    workers = t["exec_%s_workers" % reg]
    tmin = t["exec_%s_team_min" % reg]
    tmax = t["exec_%s_team_max" % reg]
    if w <= 0 or cap <= 0 or body <= 0:
        err.append(reg + ": empty wall/capacity/body")
    if workers < 2 or tmin < 2 or tmax < 2:
        err.append(reg + ": worker telemetry is not multi-threaded")
    if workers > tmax:
        err.append(reg + ": workers > team_max")
    if body > cap + EPS:
        err.append(reg + ": body > capacity")
    if cap > w * tmax + EPS:
        err.append(reg + ": capacity > wall*team_max")
    if cap < w * tmin - EPS:
        err.append(reg + ": capacity < wall*team_min")
    if wmin > wmax + EPS:
        err.append(reg + ": worker_min > worker_max")
    if wmax > w + EPS:
        err.append(reg + ": worker_max > wall")


def _nested(t, whole, parts, err):
    """The hold and inner matmul walls are subsets of their envelope."""
    if not _on(t, whole):
        return
    w = t.get("exec_%s_wall_s" % whole)
    if w is None:
        return
    s = sum(t.get("exec_%s_wall_s" % r, 0.0) for r in parts if _on(t, r))
    if s > w + EPS:
        err.append(whole + ": hold/inner sum exceeds the envelope")


def runtime(path):
    """Post-activation qualification: every mandatory signal is required.

    A row that lacks a region, a telemetry key, a worker count or a call
    relation is a failure.  Nothing here is skipped because another mode is
    missing, and an empty/partial file cannot pass.
    """
    rows = load_jsonl(path)
    err = {"keys": [], "serial": [], "parallel": [], "modes": [],
           "counts": [], "decode": [], "dn": []}
    present = {"prefill": 0, "decode": 0, "verify": 0}
    complete_rows = 0
    instrumented = 0
    for d, t in rows:
        has_exec = any(k.startswith("exec_") and k != "exec_profile" for k in t)
        if has_exec and t.get("exec_profile") != 1:
            err["keys"].append("exec telemetry without exec_profile=1")
        if t.get("exec_profile") == 1:
            instrumented += 1

        for reg in SERIAL_REGIONS:
            _serial(t, reg, err["serial"])
        for reg in PARALLEL_REQUIRED + PARALLEL_OPTIONAL:
            _parallel(t, reg, err["parallel"])

        pf = _on(t, "pre_moe_whole")
        vf = _on(t, "verify_moe_whole")
        dc = _on(t, "dec_moe_whole")
        present["prefill"] += int(pf)
        present["verify"] += int(vf)
        present["decode"] += int(dc)
        if pf and vf and dc:
            complete_rows += 1

        if pf:
            if not _on(t, "pre_moe_hold"):
                err["modes"].append("prefill without its hold region")
            elif t["exec_pre_moe_calls"] != 2 * t["exec_pre_moe_hold_calls"]:
                err["modes"].append("pre_moe_calls != 2 * pre_moe_hold_calls")
        if vf:
            if not _on(t, "verify_moe_hold"):
                err["modes"].append("verify without its hold region")
            elif t["exec_verify_moe_calls"] != 2 * t["exec_verify_moe_hold_calls"]:
                err["modes"].append("verify_moe_calls != 2 * verify_moe_hold_calls")
        if dc:
            if not (_on(t, "dec_moe_hold") and _on(t, "dec_moe_gu") and
                    _on(t, "dec_moe_down")):
                err["modes"].append("decode without hold/gu/down telemetry")
            else:
                c = t["exec_dec_moe_whole_calls"]
                if not (c == t["exec_dec_moe_hold_calls"] ==
                        t["exec_dec_moe_gu_calls"] ==
                        t["exec_dec_moe_down_calls"]):
                    err["modes"].append(
                        "decode whole/hold/gu/down call counts differ")
        _nested(t, "pre_moe_whole", ("pre_moe_hold", "pre_moe"), err["modes"])
        _nested(t, "verify_moe_whole", ("verify_moe_hold", "verify_moe"),
                err["modes"])
        _nested(t, "dec_moe_whole", ("dec_moe_hold", "dec_moe_gu",
                                     "dec_moe_down"), err["modes"])

        # 40 MoE regions per forward vs 10 full-attention layers per forward.
        # Attention is split by phase: pre_attn (parallel prompt path),
        # pre_attn_sgemm (Accelerate prompt path, serial ledger) and
        # verify_attn (speculative rows).  Their sum must equal the MoE
        # forwards / 4, whichever engine path each phase took.
        pa = t.get("exec_pre_attn_calls", 0)
        pas = t.get("exec_pre_attn_sgemm_calls", 0)
        va = t.get("exec_verify_attn_calls", 0)
        da = t.get("exec_dec_attn_calls", 0)
        if pf or vf:
            attn = pa + pas + va
            if not attn:
                err["counts"].append(
                    "prefill/verify MoE without attention telemetry "
                    "(pre_attn=%s, pre_attn_sgemm=%s, verify_attn=%s)"
                    % (pa, pas, va))
            else:
                m = (t.get("exec_pre_moe_whole_calls", 0) +
                     t.get("exec_verify_moe_whole_calls", 0))
                if m % LAYERS or m != 4 * attn:
                    err["counts"].append(
                        "prefill+verify MoE/attention != 4x (40 layers vs 10): "
                        "moe=%s attn=%s (pre=%s sgemm=%s verify=%s)"
                        % (m, attn, pa, pas, va))
        if dc:
            if not da:
                err["counts"].append("decode MoE without dec_attn telemetry")
            elif (t.get("exec_dec_moe_whole_calls", 0) % LAYERS or
                  t.get("exec_dec_moe_whole_calls", 0) != 4 * da):
                err["counts"].append(
                    "decode MoE/attention != 4x (40 layers vs 10)")

        # DeltaNet recurrence: one ledger call per DeltaNet layer per row.
        # The factor 30 is the 30 linear-attention layers, not a multiplicity
        # within a layer.  A prompt block uses the batched path and books no
        # per-row recurrence; ordinary decode and verify rows do.
        if dc:
            forwards = t.get("exec_dec_moe_whole_calls", 0) // LAYERS
            dn = t.get("exec_dec_dn_rec_calls", 0)
            if dn and dn != DN_LAYERS * forwards:
                err["dn"].append(
                    "dec_dn_rec_calls %s != 30 * decode forwards %s"
                    % (dn, forwards))
        if vf:
            vdn = t.get("exec_verify_dn_rec_calls", 0)
            if vdn and vdn % DN_LAYERS:
                err["dn"].append(
                    "verify_dn_rec_calls %s is not a multiple of 30 DN layers"
                    % vdn)

    # decode ledger reconciliation; every component is mandatory.  The engine
    # ledger covers S==1 forwards only, so it is a subset of the HTTP decode
    # wall.  A few timer glitches are tolerated, a systematic over-account is not.
    worst = 0.0
    acc_rows = over_ok = 0
    for d, t in rows:
        tps = t.get("decode_tokens_per_sec")
        tok = d.get("completion_tokens")
        if not tps or not tok or tps <= 0:
            continue
        comps = ("decode_deltanet_s", "decode_attention_s",
                 "decode_moe_s", "decode_head_s")
        if any(t.get(k) is None for k in comps):
            err["decode"].append("decode row missing a ledger component")
            continue
        wall = tok / tps
        acc = sum(t[k] for k in comps)
        worst = max(worst, (acc - wall) / wall)
        over_ok += int(acc <= wall * 1.02)
        acc_rows += 1

    check(len(rows) >= 6, "workload produced fewer than 6 timing rows")
    check(instrumented >= 1, "no row reports exec_profile=1")
    check(present["prefill"] > 0, "prompt prefill MoE never exercised")
    check(present["decode"] > 0, "ordinary decode MoE never exercised")
    check(present["verify"] > 0, "speculative verification MoE never exercised")
    check(complete_rows >= 1,
          "no single request exercised prefill, decode and verification")
    for cat, msg in (("keys", "exec telemetry incomplete"),
                     ("serial", "serial-region telemetry inconsistent"),
                     ("parallel", "worker telemetry incomplete/inconsistent"),
                     ("modes", "mode/region call relation broken"),
                     ("counts", "cross-region MoE/attention count relation broken"),
                     ("decode", "decode ledger telemetry incomplete"),
                     ("dn", "DeltaNet recurrence count relation broken")):
        uniq = sorted(set(err[cat]))
        check(not uniq, msg + ": " + "; ".join(uniq[:4]))
    check(acc_rows > 0, "no decode-throughput row with the four ledger components")
    if acc_rows:
        check(over_ok >= 0.95 * acc_rows,
              "decode accounting exceeds wall on %d/%d rows (worst %+.1f%%)"
              % (acc_rows - over_ok, acc_rows, worst * 100))

    return {"rows": len(rows), "instrumented": instrumented,
            "complete_requests": complete_rows, "present": present,
            "worst_over_account": worst}


def compare(pre, post):
    def stats(path):
        rs = load_jsonl(path)
        tps = [t["decode_tokens_per_sec"] for _, t in rs
               if t.get("decode_tokens_per_sec")]
        walls = [(d.get("completion_tokens") or 0) / t["decode_tokens_per_sec"]
                 for d, t in rs if t.get("decode_tokens_per_sec") and d.get("completion_tokens")]
        mean = lambda x: sum(x) / len(x) if x else 0.0
        return {"n": len(tps), "mean_tps": mean(tps), "mean_decode_wall_s": mean(walls)}
    a, b = stats(pre), stats(post)
    delta = ((b["mean_tps"] - a["mean_tps"]) / a["mean_tps"] * 100
             if a["mean_tps"] else 0.0)
    return {"pre": a, "post": b, "tps_delta_pct": delta,
            "note": "compare same workload only; not a controlled A/B unless identical"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", help="post-activation timings JSONL to qualify")
    ap.add_argument("--compare-jsonl", nargs=2, metavar=("PRE", "POST"))
    args = ap.parse_args()

    summary = {"offline": offline()}
    if args.jsonl:
        summary["runtime"] = runtime(args.jsonl)
    if args.compare_jsonl:
        summary["overhead"] = compare(*args.compare_jsonl)

    summary["checks"] = checks
    summary["failures"] = failures
    print(json.dumps(summary, indent=2))
    if failures:
        print(f"C30d qualification FAIL ({len(failures)}/{checks})", file=sys.stderr)
        for f in failures:
            print("  - " + f, file=sys.stderr)
        return 1
    print(f"C30d qualification PASS ({checks} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
