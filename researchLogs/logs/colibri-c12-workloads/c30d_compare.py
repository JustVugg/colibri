#!/usr/bin/env python3
"""C30d OFF/ON comparison and accounting report.

Two independent checks:

  outputs   the deterministic workload run with profiling OFF and ON must
            produce identical safe evidence fields (counts, finish reason,
            token usage); byte-level text identity is established by an
            authorized in-memory comparison, not a persisted text hash.
  overhead  decode throughput / prefill wall / request wall on the same prompts,
            repeated, with profiling OFF and ON.

It also reconciles the exec ledger for the ON run, keeping prompt prefill,
ordinary decode and speculative verification separate.  Prompt MoE is compared
only with the prompt-forward timer; verify is reported on its own, because it
accumulates after the prompt snapshot.  SGEMM prompt attention is included in
prompt attention, and DeltaNet recurrence is reported per phase.
"""
import argparse
import json
import os
import statistics
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "..", ".."))
BASELINE = os.path.join(
    ROOT, "researchLogs", "logs", "c30d-baseline-20261201T065800Z",
    "timings-requests.baseline.jsonl")
LAYERS = 40
DN_LAYERS = 30          # linear_attention layers; one ledger call per row each


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            if isinstance(d.get("timings"), dict):
                rows.append(d)
    return rows


def req_files(d):
    out = {}
    for name in sorted(os.listdir(d)):
        if name.startswith("req-") and name.endswith(".json"):
            with open(os.path.join(d, name)) as f:
                e = json.load(f)
            out[e["index"]] = e
    return out


def check_outputs(off, on):
    # Normal evidence carries safe fields only (counts, fixed enums,
    # sanitized usage, fixed artifact identity); byte-level text comparison
    # is done in memory by an authorized caller, never via a persisted
    # unsalted text hash. Problem strings name fields and safe values only.
    reqs_off, reqs_on = req_files(off), req_files(on)
    problems = []
    if sorted(reqs_off) != sorted(reqs_on):
        problems.append("request sets differ: off=%s on=%s"
                        % (sorted(reqs_off), sorted(reqs_on)))
    compared = 0
    for i in sorted(set(reqs_off) & set(reqs_on)):
        a, b = reqs_off[i], reqs_on[i]
        compared += 1
        for field in ("kind", "measured", "max_tokens", "prompt_chars",
                      "content_chars", "reasoning_chars", "finish_reason"):
            if a.get(field) != b.get(field):
                problems.append("index %d (%s) %s differs: off=%r on=%r"
                                % (i, a.get("kind"), field, a.get(field), b.get(field)))
        ua, ub = a.get("usage") or {}, b.get("usage") or {}
        for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if ua.get(field) != ub.get(field):
                problems.append("index %d usage.%s differs: off=%r on=%r"
                                % (i, field, ua.get(field), ub.get(field)))
    return {"compared": compared, "problems": problems,
            "comparison_scope": "safe_counts_enums_usage"}


def metric(rows, i, key, default=0.0):
    v = rows[i].get("timings", {}).get(key, default)
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def decode_wall(row):
    t = row.get("timings", {})
    tok = row.get("completion_tokens") or (t.get("usage") or {}).get("completion_tokens")
    tps = t.get("decode_tokens_per_sec")
    if not tok or not tps:
        return None, None
    return tok / tps, float(tps)


def overhead(off_rows, on_rows, manifest):
    entries = manifest["entries"]
    assert len(entries) == len(off_rows) == len(on_rows), \
        "timings rows do not align with the request manifest"
    groups = {}
    detail = []
    for i, e in enumerate(entries):
        if not e.get("measured"):
            continue
        ow, otps = decode_wall(off_rows[i])
        nw, ntps = decode_wall(on_rows[i])
        if ow is None or nw is None:
            continue
        rec = {
            "index": i, "kind": e["kind"],
            "off": {"decode_tps": otps, "decode_wall_s": ow,
                    "prefill_s": metric(off_rows, i, "prefill_s"),
                    "engine_call_s": metric(off_rows, i, "engine_call_s")},
            "on": {"decode_tps": ntps, "decode_wall_s": nw,
                   "prefill_s": metric(on_rows, i, "prefill_s"),
                   "engine_call_s": metric(on_rows, i, "engine_call_s")},
        }
        rec["delta_tps_pct"] = (ntps - otps) / otps * 100.0 if otps else None
        rec["delta_prefill_pct"] = ((rec["on"]["prefill_s"] - rec["off"]["prefill_s"])
                                    / rec["off"]["prefill_s"] * 100.0
                                    if rec["off"]["prefill_s"] else None)
        rec["delta_wall_pct"] = ((rec["on"]["decode_wall_s"] - rec["off"]["decode_wall_s"])
                                 / rec["off"]["decode_wall_s"] * 100.0
                                 if rec["off"]["decode_wall_s"] else None)
        detail.append(rec)
        groups.setdefault(e["kind"], []).append(rec)

    summary = {}
    for kind, recs in groups.items():
        summary[kind] = {
            "n": len(recs),
            "off_decode_tps_median": statistics.median(r["off"]["decode_tps"] for r in recs),
            "on_decode_tps_median": statistics.median(r["on"]["decode_tps"] for r in recs),
            "delta_tps_pct_median": statistics.median(r["delta_tps_pct"] for r in recs),
            "off_decode_wall_s_median": statistics.median(r["off"]["decode_wall_s"] for r in recs),
            "on_decode_wall_s_median": statistics.median(r["on"]["decode_wall_s"] for r in recs),
            "delta_wall_pct_median": statistics.median(r["delta_wall_pct"] for r in recs),
            "off_prefill_s_median": statistics.median(r["off"]["prefill_s"] for r in recs),
            "on_prefill_s_median": statistics.median(r["on"]["prefill_s"] for r in recs),
            "delta_prefill_pct_median": statistics.median(r["delta_prefill_pct"] for r in recs),
        }
    return {"groups": summary, "detail": detail}


def ratio(a, b):
    return a / b if b else None


def accounting_row(row):
    t = row.get("timings", {})
    g = lambda k: float(t.get(k, 0.0) or 0.0)
    i = lambda k: int(t.get(k, 0) or 0)
    pre_whole = g("exec_pre_moe_whole_wall_s")
    ver_whole = g("exec_verify_moe_whole_wall_s")
    dec_whole = g("exec_dec_moe_whole_wall_s")
    dec_gu = g("exec_dec_moe_gu_wall_s")
    dec_down = g("exec_dec_moe_down_wall_s")
    dec_hold = g("exec_dec_moe_hold_wall_s")
    dec_matmul = g("exec_dec_moe_matmul_wall_s")
    return {
        "prefill_s": g("prefill_s"),
        "prefill_attn": g("exec_pre_attn_wall_s"),
        "prefill_attn_sgemm": g("exec_pre_attn_sgemm_wall_s"),
        "prefill_attn_calls": i("exec_pre_attn_calls") + i("exec_pre_attn_sgemm_calls"),
        "prefill_dn_rec": g("exec_pre_dn_rec_wall_s"),
        "prefill_dn_conv": g("exec_pre_dn_conv_wall_s"),
        "prefill_moe_s": g("prefill_moe_s"),
        "prefill_router_s": g("prefill_router_s"),
        "prefill_shared_s": g("prefill_shared_s"),
        "pre_whole": pre_whole,
        "pre_hold": g("exec_pre_moe_hold_wall_s"),
        "pre_inner": g("exec_pre_moe_wall_s"),
        "verify_whole": ver_whole,
        "verify_hold": g("exec_verify_moe_hold_wall_s"),
        "verify_inner": g("exec_verify_moe_wall_s"),
        "verify_attn": g("exec_verify_attn_wall_s"),
        "verify_attn_calls": i("exec_verify_attn_calls"),
        "verify_dn_rec": g("exec_verify_dn_rec_wall_s"),
        "verify_dn_rec_calls": i("exec_verify_dn_rec_calls"),
        "decode_wall": (row.get("completion_tokens") or 0) / g("decode_tokens_per_sec")
                       if g("decode_tokens_per_sec") else None,
        "decode_attn": g("exec_dec_attn_wall_s"),
        "decode_attn_calls": i("exec_dec_attn_calls"),
        "decode_dn_rec": g("exec_dec_dn_rec_wall_s"),
        "decode_dn_rec_calls": i("exec_dec_dn_rec_calls"),
        "decode_moe_s": g("decode_moe_s"),
        "decode_router_s": g("decode_router_s"),
        "decode_shared_s": g("decode_shared_s"),
        "dec_whole": dec_whole,
        "dec_hold": dec_hold,
        "dec_gu": dec_gu,
        "dec_down": dec_down,
        "dec_matmul": dec_matmul,
        "decode_deltanet_s": g("decode_deltanet_s"),
        "decode_head_s": g("decode_head_s"),
        "engine_call_s": g("engine_call_s"),
        "prompt_tokens": int(t.get("prompt_tokens", 0) or 0),
        "reused_prompt_tokens": int(t.get("reused_prompt_tokens", 0) or 0),
        "verify_whole_calls": i("exec_verify_moe_whole_calls"),
        "pre_whole_calls": i("exec_pre_moe_whole_calls"),
        "dec_whole_calls": i("exec_dec_moe_whole_calls"),
    }


def median_or_none(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def accounting(on_rows, off_rows, manifest):
    entries = manifest["entries"]
    rows = []
    for i, e in enumerate(entries):
        if not e.get("measured"):
            continue
        rows.append((e["kind"], accounting_row(on_rows[i])))
    summary = {}
    for kind in ("pattern", "natural"):
        rs = [r for k, r in rows if k == kind]
        if not rs:
            continue
        med = lambda key: median_or_none([r[key] for r in rs])
        summed = lambda a, b: median_or_none([r[a] + r[b] for r in rs])
        s = {
            "n": len(rs),
            # Prompt prefill: the prompt forward only.  prefill_moe_s is the
            # engine's own prompt-forward timer; verify accumulates later and
            # is not part of this row's prefill_moe_s.
            "prefill_wall_s": med("prefill_s"),
            "prefill_attn_parallel_s": med("prefill_attn"),
            "prefill_attn_sgemm_s": med("prefill_attn_sgemm"),
            "prefill_attn_s": summed("prefill_attn", "prefill_attn_sgemm"),
            "prefill_moe_total_s": med("prefill_moe_s"),
            "pre_whole": med("pre_whole"),
            "pre_hold": med("pre_hold"),
            # Ordinary decode: S==1 forwards.
            "decode_wall_s": med("decode_wall"),
            "decode_attn_s": med("decode_attn"),
            "decode_dn_rec_s": med("decode_dn_rec"),
            "decode_moe_s": med("decode_moe_s"),
            "dec_whole": med("dec_whole"),
            "dec_hold": med("dec_hold"),
            "dec_gu_plus_down": summed("dec_gu", "dec_down"),
            "decode_router_s": med("decode_router_s"),
            "decode_shared_s": med("decode_shared_s"),
            "decode_deltanet_s": med("decode_deltanet_s"),
            "engine_call_s": med("engine_call_s"),
            # Speculative verification: S>1 forwards with snap_rows set.
            "verify_whole": med("verify_whole"),
            "verify_hold": med("verify_hold"),
            "verify_attn_s": med("verify_attn"),
            "verify_dn_rec_s": med("verify_dn_rec"),
            "calls": {
                "pre_whole": med("pre_whole_calls"),
                "verify_whole": med("verify_whole_calls"),
                "dec_whole": med("dec_whole_calls"),
                "prefill_attn": med("prefill_attn_calls"),
                "verify_attn": med("verify_attn_calls"),
                "decode_attn": med("decode_attn_calls"),
                "decode_dn_rec": med("decode_dn_rec_calls"),
                "verify_dn_rec": med("verify_dn_rec_calls"),
            },
        }
        s["prefill_exec_s"] = median_or_none(
            [r["prefill_attn"] + r["prefill_attn_sgemm"] + r["pre_whole"] for r in rs])
        s["prefill_exec_share"] = ratio(s["prefill_exec_s"], s["prefill_wall_s"])
        s["prefill_attn_share"] = ratio(s["prefill_attn_s"], s["prefill_wall_s"])
        # Same-phase only: prompt MoE envelope against the prompt MoE timer.
        # Adding verify to this numerator is what produced the spurious ~188%.
        s["prefill_moe_envelope_share"] = ratio(s["pre_whole"], s["prefill_moe_total_s"])
        s["decode_exec_s"] = median_or_none(
            [r["decode_attn"] + r["decode_dn_rec"] + r["dec_whole"] for r in rs])
        s["decode_exec_share"] = ratio(s["decode_exec_s"], s["decode_wall_s"])
        s["decode_moe_envelope_share"] = ratio(s["dec_whole"], s["decode_moe_s"])
        s["decode_moe_matmul_share"] = ratio(s["dec_gu_plus_down"], s["decode_moe_s"])
        s["decode_moe_hold_share"] = ratio(s["dec_hold"], s["decode_moe_s"])
        s["decode_attn_dn_rec"] = (
            (median_or_none([r["decode_attn"] for r in rs]) or 0) +
            (median_or_none([r["decode_dn_rec"] for r in rs]) or 0))
        # Speculative verify has no top-level timer of its own in a request row;
        # report its components as absolute times, never as a prompt share.
        s["verify_exec_s"] = median_or_none(
            [r["verify_attn"] + r["verify_dn_rec"] + r["verify_whole"] for r in rs])
        # DeltaNet recurrence semantics: one ledger call per DN layer per row.
        # 30 DN layers x decode forwards for dec_dn_rec; verify rows are a
        # multiple of 30 and live in verify_dn_rec, not dec_dn_rec.
        s["dn_layers"] = DN_LAYERS
        s["decode_forwards_from_ledger"] = median_or_none(
            [r["dec_whole_calls"] // LAYERS for r in rs])
        s["decode_dn_rec_expected_calls"] = (
            DN_LAYERS * s["decode_forwards_from_ledger"]
            if s["decode_forwards_from_ledger"] is not None else None)
        s["decode_dn_rec_relation_ok"] = all(
            (not r["decode_dn_rec_calls"]) or
            r["decode_dn_rec_calls"] == DN_LAYERS * (r["dec_whole_calls"] // LAYERS)
            for r in rs)
        s["verify_dn_rec_multiple_of_30"] = all(
            (not r["verify_dn_rec_calls"]) or r["verify_dn_rec_calls"] % DN_LAYERS == 0
            for r in rs)
        summary[kind] = s

    # Prompt-only ledger reconciliation.  prefill_moe_s is the [timers] value
    # captured around the prompt forward, so verify is excluded here too.
    recon = []
    for i, e in enumerate(entries):
        r = accounting_row(on_rows[i])
        if r["prefill_moe_s"] > 0:
            recon.append({
                "index": i, "kind": e["kind"],
                "prefill_moe_s": r["prefill_moe_s"],
                "pre_envelope": r["pre_whole"],
                "verify_envelope": r["verify_whole"],
                "router": r["prefill_router_s"], "shared": r["prefill_shared_s"],
                "residual": r["prefill_moe_s"] - r["pre_whole"]
                            - r["prefill_router_s"] - r["prefill_shared_s"],
            })
    return {"by_kind": summary, "s1_ledger": recon}


def baseline_cover():
    if not os.path.exists(BASELINE):
        return None
    rows = load_jsonl(BASELINE)
    got = {"decode_moe_rows": 0, "decode_matmul_share": [], "multi_moe_exec_share": [],
           "prefill_moe_s": []}
    for row in rows:
        t = row.get("timings", {})
        if not (t.get("exec_pre_attn_calls") or t.get("exec_dec_moe_gu_calls")):
            continue
        g = lambda k: float(t.get(k, 0.0) or 0.0)
        dm = g("decode_moe_s")
        if dm > 0:
            got["decode_moe_rows"] += 1
            got["decode_matmul_share"].append((g("exec_dec_moe_gu_wall_s") +
                                               g("exec_dec_moe_down_wall_s")) / dm)
        pm = g("prefill_moe_s")
        if pm > 0:
            # pre-C30d had no prefill/verify MoE envelope at all
            got["multi_moe_exec_share"].append(0.0)
            got["prefill_moe_s"].append(pm)
    return {
        "rows": len(rows),
        "decode_moe_rows": got["decode_moe_rows"],
        "decode_matmul_share_median": median_or_none(got["decode_matmul_share"]),
        "multi_moe_envelope_share_median": 0.0 if got["multi_moe_exec_share"] else None,
        "note": "pre-change archive: no pre/verify/dec MoE envelope, no expert hold",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--off", required=True)
    ap.add_argument("--on", required=True)
    ap.add_argument("--off-timings", required=True)
    ap.add_argument("--on-timings", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    off_rows = load_jsonl(args.off_timings)
    on_rows = load_jsonl(args.on_timings)
    manifest = json.load(open(os.path.join(args.on, "manifest.json")))

    outputs = check_outputs(args.off, args.on)
    over = overhead(off_rows, on_rows, manifest)
    acct = accounting(on_rows, off_rows, manifest)
    base = baseline_cover()

    report = {
        "outputs": outputs,
        "overhead": over,
        "accounting": acct,
        "pre_change_baseline": base,
        "generated_utc": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ",
                                                     __import__("time").gmtime()),
    }
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2, sort_keys=True)

    print("== deterministic outputs ==")
    print("compared %d requests: %s" % (outputs["compared"],
                                        "IDENTICAL" if not outputs["problems"] else "DIFFER"))
    for p in outputs["problems"]:
        print("  - " + p)

    print("\n== overhead (OFF -> ON, same prompts) ==")
    for kind, s in over["groups"].items():
        print("%-8s n=%d  decode tps %.3f -> %.3f (%+.2f%%)  "
              "decode wall %.2fs -> %.2fs (%+.2f%%)  prefill %.2fs -> %.2fs (%+.2f%%)"
              % (kind, s["n"], s["off_decode_tps_median"], s["on_decode_tps_median"],
                 s["delta_tps_pct_median"], s["off_decode_wall_s_median"],
                 s["on_decode_wall_s_median"], s["delta_wall_pct_median"],
                 s["off_prefill_s_median"], s["on_prefill_s_median"],
                 s["delta_prefill_pct_median"]))

    print("\n== accounting (ON run, medians; phases kept separate) ==")
    for kind, s in acct["by_kind"].items():
        print("[%s]" % kind)
        print("  prefill  attention %.3fs (parallel %.3fs + sgemm %.3fs) + "
              "MoE envelope %.3fs / MoE timer %.3fs (%.1f%%) + hold %.3fs"
              % (s["prefill_attn_s"] or 0, s["prefill_attn_parallel_s"] or 0,
                 s["prefill_attn_sgemm_s"] or 0, s["pre_whole"] or 0,
                 s["prefill_moe_total_s"] or 0,
                 100 * (s["prefill_moe_envelope_share"] or 0), s["pre_hold"] or 0))
        print("           exec coverage %.3fs (%.1f%% of prefill wall %.3fs)"
              % (s["prefill_exec_s"] or 0, 100 * (s["prefill_exec_share"] or 0),
                 s["prefill_wall_s"] or 0))
        print("  decode   attention %.3fs + DN rec %.3fs + MoE envelope %.3fs / "
              "MoE timer %.3fs (%.1f%%) + gu+down %.3fs + hold %.3fs"
              % (s["decode_attn_s"] or 0, s["decode_dn_rec_s"] or 0,
                 s["dec_whole"] or 0, s["decode_moe_s"] or 0,
                 100 * (s["decode_moe_envelope_share"] or 0),
                 s["dec_gu_plus_down"] or 0, s["dec_hold"] or 0))
        print("           exec coverage %.3fs (%.1f%% of decode wall %.3fs)"
              % (s["decode_exec_s"] or 0, 100 * (s["decode_exec_share"] or 0),
                 s["decode_wall_s"] or 0))
        print("  verify   attention %.3fs + DN rec %.3fs + MoE envelope %.3fs "
              "| envelope calls %s"
              % (s["verify_attn_s"] or 0, s["verify_dn_rec_s"] or 0,
                 s["verify_whole"] or 0, s["calls"]["verify_whole"]))
        print("           prompt MoE timer above excludes verify; never add the "
              "verify envelope to the prefill ratio")
        print("  DN       dec_dn_rec %s calls = 30 x %s decode forwards [%s]; "
              "verify_dn_rec %s calls multiple of 30 [%s]"
              % (s["calls"]["decode_dn_rec"], s["decode_forwards_from_ledger"],
                 "ok" if s["decode_dn_rec_relation_ok"] else "BROKEN",
                 s["calls"]["verify_dn_rec"],
                 "ok" if s["verify_dn_rec_multiple_of_30"] else "BROKEN"))
        print("  calls    pre_whole %s verify_whole %s dec_whole %s | "
              "prefill_attn %s verify_attn %s decode_attn %s"
              % (s["calls"]["pre_whole"], s["calls"]["verify_whole"],
                 s["calls"]["dec_whole"], s["calls"]["prefill_attn"],
                 s["calls"]["verify_attn"], s["calls"]["decode_attn"]))
    if base:
        print("\n== pre-change baseline (real-agent archive, same ledger) ==")
        print("  rows=%d decode_moe_rows=%d decode matmul share median=%.1f%%  "
              "S>1 MoE envelope share=%.1f%%"
              % (base["rows"], base["decode_moe_rows"],
                 100 * (base["decode_matmul_share_median"] or 0),
                 100 * (base["multi_moe_envelope_share_median"] or 0)))

    if outputs["problems"]:
        print("\nC30d compare FAIL: deterministic outputs differ", file=sys.stderr)
        return 1
    print("\nC30d compare PASS: outputs identical")
    return 0


if __name__ == "__main__":
    sys.exit(main())
