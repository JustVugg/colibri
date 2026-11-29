#!/usr/bin/env python3
"""Passively record Colibri timings and host load during real client sessions.

The server must be launched with COLI_LOG_TIMINGS=/path/to/server-timings.jsonl
and COLI_TIMERS=1 to provide phase-level engine timings. This observer never
reads prompts, completions, credentials, or request bodies.
"""
import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import uuid


PHASE_FIELDS = (
    "engine_ttft_s", "request_to_engine_done_s", "decode_tokens_per_sec",
    "prompt_tokens", "reused_prompt_tokens", "prefill_s",
    "prefill_deltanet_s", "prefill_attention_s", "prefill_moe_s",
    "prefill_dn_proj_s", "prefill_dn_conv_s", "prefill_dn_state_norm_s",
    "prefill_dn_out_proj_s", "prefill_moe_mm_s", "prefill_moe_act_s",
    "prefill_moe_hold_s", "prefill_moe_experts", "prefill_moe_pairs",
    "prefill_moe_calls", "decode_deltanet_s", "decode_attention_s",
    "decode_moe_s", "decode_head_s", "decode_dn_proj_s", "decode_dn_conv_s",
    "decode_dn_recur_norm_s", "decode_dn_norm_out_s",
)
STRING_TIMINGS = {
    "prefix_reuse_source": {"live_state", "pin_snapshot", "disk_snapshot", "none"},
    "prefix_reuse_miss": {
        "disabled", "tainted_state", "no_live_state", "prompt_not_longer",
        "divergent_prefix", "state_not_reusable", "ring_window_unavailable",
        "logprobs_requires_full_prompt", "no_matching_disk_snapshot",
    },
}


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


def parse_record(line):
    """Keep only server timing data; intentionally discard all other fields."""
    row = json.loads(line)
    timings = row.get("timings")
    if not isinstance(timings, dict):
        raise ValueError("timings record has no timings object")
    clean = {}
    for key, value in timings.items():
        if isinstance(value, bool):
            continue
        if key in STRING_TIMINGS:
            if value in STRING_TIMINGS[key]:
                clean[key] = value
            continue
        if isinstance(value, (int, float)) and math.isfinite(value):
            clean[key] = value
    record = {
        "event": "request",
        "server_ts": row.get("ts") if isinstance(row.get("ts"), str) else None,
        "stream": row.get("stream") if isinstance(row.get("stream"), bool) else None,
        "completion_tokens": (
            row.get("completion_tokens")
            if isinstance(row.get("completion_tokens"), int)
            and not isinstance(row.get("completion_tokens"), bool) else None
        ),
        "timings": clean,
    }
    experts = clean.get("prefill_moe_experts")
    pairs = clean.get("prefill_moe_pairs")
    calls = clean.get("prefill_moe_calls")
    if experts and pairs is not None:
        clean["prefill_moe_pairs_per_expert"] = pairs / experts
    if calls and experts is not None:
        clean["prefill_moe_experts_per_call"] = experts / calls
    return record


class JsonlFollower:
    """Follow appended JSONL records and recover from truncation or rotation."""
    def __init__(self, path, from_start=False):
        self.path = Path(path)
        self.offset = 0
        self.identity = None
        self.pending = b""
        self.started = False
        self.from_start = from_start

    def read(self):
        try:
            stat = self.path.stat()
            identity = (stat.st_dev, stat.st_ino)
            if not self.started:
                self.started = True
                self.identity = identity
                if not self.from_start:
                    self.offset = stat.st_size
            elif identity != self.identity or stat.st_size < self.offset:
                self.identity = identity
                self.offset = 0
                self.pending = b""
            with self.path.open("rb") as source:
                source.seek(self.offset)
                chunk = source.read()
                self.offset = source.tell()
        except FileNotFoundError:
            return []
        self.pending += chunk
        lines = self.pending.split(b"\n")
        self.pending = lines.pop()
        records = []
        for raw in lines:
            if raw.strip():
                records.append(raw.decode("utf-8"))
        return records


def _parse_ps_time(value):
    value = value.strip()
    if not value:
        return None
    parts = value.split(":")
    try:
        seconds = float(parts[-1])
        if len(parts) >= 2:
            seconds += int(parts[-2]) * 60
        if len(parts) >= 3:
            seconds += int(parts[-3]) * 3600
        if len(parts) > 3:
            return None
        return seconds
    except ValueError:
        return None


def _size_bytes(value):
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)([KMGTP]?)", value.strip())
    if not match:
        return None
    scale = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3,
             "T": 1024**4, "P": 1024**5}[match.group(2)]
    return int(float(match.group(1)) * scale)


def _vmmap_rss_bytes(pid):
    """Read macOS resident bytes; macOS `ps rss` is not reliably in KB."""
    try:
        output = subprocess.run(
            ["vmmap", "-summary", str(pid)],
            check=True, capture_output=True, text=True, timeout=5,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in output.splitlines():
        fields = line.split()
        if len(fields) >= 3 and fields[0] == "TOTAL":
            return _size_bytes(fields[2])
    return None


def process_sample(pid, previous=None, elapsed=None):
    sample = {"pid": pid, "rss_bytes": None, "cpu_pct_since_start": None,
              "cpu_cores_pct_interval": None, "process_cpu_seconds": None}
    if pid is None:
        return sample
    if platform.system() == "Darwin":
        sample["rss_bytes"] = _vmmap_rss_bytes(pid)
    try:
        output = subprocess.run(
            ["ps", "-o", "rss=,time=,%cpu=", "-p", str(pid)],
            check=True, capture_output=True, text=True, timeout=2,
        ).stdout.strip()
        fields = output.split()
        if len(fields) < 3:
            return sample
        cpu_seconds = _parse_ps_time(fields[1])
        cpu_pct = float(fields[2])
        sample.update(cpu_pct_since_start=cpu_pct,
                      process_cpu_seconds=cpu_seconds)
        if platform.system() != "Darwin":
            sample["rss_bytes"] = int(fields[0]) * 1024
        if (previous is not None and elapsed and cpu_seconds is not None
                and previous.get("process_cpu_seconds") is not None):
            delta = max(0.0, cpu_seconds - previous["process_cpu_seconds"])
            sample["cpu_cores_pct_interval"] = 100.0 * delta / elapsed
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return sample


def host_sample(pid, previous=None, elapsed=None):
    proc = process_sample(pid, previous, elapsed)
    sample = {
        "event": "host_sample",
        "observed_at": utc_now(),
        **proc,
        "load_average_1m": None,
    }
    try:
        sample["load_average_1m"] = os.getloadavg()[0]
    except (AttributeError, OSError):
        pass
    return sample


def distribution(values):
    values = sorted(v for v in values if isinstance(v, (int, float)) and math.isfinite(v))
    if not values:
        return {"count": 0, "p50": None, "p95": None}
    return {
        "count": len(values),
        "p50": values[math.ceil(len(values) * .50) - 1],
        "p95": values[math.ceil(len(values) * .95) - 1],
    }


def summarize(requests, samples, metadata):
    metrics = {}
    for field in PHASE_FIELDS:
        values = [r["timings"].get(field) for r in requests]
        metric = distribution(values)
        if metric["count"]:
            metrics[field] = metric
    host = {}
    host_fields = ("rss_bytes", "cpu_pct_since_start", "cpu_cores_pct_interval",
                   "load_average_1m")
    for pid in sorted({sample.get("pid") for sample in samples}, key=lambda x: str(x)):
        per_pid = [sample for sample in samples if sample.get("pid") == pid]
        per_host_metrics = {
            field: distribution([sample.get(field) for sample in per_pid])
            for field in host_fields
        }
        host[str(pid)] = {field: metric for field, metric in per_host_metrics.items()
                          if metric["count"]}
    decode = [r["timings"].get("decode_attention_s") for r in requests]
    has_decode_phases = any(v is not None for v in decode)
    reuse_sources, reuse_misses = {}, {}
    for request in requests:
        timings = request["timings"]
        source = timings.get("prefix_reuse_source")
        miss = timings.get("prefix_reuse_miss")
        if source is not None:
            reuse_sources[source] = reuse_sources.get(source, 0) + 1
        if miss is not None:
            reuse_misses[miss] = reuse_misses.get(miss, 0) + 1
    return {
        "schema_version": 1,
        "run": metadata,
        "request_count": len(requests),
        "host_sample_count": len(samples),
        "request_metrics": metrics,
        "prefix_reuse_sources": reuse_sources,
        "prefix_reuse_misses": reuse_misses,
        "host_metrics": host,
        "diagnostics": [
            "Only requests completed while the observer was running are included.",
            "Set COLI_TIMERS=1 on the server for prefill subphases and decode phase timings.",
            "Set Q36_MOE_PROF=1 only for targeted runs; it adds profiler overhead.",
        ] + ([] if has_decode_phases else [
            "No decode phase counters observed; the server may lack the timing build or COLI_TIMERS=1."
        ]),
    }


def parse_tags(items):
    tags = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key or not value:
            raise ValueError(f"tag must be KEY=VALUE: {item!r}")
        if key in tags:
            raise ValueError(f"duplicate tag: {key}")
        tags[key] = value
    return tags


def run(args):
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    timings_path = Path(args.timings)
    timings_path.parent.mkdir(parents=True, exist_ok=True)
    timings_path.touch(exist_ok=True)
    paths = {name: out / filename for name, filename in (
        ("metadata", "run.json"), ("requests", "requests.jsonl"),
        ("host", "host.jsonl"), ("summary", "summary.json"),
    )}
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing:
        raise ValueError("output files already exist: " + ", ".join(existing))

    metadata = {
        "run_id": str(uuid.uuid4()),
        "label": args.label,
        "tags": parse_tags(args.tag),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "observer_pid": os.getpid(),
        "server_pids": args.pid or [],
        "timings_path": str(Path(args.timings).resolve()),
        "sample_interval_seconds": args.interval,
        "started_at": utc_now(),
        "timings_from_start": args.from_start,
    }
    paths["metadata"].write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    follower = JsonlFollower(args.timings, args.from_start)
    requests, samples = [], []
    started_monotonic = time.monotonic()
    stop_at = started_monotonic + args.duration if args.duration else None
    last_sample_at = 0.0
    previous_proc = {}
    previous_at = {}
    print(f"Observing real-client requests; output: {out}", flush=True)
    try:
        with paths["requests"].open("a", encoding="utf-8") as req_out, \
                paths["host"].open("a", encoding="utf-8") as host_out:
            while True:
                now = time.monotonic()
                if now - last_sample_at >= args.interval:
                    for pid in args.pid or []:
                        sample = host_sample(
                            pid, previous_proc.get(pid),
                            None if pid not in previous_at else now - previous_at[pid],
                        )
                        sample["run_id"] = metadata["run_id"]
                        host_out.write(json.dumps(sample, allow_nan=False) + "\n")
                        samples.append(sample)
                        previous_proc[pid] = sample
                        previous_at[pid] = now
                    host_out.flush()
                    last_sample_at = now
                for line in follower.read():
                    try:
                        event = parse_record(line)
                    except (ValueError, json.JSONDecodeError):
                        continue
                    event["observed_at"] = utc_now()
                    event["run_id"] = metadata["run_id"]
                    event["sequence"] = len(requests) + 1
                    req_out.write(json.dumps(event, allow_nan=False) + "\n")
                    req_out.flush()
                    requests.append(event)
                    t = event["timings"]
                    print("request #{:d}: prompt={} reused={} ttft={}s decode={} tok/s".format(
                        event["sequence"], t.get("prompt_tokens"),
                        t.get("reused_prompt_tokens"), t.get("engine_ttft_s"),
                        t.get("decode_tokens_per_sec")), flush=True)
                if stop_at is not None and time.monotonic() >= stop_at:
                    break
                time.sleep(min(.25, args.interval))
    except KeyboardInterrupt:
        pass
    metadata["ended_at"] = utc_now()
    metadata["duration_seconds"] = round(time.monotonic() - started_monotonic, 3)
    paths["metadata"].write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    report = summarize(requests, samples, metadata)
    paths["summary"].write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def positive_float(value):
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("must be finite and greater than zero")
    return result


def positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timings", required=True, help="COLI_LOG_TIMINGS JSONL path")
    parser.add_argument("--output-dir", required=True, help="new/empty run output directory")
    parser.add_argument("--pid", type=positive_int, action="append", default=[],
                        help="server PID for RSS/CPU sampling (repeat for gateway and engine)")
    parser.add_argument("--label", default="real-agent-session")
    parser.add_argument("--tag", action="append", default=[], metavar="KEY=VALUE",
                        help="record run metadata, e.g. omp_threads=6 (repeatable)")
    parser.add_argument("--interval", type=positive_float, default=1.0)
    parser.add_argument("--duration", type=positive_float,
                        help="stop after this many seconds; otherwise Ctrl-C to finish")
    parser.add_argument("--from-start", action="store_true",
                        help="include existing timing rows instead of tailing new requests")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
