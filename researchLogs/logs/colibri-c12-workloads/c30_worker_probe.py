#!/usr/bin/env python3
"""C30a request client: long-prefix seed (prefill) or exact repeat (decode).

The launcher's cooldown separates seed/prefill from repeat/decode.  The repeat
must report substantial live-prefix reuse; otherwise its decode result is not
comparable and the launcher records it as invalid rather than treating another
cold prefill as a decode measurement.
"""
import argparse
import hashlib
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / os.environ.get("C30_RESULT", "phaseC30_worker_topology.jsonl")
KEY = "-4Jc6egKcHmI-1okTj4_MUWOU4etmppT8LLG-wxzUBk"
PROMPT = (HERE / "c23_eval_doc.txt").read_text() * 2 + (
    "\n\nExplain the queue-via-two-stacks invariant, prove amortized O(1) "
    "operations, and give a detailed worked example."
)
FOLLOWUP = "Continue with one short additional worked example."


def vm_state():
    """Low-rate host-state context, not a claim of per-process causality."""
    data = {}
    try:
        text = subprocess.run(["vm_stat"], capture_output=True, text=True,
                              check=True, timeout=5).stdout
        for line in text.splitlines()[1:]:
            key, sep, value = line.partition(":")
            if sep:
                value = value.strip().rstrip(".")
                if value.isdigit():
                    data[key.lower().replace(" ", "_")] = int(value)
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        text = subprocess.run(["memory_pressure", "-Q"], capture_output=True,
                              text=True, check=True, timeout=5).stdout
        data["memory_pressure"] = text.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return data


def request(messages, max_tokens):
    body = {
        "model": "qwen3.6-colibri",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }
    req = urllib.request.Request(
        "http://127.0.0.1:8001/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
    )
    started = time.monotonic()
    with urllib.request.urlopen(req, timeout=14400) as response:
        payload = json.loads(response.read())
    text = payload["choices"][0]["message"]["content"]
    return {
        "elapsed_client_s": time.monotonic() - started,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "_seed_text": text,
        "timings": payload.get("timings", {}),
        "usage": payload.get("usage", {}),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--phase", choices=("seed_prefill", "repeat_decode"), required=True)
    args = ap.parse_args()
    state_path = HERE / f"phaseC30_worker_state_{args.arm}.json"
    if args.phase == "seed_prefill":
        messages = [{"role": "user", "content": PROMPT}]
    else:
        # A next turn is deliberately longer than the first transcript. Exact
        # repeats cannot use the in-RAM prefix because no rewind occurs when
        # the held prompt is already as long as the new one.
        state = json.loads(state_path.read_text())
        messages = [
            {"role": "user", "content": PROMPT},
            {"role": "assistant", "content": state["seed_text"]},
            {"role": "user", "content": FOLLOWUP},
        ]
    before = vm_state()
    result = request(messages, 1 if args.phase == "seed_prefill" else 128)
    after = vm_state()
    timings = result["timings"]
    row = {
        "arm": args.arm,
        "phase": args.phase,
        "captured_at": time.time(),
        "host_before": before,
        "host_after": after,
        **result,
    }
    if args.phase == "seed_prefill":
        # C30 uses a synthetic prompt. This state file exists only until its
        # paired next-turn decode and contains no real-agent material.
        state_path.write_text(json.dumps({"seed_text": result["_seed_text"]}))
    del result["_seed_text"]
    if args.phase == "repeat_decode":
        prompt_tokens = timings.get("prompt_tokens", 0)
        reused = timings.get("reused_prompt_tokens", 0)
        # Disk restoration is useful production behavior but introduces I/O and
        # cache-state variation. C30a's worker comparison requires the model
        # process that performed this arm's seed prefill to retain the state.
        row["valid_decode_reuse"] = bool(
            prompt_tokens and reused > 0
            and timings.get("prefix_reuse_source") == "live_state"
        )
        state_path.unlink(missing_ok=True)
    with OUT.open("a") as out:
        out.write(json.dumps(row, allow_nan=False) + "\n")
    print(json.dumps({
        "arm": args.arm, "phase": args.phase,
        "prompt_tokens": timings.get("prompt_tokens"),
        "reused_prompt_tokens": timings.get("reused_prompt_tokens"),
        "prefill_s": timings.get("prefill_s"),
        "decode_tokens_per_sec": timings.get("decode_tokens_per_sec"),
        "decode_attention_s": timings.get("decode_attention_s"),
        "valid_decode_reuse": row.get("valid_decode_reuse"),
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
