#!/usr/bin/env python3
"""C30d deterministic qualification workload.

Sends a fixed, ordered set of chat completions that exercises, in one run:

  * a long prompt forward  -> prefill (S>1, g_q36_prefill_timing set)
  * ordinary decode        -> S==1 forwards
  * prompt-lookup verify   -> S>1 forwards while g_q36_prefill_timing is NULL

The same prompt sequence is used with Q36_EXEC_PROFILE off and on. Output
comparison is performed in memory by an authorized caller; this writer
persists only safe counts/enums/artifact identities, never text or
unsalted text hashes.

Nothing here changes serving: temperature 0 (greedy), stream false, one request
at a time.  Prompts carry a unique nonce first line so the prompt cache cannot
skip the prefill of a later repetition.
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

MODEL = "qwen3.6-colibri"


def pattern_prompt(nonce, lines=28):
    head = ("You are a deterministic dataset generator. Reproduce the sequence "
            "exactly, one item per line, with no commentary and no blank lines.\n")
    body = "\n".join(
        "SEQ %04d: alpha beta gamma delta epsilon zeta eta theta" % i
        for i in range(1, lines + 1))
    tail = ("Continue from SEQ %04d and emit exactly the next twenty items in the "
            "same exact format, continuing the numbering. Output only the SEQ "
            "lines." % (lines + 1))
    return ("Session nonce %s. Do not repeat this line.\n" % nonce) + head + body + "\n" + tail


def natural_prompt(nonce):
    return (
        "Session nonce %s. Do not repeat this line.\n"
        "Write a single plain paragraph of about eighty words describing how a "
        "lighthouse keeper on a remote island records weather observations. "
        "Mention wind, cloud cover, sea state and visibility. Use prose only: no "
        "lists, no headings, no repetition." % nonce)


def plan():
    """The ordered workload.  'measured' entries feed the overhead comparison;
    the probe is a short warm-up and is excluded from it."""
    work = []
    work.append(dict(kind="probe", prompt=pattern_prompt("probe-7Q2"), max_tokens=8,
                     measured=False))
    for i in range(3):
        work.append(dict(kind="pattern", prompt=pattern_prompt("rep%d-K%d" % (i, i + 3)),
                         max_tokens=192, measured=True))
    for i in range(2):
        work.append(dict(kind="natural", prompt=natural_prompt("nat%d-V%d" % (i, i + 5)),
                         max_tokens=96, measured=True))
    return work


USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")
FINISH_REASONS = {"stop", "length", "tool_calls", "content_filter",
                  "function_call", "error"}


def safe_usage(usage):
    """Only fixed numeric usage counters may be persisted; anything else in
    the reply's usage block is dropped, never copied."""
    if not isinstance(usage, dict):
        return None
    return {k: usage[k] for k in USAGE_FIELDS
            if isinstance(usage.get(k), int) and not isinstance(usage.get(k), bool)}


def safe_finish(finish):
    # Type-check before membership: an unhashable malformed finish value
    # (list/dict) must map to None, never raise out of the writer.
    return finish if isinstance(finish, str) and finish in FINISH_REASONS else None


def fd_number(value):
    """argparse type for --api-key-fd with a fixed diagnostic (the rejected
    text is never echoed into usage errors)."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("api_key_fd_invalid")
    if number < 0:
        raise argparse.ArgumentTypeError("api_key_fd_invalid")
    return number


def post(url, key, body, timeout):
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="POST", headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer " + key,
    })
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def text_of(reply):
    """Extract (content, reasoning, finish) with strict shape checks.

    Any malformed shape raises ValueError with a fixed message; the caller
    turns that into the fixed `malformed_reply` diagnostic. No part of the
    reply is ever repr'd into a diagnostic."""
    if not isinstance(reply, dict):
        raise ValueError("malformed_reply")
    choices = reply.get("choices")
    if choices is None:
        return "", "", None
    if not isinstance(choices, list):
        raise ValueError("malformed_reply")
    if not choices:
        return "", "", None
    choice = choices[0]
    if not isinstance(choice, dict):
        raise ValueError("malformed_reply")
    msg = choice.get("message")
    if msg is None:
        msg = {}
    if not isinstance(msg, dict):
        raise ValueError("malformed_reply")
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if not isinstance(content, str) or not isinstance(reasoning, str):
        raise ValueError("malformed_reply")
    return content, reasoning, choice.get("finish_reason")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8001")
    # The qualification path requires the inherited-descriptor secret
    # channel. --api-key is retained only as an explicitly rejected legacy
    # spelling so an argv key can never be echoed by an error path; it is
    # not accepted here. (Unrelated server/launcher --api-key surfaces are
    # unchanged.)
    ap.add_argument("--api-key", default=None,
                    help="rejected on this qualification path; use --api-key-fd")
    ap.add_argument("--api-key-fd", type=fd_number, default=None,
                    help="read the API key from this inherited file descriptor "
                         "(required)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--phase", required=True)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.phase not in ("off", "on"):
        ap.error("phase_invalid")
    if args.api_key is not None or args.api_key_fd is None:
        ap.error("api_key_fd_required")
    try:
        raw_key = os.read(args.api_key_fd, 65536)
    except OSError:
        ap.error("api_key_fd_unreadable")
    try:
        args.api_key = raw_key.decode().strip()
    except UnicodeDecodeError:
        ap.error("api_key_fd_unreadable")
    if not args.api_key:
        ap.error("api_key_fd_empty")

    work = plan()
    if args.dry_run:
        for i, w in enumerate(work):
            print("%d %-8s max_tokens=%-4d chars=%d measured=%s"
                  % (i, w["kind"], w["max_tokens"], len(w["prompt"]), w["measured"]))
        return 0

    try:
        os.makedirs(args.out_dir, exist_ok=True)
    except OSError:
        print("FAIL writer_error", file=sys.stderr)
        return 2
    # The model name and endpoint URL are request inputs held in memory
    # only; neither arbitrary value is persisted into evidence.
    url = args.base_url.rstrip("/") + "/v1/chat/completions"
    manifest = {"phase": args.phase,
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "entries": []}
    t_start = time.time()
    for i, w in enumerate(work):
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": w["prompt"]}],
            "temperature": 0,
            "top_p": 1,
            "max_tokens": w["max_tokens"],
            "stream": False,
        }
        t0 = time.time()
        try:
            reply = post(url, args.api_key, body, args.timeout)
        except urllib.error.HTTPError as e:
            code = e.code if isinstance(e.code, int) \
                and not isinstance(e.code, bool) else "unknown"
            print("FAIL index %d HTTP %s" % (i, code), file=sys.stderr)
            return 2
        except Exception:  # noqa: BLE001 - the window must fail loudly, with a fixed code
            print("FAIL index %d transport_error" % i, file=sys.stderr)
            return 2
        wall = time.time() - t0
        try:
            content, reasoning, finish = text_of(reply)
        except Exception:  # noqa: BLE001 - fixed code, never a reply repr
            print("FAIL index %d malformed_reply" % i, file=sys.stderr)
            return 2
        finish = safe_finish(finish)
        usage = safe_usage(reply.get("usage") if isinstance(reply, dict) else None)
        # Normal evidence carries only safe fields: the fixed artifact
        # identity (index+kind), character counts, the fixed finish enum,
        # sanitized usage and wall time. No unsalted hash of prompt or
        # output text, and no request/reply text, is persisted; content
        # comparisons happen in memory by the authorized caller.
        entry = dict(index=i, kind=w["kind"], measured=w["measured"],
                     max_tokens=w["max_tokens"], prompt_chars=len(w["prompt"]),
                     artifact_id="req-%02d-%s" % (i, w["kind"]),
                     content_chars=len(content),
                     reasoning_chars=len(reasoning), finish_reason=finish,
                     usage=usage, wall_s=wall)
        try:
            with open(os.path.join(args.out_dir, "req-%02d-%s.json" % (i, w["kind"])), "w") as f:
                json.dump(entry, f, indent=2, sort_keys=True)
        except OSError:
            print("FAIL index %d writer_error" % i, file=sys.stderr)
            return 2
        manifest["entries"].append(dict(entry))
        print("[%s] %d/%d %-8s %5.1fs chars=%d finish=%s"
              % (args.phase, i + 1, len(work), w["kind"], wall, len(content), finish),
              flush=True)
    manifest["elapsed_s"] = time.time() - t_start
    manifest["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    try:
        with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)
    except OSError:
        print("FAIL writer_error", file=sys.stderr)
        return 2
    print("[%s] done in %.1fs" % (args.phase, manifest["elapsed_s"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
