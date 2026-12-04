#!/usr/bin/env python3
"""C30e E1 minimal end-to-end inference probe (versioned, parameterized).

Diagnostic only, NOT E1 qualification. Enforces the seven machine-verifiable
criteria recorded in docs/experiments/C30E_E1_REPRODUCIBILITY.md. All paths,
ports and identities are parameters; raw evidence is written to --evidence-dir
(default: <repo-parent>/c30e-e1-evidence/probe-20261204), outside version control.

The original run's C7 used a parser that treated the `ollama ps` header as a
loaded model. This versioned copy uses the corrected data-row parser.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

REPO = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_EVIDENCE = REPO.parent / "c30e-e1-evidence" / "probe-20261204"
DEFAULT_MODEL = ("/Users/creemac/.lmstudio/models/unsloth/"
                 "Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ2_XXS.colibri")
DEFAULT_ENGINE = REPO / "c" / "qwen36"
DEFAULT_COLI = REPO / ".venv" / "bin" / "coli"
EXPECTED_HASH = "be461e0dd59d530870e62095a35e6560e9aa71b982adc9a6e05bacd024792b91"


def sh(*args, timeout=30):
    r = subprocess.run(list(args), capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ollama_has_models(text):
    """True only when a data row follows the NAME/ID/SIZE header."""
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("NAME"):
            continue
        return True
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--evidence-dir", type=pathlib.Path, default=DEFAULT_EVIDENCE)
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--engine", type=pathlib.Path, default=DEFAULT_ENGINE)
    ap.add_argument("--coli", type=pathlib.Path, default=DEFAULT_COLI)
    ap.add_argument("--ollama-pid", type=int, default=49444)
    ap.add_argument("--expected-engine-sha", default=EXPECTED_HASH)
    ap.add_argument("--cap", default="8")
    ap.add_argument("--ctx", default="512")
    args = ap.parse_args()
    EV = args.evidence_dir
    EV.mkdir(parents=True, exist_ok=True)
    PORT, MODEL, ENGINE, COLI = args.port, args.model, args.engine, args.coli
    GGUF = pathlib.Path(str(MODEL).removesuffix(".colibri") + ".gguf")
    RESULT = {"criteria": {}, "evidence": {}, "args": vars(args) | {"evidence_dir": str(EV)}}
    for k in ("engine", "coli", "evidence_dir"):
        RESULT["args"][k] = str(RESULT["args"][k])

    def setcrit(name, ok, detail):
        RESULT["criteria"][name] = {"ok": bool(ok), "detail": detail}
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    def snap():
        out = {"epoch": time.time()}
        for name, cmd in (("memory_pressure", ["memory_pressure", "-Q"]),
                          ("vm_stat", ["vm_stat"]),
                          ("swapusage", ["sysctl", "vm.swapusage"])):
            _, text = sh(*cmd, timeout=10)
            out[name] = text.strip()
        _, text = sh("ps", "-o", "pid,rss,command", "-p", str(args.ollama_pid), timeout=10)
        out["ollama"] = text.strip()
        return out

    # ---- C1 ----
    eng_hash = sha(ENGINE)
    support = {n: sha(os.path.join(MODEL, n)) for n in
               ("config.json", "generation_config.json", "gguf.json",
                "tokenizer.json", "tokenizer_config.json")}
    support["gguf"] = sha(GGUF)
    RESULT["evidence"].update(engine_path=str(ENGINE), engine_sha256=eng_hash,
                              supporting_files_sha256=support,
                              configuration={"OMP_NUM_THREADS": "1", "Q36_KV": "f16",
                                             "--cap": args.cap, "--ctx": args.ctx,
                                             "--port": str(PORT)})
    setcrit("C1_engine_hash_and_config", eng_hash == args.expected_engine_sha,
            f"engine {eng_hash}; expected {args.expected_engine_sha}; support hashed")

    env = dict(os.environ)
    env.update(OMP_NUM_THREADS="1", Q36_KV="f16")
    log = open(EV / "serve.log", "wb")
    cmd = [str(COLI), "serve", "--model", str(MODEL), "--port", str(PORT),
           "--cap", args.cap, "--ctx", args.ctx]
    RESULT["evidence"]["launch_cmd"] = cmd
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=REPO)
    RESULT["evidence"]["launcher_pid"] = proc.pid
    (EV / "launch.pid").write_text(str(proc.pid))
    try:
        # ---- C2 ----
        deadline = time.time() + 120
        healthy = False
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                    if r.status == 200:
                        healthy = True
                        break
            except Exception:
                time.sleep(1)
        logtext = (EV / "serve.log").read_text(errors="replace")
        init_ok = "resident weights loaded in" in logtext and "RSS after load:" in logtext
        m = re.search(r"cache=(\d+)/layer bits=(\d+) ctx=(\d+)", logtext)
        RESULT["evidence"]["effective_configuration"] = m.group(0) if m else None
        RESULT["evidence"]["init_log_lines"] = [ln for ln in logtext.splitlines()
                                                if "resident weights loaded" in ln
                                                or "Phase-2 engine" in ln or "qwen35moe" in ln]
        setcrit("C2_model_init_and_health", healthy and init_ok,
                f"health_200={healthy}, init_log={init_ok}")
        if not (healthy and init_ok):
            return 1

        before = snap()
        (EV / "resources-before.json").write_text(json.dumps(before, indent=2))
        samples, stop_sampler = [], {"v": False}
        def sampler():
            while not stop_sampler["v"]:
                s = snap()
                _, ptxt = sh("pgrep", "-P", str(proc.pid), timeout=5)
                kids = []
                for pid in ptxt.split():
                    _, rss = sh("ps", "-o", "rss=", "-p", pid, timeout=5)
                    kids.append({"pid": pid, "rss_kb": rss.strip()})
                s["engine_children_rss"] = kids
                samples.append(s)
                time.sleep(0.4)
        import threading
        th = threading.Thread(target=sampler, daemon=True)
        th.start()

        # ---- C3/C4 ----
        body = {"model": "qwen3.6-colibri",
                "messages": [{"role": "user", "content": "Reply with exactly the single word: pong"}],
                "max_tokens": 4, "temperature": 0}
        req_bytes = json.dumps(body).encode()
        (EV / "request.json").write_text(json.dumps(body, indent=2))
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                     data=req_bytes,
                                     headers={"Content-Type": "application/json"},
                                     method="POST")
        http_code, resp_bytes, curl_exit = None, b"", 0
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                http_code, resp_bytes = r.status, r.read()
        except urllib.error.HTTPError as e:
            http_code, resp_bytes, curl_exit = e.code, e.read(), 1
        except Exception as e:
            curl_exit, resp_bytes = 1, str(e).encode()
        (EV / "response-body.txt").write_bytes(resp_bytes)
        (EV / "curl-meta.json").write_text(json.dumps(
            {"http_code": http_code, "exit_status": curl_exit}, indent=2))
        setcrit("C3_explicit_nonempty_request",
                bool(body["messages"][0]["content"]) and body["max_tokens"] >= 1 and curl_exit == 0,
                f"content={body['messages'][0]['content']!r}, max_tokens={body['max_tokens']}")

        parsed, content = None, ""
        try:
            parsed = json.loads(resp_bytes)
            content = parsed["choices"][0]["message"]["content"] or ""
        except Exception:
            pass
        (EV / "response.json").write_text(json.dumps(parsed, indent=2) if parsed else "")
        toks = (parsed.get("usage") or {}).get("completion_tokens") if parsed else None
        setcrit("C4_response_with_token",
                http_code == 200 and isinstance(content, str) and bool(content.strip())
                and (toks is None or toks >= 1),
                f"http={http_code}, content={content!r}, completion_tokens={toks}")
        RESULT["evidence"]["generation"] = {"http_code": http_code, "content": content,
                                            "completion_tokens": toks}

        # ---- C5 ----
        ev_ok = all((EV / f).exists() for f in
                    ("request.json", "response.json", "response-body.txt",
                     "curl-meta.json", "serve.log", "launch.pid"))
        setcrit("C5_evidence_captured", ev_ok, "request/response/http-meta/log/pid written")

        # ---- C6 ----
        stop_sampler["v"] = True
        th.join(timeout=10)
        (EV / "resources-during.jsonl").write_text("\n".join(json.dumps(s) for s in samples))
        after = snap()
        (EV / "resources-after.json").write_text(json.dumps(after, indent=2))
        def mp_free(t):
            mm = re.search(r"free percentage:\s*(\d+)%", t)
            return int(mm.group(1)) if mm else None
        bfree, afree = mp_free(before["memory_pressure"]), mp_free(after["memory_pressure"])
        during = [mp_free(s["memory_pressure"]) for s in samples]
        setcrit("C6_resources_before_during_after", len(samples) > 0 and None not in (bfree, afree),
                f"free% before={bfree}, during={during}, after={afree}, samples={len(samples)}")
        RESULT["evidence"]["resource_summary"] = {
            "free_pct_before": bfree, "free_pct_during": during, "free_pct_after": afree,
            "samples": len(samples), "swap_before": before["swapusage"],
            "swap_after": after["swapusage"]}
    finally:
        # ---- C7 (corrected parser) ----
        rc, stop_out = sh(str(COLI), "stop", "--port", str(PORT), timeout=90)
        (EV / "cleanup.log").write_text(stop_out)
        time.sleep(2)
        _, listeners = sh("lsof", "-nP", f"-iTCP:{PORT}", "-sTCP:LISTEN", timeout=10)
        no_listener = not listeners.strip()
        _, procs = sh("ps", "-axo", "pid,command", timeout=10)
        stale = [ln for ln in procs.splitlines()
                 if ("qwen36" in ln or "coli serve" in ln) and str(PORT) in ln]
        _, oproc = sh("ps", "-o", "pid,etime,command", "-p", str(args.ollama_pid), timeout=10)
        ollama_ok = str(args.ollama_pid) in oproc and "ollama serve" in oproc
        _, ops = sh("ollama", "ps", timeout=10)
        ollama_empty = not ollama_has_models(ops)
        cleanup_ok = no_listener and not stale and ollama_ok and ollama_empty
        (EV / "cleanup.json").write_text(json.dumps({
            "stop_exit": rc, "stop_output": stop_out, "no_listener": no_listener,
            "stale_processes": stale, "ollama_alive": ollama_ok,
            "ollama_no_model": ollama_empty}, indent=2))
        setcrit("C7_targeted_cleanup", cleanup_ok,
                f"coli stop rc={rc}, no_listener={no_listener}, stale={stale}, "
                f"ollama_alive={ollama_ok}, ollama_no_model={ollama_empty}")
    RESULT["pass"] = all(c["ok"] for c in RESULT["criteria"].values())
    (EV / "probe-result.json").write_text(json.dumps(RESULT, indent=2))
    print(f"\nPROBE {'PASS' if RESULT['pass'] else 'FAIL'}", flush=True)
    return 0 if RESULT["pass"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"probe failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
