#!/usr/bin/env python3
"""Offline validator evidence on the model-free capture fixture; no model/backend."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(sys.argv[1])
DEST = Path(sys.argv[2])
CLI = REPO / "c/tools/c30e_e1_qual_capture.py"
FIXTURE = REPO / "c/tests/test_c30e_e1_qual_capture.c"
HEADER_SIZE = 24


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cli(*args):
    r = subprocess.run([sys.executable, str(CLI), *map(str, args)],
                       capture_output=True, text=True, timeout=30)
    return {"rc": r.returncode,
            "json": json.loads(r.stdout) if r.stdout.strip() else None,
            "stderr": r.stderr.strip()}


def run_fixture(exe, dest):
    env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
           "C30E_QUAL_CAPTURE": str(dest), "C30E_QUAL_END": "2"}
    return subprocess.run([str(exe)], env=env, capture_output=True,
                          text=True, timeout=30).returncode


spec = dict(end=2, layers=2, attention_layers=[1], routed_layers=[0, 1],
            rows=2, logit_rows=1, topk=2, kv_heads=1, head_dim=2,
            kv_bytes=2, rec_cells=2, conv_cells=2, vocab=3, experts=4)
(DEST / "spec.json").write_text(json.dumps(spec))
exe = DEST / "fixture"
subprocess.run(["clang", "-O0", str(FIXTURE), "-o", str(exe)], check=True, timeout=30)

out = {"fixture_binary_sha256": sha(exe)}
first, second = DEST / "capture.bin", DEST / "second.bin"
out["first_write_rc"] = run_fixture(exe, first)
out["exclusive_rewrite_rc"] = run_fixture(exe, first)
out["second_write_rc"] = run_fixture(exe, second)
out["capture_sha256"] = sha(first)
out["preflight_third"] = cli("--spec", DEST / "spec.json",
                             "--preflight-output", DEST / "third.bin")
out["validate_first"] = cli("--capture", first, "--spec", DEST / "spec.json")
out["validate_second"] = cli("--capture", second, "--spec", DEST / "spec.json")
out["compare_distinct"] = cli("--capture", first, "--compare", second,
                              "--spec", DEST / "spec.json")
out["compare_same"] = cli("--capture", first, "--compare", first,
                          "--spec", DEST / "spec.json")
changed = bytearray(second.read_bytes())
changed[-HEADER_SIZE - 4] ^= 1
second.write_bytes(changed)
out["altered_sha256"] = sha(second)
out["validate_altered"] = cli("--capture", second, "--spec", DEST / "spec.json")
out["compare_altered"] = cli("--capture", first, "--compare", second,
                             "--spec", DEST / "spec.json")
print(json.dumps(out, sort_keys=True))
