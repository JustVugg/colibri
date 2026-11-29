#!/usr/bin/env python3
"""Offline C30b qualification gate; never starts or contacts serving."""
import ast
from pathlib import Path

root = Path(__file__).resolve().parents[3]
engine = (root / "c/qwen36.c").read_text()
gateway = (root / "c/openai_server.py").read_text()
launch = (Path(__file__).with_name("c30_worker_topology_launch.sh")).read_text()

needed = (
    "Q36_EXEC_PROFILE", "exec_profile=1", '"pre_moe"', '"dec_moe_gu"',
    '"dec_moe_down"', '"dec_attn"', "exec-profile",
)
missing = [s for s in needed if s not in engine]
if missing:
    raise SystemExit(f"engine C30b fields missing: {missing}")
if 'key.startswith("exec_")' not in gateway:
    raise SystemExit("gateway does not preserve exec_* timing fields")
if 'Q36_EXEC_PROFILE="$EXEC_PROFILE"' not in launch:
    raise SystemExit("launcher does not pass Q36_EXEC_PROFILE to the server")
ast.parse((Path(__file__).with_name("c30_worker_probe.py")).read_text())
print("C30b offline preflight PASS: instrumentation, gateway schema, launcher propagation")
