#!/usr/bin/env python3
"""Cold 10.9K-token context followed by a sustained decode window."""
import hashlib
import json
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
doc = (HERE / "c23_eval_doc.txt").read_text()
prompt = (doc + "\n\n---\n\n") * 2 + (
    "\n\nNow write a detailed explanation of implementing a queue using two "
    "stacks. Explain the invariant, enqueue and dequeue algorithms, amortized "
    "complexity, and a worked example. Be thorough and continue the explanation."
)
body = {
    "model": "qwen3.6-colibri",
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": 128,
    "temperature": 0,
    "stream": False,
}
key = "-4Jc6egKcHmI-1okTj4_MUWOU4etmppT8LLG-wxzUBk"
req = urllib.request.Request(
    "http://127.0.0.1:8001/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
)
start = time.monotonic()
with urllib.request.urlopen(req, timeout=14400) as response:
    payload = json.loads(response.read())
elapsed = time.monotonic() - start
text = payload["choices"][0]["message"]["content"]
row = {
    "sha256": hashlib.sha256(text.encode()).hexdigest(),
    "elapsed_client_s": elapsed,
    "timings": payload.get("timings", {}),
    "usage": payload.get("usage", {}),
    "answer": text,
}
(HERE / "phaseC26_iq2_longdecode_profile.json").write_text(
    json.dumps(row, indent=2) + "\n"
)
print(json.dumps(row, indent=2))
