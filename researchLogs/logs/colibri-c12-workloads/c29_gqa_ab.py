#!/usr/bin/env python3
"""One deterministic long-context C29 A/B request; append an evidence row."""
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

here = Path(__file__).resolve().parent
prompt = (here / "c23_eval_doc.txt").read_text() * 4 + (
    "\n\nExplain the queue-via-two-stacks invariant, prove amortized O(1) "
    "operations, and give a concise worked example. Continue in detail."
)
body = {"model": "qwen3.6-colibri", "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 128, "temperature": 0, "stream": False}
request = urllib.request.Request(
    "http://127.0.0.1:8001/v1/chat/completions", data=json.dumps(body).encode(),
    headers={"Authorization": "Bearer -4Jc6egKcHmI-1okTj4_MUWOU4etmppT8LLG-wxzUBk",
             "Content-Type": "application/json"})
started = time.monotonic()
with urllib.request.urlopen(request, timeout=14400) as response:
    payload = json.loads(response.read())
text = payload["choices"][0]["message"]["content"]
row = {"tag": sys.argv[1], "sha256": hashlib.sha256(text.encode()).hexdigest(),
       "elapsed_client_s": time.monotonic() - started, "timings": payload.get("timings", {}),
       "usage": payload.get("usage", {})}
with (here / "phaseC29_gqa_ab.jsonl").open("a") as out:
    out.write(json.dumps(row) + "\n")
print(json.dumps(row, sort_keys=True))
