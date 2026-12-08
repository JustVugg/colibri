#!/usr/bin/env python3
"""tok_spm.h against Hugging Face `tokenizers` on a real tokenizer.json.

    python3 tools/check_tok_spm.py --tokenizer /path/to/Ergo/tokenizer.json

Needs the `tokenizers` package (maintainer-run, like the oracles); builds
tools/tok_spm_driver.c with the system cc. Every string must encode to the
same ids, and decoding them must give what `tokenizers` decodes them to -- the
string itself, except where two strings share their ids ("▁already▁marked"
encodes as " already marked" does, so neither decoder can give it back).
"""
import argparse, json, os, subprocess, sys, tempfile

CORPUS = [
    "Hello, world!", " leading space", "trailing space ", "two  spaces   three", "",
    "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
    "Tabs\tand\r\nwindows lines", "Ünïcödé façade naïve café", "日本語のテキストです。中文也可以。",
    "emoji 🤖🧪🔥 and a rare one 𓂀", "<ctrl0>User<ctrl100>\nAssistant<ctrl0>", "<bos>text<eos>",
    "numbers 1234567890 3.14159 1e-12 0x7f", "URLs https://example.com/a?b=c&d=e#f",
    "Mixed: Привет мир, γειά σου κόσμε, مرحبا بالعالم", "a" * 300, "▁already▁marked",
    "zero​width and  nbsp", "<0x41> literal byte token text", "x\n\n\n\ny",
    "<start_of_turn>user\nhi<end_of_turn>", "<mask> fill <mask>", "a\n\nb\n\n\nc", "        eight spaces",
    "System<ctrl0>You are Ergo.<ctrl100>\nUser<ctrl0>2+2?<ctrl100>\nAssistant<ctrl0>",
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    args = ap.parse_args()
    from tokenizers import Tokenizer
    hf = Tokenizer.from_file(args.tokenizer)
    here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as tmp:
        exe = os.path.join(tmp, "driver")
        subprocess.run(["cc", "-O2", "-o", exe, os.path.join(here, "tok_spm_driver.c")], check=True)
        out = subprocess.run([exe, args.tokenizer], input="".join(json.dumps(s) + "\n" for s in CORPUS),
                             capture_output=True, text=True, check=True).stdout.splitlines()
    bad = 0
    for s, line in zip(CORPUS, out):
        got = json.loads(line)
        want = hf.encode(s, add_special_tokens=False).ids
        ours = bytes.fromhex(got["decoded"]).decode("utf-8", errors="replace")
        theirs = hf.decode(want, skip_special_tokens=False)
        if got["ids"] != want or ours != theirs:
            bad += 1
            print(f"FAIL {s[:40]!r}: ours {got['ids'][:16]} -> {ours[:40]!r} vs hf {want[:16]} -> {theirs[:40]!r}")
        elif not got["roundtrip"]:
            print(f"note {s[:40]!r}: decodes to {ours[:40]!r} in both, not the string itself")
    print(f"{len(CORPUS) - bad}/{len(CORPUS)} strings identical to tokenizers")
    return 1 if bad else 0

if __name__ == "__main__":
    sys.exit(main())
