"""Build tests/tok_spm_tiny.json and tests/tok_spm_cases.txt.

A SentencePiece-style BPE shaped as Amazon Ergo's tokenizer.json: a Replace normalizer
(" " -> U+2581), no pre_tokenizer (a span between added tokens is one word), merges over
characters, byte_fallback with the 256 <0xXX> tokens, and two kinds of added tokens:
normalized:false control tokens (<ctrl0>, <ctrl100>, ...) matched on the raw text and
normalized:true ones (runs of U+2581, of newlines and tabs, HTML tags) matched after the
normalizer. Trained with `tokenizers` on a few multilingual sentences (no model download);
for each case the ids HF produces. tests/test_tok_spm.c holds tok.h to those ids.

  python3 tools/make_spm_tok_fixture.py
"""
import json
from pathlib import Path

from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, trainers

HERE = Path(__file__).resolve().parent.parent

TRAIN = [
    "The capital of Italy is Rome. The capital of France is Paris.",
    "Ciao! Qual è la capitale d'Italia, e perché? Perché è bella.",
    "Привет, как дела? Это тест. Ещё раз и ещё раз.",
    "def f(x):\n    return x**2 + 1  # comment\n\tif (a && b) { return a->b[i]; }\n",
    "Il était une fois, dans un pays lointain, une reine et un roi.",
    "Die Hauptstadt von Deutschland ist Berlin; München liegt im Süden.",
    "1234567890 3.14159 1e-12 0xFF 1,234,567 (1956) 50% off",
    "<b>bold</b> and <i>italic</i> text, <table><tr><td>cell</td></tr></table>",
]
CONTROL = ["<pad>", "<eos>", "<bos>", "<unk>", "<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl100>"]
NORMALIZED = ["\u2581\u2581", "\u2581\u2581\u2581", "\u2581\u2581\u2581\u2581", "\n\n", "\n\n\n", "\t\t",
              "<b>", "</b>", "<table>", "</table>"]

CASES = TRAIN + [
    "Hello world", "  leading spaces", "trailing spaces   ", "a  b   c    d     e", "a\tb\t\tc",
    "line\nnext\n\nafter two\n\n\nthree", "<ctrl0>User<ctrl0>hi<ctrl100>\nAssistant<ctrl0><ctrl2>ok",
    "<bos>start", "x<b>y</b>z", "<table>", "<tablet>", "日本語のテキスト", "中文混合 text", "emoji 😀🚀 ok",
    "ñ ü ß ø é à", "control \x01 and \x7f bytes", "Rome Rome Rome Rome",
    "capitale capitale d'Italia", "", " ", "  ", "\n", "\t", "a", "ab", "the the the",
    "return x**2 + 1", "if (a && b)", "<ctrl1>thinking<ctrl2>answer<eos>", "Paris." * 40,
]


def build():
    tok = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=True))
    tok.normalizer = normalizers.Replace(" ", "\u2581")
    tok.pre_tokenizer = None
    tok.decoder = decoders.Sequence([decoders.Replace("\u2581", " "), decoders.ByteFallback(), decoders.Fuse()])
    trainer = trainers.BpeTrainer(vocab_size=700, special_tokens=[], show_progress=False)
    tok.train_from_iterator(TRAIN, trainer=trainer)
    data = json.loads(tok.to_str())
    vocab = data["model"]["vocab"]
    # the specials first, then the byte tokens, then the trained pieces (Ergo's order)
    order = CONTROL + [f"<0x{b:02X}>" for b in range(256)] + [p for p in sorted(vocab, key=vocab.get)
                                                             if p not in CONTROL]
    data["model"]["vocab"] = {p: i for i, p in enumerate(order)}
    data["model"]["byte_fallback"] = True
    data["model"]["fuse_unk"] = True
    data["added_tokens"] = []
    tok = Tokenizer.from_str(json.dumps(data))
    tok.add_special_tokens([AddedToken(t, normalized=False, special=True) for t in CONTROL])
    tok.add_tokens([AddedToken(t, normalized=True, special=False) for t in NORMALIZED])
    return tok


def main():
    tok = build()
    (HERE / "tests" / "tok_spm_tiny.json").write_text(tok.to_str())
    lines = []
    for text in CASES:
        ids = tok.encode(text, add_special_tokens=False).ids
        if tok.decode(ids, skip_special_tokens=False) != text:
            raise SystemExit(f"HF does not round-trip {text!r}: choose another case")
        esc = text.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")
        esc = esc.replace("\x01", "\\x01").replace("\x7f", "\\x7f")
        lines.append(esc + "\t" + ",".join(map(str, ids)))
    (HERE / "tests" / "tok_spm_cases.txt").write_text("\n".join(lines) + "\n")
    print(f"tok_spm_tiny.json: {tok.get_vocab_size()} ids; {len(lines)} cases")


if __name__ == "__main__":
    main()
