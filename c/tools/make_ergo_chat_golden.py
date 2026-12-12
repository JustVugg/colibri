#!/usr/bin/env python3
"""Record renders of Amazon Ergo's chat template for tests/test_ergo_chat_template.py.

The gateway renders Ergo's prompts by hand (render_chat_ergo); a hand copy can drift from
the template without anyone noticing, because the model answers anyway. This renders a set
of conversations with the release's chat_template.jinja (Amazon-FMR/Ergo, the sha256 below)
the way transformers' apply_chat_template does, and writes them to
tests/fixtures/ergo_chat_golden.json; the test holds render_chat_ergo to them byte for
byte. Maintainer tool: run it when the template changes.

  python3 tools/make_ergo_chat_golden.py --template <model dir>/chat_template.jinja
"""
import argparse
import hashlib
import json
from pathlib import Path

import jinja2
import jinja2.sandbox

HERE = Path(__file__).resolve().parent.parent
TEMPLATE_SHA256 = None   # filled from the file it reads, written into the golden

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Il meteo di una citta'",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}
SEARCH = {"type": "function", "function": {"name": "search", "parameters": {"properties": {
    "query": {"type": "string"}}}}}
NOW = {"type": "function", "function": {"name": "now", "description": "the time"}}
TYPED = {"type": "function", "function": {"name": "typed", "parameters": {"type": "object"}}}

CALLS = [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Roma", "days": 2}}},
         {"id": "c2", "type": "function", "function": {"name": "search", "arguments": {"query": "Roma"}}}]

CASES = {
    "one user turn": {"messages": [{"role": "user", "content": "ciao"}]},
    "system and user": {"messages": [{"role": "system", "content": "Sei conciso."},
                                     {"role": "user", "content": "capitale della Francia?"}]},
    "developer is a system turn": {"messages": [{"role": "developer", "content": "Rispondi in inglese."},
                                                {"role": "user", "content": "ciao"}]},
    "history with an answer": {"messages": [{"role": "user", "content": "1+1?"},
                                            {"role": "assistant", "content": "2"},
                                            {"role": "user", "content": "e 2+2?"}]},
    "history with reasoning": {"messages": [{"role": "user", "content": "1+1?"},
                                            {"role": "assistant", "content": "2", "reasoning_content": "uno piu' uno"},
                                            {"role": "user", "content": "e 2+2?"}]},
    "text parts": {"messages": [{"role": "user", "content": [{"type": "text", "text": "prima "},
                                                             {"type": "text", "text": "seconda"}]}]},
    "tools after a system turn": {"tools": [WEATHER, SEARCH],
                                  "messages": [{"role": "system", "content": "Usa gli strumenti."},
                                               {"role": "user", "content": "meteo a Roma?"}]},
    "tools after the default system turn": {"tools": [WEATHER, NOW, TYPED],
                                            "messages": [{"role": "user", "content": "che ore sono?"}]},
    "calls and their results out of order": {"tools": [WEATHER, SEARCH], "messages": [
        {"role": "user", "content": "meteo e notizie di Roma"},
        {"role": "assistant", "content": "", "reasoning_content": "due strumenti", "tool_calls": CALLS},
        {"role": "tool", "tool_call_id": "c2", "content": "notizie"},
        {"role": "tool", "tool_call_id": "zz", "content": "senza chiamata"},
        {"role": "tool", "tool_call_id": "c1", "content": "sole"},
        {"role": "user", "content": "grazie"}]},
    "a call with its arguments as a string": {"tools": [WEATHER], "messages": [
        {"role": "user", "content": "meteo?"},
        {"role": "assistant", "content": "vediamo", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Milano\"}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "pioggia"}]},
    "a tool turn on its own": {"messages": [{"role": "user", "content": "x"},
                                            {"role": "tool", "content": "orfano"}]},
    "multilingual": {"messages": [{"role": "user", "content": "日本語 и русский, ñ ü 😀"}]},
}


def render(template, case, add_generation_prompt=True, enable_thinking=None):
    env = jinja2.sandbox.ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    kwargs = {"messages": case["messages"], "add_generation_prompt": add_generation_prompt}
    if case.get("tools"):
        kwargs["tools"] = case["tools"]
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    return env.from_string(template).render(**kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--template", required=True)
    args = parser.parse_args()
    raw = Path(args.template).read_bytes()
    template = raw.decode("utf-8")
    golden = {"template_sha256": hashlib.sha256(raw).hexdigest(), "cases": {}}
    for name, case in CASES.items():
        for thinking in (None, False):
            key = name + (" / thinking off" if thinking is False else "")
            golden["cases"][key] = {"case": case, "enable_thinking": thinking, "add_generation_prompt": True,
                                    "prompt": render(template, case, True, thinking)}
    # a trailing assistant turn without the cue: the past-turn render
    case = {"messages": [{"role": "user", "content": "scrivi"},
                         {"role": "assistant", "content": "C'era una volta", "reasoning_content": "una fiaba"}]}
    golden["cases"]["open assistant turn"] = {"case": case, "enable_thinking": None, "add_generation_prompt": False,
                                             "prompt": render(template, case, False)}
    out = HERE / "tests" / "fixtures" / "ergo_chat_golden.json"
    out.write_text(json.dumps(golden, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{out}: {len(golden['cases'])} renders, template sha256 {golden['template_sha256'][:12]}")


if __name__ == "__main__":
    main()
