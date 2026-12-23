"""`colibri connect [APP]`: the settings an app needs to use the model `colibri launch` serves.

Without APP it lists the apps and what each needs. With APP it prints that app's settings (the key masked unless
--show-key); --write writes them into the app's own file after asking, a copy of the file it replaces kept beside it
(NAME.colibri-backup-TIME); --check sends one prompt and one tool call the way that app does and says whether each
worked. The address, the key and the model's name come from the running launch, or from --url, --key, --model.
"""
import argparse
import json
import os
import re
import shlex
import sys
import time
import urllib.error
import urllib.request

HOME = os.path.expanduser("~")


class ConnectError(RuntimeError):
    pass


def _toml_str(s):
    return json.dumps(s)


def server_facts(a):
    """(url without /v1, key, model id, context) of the running launch, overridden by the flags."""
    import setup_flow
    cfg = setup_flow.load_config() or {}
    launch = cfg.get("launch") or {}
    port = cfg.get("port") or 8000
    url = (a.url or f"http://127.0.0.1:{port}").rstrip("/")
    url = re.sub(r"/v1$", "", url)
    key = a.key or (os.environ.get(a.key_env) if a.key_env else None) or launch.get("api_key") \
        or (cfg.get("env") or {}).get("COLI_API_KEY")
    model = a.model
    if not model:
        try:
            req = urllib.request.Request(url + "/v1/models", headers={"Authorization": f"Bearer {key}"} if key else {})
            with urllib.request.urlopen(req, timeout=5) as r:
                data = json.loads(r.read().decode("utf-8")).get("data") or []
            model = data[0]["id"] if data else None
        except (OSError, ValueError, KeyError, IndexError):
            model = None
    model = model or (cfg.get("model") or {}).get("id") or "colibri"
    ctx = a.context or launch.get("context") or cfg.get("ctx") or 32768
    return url, key, model, int(ctx)


def mask(key, show):
    if not key:
        return "(none: any text works)"
    return key if show else key[:10] + "…" + key[-4:]


# ---------------------------------------------------------------- the apps

def _merge_json(path, update):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        data = {}
    except ValueError as error:
        raise ConnectError(f"{path} is not JSON ({error}): fix it or move it away first")
    update(data)
    return json.dumps(data, indent=2) + "\n"


def opencode(url, key, model, ctx):
    path = os.path.join(HOME, ".config", "opencode", "opencode.json")

    def update(d):
        d.setdefault("$schema", "https://opencode.ai/config.json")
        prov = d.setdefault("provider", {})
        prov["colibri"] = {"npm": "@ai-sdk/openai-compatible", "name": "colibri",
                           "options": {"baseURL": url + "/v1", "apiKey": key or "colibri"},
                           "models": {model: {"name": f"{model} (colibri)",
                                              "limit": {"context": ctx, "output": min(32768, ctx // 2)}}}}
        d["model"] = f"colibri/{model}"
    return {"files": {path: _merge_json(path, update)},
            "run": "opencode", "note": "the provider \"colibri\" is added and made the default model; others are kept"}


def pi(url, key, model, ctx):
    models = os.path.join(HOME, ".pi", "agent", "models.json")
    settings = os.path.join(HOME, ".pi", "agent", "settings.json")

    def up_models(d):
        d.setdefault("providers", {})["colibri"] = {
            "baseUrl": url + "/v1", "api": "openai-completions", "apiKey": key or "colibri",
            "models": [{"id": model, "name": f"{model} (colibri)", "contextWindow": ctx,
                        "maxTokens": min(32768, ctx // 2)}]}

    def up_settings(d):
        d["defaultProvider"] = "colibri"
        d["defaultModel"] = model
    return {"files": {models: _merge_json(models, up_models), settings: _merge_json(settings, up_settings)},
            "run": "pi", "note": "the provider \"colibri\" is added and made the default; others are kept"}


def claude_code(url, key, model, ctx):
    env = {"ANTHROPIC_BASE_URL": url, "ANTHROPIC_AUTH_TOKEN": key or "colibri", "ANTHROPIC_MODEL": model,
           "ANTHROPIC_SMALL_FAST_MODEL": model, "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}
    if os.name == "nt":
        path = os.path.join(_bin_dir(), "claude-colibri.cmd")
        body = "@echo off\r\n" + "".join(f"set \"{k}={v}\"\r\n" for k, v in env.items()) + "claude %*\r\n"
    else:
        path = os.path.join(_bin_dir(), "claude-colibri")
        body = "#!/bin/sh\n" + "".join(f"export {k}={shlex.quote(v)}\n" for k, v in env.items()) + 'exec claude "$@"\n'
    return {"files": {path: body}, "env": env, "run": "claude-colibri",
            "note": "a command of its own (claude-colibri): your usual `claude` is not changed"}


def codex(url, key, model, ctx):
    path = os.path.join(HOME, ".codex", "config.toml")
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except FileNotFoundError:
        text = ""
    text = re.sub(r"(?ms)^\[model_providers\.colibri\]\n.*?(?=^\[|\Z)", "", text)
    text = re.sub(r"(?ms)^\[profiles\.colibri\]\n.*?(?=^\[|\Z)", "", text).rstrip()
    block = (f"\n\n[model_providers.colibri]\nname = \"colibri\"\nbase_url = {_toml_str(url + '/v1')}\n"
             f"env_key = \"COLIBRI_API_KEY\"\nwire_api = \"chat\"\n\n"
             f"[profiles.colibri]\nmodel = {_toml_str(model)}\nmodel_provider = \"colibri\"\n"
             f"model_context_window = {ctx}\n")
    return {"files": {path: (text + block).lstrip()}, "env": {"COLIBRI_API_KEY": key or "colibri"},
            "run": "codex --profile colibri",
            "note": "a profile of its own (codex --profile colibri); set COLIBRI_API_KEY in the shell that runs it"}


def aider(url, key, model, ctx):
    path = os.path.join(HOME, ".aider.conf.yml")
    try:
        with open(path, encoding="utf-8") as f:
            lines = [l for l in f.read().splitlines() if not re.match(r"^(openai-api-base|openai-api-key|model):", l)]
    except FileNotFoundError:
        lines = []
    lines += [f"openai-api-base: {url}/v1", f"openai-api-key: {key or 'colibri'}", f"model: openai/{model}"]
    return {"files": {path: "\n".join(lines) + "\n"}, "run": "aider", "note": "aider's own settings file"}


def cline(url, key, model, ctx):
    return {"files": {}, "run": "VS Code: Cline",
            "steps": ["Cline's settings: API Provider \"OpenAI Compatible\"",
                      f"Base URL: {url}/v1", "API Key: the key below", f"Model ID: {model}",
                      f"Context window: {ctx}"],
            "note": "Cline keeps its settings in VS Code: they are entered there"}


def continue_dev(url, key, model, ctx):
    path = os.path.join(HOME, ".continue", "config.yaml")
    exists = os.path.exists(path)
    body = (f"name: colibri\nversion: 1.0.0\nschema: v1\nmodels:\n  - name: {model} (colibri)\n    provider: openai\n"
            f"    model: {model}\n    apiBase: {url}/v1\n    apiKey: {key or 'colibri'}\n"
            f"    defaultCompletionOptions:\n      contextLength: {ctx}\n    roles: [chat, edit, apply]\n")
    if exists:
        return {"files": {}, "run": "VS Code: Continue",
                "steps": ["add this model to ~/.continue/config.yaml:"] + body.splitlines()[3:],
                "note": "your config.yaml exists: the model is printed to add, not written"}
    return {"files": {path: body}, "run": "VS Code: Continue", "note": "a new config.yaml with this model"}


def openai_sdk(url, key, model, ctx):
    return {"files": {}, "env": {"OPENAI_BASE_URL": url + "/v1", "OPENAI_API_KEY": key or "colibri"},
            "run": f"any OpenAI client, model \"{model}\"",
            "note": "the environment the OpenAI SDKs and most tools read"}


APPS = {
    "opencode": (opencode, "openai", "opencode, the terminal coding agent"),
    "pi": (pi, "openai", "pi, the terminal coding agent"),
    "claude-code": (claude_code, "anthropic", "Claude Code, through colibri's /v1/messages"),
    "codex": (codex, "openai", "Codex CLI, a profile of its own (chat API)"),
    "aider": (aider, "openai", "aider"),
    "cline": (cline, "openai", "Cline in VS Code"),
    "continue": (continue_dev, "openai", "Continue in VS Code"),
    "openai": (openai_sdk, "openai", "the OpenAI SDKs and tools that read OPENAI_BASE_URL"),
}


def _bin_dir():
    """Where the colibri command lives: claude-colibri goes beside it, on the PATH the install script set."""
    if os.name == "nt":
        import setup_flow
        return os.path.join(setup_flow.setup_home(), "bin")
    return os.path.join(HOME, ".local", "bin")


# ---------------------------------------------------------------- check

def _post(url, path, key, body, anthropic=False):
    headers = {"Content-Type": "application/json"}
    if anthropic:
        headers.update({"x-api-key": key or "colibri", "anthropic-version": "2023-06-01"})
    elif key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode("utf-8"))


def check(app, url, key, model, out=print):
    """One prompt and one tool call the way `app` sends them; True when both worked."""
    kind = APPS[app][1]
    tool = {"name": "get_weather", "description": "the weather in a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}
    ok = True
    try:
        t = time.time()
        if kind == "anthropic":
            r = _post(url, "/v1/messages", key, {"model": model, "max_tokens": 64,
                                                 "messages": [{"role": "user", "content": "Say hello in three words."}]},
                      anthropic=True)
            text = "".join(b.get("text", "") for b in r.get("content") or [])
        else:
            r = _post(url, "/v1/chat/completions", key, {"model": model, "max_tokens": 64,
                                                         "messages": [{"role": "user", "content": "Say hello in three words."}]})
            text = r["choices"][0]["message"].get("content") or ""
        out(f"  prompt:    {'ok' if text.strip() else 'EMPTY'}  ({time.time() - t:.1f} s) {text.strip()[:60]!r}")
        ok &= bool(text.strip())
    except (OSError, ValueError, KeyError, urllib.error.HTTPError) as error:
        out(f"  prompt:    FAILED ({error})")
        return False
    try:
        t = time.time()
        ask = "What is the weather in Rome? Use the tool."
        if kind == "anthropic":
            r = _post(url, "/v1/messages", key, {"model": model, "max_tokens": 256,
                                                 "tools": [{"name": tool["name"], "description": tool["description"],
                                                            "input_schema": tool["parameters"]}],
                                                 "messages": [{"role": "user", "content": ask}]}, anthropic=True)
            calls = [b for b in r.get("content") or [] if b.get("type") == "tool_use"]
            args = calls[0].get("input") if calls else None
        else:
            r = _post(url, "/v1/chat/completions", key, {"model": model, "max_tokens": 256,
                                                         "tools": [{"type": "function", "function": tool}],
                                                         "messages": [{"role": "user", "content": ask}]})
            calls = r["choices"][0]["message"].get("tool_calls") or []
            args = json.loads(calls[0]["function"]["arguments"]) if calls else None
        good = bool(calls) and isinstance(args, dict) and "rome" in str(args.get("city", "")).lower()
        out(f"  tool call: {'ok' if good else 'NOT MADE'}  ({time.time() - t:.1f} s) {args}")
        ok &= good
    except (OSError, ValueError, KeyError, urllib.error.HTTPError) as error:
        out(f"  tool call: FAILED ({error})")
        ok = False
    return ok


# ---------------------------------------------------------------- the command

def add_parser(sub):
    c = sub.add_parser("connect", help="the settings an app needs to use the running model (print, --write, --check)",
                       description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                       epilog="apps: " + ", ".join(APPS) + "\nexamples:\n  colibri connect\n  colibri connect opencode --write\n"
                              "  colibri connect claude-code --check")
    c.add_argument("app", nargs="?", help=", ".join(APPS))
    c.add_argument("--url", help="the server (default: the running launch's)")
    c.add_argument("--key", help="the API key (default: the running launch's)")
    c.add_argument("--key-env", metavar="NAME", help="read the key from this environment variable")
    c.add_argument("--model", help="the model's name as the server reports it (default: asked from the server)")
    c.add_argument("--context", type=int, help="the context to tell the app (default: the launch's, else 32768)")
    c.add_argument("--write", action="store_true", help="write the app's file(s), after asking; a replaced file is kept")
    c.add_argument("--dry-run", action="store_true", help="with --write: show what would be written, change nothing")
    c.add_argument("--yes", action="store_true", help="do not ask before --write")
    c.add_argument("--check", action="store_true", help="send one prompt and one tool call the way the app does")
    c.add_argument("--show-key", action="store_true", help="print the key instead of a masked one")
    c.add_argument("--output", choices=("human", "json"), default="human")
    return c


def write_files(app, spec, out=print, dry_run=False, ask=None):
    """`spec`'s files written (an app's settings), each file it replaces kept beside it as
    NAME.colibri-backup-TIME; ask(path) -> False skips one. The paths written."""
    files = spec.get("files") or {}
    written = []
    if not files:
        out("  nothing to write for this app: the settings above are entered in it")
        return written
    for path, body in files.items():
        old = None
        try:
            with open(path, encoding="utf-8") as f:
                old = f.read()
        except FileNotFoundError:
            pass
        if old == body:
            out(f"  {path}: unchanged")
            continue
        if dry_run:
            out(f"  would write {path}" + (" (the old one kept as a backup)" if old is not None else ""))
            continue
        if ask is not None and not ask(path):
            out("  not written")
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if old is not None:
            backup = f"{path}.colibri-backup-{time.strftime('%Y%m%d-%H%M%S')}"
            with open(backup, "w", encoding="utf-8") as f:
                f.write(old)
            out(f"  kept the old one: {backup}")
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(body)
        if path.endswith("claude-colibri"):
            os.chmod(path, 0o700)
        out(f"  wrote {path}")
        written.append(path)
    if app == "claude-code" and _bin_dir() not in os.environ.get("PATH", "").split(os.pathsep):
        out(f"  ({_bin_dir()} is not on your PATH: run it by its full name, or add the folder)")
    return written


def run(a):
    try:
        return main(a)
    except ConnectError as error:
        print(f"colibri connect: {error}", file=sys.stderr)
        return 2


def main(a):
    url, key, model, ctx = server_facts(a)
    if not a.app:
        if a.output == "json":
            print(json.dumps({"url": url, "model": model, "apps": {k: v[2] for k, v in APPS.items()}}, indent=1))
            return 0
        print(f"colibri at {url}/v1, model \"{model}\", key {mask(key, a.show_key)}\n")
        for name, (_, _, words) in APPS.items():
            print(f"  colibri connect {name:<12} {words}")
        print("\n  add --write to write an app's settings, --check to try it")
        return 0
    if a.app not in APPS:
        import difflib
        near = difflib.get_close_matches(a.app, list(APPS), n=1)
        raise ConnectError(f"no app {a.app!r}" + (f"; did you mean {near[0]}?" if near else f" (apps: {', '.join(APPS)})"))
    spec = APPS[a.app][0](url, key, model, ctx)
    if a.output == "json":
        print(json.dumps({"app": a.app, "url": url, "model": model, "files": list(spec.get("files", {})),
                          "env": {k: (v if a.show_key or "KEY" not in k and "TOKEN" not in k else mask(v, False))
                                  for k, v in (spec.get("env") or {}).items()},
                          "run": spec.get("run")}, indent=1))
    else:
        print(f"{APPS[a.app][2]}: colibri at {url}/v1, model \"{model}\", context {ctx}")
        print(f"  key: {mask(key, a.show_key)}")
        for step in spec.get("steps") or []:
            print(f"  {step}")
        for k, v in (spec.get("env") or {}).items():
            shown = v if a.show_key or ("KEY" not in k and "TOKEN" not in k) else mask(v, False)
            print(f"  {'set' if os.name == 'nt' else 'export'} {k}={shown}")
        for path in spec.get("files") or {}:
            print(f"  file: {path}")
        print(f"  then: {spec.get('run')}    ({spec.get('note')})")
    if a.write:
        ask = None
        if not a.yes and sys.stdin.isatty():
            def ask(path):
                return input(f"  write {path}? [y/N] ").strip().lower() in ("y", "yes")
        write_files(a.app, spec, dry_run=a.dry_run, ask=ask)
    if a.check:
        print(f"\nchecking the way {a.app} talks to colibri:")
        return 0 if check(a.app, url, key, model) else 1
    return 0
