#!/usr/bin/env python3
"""The desktop app's control: what the terminal's `colibri launch` does, for the page, on this machine.

ui/server.py answers /app/... with it, only to this page on this machine (like /models/ and /agents). It drives
c/launch.py, so the window does what `colibri launch` does without a terminal: the same rows of models (the catalog,
every GGUF version of each supported model, any GGUF on the Hub whose architecture an engine runs, model files you
already have), the same choices (folder, context, pictures, parallel requests, access, port, key, preset) and the
same launch, stage by stage: the engine package for this computer, the model's download, the settings, the backends
measured against each other, the server, the access. Standard library only.

    GET  /app/state                   the setup, the server, its addresses and key, the launch in progress
    GET  /app/machine                 this computer, as the Start screen says it
    GET  /app/models?q=TEXT           the Model screen's rows (q: the search)
    GET  /app/versions?source=KEY     a GGUF model's versions, each judged on this computer
    GET  /app/hub?q=TEXT              the Hub's GGUF repositories for TEXT
    POST /app/hub {repo}              that repository as a model (its architecture read from the file's header)
    POST /app/plan {choice}           what the choice needs: size, folder and its free space, contexts, pictures
    POST /app/launch {choice}         the launch, in the background; GET /app/job follows it
    POST /app/job/cancel              stops it (a download resumes where it stopped)
    POST /app/start                   starts the set-up model as it is (a setup made without this app's choices)
    POST /app/stop                    stops the model and its tunnel
    GET  /app/presets                 the saved launches; POST /app/presets/delete {name}
    POST /app/pick {kind, title}      the system's own file or folder dialog, on this machine: the path chosen
    GET  /app/connect                 the apps (opencode, pi, Claude Code, Codex, aider, Cline, Continue, SDKs)
    POST /app/connect/write {app}     that app's settings written (the file it replaces kept beside it)
    GET  /app/logs?name=serve         the last lines of a log
    GET  /app/system                  the version, the engine packages, the models on disk
    POST /app/update/check            whether a newer release is out, and its installer for this app
    POST /app/update/install          that installer fetched and checked; then the window closes and installs it
    GET  /app/update                  how far the update is
    POST /app/models/remove {folder}  a model on disk deleted (not the one serving)
    POST /app/settings {keep_serving} what closing the window does to the model it started

The desktop window (desktop/src-tauri) sets COLIBRI_DESKTOP_OWNED to a file of its own: the port of a model this
page started is written there, and the window stops that model when it closes, unless keep_serving says otherwise.
"""
import argparse
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
_UP = os.path.dirname(HERE)
COLI_DIR = _UP if os.path.isfile(os.path.join(_UP, "setup_flow.py")) else os.path.join(_UP, "c")
COLI = os.path.join(COLI_DIR, "coli")
if COLI_DIR not in sys.path:
    sys.path.insert(0, COLI_DIR)

import connect  # noqa: E402
import launch  # noqa: E402
import launch_models  # noqa: E402
import screens  # noqa: E402
import setup_catalog  # noqa: E402
import setup_flow  # noqa: E402

GB = 1_000_000_000
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
#: what the page may put in a launch's choice, and the type of each
CHOICE_KEYS = {"model": str, "source": str, "version": str, "hub_repo": str, "model_path": str, "data_dir": str,
               "context": int, "vision": bool, "parallel": int, "access": str, "port": int, "api_key": str,
               "save_preset": str, "preset": str, "gpu": str}

ON_SERVER = None        # ui/server.py's: the page's API now goes to (base URL, API key)
CURRENT = None          # ui/server.py's: the gateway the page's API goes to now (a parsed URL)
HUB = {}                # the Hub repositories chosen as models, by key (launch.entry_of reads them)
_hub_lock = threading.Lock()
MACHINE = {"m": None, "error": None, "thread": None}
_machine_lock = threading.Lock()
JOB = {"job": None}
_job_lock = threading.Lock()


class Cancelled(BaseException):
    """The page cancelled the launch. A BaseException: the setup's own `except Exception` lets it through."""


# ---------------------------------------------------------------- settings of the window

def _settings_path():
    return os.path.join(setup_flow.setup_home(), "desktop.json")


def settings():
    try:
        with open(_settings_path(), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(**changes):
    data = settings()
    data.update(changes)
    os.makedirs(os.path.dirname(_settings_path()), exist_ok=True)
    with open(_settings_path(), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    _write_owned()
    return data


def _write_owned(port=None):
    """The window's file: the port to stop when it closes (none when the model keeps serving)."""
    path = os.environ.get("COLIBRI_DESKTOP_OWNED")
    if not path:
        return
    try:
        with open(path, encoding="utf-8") as f:
            owned = json.load(f)
    except (OSError, ValueError):
        owned = {}
    if port is not None:
        owned["port"] = int(port)
    owned["stop"] = bool(owned.get("port")) and not settings().get("keep_serving")
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(owned, f)
    except OSError:
        pass


# ---------------------------------------------------------------- the machine and its models

def machine(wait=False):
    """launch.Machine, built once in the background (it reads the hardware and each model's versions on the Hub)."""
    with _machine_lock:
        if MACHINE["m"] is None and MACHINE["thread"] is None:
            def build():
                try:
                    MACHINE["m"] = launch.Machine(out=lambda *_: None)
                    MACHINE["error"] = None
                except Exception as error:   # noqa: BLE001 - said to the page
                    MACHINE["error"] = f"{type(error).__name__}: {error}"
                finally:
                    MACHINE["thread"] = None
            MACHINE["thread"] = threading.Thread(target=build, daemon=True)
            MACHINE["thread"].start()
        t = MACHINE["thread"]
    if wait and t is not None:
        t.join()
    return MACHINE["m"]


def _need_machine():
    m = machine(wait=True)
    if m is None:
        raise RuntimeError(MACHINE["error"] or "this computer could not be read")
    return m


def judged(r):
    """A row's fit on this computer, as the Model screen says it."""
    if not r:
        return None
    e, est = r["entry"], r.get("est")
    status = r["status"]
    fit = {"good": "fits", "tight": "tight", "needs-disk": "needs disk", "unsupported": "not here"}.get(status, "too large")
    tone = {"good": "ok", "tight": "tight"}.get(status, "no")
    if est and est.get("tier") == "ssd":
        fit, tone = "streams", "tight"
    return {"status": status, "fit": fit, "tone": tone, "reason": r.get("reason") or "", "gb": round(e.disk_gb, 1),
            "tok_s": est.get("tok_s") if est else None,
            "backend": setup_flow.BACKEND_NAME.get(est["backend"], est["backend"]) if est else None,
            "where": (est or {}).get("where") or "", "tier": (est or {}).get("tier"), "image": e.modality == "image",
            "recommended": bool(r.get("recommended"))}


def model_items(text):
    m = _need_machine()
    items = m.items
    if text.strip():
        scored = [(launch_models.score(it, text), n, it) for n, it in enumerate(m.items)]
        items = [it for sc, n, it in sorted((x for x in scored if x[0] > 0), key=lambda x: (-x[0], x[1]))]
    rows = []
    for it in items:
        r = it["row"]
        if it["kind"] == "source":
            s = it["source"]
            ver = r["entry"].name[len(s.name):].strip() if r and r["entry"].name.startswith(s.name) else s.default
            rows.append({"kind": "source", "key": s.key, "name": s.name, "summary": s.summary, "repo": s.repo,
                         "suggested": ver, "fit": judged(r)})
        else:
            e = r["entry"]
            rows.append({"kind": "entry", "id": e.id, "name": e.name, "summary": e.summary, "repo": e.repo,
                         "fit": judged(r)})
    return {"machine": m.summary(), "rows": rows}


def versions(key):
    m = _need_machine()
    s = launch.source_by_key(key, HUB)
    vs = launch_models.versions(s)
    if not vs:
        raise ValueError(f"{s.repo} has no model GGUF")
    default = m.suggest(s, vs)
    rows = []
    for cid, words in s.also:   # the same model in colibri's own form: a catalog entry
        try:
            e = setup_catalog.by_id(cid)
        except KeyError:
            continue
        rows.append({"kind": "entry", "id": cid, "label": words, "repo": e.repo, "fit": judged(m.judge(e))})
    for v in vs:
        e = launch_models.entry_for(s, v, vision=False, save=False)
        rows.append({"kind": "version", "label": v["label"], "files": v["files"],
                     "gb": round((v["bytes"] + v["extra_bytes"]["mtp"]) / GB, 1),
                     "vision_gb": round(v["extra_bytes"]["vision"] / GB, 1), "vision": bool(v["extras"]["vision"]),
                     "suggested": bool(default) and v["label"] == default["label"], "fit": judged(m.judge(e))})
    return {"source": {"key": s.key, "name": s.name, "repo": s.repo, "summary": s.summary}, "rows": rows}


def hub_search(text):
    return {"q": text, "results": [{"repo": repo, "downloads": dl} for repo, dl in launch_models.search_hub(text)]}


def hub_pick(repo):
    s = launch_models.hub_source(repo)
    with _hub_lock:
        HUB[s.key] = s
    return {"key": s.key, "name": s.name, "repo": s.repo, "family": s.family}


# ---------------------------------------------------------------- a choice and its launch

def clean_choice(raw):
    if not isinstance(raw, dict):
        raise ValueError("a choice is a JSON object")
    choice = {}
    for k, t in CHOICE_KEYS.items():
        v = raw.get(k)
        if v is None or v == "":
            continue
        if t is int:
            v = int(v)
        elif t is bool:
            v = bool(v)
        elif not isinstance(v, str):
            raise ValueError(f"{k}: a string")
        choice[k] = v
    if choice.get("access", "local") not in launch.ACCESS:
        raise ValueError(f"access: one of {', '.join(launch.ACCESS)}")
    if not any(choice.get(k) for k in ("model", "source", "model_path", "preset")):
        raise ValueError("no model chosen")
    if choice.get("model_path"):
        p = os.path.abspath(os.path.expanduser(choice["model_path"].strip().strip('"')))
        if not os.path.exists(p):
            raise ValueError(f"{p}: not found")
        if os.path.isfile(p) and not p.lower().endswith(".gguf"):
            raise ValueError(f"{p}: a model folder, or a .gguf file")
        choice.update(model_path=p, model=None, source=None, version=None)
    if choice.get("data_dir"):
        choice["data_dir"] = os.path.abspath(os.path.expanduser(choice["data_dir"].strip().strip('"')))
    if choice.get("port") is not None and not 1 <= choice["port"] <= 65535:
        raise ValueError("port: from 1 to 65535")
    choice.setdefault("parallel", 1)
    choice.setdefault("context", 0)
    choice.setdefault("access", "local")
    if choice.get("api_key") == "keep":   # the key the model serves with now, when it has one
        choice["api_key"] = configured_key() or launch.new_key()
    elif choice.get("api_key") == "new":
        choice["api_key"] = launch.new_key()
    if choice["access"] == "cloudflare" and not choice.get("api_key"):
        choice["api_key"] = launch.new_key()   # a public address always takes a key
    return {k: v for k, v in choice.items() if v is not None}


def plan(raw):
    """What the choice needs, for the page's settings: the size, the folder and its free space, the contexts the
    model holds, whether it reads pictures, how the access can be offered here."""
    choice = clean_choice(raw)
    out = {"access": {"lan": launch.lan_address(), "cloudflared": bool(shutil.which("cloudflared")),
                      "tailscale": bool(shutil.which("tailscale"))}, "vision": False, "folder": None}
    entry = None
    if choice.get("model"):
        entry = setup_catalog.by_id(choice["model"])
        out.update(name=entry.name, gb=round(entry.disk_gb, 1))
    elif choice.get("source"):
        s = launch.source_by_key(choice["source"], HUB)
        v = launch.resolve_version(s, choice.get("version"))
        out.update(name=f"{s.name} {v['label']}", version=v["label"], vision=bool(v["extras"]["vision"]),
                   gb=round((v["bytes"] + v["extra_bytes"]["mtp"]) / GB, 1),
                   vision_gb=round(v["extra_bytes"]["vision"] / GB, 1))
    elif choice.get("model_path"):
        out.update(name=os.path.basename(choice["model_path"].rstrip("/\\")), gb=0)
    if not choice.get("model_path"):
        folder = choice.get("data_dir") or setup_flow.models_root_for(entry, None)
        free = launch._free_under(folder)
        out["folder"] = {"path": folder, "free_gb": round(free / GB, 1) if free is not None else None}
        try:
            out["download_gb"] = round(launch.download_needed(choice, HUB), 1)
        except Exception:   # noqa: BLE001 - the Hub unreachable: the size above stands
            out["download_gb"] = out.get("gb")
    most = launch.max_context(choice, HUB)
    out["contexts"] = [n for n in launch.CONTEXTS if not most or n <= most]
    out["max_context"] = most
    out["line"] = launch.plan_line(dict(choice, api_key=choice.get("api_key")), HUB)
    return out


class PageStages(screens.Stages):
    """The launch's stages for the page: what the terminal paints, kept in the job instead."""

    def __init__(self, title, stages, job):
        super().__init__(title, stages, live=False)
        self.job = job
        self.publish()

    PATH = re.compile(r"(?<![\w:/\\])(?:[A-Za-z]:)?[\\/](?![\\/])[^\s()]*[\\/]([^\\/\s()]+[\\/][^\\/\s()]+)")

    def publish(self):
        self.job["title"] = self.title
        self.job["stages"] = [dict(self.state[k], key=k, label=self.words[k],
                                   text=self.PATH.sub(r"…/\1", self.state[k]["text"] or ""))
                              for k in self.order]
        self.job["log"] = self.log[-80:]
        self.job["notes"] = list(self.notes)

    def paint(self, force=False):
        if self.job.get("cancel"):
            raise Cancelled()
        self.publish()

    def say(self, line):
        line = ANSI.sub("", str(line).rstrip())
        if line.strip():
            self.log.append(line)
            del self.log[:-200]
        self.paint()

    def note(self, text):
        if text not in self.notes:
            self.notes.append(text)
        self.paint()

    def finish(self):
        self.publish()


def job_view():
    j = JOB["job"]
    if j is None:
        return None
    return {k: v for k, v in j.items() if k not in ("cancel", "thread")}


def start_launch(raw):
    choice = clean_choice(raw)
    if choice.get("preset"):
        p = launch.load_preset(choice["preset"])
        choice = dict(p["choice"], preset=p["name"])
    gpu = choice.pop("gpu", "auto")
    with _job_lock:
        j = JOB["job"]
        if j is not None and j["state"] == "running":
            raise RuntimeError("a launch is already running: cancel it first")
        job = {"id": "%x" % int(time.time() * 1000), "state": "running", "started": time.time(), "finished": None,
               "title": launch.model_words(choice, HUB), "stages": [], "log": [], "notes": [], "error": None,
               "lines": [], "cancel": False}
        JOB["job"] = job

    def out(line=""):
        line = ANSI.sub("", str(line))
        job["lines"].append(line)
        del job["lines"][:-40]

    def run():
        try:
            launch.launch(choice, gpu=gpu, tui=False, open_page=False, restart=True, hub_sources=HUB, out=out,
                          make_view=lambda title, stages: PageStages(title, stages, job))
            cfg = setup_flow.load_config() or {}
            _write_owned(cfg.get("port"))
            _server_moved(cfg)
            job["state"] = "done"
        except Cancelled:
            job["state"] = "cancelled"
        except (launch.LaunchError, setup_flow.SetupError, ValueError, KeyError, OSError) as error:
            job.update(state="error", error=str(error) or type(error).__name__)
        except Exception as error:   # noqa: BLE001 - whatever stopped it, said to the page
            job.update(state="error", error=f"{type(error).__name__}: {error}")
        finally:
            job["finished"] = time.time()
    threading.Thread(target=run, daemon=True).start()
    return job_view()


def cancel_launch():
    j = JOB["job"]
    if j is None or j["state"] != "running":
        return {"ok": False}
    j["cancel"] = True
    return {"ok": True}


def _server_moved(cfg):
    """The page's API goes where the model serves now, with its key."""
    if ON_SERVER is None or not cfg or not cfg.get("port"):
        return
    key = ((cfg.get("launch") or {}).get("api_key") or (cfg.get("env") or {}).get("COLI_API_KEY") or "")
    ON_SERVER(f"http://127.0.0.1:{int(cfg['port'])}", key)


def start_setup():
    """The setup's model started as it is: a setup without the app's choices (`coli setup`'s, an older colibri's),
    which a launch could not repeat."""
    cfg = setup_flow.load_config()
    if not cfg or cfg.get("status") != "ready" or not cfg.get("port"):
        return {"started": False, "output": "nothing is set up"}
    try:
        status = setup_flow.start_server(cfg, background=True, open_browser=False, out=lambda *_: None, ui=False)
    except setup_flow.SetupError as error:
        # a coli from before --no-ui refuses the flag, and starts as it did then, with its own chat UI
        if not ("unrecognized arguments" in str(error) and "--no-ui" in str(error)):
            raise
        status = setup_flow.start_server(cfg, background=True, open_browser=False, out=lambda *_: None)
    cfg = setup_flow.load_config() or cfg   # `coli start` moves to the next port when another program holds this one
    _write_owned(cfg.get("port"))
    _server_moved(cfg)
    return {"started": True, "state": status.get("state")}


def stop():
    cfg = setup_flow.load_config()
    ext = _external(cfg)
    if ext:   # a server this setup did not start: `coli stop` on its port
        cfg = {"port": ext["port"], "launcher": COLI}
    if not cfg or not cfg.get("port"):
        return {"stopped": False, "output": "nothing is set up"}
    lines = []
    r = setup_flow.stop_server(cfg, out=lines.append)
    if launch.stop_tunnel():
        lines.append("  stopped the Cloudflare tunnel")
    return {"stopped": r["stopped"], "output": "\n".join(l.strip() for l in lines)}


# ---------------------------------------------------------------- the state the page shows

def _tunnel_url():
    try:
        with open(launch.tunnel_pidfile()) as f:
            int(f.read().strip())
        with open(os.path.join(launch.presets_dir(), "cloudflared.log"), encoding="utf-8", errors="replace") as f:
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", f.read())
        return m.group(0) if m else None
    except (OSError, ValueError):
        return None


def addresses(cfg, choice):
    port = int(cfg["port"])
    host = cfg.get("host") or "127.0.0.1"
    rows = [{"kind": "local", "api": f"http://127.0.0.1:{port}/v1", "chat": f"http://127.0.0.1:{port + 790}"}]
    access = choice.get("access") or ("lan" if host == "0.0.0.0" else "local")
    if access == "lan" or host == "0.0.0.0":
        ip = launch.lan_address()
        rows.append({"kind": "lan", "api": f"http://{ip}:{port}/v1", "chat": f"http://{ip}:{port + 790}", "ip": ip})
    if access == "cloudflare":
        url = _tunnel_url()
        rows.append({"kind": "cloudflare", "api": f"{url}/v1" if url else None,
                     "why": None if url else "the tunnel is not running"})
    if access == "tailscale":
        ip, why = launch.tailscale_address()
        rows.append({"kind": "tailscale", "api": f"http://{ip}:{port}/v1" if ip else None, "why": why})
    return rows


def _external(cfg):
    """A colibri server on this machine that the page talks to but this setup did not start (a `colibri launch` in a
    terminal, an older window): its port and what its /health and /v1/models say. None when the page talks to the
    setup's own server, or to none."""
    if CURRENT is None:
        return None
    u = CURRENT()
    if u is None or (u.hostname or "").lower() not in ("127.0.0.1", "localhost", "::1"):
        return None
    port = u.port or 80
    if cfg and cfg.get("port") and int(cfg["port"]) == port and setup_flow.server_status(cfg)["state"] != "stopped":
        return None
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            if not (r.headers.get("Server") or "").lower().startswith("colibri"):
                return None
            health = json.loads(r.read().decode("utf-8"))
    except (OSError, ValueError):
        return None
    return {"port": port, "model_id": _model_id(port, None), "arch": health.get("arch"),
            "ctx": health.get("context_tokens") or health.get("ctx"), **_origin(port)}


_ARGV = {}   # (pid, its pidfile's time) -> the arguments it was started with, read once


def _argv(pid, stamp):
    """The arguments the process `pid` was started with; None when the system does not say."""
    if (pid, stamp) in _ARGV:
        return _ARGV[(pid, stamp)]
    argv = None
    try:
        if sys.platform == "win32":
            ps = f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}').CommandLine"
            r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, timeout=15,
                               stdin=subprocess.DEVNULL, creationflags=0x08000000)
            line = r.stdout.decode("utf-8", "replace").strip()
            argv = [a or b for a, b in re.findall(r'"([^"]*)"|(\S+)', line)] or None
        elif os.path.isfile(f"/proc/{int(pid)}/cmdline"):
            with open(f"/proc/{int(pid)}/cmdline", "rb") as f:
                argv = [a.decode("utf-8", "replace") for a in f.read().split(b"\0") if a] or None
        else:
            r = subprocess.run(["ps", "-ww", "-o", "args=", "-p", str(int(pid))], capture_output=True, timeout=15,
                               stdin=subprocess.DEVNULL)
            argv = r.stdout.decode("utf-8", "replace").split() or None
    except (OSError, subprocess.SubprocessError):
        argv = None
    _ARGV[(pid, stamp)] = argv
    return argv


def _origin(port):
    """Where the colibri server on `port` was started from, read from the arguments of the process its pidfile names:
    "origin_dir", the colibri folder its `coli` is in; "origin_ours", that folder is this page's own (a terminal of
    this install); "origin_host", the --host it listens on. Empty when the pidfile or the system does not say."""
    pid, _ = setup_flow.serve_pidfile_entry(port)
    if not pid or not setup_flow._pid_alive(pid) or setup_flow.pidfile_outlived_its_serve(setup_flow.serve_pidfile(port), pid):
        return {}
    try:
        stamp = os.path.getmtime(setup_flow.serve_pidfile(port))
    except OSError:
        stamp = None
    argv = _argv(pid, stamp) or []
    script = next((a for a in argv if os.path.basename(a) in ("coli", "coli.py")), None)
    if not script:
        return {}
    here = os.path.dirname(script)
    out = {"origin_dir": os.path.dirname(here), "origin_ours": setup_flow.same_path(here, COLI_DIR)}
    if "--host" in argv and argv.index("--host") + 1 < len(argv):
        out["origin_host"] = argv[argv.index("--host") + 1]
    return out


def state():
    cfg = setup_flow.load_config()
    out = {"app": True, "version": _version(), "os": setup_flow.host_os(), "setup": None, "server": None,
           "launch": None, "addresses": [], "key": None, "job": job_view(),
           "keep_serving": bool(settings().get("keep_serving")), "desktop": bool(os.environ.get("COLIBRI_DESKTOP_OWNED")),
           "machine_ready": MACHINE["m"] is not None, "presets": len(launch.list_presets()),
           "tools": {"lan": launch.lan_address(), "cloudflared": bool(shutil.which("cloudflared")),
                     "tailscale": bool(shutil.which("tailscale"))}}
    machine()   # the Model screen's rows, read in the background from the first look on
    # the app's own update: how far one is, what the last check found, and once, after one, the versions
    import setup_components as sc
    st = settings()
    kind, _ = _installed()
    out["update"] = dict(update_view(), kind=kind, checked=st.get("update_checked") or 0, release=st.get("update_release"),
                         newer=bool(st.get("update_release")) and sc.version_tuple(st.get("update_release"))
                         > sc.version_tuple(_version()))
    out["updated"] = after_update()
    ext = _external(cfg)
    if ext:
        name = ext["model_id"] or "colibri"
        host = ext.get("origin_host") or "127.0.0.1"
        out["setup"] = {"ready": True, "external": True, "model": re.sub(r"-colibri$", "", name), "port": ext["port"],
                        "backend": ext.get("arch"), "ctx": ext.get("ctx"), "host": host,
                        "origin": ("ours" if ext.get("origin_ours") else "other") if "origin_dir" in ext else None,
                        "origin_dir": ext.get("origin_dir")}
        out["server"] = {"state": "ready", "model_id": ext["model_id"], "tok_s": None}
        # its chat page, when it has one, is not this page's to tell
        out["addresses"] = [dict(a, chat=None) for a in addresses({"port": ext["port"], "host": host}, {})]
        return out
    if not cfg or not cfg.get("port"):
        return out
    st = setup_flow.server_status(cfg)
    choice = cfg.get("launch") or {}
    ready = cfg.get("status") == "ready"
    # a setup an older colibri made, whose launcher or engine is gone (its folder deleted, an update's packages
    # pruned): it cannot start as it is, and a launch makes it again
    stale = ready and not (os.path.isfile(cfg.get("launcher") or "") and os.path.isfile(cfg.get("engine") or ""))
    out["setup"] = {"ready": ready and not stale, "stale": stale, "model": (cfg.get("model") or {}).get("name"),
                    "model_dir": cfg.get("model_dir"), "port": int(cfg["port"]), "host": cfg.get("host"),
                    "backend": setup_flow.BACKEND_NAME.get(cfg.get("backend"), cfg.get("backend")),
                    "ctx": cfg.get("ctx")}
    out["server"] = {"state": st["state"], "model_id": st.get("model_id"), "tok_s": st.get("tokens_per_second")}
    out["launch"] = dict({k: v for k, v in choice.items() if k != "api_key" and not k.startswith("_")},
                         line=launch.plan_line(choice, HUB) if choice else None)
    out["key"] = choice.get("api_key") or (cfg.get("env") or {}).get("COLI_API_KEY") or None
    out["addresses"] = addresses(cfg, choice)
    if st["state"] == "ready" and not st.get("model_id"):   # a server with a key: /v1/models asks for it
        out["server"]["model_id"] = _model_id(int(cfg["port"]), out["key"])
    if choice.get("model_path"):
        out["setup"]["model"] = launch.model_words(choice, HUB)
    return out


def _model_id(port, key):
    import urllib.request
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/models",
                                     headers={"Authorization": f"Bearer {key}"} if key else {})
        with urllib.request.urlopen(req, timeout=3) as r:
            data = json.loads(r.read().decode("utf-8")).get("data") or []
        return data[0]["id"] if data else None
    except (OSError, ValueError, KeyError, IndexError):
        return None


def _version():
    try:
        import version
        return version.__version__
    except Exception:   # noqa: BLE001
        return None


# ---------------------------------------------------------------- the system's file dialog

def pick(kind, title=""):
    """The path the user chose in the system's own dialog on this machine; None when they closed it."""
    folder = kind == "folder"
    title = (title or ("Choose a folder" if folder else "Choose a model file")).replace('"', "'")[:120]
    if os.name == "nt":
        if folder:
            ps = ("Add-Type -AssemblyName System.Windows.Forms;"
                  "$d=New-Object System.Windows.Forms.FolderBrowserDialog;$d.Description=\"%s\";"
                  "$d.ShowNewFolderButton=$true;"
                  "$o=New-Object System.Windows.Forms.Form -Property @{TopMost=$true;ShowInTaskbar=$false};"
                  "if($d.ShowDialog($o) -eq 'OK'){[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
                  "[Console]::Out.Write($d.SelectedPath)}" % title)
        else:
            ps = ("Add-Type -AssemblyName System.Windows.Forms;"
                  "$d=New-Object System.Windows.Forms.OpenFileDialog;$d.Title=\"%s\";"
                  "$d.Filter='GGUF (*.gguf)|*.gguf|All files (*.*)|*.*';"
                  "$o=New-Object System.Windows.Forms.Form -Property @{TopMost=$true;ShowInTaskbar=$false};"
                  "if($d.ShowDialog($o) -eq 'OK'){[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
                  "[Console]::Out.Write($d.FileName)}" % title)
        cmd = ["powershell", "-NoProfile", "-STA", "-Command", ps]
        kw = {"creationflags": 0x08000000}
    elif sys.platform == "darwin":
        what = "choose folder" if folder else "choose file"
        script = ('tell application (path to frontmost application as text) to '
                  f'POSIX path of ({what} with prompt "{title}")')
        cmd, kw = ["osascript", "-e", script], {}
    elif shutil.which("zenity"):
        cmd = ["zenity", "--file-selection", f"--title={title}"]
        cmd += ["--directory"] if folder else ["--file-filter=GGUF | *.gguf", "--file-filter=All files | *"]
        kw = {}
    elif shutil.which("kdialog"):
        cmd = ["kdialog", "--title", title] + (["--getexistingdirectory", os.path.expanduser("~")] if folder else
                                                ["--getopenfilename", os.path.expanduser("~"), "*.gguf"])
        kw = {}
    else:
        raise RuntimeError("no file dialog on this system (zenity or kdialog): type the path")
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=1800, stdin=subprocess.DEVNULL, **kw)
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"the file dialog did not open ({error}): type the path")
    path = r.stdout.decode("utf-8", "replace").strip().splitlines()
    return {"path": path[-1].strip() if r.returncode == 0 and path else None}


# ---------------------------------------------------------------- the apps, the logs, the system

def _facts():
    return connect.server_facts(argparse.Namespace(url=None, key=None, key_env=None, model=None, context=None))


def connect_apps():
    url, key, model, ctx = _facts()
    apps = []
    for name, (fn, proto, words) in connect.APPS.items():
        row = {"app": name, "words": words, "proto": proto}
        try:
            spec = fn(url, key, model, ctx)
            row.update(run=spec.get("run"), note=spec.get("note"), steps=spec.get("steps") or [],
                       env=spec.get("env") or {}, files=list((spec.get("files") or {}).keys()))
        except connect.ConnectError as error:
            row["error"] = str(error)
        apps.append(row)
    return {"url": url + "/v1", "anthropic_url": url, "model": model, "context": ctx, "key": key, "apps": apps}


def connect_write(app):
    if app not in connect.APPS:
        raise ValueError(f"no app {app!r}")
    url, key, model, ctx = _facts()
    lines = []
    written = connect.write_files(app, connect.APPS[app][0](url, key, model, ctx), out=lines.append)
    return {"written": written, "output": "\n".join(l.strip() for l in lines)}


LOGS = ("serve", "setup", "install")


def logs(name, n=200):
    if name not in LOGS:
        raise ValueError(f"no log {name!r} (one of {', '.join(LOGS)})")
    path = setup_flow.log_path(name)
    return {"name": name, "path": path, "text": setup_flow.tail_file(path, min(int(n), 2000)) if os.path.isfile(path) else ""}


def _coli_json(*args, timeout=120):
    r = subprocess.run([sys.executable, COLI] + list(args) + ["--output", "json"], capture_output=True,
                       encoding="utf-8", errors="replace", timeout=timeout, stdin=subprocess.DEVNULL,
                       env=dict(os.environ, COLI_COLOR="0"),
                       creationflags=0x08000000 if os.name == "nt" else 0)
    text = r.stdout.strip()
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    try:
        return json.loads(text[min(starts):]) if starts else json.loads(text)
    except ValueError:
        raise RuntimeError((r.stderr or r.stdout).strip()[-600:] or f"coli {' '.join(args)} failed")


def system():
    import setup_components
    home = setup_flow.setup_home()
    current = setup_components.current_engine_dir(home)
    engines = [{"folder": folder, "name": os.path.basename(folder), "version": (m or {}).get("version"),
                "platform": (m or {}).get("platform"), "backends": (m or {}).get("backends") or [],
                "engines": (m or {}).get("engines") or [], "current": folder == current}
               for folder, m in setup_components.installed(home)]
    try:
        models = _coli_json("models", "list")
    except (RuntimeError, OSError, subprocess.SubprocessError) as error:
        models = {"error": str(error)}
    return {"version": _version(), "home": home, "models_root": setup_flow.default_models_root(),
            "terminal": os.environ.get("COLIBRI_TERMINAL") == "1", "engines": engines, "models": models,
            "logs": [n for n in LOGS if os.path.isfile(setup_flow.log_path(n))]}


def remove_model(folder):
    cfg = setup_flow.load_config() or {}
    known = _coli_json("models", "list")
    hit = next((m for m in known if m.get("folder") == folder), None) if isinstance(known, list) else None
    if hit is None:
        raise ValueError(f"{folder}: not one of colibri's models")
    if folder == cfg.get("model_dir") and setup_flow.server_status(cfg)["state"] in ("ready", "loading"):
        raise RuntimeError("this model is serving: stop it first")
    size = hit.get("bytes") or 0
    shutil.rmtree(folder)
    return {"removed": folder, "gb": round(size / GB, 1)}


# ---------------------------------------------------------------- the app's own update
# The window says what installed it (COLIBRI_DESKTOP_INSTALL: nsis, dmg, appimage or deb; COLIBRI_DESKTOP_INSTALL_PATH:
# the install folder, the .app, the AppImage) and where an update waits for it (COLIBRI_DESKTOP_UPDATE, a folder of its
# own). The release's installer for this platform and kind comes from the signed index (setup_components.load_index,
# where the engine packages come from), its size and SHA-256 checked as it lands. Then a script for this system goes
# beside it, and ready.json last: the window, which watches for that file, closes, stops what it started and runs the
# script, which waits for it to be gone, installs the new version over this one and opens it again. The models, the
# settings and the engine packages stay where they are; the new version's first start takes the engine package of
# its own version (`coli update`, which tries it before it uses it, and starts the model on it).

INSTALLER_KINDS = ("nsis", "dmg", "appimage", "deb")
UPDATE = {"state": None, "version": None, "done": 0, "total": 0, "error": None, "log": ""}
_update_lock = threading.Lock()


def _installed():
    """(kind, path) of the installer this app came from; (None, None) for a source tree or a release archive."""
    kind = os.environ.get("COLIBRI_DESKTOP_INSTALL") or ""
    path = os.environ.get("COLIBRI_DESKTOP_INSTALL_PATH") or ""
    return (kind, path) if kind in INSTALLER_KINDS and path else (None, None)


def _release_installer(index, kind):
    import setup_components as sc
    plat = sc.platform_name()
    return next((i for i in index.get("installers") or []
                 if isinstance(i, dict) and i.get("platform") == plat and i.get("kind") == kind), None)


def update_check():
    """This app's version, the release's, and whether the release has an installer this app can update itself with."""
    import setup_components as sc
    mine = _version()
    kind, _ = _installed()
    out = {"version": mine, "release": None, "newer": False, "installer": None, "kind": kind}
    try:
        index, _base = sc.load_index("latest", out=lambda *_: None)
    except sc.ComponentError as error:
        return dict(out, error=str(error))
    newest = index.get("version")
    out.update(release=newest, newer=sc.version_tuple(newest) > sc.version_tuple(mine))
    inst = _release_installer(index, kind) if kind else None
    if inst:
        out["installer"] = {"archive": inst.get("archive"), "bytes": inst.get("bytes")}
    save_settings(update_checked=int(time.time()), update_release=newest)
    return out


def update_view():
    return {k: UPDATE[k] for k in ("state", "version", "done", "total", "error")}


def update_install():
    """The newer release's installer fetched and checked in the background (GET /app/update follows it); then the
    window closes, the script installs it and opens the new version."""
    kind, target = _installed()
    folder = os.environ.get("COLIBRI_DESKTOP_UPDATE")
    if not kind or not folder:
        raise ValueError("this colibri did not come from an installer: download the new one from the site")
    with _update_lock:
        if UPDATE["state"] in ("downloading", "stopping", "ready"):
            return update_view()
        UPDATE.update(state="downloading", version=None, done=0, total=0, error=None)
    threading.Thread(target=_update_run, args=(kind, target, folder), daemon=True).start()
    return update_view()


def _private_folder(folder):
    """The update's folder, made this user's alone: the window runs a script from it once it has closed (#3616).
    One that is not a folder, is another user's or that others may write in is refused."""
    os.makedirs(folder, mode=0o700, exist_ok=True)
    if os.name == "posix":
        st = os.lstat(folder)
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise RuntimeError(f"{folder}: not a folder of this user's alone, so the update does not go there")


def _update_run(kind, target, folder):
    import setup_components as sc
    import setup_download
    try:
        index, base = sc.load_index("latest", out=lambda *_: None)
        newest = index.get("version")
        if sc.version_tuple(newest) <= sc.version_tuple(_version()):
            raise RuntimeError(f"colibri {_version()} is the newest")
        inst = _release_installer(index, kind)
        if not inst:
            raise RuntimeError(f"colibri {newest} has no {kind} installer for this computer")
        name = inst.get("archive") or ""
        if not sc.plain_name(name):
            raise RuntimeError(f"{name!r}: not a plain file name")
        spec = {"size": int(inst["bytes"]), "sha256": inst["sha256"]}
        UPDATE.update(version=newest, total=spec["size"])
        _private_folder(folder)
        dest = os.path.join(folder, name)
        source = base.rstrip("/") + "/" + name
        if source.startswith(("http://", "https://")):
            setup_download.download_file(source, dest, spec, progress=lambda done, total, fresh: UPDATE.update(done=done))
        else:   # a feed of one's own (COLIBRI_FEED): a folder
            with open(os.path.join(base, name), "rb") as src, open(dest, "wb") as out:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    UPDATE["done"] += len(chunk)
        if not setup_download.verify_file(dest, spec):
            os.remove(dest)
            raise RuntimeError(f"{name}: its size or SHA-256 is not the signed index's")
        UPDATE["state"] = "stopping"
        # the model this install serves stops (on Windows its files could not be replaced under it); the new
        # version starts the set-up model again when it opens
        cfg = setup_flow.load_config()
        if cfg and cfg.get("port") and setup_flow.server_status(cfg)["state"] in ("ready", "loading"):
            setup_flow.stop_server(cfg, out=lambda *_: None)
            launch.stop_tunnel()
        script = update_script(kind, target, dest, folder, newest)
        save_settings(updated_from=_version())
        with open(os.path.join(folder, "ready.json.part"), "w", encoding="utf-8") as f:
            json.dump({"script": script, "version": newest}, f)
        os.replace(os.path.join(folder, "ready.json.part"), os.path.join(folder, "ready.json"))
        UPDATE["state"] = "ready"
    except Exception as error:   # noqa: BLE001 -- the page says what stopped it
        UPDATE.update(state="error", error=str(error))


def _ps(text):
    return "'" + str(text).replace("'", "''") + "'"


def update_script(kind, target, installer, folder, version):
    """The script the window runs once it has closed (its process id as the first argument): it waits for the
    window to be gone, installs `installer` over `target` and opens the new version. Its path."""
    import shlex
    q = shlex.quote
    if kind == "nsis":
        exe = os.path.join(target, "colibri-desktop.exe")
        body = "\r\n".join([
            f"# colibri's update to {version}: the window gone, the installer over this one, the window again",
            "param([int]$Window = 0)",
            "if ($Window) { Wait-Process -Id $Window -Timeout 120 -ErrorAction SilentlyContinue }",
            f"Start-Process -FilePath {_ps(installer)} -ArgumentList '/P', {_ps('/D=' + target)} -Wait",
            "Start-Sleep -Seconds 2",
            # the installer may open it itself: one window, not two
            "if (-not (Get-Process -Name 'colibri-desktop' -ErrorAction SilentlyContinue)) {",
            f"  Start-Process -FilePath {_ps(exe)}",
            "}",
            f"Remove-Item -LiteralPath {_ps(folder)} -Recurse -Force -ErrorAction SilentlyContinue", ""])
        path = os.path.join(folder, "update.ps1")
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            f.write(body)
        return path
    wait = 'if [ -n "$1" ]; then n=0; while kill -0 "$1" 2>/dev/null && [ $n -lt 120 ]; do sleep 1; n=$((n+1)); done; fi'
    if kind == "dmg":
        lines = [wait, 'm=$(mktemp -d)', f"hdiutil attach -nobrowse -readonly -mountpoint \"$m\" {q(installer)} || exit 1",
                 'app=$(ls -d "$m"/*.app | head -n 1)',
                 f"rm -rf {q(target + '.new')} && ditto \"$app\" {q(target + '.new')} && rm -rf {q(target)} && "
                 f"mv {q(target + '.new')} {q(target)}",
                 'hdiutil detach "$m" -quiet', f"open {q(target)}"]
    elif kind == "appimage":
        lines = [wait, f"chmod +x {q(installer)} && mv -f {q(installer)} {q(target)} || exit 1",
                 f"nohup {q(target)} >/dev/null 2>&1 &"]
    else:   # deb: the package manager asks for the password in a window of its own
        lines = [wait, f"if command -v pkexec >/dev/null 2>&1; then pkexec apt-get install -y {q(installer)} || exit 1; "
                       f"else xdg-open {q(installer)}; exit 0; fi",
                 "nohup colibri-desktop >/dev/null 2>&1 &"]
    path = os.path.join(folder, "update.sh")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"#!/bin/sh\n# colibri's update to {version}: the window gone, the new version in place, the window again\n"
                + "\n".join(lines + [f"rm -rf {q(folder)}"]) + "\n")
    return path


def after_update():
    """The first look of a version the app updated itself to: once, the engine package of this version through
    `coli update` (tried before it is used, the model started again on it), in the background."""
    old = settings().get("updated_from")
    if not old or old == _version():
        return None
    save_settings(updated_from=None)
    with _update_lock:
        UPDATE.update(state="engine", version=_version(), done=0, total=0, error=None, log="")

    def run():
        try:
            r = subprocess.run([sys.executable, COLI, "update", "--restart"], capture_output=True, encoding="utf-8",
                               errors="replace", timeout=3600, stdin=subprocess.DEVNULL, env=dict(os.environ, COLI_COLOR="0"),
                               creationflags=0x08000000 if os.name == "nt" else 0)
            UPDATE.update(state="engine-done" if r.returncode == 0 else "error", log=(r.stdout or "")[-2000:],
                          error=None if r.returncode == 0 else ((r.stderr or r.stdout).strip()[-600:] or "coli update failed"))
        except (OSError, subprocess.SubprocessError) as error:
            UPDATE.update(state="error", error=str(error))
    threading.Thread(target=run, daemon=True).start()
    return {"from": old, "to": _version()}


# ---------------------------------------------------------------- the API

def get(path, q):
    if path == "/app/state":
        return 200, state()
    if path == "/app/machine":
        m = machine(wait=q.get("wait") == "1")
        if m is None:
            return 200, {"ready": False, "error": MACHINE["error"]}
        return 200, {"ready": True, "summary": m.summary()}
    if path == "/app/models":
        if machine() is None and q.get("wait") != "1":
            return 200, {"ready": False, "error": MACHINE["error"]}
        return 200, dict(model_items(q.get("q", "")), ready=True)
    if path == "/app/versions":
        return 200, versions(q["source"])
    if path == "/app/hub":
        return 200, hub_search(q.get("q", ""))
    if path == "/app/job":
        return 200, {"job": job_view()}
    if path == "/app/update":
        return 200, update_view()
    if path == "/app/presets":
        return 200, {"presets": [{"name": p["name"], "line": launch.plan_line(p["choice"], HUB),
                                  "choice": {k: v for k, v in p["choice"].items() if k != "api_key"}}
                                 for p in launch.list_presets()]}
    if path == "/app/connect":
        return 200, connect_apps()
    if path == "/app/logs":
        return 200, logs(q.get("name", "serve"), q.get("n", 200))
    if path == "/app/system":
        return 200, system()
    return 404, {"error": "not found"}


def post(path, b):
    if path == "/app/hub":
        return 200, hub_pick(b["repo"])
    if path == "/app/plan":
        return 200, plan(b.get("choice") or {})
    if path == "/app/launch":
        return 200, {"job": start_launch(b.get("choice") or {})}
    if path == "/app/job/cancel":
        return 200, cancel_launch()
    if path == "/app/start":
        return 200, start_setup()
    if path == "/app/stop":
        return 200, stop()
    if path == "/app/presets/delete":
        launch.delete_preset(b["name"])
        return 200, {"ok": True}
    if path == "/app/pick":
        return 200, pick(b.get("kind", "file"), b.get("title", ""))
    if path == "/app/connect/write":
        return 200, connect_write(b["app"])
    if path == "/app/update/check":
        return 200, update_check()
    if path == "/app/update/install":
        return 200, update_install()
    if path == "/app/models/remove":
        return 200, remove_model(b["folder"])
    if path == "/app/settings":
        changes = {}
        if "keep_serving" in b:
            changes["keep_serving"] = bool(b["keep_serving"])
        return 200, save_settings(**changes)
    return 404, {"error": "not found"}


def handle(method, path, query, body):
    """one request: (status, JSON body), its errors as a status the page shows"""
    try:
        if method == "GET":
            return get(path, dict(urllib.parse.parse_qsl(query)))
        b = json.loads(body or b"{}")
        if not isinstance(b, dict):
            raise ValueError("a JSON object")
        return post(path, b)
    except (KeyError, ValueError) as e:
        return 400, {"error": str(e)[:600]}
    except (RuntimeError, launch.LaunchError, setup_flow.SetupError) as e:
        return 409, {"error": str(e)[:600]}
    except launch_models.HubError as e:
        return 502, {"error": str(e)[:600]}
    except Exception as e:   # noqa: BLE001 - the network's, the disk's: said to the page
        return 502, {"error": "%s: %s" % (type(e).__name__, str(e)[:600])}


def start(on_server=None, current=None):
    """Called once by ui/server.py, which passes on_server(base URL, key): where the page's API goes once a launch
    moved it, and current(): where it goes now. The machine is read at once, in the background."""
    global ON_SERVER, CURRENT
    ON_SERVER, CURRENT = on_server, current
    import win_roots
    win_roots.install()   # Windows: a root the store lacks, asked of Windows (#3673)
    _write_owned()   # a model the window started stays on when the settings say so
    machine()


def configured_key():
    """The key of the model the setup serves, for a page started beside it (COLI_API_KEY is not in its env)."""
    cfg = setup_flow.load_config() or {}
    return (cfg.get("launch") or {}).get("api_key") or (cfg.get("env") or {}).get("COLI_API_KEY") or ""
