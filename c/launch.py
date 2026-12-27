"""`colibri launch`: one command chooses a model, sets it up, serves it and opens the monitor.

The screens (screens.py), Esc going back one: Start (saved presets, set up from the beginning, model files you
already have), Model (every model colibri runs: type to search, the Hub too), Version (a GGUF repository's versions,
with their size and the speed this computer should reach), Folder, Context, Pictures (a model with a vision tower),
Parallel requests, Access (this computer, your network, a Cloudflare quick tunnel, Tailscale; the port and the API
key), Tuning (No first: --tune), Save as a preset. Then the launch: the engine for this computer, the model's download
with resume and its import, the settings, the backend measured, the tuning when asked for, the server, the access, each a stage with its bar; then the monitor
(colibri-tui). q there leaves it and the model keeps serving: `colibri stop` stops it.

Without screens (--no-tui, --yes, a preset, or no terminal) every choice is a flag; --plan says what would happen
and changes nothing. Presets are small files in <setup home>/launch-presets/.
"""
import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import screens  # noqa: E402

CONTEXTS = [0, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]
PARALLEL = [1, 2, 3, 4, 6, 8, 12, 16]
ACCESS = ["local", "lan", "cloudflare", "tailscale"]
ACCESS_WORDS = {"local": "this computer", "lan": "your network", "cloudflare": "a Cloudflare quick tunnel",
                "tailscale": "Tailscale"}
GB = 1_000_000_000
STAGES = (("engine", "Engine"), ("model", "Model"), ("settings", "Settings"), ("measure", "Measure"),
          ("tune", "Tuning"), ("start", "Starting"), ("access", "Access"))
#: what a choice asks once and a preset does not keep: --tune measures this computer now, not at every start
ONCE = ("save_preset", "preset", "tune")


class LaunchError(RuntimeError):
    pass


# ---------------------------------------------------------------- presets

def presets_dir():
    import setup_flow
    return os.path.join(setup_flow.setup_home(), "launch-presets")


def _slug(name, tag=False):
    """A file name for a preset. A name that changes in the slug ("Modèle", "模型") gets a short hash of the name, so two
    names that slug alike do not share a file; `tag` forces the hash (the plain slug is taken by another name)."""
    base = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip("-")
    if base and base == name.strip() and not tag:
        return base
    return (base or "preset") + "-" + hashlib.sha1(name.strip().lower().encode("utf-8")).hexdigest()[:8]


def _preset_path(name):
    """The file that holds the preset `name`: the one it was saved to (any version), else a free slug."""
    d = presets_dir()
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.endswith(".json"):
            try:
                with open(os.path.join(d, f), encoding="utf-8") as fh:
                    if json.load(fh).get("name", "").lower() == name.lower():
                        return os.path.join(d, f)
            except (OSError, ValueError, AttributeError):
                pass
    path = os.path.join(d, _slug(name) + ".json")
    return path if not os.path.exists(path) else os.path.join(d, _slug(name, tag=True) + ".json")


def list_presets():
    d = presets_dir()
    out = []
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.endswith(".json"):
            try:
                with open(os.path.join(d, f), encoding="utf-8") as fh:
                    out.append(json.load(fh))
            except (OSError, ValueError):
                pass
    return sorted(out, key=lambda p: -(p.get("last_used") or 0))


def load_preset(name):
    for p in list_presets():
        if p.get("name", "").lower() == name.lower():
            return p
    near = [p["name"] for p in list_presets()]
    raise LaunchError(f"no preset named {name!r}" + (f" (saved: {', '.join(near)})" if near else " (none saved yet)"))


def _write_preset(p):
    os.makedirs(presets_dir(), exist_ok=True)
    path = _preset_path(p["name"])
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(p, f, indent=1)
    os.replace(tmp, path)
    return path


def save_preset(name, choice):
    keep = {k: v for k, v in choice.items() if k not in ONCE and not k.startswith("_")}
    return _write_preset({"name": name, "choice": keep, "saved": time.time(), "last_used": time.time()})


def touch_preset(name):
    p = load_preset(name)
    p["last_used"] = time.time()
    _write_preset(p)


def delete_preset(name):
    p = load_preset(name)
    os.remove(_preset_path(p["name"]))


# ---------------------------------------------------------------- small helpers

def parse_size(text):
    """32k, 128K, 1m, 262144, auto -> tokens (0: the engine's own choice)"""
    t = str(text).strip().lower()
    if t in ("", "auto", "0"):
        return 0
    m = re.fullmatch(r"(\d+)\s*([km]?)", t)
    if not m:
        raise LaunchError(f"a context is a number of tokens, or 32k, 64k, 128k, 1m ({text!r})")
    return int(m.group(1)) * {"": 1, "k": 1024, "m": 1024 * 1024}[m.group(2)]


def ctx_label(n):
    if not n:
        return "automatic"
    if n % (1024 * 1024) == 0:
        return f"{n // (1024 * 1024)}M"
    return f"{n // 1024}K" if n % 1024 == 0 else str(n)


def new_key():
    return "colibri-" + secrets.token_urlsafe(24)


def lan_address():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))   # no packet goes out: the route picks the interface
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


def tailscale_address():
    exe = shutil.which("tailscale")
    if not exe:
        return None, "Tailscale is not installed (https://tailscale.com/download)"
    try:
        ip = subprocess.run([exe, "ip", "-4"], capture_output=True, text=True, timeout=10).stdout.split()
    except (OSError, subprocess.SubprocessError) as e:
        return None, f"tailscale did not answer ({e})"
    return (ip[0], None) if ip else (None, "Tailscale is installed but not connected (`tailscale up`)")


def port_free(port, host="127.0.0.1"):
    """Nothing listens on the port. On Linux and macOS a port a server just left (its connections in TIME_WAIT) is
    free: the server takes it again as the probe does, with SO_REUSEADDR (on Windows that flag would mean something
    else, and TIME_WAIT does not hold a port there)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if os.name != "nt":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host if host != "0.0.0.0" else "", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def wait_port(port, host="127.0.0.1", seconds=30.0):
    """Wait until the server we stopped has left the port and its chat page's (port + 790): whether it did."""
    deadline = time.time() + seconds
    while True:
        if port_free(port, host) and port_free(port + 790, host):
            return True
        if time.time() > deadline:
            return False
        time.sleep(0.25)


def next_free_port(port, host="127.0.0.1"):
    for p in range(port, port + 50):
        if port_free(p, host) and port_free(p + 790, host):
            return p
    return port


def tunnel_pidfile():
    return os.path.join(presets_dir(), "launch-tunnel.pid")


def start_tunnel(port):
    """A Cloudflare quick tunnel to the local port: (its https address, None) or (None, why). cloudflared keeps
    running in the background; `colibri stop` stops it."""
    exe = shutil.which("cloudflared")
    if not exe:
        return None, "cloudflared is not installed (https://developers.cloudflare.com/cloudflared/)"
    os.makedirs(presets_dir(), exist_ok=True)
    log = os.path.join(presets_dir(), "cloudflared.log")
    kw = {"start_new_session": True} if os.name != "nt" else {"creationflags": 0x00000200 | 0x08000000}
    with open(log, "w", encoding="utf-8") as f:
        proc = subprocess.Popen([exe, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}",
                                 "--http-host-header", f"127.0.0.1:{port}"],
                                stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **kw)
    with open(tunnel_pidfile(), "w") as f:
        f.write(str(proc.pid))
    deadline = time.time() + 40
    while time.time() < deadline:
        time.sleep(0.5)
        try:
            with open(log, encoding="utf-8", errors="replace") as f:
                m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", f.read())
        except OSError:
            m = None
        if m:
            return m.group(0), None
        if proc.poll() is not None:
            break
    return None, f"the tunnel did not come up (log: {log})"


def _is_tunnel(pid):
    """`pid` is the cloudflared start_tunnel() started, not another process that took its PID after a crash or a
    reboot (#3572)."""
    import setup_flow
    if os.name != "nt":   # by its arguments: a wrapper script named cloudflared has them too
        try:
            if os.path.isdir("/proc/self"):
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    argv = f.read().split(b"\0")
            else:         # macOS, the BSDs
                argv = subprocess.run(["ps", "-ww", "-o", "args=", "-p", str(pid)], capture_output=True, timeout=5,
                                      stdin=subprocess.DEVNULL).stdout.split()
            return b"tunnel" in argv and any(os.path.basename(a) == b"cloudflared" for a in argv)
        except FileNotFoundError:
            if os.path.isdir("/proc/self"):
                return False                                   # no such process
        except (OSError, subprocess.SubprocessError):
            pass
    return setup_flow._pid_alive(pid) and not setup_flow.pidfile_outlived_its_serve(tunnel_pidfile(), pid)


def stop_tunnel():
    """Stop the tunnel start_tunnel() left running and remove its pidfile: whether one was running."""
    try:
        with open(tunnel_pidfile()) as f:
            pid = int(f.read().strip())
    except (OSError, ValueError):
        return False
    ours = _is_tunnel(pid)
    if ours:
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
            else:
                os.kill(pid, 15)
        except OSError:
            pass
    try:
        os.remove(tunnel_pidfile())
    except OSError:
        pass
    return ours


# ---------------------------------------------------------------- the machine and its models

class Machine:
    """What the screens show about this computer: the hardware, the measured fit, the catalog's rows."""

    def __init__(self, data_dir=None, gpu="auto", out=print):
        import setup_flow
        import setup_hw
        out("Looking at this computer (a few seconds) ...")
        self.data_dir = data_dir
        self.gpu = gpu
        self.root = setup_flow.models_root_for(None, data_dir)
        self.hw = setup_hw.detect(self.root)
        self.fit = setup_flow.machine_fit(self.hw, self.root)
        self.requested = "cpu" if gpu == "cpu" else (gpu if gpu in ("cuda", "vulkan", "metal") else "auto")
        self._backends = {}
        self._suggested = {}
        self.refresh()

    def refresh(self):
        import launch_models
        import setup_flow
        from concurrent.futures import ThreadPoolExecutor
        self.rows = setup_flow._recommend_for(self.hw, self.data_dir, self.requested, fit=self.fit)
        items = launch_models.rows(self.rows)
        sources = [it["source"] for it in items if it["kind"] == "source" and it["row"] is None]

        def default_row(s):   # a GGUF model's suggested version here, judged (its repository read once a day)
            try:
                v = self.suggest(s, launch_models.versions(s))
                return self.judge(launch_models.entry_for(s, v, vision=False, save=False)) if v else None
            except Exception:
                return None
        with ThreadPoolExecutor(8) as pool:
            judged = dict(zip([s.key for s in sources], pool.map(default_row, sources)))
        for it in items:
            if it["kind"] == "source" and it["row"] is None:
                it["row"] = judged.get(it["source"].key)
        group = {"good": 0, "tight": 1, "needs-disk": 2, "needs-ram": 3, "unsupported": 4}

        def order(it):
            r = it["row"]
            if r is None:
                return (1, 5, 0)
            streams = 1 if (r.get("est") or {}).get("tier") == "ssd" else 0
            rank = r["entry"].rank if it["kind"] == "entry" else it["source"].rank
            return (0 if r.get("recommended") else 1, group.get(r["status"], 5) + streams, -rank)
        self.items = sorted(items, key=order)

    def backend_for(self, family):
        import setup_flow
        if family not in self._backends:
            try:
                self._backends[family] = setup_flow.choose_backend(self.hw, setup_flow.family_by_id(family),
                                                                   setup_flow.toolchain(), self.requested)["backend"]
            except Exception:
                self._backends[family] = "cpu"
        return self._backends[family]

    def suggest(self, source, vs):
        """The version to offer first on this computer: the model's usual one when it runs from memory here, else
        the largest that does (no expert read from the disk), else the smallest."""
        import launch_models
        if not vs:
            return None
        key = (source.key, len(vs))
        if key in self._suggested:
            return self._suggested[key]

        def in_memory(v):
            r = self.judge(launch_models.entry_for(source, v, vision=False, save=False))
            return r["status"] in ("good", "tight") and (r.get("est") or {}).get("tier") in ("gpu", "hybrid", "ram")
        usual = launch_models.default_version(source, vs)
        if in_memory(usual):
            pick = usual
        else:
            fitting = [v for v in vs if v["bytes"] <= usual["bytes"] and in_memory(v)]
            pick = max(fitting, key=lambda v: v["bytes"]) if fitting else usual
        self._suggested[key] = pick
        return pick

    def judge(self, entry):
        """A catalog entry here: {"status", "reason", "est"} as the catalog's rows have them."""
        import model_fit
        import setup_catalog
        import setup_flow
        import setup_hw
        root = setup_flow.models_root_for(entry, self.data_dir)
        status, reason = setup_catalog.assess(entry, self.hw["memory"].get("total"), setup_hw.disk_free(root),
                                              os_name=setup_flow.host_os(), machine=self.hw["os"].get("machine"))
        est = None
        if entry.modality == "text" and status in ("good", "tight"):
            backend = self.backend_for(entry.family)
            est = model_fit.estimate(entry, self.fit, backend)
            if est.get("tier") is None:
                status, reason, est = "needs-ram", est.get("why", ""), None
            else:
                est = dict(est, backend=backend)
        return {"entry": entry, "status": status, "reason": reason, "est": est,
                "fits": status in ("good", "tight"), "recommended": False}

    def summary(self):
        import model_fit
        return model_fit.describe(self.fit)


def fit_words(row):
    import setup_flow
    e, est = row["entry"], row.get("est")
    if row["status"] == "good":
        fit, tone = "fits", "ok"
    elif row["status"] == "tight":
        fit, tone = "tight", "tight"
    elif row["status"] == "needs-disk":
        fit, tone = "needs disk", "no"
    elif row["status"] == "unsupported":
        fit, tone = "not here", "no"
    else:
        fit, tone = "too large", "no"
    if est and est.get("tier") == "ssd":
        fit, tone = "streams", "tight"
    speed = f"~{est['tok_s']:g} tok/s {setup_flow.BACKEND_NAME.get(est['backend'], est['backend'])}" if est else ""
    if e.modality == "image":
        speed = "makes images"
    return f"{e.disk_gb:>6.0f} GB  {speed:<20} {fit:<10}", tone


def model_rows(m, text):
    """The Model screen's rows for the search `text`."""
    import launch_models
    rows = []
    if text.strip():
        scored = [(launch_models.score(it, text), n, it) for n, it in enumerate(m.items)]
        items = [it for sc, n, it in sorted((x for x in scored if x[0] > 0), key=lambda x: (-x[0], x[1]))]
    else:
        items = m.items
    for it in items:
        r = it["row"]
        if it["kind"] == "source":
            s = it["source"]
            right, tone = fit_words(r) if r else (f"{'GGUF':>9}  {'pick a version':<20} {'':<10}", "")
            label = (screens.STAR + " " if r and r.get("recommended") else "  ") + s.name
            ver = r["entry"].name[len(s.name):].strip() if r and r["entry"].name.startswith(s.name) else s.default
            rows.append({"label": label, "right": right, "tone": tone, "value": ("source", s.key),
                         "note": f"{s.summary}  ·  suggested version {ver}  ·  enter: every version"})
        else:
            e = r["entry"]
            right, tone = fit_words(r)
            label = (screens.STAR + " " if r.get("recommended") else "  ") + e.name
            rows.append({"label": label, "right": right, "tone": tone, "value": ("entry", e.id),
                         "note": e.summary + (f"  ({r['reason']})" if tone == "no" and r.get("reason") else "")})
    if text.strip():
        rows.append({"label": f"  Search the Hugging Face Hub for “{text.strip()}”", "right": "any GGUF colibri runs",
                     "tone": "accent", "value": ("hub", text.strip())})
    return rows


def version_rows(m, source, vs):
    import launch_models
    import setup_catalog
    rows = []
    for cid, words in source.also:   # the same model in another form: a catalog entry
        try:
            e = setup_catalog.by_id(cid)
        except KeyError:
            continue
        r = m.judge(e)
        right, tone = fit_words(r)
        rows.append({"label": f"  {words}", "right": right, "tone": tone, "value": ("entry", cid),
                     "note": f"{e.repo}" + (f"  ·  {r['est']['where']}" if r.get("est") else
                                            (f"  ·  {r['reason']}" if r.get("reason") else ""))})
    if rows:
        rows.append({"label": "GGUF versions", "header": True})
    default = m.suggest(source, vs)
    for v in vs:
        e = launch_models.entry_for(source, v, vision=False, save=False)
        r = m.judge(e)
        right, tone = fit_words(r)
        mark = screens.STAR + " " if default and v["label"] == default["label"] else "  "
        rows.append({"label": f"{mark}{v['label']}", "right": right, "tone": tone, "value": ("version", v["label"]),
                     "note": f"{v['files']} file{'s' if v['files'] > 1 else ''}"
                             + (f"  ·  {r['est']['where']}" if r.get("est") else
                                (f"  ·  {r['reason']}" if r.get("reason") else ""))})
    first = sum(1 for r in rows if (r.get("value") or ("",))[0] == "entry")
    at = next((n for n, v in enumerate(vs) if default and v["label"] == default["label"]), 0)
    return rows, first + at


def find_model(m, text, version=None):
    """--model TEXT [--version V]: (kind, value, version) with kind entry (a catalog id), source (a model with
    versions) or hub (a repository to read from the Hub)."""
    import launch_models
    want = text.lower().strip()
    for it in m.items:
        if it["kind"] == "entry" and it["row"]["entry"].id.lower() == want:
            return "entry", it["row"]["entry"].id, None
        if it["kind"] == "source" and want in (it["source"].key.lower(), it["source"].name.lower(),
                                               it["source"].repo.lower()):
            return "source", it["source"].key, version
    for r in m.rows:   # a catalog id that is one version of a source
        if r["entry"].id.lower() == want:
            return "entry", r["entry"].id, None
    if re.fullmatch(r"[\w.-]+/[\w.-]+", text.strip()):
        return "hub", text.strip(), version
    hits = [it for it in m.items if launch_models.matches(it, want)]
    if not hits:
        import difflib
        names = [it["source"].name if it["source"] else it["row"]["entry"].id for it in m.items]
        close = difflib.get_close_matches(text, names, n=3, cutoff=0.3)
        raise LaunchError(f"no model {text!r}" + (f"; did you mean {', '.join(close)}?" if close else
                                                  "; `colibri launch` lists them, or give a Hub repository (owner/name)"))
    h = hits[0]
    return ("source", h["source"].key, version) if h["kind"] == "source" else ("entry", h["row"]["entry"].id, None)


def source_by_key(key, hub_sources):
    import launch_models
    for s in list(launch_models.SOURCES) + list(hub_sources.values()):
        if s.key == key:
            return s
    raise LaunchError(f"no model {key!r}")


def resolve_version(source, label):
    """`source`'s version `label` (the suggested one when None)."""
    import launch_models
    vs = launch_models.versions(source)
    if not vs:
        raise LaunchError(f"{source.repo}: no GGUF versions found")
    if label:
        pick = next((v for v in vs if v["label"].lower() == label.lower()), None)
        if pick is None:
            raise LaunchError(f"{source.name} has no version {label!r} (it has {', '.join(v['label'] for v in vs)})")
        return pick
    return launch_models.default_version(source, vs)


# ---------------------------------------------------------------- the screens

HELP = {
    "start": "A preset is a launch you saved: its model, context, parallel requests and access, started as before.\n"
             "Set up from the beginning walks through every choice. Model files you already have: a folder, or a\n"
             ".gguf, from an earlier download or another program; nothing is copied, a GGUF is linked where it is.",
    "model": "Every model colibri runs. Type to search: a name, a family, a size (\"qwen\", \"glm flash\", \"deepseek\").\n"
             "The speed is what this computer should reach in a chat (its RAM and disk measured, the graphics\n"
             "card); the last column says whether it fits. 'tight', 'streams' and 'too large' are warnings, not a\n"
             "block: a model larger than the memory reads its experts from the disk, slower.\n"
             "The star marks the model colibri would pick here. A GGUF model opens its list of versions.\n"
             "The last row searches the Hugging Face Hub: any GGUF of an architecture colibri runs can be launched;\n"
             "its architecture is read from the file's first megabytes before anything is downloaded.\n"
             "Tab: model files you already have.",
    "version": "The versions of this model in its GGUF repository: fewer bits, a smaller download and less memory,\n"
               "a little less quality. The star marks the one colibri suggests. The size includes the MTP head when the\n"
               "repository has one. The download resumes if it stops; the GGUF is then linked, nothing is converted.",
    "folder": "Where the model's files go. A model already there is not downloaded again.",
    "context": "How much of the conversation the model keeps. More context takes more memory; automatic lets the\n"
               "engine choose what fits beside the model. c: type another value.",
    "pictures": "This model reads pictures through its vision tower, a file of its own (about a gigabyte).\n"
                "Off: the tower is not downloaded and the model reads text only.",
    "parallel": "How many requests are answered at the same time (coding tools often send several).\n"
                "Each one keeps its own conversation memory.",
    "access": "Who can reach the server. This computer: only programs here. Your network: other devices on it.\n"
              "A Cloudflare quick tunnel: a public https address (cloudflared must be installed).\n"
              "Tailscale: the devices of your tailnet (Tailscale must be connected).\n"
              "Beyond this computer an API key is made for you: clients send it as Authorization: Bearer KEY.\n"
              "p: the port.  k: the key on or off.",
    "tune": "Tuning measures a few engine settings on this computer (the CPU threads, the expert cache) and keeps\n"
            "one only when it answers more than 3% faster with the same text. The result is kept for this computer\n"
            "and model, and every later start uses it. The model loads again for each setting: several minutes,\n"
            "and the computer is busy meanwhile. No starts sooner; colibri launch --tune measures it any time later.",
}


def _pick(title, rows, step, help_key, **kw):
    r = screens.menu(title, rows, step=step, help_text=HELP.get(help_key, ""), **kw)
    if r == screens.QUIT:
        raise KeyboardInterrupt
    return r


def _say_error(title, step, text):
    r = screens.menu(title, [{"label": "Back", "value": 0}], step=step, subtitle=text)
    if r == screens.QUIT:
        raise KeyboardInterrupt


def _own_files(step):
    def check(t):
        p = os.path.expanduser(t.strip().strip('"'))
        if not os.path.exists(p):
            return "not found"
        if os.path.isfile(p) and not p.lower().endswith(".gguf"):
            return "a model folder, or a .gguf file"
        return None
    r = screens.ask("Your model files", "Folder or .gguf:", step=step, check=check, help_text=HELP["start"],
                    subtitle="a colibri model folder, or a GGUF (the first part of a split one)")
    if r == screens.QUIT:
        raise KeyboardInterrupt
    return None if r == screens.BACK else os.path.abspath(os.path.expanduser(r.strip().strip('"')))


def flow_for(choice):
    if choice.get("model_path"):
        flow = ["start", "context"]
    else:
        flow = ["start", "model"] + (["version"] if choice.get("source") else []) + ["folder", "context"]
    if choice.get("vision_available"):
        flow.append("pictures")
    return flow + ["parallel", "access", "tune", "save"]


def run_screens(m, choice, hub_sources):
    """The screens in order, Esc going back one. Fills `choice`; None when the user leaves from the first one."""
    import launch_models
    import setup_catalog
    import setup_flow
    import setup_hw
    step = "start"
    while True:
        flow = flow_for(choice)
        i = flow.index(step) if step in flow else 0
        label = f"step {i + 1} of {len(flow)}"

        def go(delta):
            f = flow_for(choice)
            j = f.index(step) + delta if step in f else 0
            return f[j] if 0 <= j < len(f) else (None if j < 0 else "done")

        if step == "start":
            presets = list_presets()
            rows = [{"label": p["name"], "right": plan_line(p["choice"]), "tone": "accent", "value": ("preset", n)}
                    for n, p in enumerate(presets)]
            if presets:
                rows = [{"label": "Saved presets", "header": True}] + rows + [{"label": "", "header": True}]
            rows += [{"label": "Set up from the beginning", "value": ("new", None)},
                     {"label": "Use model files I already have", "value": ("own", None)}]
            r = _pick("Start", rows, label, "start", subtitle=m.summary())
            if r == screens.BACK:
                return None
            kind, n = r
            if kind == "preset":
                choice.clear()
                choice.update(presets[n]["choice"], preset=presets[n]["name"])
                return choice
            if kind == "own":
                path = _own_files(label)
                if path is None:
                    continue
                choice.update(model_path=path, model=None, source=None, version=None, vision_available=False)
            else:
                choice.update(model_path=None)
            step = go(1)
        elif step == "model":
            r = _pick("Model", [], label, "model", subtitle=m.summary(), search=lambda t: model_rows(m, t),
                      keys={"tab": "own files"}, empty="nothing matches: enter on the last row searches the Hub")
            if r == screens.BACK:
                step = go(-1)
                continue
            if r == "tab":
                path = _own_files(label)
                if path is not None:
                    choice.update(model_path=path, model=None, source=None, version=None, vision_available=False)
                    step = "context"
                continue
            kind, value = r
            if kind == "entry":
                choice.update(model=value, source=None, version=None, vision_available=False)
                step = go(1)
                continue
            if kind == "hub":
                picked = hub_screen(value, label, hub_sources)
                if picked is None:
                    continue
                value = picked.key
            if choice.get("source") != value:
                choice.update(version=None)
            choice.update(source=value, model=None)
            step = "version"
        elif step == "version":
            s = source_by_key(choice["source"], hub_sources)
            screens.draw(screens.frame(f"{s.name}: version", label, f"reading {s.repo} on the Hugging Face Hub ..."))
            try:
                vs = launch_models.versions(s)
            except launch_models.HubError as error:
                _say_error("Version", label, str(error))
                step = "model"
                continue
            if not vs:
                _say_error("Version", label, f"{s.repo} has no model GGUF")
                step = "model"
                continue
            rows, sel = version_rows(m, s, vs)
            choices = [r for r in rows if not r.get("header")]
            if choice.get("version"):
                sel = next((n for n, r in enumerate(choices) if r["value"] == ("version", choice["version"])), sel)
            r = _pick(f"{s.name}: version", rows, label, "version", selected=sel,
                      subtitle=f"{s.repo}  ·  {len(vs)} versions  ·  {m.summary()}")
            if r == screens.BACK:
                step = "model"
                continue
            if r[0] == "entry":   # colibri's own form of the model: a catalog entry
                choice.update(model=r[1], version=None, vision_available=False, _from_source=choice["source"])
                choice["source"] = None
                step = "folder"
                continue
            v = next(x for x in vs if x["label"] == r[1])
            choice.update(version=r[1], vision_available=bool(v["extras"]["vision"]))
            step = go(1)
        elif step == "folder":
            if choice.get("model"):
                entry = setup_catalog.by_id(choice["model"])
                size, name = entry.disk_gb, entry.name
            else:
                s = source_by_key(choice["source"], hub_sources)
                v = resolve_version(s, choice.get("version"))
                size = (v["bytes"] + v["extra_bytes"]["mtp"] + v["extra_bytes"]["vision"]) / GB
                name, entry = f"{s.name} {v['label']}", None
            default = choice.get("data_dir") or setup_flow.models_root_for(entry, None)
            free = _free_under(default)

            def check(t, size=size):
                f = _free_under(os.path.abspath(os.path.expanduser(t.strip().strip('"'))))
                if f is not None and f < size * GB * 1.02:
                    return f"{f / GB:.0f} GB free there, the model needs {size:.0f} GB"
                return None
            r = screens.ask("Folder", "Models folder:", step=label, default=default, check=check, help_text=HELP["folder"],
                            subtitle=f"{name}: {size:.1f} GB to download" +
                            (f"  ·  {free / GB:.0f} GB free there" if free else ""))
            if r == screens.QUIT:
                raise KeyboardInterrupt
            if r == screens.BACK:
                if choice.get("_from_source"):
                    choice.update(source=choice.pop("_from_source"), model=None)
                    step = "version"
                else:
                    step = go(-1)
                continue
            choice["data_dir"] = os.path.abspath(os.path.expanduser(r.strip().strip('"')))
            step = go(1)
        elif step == "context":
            most = max_context(choice, hub_sources)
            rows = [{"label": ctx_label(n), "right": "the engine fits it beside the model" if not n else "", "value": n}
                    for n in CONTEXTS if not most or n <= most]
            cur = choice.get("context", 0)
            if cur not in CONTEXTS:
                rows.append({"label": ctx_label(cur), "right": "typed", "value": cur})
            sel = next((n for n, r in enumerate(rows) if r["value"] == cur), 0)
            r = _pick("Context", rows, label, "context", selected=sel, keys={"c": "type a value"})
            if r == screens.BACK:
                step = go(-1)
                continue
            if r == "c":
                t = screens.ask("Context", "Tokens (32k, 200000, 1m):", step=label,
                                check=lambda t: None if re.fullmatch(r"\s*\d+\s*[kKmM]?\s*", t or "") else "a number, 32k or 1m")
                if t not in (screens.BACK, screens.QUIT):
                    choice["context"] = parse_size(t)
                continue
            choice["context"] = r
            step = go(1)
        elif step == "pictures":
            rows = [{"label": "On: the model reads pictures", "right": "the vision tower is downloaded", "value": True},
                    {"label": "Off: text only", "right": "", "value": False}]
            r = _pick("Pictures", rows, label, "pictures", selected=0 if choice.get("vision", True) else 1)
            if r == screens.BACK:
                step = go(-1)
                continue
            choice["vision"] = r
            step = go(1)
        elif step == "parallel":
            rows = [{"label": f"{n} at a time" + (" (one conversation)" if n == 1 else ""), "value": n} for n in PARALLEL]
            sel = next((n for n, r in enumerate(rows) if r["value"] == choice.get("parallel", 1)), 0)
            r = _pick("Parallel requests", rows, label, "parallel", selected=sel)
            if r == screens.BACK:
                step = go(-1)
                continue
            choice["parallel"] = r
            step = go(1)
        elif step == "access":
            cf, ts = shutil.which("cloudflared"), shutil.which("tailscale")
            port = int(choice.get("port") or 8000)
            rows = [{"label": "This computer only", "right": f"http://127.0.0.1:{port}", "value": "local"},
                    {"label": "Your network", "right": f"http://{lan_address()}:{port}", "value": "lan"},
                    {"label": "Cloudflare quick tunnel", "right": "a public https address" if cf else "cloudflared is not installed",
                     "tone": "" if cf else "dim", "value": "cloudflare"},
                    {"label": "Tailscale", "right": "your tailnet" if ts else "tailscale is not installed",
                     "tone": "" if ts else "dim", "value": "tailscale"}]
            r = _pick("Access", rows, label, "access", selected=ACCESS.index(choice.get("access", "local")),
                      keys={"p": f"port {port}", "k": "key " + ("on" if choice.get("api_key") else "off")},
                      footer=("API key: " + choice["api_key"][:16] + "…") if choice.get("api_key") else "no API key")
            if r == screens.BACK:
                step = go(-1)
                continue
            if r == "p":
                t = screens.ask("Access", "Port:", step=label, default=str(port),
                                check=lambda t: None if t.isdigit() and 1 <= int(t) <= 65535 else "a port from 1 to 65535")
                if t not in (screens.BACK, screens.QUIT):
                    choice["port"] = int(t)
                continue
            if r == "k":
                choice["api_key"] = None if choice.get("api_key") else new_key()
                choice["_key_set"] = True
                continue
            choice["access"] = r
            if not choice.get("api_key") and (r == "cloudflare" or (r != "local" and not choice.get("_key_set"))):
                choice["api_key"] = new_key()   # a tunnel always takes one, even after k turned it off
            step = go(1)
        elif step == "tune":
            rows = [{"label": "No: start now", "right": "colibri launch --tune any time later", "value": False},
                    {"label": "Yes: tune colibri for this computer now", "right": "several minutes, the computer busy",
                     "value": True}]
            r = _pick("Tuning", rows, label, "tune", selected=1 if choice.get("tune") else 0)
            if r == screens.BACK:
                step = go(-1)
                continue
            choice["tune"] = r
            step = go(1)
        elif step == "save":
            default = choice.get("preset") or default_preset_name(choice, hub_sources)
            r = screens.ask("Save as a preset", "Name (empty: do not save):", step=label, default=default,
                            subtitle="Launch: " + plan_line(choice, hub_sources) + "\nenter launches")
            if r == screens.QUIT:
                raise KeyboardInterrupt
            if r == screens.BACK:
                step = go(-1)
                continue
            choice["save_preset"] = r.strip() or None
            return choice
        if step is None:
            return None
        if step == "done":
            return choice


def max_context(choice, hub_sources):
    """The most context the chosen model's family holds (0: not known)."""
    import setup_catalog
    import setup_flow
    try:
        if choice.get("model"):
            family = setup_catalog.by_id(choice["model"]).family
        elif choice.get("source"):
            family = source_by_key(choice["source"], hub_sources).family
        else:
            return 0
        return setup_flow.family_by_id(family).limits.max_context or 0
    except Exception:
        return 0


def _free_under(path):
    import setup_hw
    parent = path
    while parent and not os.path.isdir(parent):
        up = os.path.dirname(parent)
        if up == parent:
            break
        parent = up
    return setup_hw.disk_free(parent) if parent and os.path.isdir(parent) else None


def hub_screen(text, step, hub_sources):
    """The Hub's GGUF repositories for `text`; the chosen one as a Source (its architecture checked), or None."""
    import launch_models
    screens.draw(screens.frame("Hugging Face Hub", step, f"searching for “{text}” ..."))
    try:
        found = launch_models.search_hub(text)
    except launch_models.HubError as error:
        _say_error("Hugging Face Hub", step, str(error))
        return None
    rows = [{"label": repo, "right": f"{dl:,} downloads", "value": (repo, dl)} for repo, dl in found]
    while True:
        r = _pick(f"Hugging Face Hub: “{text}”", rows, step, "model", empty="no GGUF repository matches",
                  subtitle=f"{len(found)} GGUF repositories, the most downloaded first; the architecture is checked "
                           "when you choose")
        if r == screens.BACK:
            return None
        repo, dl = r
        screens.draw(screens.frame("Hugging Face Hub", step, f"reading the header of {repo} ..."))
        try:
            s = launch_models.hub_source(repo, dl)
        except (launch_models.HubError, OSError, ValueError) as error:
            _say_error("Hugging Face Hub", step, str(error))
            continue
        hub_sources[s.key] = s
        return s


# ---------------------------------------------------------------- the plan and the launch

def model_words(choice, hub_sources=None):
    if choice.get("model_path"):
        return os.path.basename(choice["model_path"].rstrip("/\\"))
    if choice.get("model"):
        try:
            import setup_catalog
            return setup_catalog.by_id(choice["model"]).name
        except (KeyError, ImportError):
            return choice["model"]
    if choice.get("source"):
        try:
            s = source_by_key(choice["source"], hub_sources or {})
            return f"{s.name} {choice.get('version') or s.default}"
        except LaunchError:
            return f"{choice.get('hub_repo') or choice['source']} {choice.get('version') or ''}".strip()
    return "?"


def plan_line(choice, hub_sources=None):
    key = "a key" if choice.get("api_key") else "no key"
    return (f"{model_words(choice, hub_sources)}  ·  context {ctx_label(choice.get('context', 0))}  ·  "
            f"{choice.get('parallel', 1)} at a time  ·  {ACCESS_WORDS[choice.get('access', 'local')]}, port "
            f"{choice.get('port', 8000)}, {key}")


def default_preset_name(choice, hub_sources):
    return re.sub(r"\s+", " ", model_words(choice, hub_sources)).strip()[:40]


def entry_of(choice, hub_sources):
    """The catalog entry id the launch sets up (a version becomes an entry, kept in models-added.json)."""
    import launch_models
    if choice.get("model"):
        return choice["model"]
    if choice.get("source"):
        known = {s.key for s in launch_models.SOURCES} | set(hub_sources)
        if choice["source"] not in known and choice.get("hub_repo"):
            s = launch_models.hub_source(choice["hub_repo"])
            hub_sources[s.key] = s
        s = source_by_key(choice["source"], hub_sources)
        if not s.verified:
            choice["hub_repo"] = s.repo
        v = resolve_version(s, choice.get("version"))
        choice["version"] = v["label"]
        return launch_models.entry_for(s, v, vision=choice.get("vision", True)).id
    return None


def bind_host(access):
    if access == "lan":
        return "0.0.0.0"
    if access == "tailscale":
        ip, why = tailscale_address()
        if not ip:
            raise LaunchError(why)
        return ip
    return "127.0.0.1"


def import_own(path):
    """A folder as it is; a GGUF linked into a model folder next to it (as `coli import` does), once."""
    if os.path.isdir(path):
        return path
    stem = re.sub(r"-\d{5}-of-\d{5}$", "", os.path.splitext(os.path.basename(path))[0])
    out = os.path.join(os.path.dirname(path), stem + ".colibri")
    if os.path.isfile(os.path.join(out, "gguf.json")) or os.path.isfile(os.path.join(out, "config.json")):
        return out
    rc = subprocess.call([sys.executable, os.path.join(HERE, "tools", "gguf_import.py"), path, out, "--mode", "link"],
                         stdout=subprocess.DEVNULL)
    if rc != 0:
        raise LaunchError(f"{path}: the GGUF could not be imported (`coli import {path}` shows why)")
    return out


def setup_namespace(choice, model_id, host, gpu="auto"):
    return argparse.Namespace(
        port=int(choice.get("port") or 8000), host=host, yes=True, json=False, pick=model_id,
        model_dir=import_own(choice["model_path"]) if choice.get("model_path") else None,
        reconfigure=True, list=False, dir=choice.get("data_dir"), no_gpu=gpu == "cpu",
        backend=gpu if gpu in ("cuda", "vulkan") else None, all=True, ctx=choice.get("context") or 0,
        via_windows="auto", no_verify=False, no_start=True, no_browser=True, background=False, no_measure=False)


def apply_choice(cfg, choice, host):
    """The run configuration with the launch's own settings: the key, the parallel requests, the hosts the server
    takes, the extra settings."""
    env = dict(cfg.get("env") or {})
    args = list(cfg.get("args") or [])
    for flag in ("--kv-slots", "--api-key"):
        while flag in args:
            k = args.index(flag)
            del args[k:k + 2]
    if choice.get("api_key"):
        env["COLI_API_KEY"] = choice["api_key"]
        env.pop("COLI_ALLOW_INSECURE_BIND", None)
    else:
        env.pop("COLI_API_KEY", None)
        if host not in ("127.0.0.1", "localhost"):
            env["COLI_ALLOW_INSECURE_BIND"] = "1"
    if host == "0.0.0.0":
        names = {lan_address(), socket.gethostname().lower(), socket.gethostname().lower() + ".local"}
        env["COLI_ALLOWED_HOSTS"] = ",".join(sorted(n for n in names if n))
    else:
        env.pop("COLI_ALLOWED_HOSTS", None)
    if int(choice.get("parallel") or 1) > 1:
        args += ["--kv-slots", str(int(choice["parallel"]))]
    for item in choice.get("settings") or []:
        key, _, value = item.partition("=")
        if value.lower() == "off":
            env.pop(key.strip(), None)
        else:
            env[key.strip()] = value
    launch_info = {k: v for k, v in choice.items() if k not in ("save_preset",) and not k.startswith("_")}
    return dict(cfg, env=env, args=args, launch=launch_info)


class StageUI:
    """setup_flow.UI for the launch's stages: what the setup says moves them forward."""

    RULES = ((re.compile(r"^(Engine:|engine ready|  engine|the engine|downloading the engine|checking the engine)"), "engine"),
             (re.compile(r"^(Download:|listing the files|resuming:|writing gguf\.json|seeded)"), "model"),
             (re.compile(r"^(Plan:|plan warning|Saved the run configuration|same as:)"), "settings"),
             (re.compile(r"^(Measured before|measuring|Measuring)"), "measure"))
    ORDER = [k for k, _ in STAGES]

    def __init__(self, view):
        self.view = view
        self.interactive = False
        self.quiet = False
        self.current = "engine"

    #: what the setup says that the launch says itself, at its end (the addresses, how to start and stop)
    QUIET = re.compile(r"^(Ready\. Start it with|Browser:|OpenAI base URL:|Anthropic base URL:|same as:|stop: |"
                       r"started in the background|Saved the run configuration|colibri setup$|Starting colibri)")

    def say(self, text=""):
        for line in str(text).splitlines() or [""]:
            s = line.strip()
            if self.QUIET.search(s) and not self.view.live:
                continue
            if os.environ.get("COLIBRI_TERMINAL") == "1":   # the terminal's command is colibri
                line = re.sub(r"`coli (\w)", r"`colibri \1", re.sub(r"\bcoli (setup|start|stop|status|logs)\b", r"colibri \1", line))
            for rule, stage in self.RULES:
                if rule.search(s) and self.ORDER.index(stage) >= self.ORDER.index(self.current):
                    self.current = stage
                    break
            if s.startswith("engine ready"):
                self.view.stage("engine", s.replace("engine ready: ", ""), done=True)
            elif s.startswith("Engine:"):
                self.view.stage("engine", s[len("Engine: "):])
            elif s.startswith("Download: already complete"):
                self.view.stage("model", "already here", done=True)
            elif s.startswith("Download:"):
                self.view.stage("model", s[len("Download: "):].split(";")[0], pct=0.0)
            elif s.startswith("writing gguf.json"):
                self.view.stage("model", "linking the GGUF (gguf.json)")
            elif s.startswith("Plan:"):
                self.view.stage("settings", s[len("Plan: "):])
            elif s.startswith(("Measured before", "measuring", "Measuring")):
                self.view.stage("measure", s)
            elif s.startswith("building:"):
                self.view.stage("engine", "building " + s[len("building: "):].split("  (")[0] + " (a few minutes)")
            elif s.startswith("Model:"):
                self.view.stage("engine", None)
            self.view.say(line)

    def progress(self, line, force=False):
        m = re.search(r"(\d+(?:\.\d+)?)%", line)
        pct = float(m.group(1)) if m else None
        text = re.sub(r"^\s*\[[#. ]+\]\s*\d+(?:\.\d+)?%\s*", "", line).strip()
        self.view.stage(self.current, text, pct=pct)

    def ask(self, question, default=""):
        return default

    def confirm(self, question, default=True):
        return default

    def _end_progress(self):
        pass


def launch(choice, *, gpu="auto", tui=True, open_page=False, restart=False, hub_sources=None, out=print, make_view=None):
    """Set up what `choice` says, serve it, open the access; then the monitor when `tui`. make_view(title, stages):
    another view of the stages than the terminal's (the desktop app's page: ui/app.py)."""
    import setup_flow
    hub_sources = hub_sources if hub_sources is not None else {}
    if choice.get("access") == "cloudflare" and not choice.get("api_key"):
        # a quick tunnel is a public address anyone can find: the server there always asks for a key
        raise LaunchError("a Cloudflare tunnel is a public address: it always takes an API key "
                          "(drop --no-api-key, or --new-key makes one)")
    host = bind_host(choice.get("access", "local"))
    port = int(choice.get("port") or 8000)
    cfg = setup_flow.load_config()
    running = setup_flow.server_status(cfg) if cfg and cfg.get("port") else {"state": "stopped"}
    if running["state"] in ("ready", "loading"):
        now = {k: v for k, v in ((cfg or {}).get("launch") or {}).items() if k not in ("preset",)}
        want = {k: v for k, v in choice.items() if k not in ONCE and not k.startswith("_")}
        if now == want and not restart and not choice.get("tune"):
            out(f"already serving: {plan_line(choice, hub_sources)}")
            for line in access_lines(cfg, choice, tunnel=False):
                out(line)
            if tui:
                run_monitor(cfg, choice)
            return 0
        if not restart:
            raise LaunchError("a model is serving " + ("now: tuning loads it again, add --restart"
                                                       if now == want else "with other choices: add --restart")
                              + ", or `colibri stop` first")
        out("stopping the model that is serving ...")
        setup_flow.stop_server(cfg, out=lambda *_: None)
        stop_tunnel()
        wait_port(int(cfg.get("port") or port), "127.0.0.1" if host == "0.0.0.0" else host)   # the same port again
    if not port_free(port, "127.0.0.1" if host == "0.0.0.0" else host):
        free = next_free_port(port + 1)
        out(f"port {port} is taken by another program: using {free}")
        choice["port"] = port = free
    view = (make_view(model_words(choice, hub_sources), STAGES) if make_view else
            screens.Stages(model_words(choice, hub_sources), STAGES, live=tui and screens.interactive()))
    try:
        view.stage("engine", "looking at this computer")
        model_id = entry_of(choice, hub_sources)
        ns = setup_namespace(choice, model_id, host, gpu)
        setup_flow.cmd_setup(ns, ui=StageUI(view))
        cfg = setup_flow.load_config()
        if not cfg or cfg.get("status") != "ready":
            raise LaunchError("the setup did not finish (`coli logs setup` shows why)")
        cfg = setup_flow.save_config(apply_choice(cfg, choice, host))
        view.stage("settings", f"context {ctx_label(choice.get('context', 0))}, {choice.get('parallel', 1)} at a time, "
                               f"{setup_flow.BACKEND_NAME.get(cfg.get('backend'), cfg.get('backend'))}", done=True)
        if choice.get("tune"):
            view.stage("tune", "measuring a few settings on this computer (several minutes)")
            ok, words = tune_here(cfg, lambda text: view.stage("tune", text))
            view.stage("tune", words, done=ok, warn=not ok)
            if not ok:
                view.note(f"the tuning did not finish ({words}): the default settings stay; "
                          f"`coli logs tune` shows why")
        view.stage("start", "starting the server")
        status = setup_flow.start_server(cfg, background=True, open_browser=open_page,
                                         out=view.say if view.live else (lambda *_: None), wait=8.0)
        cfg = setup_flow.load_config() or cfg
        began = time.time()
        while status.get("state") != "ready":
            if time.time() - began > 3600:
                raise LaunchError("the model did not finish loading in an hour; `coli logs` shows where it is")
            time.sleep(1.0)
            status = setup_flow.server_status(cfg)
            if status["state"] == "stopped":
                raise LaunchError("the server stopped while loading the model:\n" +
                                  setup_flow.tail_file(setup_flow.log_path("serve"), 15))
            view.stage("start", f"loading the model ({int(time.time() - began)} s)")
        view.stage("start", f"serving on port {cfg['port']}", done=True)
        lines = access_lines(cfg, choice, tunnel=True)
        view.stage("access", lines[0].strip(), done=True)
        if choice.get("save_preset"):
            save_preset(choice["save_preset"], choice)
            view.note(f"saved as the preset “{choice['save_preset']}”: colibri launch --preset \"{choice['save_preset']}\"")
        elif choice.get("preset"):
            try:
                touch_preset(choice["preset"])
            except LaunchError:
                pass
    finally:
        view.finish()
    if view.live:
        screens.clear()
    out(f"colibri is serving {model_words(choice, hub_sources)}")
    for line in lines:
        out(line)
    out("  connect a coding tool:  colibri connect")
    out("  stop it:                colibri stop")
    if tui:
        run_monitor(cfg, choice)
    return 0


def tune_args(cfg):
    """`coli tune` for the configuration the setup wrote: its model, its context, its backend (--gpu auto for CUDA;
    Vulkan and the CPU through the configuration's environment, as `coli start` runs it)."""
    import setup_flow
    args = ["tune", "--model", cfg["model_dir"]]
    if cfg.get("backend") == "cuda":
        args += ["--gpu", "auto"]
    ctx = setup_flow.saved_ctx(cfg)
    if ctx:
        args += ["--ctx", str(int(ctx))]
    return args


def tune_here(cfg, progress=lambda text: None):
    """Measure this computer with `coli tune` before the server starts (the model is not loaded twice at once). The
    profile it accepts is kept for this computer, model and engine (autotune.py) and every later start applies it
    (--auto-tier). (ok, words for the stage); a failure leaves the default settings, it never stops the launch."""
    import setup_flow
    env = dict(cfg.get("env") or {})
    env.update(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    log = setup_flow.log_path("tune")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    last = verdict = ""
    try:
        with open(log, "w", encoding="utf-8", errors="replace") as f:
            proc = subprocess.Popen([sys.executable, cfg["launcher"]] + tune_args(cfg), env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
            for line in proc.stdout:
                f.write(line)
                text = re.sub(r"\x1b\[[0-9;]*m", "", line).strip()
                if text:
                    last = text
                    if text.startswith(("✓ accepted", "✓ baseline retained")):
                        verdict = text[2:]
                    progress(text[:100])
            code = proc.wait()
    except OSError as error:
        return False, str(error)
    if code != 0:
        return False, last or f"coli tune exited with {code}"
    # "accepted <winner>: ..." or "baseline retained: no candidate cleared ...": the defaults are the fastest here
    return True, "tuned for this computer: " + (verdict[:90] if verdict else "the profile is saved")


def access_lines(cfg, choice, tunnel=True):
    port = int(cfg["port"])
    lines = [f"  API:   http://127.0.0.1:{port}/v1", f"  chat:  http://127.0.0.1:{port + 790}"]
    access = choice.get("access", "local")
    if access == "lan":
        lines.insert(0, f"  on your network: http://{lan_address()}:{port}/v1")
    elif access == "cloudflare" and tunnel:
        public, why = start_tunnel(port)
        lines.insert(0, f"  public: {public}/v1" if public else f"  tunnel: {why}")
    elif access == "tailscale":
        ip, why = tailscale_address()
        lines.insert(0, f"  on your tailnet: http://{ip}:{port}/v1" if ip else f"  tailscale: {why}")
    if choice.get("api_key"):
        lines.append(f"  key:   {choice['api_key'][:14]}…   (colibri key prints it)")
    elif access != "local":
        lines.append("  no API key: anyone who reaches this address can use the model (--new-key makes one)")
    return lines


def tui_path(cfg=None):
    names = ["colibri-tui" + (".exe" if os.name == "nt" else "")]
    places = [os.environ.get("COLI_ENGINE_DIR"), ((cfg or {}).get("env") or {}).get("COLI_ENGINE_DIR"), HERE]
    for d in places:
        for n in names:
            if d and os.path.isfile(os.path.join(d, n)):
                return os.path.join(d, n)
    return None


def run_monitor(cfg, choice):
    """The monitor (monitor.py) on the server: c opens the chat (colibri-tui), w the chat page in the browser, s stops the model, q leaves it serving."""
    import monitor
    import setup_flow
    key = choice.get("api_key") or (cfg.get("env") or {}).get("COLI_API_KEY")
    exe = tui_path(cfg)

    def chat():
        if not exe:
            print(f"the chat at the terminal (colibri-tui) is not in this install: http://127.0.0.1:{int(cfg['port']) + 790}"
                  " is the chat page. Any key goes back.")
            screens.read_key()
            return
        env = dict(os.environ, COLI_SERVER=f"http://127.0.0.1:{cfg['port']}")
        if key:
            env["COLI_API_KEY"] = key
        subprocess.call([exe, "--server", env["COLI_SERVER"]], env=env)
    if not screens.interactive():
        return
    if monitor.run(cfg, key, chat):
        setup_flow.stop_server(cfg, out=print)
        if stop_tunnel():
            print("  stopped the tunnel")
        return
    print("The model keeps serving: `colibri stop` stops it, `colibri monitor` opens this again.")


# ---------------------------------------------------------------- the command

EXAMPLES = """examples:
  colibri launch                          the screens: choose, set up, serve, monitor
  colibri launch qwen4                    Qwen4-35B-A3B, its suggested version
  colibri launch glm-5.3-flash UD-IQ2_XXS a model and one of its versions
  colibri launch unsloth/Qwen3.6-35B-A3B-GGUF UD-Q3_K_XL   any GGUF repository on the Hub
  colibri launch ~/models/my.gguf         a GGUF you already have (linked, not copied)
  colibri launch work                     a preset you saved as "work"
  colibri plan qwen4                      what `colibri launch qwen4` would do; nothing changes
  colibri status    colibri stop    colibri key    colibri presets    colibri connect
"""


def add_parser(sub):
    _launch_args(sub.add_parser("launch", help="choose a model, set it up, serve it and open the monitor",
                                description=__doc__.split("\n\n")[0], epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter))
    k = sub.add_parser("key", help="the API key of the model serving now (or of a preset)")
    k.add_argument("preset", nargs="?")
    k.add_argument("--new", action="store_true", help="make a new key for the model serving now (it restarts)")
    ps = sub.add_parser("presets", help="the launches you saved: list them, delete one")
    ps.add_argument("what", nargs="?", choices=("list", "delete", "show"), default="list")
    ps.add_argument("name", nargs="?")
    ps.add_argument("--output", choices=["human", "json"], default="human")


def _launch_args(p):
    p.add_argument("model_pos", nargs="?", metavar="MODEL",
                   help="a model (any part of its name), a Hub repository (owner/name), a .gguf or a model folder, or a preset")
    p.add_argument("version_pos", nargs="?", metavar="VERSION", help="a GGUF model's version (UD-Q4_K_XL, Q8_0, ...)")
    g = p.add_argument_group("the model")
    g.add_argument("--preset", help="start a saved preset")
    g.add_argument("--model", help="a model's name or id, any part of it, or a Hub repository (owner/name)")
    g.add_argument("--version", help="a GGUF model's version (UD-Q4_K_XL, Q8_0, ...); default: the suggested one")
    g.add_argument("--model-path", help="model files you already have: a folder, or a .gguf (linked, not copied)")
    g.add_argument("--data-dir", help="where new downloads go")
    g.add_argument("--context", help="32k, 64k, 128k, 1m, a number of tokens, or auto")
    g.add_argument("--no-pictures", action="store_true", help="a model with a vision tower: text only, the tower not downloaded")
    g.add_argument("--parallel", type=int, help="requests answered at the same time (1 to 64)")
    g.add_argument("--gpu", default="auto", choices=["auto", "cuda", "vulkan", "metal", "cpu"],
                   help="the backend (auto: chosen, and measured where two can run)")
    g.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="an engine setting (repeat; KEY=off removes it), e.g. --set COLI_KV_FP8=1")
    a = p.add_argument_group("who can use it")
    a.add_argument("--access", choices=ACCESS, help="local: this computer; lan: your network; cloudflare: a quick tunnel; "
                                                     "tailscale: your tailnet")
    a.add_argument("--port", type=int, help="the API's port (default 8000; the chat page is on port + 790)")
    a.add_argument("--api-key", help="the key clients must send (made for you beyond this computer)")
    a.add_argument("--api-key-env", metavar="NAME", help="read the key from this environment variable")
    a.add_argument("--new-key", action="store_true", help="make a new key")
    a.add_argument("--no-api-key", action="store_true", help="no key: beyond this computer anyone who reaches the port can use it")
    o = p.add_argument_group("running")
    o.add_argument("--save-preset", metavar="NAME", help="save these choices under this name")
    o.add_argument("--restart", action="store_true", help="stop a model serving other choices first")
    o.add_argument("--tune", action="store_true",
                   help="tune colibri for this computer before it serves (several minutes; kept for later starts)")
    o.add_argument("--no-tui", action="store_true", help="no screens and no monitor: serve, print the address, return")
    o.add_argument("--open", action="store_true", help="open the chat page in the browser once it serves")
    o.add_argument("--yes", action="store_true", help="no questions")
    o.add_argument("--plan", action="store_true", help="show what would happen and exit; nothing changes")
    o.add_argument("--output", choices=["human", "json"], default="human")
    m = p.add_argument_group("manage")
    m.add_argument("--list-presets", action="store_true")
    m.add_argument("--delete-preset", metavar="NAME")
    m.add_argument("--status", action="store_true", help="what is serving now")
    m.add_argument("--again", action="store_true", help="the last launch again, with the engine and terminal installed "
                                                        "now (after colibri update)")
    m.add_argument("--stop", action="store_true", help="stop what is serving (and its tunnel)")
    m.add_argument("--show-key", action="store_true", help="print the running launch's key (or --preset NAME's)")
    return p


def plan_main(argv):
    """`colibri plan MODEL [VERSION] [launch's options]`: what `colibri launch` would do with the same words.
    (`coli plan --model DIR`, the memory planner of a model folder, is unchanged.)"""
    p = argparse.ArgumentParser(prog="colibri plan", description=plan_main.__doc__.split("\n")[0],
                                epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    _launch_args(p)
    a = p.parse_args(argv)
    a.cmd = "plan"
    return run(a)


def positional(a):
    """`colibri launch WORD [VERSION]`: WORD is a preset's name, a .gguf or a folder on disk, or a model."""
    word = getattr(a, "model_pos", None)
    if not word:
        return
    if not a.version and getattr(a, "version_pos", None):
        a.version = a.version_pos
    if not a.preset and any(p.get("name", "").lower() == word.lower() for p in list_presets()):
        a.preset = word
    elif os.path.exists(os.path.expanduser(word)) and (os.path.isdir(os.path.expanduser(word)) or word.lower().endswith(".gguf")):
        a.model_path = a.model_path or word
    else:
        a.model = a.model or word


def relaunch(**changes):
    """The last launch again (stopped first if it serves), with what is installed now: `colibri update` ends with
    it when it restarts the model on the new engine and terminal. Its choices, `changes` applied.
    An engine an update just installed is on trial until it serves: if the model does not start on it, the engine
    before it is taken back (as `colibri update --rollback`) and the model started on that one."""
    import setup_components as sc
    import setup_flow
    info = dict((setup_flow.load_config() or {}).get("launch") or {})
    if not info:
        raise LaunchError("nothing was launched yet: colibri launch")
    info.update(changes)
    home = setup_flow.setup_home()
    trial = sc.update_state(home).get("unproven")
    try:
        launch(dict(info), tui=False, restart=True)
    except LaunchError as error:
        if not trial:
            raise
        import commands
        print(f"  the model did not start on the new engine ({str(error).splitlines()[0]}): back to the one before")
        _end_trial(home)
        if commands.rollback(home) != 0:
            raise
        launch(dict(info), tui=False, restart=True)
        return 0
    if trial:
        _end_trial(home)
    return 0


def _end_trial(home):
    import setup_components as sc
    state = sc.update_state(home)
    if state.pop("unproven", None):
        sc.save_update_state(state, home)


def cmd_key(a):
    import setup_flow
    cfg = setup_flow.load_config() or {}
    if a.new:
        key = new_key()
        relaunch(api_key=key)
        print(key)
        return 0
    if a.preset:
        key = load_preset(a.preset)["choice"].get("api_key")
    else:
        key = (cfg.get("launch") or {}).get("api_key") or (cfg.get("env") or {}).get("COLI_API_KEY")
    print(key or "no key: requests are taken without one")
    return 0


def cmd_presets(a):
    if a.what in ("delete", "show") and not a.name:
        raise LaunchError(f"colibri presets {a.what} NAME")
    if a.what == "delete":
        delete_preset(a.name)
        print(f"  deleted the preset \u201c{a.name}\u201d")
        return 0
    if a.what == "show":
        p = load_preset(a.name)
        print(f"  {p['name']}: {plan_line(p['choice'])}")
        print(f"  start it: colibri launch \"{p['name']}\"")
        return 0
    ps = list_presets()
    if a.output == "json":
        print(json.dumps([dict(p, choice={k: v for k, v in p["choice"].items() if k != "api_key"}) for p in ps], indent=1))
    elif not ps:
        print("  no presets yet: the last screen of colibri launch saves one")
    else:
        for p in ps:
            print(f"  {p['name']:<28} {plan_line(p['choice'])}")
        print("\n  start one: colibri launch NAME")
    return 0


def _emit(a, data, human):
    if a.output == "json":
        print(json.dumps(data, indent=1, default=str))
    else:
        for line in human:
            if line:
                print(line)


def manage(a):
    import setup_flow
    cfg = setup_flow.load_config()
    if a.list_presets:
        ps = list_presets()
        _emit(a, [dict(p, choice={k: v for k, v in p["choice"].items() if k != "api_key"}) for p in ps],
              [f"  {p['name']:<28} {plan_line(p['choice'])}" for p in ps]
              or ["  no presets yet: the last screen of colibri launch saves one"])
        return 0
    if a.delete_preset:
        delete_preset(a.delete_preset)
        print(f"  deleted the preset “{a.delete_preset}”")
        return 0
    if a.status:
        st = setup_flow.server_status(cfg) if cfg and cfg.get("port") else {"state": "stopped"}
        info = (cfg or {}).get("launch") or {}
        human = [f"  {st['state']}: " + (plan_line(info) if info else (cfg or {}).get("model_dir", "nothing set up yet"))]
        if st["state"] != "stopped":
            human += access_lines(cfg, info, tunnel=False)
        if st.get("tokens_per_second"):
            human.append(f"  last answer: {st['tokens_per_second']:g} tok/s")
        _emit(a, dict(st, launch={k: v for k, v in info.items() if k != "api_key"}), human)
        return 0
    if a.stop:
        if cfg and cfg.get("port"):
            setup_flow.stop_server(cfg)
        if stop_tunnel():
            print("  stopped the tunnel")
        return 0
    if getattr(a, "again", False):
        return relaunch()
    if a.show_key:
        if a.preset:
            key = load_preset(a.preset)["choice"].get("api_key")
        else:
            key = ((cfg or {}).get("launch") or {}).get("api_key") or ((cfg or {}).get("env") or {}).get("COLI_API_KEY")
        print(key or "no key: this launch takes requests without one")
        return 0
    return None


def main(a):
    positional(a)
    if getattr(a, "cmd", "") == "plan":
        a.plan = True
    done = manage(a)
    if done is not None:
        return done
    hub_sources = {}
    choice = {}
    if a.preset:
        choice.update(load_preset(a.preset)["choice"], preset=load_preset(a.preset)["name"])
    if a.model_path:
        choice.update(model_path=os.path.abspath(os.path.expanduser(a.model_path)), model=None, source=None)
    if a.data_dir:
        choice["data_dir"] = os.path.abspath(os.path.expanduser(a.data_dir))
    if a.context is not None:
        choice["context"] = parse_size(a.context)
    if a.parallel is not None:
        if not 1 <= a.parallel <= 64:
            raise LaunchError("--parallel is from 1 to 64")
        choice["parallel"] = a.parallel
    if a.no_pictures:
        choice["vision"] = False
    if getattr(a, "tune", False):
        choice["tune"] = True
    if a.access:
        choice["access"] = a.access
    if a.port:
        choice["port"] = a.port
    if a.set:
        choice["settings"] = list(choice.get("settings") or []) + a.set
    if a.api_key or a.api_key_env:
        choice["api_key"] = a.api_key or os.environ.get(a.api_key_env or "", "")
        if not choice["api_key"]:
            raise LaunchError(f"${a.api_key_env} is empty")
    elif a.new_key:
        choice["api_key"] = new_key()
    elif a.no_api_key:
        choice["api_key"] = None
    for k, v in (("access", "local"), ("port", 8000), ("parallel", 1), ("context", 0)):
        choice.setdefault(k, v)
    if "api_key" not in choice:
        choice["api_key"] = new_key() if choice["access"] != "local" else None
    if a.save_preset:
        choice["save_preset"] = a.save_preset

    flags_only = a.no_tui or a.yes or a.plan or a.preset or a.model or a.model_path or a.output == "json"
    use_screens = screens.interactive() and not flags_only
    quiet = a.output == "json"
    m = None
    if use_screens or a.model or not (choice.get("model") or choice.get("model_path") or choice.get("source")):
        m = Machine(choice.get("data_dir"), a.gpu, out=(lambda *_: None) if quiet else print)
    if a.model:
        kind, value, version = find_model(m, a.model, a.version)
        if kind == "hub":
            import launch_models
            s = launch_models.hub_source(value)
            hub_sources[s.key] = s
            kind, value = "source", s.key
        if kind == "source" and version:   # a version that is colibri's own form: "int4", "original", "fp8"
            src = source_by_key(value, hub_sources)
            other = next((cid for cid, words in src.also if version.lower() in words.lower()), None)
            if other:
                kind, value = "entry", other
        if kind == "entry":
            choice.update(model=value, source=None, version=None)
        else:
            if not version:   # the version that suits this computer
                import launch_models
                src = source_by_key(value, hub_sources)
                version = m.suggest(src, launch_models.versions(src))["label"]
            choice.update(source=value, model=None, version=version)
    if use_screens:
        try:
            if not run_screens(m, choice, hub_sources):
                screens.clear()
                return 0
        except KeyboardInterrupt:
            screens.clear()
            print("Left colibri launch: nothing was started.")
            return 0
        screens.clear()
    elif not (choice.get("model") or choice.get("model_path") or choice.get("source")):
        if not (a.yes or a.plan):
            raise LaunchError("no terminal to show the screens in: name the model (--model, --preset, --model-path), "
                              "or add --yes for the one colibri picks here")
        rec = next((r for r in m.rows if r.get("recommended")), None)
        if rec is None:
            raise LaunchError("no model fits this computer: `colibri launch` lists them all")
        choice["model"] = rec["entry"].id

    if a.plan:
        return show_plan(a, m, choice, hub_sources)
    if not use_screens and not a.yes:
        need = download_needed(choice, hub_sources)
        if need and screens.interactive() and not quiet:
            answer = input(f"{model_words(choice, hub_sources)}: {need:.1f} GB to download (it resumes if it stops). "
                           "Go on? [Y/n] ").strip().lower()
            if answer not in ("", "y", "yes", "s", "si"):
                print("Nothing was started.")
                return 0
        elif need:
            raise LaunchError(f"this downloads {need:.1f} GB ({model_words(choice, hub_sources)}): add --yes to go on "
                              "(`colibri plan` shows the rest)")
    return launch(choice, gpu=a.gpu, tui=not a.no_tui and screens.interactive() and not quiet,
                  open_page=a.open, restart=a.restart or use_screens, hub_sources=hub_sources,
                  out=(lambda *_: None) if quiet else print)


def download_needed(choice, hub_sources):
    """The GB a launch of `choice` downloads (0 when the files are here or are your own)."""
    import launch_models
    import setup_catalog
    import setup_download
    import setup_flow
    if choice.get("model_path"):
        return 0.0
    if choice.get("model"):
        entry = setup_catalog.by_id(choice["model"])
    elif choice.get("source"):
        s = source_by_key(choice["source"], hub_sources)
        entry = launch_models.entry_for(s, resolve_version(s, choice.get("version")),
                                        vision=choice.get("vision", True), save=False)
    else:
        return 0.0
    d = os.path.join(setup_flow.models_root_for(entry, choice.get("data_dir")), entry.id)
    return 0.0 if setup_download.is_complete(d) else entry.disk_gb


def show_plan(a, m, choice, hub_sources):
    import launch_models
    import setup_catalog
    import setup_download
    import setup_flow
    entry = None
    if choice.get("model"):
        entry = setup_catalog.by_id(choice["model"])
    elif choice.get("source"):
        s = source_by_key(choice["source"], hub_sources)
        entry = launch_models.entry_for(s, resolve_version(s, choice.get("version")),
                                        vision=choice.get("vision", True), save=False)
    if m is None and entry is not None:
        m = Machine(choice.get("data_dir"), a.gpu, out=(lambda *_: None) if a.output == "json" else print)
    row = m.judge(entry) if (m and entry) else None
    missing = None
    if entry:
        d = os.path.join(setup_flow.models_root_for(entry, choice.get("data_dir")), entry.id)
        missing = 0.0 if setup_download.is_complete(d) else entry.disk_gb
    data = {"choice": {k: v for k, v in choice.items() if k != "api_key"}, "key": bool(choice.get("api_key")),
            "model": entry.name if entry else choice.get("model_path"), "files": list(entry.include) if entry else None,
            "repo": entry.repo if entry else None, "download_gb": missing,
            "estimate": (row or {}).get("est"), "fits": (row or {}).get("status")}
    _emit(a, data, [f"  {plan_line(choice, hub_sources)}",
                    f"  model:    {entry.name} ({entry.repo})" if entry else f"  model:    {choice.get('model_path')}",
                    f"  files:    {', '.join(entry.include) or 'the whole repository'}" if entry else "",
                    "  download: " + ("nothing, the files are here" if missing == 0 else
                                      (f"{missing:.1f} GB, resumable" if missing else "your files, linked")),
                    (f"  expected: ~{row['est']['tok_s']:g} tok/s, {row['est']['where']}" if row and row.get("est")
                     else f"  expected: {row['reason']}" if row else ""),
                    "  (nothing changed; colibri launch with the same words does it)"])
    return 0


def run(a):
    try:
        if a.cmd == "key":
            return cmd_key(a)
        if a.cmd == "presets":
            return cmd_presets(a)
        return main(a)
    except LaunchError as error:
        print(f"colibri {a.cmd}: {error}", file=sys.stderr)
        return 2
