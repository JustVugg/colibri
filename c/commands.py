"""The terminal's other commands: update, components, models, downloads, monitor, complete.

    colibri update [--check] [--rollback]      the newest engine package for this computer (and the terminal), from
                                               the release's signed index; the engine switches only after it starts
    colibri components [list|verify|plan]      the engine packages on disk, each file checked; which one fits here
    colibri models [list|inspect|remove|move]  the models on disk: their size, the engine, where they are
    colibri downloads                          a download in progress, its speed; `colibri launch` resumes it
    colibri monitor                            the monitor (colibri-tui) on the running model
    colibri complete bash|zsh|fish|powershell  a tab-completion script for the colibri command
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

GB = 1_000_000_000


class CommandError(RuntimeError):
    pass


def _version():
    try:
        import setup_flow
        return setup_flow.current_version()
    except Exception:
        return "0"


def _say_json(a, data, human):
    if getattr(a, "output", "human") == "json":
        print(json.dumps(data, indent=1, default=str))
    else:
        for line in human:
            print(line)


# ---------------------------------------------------------------- update

def engine_test(folder, artifact):
    """The engine starts (its libraries found, it answers --version or prints its usage): (ok, words)."""
    exe = os.path.join(folder, artifact + (".exe" if os.name == "nt" else ""))
    if not os.path.isfile(exe):
        return False, f"{exe} is missing"
    try:
        r = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL,
                           env=dict(os.environ, COLI_CUDA="0", COLI_VULKAN="0"))
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, str(error)
    loader = r.returncode in (127, -11, -6, 3221225781, -1073741515, 3221225477)
    text = (r.stdout + r.stderr).strip().splitlines()
    if loader or "error while loading shared libraries" in (r.stdout + r.stderr):
        return False, (text[-1] if text else f"exit {r.returncode}")
    words = [t for t in text if not t.startswith("[")] or text   # "[OMP] ..." notes come before the version
    return True, (words[0][:80] if words else f"exit {r.returncode}")


def cmd_update(a):
    import setup_components as sc
    import setup_flow
    home = setup_flow.setup_home()
    if a.rollback:
        return rollback(home)
    index, base = sc.load_index("latest" if not a.version else a.version, allow_older=bool(a.version))
    newest = index.get("version") or "?"
    mine = _version()
    cfg = setup_flow.load_config() or {}
    current = sc.current_engine_dir(home)
    manifest = None
    if current:
        try:
            manifest = sc.verify_package(current)
        except sc.ComponentError:
            manifest = None
    lines = [f"  this terminal: colibri {mine}", f"  the release:   colibri {newest} ({base})"]
    have = (manifest or {}).get("version")
    lines.append(f"  engine package: {os.path.basename(current) if current else 'none yet'}"
                 + (f" ({have})" if have else ""))
    newer_engine = bool(manifest) and sc.version_tuple(newest) > sc.version_tuple(have)
    skipped = newest in (sc.update_state(home).get("skipped") or [])
    if newer_engine and skipped and not a.force:
        newer_engine = False   # rolled back on this computer: not offered again unless --force
        lines.append(f"  the engine of colibri {newest} was rolled back here: `colibri update --force` takes it anyway")
    newer_terminal = sc.version_tuple(newest) > sc.version_tuple(mine)
    if a.check or a.output == "json":
        _say_json(a, {"terminal": mine, "release": newest, "engine": have, "engine_update": newer_engine,
                      "terminal_update": newer_terminal}, lines + [
            "  " + ("an engine update is ready: colibri update" if newer_engine else
                    "the engine is the newest" if manifest else "no engine yet: colibri launch fetches the one for this computer"),
            "  " + ("a terminal update is ready: colibri update" if newer_terminal else "the terminal is the newest")])
        return 0
    for l in lines:
        print(l)
    if not newer_engine and not newer_terminal and not a.force:
        print("  everything is the newest")
        return 0
    serving = bool(cfg.get("port")) and setup_flow.server_status(cfg)["state"] in ("ready", "loading")
    switched = staged = False
    if manifest and (newer_engine or a.force):
        entry = next((e for e in index.get("engines", []) if e.get("platform") == manifest.get("platform")
                      and e.get("flavor") == manifest.get("flavor")
                      and sorted(e.get("engines") or []) == sorted(manifest.get("engines") or [])), None)
        if entry is None:
            print("  the release has no package of this kind any more: `colibri launch` picks the one for this computer")
        else:
            folder = sc.install(entry, base, home, newest)
            artifact = os.path.splitext(os.path.basename(cfg.get("engine") or ""))[0]   # the engine serving here
            if artifact not in (manifest.get("engines") or []):
                artifact = (manifest.get("engines") or ["colibri"])[0]
            ok, words = engine_test(folder, artifact)
            if not ok:
                print(f"  the new engine did not start ({words}): keeping {os.path.basename(current)}")
                return 1
            print(f"  the new engine starts ({words})")
            switch_engine(cfg, current, folder)
            switched = True
            state = sc.update_state(home)
            state.pop("pinned", None)    # a rollback's choice ends with the engine installed now
            state["unproven"] = folder   # until the model serves on it (launch.relaunch takes the one before if not)
            sc.save_update_state(state, home)
            print(f"  now using {os.path.basename(folder)}; the one before stays for `colibri update --rollback`")
    if newer_terminal or a.force:
        staged = update_terminal(index, base, newest)
    if not (switched or staged):
        return 0
    if not serving:
        prune_old(home)
        return 0
    if not want_restart(a):
        print("  the model serving now keeps the old engine until it restarts: colibri launch --again")
        return 0   # the old packages stay while it runs: the next update takes them away
    import launch as launcher
    cfg = setup_flow.load_config() or {}
    if staged:
        # the new terminal takes this one's place only when colibri starts again: the model is stopped here, and
        # the colibri command (the install script's) swaps the terminal in and runs `colibri launch --again`
        if os.environ.get("COLIBRI_SHIM") != "2":
            print("  the model keeps the old engine until it restarts: run `colibri launch --again` after this")
            return 0
        print(f"  stopping the model, to start it again on colibri {newest}")
        setup_flow.stop_server(cfg, out=lambda *_: None)
        launcher.stop_tunnel()
        if cfg.get("port"):
            launcher.wait_port(int(cfg["port"]))   # it starts again on the same port, the one the apps know
        prune_old(home)
        return RELAUNCH
    print("  starting the model again on the new engine")
    launcher.relaunch()
    prune_old(home)
    return 0


#: `colibri update`'s exit code when it stopped the model for the colibri command to start it again on the terminal
#: it staged (install.sh / install.ps1 write that command: it swaps terminal.next in, then `colibri launch --again`)
RELAUNCH = 75


def want_restart(a):
    """Whether to restart the model serving now on what the update installed: --restart / --no-restart, else
    asked at a terminal (yes by default), else no."""
    if getattr(a, "restart", False):
        return True
    if getattr(a, "no_restart", False) or not (sys.stdin.isatty() and sys.stdout.isatty()):
        return False
    try:
        answer = input("  a model is serving on the old engine: start it again on the new one now? [Y/n] ")
    except EOFError:
        return False
    return answer.strip().lower() in ("", "y", "yes")


def _manifest(folder):
    import setup_components as sc
    try:
        with open(os.path.join(folder, sc.MANIFEST_NAME), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def prune_old(home):
    """The engine packages of the kind in use but the current one and the one before it (the rollback's), removed."""
    import setup_components as sc
    import setup_flow
    cfg = setup_flow.load_config() or {}
    now = os.path.dirname(cfg.get("engine") or "")
    like = _manifest(now)
    if not like:
        return []
    before = [sc.update_state(home).get("previous"), os.path.dirname(cfg.get("previous_engine") or "")]
    gone = sc.prune(home, like, [now, *before])
    if gone:
        print(f"  removed {len(gone)} older engine package{'s' if len(gone) > 1 else ''}: "
              + ", ".join(os.path.basename(g) for g in gone))
    return gone


def switch_engine(cfg, old, new):
    import setup_components as sc
    import setup_flow
    if old and old != new:   # kept apart from setup.json, which every launch's setup writes anew
        state = sc.update_state()
        state["previous"] = old
        sc.save_update_state(state)
    if not cfg:
        return
    old_engine = cfg.get("engine") or ""
    name = os.path.basename(old_engine)
    cfg = dict(cfg, engine=os.path.join(new, name), previous_engine=old_engine)
    env = dict(cfg.get("env") or {})
    if env.get("COLI_ENGINE_DIR"):
        env["COLI_ENGINE_DIR"] = new
    if env.get("COLI_VK_SHADERS"):
        env["COLI_VK_SHADERS"] = os.path.join(new, "shaders")
    cfg["env"] = env
    setup_flow.save_config(cfg)


def rollback(home):
    import setup_components as sc
    import setup_flow
    cfg = setup_flow.load_config() or {}
    now = os.path.dirname(cfg.get("engine") or "")
    here = _manifest(now)
    before = sc.update_state(home).get("previous") or os.path.dirname(cfg.get("previous_engine") or "")
    prev = os.path.join(before, os.path.basename(cfg.get("engine") or "")) if before else ""
    if not prev or not os.path.isfile(prev) or not sc.same_kind(_manifest(before), here):
        print("  no earlier engine of this kind to go back to")
        return 1
    left = (here or {}).get("version")
    switch_engine(cfg, now, before)
    print(f"  back to {os.path.basename(os.path.dirname(prev))}")
    state = sc.update_state(home)
    state["pinned"] = os.path.dirname(prev)   # the setup keeps it (colibri launch) until an update installs another
    if left:   # the update does not offer it again (--force does)
        state["skipped"] = sorted(set(state.get("skipped") or []) | {left})
        print(f"  colibri update will not offer the engine of {left} again (--force takes it)")
    sc.save_update_state(state, home)
    return 0


def terminal_root():
    """The terminal bundle's folder (the one with BUNDLE.json), or None in a source checkout."""
    root = os.path.dirname(HERE)
    return root if os.path.isfile(os.path.join(root, "BUNDLE.json")) else None


def extract_keeping_links(archive, dest):
    """A terminal bundle unpacked whole: its Python's bin/python3 is a link to python3.12, which the engine
    packages' extractor (files and folders only) would drop. tarfile's data filter keeps a link only when it stays
    inside `dest`, and refuses absolute paths, devices and anything that climbs out."""
    import tarfile
    import zipfile
    os.makedirs(dest, exist_ok=True)
    if archive.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            root = os.path.realpath(dest)
            for name in zf.namelist():
                if not os.path.realpath(os.path.join(dest, name)).startswith(root + os.sep):
                    raise CommandError(f"{archive}: {name} would land outside the folder")
            zf.extractall(dest)
        return
    with tarfile.open(archive, "r:gz") as tf:
        if hasattr(tarfile, "data_filter"):
            tf.extractall(dest, filter="data")
        else:   # a Python before the filters: links and files only, none leaving the folder
            root = os.path.realpath(dest)
            members = []
            for m in tf.getmembers():
                target = os.path.realpath(os.path.join(dest, m.name))
                if not target.startswith(root + os.sep) or m.isdev() or m.islnk() or \
                        (m.issym() and not os.path.realpath(os.path.join(os.path.dirname(target), m.linkname)).startswith(root + os.sep)):
                    raise CommandError(f"{archive}: {m.name} would land outside the folder")
                members.append(m)
            tf.extractall(dest, members=members)


def update_terminal(index, base, version):
    """The release's terminal bundle for this system, checked and unpacked beside this one (terminal.next); the
    colibri command the install script wrote swaps it in when it next starts."""
    import setup_components as sc
    import setup_flow
    root = terminal_root()
    if not root:
        print("  this is a source checkout: `git pull` updates the terminal")
        return False
    plat = sc.platform_name()
    entry = next((t for t in index.get("terminals", []) if t.get("platform") == plat), None)
    if entry is None:
        print(f"  the release has no terminal bundle for {plat}")
        return False
    if not sc.plain_name(entry.get("archive")):
        raise CommandError("the index names the terminal bundle with a folder in it: not taken")
    staging = root + ".next"
    shutil.rmtree(staging, ignore_errors=True)
    work = staging + ".partial"
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    archive = os.path.join(work, entry["archive"])
    src = base.rstrip("/") + "/" + entry["archive"]
    print(f"  terminal: {entry['archive']} ({entry.get('bytes', 0) / 1e6:.0f} MB)")
    if src.startswith(("http://", "https://")):
        import urllib.request
        with urllib.request.urlopen(urllib.request.Request(src, headers={"User-Agent": "colibri-setup"}), timeout=120) as r, \
                open(archive, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
    else:
        shutil.copyfile(src, archive)
    if sc.sha256_file(archive) != entry.get("sha256"):
        shutil.rmtree(work, ignore_errors=True)
        raise CommandError(f"{entry['archive']}: its SHA-256 is not the index's")
    unpacked = os.path.join(work, "unpacked")
    extract_keeping_links(archive, unpacked)
    tops = os.listdir(unpacked)
    top = os.path.join(unpacked, tops[0]) if len(tops) == 1 else unpacked
    os.replace(top, staging)
    shutil.rmtree(work, ignore_errors=True)
    # the colibri command (the install script's) swaps it in when it next starts: never a folder in use
    print(f"  colibri {version} is ready: it takes this one's place the next time you run colibri")
    return True


# ---------------------------------------------------------------- components

def cmd_components(a):
    import setup_components as sc
    import setup_flow
    home = setup_flow.setup_home()
    what = a.what or "list"
    if what == "plan":
        import setup_hw
        index, base = sc.load_index(_version())
        hw = setup_hw.detect(home)
        rows = []
        for fam_id in ("qwen36", "qwen38", "deepseek_v4", "glm", "inkling"):
            try:
                fam = setup_flow.family_by_id(fam_id)
                d = sc.choose(index, hw, fam, a.gpu, cuda_engines=getattr(setup_flow, "CUDA_ENGINES", ()))
                rows.append((fam.display_name, (d["entry"] or {}).get("archive"), d["backend"], d["reason"]))
            except Exception as error:
                rows.append((fam_id, None, "-", str(error)))
        _say_json(a, rows, [f"  {n:<22} {b:<7} {pkg or 'none'}\n      {why}" for n, pkg, b, why in rows])
        return 0
    rows = []
    for path, manifest in sc.installed(home):
        status, words = "ok", ""
        if what == "verify" or a.output == "json":
            try:
                sc.verify_package(path)
            except sc.ComponentError as error:
                status, words = "damaged", str(error)
        size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(path) for f in fs)
        rows.append({"folder": path, "version": (manifest or {}).get("version"), "backends": (manifest or {}).get("backends"),
                     "engines": (manifest or {}).get("engines"), "bytes": size, "status": status, "why": words})
    current = sc.current_engine_dir(home)
    human = [f"  {'*' if r['folder'] == current else ' '} {os.path.basename(r['folder']):<52} {r['bytes'] / 1e6:>7.0f} MB  "
             f"{','.join(r['backends'] or [])}  {r['status'] if what == 'verify' else ''}{('  ' + r['why']) if r['why'] else ''}"
             for r in rows] or ["  no engine packages yet: `colibri launch` fetches the one for this computer"]
    if rows:
        human.append("  (* the one in use)")
    _say_json(a, rows, human)
    return 1 if any(r["status"] != "ok" for r in rows) else 0


# ---------------------------------------------------------------- models

def _dir_size(path):
    total = 0
    for dp, _, fs in os.walk(path):
        for f in fs:
            p = os.path.join(dp, f)
            if not os.path.islink(p):
                try:
                    total += os.path.getsize(p)
                except OSError:
                    pass
    return total


def model_dirs():
    """The models the setup knows: the configured one, the catalog's folders under the models root, and the GGUFs
    they link."""
    import setup_catalog
    import setup_download
    import setup_flow
    cfg = setup_flow.load_config() or {}
    roots = {setup_flow.default_models_root()}
    if cfg.get("models_root"):
        roots.add(cfg["models_root"])
    for p in _presets_data_dirs():
        roots.add(p)
    out = {}
    for root in roots:
        if not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            d = os.path.join(root, name)
            if os.path.isdir(d) and (setup_download.read_manifest(d) or os.path.isfile(os.path.join(d, "config.json"))):
                try:
                    entry = setup_catalog.by_id(name)
                except KeyError:
                    entry = None
                out[d] = entry
    if cfg.get("model_dir") and os.path.isdir(cfg["model_dir"]):
        out.setdefault(cfg["model_dir"], None)
    return out, cfg


def _presets_data_dirs():
    try:
        import launch
        return [p["choice"]["data_dir"] for p in launch.list_presets() if p.get("choice", {}).get("data_dir")]
    except Exception:
        return []


def cmd_models(a):
    import setup_download
    what = a.what or "list"
    dirs, cfg = model_dirs()
    if what == "list":
        rows = []
        for d, entry in dirs.items():
            manifest = setup_download.read_manifest(d)
            complete = setup_download.is_complete(d) if manifest else True
            rows.append({"folder": d, "id": entry.id if entry else os.path.basename(d), "name": entry.name if entry else "",
                         "bytes": _dir_size(d), "complete": complete, "in_use": d == cfg.get("model_dir")})
        _say_json(a, rows, [f"  {'*' if r['in_use'] else ' '} {r['id']:<36} {r['bytes'] / GB:>7.1f} GB  "
                            f"{'' if r['complete'] else 'partial (colibri launch resumes it)  '}{r['folder']}" for r in rows]
                  or ["  no models yet: colibri launch"])
        return 0
    if not a.name:
        raise CommandError(f"colibri models {what} NAME (colibri models list shows them)")
    hits = [d for d, e in dirs.items() if a.name.lower() in (os.path.basename(d).lower(), (e.id.lower() if e else ""))]
    if not hits:
        raise CommandError(f"no model {a.name!r} on disk (colibri models list)")
    d = hits[0]
    if what == "inspect":
        manifest = setup_download.read_manifest(d) or {}
        info = {"folder": d, "bytes": _dir_size(d), "repo": manifest.get("repo"), "files": len(manifest.get("files") or []),
                "complete": setup_download.is_complete(d) if manifest else True,
                "gguf": os.path.isfile(os.path.join(d, "gguf.json")), "in_use": d == cfg.get("model_dir")}
        _say_json(a, info, [f"  {k:<9} {v}" for k, v in info.items()])
        return 0
    if what == "remove":
        if d == cfg.get("model_dir"):
            import setup_flow
            if setup_flow.server_status(cfg)["state"] in ("ready", "loading"):
                raise CommandError("this model is serving: colibri stop first")
        size = _dir_size(d)
        if not a.yes and (not sys.stdin.isatty() or input(f"  delete {d} ({size / GB:.1f} GB)? [y/N] ").strip().lower() not in ("y", "yes")):
            print("  nothing deleted")
            return 1
        shutil.rmtree(d)
        print(f"  deleted {d} ({size / GB:.1f} GB)")
        return 0
    if what == "move":
        if not a.to:
            raise CommandError("colibri models move NAME --to FOLDER")
        dest = os.path.join(os.path.abspath(os.path.expanduser(a.to)), os.path.basename(d))
        if os.path.exists(dest):
            raise CommandError(f"{dest} exists")
        size = _dir_size(d)
        free = shutil.disk_usage(os.path.dirname(dest) if os.path.isdir(os.path.dirname(dest)) else a.to).free
        if free < size * 1.02:
            raise CommandError(f"{free / GB:.0f} GB free there, the model is {size / GB:.0f} GB")
        print(f"  copying {size / GB:.1f} GB to {dest} ...")
        shutil.copytree(d, dest, symlinks=True)
        if _dir_size(dest) != size:
            shutil.rmtree(dest, ignore_errors=True)
            raise CommandError("the copy is not the same size as the model: nothing moved")
        shutil.rmtree(d)
        import setup_flow
        if d == cfg.get("model_dir"):
            cfg = dict(cfg, model_dir=dest, models_root=os.path.dirname(dest),
                       args=[dest if x == d else x for x in cfg.get("args") or []])
            setup_flow.save_config(cfg)
        print(f"  moved to {dest}")
        return 0
    raise CommandError(f"unknown: colibri models {what}")


# ---------------------------------------------------------------- downloads

def cmd_downloads(a):
    import setup_flow
    state = setup_flow.read_state() or {}
    if state.get("phase") != "download":
        _say_json(a, state, ["  no download in progress" + (f" (last: {state.get('phase')})" if state.get("phase") else "")])
        return 0
    done, total = state.get("done") or 0, state.get("total") or 0
    rate, eta = state.get("rate") or 0, state.get("eta_seconds")
    age = time.time() - (state.get("updated") or time.time())
    human = [f"  {state.get('model')}: {done / GB:.1f} of {total / GB:.1f} GB ({100 * done / total if total else 0:.1f}%)",
             f"  {rate / 1e6:.0f} MB/s" + (f", about {int(eta // 60)} min left" if eta else ""),
             f"  into {state.get('model_dir')}"]
    if age > 120:
        human.append(f"  (no news for {int(age // 60)} min: the download stopped; colibri launch resumes it)")
    _say_json(a, state, human)
    return 0


# ---------------------------------------------------------------- monitor

def cmd_monitor(a):
    import launch
    import setup_flow
    cfg = setup_flow.load_config() or {}
    if not cfg.get("port") or setup_flow.server_status(cfg)["state"] == "stopped":
        print("  nothing is serving: colibri launch")
        return 1
    launch.run_monitor(cfg, cfg.get("launch") or {"api_key": (cfg.get("env") or {}).get("COLI_API_KEY")})
    return 0


# ---------------------------------------------------------------- complete

def cmd_complete(a, parser):
    sub = next(x for x in parser._actions if isinstance(x, argparse._SubParsersAction))  # noqa: SLF001
    cmds = sorted(sub.choices)
    opts = {c: sorted({o for act in p._actions for o in act.option_strings if o.startswith("--")})  # noqa: SLF001
            for c, p in sub.choices.items()}
    if a.shell == "bash":
        cases = "\n".join(f"    {c}) opts=\"{' '.join(o)}\";;" for c, o in opts.items())
        print(f"""# colibri: bash completion. Add to ~/.bashrc:  eval "$(colibri complete bash)"
_colibri() {{
  local cur=${{COMP_WORDS[COMP_CWORD]}} cmd=${{COMP_WORDS[1]}} opts
  if [ "$COMP_CWORD" -eq 1 ]; then COMPREPLY=($(compgen -W "{' '.join(cmds)}" -- "$cur")); return; fi
  case "$cmd" in
{cases}
  esac
  COMPREPLY=($(compgen -W "$opts" -- "$cur"))
}}
complete -o default -F _colibri colibri coli""")
    elif a.shell == "zsh":
        print(f"""# colibri: zsh completion. Add to ~/.zshrc:  eval "$(colibri complete zsh)"
autoload -U +X bashcompinit && bashcompinit""")
        a.shell = "bash"
        return cmd_complete(a, parser)
    elif a.shell == "fish":
        print("# colibri: fish completion. Save as ~/.config/fish/completions/colibri.fish")
        for c in cmds:
            print(f"complete -c colibri -n '__fish_use_subcommand' -a {c}")
            for o in opts[c]:
                print(f"complete -c colibri -n '__fish_seen_subcommand_from {c}' -l {o[2:]}")
    else:
        table = "; ".join(f"'{c}' = @({', '.join(repr(o) for o in opts[c])})" for c in cmds)
        print(f"""# colibri: PowerShell completion. Add to $PROFILE:  colibri complete powershell | Out-String | Invoke-Expression
$colibriOpts = @{{ {table} }}
Register-ArgumentCompleter -Native -CommandName colibri, colibri.cmd -ScriptBlock {{
  param($word, $ast, $pos)
  $parts = $ast.CommandElements | ForEach-Object {{ $_.ToString() }}
  if ($parts.Count -le 2 -and -not $word.StartsWith('-')) {{ $colibriOpts.Keys | Where-Object {{ $_ -like "$word*" }} }}
  elseif ($colibriOpts.ContainsKey($parts[1])) {{ $colibriOpts[$parts[1]] | Where-Object {{ $_ -like "$word*" }} }}
}}""")
    return 0


# ---------------------------------------------------------------- verify-index (the install scripts' check)

def cmd_verify_index(a):
    """The index is signed by a key this colibri trusts, and the archive (when given) is one it lists."""
    import setup_components as sc
    with open(a.index, "rb") as f:
        raw = f.read()
    try:
        with open(a.index + sc.SIGNATURE_SUFFIX, encoding="utf-8") as f:
            sig = f.read()
    except OSError:
        print("verify-index: the index has no signature", file=sys.stderr)
        return 1
    try:
        key = sc.check_signature(raw, sig)
    except sc.ComponentError as error:
        print(f"verify-index: {error}", file=sys.stderr)
        return 1
    if a.archive:
        index = json.loads(raw.decode("utf-8"))
        digest = sc.sha256_file(a.archive)
        name = os.path.basename(a.archive)
        listed = [x for x in index.get("terminals", []) + index.get("engines", []) if x.get("archive") == name]
        if not listed or listed[0].get("sha256") != digest:
            print(f"verify-index: {name} is not the archive the signed index lists", file=sys.stderr)
            return 1
    print(f"signed by {key[:16]}...")
    return 0


# ---------------------------------------------------------------- parsers

def add_parsers(sub):
    u = sub.add_parser("update", help="the newest engine package for this computer and the newest terminal, from the "
                                      "release's signed index; the engine switches only after it starts, a model "
                                      "serving starts again on it, and older packages go (the one before stays)")
    u.add_argument("--check", action="store_true", help="only say whether an update is ready")
    u.add_argument("--rollback", action="store_true", help="go back to the engine package used before the last update")
    u.add_argument("--force", action="store_true", help="fetch and check the packages even when they are the newest")
    u.add_argument("--version", help="a release other than the newest (2.5.0)")
    u.add_argument("--restart", action="store_true", help="a model serving: start it again on what was installed "
                                                          "without asking (at a terminal it is asked)")
    u.add_argument("--no-restart", action="store_true", help="a model serving keeps the old engine until it restarts")
    u.add_argument("--output", choices=("human", "json"), default="human")
    c = sub.add_parser("components", help="the engine packages on disk (list, verify every file, plan which fits here)")
    c.add_argument("what", nargs="?", choices=("list", "verify", "plan"))
    c.add_argument("--gpu", default="auto", choices=("auto", "cuda", "vulkan", "cpu"))
    c.add_argument("--output", choices=("human", "json"), default="human")
    m = sub.add_parser("models", help="the models on disk: list, inspect, remove, move")
    m.add_argument("what", nargs="?", choices=("list", "inspect", "remove", "move"))
    m.add_argument("name", nargs="?")
    m.add_argument("--to", help="move: the new folder")
    m.add_argument("--yes", action="store_true")
    m.add_argument("--output", choices=("human", "json"), default="human")
    d = sub.add_parser("downloads", help="the model download in progress: how far, how fast")
    d.add_argument("--output", choices=("human", "json"), default="human")
    sub.add_parser("monitor", help="the monitor (colibri-tui) on the running model")
    v = sub.add_parser("verify-index", help=argparse.SUPPRESS)
    v.add_argument("index")
    v.add_argument("--archive")
    k = sub.add_parser("complete", help="a tab-completion script: bash, zsh, fish or powershell")
    k.add_argument("shell", choices=("bash", "zsh", "fish", "powershell"))


def run(a, parser):
    handlers = {"update": cmd_update, "components": cmd_components, "models": cmd_models,
                "downloads": cmd_downloads, "monitor": cmd_monitor, "verify-index": cmd_verify_index}
    try:
        if a.cmd == "complete":
            return cmd_complete(a, parser)
        return handlers[a.cmd](a)
    except CommandError as error:
        print(f"colibri {a.cmd}: {error}", file=sys.stderr)
        return 2
    except Exception as error:
        import setup_components as sc
        if isinstance(error, sc.ComponentError):
            print(f"colibri {a.cmd}: {error}", file=sys.stderr)
            return 2
        raise
