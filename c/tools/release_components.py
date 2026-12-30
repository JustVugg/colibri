#!/usr/bin/env python3
"""A release's terminal bundles, engine packages and their index (setup_components.py reads them).

    release_components.py engine   --platform linux-x86_64 --flavor cuda13 --backends cuda,vulkan,cpu \\
                                   --archs sm_80,sm_86,sm_89,sm_90,sm_120,sm_121,compute_120 --min-nvidia 580.65 \\
                                   --version 2.5.0 --bin-dir c --out dist
    release_components.py terminal --platform linux-x86_64 --version 2.5.0 --repo . --python-dir <python> --out dist
    release_components.py installer --platform windows-x86_64 --kind nsis --file dist/colibri-2.5.0-windows-x86_64-setup.exe
    release_components.py index    --version 2.5.0 --dir dist

engine: the engines built in --bin-dir (the release's list, those present), their Vulkan shaders, a Windows CUDA
build's coli_cuda*.dll, a macOS build's libomp.dylib (the engines load it from there) and libnemochonk_metal.dylib, the licences and engine-component.json (the SHA-256 and size of every file), packed as
colibri-engine-<version>-<platform>-<flavor>.tar.gz (.zip on Windows) with a sidecar <archive>.json: its entry in
the index.

terminal: what the engines are driven by, with its own Python: --python-dir is an unpacked python-build-standalone
"install_only" tree (python/bin/python3, or python/python.exe on Windows, with numpy and Pillow installed in it),
the launcher and every Python file it reaches (tools/pack_python.py), the chat UI, the expert profiles and
bin/colibri (bin\\colibri.cmd), which runs `coli` on that Python with COLIBRI_TERMINAL=1: its setup fetches the
engine package for the machine instead of building. Packed as colibri-terminal-<version>-<platform>.tar.gz (.zip).

installer: the sidecar of a desktop installer built beside them (release.yml, desktop/src-tauri/bundle.json), so the
index names it: the desktop app's update takes the installer for its platform and kind from the signed index and
checks its SHA-256 and size before it runs it.

index: colibri-components.json from the sidecars in --dir.
"""
import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import zipfile

HERE = os.path.dirname(os.path.realpath(__file__))
C_DIR = os.path.dirname(HERE)

#: The engines a release carries (release.yml's list): each package takes those built.
ENGINES = ("colibri", "glm53", "inkling", "kimi_k3", "olmoe", "qwen36", "qwen38", "deepseek_v41", "hy4_flash",
           "ergo", "mimo", "nemochonk", "qwenimage", "laya", "gliner_decide", "qwen3_asr", "deepseek_v4")
#: The engines with no Vulkan path (setup_flow.NO_VULKAN_ENGINES): a package of theirs alone does not list Vulkan
NO_VULKAN = ("nemochonk", "qwen3_asr")
SCHEMA_VERSION = 1


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def is_windows(platform):
    return platform.startswith("windows")


def archive_dir(top, out, name, zip_it):
    """top (a folder) into out/name(.zip|.tar.gz) with top's name as the one folder inside; the archive's path."""
    path = os.path.join(out, name + (".zip" if zip_it else ".tar.gz"))
    base = os.path.basename(top)
    if zip_it:
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for root, dirs, files in os.walk(top):
                dirs.sort()
                for f in sorted(files):
                    full = os.path.join(root, f)
                    zf.write(full, os.path.join(base, os.path.relpath(full, top)))
    else:
        with tarfile.open(path, "w:gz", compresslevel=6) as tf:
            tf.add(top, arcname=base)
    return path


def file_list(top, skip=()):
    rows = []
    for root, dirs, files in os.walk(top):
        dirs.sort()
        for f in sorted(files):
            full = os.path.join(root, f)
            rel = os.path.relpath(full, top).replace(os.sep, "/")
            if rel in skip:
                continue
            rows.append({"path": rel, "sha256": sha256_file(full), "bytes": os.path.getsize(full)})
    return rows


def copy_exec(src, dst):
    shutil.copy2(src, dst)
    mode = os.stat(dst).st_mode
    os.chmod(dst, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


# ---------------------------------------------------------------- engine packages


def cmd_engine(a):
    """One package of every engine, or with --split one per engine (a CUDA build carries the whole backend for
    every architecture in each engine, about 100 MB compressed: a machine fetches only the one its model runs)."""
    exe = ".exe" if is_windows(a.platform) else ""
    wanted = a.engines.split(",") if a.engines else ENGINES
    engines = []
    for e in wanted:
        if os.path.isfile(os.path.join(a.bin_dir, e + exe)):
            engines.append(e)
        elif a.engines:
            sys.exit(f"{os.path.join(a.bin_dir, e + exe)}: asked for, not built")
    if not engines:
        sys.exit(f"no engine built in {a.bin_dir}")
    for group in ([[e] for e in engines] if a.split else [engines]):
        engine_package(a, group, exe, suffix=f"-{group[0]}" if a.split else "")


def backend_lib(name, engines, platform):
    """Whether a package of `engines` for `platform` carries the backend library `name` built beside them. Windows:
    nemochonk's kernels are its own (nemochonk_cuda.dll), the other engines load coli_cuda*.dll, or coli_hip.dll in a
    Windows ROCm package (HIP_DLL=1). macOS: nemochonk's Apple GPU path, libnemochonk_metal.dylib (nc_gpu_load)."""
    if platform.startswith("macos"):
        return name == "libnemochonk_metal.dylib" and "nemochonk" in engines
    if not is_windows(platform) or not name.endswith(".dll"):
        return False
    if name.startswith("nemochonk_cuda"):
        return "nemochonk" in engines
    return name.startswith(("coli_cuda", "coli_hip")) and any(e != "nemochonk" for e in engines)


def package_backends(backends, engines):
    """The backends a package of `engines` lists: Vulkan only where one of them has a Vulkan path."""
    return [b for b in backends.split(",") if b != "vulkan" or any(e not in NO_VULKAN for e in engines)]


def macos_libs(path):
    """The libraries a Mach-O file loads, as otool -L names them (a dylib's own name is among them)."""
    out = subprocess.run(["otool", "-L", path], check=True, capture_output=True, text=True).stdout
    return [line.strip().split(" (compatibility")[0] for line in out.splitlines() if line.startswith("\t")]


def bundle_libomp(top, engines):
    """A Mac has no OpenMP runtime of its own, and the engines are linked to the build machine's libomp.dylib by its
    absolute path (Homebrew's): that library goes into the package and the engines load it from their own folder.
    Any other library that is not the system's stops the release."""
    bundled = os.path.join(top, "libomp.dylib")
    for e in engines:
        path = os.path.join(top, e)
        changes = []
        for lib in macos_libs(path):
            if lib.startswith(("/usr/lib/", "/System/", "@loader_path/")):
                continue
            if os.path.basename(lib) != "libomp.dylib" or not os.path.isfile(lib):
                sys.exit(f"{e}: loads {lib}, which a user's Mac may not have")
            if not os.path.isfile(bundled):
                shutil.copy2(lib, bundled)
                os.chmod(bundled, 0o755)
                subprocess.run(["install_name_tool", "-id", "@loader_path/libomp.dylib", bundled], check=True)
                subprocess.run(["codesign", "--force", "--sign", "-", bundled], check=True)
                licence = os.path.join(os.path.dirname(os.path.realpath(lib)), os.pardir, "LICENSE.TXT")
                if os.path.isfile(licence):
                    shutil.copy2(licence, os.path.join(top, "licenses", "libomp-LICENSE.TXT"))
            changes += ["-change", lib, "@loader_path/libomp.dylib"]
        if changes:   # the edit voids the signature, and arm64 macOS kills a binary without a valid one
            subprocess.run(["install_name_tool", *changes, path], check=True)
            subprocess.run(["codesign", "--force", "--sign", "-", path], check=True)


def engine_package(a, engines, exe, suffix=""):
    package = f"{a.version}-{a.platform}-{a.flavor}{suffix}"
    name = f"colibri-engine-{package}"
    top = os.path.join(a.out, name)
    shutil.rmtree(top, ignore_errors=True)
    os.makedirs(top)
    for e in engines:
        copy_exec(os.path.join(a.bin_dir, e + exe), os.path.join(top, e + exe))
    backends = package_backends(a.backends, engines)
    shaders = os.path.join(a.bin_dir, "shaders")
    if "vulkan" in backends:
        spv = [f for f in os.listdir(shaders) if f.endswith(".spv")] if os.path.isdir(shaders) else []
        if not spv:
            sys.exit(f"a Vulkan package with no shaders in {shaders}")
        os.makedirs(os.path.join(top, "shaders"))
        for f in sorted(spv):
            shutil.copy2(os.path.join(shaders, f), os.path.join(top, "shaders", f))
    for f in sorted(os.listdir(a.bin_dir)):
        if backend_lib(f, engines, a.platform):
            shutil.copy2(os.path.join(a.bin_dir, f), os.path.join(top, f))
    for extra in a.extra or ():   # beside the engines: a Windows CUDA build's cudart64_*.dll
        if not os.path.isfile(extra):
            sys.exit(f"{extra}: no such file")
        shutil.copy2(extra, os.path.join(top, os.path.basename(extra)))
    os.makedirs(os.path.join(top, "licenses"))
    repo = os.path.dirname(C_DIR)
    for f in ("LICENSE", "THIRD_PARTY_NOTICES.md", "NOTICE"):
        if os.path.isfile(os.path.join(repo, f)):
            shutil.copy2(os.path.join(repo, f), os.path.join(top, "licenses", f))
    if a.platform.startswith("macos"):
        bundle_libomp(top, engines)
    with open(os.path.join(top, "README.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f"colibri engines {a.version} ({a.platform}, {a.flavor})\n\n"
                f"Backends: {', '.join(backends)}. Engines: {', '.join(engines)}.\n")
        if "cuda" in backends and not is_windows(a.platform):
            f.write(f"The CUDA runtime is linked in: the NVIDIA driver {a.min_nvidia or ''} or newer is all they need.\n")
        f.write("\nThe terminal bundle (colibri launch) downloads and checks this package by itself; "
                "engine-component.json lists the SHA-256 of every file.\n")
    manifest = {"schema_version": SCHEMA_VERSION, "id": "colibri-engine", "package": package, "version": a.version,
                "platform": a.platform,
                "flavor": a.flavor, "backends": backends, "archs": a.archs.split(",") if a.archs else [],
                "min_driver": {"nvidia": a.min_nvidia} if a.min_nvidia else {}, "engines": engines,
                "files": file_list(top)}
    with open(os.path.join(top, "engine-component.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=1)
    path = archive_dir(top, a.out, name, is_windows(a.platform))
    shutil.rmtree(top)
    entry = {k: manifest[k] for k in ("package", "platform", "flavor", "backends", "archs", "min_driver", "engines")}
    entry.update(archive=os.path.basename(path), sha256=sha256_file(path), bytes=os.path.getsize(path))
    with open(path + ".json", "w", encoding="utf-8", newline="\n") as f:
        json.dump({"kind": "engine", "entry": entry}, f, indent=1)
    print(f"{path}: {len(engines)} engines, {entry['bytes'] / 1e6:.1f} MB")


# ---------------------------------------------------------------- terminal bundles


POSIX_LAUNCHER = """#!/bin/sh
# colibri: the terminal bundle's command. `colibri launch` picks a model, fetches the engine package for this
# machine and the model, and serves it; every other `coli` command works here too (colibri --help).
here=$(cd "$(dirname "$0")/.." && pwd)
COLIBRI_TERMINAL=1
PYTHONNOUSERSITE=1
export COLIBRI_TERMINAL PYTHONNOUSERSITE
exec "$here/python/bin/python3" -E -s "$here/app/coli" "$@"
"""

WINDOWS_LAUNCHER = """@echo off
rem colibri: the terminal bundle's command. `colibri launch` picks a model, fetches the engine package for this
rem machine and the model, and serves it; every other `coli` command works here too (colibri --help).
setlocal
set "COLIBRI_TERMINAL=1"
set "PYTHONNOUSERSITE=1"
"%~dp0..\\python\\python.exe" -E -s "%~dp0..\\app\\coli" %*
exit /b %ERRORLEVEL%
"""

README = """colibri {version} ({platform})
{rule}

This is the terminal bundle. It carries its own Python, so nothing has to be installed: no Python, no
compiler, no CUDA toolkit.

Start
-----
{start}

`colibri launch` finds your hardware, lets you pick a model that fits, fetches the engine package for your
machine (CUDA for an NVIDIA card on Linux, Vulkan for other GPUs and on Windows, Metal on Apple silicon), checks
it against the release's SHA-256, downloads the model (safe to interrupt: run it again to continue) and opens
the chat in your browser. Later, `colibri start` starts it straight away; `colibri stop` stops it.

The engines are not in this archive: the right package depends on your system and GPU, and `colibri launch`
fetches it from the release. COLIBRI_FEED points it at another index (a folder of packages to try first).
"""


def cmd_terminal(a):
    win = is_windows(a.platform)
    name = f"colibri-terminal-{a.version}-{a.platform}"
    top = os.path.join(a.out, name)
    shutil.rmtree(top, ignore_errors=True)
    app = os.path.join(top, "app")
    os.makedirs(app)
    c_dir = os.path.join(a.repo, "c")
    subprocess.run([sys.executable, os.path.join(c_dir, "tools", "pack_python.py"), c_dir, app], check=True)
    shutil.copy2(os.path.join(c_dir, "coli"), os.path.join(app, "coli"))
    os.makedirs(os.path.join(app, "tools"), exist_ok=True)
    for f in ("k3_tokenizer.py", "check_ablate_evidence.py", "gguf_link.py"):
        shutil.copy2(os.path.join(c_dir, "tools", f), os.path.join(app, "tools", f))
    if os.path.isdir(os.path.join(c_dir, "profiles")):
        shutil.copytree(os.path.join(c_dir, "profiles"), os.path.join(app, "profiles"))
    ui = os.path.join(a.repo, "ui")
    os.makedirs(os.path.join(app, "ui"))
    for f in ("index.html", "server.py", "agents.py", "responses_shim.py", "web.py", "models.py", "docs.py", "app.py",
              "README.md"):
        if os.path.isfile(os.path.join(ui, f)):
            shutil.copy2(os.path.join(ui, f), os.path.join(app, "ui", f))
    tui = os.path.join(c_dir, "colibri-tui" + (".exe" if win else ""))
    if os.path.isfile(tui):
        copy_exec(tui, os.path.join(app, os.path.basename(tui)))
    shutil.copytree(a.python_dir, os.path.join(top, "python"), symlinks=True)
    os.makedirs(os.path.join(top, "bin"))
    if win:
        with open(os.path.join(top, "bin", "colibri.cmd"), "w", encoding="utf-8", newline="\r\n") as f:
            f.write(WINDOWS_LAUNCHER)
        start = "    unzip, then in that folder:  bin\\colibri launch\n    (or double-click bin\\colibri.cmd and run `launch`)"
    else:
        launcher = os.path.join(top, "bin", "colibri")
        with open(launcher, "w", encoding="utf-8", newline="\n") as f:
            f.write(POSIX_LAUNCHER)
        os.chmod(launcher, 0o755)
        start = (f"    tar xzf {name}.tar.gz\n    cd {name}\n    ./bin/colibri launch\n\n"
                 "Put bin/ on your PATH to get the `colibri` command everywhere:\n\n"
                 "    echo \"export PATH=\\\"$PWD/bin:$PATH\\\"\" >> ~/.profile")
    title = f"colibri {a.version} ({a.platform})"
    with open(os.path.join(top, "README.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(README.format(version=a.version, platform=a.platform, rule="=" * len(title), start=start))
    repo_license = os.path.join(a.repo, "LICENSE")
    if os.path.isfile(repo_license):
        shutil.copy2(repo_license, os.path.join(top, "LICENSE"))
    python = os.path.join(top, "python", "python.exe" if win else os.path.join("bin", "python3"))
    with open(os.path.join(HERE, "release_python.json"), encoding="utf-8") as f:
        pins = json.load(f)
    a.python_version = a.python_version or pins["version"]
    a.packages = a.packages or ",".join(pins.get("packages") or [])
    bundle = {"schema_version": SCHEMA_VERSION, "component": "colibri-terminal", "version": a.version,
              "platform": a.platform, "python": a.python_version or "", "packages": a.packages.split(",") if a.packages else [],
              "launcher": "bin/colibri.cmd" if win else "bin/colibri", "python_path": os.path.relpath(python, top).replace(os.sep, "/")}
    with open(os.path.join(top, "BUNDLE.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(bundle, f, indent=1)
    path = archive_dir(top, a.out, name, win)
    shutil.rmtree(top)
    entry = {"platform": a.platform, "archive": os.path.basename(path), "sha256": sha256_file(path),
             "bytes": os.path.getsize(path)}
    with open(path + ".json", "w", encoding="utf-8", newline="\n") as f:
        json.dump({"kind": "terminal", "entry": entry}, f, indent=1)
    print(f"{path}: {entry['bytes'] / 1e6:.1f} MB")


# ---------------------------------------------------------------- the terminal's Python


def cmd_python(a):
    """tools/release_python.json's build for --platform, its SHA-256 checked, unpacked into --out/python, and its
    packages installed in it (wheels only); prints --out/python."""
    with open(os.path.join(HERE, "release_python.json"), encoding="utf-8") as f:
        pins = json.load(f)
    build = pins["builds"][a.platform]
    os.makedirs(a.out, exist_ok=True)
    archive = os.path.join(a.out, build["file"])
    if not os.path.isfile(archive) or sha256_file(archive) != build["sha256"]:
        import urllib.parse
        import urllib.request
        url = pins["url"].format(file=urllib.parse.quote(build["file"]))
        request = urllib.request.Request(url, headers={"User-Agent": "colibri-release"})
        with urllib.request.urlopen(request, timeout=300) as response, open(archive, "wb") as out:
            shutil.copyfileobj(response, out, 1 << 20)
    if sha256_file(archive) != build["sha256"]:
        sys.exit(f"{archive}: not the SHA-256 tools/release_python.json pins")
    target = os.path.join(a.out, "python")
    shutil.rmtree(target, ignore_errors=True)
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(a.out, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    exe = os.path.join(target, "python.exe") if is_windows(a.platform) else os.path.join(target, "bin", "python3")
    if pins.get("packages") and not a.no_packages:
        subprocess.run([exe, "-m", "pip", "install", "--no-cache-dir", "--no-warn-script-location", "--disable-pip-version-check",
                        "--only-binary=:all:", *pins["packages"]], check=True)
    print(target)


# ---------------------------------------------------------------- the desktop installers

#: what each kind of installer is, by the file name release.yml gives it
INSTALLER_KINDS = {"nsis": "-setup.exe", "dmg": ".dmg", "appimage": ".AppImage", "deb": ".deb"}


def cmd_installer(a):
    if a.kind not in INSTALLER_KINDS:
        sys.exit(f"--kind: one of {', '.join(INSTALLER_KINDS)}")
    if not a.file.endswith(INSTALLER_KINDS[a.kind]) or not os.path.isfile(a.file):
        sys.exit(f"{a.file}: not a {a.kind} installer file")
    entry = {"platform": a.platform, "kind": a.kind, "archive": os.path.basename(a.file), "sha256": sha256_file(a.file),
             "bytes": os.path.getsize(a.file)}
    with open(a.file + ".json", "w", encoding="utf-8", newline="\n") as f:
        json.dump({"kind": "installer", "entry": entry}, f, indent=1)
    print(f"{a.file}: {entry['bytes'] / 1e6:.1f} MB, {a.kind}")


# ---------------------------------------------------------------- the index


def cmd_index(a):
    engines, terminals, installers = [], [], []
    for f in sorted(os.listdir(a.dir)):
        if not f.endswith(".json") or not f.startswith("colibri-") or f == "colibri-components.json":
            continue
        with open(os.path.join(a.dir, f), encoding="utf-8") as fh:
            side = json.load(fh)
        if not isinstance(side, dict) or side.get("kind") not in ("engine", "terminal", "installer"):
            continue
        archive = os.path.join(a.dir, side["entry"]["archive"])
        if not os.path.isfile(archive) or sha256_file(archive) != side["entry"]["sha256"]:
            sys.exit(f"{archive}: missing or not the sidecar's")
        {"engine": engines, "terminal": terminals, "installer": installers}[side["kind"]].append(side["entry"])
    if not engines:
        sys.exit(f"no engine package in {a.dir}")
    index = {"schema_version": SCHEMA_VERSION, "version": a.version, "engines": engines, "terminals": terminals,
             "installers": installers}
    path = os.path.join(a.dir, "colibri-components.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(index, f, indent=1)
    # the same terminals as plain lines, "platform archive sha256", for the install scripts (a shell has no JSON
    # parser); they check the archive's SHA-256 against this, then the bundle's Python checks the signed index
    with open(os.path.join(a.dir, "colibri-terminals.txt"), "w", encoding="utf-8", newline="\n") as f:
        for t in terminals:
            f.write(f"{t['platform']} {t['archive']} {t['sha256']}\n")
    if getattr(a, "sign_key", None):   # a feed tried before it is published; a release is signed by release_sign.py release
        subprocess.run([sys.executable, os.path.join(HERE, "release_sign.py"), "sign", path, "--key", a.sign_key], check=True)
    print(f"{path}: {len(engines)} engine packages, {len(terminals)} terminal bundles, {len(installers)} installers")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("engine")
    e.add_argument("--platform", required=True)
    e.add_argument("--flavor", required=True)
    e.add_argument("--backends", required=True, help="comma-separated: cuda, vulkan, metal, cpu")
    e.add_argument("--archs", default="", help="CUDA: sm_XX and compute_XX, comma-separated")
    e.add_argument("--min-nvidia", default="", help="the oldest NVIDIA driver the CUDA build runs on")
    e.add_argument("--engines", default="", help="comma-separated (default: every release engine built)")
    e.add_argument("--extra", action="append", help="a file to put beside the engines (repeatable)")
    e.add_argument("--split", action="store_true", help="one package per engine (colibri-engine-...-<flavor>-<engine>)")
    e.add_argument("--version", required=True)
    e.add_argument("--bin-dir", default=C_DIR)
    e.add_argument("--out", required=True)
    t = sub.add_parser("terminal")
    t.add_argument("--platform", required=True)
    t.add_argument("--version", required=True)
    t.add_argument("--repo", default=os.path.dirname(C_DIR))
    t.add_argument("--python-dir", required=True)
    t.add_argument("--python-version", default="", help="default: tools/release_python.json's")
    t.add_argument("--packages", default="", help="comma-separated name==version installed in that Python (default: "
                                                   "tools/release_python.json's)")
    t.add_argument("--out", required=True)
    y = sub.add_parser("python")
    y.add_argument("--platform", required=True)
    y.add_argument("--out", required=True)
    y.add_argument("--no-packages", action="store_true", help="the Python alone (a cross build installs them on the target)")
    n = sub.add_parser("installer")
    n.add_argument("--platform", required=True)
    n.add_argument("--kind", required=True, help=", ".join(INSTALLER_KINDS))
    n.add_argument("--file", required=True)
    i = sub.add_parser("index")
    i.add_argument("--version", required=True)
    i.add_argument("--dir", required=True)
    i.add_argument("--sign-key", help="sign the index with this key file here (a feed to try; a release's index is "
                                       "signed on the maintainer's machine: release_sign.py release TAG)")
    a = p.parse_args(argv)
    if a.cmd != "installer":
        os.makedirs(getattr(a, "out", None) or a.dir, exist_ok=True)
    {"engine": cmd_engine, "terminal": cmd_terminal, "python": cmd_python, "installer": cmd_installer,
     "index": cmd_index}[a.cmd](a)


if __name__ == "__main__":
    main()
