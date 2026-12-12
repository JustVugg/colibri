#!/usr/bin/env python3
"""The engine packages of a release, for a colibri that is not a source checkout.

A release carries, beside the archives of old, one terminal bundle per system (the
launcher with its own Python: tools/release_components.py) and the engines in
packages of their own, one per system and GPU backend:

    colibri-engine-<version>-linux-x86_64-cuda13-<engine>.tar.gz   CUDA (runtime linked in), Vulkan, the CPU
    colibri-engine-<version>-linux-x86_64-vulkan.tar.gz            Vulkan and the CPU
    colibri-engine-<version>-linux-aarch64-cuda13-<engine>.tar.gz  CUDA for GB10 (DGX Spark), Vulkan, the CPU
    colibri-engine-<version>-windows-x86_64-vulkan.zip             Vulkan and the CPU
    colibri-engine-<version>-windows-x86_64-cuda-<engine>.zip      CUDA through coli_cuda.dll, Vulkan, the CPU
    colibri-engine-<version>-macos-arm64-metal.tar.gz              Metal and the CPU

(a CUDA engine carries the backend for every architecture it was built for, about 100 MB compressed: those come one
engine to a package, so a machine fetches only the engine its model runs)

and an index of them all, colibri-components.json: each package's file name, its
SHA-256 and size, the backends it runs, the GPU architectures it was built for and
the oldest driver it needs. Each package carries engine-component.json, the SHA-256
of every file in it.

`coli setup` from a terminal bundle (COLIBRI_TERMINAL=1, set by its bin/colibri) or
with COLIBRI_COMPONENTS=1 picks the package for this machine here, downloads it into
<setup home>/components/engine/<package>/, checks every file and
runs the engines from there: nothing is built. COLIBRI_FEED points at another index
(a URL, or a folder or file on disk: a build to try before it is published).
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.request

HERE = os.path.dirname(os.path.realpath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import setup_hw  # noqa: E402

INDEX_NAME = "colibri-components.json"
MANIFEST_NAME = "engine-component.json"
SCHEMA_VERSION = 1
RELEASE_DOWNLOAD = "https://github.com/JustVugg/colibri/releases"


class ComponentError(RuntimeError):
    """A stop the user can act on."""


def active():
    """Whether the setup takes the release's engine packages instead of building."""
    return os.environ.get("COLIBRI_TERMINAL") == "1" or os.environ.get("COLIBRI_COMPONENTS") == "1"


def platform_name(os_name=None, machine=None):
    """linux-x86_64, linux-aarch64, macos-arm64, windows-x86_64; None elsewhere."""
    os_name = os_name or sys.platform
    machine = (machine or setup_hw.platform.machine()).lower()
    if os_name.startswith("linux") and machine in ("x86_64", "amd64"):
        return "linux-x86_64"
    if os_name.startswith("linux") and machine in ("aarch64", "arm64"):
        return "linux-aarch64"
    if os_name == "darwin" and machine in ("arm64", "aarch64"):
        return "macos-arm64"
    if os_name == "win32" and machine in ("amd64", "x86_64"):
        return "windows-x86_64"
    return None


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def version_tuple(text):
    out = []
    for part in str(text or "").split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


# ---------------------------------------------------------------- the index


def _fetch(url, timeout=60):
    request = urllib.request.Request(url, headers={"User-Agent": "colibri-setup"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def feed_location(version):
    """Where the index is: COLIBRI_FEED (URL, folder or file), else this version's release, else the latest."""
    explicit = os.environ.get("COLIBRI_FEED")
    if explicit:
        return [explicit]
    tag = version if str(version).startswith("v") else f"v{version}"
    return [f"{RELEASE_DOWNLOAD}/download/{tag}/{INDEX_NAME}", f"{RELEASE_DOWNLOAD}/latest/download/{INDEX_NAME}"]


def load_index(version, fetch=None):
    """The index and the base it names its archives against (a URL or a folder)."""
    fetch = fetch or _fetch
    errors = []
    for where in feed_location(version):
        try:
            if where.startswith(("http://", "https://")):
                data = json.loads(fetch(where).decode("utf-8"))
                base = where.rsplit("/", 1)[0]
            else:
                path = os.path.join(where, INDEX_NAME) if os.path.isdir(where) else where
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
                base = os.path.dirname(os.path.abspath(path))
        except (OSError, ValueError) as error:
            errors.append(f"{where}: {error}")
            continue
        if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION or not isinstance(data.get("engines"), list):
            errors.append(f"{where}: not an index of colibri's engine packages")
            continue
        return data, base
    raise ComponentError("no index of the release's engine packages could be read (" + "; ".join(errors) + ")")


# ---------------------------------------------------------------- which package


def _sm_runs(sm, archs):
    """Whether a card of compute sm_<sm> runs a package built for `archs` (sm_XX code, compute_XX PTX)."""
    if sm is None:
        return False
    for arch in archs or ():
        kind, _, number = arch.partition("_")
        if not number.isdigit():
            continue
        if kind == "sm" and int(number) == sm:
            return True
        if kind == "compute" and int(number) <= sm:   # PTX: the driver compiles it for newer cards
            return True
    return False


def _driver_ok(driver, minimum):
    return not minimum or (driver and version_tuple(driver) >= version_tuple(minimum))


def choose(index, hw, family, requested="auto", platform=None, cuda_engines=(), igpu_measured=(), engine=None):
    """The package and the backend for this machine:
    {"entry", "backend", "gpu", "reason", "candidates"} (entry None: no package for this system).
    "candidates": the backends the setup measures before it starts, where which is faster is not plain (an
    integrated GPU against the CPU, Vulkan against CUDA on Windows); the entry runs each of them.

    Linux: an NVIDIA card the CUDA package was built for, with a driver at least its minimum, takes CUDA where the
    engine has a CUDA path; else a Vulkan GPU takes Vulkan; else the CPU. Windows takes Vulkan unless CUDA is asked for:
    under the WDDM driver every kernel launch went through the driver and CUDA ran a decode step in 84 ms where Vulkan,
    which submits a step's work at once, took 15 (Qwen4 Q8 on an RTX PRO 4500). macOS: the Metal package; the engines
    use the Apple GPU where they have a Metal path."""
    platform = platform or platform_name()
    engine = engine or getattr(family, "engine_artifact", None)
    engines = [e for e in index.get("engines", []) if e.get("platform") == platform
               and (not engine or not e.get("engines") or engine in e["engines"])]
    out = {"entry": None, "backend": "cpu", "gpu": None, "reason": "", "candidates": []}
    if not engines:
        out["reason"] = f"the release has no engine package for {platform or 'this system'}"
        return out
    gpu = hw.get("gpu") or {}
    nvidia, vk = gpu.get("nvidia") or [], gpu.get("vulkan")

    def first(backend):
        return next((e for e in engines if backend in (e.get("backends") or [])), None)

    if platform == "macos-arm64":
        entry = first("metal") or first("cpu")
        out.update(entry=entry, backend="cpu",
                   reason="Apple GPU, unified memory: the engines with a Metal path use it (COLI_METAL=0 keeps the CPU)")
        return out
    windows = platform.startswith("windows")
    want_cuda = requested == "cuda" or (requested == "auto" and (platform.startswith("linux") or windows))
    if nvidia and want_cuda and requested != "cpu":
        card = nvidia[0]
        sm = setup_hw.compute_cap_sm(card.get("compute_cap"))
        for entry in engines:
            if "cuda" not in (entry.get("backends") or []):
                continue
            minimum = (entry.get("min_driver") or {}).get("nvidia")
            if family.id not in cuda_engines:
                out["reason"] = f"{family.display_name} has no CUDA path"
                break
            if not _sm_runs(sm, entry.get("archs")):
                out["reason"] = (f"the CUDA package was built for {', '.join(entry.get('archs') or [])} and the "
                                 f"{card.get('name')} is compute {card.get('compute_cap') or 'unknown'}")
                continue
            if not _driver_ok(card.get("driver"), minimum):
                out["reason"] = (f"the CUDA package needs NVIDIA driver {minimum} or newer, and this one is "
                                 f"{card.get('driver') or 'unknown'}: update the driver for CUDA")
                continue
            if windows and requested == "auto":
                if vk and "vulkan" in (entry.get("backends") or []):   # the same package runs both: measured
                    out.update(entry=entry, backend="vulkan", gpu=vk.get("name"), candidates=["vulkan", "cuda"],
                               reason=f"{card.get('name')}: Vulkan and CUDA, the faster measured here")
                    return out
                break
            out.update(entry=entry, backend="cuda", gpu=card.get("name"),
                       reason=f"{card.get('name')} (compute {card.get('compute_cap')}, driver {card.get('driver')})")
            return out
        if requested == "cuda":
            raise ComponentError(out["reason"] or "no CUDA package of this release runs on this machine")
    if vk and requested in ("auto", "vulkan", "cuda"):
        integrated = vk.get("type") == "integrated"
        entry = first("vulkan")
        if integrated and requested == "auto" and entry and "cpu" in (entry.get("backends") or []):
            # an integrated GPU reads the same RAM as the CPU: faster on one engine and one chip, slower on
            # another (the 780M's Qwen3.6 against OLMoE): measured here, the GPU's guess first
            out["candidates"] = ["vulkan", "cpu"] if family.id in igpu_measured else ["cpu", "vulkan"]
        if not integrated or requested == "vulkan" or family.id in igpu_measured:
            if entry:
                why = out["reason"] + "; " if out["reason"] else ""
                if platform == "windows-x86_64" and nvidia and requested == "auto":
                    why += "on Windows Vulkan, which submits a step's work at once (--backend cuda for CUDA); "
                out.update(entry=entry, backend="vulkan", gpu=vk.get("name"), reason=f"{why}{vk.get('name')}, {vk.get('type')} GPU")
                return out
    if requested == "vulkan":
        raise ComponentError("--backend vulkan: no Vulkan device answered")
    if out["candidates"]:
        out.update(entry=first("vulkan"), backend="cpu", gpu=None,
                   reason=f"{vk.get('name')}, integrated GPU: it and the CPU, the faster measured here")
        return out
    entry = first("cpu")
    out.update(entry=entry, backend="cpu",
               reason=(out["reason"] + ": the engine runs on the CPU") if out["reason"] else "no GPU path: the engine runs on the CPU")
    return out


# ---------------------------------------------------------------- the package on disk


def components_root(setup_home):
    return os.path.join(setup_home, "components", "engine")


def package_dir(setup_home, entry, version):
    return os.path.join(components_root(setup_home), entry.get("package") or f"{version}-{entry['platform']}-{entry['flavor']}")


def verify_package(directory):
    """The package's manifest and every file it names, checked; the manifest."""
    path = os.path.join(directory, MANIFEST_NAME)
    try:
        with open(path, encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, ValueError) as error:
        raise ComponentError(f"{path}: {error}")
    for item in manifest.get("files", []):
        file = os.path.join(directory, item["path"])
        if not os.path.isfile(file):
            raise ComponentError(f"{file} is missing from the engine package")
        if os.path.getsize(file) != item.get("bytes") or sha256_file(file) != item.get("sha256"):
            raise ComponentError(f"{file} does not match the engine package's manifest")
    return manifest


def install(entry, base, setup_home, version, out=print, fetch_to=None, extract=None):
    """The package in place (downloaded, its SHA-256 checked, unpacked, every file checked); its folder.
    One already there and whole is kept."""
    dest = package_dir(setup_home, entry, version)
    if os.path.isdir(dest):
        try:
            verify_package(dest)
            return dest
        except ComponentError as error:
            out(f"  the engine package in {dest} is not whole ({error}): fetching it again")
            shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(components_root(setup_home), exist_ok=True)
    work = tempfile.mkdtemp(prefix=".partial-", dir=components_root(setup_home))
    try:
        archive = os.path.join(work, entry["archive"])
        source = base.rstrip("/") + "/" + entry["archive"]
        size = entry.get("bytes") or 0
        out(f"  engine package: {entry['archive']} ({size / 1e9:.2f} GB)")
        if fetch_to:
            fetch_to(source, archive)
        elif source.startswith(("http://", "https://")):
            request = urllib.request.Request(source, headers={"User-Agent": "colibri-setup"})
            with urllib.request.urlopen(request, timeout=120) as response, open(archive, "wb") as f:
                shutil.copyfileobj(response, f, 1 << 20)
        else:
            shutil.copyfile(source, archive)
        if sha256_file(archive) != entry.get("sha256"):
            raise ComponentError(f"{entry['archive']}: its SHA-256 is not the index's")
        unpacked = os.path.join(work, "unpacked")
        if extract is None:
            from setup_flow import extract_archive as extract
        extract(archive, unpacked)
        roots = os.listdir(unpacked)
        top = os.path.join(unpacked, roots[0]) if len(roots) == 1 and os.path.isdir(os.path.join(unpacked, roots[0])) else unpacked
        verify_package(top)
        os.replace(top, dest)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    out(f"  engine package checked: {dest}")
    return dest


def installed(setup_home):
    """The packages on disk: [(folder, manifest or None)]."""
    root = components_root(setup_home)
    rows = []
    if os.path.isdir(root):
        for name in sorted(os.listdir(root)):
            path = os.path.join(root, name)
            if name.startswith(".") or not os.path.isdir(path):
                continue
            try:
                with open(os.path.join(path, MANIFEST_NAME), encoding="utf-8") as f:
                    rows.append((path, json.load(f)))
            except (OSError, ValueError):
                rows.append((path, None))
    return rows


def default_setup_home():
    """setup_flow.setup_home()'s answer without importing it (coli's start-up path)."""
    explicit = os.environ.get("COLI_SETUP_HOME")
    if explicit:
        return os.path.abspath(os.path.expanduser(explicit))
    if sys.platform == "win32":
        return os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser(r"~\AppData\Local"), "colibri")
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Application Support/colibri")
    return os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), "colibri")


def current_engine_dir(setup_home=None):
    """The engine package a terminal bundle's commands run: the one the setup recorded (setup.json's engine), else
    the newest on disk for this system; None when there is none."""
    home = setup_home or default_setup_home()
    try:
        with open(os.path.join(home, "setup.json"), encoding="utf-8") as f:
            engine = json.load(f).get("engine") or ""
        folder = os.path.dirname(engine)
        if engine and os.path.isfile(os.path.join(folder, MANIFEST_NAME)):
            return folder
    except (OSError, ValueError, AttributeError):
        pass
    here = platform_name()
    rows = [(version_tuple(m.get("version")), path) for path, m in installed(home) if m and m.get("platform") == here]
    return max(rows)[1] if rows else None


def find_engine(artifact, setup_home=None, exe=None):
    """The engine `artifact` among the installed packages: the setup's own package first, else the newest of this
    system's that carries it; None when none does (a `colibri serve` of a model the setup has not fetched yet)."""
    home = setup_home or default_setup_home()
    exe = (".exe" if sys.platform == "win32" else "") if exe is None else exe
    first = current_engine_dir(home)
    if first and os.path.isfile(os.path.join(first, artifact + exe)):
        return os.path.join(first, artifact + exe)
    here = platform_name()
    rows = [(version_tuple(m.get("version")), path) for path, m in installed(home)
            if m and m.get("platform") == here and artifact in (m.get("engines") or [])
            and os.path.isfile(os.path.join(path, artifact + exe))]
    return os.path.join(max(rows)[1], artifact + exe) if rows else None
