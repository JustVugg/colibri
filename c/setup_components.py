#!/usr/bin/env python3
"""The engine packages of a release, for a colibri that is not a source checkout.

A release carries, beside the archives of old, one terminal bundle per system (the
launcher with its own Python: tools/release_components.py) and the engines in
packages of their own, one per system and GPU backend:

    colibri-engine-<version>-linux-x86_64-cuda13-<engine>.tar.gz   CUDA (runtime linked in), Vulkan, the CPU
    colibri-engine-<version>-linux-x86_64-vulkan.tar.gz            Vulkan and the CPU
    colibri-engine-<version>-linux-aarch64-cuda13-<engine>.tar.gz  CUDA for GB10 (DGX Spark), Vulkan, the CPU
    colibri-engine-<version>-windows-x86_64-vulkan.zip             Vulkan and the CPU
    colibri-engine-<version>-windows-x86_64-cuda-<engine>.zip      CUDA through coli_cuda.dll (nemochonk: nemochonk_cuda.dll), Vulkan, the CPU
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
import re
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
SIGNATURE_SUFFIX = ".sig"
MANIFEST_NAME = "engine-component.json"
#: The release's signing keys (Ed25519, hex): an index is used only when one of them signed it
#: (colibri-components.json.sig: "ed25519 <key hex> <signature base64>"), so a package's SHA-256 in it can be trusted.
#: Their secret halves stay on the maintainer's machines under a passphrase (tools/release_sign.py), never in the
#: repository or in CI: the release job uploads an unsigned index, and `release_sign.py release TAG` signs it once
#: every archive it names is the file GitHub holds. The second key is kept offline, apart from the first: it signs
#: when the first is lost, and a release it signs can drop the first from this list.
#: COLIBRI_FEED_KEY adds one more (a feed you built and signed yourself); COLIBRI_FEED_UNSIGNED=1 takes an index with
#: no signature at all (a build tried on this machine), and says so.
TRUSTED_KEYS = (
    "b27cbb09f7098b55b954fc4d1856e3eb76e1069dd8590210b243fb7fdc771373",   # the release key
    "d4dfd3f8ca02e775e0ff3ab4ea0ef459ac623a44cdf4c08b3b3afc0ddd2c9d1c",   # the offline spare
)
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
    if not explicit:   # the feed the install script was given (a build tried before it is published)
        try:
            with open(os.path.join(default_setup_home(), "feed"), encoding="utf-8-sig") as f:   # (a BOM is not the path's)
                explicit = f.read().strip()
        except OSError:
            explicit = None
    if explicit:
        return [explicit]
    latest = f"{RELEASE_DOWNLOAD}/latest/download/{INDEX_NAME}"
    if not version or version == "latest":
        return [latest]
    tag = version if str(version).startswith("v") else f"v{version}"
    return [f"{RELEASE_DOWNLOAD}/download/{tag}/{INDEX_NAME}", latest]


def trusted_keys():
    keys = [k.lower() for k in TRUSTED_KEYS]
    extra = os.environ.get("COLIBRI_FEED_KEY", "").strip().lower()
    if extra:
        keys.append(extra)
    return keys


def check_signature(raw, sig_text, keys=None):
    """The key (hex) that signed `raw` (the index's bytes as published), or a ComponentError naming why not."""
    import base64
    import sig_ed25519
    keys = trusted_keys() if keys is None else keys
    parts = (sig_text or "").split()
    if len(parts) != 3 or parts[0] != "ed25519":
        raise ComponentError("the index's signature file is not one colibri writes")
    key = parts[1].lower()
    if key not in keys:
        raise ComponentError(f"the index is signed with a key this colibri does not trust ({key[:16]}...)")
    try:
        ok = sig_ed25519.verify(bytes.fromhex(key), raw, base64.b64decode(parts[2], validate=True))
    except ValueError:
        ok = False
    if not ok:
        raise ComponentError("the index's signature does not match it: it was changed after it was signed")
    return key


def plain_name(name):
    """A file name with no folder in it (an index names its archives and package folders so)."""
    return (isinstance(name, str) and bool(name) and name not in (".", "..")
            and os.path.basename(name) == name and "/" not in name and "\\" not in name)


STATE_NAME = "update-state.json"


def update_state(setup_home=None):
    """<setup home>/update-state.json: {"accepted": the newest release whose signed index this computer took from
    GitHub, "skipped": releases rolled back here, not offered again}; a damaged or missing file reads as empty."""
    try:
        with open(os.path.join(setup_home or default_setup_home(), STATE_NAME), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_update_state(state, setup_home=None):
    home = setup_home or default_setup_home()
    os.makedirs(home, exist_ok=True)
    path = os.path.join(home, STATE_NAME)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, path)


def pinned_for(entry, setup_home=None):
    """The engine package `colibri update --rollback` went back to, when it is of `entry`'s kind and whole; else None."""
    folder = update_state(setup_home).get("pinned")
    if not folder or not os.path.isdir(folder):
        return None
    try:
        manifest = verify_package(folder)
    except ComponentError:
        return None
    return folder if same_kind(manifest, entry) else None


def load_index(version, fetch=None, out=None, allow_older=False):
    """The index and the base it names its archives against (a URL or a folder), its signature checked. The index
    read from a version's own release must be that version, and one from GitHub older than the newest this computer
    already took is refused (an older signed release served again), unless `allow_older` (a release asked for by
    number). A feed of your own (COLIBRI_FEED) is taken as it is."""
    fetch = fetch or _fetch
    errors = []
    tag = None
    if version and version != "latest":
        tag = version if str(version).startswith("v") else f"v{version}"
    state = update_state()
    floor = None if allow_older else state.get("accepted")
    for where in feed_location(version):
        try:
            if where.startswith(("http://", "https://")):
                raw = fetch(where)
                try:
                    sig = fetch(where + SIGNATURE_SUFFIX).decode("utf-8")
                except (OSError, ValueError):
                    sig = None
                base = where.rsplit("/", 1)[0]
            else:
                path = os.path.join(where, INDEX_NAME) if os.path.isdir(where) else where
                with open(path, "rb") as f:
                    raw = f.read()
                try:
                    with open(path + SIGNATURE_SUFFIX, encoding="utf-8") as f:
                        sig = f.read()
                except OSError:
                    sig = None
                base = os.path.dirname(os.path.abspath(path))
            data = json.loads(raw.decode("utf-8"))
        except (OSError, ValueError) as error:
            errors.append(f"{where}: {error}")
            continue
        if sig is None:
            if os.environ.get("COLIBRI_FEED_UNSIGNED") != "1":
                errors.append(f"{where}: no signature ({INDEX_NAME}{SIGNATURE_SUFFIX}); COLIBRI_FEED_UNSIGNED=1 takes it unsigned")
                continue
            (out or print)(f"  {where}: unsigned index taken (COLIBRI_FEED_UNSIGNED=1)")
        else:
            try:
                check_signature(raw, sig)
            except ComponentError as error:
                errors.append(f"{where}: {error}")
                continue
        if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION or not isinstance(data.get("engines"), list):
            errors.append(f"{where}: not an index of colibri's engine packages")
            continue
        if tag and where == f"{RELEASE_DOWNLOAD}/download/{tag}/{INDEX_NAME}" and data.get("version") != tag[1:]:
            errors.append(f"{where}: the index there is version {data.get('version')}, not {tag[1:]}")
            continue
        entries = data["engines"] + list(data.get("terminals") or []) + list(data.get("installers") or [])
        if not all(isinstance(e, dict) and plain_name(e.get("archive")) and plain_name(e.get("package") or e.get("archive"))
                   for e in entries):
            errors.append(f"{where}: an archive or package name in the index is not a plain file name")
            continue
        official = where.startswith(RELEASE_DOWNLOAD + "/")
        if official and floor and version_tuple(data.get("version")) < version_tuple(floor):
            errors.append(f"{where}: release {data.get('version')} is older than {floor}, which this computer already "
                          "took; an older release served again is not taken")
            continue
        if official and sig is not None and version_tuple(data.get("version")) > version_tuple(state.get("accepted")):
            try:
                save_update_state(dict(state, accepted=data.get("version")))
            except OSError:
                pass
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


def windows_hip_runtime_dir():
    """The folder whose amdhip64_7.dll a Windows HIP engine binds (COLI_HIP_RUNTIME_DIR, backend_loader.c):
    the one COLI_HIP_RUNTIME_DIR names, else the AMD driver's, which every Adrenalin install puts in System32.
    None where neither holds one."""
    named = os.environ.get("COLI_HIP_RUNTIME_DIR", "").strip('"')
    system = os.path.join(os.environ.get("SystemRoot") or r"C:\Windows", "System32")
    for folder in (named, system):
        if folder and os.path.isfile(os.path.join(folder, "amdhip64_7.dll")):
            return folder
    return None


def rocm_runtime():
    """Whether ROCm's HIP runtime can be loaded here (a ROCm package's engines need it)."""
    if sys.platform == "win32":
        return windows_hip_runtime_dir() is not None
    import ctypes.util
    if ctypes.util.find_library("amdhip64"):
        return True
    for base in (os.environ.get("ROCM_PATH"), "/opt/rocm"):
        if base and any(os.path.exists(os.path.join(base, d, "libamdhip64.so")) for d in ("lib", "lib64")):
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
    engine has a CUDA path; else a Vulkan GPU takes Vulkan; else the CPU. Windows takes Vulkan unless CUDA is asked for
    or the engine's package has no Vulkan (nemochonk's):
    under the WDDM driver every kernel launch went through the driver and CUDA ran a decode step in 84 ms where Vulkan,
    which submits a step's work at once, took 15 (Qwen4 Q8 on an RTX PRO 4500). macOS: the Metal package; the engines
    use the Apple GPU where they have a Metal path."""
    platform = platform or platform_name()
    engine = engine or getattr(family, "engine_artifact", None)
    engines = [e for e in index.get("engines", []) if e.get("platform") == platform
               and (not engine or not e.get("engines") or engine in e["engines"])]
    if any("hip" in (e.get("backends") or []) for e in engines) and not rocm_runtime():
        engines = [e for e in engines if "hip" not in (e.get("backends") or [])]   # they need ROCm's runtime to start
    out = {"entry": None, "backend": "cpu", "gpu": None, "reason": "", "candidates": []}
    if not engines:
        out["reason"] = f"the release has no engine package for {platform or 'this system'}"
        return out
    gpu = hw.get("gpu") or {}
    nvidia, vk = gpu.get("nvidia") or [], gpu.get("vulkan")

    def first(backend):
        fits = [e for e in engines if backend in (e.get("backends") or [])]
        if backend not in ("cuda", "hip"):
            # the CUDA and ROCm packages run Vulkan and the CPU too, but carry their toolkit's libraries: a
            # machine that takes Vulkan or the CPU gets the package without them (Qwen3.6 on Linux: 0.02 GB
            # instead of 0.13)
            fits.sort(key=lambda e: bool({"cuda", "hip"} & set(e.get("backends") or [])))
        return fits[0] if fits else None

    if platform == "macos-arm64":
        entry = first("metal") or first("cpu")
        out.update(entry=entry, backend="cpu",
                   reason="Apple GPU, unified memory: Qwen4 and Qwen3.8 run on it, NemoChonk in its own container "
                          "(COLI_METAL=0 keeps the CPU); GLM-5.2, Inkling and Kimi K3 with COLI_METAL=1; the others on the CPU")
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
            # (a package with no Vulkan, nemochonk's, has nothing to measure CUDA against: CUDA)
            if windows and requested == "auto" and "vulkan" in (entry.get("backends") or []):
                if vk:   # the same package runs both: measured
                    out.update(entry=entry, backend="vulkan", gpu=vk.get("name"), candidates=["vulkan", "cuda"],
                               reason=f"{card.get('name')}: Vulkan and CUDA, the faster measured here")
                    return out
                break
            out.update(entry=entry, backend="cuda", gpu=card.get("name"),
                       reason=f"{card.get('name')} (compute {card.get('compute_cap')}, driver {card.get('driver')})")
            return out
        if requested == "cuda":
            raise ComponentError(out["reason"] or "no CUDA package of this release runs on this machine")
    amd = vk and re.search(r"\b(AMD|Radeon)\b", vk.get("name") or "", re.I)
    # Linux with ROCm, or Windows with the AMD driver's HIP runtime (amdhip64_7.dll): the same choice, the faster of
    # HIP and Vulkan measured here
    if amd and requested in ("auto", "cuda", "hip") and (platform.startswith("linux") or windows) \
            and family.id in cuda_engines:
        rocm = next((e for e in engines if "hip" in (e.get("backends") or [])), None)
        if rocm and rocm_runtime():
            # the engine's CUDA path, compiled for ROCm: where Vulkan runs too, the faster measured here
            both = "vulkan" in (rocm.get("backends") or []) and requested == "auto"
            out.update(entry=rocm, backend="cuda", gpu=vk.get("name"), candidates=["cuda", "vulkan"] if both else [],
                       reason=f"{vk.get('name')} through ROCm (HIP)" + ("; Vulkan too, the faster measured here" if both else ""))
            return out
        if requested == "hip":
            raise ComponentError("no HIP runtime on this machine (libamdhip64 with ROCm on Linux, the AMD driver's "
                                 "amdhip64_7.dll on Windows), or no ROCm package in this release")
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


def same_kind(a, b):
    """Two package manifests of the same platform, flavor and engines (versions of one package)."""
    return bool(a and b) and a.get("platform") == b.get("platform") and a.get("flavor") == b.get("flavor") \
        and sorted(a.get("engines") or []) == sorted(b.get("engines") or [])


def prune(setup_home, like, keep, out=print):
    """The engine packages of `like`'s kind (a manifest) but those in `keep` (folders), removed; the folders gone.
    A folder another program holds (an engine still running on Windows) stays, and is named."""
    root = components_root(setup_home)
    keep = {os.path.realpath(k) for k in keep if k}
    gone = []
    for name in os.listdir(root) if os.path.isdir(root) else []:
        if name.startswith(".trash-"):   # what an earlier prune could not finish
            shutil.rmtree(os.path.join(root, name), ignore_errors=True)
    for path, manifest in installed(setup_home):
        if os.path.realpath(path) in keep or not same_kind(manifest, like):
            continue
        trash = os.path.join(root, f".trash-{os.path.basename(path)}-{os.getpid()}")
        try:
            os.rename(path, trash)   # first out of the list, in one step; refused while a file in it is in use
        except OSError:
            out(f"  {os.path.basename(path)} is in use: it goes at the next update")
            continue
        shutil.rmtree(trash, ignore_errors=True)
        gone.append(path)
    return gone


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
