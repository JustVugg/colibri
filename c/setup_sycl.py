#!/usr/bin/env python3
"""The SYCL backend's part of `coli setup`: what an Intel card needs, installing it after asking,
the oneAPI runtime an engine needs when it runs, and the Level Zero checks that end the setup.

    toolchain  the oneAPI DPC++/C++ compiler (icpx), ocloc for the kernels compiled ahead of time,
               the Level Zero loader and the GPU's compute runtime (toolchain_info)
    install    the packages for what is missing and the repository each comes from (install_plan);
               run only after the user says yes, or with `coli setup --install`, every command
               printed before it runs and logged in logs/install-sycl.log (run_install)
    build      make's environment for SYCL=1: the oneAPI environment (setvars.sh) when there is one,
               the compiler's folders on the paths in any case (build_environment)
    runtime    the oneAPI library folders an engine needs, which the setup keeps in its configuration
               so that `coli start` and every other `coli` command run without setvars.sh
               (runtime_environment, apply_saved_runtime)
    checks     the Level Zero checks that end a SYCL setup and that `coli doctor --gpu` runs
               (level_zero_checks): the cards listed, a kernel on each, the engine's first forward

Nothing here changes the system by itself: install_plan only describes, and run_install runs what
the caller was allowed to run.
"""
import glob
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

#: Where the oneAPI installers put the toolkits (the system's, then a user's own)
ONEAPI_DEFAULT_ROOTS = ("/opt/intel/oneapi", "~/intel/oneapi")
#: The system's library folders, looked in after the loader's cache
SYSTEM_LIB_DIRS = ("/usr/lib/x86_64-linux-gnu", "/lib/x86_64-linux-gnu", "/usr/lib64", "/lib64",
                   "/usr/lib", "/usr/local/lib")
#: What a SYCL engine and its runtime load from the oneAPI folders (an engine links libsycl and
#: libintlc; libsycl loads the unified runtime and its Level Zero adapter, which need libumf)
RUNTIME_LIBS = ("libsycl.so.*", "libintlc.so.5", "libur_loader.so.0", "libumf.so.1")

#: Intel's oneAPI repositories (the compiler comes from there on every distribution)
ONEAPI_APT = {
    "url": "https://apt.repos.intel.com/oneapi",
    "key": "https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB",
    "keyring": "/usr/share/keyrings/oneapi-archive-keyring.gpg",
    "list": "/etc/apt/sources.list.d/oneAPI.list",
    "line": "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main",
}
ONEAPI_DNF = {
    "url": "https://yum.repos.intel.com/oneapi",
    "key": "https://yum.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB",
    "file": "/etc/yum.repos.d/oneAPI.repo",
}
COMPILER_PACKAGE = "intel-oneapi-compiler-dpcpp-cpp"
#: Per system: the packages for each need. "compiler" comes from Intel's repository, the rest from
#: the distribution's own archive.
SYCL_PACKAGES = {
    "debian": {"build": ["build-essential"], "cxx": ["g++"], "compiler": [COMPILER_PACKAGE],
               "runtime": ["intel-opencl-icd", "libze-intel-gpu1", "libze1"], "ocloc": ["intel-ocloc"],
               "hwloc": ["libhwloc15"]},
    "fedora": {"build": ["gcc", "make", "libgomp"], "cxx": ["gcc-c++"], "compiler": [COMPILER_PACKAGE],
               "runtime": ["intel-compute-runtime", "oneapi-level-zero"], "ocloc": ["intel-ocloc"],
               "hwloc": ["hwloc-libs"]},
}
#: What each need is, in a sentence
NEED_WHAT = {
    "build": "a C compiler and make",
    "cxx": "the C++ standard library headers (icpx compiles against the system's)",
    "compiler": "the oneAPI DPC++/C++ compiler (icpx)",
    "runtime": "the Intel GPU compute runtime with Level Zero (the loader and the GPU's driver)",
    "ocloc": "ocloc, which compiles the kernels ahead of time for the card",
    "hwloc": "hwloc, which the oneAPI runtime loads",
}
INTEL_GPU_DOCS = "https://dgpu-docs.intel.com"
ONEAPI_DOWNLOAD = "https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler-download.html"
#: The first releases whose own compute runtime runs the cards the SYCL build names (the Arc
#: B-series and the Data Center GPU Max): before them the runtime comes from Intel's packages
DISTRO_RUNTIME_SINCE = {"ubuntu": (25, 4), "pop": (25, 4), "debian": (13,)}


# ---------------------------------------------------------------- the toolchain


def _version_key(path):
    """compiler/<version>/bin/icpx sorts by its version: 2026.10 after 2026.2"""
    folder = os.path.basename(os.path.dirname(os.path.dirname(path)))
    return tuple(int(part) for part in re.findall(r"\d+", folder)), folder


def oneapi_roots(environ=None):
    """The folders a oneAPI install may be in: ONEAPI_ROOT, the one CMPLR_ROOT is part of (both set
    by setvars.sh), then the installers' defaults."""
    environ = os.environ if environ is None else environ
    roots = []
    if environ.get("ONEAPI_ROOT"):
        roots.append(environ["ONEAPI_ROOT"])
    cmplr = (environ.get("CMPLR_ROOT") or "").rstrip("/")
    if cmplr:
        roots.append(os.path.dirname(os.path.dirname(cmplr)))
    roots += [os.path.expanduser(root) for root in ONEAPI_DEFAULT_ROOTS]
    out = []
    for root in roots:
        if root and os.path.abspath(root) not in out:
            out.append(os.path.abspath(root))
    return out


def find_icpx(environ=None, which=shutil.which):
    """The oneAPI DPC++/C++ compiler: on the PATH, else under CMPLR_ROOT, else in a oneAPI folder
    (compiler/latest, or the newest compiler/<version>). None when there is none."""
    environ = os.environ if environ is None else environ
    found = which("icpx")
    if found:
        return found
    cmplr = environ.get("CMPLR_ROOT")
    if cmplr and os.path.isfile(os.path.join(cmplr, "bin", "icpx")):
        return os.path.join(cmplr, "bin", "icpx")
    for root in oneapi_roots(environ):
        latest = os.path.join(root, "compiler", "latest", "bin", "icpx")
        if os.path.isfile(latest):
            return latest
        versions = sorted(glob.glob(os.path.join(glob.escape(root), "compiler", "*", "bin", "icpx")),
                          key=_version_key)
        if versions:
            return versions[-1]
    return None


def parse_icpx_version(text):
    """"2026.2.0" from `icpx --version` ("Intel(R) oneAPI DPC++/C++ Compiler 2026.2.0
    (2026.2.0.20261001)"); None when it says no version."""
    match = re.search(r"Compiler\s+(\d+\.\d+(?:\.\d+)*)", text or "")
    return match.group(1) if match else None


def compiler_root(icpx):
    """The compiler's own folder (.../compiler/2026.2), the link to "latest" followed"""
    return os.path.dirname(os.path.dirname(os.path.realpath(icpx)))


def oneapi_root_of(icpx):
    """The oneAPI folder the compiler is part of (the one with setvars.sh), or None for a compiler
    installed on its own"""
    parent = os.path.dirname(compiler_root(icpx))
    return os.path.dirname(parent) if os.path.basename(parent) == "compiler" else None


def runtime_library_dirs(icpx):
    """The folders that hold what a SYCL engine loads (RUNTIME_LIBS), each once, as real paths: an
    engine linked against libsycl.so.9 keeps finding it after a newer oneAPI moves "latest"."""
    croot = compiler_root(icpx)
    root = oneapi_root_of(icpx)
    candidates = [os.path.join(croot, "lib"), os.path.join(croot, "opt", "compiler", "lib")]
    if root:
        candidates.append(os.path.join(root, "umf", "latest", "lib"))
        candidates += sorted(glob.glob(os.path.join(glob.escape(root), "umf", "*", "lib")), reverse=True)
        candidates.append(os.path.join(root, "redist", "lib"))
    dirs = []
    for pattern in RUNTIME_LIBS:
        for folder in candidates:
            if glob.glob(os.path.join(glob.escape(folder), pattern)):
                real = os.path.realpath(folder)
                if real not in dirs:
                    dirs.append(real)
                break
    return dirs


def parse_ldconfig(text):
    """{library name: path} from `ldconfig -p` (the loader's cache), the first entry of each name"""
    found = {}
    for line in (text or "").splitlines():
        match = re.match(r"^\s*(\S+)\s+\(([^)]*)\)\s+=>\s+(\S+)\s*$", line)
        if match and match.group(1) not in found:
            found[match.group(1)] = match.group(3)
    return found


def _ldconfig_cache(run):
    exe = shutil.which("ldconfig") or next((p for p in ("/sbin/ldconfig", "/usr/sbin/ldconfig")
                                             if os.path.isfile(p)), None)
    return parse_ldconfig(run([exe, "-p"])) if exe else {}


def find_library(name, cache, extra_dirs=()):
    """Where the loader would find `name`: its cache, else a system library folder or one of
    `extra_dirs`; None when it is nowhere."""
    if cache.get(name):
        return cache[name]
    for folder in tuple(extra_dirs) + SYSTEM_LIB_DIRS:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    return None


def _run_text(cmd, timeout=30):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout,
                              stdin=subprocess.DEVNULL).stdout
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""


def toolchain_info(environ=None, which=shutil.which, run=_run_text):
    """What this machine has for the SYCL build and its run, without running anything but
    `icpx --version` and `ldconfig -p`: the compiler (icpx, its version, its oneAPI folder and
    setvars.sh), ocloc, the C++ compiler icpx compiles host code against, the Level Zero loader
    (libze_loader), the GPU's Level Zero driver (libze_intel_gpu, the compute runtime), hwloc, the
    OpenCL driver, and the oneAPI library folders an engine needs (sycl_lib_dirs)."""
    environ = os.environ if environ is None else environ
    icpx = find_icpx(environ, which)
    info = {"icpx": icpx, "icpx_version": None, "oneapi_root": None, "setvars": None,
            "ocloc": which("ocloc"), "cxx": which("g++") or which("c++"), "sycl_lib_dirs": []}
    if icpx:
        info["icpx_version"] = parse_icpx_version(run([icpx, "--version"]))
        info["oneapi_root"] = oneapi_root_of(icpx)
        setvars = os.path.join(info["oneapi_root"], "setvars.sh") if info["oneapi_root"] else None
        info["setvars"] = setvars if setvars and os.path.isfile(setvars) else None
        info["sycl_lib_dirs"] = runtime_library_dirs(icpx)
    cache = _ldconfig_cache(run)
    info["ze_loader"] = find_library("libze_loader.so.1", cache, info["sycl_lib_dirs"])
    info["ze_gpu"] = find_library("libze_intel_gpu.so.1", cache)
    info["hwloc"] = find_library("libhwloc.so.15", cache, info["sycl_lib_dirs"])
    info["opencl_icd"] = any(os.path.isfile(os.path.join("/etc/OpenCL/vendors", name))
                             for name in ("intel.icd", "intel64.icd"))
    return info


# ---------------------------------------------------------------- what is missing


def needs_for(cards, tc):
    """What the SYCL build and run on these cards still need here: a list of NEED_WHAT keys, and the
    groups that own render nodes this user cannot open (the user joins them)."""
    needs = []
    if not tc.get("can_build"):
        needs.append("build")
    elif not tc.get("cxx"):
        needs.append("cxx")
    if not tc.get("icpx"):
        needs.append("compiler")
    if not (tc.get("ze_loader") and tc.get("ze_gpu")):
        needs.append("runtime")
    if any(card.get("family") for card in cards) and not tc.get("ocloc"):
        needs.append("ocloc")
    if not tc.get("hwloc"):
        needs.append("hwloc")
    groups = sorted({card.get("render_group") or "render" for card in cards
                     if card.get("render_node") and not card.get("render_access")})
    return needs, groups


def _release(os_info):
    """(id, (major, minor)) of the system release, from /etc/os-release's ID and VERSION_ID"""
    os_info = {k.lower(): v for k, v in (os_info or {}).items()}
    numbers = tuple(int(n) for n in re.findall(r"\d+", os_info.get("version_id") or "")[:2])
    return (os_info.get("id") or "").lower(), numbers


def distro_runtime_suffices(os_info):
    """True when the distribution's own compute runtime runs the cards the build names (its release
    is DISTRO_RUNTIME_SINCE or newer), False when it is older, None when nothing says (another
    distribution: its packages are offered, and the Level Zero checks say whether they serve)."""
    ident, version = _release(os_info)
    since = DISTRO_RUNTIME_SINCE.get(ident)
    if ident == "fedora":
        return True
    if since is None or not version:
        return None
    return version >= since


def install_plan(needs, os_info, kind, *, groups=(), user=None, root=False, exists=os.path.exists,
                 which=shutil.which):
    """What would be installed for `needs` (needs_for) on this system, and how:

        items    [{"what", "packages", "source"}]: each need, its packages, where they come from
        steps    [{"show"}]: the shell commands, in order, exactly as run_install runs them
        manual   what cannot be installed from here, in words with where to get it
        relogin  True when the user joins a group, which counts from the next login

    `kind` is setup_flow.distro_kind's answer. A plan with no steps installs nothing (manual says
    what to do instead)."""
    sudo = "" if root else "sudo "
    plan = {"items": [], "steps": [], "manual": [], "relogin": False}
    table = SYCL_PACKAGES.get(kind)
    ident, _version = _release(os_info)
    runtime_ok = distro_runtime_suffices(os_info)
    if kind == "fedora" and ident != "fedora":
        runtime_ok = False          # RHEL and its rebuilds: the runtime is Intel's (dgpu-docs)
    packages = []
    for need in needs:
        what = NEED_WHAT[need]
        if table is None:
            if need == "compiler":
                plan["manual"].append(f"{what}: {ONEAPI_DOWNLOAD}")
            elif need in ("runtime", "ocloc", "hwloc"):
                plan["manual"].append(f"{what}: from your distribution, or Intel's packages ({INTEL_GPU_DOCS})")
            else:
                plan["manual"].append(f"{what}: from your distribution")
            continue
        if need in ("runtime", "ocloc") and runtime_ok is False:
            plan["manual"].append(f"{what}: this release's packages predate the card; Intel's packages "
                                  f"for it are at {INTEL_GPU_DOCS}")
            continue
        if need == "compiler":
            source = f"Intel's oneAPI repository, {ONEAPI_APT['url'] if kind == 'debian' else ONEAPI_DNF['url']}"
        else:
            source = "your distribution's archive"
        plan["items"].append({"what": what, "packages": list(table[need]), "source": source})
        packages += [p for p in table[need] if p not in packages]
    steps = plan["steps"]
    if kind == "debian" and packages:
        if "compiler" in needs and not exists(ONEAPI_APT["list"]):
            if not (which("curl") and which("gpg")):
                steps.append(f"{sudo}apt-get update")
                steps.append(f"{sudo}apt-get install -y ca-certificates curl gnupg")
            steps.append(f"curl -fsSL {ONEAPI_APT['key']} | {sudo}gpg --dearmor --yes -o {ONEAPI_APT['keyring']}")
            steps.append(f"echo {shlex.quote(ONEAPI_APT['line'])} | {sudo}tee {ONEAPI_APT['list']} > /dev/null")
            plan["repository"] = {"name": "Intel's oneAPI repository", "url": ONEAPI_APT["url"],
                                  "key": ONEAPI_APT["key"], "keyring": ONEAPI_APT["keyring"],
                                  "list": ONEAPI_APT["list"], "line": ONEAPI_APT["line"]}
        steps.append(f"{sudo}apt-get update")
        steps.append(f"{sudo}apt-get install -y {' '.join(packages)}")
    elif kind == "fedora" and packages:
        if "compiler" in needs and not exists(ONEAPI_DNF["file"]):
            body = ("[oneAPI]\\nname=Intel oneAPI repository\\nbaseurl=%s\\nenabled=1\\ngpgcheck=1\\n"
                    "repo_gpgcheck=1\\ngpgkey=%s\\n" % (ONEAPI_DNF["url"], ONEAPI_DNF["key"]))
            steps.append(f"printf '{body}' | {sudo}tee {ONEAPI_DNF['file']} > /dev/null")
            plan["repository"] = {"name": "Intel's oneAPI repository", "url": ONEAPI_DNF["url"],
                                  "key": ONEAPI_DNF["key"], "list": ONEAPI_DNF["file"]}
        steps.append(f"{sudo}dnf install -y {' '.join(packages)}")
    for group in groups:
        if user:
            plan["items"].append({"what": f"access to the card's render node: {user} joins the {group} group",
                                  "packages": [], "source": "your system's groups"})
            steps.append(f"{sudo}usermod -aG {group} {shlex.quote(user)}")
            plan["relogin"] = True
    plan["steps"] = [{"show": step} for step in steps]
    return plan


def describe_plan(plan, log):
    """The plan as the lines the user reads before saying yes or no"""
    lines = []
    for item in plan["items"]:
        packages = f": {' '.join(item['packages'])}" if item["packages"] else ""
        lines.append(f"  - {item['what']}{packages} ({item['source']})")
    repo = plan.get("repository")
    if repo:
        lines.append(f"  {repo['name']} is added first: {repo['url']}, signed with the key at {repo['key']}"
                     + (f" (kept in {repo['keyring']})" if repo.get("keyring") else "")
                     + f", listed in {repo['list']}")
    for text in plan["manual"]:
        lines.append(f"  - not installed by the setup: {text}")
    if plan["steps"]:
        lines.append(f"  The commands (sudo asks for your password; each is logged in {log}):")
        lines += [f"    {step['show']}" for step in plan["steps"]]
    if plan["relogin"]:
        lines.append("  A new group counts from your next login (or in a shell started with `newgrp`).")
    return lines


def can_run_steps(root=None, which=shutil.which):
    """Whether this process can run the plan's commands: as root, or with sudo there"""
    root = (os.geteuid() == 0) if root is None and hasattr(os, "geteuid") else bool(root)
    return root or bool(which("sudo"))


def run_install(plan, log_path, say=print, popen=subprocess.Popen):
    """Run the plan's steps in order, each printed before it runs; its output goes to the terminal and,
    with the command and its exit status, to `log_path`. Stops at the first step that fails.
    Returns (True, None) or (False, the step that failed)."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8", errors="replace") as log:
        log.write(f"\n--- install for the SYCL backend {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        for step in plan["steps"]:
            say(f"  running: {step['show']}")
            log.write(f"$ {step['show']}\n")
            log.flush()
            try:
                process = popen(["sh", "-c", step["show"]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                encoding="utf-8", errors="replace")
            except OSError as error:
                log.write(f"[could not start: {error}]\n")
                return False, step
            for line in process.stdout:
                log.write(line)
                say(f"    {line.rstrip()}")
            code = process.wait()
            log.write(f"[exit {code}]\n")
            log.flush()
            if code != 0:
                return False, step
    return True, None


# ---------------------------------------------------------------- build and run environments


def merge_paths(front, current):
    """`front`'s folders first, then `current`'s that are not among them (a PATH-like value)"""
    out = [p for p in front if p]
    out += [p for p in (current or "").split(os.pathsep) if p and p not in out]
    return os.pathsep.join(out)


def source_setvars(setvars, environ, run=subprocess.run):
    """The environment setvars.sh makes from `environ`, or None when sourcing it did not work"""
    script = 'f=$1; shift; set +u; . "$f" >/dev/null 2>&1; env -0'
    try:
        result = run(["bash", "-c", script, "colibri-setvars", setvars], capture_output=True,
                     env=dict(environ), timeout=120, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    env = {}
    for item in (result.stdout or b"").split(b"\0"):
        key, sep, value = item.decode("utf-8", "replace").partition("=")
        if sep and key and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            env[key] = value
    return env if env.get("CMPLR_ROOT") or env.get("ONEAPI_ROOT") else None


def build_environment(tc, environ=None, source=source_setvars):
    """make's environment for a SYCL=1 build, so the user sources nothing: setvars.sh's when there
    is one and it was not sourced already, and in any case the compiler's folder on the PATH and the
    oneAPI library folders on the link and load paths (the engines' gcc link takes -lsycl and
    -lintlc from there)."""
    env = dict(os.environ if environ is None else environ)
    if tc.get("setvars") and not env.get("SETVARS_COMPLETED"):
        env = source(tc["setvars"], env) or env
    if tc.get("icpx"):
        env["PATH"] = merge_paths([os.path.dirname(tc["icpx"])], env.get("PATH"))
    dirs = tc.get("sycl_lib_dirs") or []
    for name in ("LIBRARY_PATH", "LD_LIBRARY_PATH"):
        if dirs:
            env[name] = merge_paths(dirs, env.get(name))
    return env


def runtime_environment(tc):
    """What a SYCL engine needs in its environment to start: the oneAPI library folders on the
    loader's path ({} when the toolchain names none)"""
    dirs = tc.get("sycl_lib_dirs") or []
    return {"LD_LIBRARY_PATH": os.pathsep.join(dirs)} if dirs else {}


def apply_saved_runtime(environ, cfg):
    """The launcher's side of runtime_environment: when the setup configured a SYCL engine (its
    configuration's "sycl_lib_dirs"), those library folders go in front of LD_LIBRARY_PATH in
    `environ` (each once, a folder that is gone left out), so every `coli` command and the engines
    it starts find the oneAPI runtime without setvars.sh. Returns True when it changed `environ`."""
    saved = (cfg or {}).get("sycl_lib_dirs")
    if not isinstance(saved, list) or not sys.platform.startswith("linux"):
        return False
    dirs = [d for d in saved if isinstance(d, str) and d and os.path.isdir(d)]
    if not dirs:
        return False
    merged = merge_paths(dirs, environ.get("LD_LIBRARY_PATH"))
    if merged == environ.get("LD_LIBRARY_PATH"):
        return False
    environ["LD_LIBRARY_PATH"] = merged
    return True


def read_saved_config(path):
    """The setup's configuration file as data, or None"""
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------- the Level Zero checks
#
# What ends a SYCL setup (before its configuration is saved as ready) and what `coli doctor --gpu`
# runs, in this order, each only after the one before passed:
#
#   gpu.sycl.list     coli-sycl-list --json: the runtime lists the cards on Level Zero, the ones
#                     asked for among them (and where the setup numbered them, at the same PCI
#                     addresses); no device is opened
#   gpu.sycl.kernel   sycl/tests/test_sycl_hello on each card: opened through the backend, a
#                     buffer copied in, a kernel run, copied back, bit for bit the host's result
#   gpu.sycl.forward  the engine itself: `coli web` as the configuration starts it, on a free
#                     port, one short greedy answer; tokens came out and the engine's log names
#                     each card ("[SYCL] device N: <name>")
#
# Each row is doctor's (doctor._check): {"id", "status" (pass, fail, skip), "summary", "details"}.

LIST_TIMEOUT, KERNEL_TIMEOUT, FORWARD_TIMEOUT = 120, 300, 1800
FORWARD_PROMPT = "Say hello in one short sentence."
FORWARD_TOKENS = 16
_LEVEL_ZERO = re.compile(r"level.?zero", re.IGNORECASE)


def _row(identifier, status, summary, **details):
    row = {"id": identifier, "status": status, "summary": summary}
    if details:
        row["details"] = details
    return row


def _run_check(cmd, env, timeout):
    """(exit code, output) of a check's program; (None, why) when it could not run or timed out"""
    try:
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace",
                                timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return None, f"no answer in {timeout} s"
    except OSError as error:
        return None, str(error)
    return result.returncode, (result.stdout or "") + (result.stderr or "")


def _tail(text, lines=6):
    return " | ".join(line.strip() for line in (text or "").strip().splitlines()[-lines:])


def card_words(device):
    """card 1, Intel(R) Arc(TM) Pro B60 Graphics"""
    return f"card {device.get('index')}, {device.get('name') or 'an Intel GPU'}"


def check_listed(launcher_dir, gpus, env, expected=None, run=_run_check):
    """gpu.sycl.list: the cards as the SYCL runtime lists them (coli-sycl-list --json, no device
    opened). Returns (rows, the cards to check next: coli-sycl-list's records). `gpus` is "auto"
    (every discrete card, else every card) or the ordinals; `expected` {ordinal: PCI address}
    is the setup's own numbering, which must name the same cards."""
    exe = os.path.join(launcher_dir, "coli-sycl-list")
    if not os.path.isfile(exe):
        return [_row("gpu.sycl.list", "fail", f"{exe} is not built (make coli-sycl-list SYCL=1 builds it "
                                              "beside the engine)")], []
    code, text = run([exe, "--json"], env, LIST_TIMEOUT)
    try:
        listed = json.loads(text[text.index("{"):]) if code == 0 else None
    except ValueError:
        listed = None
    if not isinstance(listed, dict) or not isinstance(listed.get("devices"), list):
        return [_row("gpu.sycl.list", "fail", f"coli-sycl-list --json answered nothing a program reads "
                                              f"(exit {code}): {_tail(text)}")], []
    devices = [d for d in listed["devices"] if isinstance(d, dict)]
    if not devices:
        return [_row("gpu.sycl.list", "fail", "the SYCL runtime sees no GPU: the kernel driver, the render "
                                              "node's permissions (the render group) or the Level Zero "
                                              "runtime (libze_intel_gpu)")], []
    if gpus and gpus != "auto":
        wanted = [int(part) for part in gpus.split(",")]
        absent = [n for n in wanted if not any(d.get("index") == n for d in devices)]
        if absent:
            return [_row("gpu.sycl.list", "fail", f"no card {absent[0]} among the {len(devices)} the SYCL runtime "
                                                  f"lists (0 to {len(devices) - 1})")], []
        chosen = [d for n in wanted for d in devices if d.get("index") == n]
    else:
        chosen = [d for d in devices if not d.get("integrated")] or devices
    rows = []
    for device in chosen:
        where = (device.get("pci_address") or "").lower()
        if not _LEVEL_ZERO.search(device.get("platform") or ""):
            return rows + [_row("gpu.sycl.list", "fail", f"{card_words(device)}: on {device.get('platform')}, not "
                                                         "Level Zero (the compute runtime, libze_intel_gpu)")], []
        want = (expected or {}).get(device.get("index"))
        if want and where and want.lower() != where:
            return rows + [_row("gpu.sycl.list", "fail", f"{card_words(device)} is at {where}, and the setup's "
                                                         f"card {device.get('index')} at {want}: the runtime does not "
                                                         "see every Intel GPU, so its numbers differ (pass --gpu "
                                                         "with coli-sycl-list's)")], []
        rows.append(_row("gpu.sycl.list", "pass",
                         f"{card_words(device)} ({where or 'no PCI address'}): listed on Level Zero, driver "
                         f"{device.get('driver') or 'unknown'}, no device opened",
                         index=device.get("index"), name=device.get("name"), pci_address=where,
                         platform=device.get("platform"), driver=device.get("driver")))
    return rows, chosen


def check_kernel(launcher_dir, devices, env, run=_run_check):
    """gpu.sycl.kernel: test_sycl_hello on each card (a kernel, bit-checked against the host)"""
    exe = os.path.join(launcher_dir, "sycl", "tests", "test_sycl_hello")
    if not os.path.isfile(exe):
        return [_row("gpu.sycl.kernel", "fail", f"{exe} is not built (make sycl/tests/test_sycl_hello SYCL=1)")]
    ordinals = ",".join(str(d.get("index")) for d in devices)
    code, text = run([exe, "--device", ordinals], env, KERNEL_TIMEOUT)
    rows = []
    for device in devices:
        line = re.search(rf"^\[SYCL\] hello: device {device.get('index')}, .*$", text or "", re.MULTILINE)
        failed = re.search(rf"^\[SYCL\] hello: FAIL device {device.get('index')}\b.*$", text or "", re.MULTILINE)
        if failed or not line or not line.group(0).endswith("bit-exact"):
            why = failed.group(0) if failed else _tail(text) or f"exit {code}"
            return rows + [_row("gpu.sycl.kernel", "fail", f"{card_words(device)}: {why}")]
        words = re.search(r": (\d+) words", line.group(0))
        rows.append(_row("gpu.sycl.kernel", "pass",
                         f"{card_words(device)}: a kernel over {words.group(1) if words else 'its'} words, "
                         "copied there and back, bit-exact against the host", index=device.get("index")))
    if code != 0:
        return rows + [_row("gpu.sycl.kernel", "fail", f"test_sycl_hello exited {code}: {_tail(text)}")]
    return rows


def free_port(host="127.0.0.1"):
    with socket.socket() as sock:
        sock.bind((host, 0))
        return sock.getsockname()[1]


def _http_json(url, body=None, timeout=5.0, api_key=None):
    """(status, JSON body or None) of one request; (None, None) when nothing answered"""
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, method="POST" if data else "GET")
    if data:
        request.add_header("Content-Type", "application/json")
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            code = response.status
    except urllib.error.HTTPError as error:
        raw, code = error.read(), error.code
    except (OSError, ValueError):
        return None, None
    try:
        return code, json.loads(raw.decode("utf-8", "replace"))
    except ValueError:
        return code, None


def forward_args(args, port):
    """The configuration's `coli` arguments (setup_flow.launcher_args) for the check: the loopback,
    a port of its own, no browser and no chat UI"""
    out = list(args)
    for flag, value in (("--host", "127.0.0.1"), ("--port", str(port))):
        if flag in out:
            out[out.index(flag) + 1] = value
        else:
            out += [flag, value]
    return out + [flag for flag in ("--no-browser", "--no-ui") if flag not in out]


#: the engine's line for a card it opened: coli_sycl_open's "[SYCL] device N: <name>, X GB, profile ..."
#: or the backend's "[SYCL] device N: <name> arch=..."; not its other "[SYCL] device N: ..." lines (cannot
#: open, close, scratch slot), whose text may hold a comma too
OPENED_LINE = re.compile(r"^\[SYCL\] device (\d+): ([^\n]+?)(?:, [\d.]+ GB, profile | arch=)", re.MULTILINE)


def check_forward(coli, args, devices, gpus, env, log_path, *, timeout=FORWARD_TIMEOUT, http=_http_json,
                  popen=subprocess.Popen, stop=None, clock=time.monotonic, sleep=time.sleep):
    """gpu.sycl.forward: the engine's first forward on the card. `coli web` with the configuration's
    arguments (forward_args) in the background, its output in `log_path`; once /health answers, one
    greedy chat completion of FORWARD_TOKENS tokens for the model /v1/models lists; then the server stopped (`coli stop --port`).
    Passes when tokens came out and the log has the engine's "[SYCL] device N: <name>" line for
    every card asked for (any card for --gpu auto)."""
    port = free_port()
    cmd = [sys.executable, coli] + forward_args(args, port)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    base = f"http://127.0.0.1:{port}"
    api_key = (env or {}).get("COLI_API_KEY")
    start = os.path.getsize(log_path) if os.path.isfile(log_path) else 0   # the checks before wrote theirs
    with open(log_path, "a", encoding="utf-8", errors="replace") as log:
        log.write(f"--- the SYCL backend's first forward {time.strftime('%Y-%m-%d %H:%M:%S')}: {' '.join(cmd)}\n")
        log.flush()
        process = popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True)
    answer, why = None, None
    try:
        deadline = clock() + timeout
        while True:
            code, health = http(f"{base}/health", timeout=2.0, api_key=api_key)
            if code == 200 and isinstance(health, dict) and health.get("status") == "ok":
                break
            if process.poll() is not None:
                why = f"the server exited (code {process.returncode}) before it answered"
                break
            if clock() > deadline:
                why = f"the server did not answer in {timeout} s"
                break
            sleep(2.0)
        model = None
        if why is None:
            # the server answers for the model id it lists, and only that one
            code, models = http(f"{base}/v1/models", timeout=30.0, api_key=api_key)
            data = (models or {}).get("data") if isinstance(models, dict) else None
            if code == 200 and data and isinstance(data[0], dict) and data[0].get("id"):
                model = data[0]["id"]
            else:
                why = f"the server listed no model ({code}: {str(models)[:200]})"
        if why is None:
            body = {"model": model, "messages": [{"role": "user", "content": FORWARD_PROMPT}],
                    "max_tokens": FORWARD_TOKENS, "temperature": 0, "stream": False}
            code, answer = http(f"{base}/v1/chat/completions", body, timeout=float(timeout), api_key=api_key)
            if code != 200 or not isinstance(answer, dict):
                why = f"the chat completion answered {code}: {str(answer)[:200]}"
    finally:
        if stop is not None:
            stop(port)
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except (OSError, AttributeError):
                process.terminate()
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()
    try:
        with open(log_path, encoding="utf-8", errors="replace") as handle:
            handle.seek(start)
            text = handle.read()
    except OSError:
        text = ""
    if why:
        return [_row("gpu.sycl.forward", "fail", f"{why} (log: {log_path}): {_tail(text)}", log=log_path)]
    tokens = ((answer or {}).get("usage") or {}).get("completion_tokens") or 0
    if tokens < 1:
        return [_row("gpu.sycl.forward", "fail", f"the answer had no tokens (log: {log_path})", log=log_path)]
    opened = {int(n): name.strip() for n, name in OPENED_LINE.findall(text)}
    if gpus and gpus != "auto":
        missing = [d for d in devices if d.get("index") not in opened]
        if missing:
            return [_row("gpu.sycl.forward", "fail", f"{tokens} tokens came out, but the engine's log names no "
                                                     f"{card_words(missing[0])} (it ran without that card; log: "
                                                     f"{log_path})", log=log_path)]
        named = devices
    else:
        named = [dict(index=n, name=name) for n, name in sorted(opened.items())]
        if not named:
            return [_row("gpu.sycl.forward", "fail", f"{tokens} tokens came out, but the engine's log names no "
                                                     f"Intel card: it ran on the CPU (log: {log_path})", log=log_path)]
    text_out = ""
    choices = (answer or {}).get("choices") or []
    if choices and isinstance(choices[0], dict):
        text_out = ((choices[0].get("message") or {}).get("content") or "").strip()
    return [_row("gpu.sycl.forward", "pass",
                 f"{card_words(device)}: the engine's first forward, {tokens} tokens of a greedy answer "
                 f"(log: {log_path})", index=device.get("index"), tokens=tokens, answer=text_out[:200], log=log_path)
            for device in named]


def logged_runner(log_path, run=None):
    """_run_check (or `run`), each command and its output also appended to `log_path`"""
    def logged(cmd, env, timeout):
        code, text = (run or _run_check)(cmd, env, timeout)
        with open(log_path, "a", encoding="utf-8", errors="replace") as log:
            log.write(f"$ {' '.join(cmd)}\n{text}{'' if text.endswith(chr(10)) or not text else chr(10)}[exit {code}]\n")
        return code, text
    return logged


def level_zero_checks(launcher_dir, gpus="auto", *, env=None, expected=None, forward=None, say=None,
                      log_path=None, run=None):
    """The checks in order (the block above), each printed with `say` as it ends:
    "[SYCL] pass: card 1, <name>: ..." or "[SYCL] FAIL: ...". `forward` is the third check bound to
    its arguments (check_forward, appending to the same `log_path`), or None to leave it out (a
    "skip" row says why when it is a string). `log_path` starts afresh with every program's
    command and output. Stops at the first failure. Returns the rows."""
    rows = []
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w", encoding="utf-8", errors="replace") as log:
            log.write(f"--- the Level Zero checks {time.strftime('%Y-%m-%d %H:%M:%S')}: {launcher_dir}, --gpu {gpus}\n")
        run = run or logged_runner(log_path)
    run = run or _run_check

    def tell(new):
        for row in new:
            if say:
                word = {"pass": "pass", "fail": "FAIL", "skip": "skip"}[row["status"]]
                say(f"  [SYCL] {word}: {row['summary']}")
        rows.extend(new)
        return all(row["status"] != "fail" for row in new)

    listed, devices = check_listed(launcher_dir, gpus, env, expected, run)
    if not tell(listed):
        return rows
    if not tell(check_kernel(launcher_dir, devices, env, run)):
        return rows
    if callable(forward):
        tell(forward(devices))
    elif forward:
        tell([_row("gpu.sycl.forward", "skip", forward)])
    return rows


def checks_failed(rows):
    """The first failed row, or None"""
    return next((row for row in rows if row["status"] == "fail"), None)
