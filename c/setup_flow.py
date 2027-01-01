#!/usr/bin/env python3
"""The one-step setup: `coli setup`, `coli start`, `coli status`, `coli logs`.

    detect -> recommend -> build or fetch the engine -> download -> configure -> start

Each step is idempotent, so the answer to "it stopped half way" is always "run
it again": a finished build is not rebuilt, a finished file is not fetched
again, a partial file resumes, and once everything is there a rerun goes
straight to starting the server.

What the setup writes, all in one folder (setup_home(), overridable with
COLI_SETUP_HOME):

    setup.json          the run configuration: model, engine, backend, the
                        environment and the launcher arguments `coli start` uses
    install-state.json  the current phase and download progress (read by
                        `coli status` and the MCP server while a setup runs)
    logs/serve.log      the server's output when started in the background
    logs/install.log    the output of a background install (MCP)
    logs/install-sycl.log  the commands that installed what the SYCL backend needs, and
                        their output (setup_sycl.run_install)
    logs/check-sycl.log the engine's first forward on the Intel card (the Level Zero checks)
    runtime/            a prebuilt release, when there is no compiler

It installs nothing system-wide by itself. When a package is missing it prints the
exact command for this system and lets the user run it. The one exception is the
SYCL backend's (an Intel card): there the setup shows what it would install and
from where, and runs those commands only after the user says yes at the terminal,
or under `coli setup --install`; `--yes` alone never installs anything.
"""
import getpass
import platform
import http.client
import json
import os
import re
import shutil
import shlex
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.realpath(__file__))
#: This checkout's own launcher. HERE is where engines are looked for and built
#: (tests point it elsewhere); `coli stop` always comes from the real one.
COLI_SCRIPT = os.path.join(HERE, "coli")
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import setup_catalog  # noqa: E402
import setup_components  # noqa: E402
import setup_download  # noqa: E402
import setup_hw  # noqa: E402
import setup_sycl  # noqa: E402
from family_registry import family_by_id  # noqa: E402

GB = 1_000_000_000
CONFIG_VERSION = 1
DEFAULT_PORT = 8000
DEFAULT_HOST = "127.0.0.1"
RELEASES_API = "https://api.github.com/repos/JustVugg/colibri/releases"


def host_os():
    """The OS whose conventions decide what to build, fetch and call things:
    engine file names, the release asset, the package commands, the make
    invocation. One function, so a test can model Windows on Linux and the
    reverse; everything that calls an OS API checks sys.platform itself."""
    return sys.platform


def host_machine():
    return setup_hw.platform.machine().lower()


def exe_suffix():
    return ".exe" if host_os() == "win32" else ""


class SetupError(RuntimeError):
    """A stop with a reason the user can act on (printed without a traceback)."""


# ---------------------------------------------------------------- where things live


def setup_home():
    explicit = os.environ.get("COLI_SETUP_HOME")
    if explicit:
        return os.path.abspath(os.path.expanduser(explicit))
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser(r"~\AppData\Local")
        return os.path.join(base, "colibri")
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Application Support/colibri")
    base = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return os.path.join(base, "colibri")


def config_path():
    return os.path.join(setup_home(), "setup.json")


def state_path():
    return os.path.join(setup_home(), "install-state.json")


def log_path(name):
    return os.path.join(setup_home(), "logs", f"{name}.log")


def default_models_root():
    return os.path.join(os.path.expanduser("~"), "colibri-models")


def _write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
    os.replace(tmp, path)


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def load_config():
    cfg = _read_json(config_path())
    if cfg and cfg.get("version") == CONFIG_VERSION:
        return cfg
    return None


def save_config(cfg):
    cfg = dict(cfg, version=CONFIG_VERSION, updated=time.strftime("%Y-%m-%dT%H:%M:%S"))
    _write_json(config_path(), cfg)
    return cfg


def write_state(phase, **fields):
    data = {"phase": phase, "pid": os.getpid(), "updated": time.time(), **fields}
    try:
        _write_json(state_path(), data)
    except OSError:
        pass


def read_state():
    return _read_json(state_path())


# ---------------------------------------------------------------- toolchain and package hints


def find_msys2():
    candidates = [os.environ.get("MSYS2_ROOT"), r"C:\msys64",
                  os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "msys64"),
                  os.path.join(os.path.expanduser("~"), "scoop", "apps", "msys2", "current")]
    for root in candidates:
        if root and os.path.isfile(os.path.join(root, "usr", "bin", "bash.exe")):
            return root
    return None


def _nvcc():
    found = shutil.which("nvcc")
    if found:
        return found
    for root in (os.environ.get("CUDA_HOME"), "/usr/local/cuda"):
        if root and os.path.isfile(os.path.join(root, "bin", "nvcc")):
            return os.path.join(root, "bin", "nvcc")
    return None


#: What each CUDA release compiles for, for an nvcc that cannot answer
#: --list-gpu-arch: (first release, oldest compute_XX, newest compute_XX).
#: From 11.4 on, the bounds are the measured `nvcc --list-gpu-arch` of NVIDIA's
#: own nvcc (the redistributable archives for 11.4.152 to 12.9.86, the
#: nvidia-cuda-nvcc wheels for 13.0.88 and 13.4.92; tests/test_setup_flow.py
#: keeps the outputs); the earlier rows are from the toolkit release notes
#: (9.0 added Volta and dropped Fermi, 10.0 Turing, 11.0 Ampere and dropped
#: sm_30/sm_32, 11.1 sm_86). The table is also what says when a card was
#: dropped and which toolkit still builds for it.
CUDA_RELEASES = (
    ((9, 0), 30, 70),
    ((10, 0), 30, 75),
    ((11, 0), 35, 80),
    ((11, 1), 35, 86),
    ((11, 4), 35, 87),
    ((11, 8), 35, 90),
    ((12, 0), 50, 90),
    ((12, 8), 50, 120),
    ((12, 9), 50, 121),
    ((13, 0), 75, 121),
)
#: nvcc takes -arch=native from 11.6 on (measured: 11.5.119 answers "Value
#: 'native' is not defined for option 'gpu-architecture'", 11.6.55 takes it).
#: Below that the build names the card's architecture itself.
CUDA_NATIVE_SINCE = (11, 6)
CUDA_ARCHIVE_URL = "https://developer.nvidia.com/cuda-toolkit-archive"


def parse_nvcc_version(text):
    """(13, 0) from `nvcc --version` ("Cuda compilation tools, release 13.0,
    V13.0.88"); None when there is no release line."""
    match = re.search(r"\brelease (\d+)\.(\d+)", text or "")
    return (int(match.group(1)), int(match.group(2))) if match else None


def parse_nvcc_arch_list(text):
    """The compute_XX numbers of `nvcc --list-gpu-arch`, sorted ([75, 80, ...]).
    None when it lists none: an nvcc without the option prints an error."""
    found = {int(n) for n in re.findall(r"^\s*compute_(\d+)[a-z]?\s*$", text or "", re.M)}
    return sorted(found) or None


def cuda_toolkit(nvcc):
    """What this nvcc is and builds for: {"cuda_version": "13.0" or None,
    "cuda_archs": [75, 80, ...] or None (then the release table answers)}."""
    version = parse_nvcc_version(setup_hw._run([nvcc, "--version"], timeout=30))
    archs = parse_nvcc_arch_list(setup_hw._run([nvcc, "--list-gpu-arch"], timeout=30))
    return {"cuda_version": f"{version[0]}.{version[1]}" if version else None,
            "cuda_archs": archs}


def _version_tuple(text):
    match = re.match(r"^\s*(\d+)\.(\d+)", str(text or ""))
    return (int(match.group(1)), int(match.group(2))) if match else None


def _release_bounds(version):
    bounds = None
    for first, low, high in CUDA_RELEASES:
        if version >= first:
            bounds = (low, high)
    return bounds


def toolkit_builds(tc, sm):
    """Whether this machine's CUDA toolkit compiles for compute_<sm>: True or
    False, or None when nothing says (the card or the toolkit is unknown)."""
    if sm is None:
        return None
    if tc.get("cuda_archs"):
        return sm in tc["cuda_archs"]
    version = _version_tuple(tc.get("cuda_version"))
    bounds = _release_bounds(version) if version else None
    if bounds is None:
        return None
    return bounds[0] <= sm <= bounds[1]


def _release_name(version):
    return str(version[0]) if version[1] == 0 else f"{version[0]}.{version[1]}"


def cuda_release_advice(sm, version=None):
    """For a card the toolkit here cannot build for: (what happened, what to
    install). ("dropped in CUDA 13", "install a CUDA 12.x toolkit") for a card
    older than the toolkit, ("needs CUDA 12.8 or newer", "install CUDA 12.8 or
    newer") for one newer than it; from CUDA_RELEASES."""
    rows = [index for index, (_first, low, high) in enumerate(CUDA_RELEASES) if low <= sm <= high]
    if not rows:
        return None, f"install a CUDA toolkit whose `nvcc --list-gpu-arch` lists compute_{sm}"
    first = CUDA_RELEASES[rows[0]][0]
    if version is not None and version < first:
        return (f"needs CUDA {first[0]}.{first[1]} or newer",
                f"install CUDA {first[0]}.{first[1]} or newer")
    if rows[-1] + 1 < len(CUDA_RELEASES):
        dropped = CUDA_RELEASES[rows[-1] + 1][0]
        return (f"dropped in CUDA {_release_name(dropped)}",
                f"install a CUDA {CUDA_RELEASES[rows[-1]][0][0]}.x toolkit")
    return None, f"install a CUDA toolkit whose `nvcc --list-gpu-arch` lists compute_{sm}"


def _cc_finds_vulkan_h(cc):
    """Whether the compiler the build would use finds <vulkan/vulkan.h> on its own include
    path: a Nix shell's headers sit in the store, named by NIX_CFLAGS_COMPILE (the gcc
    wrapper reads it), others by CPATH or C_INCLUDE_PATH; the build sees them the same way
    (#2122). Only the preprocessor runs, on one line."""
    if not cc:
        return False
    try:
        r = subprocess.run([cc, "-E", "-x", "c", "-", "-o", os.devnull], input="#include <vulkan/vulkan.h>\n",
                           capture_output=True, text=True, timeout=30)
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _cc_lacks_static_openmp(cc):
    """True when `cc` is a gcc that has no libgomp.a to link -fopenmp -static with.

    MSYS2's gcc 16 no longer pulls its OpenMP runtime in (#1900): the archive lives in
    mingw-w64-ucrt-x86_64-libgomp, and without it the Windows link stops on a bare
    "cannot find -lgomp" (#2612). gcc answers -print-file-name with the bare name when it
    cannot find the file. Any other outcome (no gcc, a timeout, an odd answer) says
    nothing, so it counts as "not missing" and never blocks a build that might work."""
    try:
        r = subprocess.run([cc, "-print-file-name=libgomp.a"], capture_output=True,
                           text=True, timeout=30, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0 and r.stdout.strip() == "libgomp.a"


def gnu_make():
    """GNU make's path, or None. On the BSDs `make` is BSD make, which cannot read the
    Makefile here, and GNU make is `gmake` (the gmake package)."""
    if host_os().startswith(("freebsd", "openbsd", "netbsd", "dragonfly")):
        return shutil.which("gmake")
    return shutil.which("make")


def toolchain(here=None):
    """What can be built here, and with what."""
    here = here or HERE
    tc = {"source_checkout": os.path.isfile(os.path.join(here, "Makefile")),
          "make": gnu_make(),
          "cc": shutil.which("gcc") or shutil.which("cc") or shutil.which("clang"),
          "glslc": shutil.which("glslc"), "vulkan_headers": False, "nvcc": _nvcc(),
          "msys2": None, "npm": shutil.which("npm")}
    if sys.platform == "win32":
        tc["nvcc"] = None   # the Windows CUDA path is a separate MSVC build (docs/windows.md)
        path_vulkan = False
        if tc["cc"]:
            prefix = os.path.dirname(os.path.dirname(tc["cc"]))
            path_vulkan = bool(tc["glslc"]) and os.path.isfile(os.path.join(prefix, "include", "vulkan", "vulkan.h"))
        # MSYS2's UCRT64 when the PATH has no compiler, and also when the PATH's cannot
        # build the Vulkan backend (no headers or no glslc) and MSYS2 has a compiler of
        # its own: a gcc and make from elsewhere (scoop's) used to hide it (#1900)
        root = None if (tc["make"] and tc["cc"]) else find_msys2()
        if root is None and not path_vulkan:
            found = find_msys2()
            if found and os.path.isfile(os.path.join(found, "ucrt64", "bin", "gcc.exe")) \
                    and os.path.isfile(os.path.join(found, "usr", "bin", "make.exe")):
                root = found
        if root:
            ucrt = os.path.join(root, "ucrt64")
            tc["msys2"] = root
            tc["make"] = os.path.join(root, "usr", "bin", "make.exe") \
                if os.path.isfile(os.path.join(root, "usr", "bin", "make.exe")) else None
            tc["cc"] = os.path.join(ucrt, "bin", "gcc.exe") \
                if os.path.isfile(os.path.join(ucrt, "bin", "gcc.exe")) else None
            tc["glslc"] = os.path.join(ucrt, "bin", "glslc.exe") \
                if os.path.isfile(os.path.join(ucrt, "bin", "glslc.exe")) else None
            # the headers only: nothing links the loader (vk_load.h)
            tc["vulkan_headers"] = os.path.isfile(os.path.join(ucrt, "include", "vulkan", "vulkan.h"))
        elif tc["cc"]:
            prefix = os.path.dirname(os.path.dirname(tc["cc"]))
            tc["vulkan_headers"] = os.path.isfile(os.path.join(prefix, "include", "vulkan", "vulkan.h"))
    elif sys.platform == "darwin":
        tc["vulkan_headers"] = False   # macOS: the GPU path is Metal, not offered here
    else:
        tc["vulkan_headers"] = any(os.path.isfile(os.path.join(p, "vulkan", "vulkan.h"))
                                   for p in ("/usr/include", "/usr/local/include")) or _cc_finds_vulkan_h(tc["cc"])
    tc["can_build"] = bool(tc["source_checkout"] and tc["make"] and tc["cc"])
    # A Windows gcc without libgomp.a cannot link the engine, so say "needs the build
    # packages" and let package_hint print the libgomp one (#2612).
    if tc["can_build"] and sys.platform == "win32" and _cc_lacks_static_openmp(tc["cc"]):
        tc["can_build"] = False
        tc["libgomp_missing"] = True
    tc["can_build_vulkan"] = bool(tc["can_build"] and tc["glslc"] and tc["vulkan_headers"])
    tc["can_build_cuda"] = bool(tc["can_build"] and tc["nvcc"] and sys.platform.startswith("linux"))
    # A toolkit is not enough: CUDA 13 cannot build for a V100 (#1852).
    # choose_backend asks toolkit_builds() about each card.
    tc["cuda_version"], tc["cuda_archs"] = None, None
    if tc["nvcc"]:
        tc.update(cuda_toolkit(tc["nvcc"]))
    # The SYCL backend (SYCL=1, Linux only): the oneAPI compiler and the Level Zero runtime
    # (setup_sycl.toolchain_info). choose_backend asks setup_sycl.needs_for what is missing.
    tc["can_build_sycl"], tc["sycl_runtime"] = False, False
    if sys.platform.startswith("linux"):
        tc.update(setup_sycl.toolchain_info())
        tc["can_build_sycl"] = bool(tc["can_build"] and tc.get("icpx") and tc.get("cxx"))
        tc["sycl_runtime"] = bool(tc.get("ze_loader") and tc.get("ze_gpu") and tc.get("hwloc"))
    return tc


def distro_kind(os_info):
    os_info = {k.lower(): v for k, v in (os_info or {}).items()}
    ids = " ".join([os_info.get("id", ""), os_info.get("id_like", "")]).lower()
    for kind, needles in (("debian", ("debian", "ubuntu", "mint", "pop")),
                          ("fedora", ("fedora", "rhel", "centos", "rocky", "alma")),
                          ("arch", ("arch", "manjaro", "endeavouros")),
                          ("suse", ("suse", "opensuse"))):
        if any(n in ids.split() or n in ids for n in needles):
            return kind
    return "other"


#: Per system: the install verb and the packages for each need. One command
#: covers several needs ("build" and "vulkan" together), so the user runs one line.
PACKAGES = {
    "debian": ("sudo apt install", {"build": ["build-essential"],
                                    "vulkan": ["libvulkan-dev", "glslc", "mesa-vulkan-drivers"],
                                    "cuda": ["nvidia-cuda-toolkit"], "python": ["python3"]}),
    "fedora": ("sudo dnf install", {"build": ["gcc", "make", "libgomp"],
                                    "vulkan": ["vulkan-loader-devel", "glslc", "mesa-vulkan-drivers"],
                                    "python": ["python3"]}),
    "arch": ("sudo pacman -S --needed", {"build": ["base-devel"],
                                         "vulkan": ["vulkan-icd-loader", "vulkan-headers", "shaderc"],
                                         "cuda": ["cuda"], "python": ["python"]}),
    "suse": ("sudo zypper install", {"build": ["gcc", "make"], "vulkan": ["vulkan-devel", "shaderc"],
                                     "python": ["python3"]}),
    "msys2": ("pacman -S --needed", {"build": ["mingw-w64-ucrt-x86_64-gcc", "mingw-w64-ucrt-x86_64-libgomp", "make"],
                                     "vulkan": ["mingw-w64-ucrt-x86_64-vulkan-headers",
                                                "mingw-w64-ucrt-x86_64-shaderc"]}),
}
#: What is not one package: said in words, with where to get it.
TEXT_HINTS = {
    "cuda": "install the CUDA Toolkit from https://developer.nvidia.com/cuda-downloads",
    "cuda-win32": "the Windows CUDA build needs the CUDA Toolkit and MSVC: see docs/windows.md",
    "cuda-win32-release": ("unpack the release's windows-x86_64-cuda.zip next to the engines "
                           "(coli_cuda.dll and the CUDA builds of colibri, glm53, qwen36, qwen38, "
                           "kimi_k3, deepseek_v41, hy4_flash, ergo, mimo, inkling, olmoe, laya, gliner_decide and qwenimage; "
                           "nemochonk_cuda.dll and nemochonk)"),
    "build-other": "install gcc (with OpenMP) and make from your distribution",
    "vulkan-other": ("install the Vulkan loader development files, glslc (shaderc) and the "
                     "Mesa Vulkan drivers from your distribution"),
    "vulkan-driver": "plus your GPU's Vulkan driver if it is not installed yet",
    "build-darwin": "xcode-select --install && brew install libomp",
    "vulkan-darwin": "not offered on macOS (the Apple GPU path is Metal, see docs/metal.md)",
    "python": "install Python 3.10 or newer from https://www.python.org/downloads/",
}


def package_hint(kinds, os_info=None, platform_name=None):
    """One line the user can run to get `kinds` (build, vulkan, cuda, python)."""
    kinds = [kinds] if isinstance(kinds, str) else list(kinds)
    platform_name = platform_name or host_os()
    if platform_name == "darwin":
        return " ; ".join(TEXT_HINTS.get(f"{k}-darwin", TEXT_HINTS.get(k, k)) for k in kinds)
    if platform_name == "win32":
        verb, table = PACKAGES["msys2"]
        pkgs = [p for k in kinds for p in table.get(k, [])]
        words = [TEXT_HINTS["cuda-win32"] for k in kinds if k == "cuda"]
        if pkgs:
            words.insert(0, "install MSYS2 from https://www.msys2.org/ (if it is not there yet), "
                            f"then in its UCRT64 shell run: {verb} {' '.join(pkgs)}")
        return " ; ".join(words)
    kind = distro_kind(os_info if os_info is not None else setup_hw.os_release())
    if kind == "other":
        return " ; ".join(TEXT_HINTS.get(f"{k}-other", TEXT_HINTS.get(k, k)) for k in kinds)
    verb, table = PACKAGES[kind]
    pkgs = [p for k in kinds for p in table.get(k, [])]
    words = [f"{verb} {' '.join(pkgs)}"] if pkgs else []
    words += [TEXT_HINTS[k] for k in kinds if k not in table and k in TEXT_HINTS]
    if "vulkan" in kinds and kind in ("arch", "suse"):
        words.append(TEXT_HINTS["vulkan-driver"])
    return " ; ".join(words)


# ---------------------------------------------------------------- backend

#: The engines whose Vulkan path was measured faster than their CPU run on an
#: integrated GPU (a Radeon 780M, docs/vulkan.md "Measured on a Radeon 780M" and
#: "The chain on a Radeon 780M"): Qwen3.6 writes at 6.0 tok/s on the CPU and 9.9
#: with the GPU, Qwen3.8 Flash Next at 3.5 and 3.8. An integrated GPU has no memory
#: of its own: it reads the same RAM as the CPU, through the same bandwidth, and on
#: OLMoE that made it slower to write than the CPU alone (23 against 17 tok/s). So
#: on an integrated GPU the other engines stay on the CPU unless asked
#: (--backend vulkan). A discrete GPU, with its own VRAM, runs Vulkan for every one.
VULKAN_IGPU_MEASURED = frozenset({"qwen36", "qwen38"})
#: The engines with no Vulkan path yet: CUDA on an NVIDIA card, else the CPU. Without this the
#: setup would build them with VK=1 and announce a Vulkan GPU the engine never uses.
NO_VULKAN_ENGINES = frozenset({"nemochonk", "qwen3_asr"})


def _backend_label(decision):
    """the backend as the Engine line says it: a qwen38 CPU build on Apple Silicon is built with
    Metal (the make arguments add METAL=1), so it says METAL"""
    b = decision["backend"].upper()
    return "METAL" if b == "CPU" and str(decision.get("reason", "")).startswith("Apple GPU") else b

#: The engines with a CUDA path on Linux, and what their CUDA build needs, read
#: from the code (tests/test_setup_flow.py, CudaEngineTable, checks each entry
#: against the Makefiles and the sources):
#:
#:   backend_cuda.o (qwen36, qwen38, colibri, kimi_k3): nvcc -std=c++17, no
#:     compute floor in the code. The tensor-core kernels are guarded
#:     (__CUDA_ARCH__ >= 700 on the device, compute_major >= 7 where they are
#:     dispatched) and fall back below that; the engine ran on four sm_50 Tesla
#:     M10 (#1652, docs/qwen36-cuda-tier.md).
#:   backend_cuda_ink.o (inkling): plain bf16 GEMV kernels, no floor either.
#:   backend_cuda_dsv4.o (deepseek_v4, Makefile.deepseek-v4): nvcc -std=c++20,
#:     which nvcc takes from 12.0 on (measured: 11.8.89 answers "Value 'c++20'
#:     is not defined for option 'std'"); NO_TC=1 below 12.8, whose cuBLASLt
#:     block-scaling API the opt-in tensor-core path calls (docs/deepseek-v4.md,
#:     "Linux CUDA tier"); and dsv4_cuda_backend_arch_ok turns the tier on from
#:     compute 6.0, so an older card would sit idle while the CPU did the work.
#:
#:   backend_cuda.o (glm53, deepseek_v41, mimo): the routed-expert tier on a CUDA
#:     device (cu_tier.h). A build with Vulkan too runs on Vulkan unless
#:     COLI_VULKAN=0 (CUDA_WITH_VULKAN), whose dense chain puts the trunk on the card.
#:
#:   backend_cuda.o through the dense chain alone (olmoe, laya, gliner_decide:
#:     CHAIN_CUDA_OBJ): OLMoE's every layer and expert on the card as one frame
#:     (olmoe_cuda_chain.h), the decision engines' encoder forward (decide_cuda.h);
#:     docs/cuda.md measures them (OLMoE 316 tok/s of decode against 32.5 on the CPU,
#:     Laya 0.69 s a request against 11.4-13.0).
#:
#:   backend_cuda.o through the dense chain (qwen_image: qwenimage_cuchain.h): every block
#:     of a diffusion step on the card, the weights as the file holds them, the attention
#:     on the tensor cores (cc_attn_full); COLI_CUDA=1 turns it on.
CUDA_ENGINES = {
    "qwen36": {"object": "backend_cuda.o"},
    "qwen38": {"object": "backend_cuda.o"},
    "glm": {"object": "backend_cuda.o"},
    "kimi": {"object": "backend_cuda.o"},
    "glm53": {"object": "backend_cuda.o"},
    "deepseek_v41": {"object": "backend_cuda.o"},
    "hy4_flash": {"object": "backend_cuda.o"},
    "ergo": {"object": "backend_cuda.o"},
    "mimo": {"object": "backend_cuda.o"},
    "inkling": {"object": "backend_cuda_ink.o"},
    "olmoe": {"object": "backend_cuda.o"},
    "laya": {"object": "backend_cuda.o"},
    # its own kernels. Below sm_89 the tensor-core instructions a card lacks are shuffles
    # (nemochonk_mma.cuh, #3517), down to a V100's compute 7.0. Pascal compiles too (#3666) but the
    # engine stops at start-up there: 64 KB of shared memory a block, and the card has 48 (#3661).
    "nemochonk": {"object": "nemochonk_cuda.o", "min_compute": 70,
                  "min_toolkit": (12, 0), "toolkit_why": "it calls CUDA 12's cudaGraphInstantiate"},
    "gliner_decide": {"object": "backend_cuda.o"},
    "qwen_image": {"object": "backend_cuda.o"},
    "deepseek_v4": {"object": "backend_cuda_dsv4.o", "min_compute": 60,
                    "min_toolkit": (12, 0), "toolkit_why": "it is C++20", "no_tc_below": (12, 8)},
}

#: How a backend is named in a sentence: "the CUDA build", "using the CPU".
BACKEND_NAME = {"cuda": "CUDA", "vulkan": "Vulkan", "cpu": "CPU", "sycl": "SYCL"}
USING = {"cuda": "CUDA", "vulkan": "Vulkan", "cpu": "the CPU", "sycl": "the SYCL backend"}

#: The engines with a SYCL path (SYCL=1, an Intel card): the ones whose Makefile link rule takes
#: $(CUDA_OBJ), which under SYCL=1 is the sycl/ objects (c/sycl/README.md). Not olmoe, laya and
#: gliner_decide (their rule takes $(CHAIN_CUDA_OBJ), the filter of backend_cuda.o / cuda_chain.o /
#: backend_loader.o, which is empty under SYCL=1: they would get -lsycl and no backend), not inkling
#: and deepseek_v4 (their GPU backends are their own: backend_cuda_ink.o, backend_cuda_dsv4.o), and not
#: hy4_flash: its rule takes $(CUDA_OBJ), but it calls coli_cuda_hy4_attention, which nothing under
#: c/sycl defines (the link fails). tests.test_setup_flow pins this set against the Makefile.
SYCL_ENGINES = frozenset({"qwen36", "qwen38", "glm", "kimi", "glm53", "deepseek_v41", "ergo", "mimo",
                          "qwen_image"})
#: The engines the Makefile's link rule gives $(CUDA_OBJ) but the SYCL backend cannot serve (the test's list)
SYCL_UNDEFINED_SYMBOLS = frozenset({"hy4_flash"})
#: The engines the setup gives the SYCL backend by itself (--backend auto): the ones measured on
#: an Intel card. Qwen3.6 is qualified on a Data Center GPU Max and has its Arc Pro B60 defaults
#: (c/sycl/README.md, "Model qualification on PVC" and "B60 Qwen3.6 defaults"); the qwen36 engine
#: runs the other models of its family the same way. Every other engine of SYCL_ENGINES builds
#: and runs with --backend sycl.
SYCL_MEASURED = frozenset({"qwen36"})
#: The family names the build's SYCL_DEVICES takes (ocloc's), as a sentence says them
INTEL_FAMILY_WORDS = {"bmg": "Battlemage", "pvc": "Data Center GPU Max"}


def intel_name(card):
    """The card as a sentence names it: "Intel Arc Pro B60"."""
    name = card.get("name") or "GPU"
    return name if name.lower().startswith("intel") else f"Intel {name}"


def parse_gpus(value):
    """`coli setup --gpu`: "auto", or the cards' numbers ("1", "0,1") as coli-sycl-list and
    `coli run --gpu` number them. Returns the text, checked."""
    value = (value or "auto").strip()
    if value == "auto":
        return value
    parts = [part.strip() for part in value.split(",")]
    if not parts or not all(re.fullmatch(r"[0-9]+", part) for part in parts) or len(set(parts)) != len(parts):
        raise SetupError(f"--gpu {value}: auto, or the cards' numbers such as 1 or 0,1 "
                         "(the numbers `coli-sycl-list` and `coli run --gpu` use)")
    return ",".join(parts)


def sycl_cards(intel, gpus="auto"):
    """The Intel cards the SYCL backend runs on: those `gpus` names (parse_gpus; numbered as
    setup_hw numbers them, PCI order, which is coli-sycl-list's), else every card with a kernel
    driver bound, the integrated ones left out where there is a discrete one."""
    intel = list(intel or [])
    if gpus and gpus != "auto":
        wanted = [int(part) for part in gpus.split(",")]
        return [card for index in wanted for card in intel if card.get("index") == index]
    bound = [card for card in intel if card.get("driver")]
    discrete = [card for card in bound if not card.get("integrated")]
    return discrete or bound


def sycl_make_args(cards):
    """The make variables of a SYCL build for these cards: the families to compile the kernels
    for ahead of time (SYCL_DEVICES, ocloc's names), or SPIR-V alone (SYCL_TARGETS=spir64, which
    the driver compiles at first use) when no card is of a family the build knows."""
    families = sorted({card["family"] for card in cards if card.get("family")})
    return [f"SYCL_DEVICES={','.join(families)}"] if families else ["SYCL_TARGETS=spir64"]


def _sycl_reason(cards, tc):
    card = cards[0]
    family = INTEL_FAMILY_WORDS.get(card.get("family"))
    detail = ", ".join(p for p in (family, f"card {card.get('index')}") if p)
    more = f" and {len(cards) - 1} more" if len(cards) > 1 else ""
    compiler = f"the oneAPI {tc['icpx_version']} compiler" if tc.get("icpx_version") else "the oneAPI compiler"
    return f"{intel_name(card)} ({detail}){more} with {compiler} and Level Zero"


def sycl_problem(cards, family, tc, hw):
    """Why the SYCL backend cannot be built and run here for these cards, as
    {"why": ...} (nothing to install would change it), {"plan": ..., "needs": ..., "groups": ...}
    (setup_sycl.install_plan: what to install first), or None when it can now."""
    if not cards:
        return {"why": "no Intel card with a kernel driver bound (the xe driver, in Linux 6.12 and "
                       "newer for the Arc B-series; lspci -k shows which driver a card has)"}
    unbound = [card for card in cards if not card.get("driver")]
    if unbound:
        return {"why": f"no kernel driver is bound to the {intel_name(unbound[0])} "
                       f"({unbound[0].get('pci_address')}): the xe driver comes with Linux 6.12 and newer "
                       "(lspci -k shows the card's driver)"}
    if not tc.get("source_checkout"):
        return {"why": "the SYCL backend is built from a source checkout (git clone "
                       "https://github.com/JustVugg/colibri), and this one is a release's"}
    needs, groups = setup_sycl.needs_for(cards, tc)
    if not needs and not groups:
        return None
    os_info = hw.get("os") or {}
    try:
        user = getpass.getuser()
    except Exception:       # no name for this uid: the group step is left out
        user = None
    plan = setup_sycl.install_plan(needs, os_info, distro_kind(os_info), groups=groups, user=user,
                                   root=hasattr(os, "geteuid") and os.geteuid() == 0)
    return {"plan": plan, "needs": needs, "groups": groups}


def sycl_hint(plan):
    """A plan as the one line the setup prints when it was not installed"""
    parts = []
    if plan["steps"]:
        parts.append("run  " + " && ".join(step["show"] for step in plan["steps"]))
    parts += plan["manual"]
    if plan["relogin"]:
        parts.append("log in again (a new group counts from the next login)")
    return " ; ".join(parts + ["then rerun `coli setup`"])


def cuda_problem(cards, family, tc):
    """Why this engine's CUDA build cannot serve these NVIDIA cards, as
    {"why": ..., "fix": ...}, or None when it can.

    Unknown is not a no: a card whose compute capability nothing reported, or
    a toolkit that did not say what it builds, passes, and a build that then
    fails falls back to the next backend (resolve_with_fallback). `fix` is
    what to install; None when no toolkit would help (the card is older than
    the engine's CUDA code runs on). With -arch=native nvcc builds for every
    card it sees and stops at the first it cannot, so every card is checked."""
    engine = CUDA_ENGINES.get(family.id, {})
    version = _version_tuple(tc.get("cuda_version"))
    floor = engine.get("min_compute")
    for card in cards:
        sm = setup_hw.compute_cap_sm(card.get("compute_cap"))
        if floor and sm is not None and sm < floor:
            return {"why": (f"{family.display_name}'s CUDA tier runs on compute "
                            f"{floor // 10}.{floor % 10} and newer, and the {card['name']} "
                            f"is compute {card['compute_cap']}"),
                    "fix": None}
    toolkit = f"CUDA {tc['cuda_version']}" if tc.get("cuda_version") else "CUDA"
    for card in cards:
        sm = setup_hw.compute_cap_sm(card.get("compute_cap"))
        if toolkit_builds(tc, sm) is False:
            note, fix = cuda_release_advice(sm, version)
            detail = f"compute {card['compute_cap']}" + (f", {note}" if note else "")
            return {"why": f"the {toolkit} toolkit cannot build for the {card['name']} ({detail})",
                    "fix": fix}
    need = engine.get("min_toolkit")
    if need and version and version < need:
        # "or newer" would send a V100 to CUDA 13, which dropped it
        oldest = CUDA_RELEASES[-1][1]
        dropped = any((setup_hw.compute_cap_sm(card.get("compute_cap")) or oldest) < oldest for card in cards)
        return {"why": (f"{family.display_name}'s CUDA code needs CUDA {need[0]}.{need[1]} "
                        f"or newer ({engine['toolkit_why']}), and the toolkit here is CUDA {tc['cuda_version']}"),
                "fix": (f"install a CUDA {need[0]}.x toolkit" if dropped else
                        f"install CUDA {need[0]}.{need[1]} or newer")}
    return None


def cuda_make_args(family, tc, cards):
    """The make variables the CUDA build of this engine needs on this toolkit:
    the card's own architecture when nvcc is too old for -arch=native (and
    CUDA_ARCH is not set by hand), NO_TC=1 where the engine needs it."""
    args = []
    version = _version_tuple(tc.get("cuda_version"))
    if version and version < CUDA_NATIVE_SINCE and not os.environ.get("CUDA_ARCH") and cards:
        sm = setup_hw.compute_cap_sm(cards[0].get("compute_cap"))
        if sm:
            args.append(f"CUDA_ARCH=sm_{sm}")
    below = CUDA_ENGINES.get(family.id, {}).get("no_tc_below")
    if below and version and version < below:
        args.append("NO_TC=1")
    return args


def nvidia_name(card):
    """The card as a reason names it: nvidia-smi's names start with NVIDIA already."""
    name = card.get("name") or ""
    return name if name.upper().startswith("NVIDIA") else f"NVIDIA {name}"


def choose_backend(hw, family, tc, requested="auto", exclude=(), gpus="auto"):
    """Which build to run the model with, and why.

    CUDA first for an NVIDIA card when this engine has a CUDA path (CUDA_ENGINES)
    and the toolkit here builds for every card (cuda_problem); its VRAM expert
    tier is the measured fast path. Then the SYCL backend for an Intel card (Linux,
    setup_hw's gpu.intel, the cards `gpus` names) when the oneAPI compiler and the
    Level Zero runtime are here (sycl_problem): by itself for the engines measured
    on one (SYCL_MEASURED) on a card of a family the build knows (bmg, pvc), for
    every engine of SYCL_ENGINES with --backend sycl. When something is missing the
    decision carries "sycl_install", the plan cmd_setup offers to run
    (offer_sycl_install), and goes on down the chain; --backend sycl stops there
    instead, for the offer. Else Vulkan when a Vulkan GPU answered and
    the build has its headers and glslc, or a Vulkan engine needs no build (a
    release archive's, prebuilt_vulkan); else the CPU. On an integrated GPU,
    Vulkan only for the engines measured faster there (VULKAN_IGPU_MEASURED)
    unless Vulkan was asked for by name. Every GPU path the machine has but
    cannot build yet comes back in `missing` with what would enable it.

    A toolkit that cannot build for the card is not a build to try: auto says
    why and takes the next backend, and an explicit --backend cuda stops here
    with the same reason instead of failing inside make. `exclude` names the
    backends whose build already failed (resolve_with_fallback)."""
    gpu = hw.get("gpu") or {}
    vk, nvidia = gpu.get("vulkan"), gpu.get("nvidia") or []
    intel = gpu.get("intel") or []
    decision = {"backend": "cpu", "reason": "", "missing": [], "gpu": None}
    if requested == "cpu":
        decision["reason"] = "CPU only, as requested"
        return decision
    if requested == "vulkan" and family.id in NO_VULKAN_ENGINES:
        raise SetupError(f"--backend vulkan: {family.display_name} has no Vulkan path yet; "
                         "run with --backend auto (CUDA on an NVIDIA card, else the CPU)")
    cuda_engine = family.id in CUDA_ENGINES and host_os().startswith("linux")
    win_cuda = host_os() == "win32" and family.id in WINDOWS_CUDA_ENGINES
    blocked = None
    if nvidia and requested in ("auto", "cuda") and "cuda" not in exclude:
        here = win_cuda and prebuilt_runs(family, "cuda")
        if here or (win_cuda and release_cuda(family, tc)):
            card = nvidia[0]
            sm = setup_hw.compute_cap_sm(card.get("compute_cap"))
            if requested == "cuda" or (sm is not None and sm >= WINDOWS_CUDA_FLOOR):
                detail = f" (compute {card['compute_cap']})" if card.get("compute_cap") else ""
                where = f"{windows_cuda_dll(family.id)} beside the engine" if here else \
                    f"the release's CUDA backend ({RELEASE_CUDA_WIN32})"
                decision.update(backend="cuda", gpu=card["name"],
                                reason=f"{nvidia_name(card)}{detail} with {where}")
                return decision
            dll = "the coli_cuda.dll here" if here else "the release's coli_cuda.dll"
            blocked = {"why": f"{dll} runs on compute {WINDOWS_CUDA_FLOOR / 10:.1f} and "
                              f"newer, and the {card['name']} is "
                              + (f"compute {card['compute_cap']}" if sm is not None else "of unknown compute"),
                       "fix": ""}
        elif win_cuda and not release_cuda_lacks(family.id, current_version()):
            decision["missing"].append(("cuda", TEXT_HINTS["cuda-win32-release"]))
        elif cuda_engine and tc.get("can_build_cuda"):
            blocked = cuda_problem(nvidia, family, tc)
            if blocked is None:
                card = nvidia[0]
                detail = f" (compute {card['compute_cap']})" if card.get("compute_cap") else ""
                toolkit = f"CUDA {tc['cuda_version']}" if tc.get("cuda_version") else "CUDA"
                decision.update(backend="cuda", gpu=card["name"],
                                reason=f"{nvidia_name(card)}{detail} with the {toolkit} toolkit",
                                make_args=cuda_make_args(family, tc, nvidia))
                return decision
            if requested == "cuda":
                instead = choose_backend(hw, family, tc, "auto", exclude=tuple(exclude) + ("cuda",))
                raise SetupError(f"{blocked['why']}: "
                                 + (f"{blocked['fix']} for the CUDA path, or " if blocked["fix"] else "")
                                 + f"run with --backend auto to use {USING[instead['backend']]}")
            if blocked["fix"]:
                decision["missing"].append(("cuda", f"{blocked['fix']} ({CUDA_ARCHIVE_URL})"))
        elif cuda_engine:
            needs = ["cuda"] if tc.get("can_build") else ["build", "cuda"]
            decision["missing"].append(("cuda", _gpu_hint(needs, hw, tc)))
        elif requested == "cuda" and not cuda_engine:
            decision["missing"].append(("cuda", f"{family.display_name} has no CUDA path here; "
                                                "Vulkan or the CPU run it"))

    def because(using, otherwise):
        """The reason, led by why CUDA was passed over when it was."""
        if blocked is None:
            return otherwise
        text = f"{blocked['why']}: using {using}"
        if blocked["fix"]:
            text += f"; {blocked['fix']} for the CUDA path"
        return text

    sycl_note = None
    if requested == "sycl" and "sycl" not in exclude:
        if not host_os().startswith("linux"):
            raise SetupError("--backend sycl: the SYCL backend builds on Linux only; "
                             "run with --backend auto to see what this machine can use")
        if not intel:
            raise SetupError("--backend sycl: no Intel GPU on the PCI bus; "
                             "run with --backend auto to see what this machine can use")
        if family.id not in SYCL_ENGINES:
            raise SetupError(f"--backend sycl: {family.display_name} has no SYCL path; "
                             "run with --backend auto to use Vulkan or the CPU")
    if intel and requested in ("auto", "sycl") and "sycl" not in exclude and host_os().startswith("linux"):
        cards = sycl_cards(intel, gpus)
        if requested == "sycl" and not cards and gpus != "auto":
            raise SetupError(f"--backend sycl --gpu {gpus}: no such Intel card (setup_hw numbers them "
                             f"0 to {len(intel) - 1}, in PCI order)")
        known = [card for card in cards if card.get("family")]
        if requested == "auto" and not cards:
            sycl_note = sycl_problem(cards, family, tc, hw)["why"]
        elif requested == "auto" and family.id not in SYCL_ENGINES:
            sycl_note = f"{family.display_name} has no SYCL path"
        elif requested == "auto" and family.id not in SYCL_MEASURED:
            sycl_note = (f"{family.display_name} was not measured on the SYCL backend "
                         "(--backend sycl builds it anyway)")
        elif requested == "auto" and not known:
            sycl_note = (f"the {intel_name(cards[0]) if cards else 'Intel GPU'} is not of a family the SYCL "
                         "build compiles for ahead of time (--backend sycl builds it as SPIR-V)")
        else:
            problem = sycl_problem(cards, family, tc, hw)
            if problem is None:
                decision.update(backend="sycl", gpu=intel_name(cards[0]),
                                reason=because("the SYCL backend", _sycl_reason(cards, tc)),
                                make_args=sycl_make_args(cards), intel=cards)
                return decision
            if "plan" in problem:
                decision["sycl_install"] = dict(problem, cards=cards)
                if requested == "sycl":
                    decision["reason"] = "the SYCL backend, once what it needs is installed"
                    return decision
            elif requested == "sycl":
                raise SetupError(f"--backend sycl: {problem['why']}")
            else:
                sycl_note = problem["why"]
    if sycl_note:
        decision["notes"] = [f"Intel card: {sycl_note}"]

    if vk and family.id in NO_VULKAN_ENGINES:
        decision["reason"] = because("the CPU", f"{family.display_name} has no Vulkan path yet, "
                                                f"so the {vk['name']} is not used: the engine runs on the CPU")
        return decision
    if (vk and vk.get("type") == "integrated" and requested in ("auto", "cuda", "sycl")
            and family.id not in VULKAN_IGPU_MEASURED):
        igpu = (f"{vk['name']} is an integrated GPU, which shares the CPU's RAM, "
                f"and {family.display_name} was not measured faster on one: "
                "the engine runs on the CPU (--backend vulkan uses the GPU anyway)")
        decision["reason"] = igpu if blocked is None else f"{because('the CPU', '')}. {igpu}"
        return decision
    if vk and requested in ("auto", "vulkan", "cuda", "sycl") and "vulkan" not in exclude:
        if tc.get("can_build_vulkan") or prebuilt_vulkan(family, tc):
            kind = vk.get("type")
            decision.update(backend="vulkan", gpu=vk["name"],
                            reason=because("Vulkan", f"{vk['name']}, {kind} GPU"))
            return decision
        needs = ["vulkan"] if tc.get("can_build") else ["build", "vulkan"]
        decision["missing"].append(("vulkan", _gpu_hint(needs, hw, tc)))
    if requested == "vulkan" and not vk:
        # Asked for by name, as an explicit --backend cuda that cannot run stops: a CPU
        # run under a Vulkan setup would look like a GPU one (#2846).
        raise SetupError(f"--backend vulkan: no Vulkan device answered{_no_vulkan_detail(nvidia)}; "
                         "run with --backend auto to see what this machine can use")
    if not vk and not nvidia and host_os() == "darwin" and platform.machine() == "arm64" and family.id == "qwen38":
        decision["reason"] = "Apple GPU, unified memory; COLI_METAL=0 keeps the CPU"
    elif not vk and not nvidia and not intel:
        decision["reason"] = "no GPU found: the engine runs on the CPU"
    elif intel and not vk and not nvidia and not decision["missing"] and not decision.get("sycl_install"):
        decision["reason"] = (f"{intel_name(intel[0])} found, but "
                              + ("its SYCL build failed" if "sycl" in exclude else (sycl_note or "the SYCL backend cannot run it here"))
                              + ": the engine runs on the CPU")
    elif nvidia and blocked is None and not decision["missing"]:
        # An NVIDIA card with no path to it and nothing to install that would open one:
        # say which card and why, and the setup asks before the download (#2846).
        card = nvidia[0]
        decision["gpu_unused"] = card["name"]
        decision["reason"] = (f"{nvidia_name(card)} found, but {_no_cuda_why(family, exclude)} and "
                              f"{_no_vulkan_why(vk, nvidia, exclude)}: the engine runs on the CPU")
    else:
        decision["reason"] = because("the CPU",
                                     "the GPU build is not possible yet: the engine runs on the CPU")
    return decision


def _no_cuda_why(family, exclude=()):
    """Why an NVIDIA card gets no CUDA path for this engine here (choose_backend)."""
    if "cuda" in exclude:
        return "its CUDA build failed"
    if host_os() == "win32":
        if family.id not in WINDOWS_CUDA_ENGINES:
            return f"{family.display_name} has no CUDA build for Windows"
        if release_cuda_lacks(family.id, current_version()):
            return (f"the {RELEASE_CUDA_WIN32} of release {current_version()} has no "
                    f"{family.engine_artifact}.exe")
    elif family.id not in CUDA_ENGINES:
        return f"{family.display_name} has no CUDA path"
    return "no CUDA build of it can run here"


def _no_vulkan_detail(nvidia):
    """A data-center card on Windows in TCC or MCDM mode: Windows offers no Vulkan
    device in those modes (setup_hw.fill_driver_models)."""
    mode = next((c.get("driver_model") for c in nvidia or [] if c.get("driver_model")), None)
    if host_os() == "win32" and mode in ("TCC", "MCDM"):
        return f" (the NVIDIA card runs in {mode} mode, where Windows offers no Vulkan device)"
    return ""


def _no_vulkan_why(vk, nvidia, exclude=()):
    if vk is None:
        return "no Vulkan device answered" + _no_vulkan_detail(nvidia)
    if "vulkan" in exclude:
        return "the Vulkan build failed"
    return "Vulkan cannot run it here"


def _gpu_hint(needs, hw, tc):
    hint = package_hint(needs, hw.get("os"))
    if not tc.get("source_checkout"):
        # A release archive has the engines but no Makefile to rebuild them.
        hint += (" ; then run the setup from a source checkout "
                 "(git clone https://github.com/JustVugg/colibri)")
    return hint


def binary_links(path, needles):
    """Does the binary name one of these libraries? Cheap and portable: the
    dynamic section (ELF), import table (PE) or load commands (Mach-O) all carry
    the library name as plain bytes."""
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError:
        return False
    lowered = data.lower()
    return any(needle.lower() in lowered for needle in needles)


def binary_backends(path):
    """The GPU backends the binary was built with: none for a CPU build; a Windows
    release engine can have both (CUDA through coli_cuda.dll, or nemochonk_cuda.dll for nemochonk, Vulkan)."""
    found = set()
    # libcuda.so.1: the CUDA runtime linked in (CUDA_STATIC=1, a release's engine package) opens the driver by name
    # coli_hip.dll: a Windows engine built with HIP_DLL=1, the CUDA path compiled for a Radeon (backend_loader.c)
    if binary_links(path, (b"libcudart", b"coli_cuda.dll", b"nemochonk_cuda.dll", b"libamdhip64", b"libcuda.so.1",
                           b"coli_hip.dll")):
        found.add("cuda")
    if binary_links(path, (b"libsycl.so",)):
        found.add("sycl")       # SYCL=1: the Intel GPU build (it links the oneAPI runtime)
    if binary_links(path, (b"libvulkan.so", b"vulkan-1.dll", b"libvulkan.1.dylib")):
        found.add("vulkan")
    return found


def binary_backend(path):
    """The kind of build the binary is, which a rebuild keeps: CUDA, then SYCL, then Vulkan."""
    found = binary_backends(path)
    return next((b for b in ("cuda", "sycl", "vulkan") if b in found), "cpu")


def prebuilt_runs(family, backend, directory=None):
    """Does the engine in `directory` (default: next to this file) run `backend` as it
    is, with nothing to build: a release archive's engines (Vulkan builds since 2.0),
    or one built here before. A Vulkan engine needs its shaders beside it."""
    path = engine_path(directory or HERE, family)
    if not os.path.isfile(path) or backend not in binary_backends(path):
        return False
    if backend == "vulkan":
        return os.path.isfile(os.path.join(os.path.dirname(path), "shaders", "qmatmul.spv"))
    if backend == "cuda" and host_os() == "win32":   # the engine loads its backend at run time
        return os.path.isfile(os.path.join(os.path.dirname(path), windows_gpu_dll(path, family.id)))
    return True


#: The release archives whose engines are built with Vulkan (release.yml, VK=1).
RELEASE_VULKAN = ("linux-x86_64.tar.gz", "windows-x86_64.zip")
#: The engines the release's windows-x86_64-cuda.zip (RELEASE_CUDA_WIN32) carries, built against
#: coli_cuda.dll (release.yml, the cuda-windows job): every engine of CUDA_ENGINES but
#: deepseek_v4, whose DLLs are their own (inkling's bf16 matrices come through the DLL's
#: ink_ops table); nemochonk's kernels are a DLL of their own too, nemochonk_cuda.dll
#: (windows_cuda_dll), in the same package. And the oldest card the DLLs run on:
#: CUDA_ARCH=portable is SASS for sm_75 and newer plus compute_120 PTX.
WINDOWS_CUDA_ENGINES = ("glm", "glm53", "qwen36", "qwen38", "kimi", "deepseek_v41", "hy4_flash", "ergo", "mimo", "inkling",
                        "olmoe", "laya", "gliner_decide", "qwen_image", "nemochonk")
WINDOWS_CUDA_FLOOR = 75
RELEASE_CUDA_WIN32 = "windows-x86_64-cuda.zip"
#: The engines the package got later, each with the last release whose package lacks it:
#: v2.1.0's has no glm53.exe (#2541), no qwen38.exe (#2846) and none of deepseek_v41.exe,
#: mimo.exe, inkling.exe, olmoe.exe, laya.exe and gliner_decide.exe, v2.2.0's no
#: qwenimage.exe, v2.4.0's no ergo.exe, hy4_flash.exe and nemochonk.exe. With such a release the engine
#: stays on Vulkan (nemochonk, which has no Vulkan path, on the CPU).
WINDOWS_CUDA_LATER = {"glm53": "2.1.0", "qwen38": "2.1.0", "deepseek_v41": "2.1.0", "mimo": "2.1.0",
                      "inkling": "2.1.0", "olmoe": "2.1.0", "laya": "2.1.0", "gliner_decide": "2.1.0",
                      "qwen_image": "2.2.0", "ergo": "2.4.0", "hy4_flash": "2.4.0",
                      "nemochonk": "2.4.0"}


def windows_cuda_dll(family_id):
    """The library a Windows CUDA engine loads beside it at run time: coli_cuda.dll (backend_loader.c), but
    nemochonk's own kernels from nemochonk_cuda.dll (nemochonk.c's nc_gpu_load)."""
    return "nemochonk_cuda.dll" if family_id == "nemochonk" else "coli_cuda.dll"


def windows_gpu_dll(engine, family_id):
    """The library this Windows engine loads at run time, by the name compiled into it (doctor.windows_backend_dll):
    coli_hip.dll for a HIP_DLL=1 build, else windows_cuda_dll's."""
    try:
        with open(engine, "rb") as handle:
            image = handle.read()
    except OSError:
        image = b""
    return "coli_hip.dll" if b"coli_hip.dll" in image else windows_cuda_dll(family_id)


def prebuilt_vulkan(family, tc):
    """A Vulkan engine with nothing to build: the one here when there is one (a
    release archive's, or built before), else, where nothing here can build one, the
    release's that resolve_engine downloads for this system."""
    if os.path.isfile(engine_path(HERE, family)):
        return prebuilt_runs(family, "vulkan")
    return not tc.get("can_build") and release_asset_suffix() in RELEASE_VULKAN


def release_cuda(family, tc):
    """Whether resolve_engine takes this engine from the Windows release, where the
    CUDA backend comes with it (fetch_release_cuda): no engine here, nothing here
    builds one, and the package of this version has its CUDA build (release_cuda_lacks).
    Before, the setup fetched only the main archive, whose engines run
    Vulkan, and an NVIDIA card ran Vulkan with no word that CUDA was one zip away (#2091)."""
    return (host_os() == "win32" and family.id in WINDOWS_CUDA_ENGINES
            and not os.path.isfile(engine_path(HERE, family)) and not tc.get("can_build")
            and release_asset_suffix() == "windows-x86_64.zip"
            and not release_cuda_lacks(family.id, current_version()))


def release_cuda_lacks(family_id, tag):
    """Whether release `tag`'s windows-x86_64-cuda.zip came before this engine's CUDA
    build joined it (WINDOWS_CUDA_LATER)."""
    last = WINDOWS_CUDA_LATER.get(family_id)
    return last is not None and setup_catalog.version_tuple(tag) <= setup_catalog.version_tuple(last)


def engine_path(directory, family):
    return os.path.join(directory, family.engine_artifact + exe_suffix())


# ---------------------------------------------------------------- building


#: CUDA engines built with Vulkan too, which run on it in a build with both where their CUDA
#: path lacks the work: a GGUF (qwen36.c, qwen38.c, colibri.c: the CUDA backend takes no ggml
#: block types; deepseek_v4: its CUDA tier mirrors native FP4 experts only), Kimi K3 (its
#: CUDA experts upload every routed expert at every call) and Inkling (its CUDA backend
#: leaves the routed experts on the CPU)
CUDA_WITH_VULKAN = ("qwen36", "qwen38", "glm", "kimi", "inkling", "deepseek_v4", "glm53", "deepseek_v41", "mimo")
#: Built beside a SYCL engine: coli-sycl-list, the cards as the SYCL runtime sees them (no device
#: opened), which the planner and the setup's Level Zero checks read, and test_sycl_hello, the
#: checks' kernel on each card (setup_sycl.level_zero_checks)
SYCL_EXTRA_TARGETS = ("coli-sycl-list", "sycl/tests/test_sycl_hello")


def make_command(family, backend, tc, make_args=()):
    """The make invocation for this engine and backend (argv, cwd, env).
    `make_args` are the extra variables the decision asked for
    (cuda_make_args): they come last, and a CUDA_ARCH among them replaces
    the default one."""
    target = family.build_target
    args = [target, f"ARCH={os.environ.get('ARCH') or 'native'}"]
    if backend == "vulkan":
        args.append("VK=1")
    elif backend == "sycl":
        # The Intel card's build: icpx compiles the SYCL units, gcc the engine, in oneAPI's
        # environment (setup_sycl.build_environment: setvars.sh read for make, nothing for the
        # user to source), with what the setup's Level Zero checks run (SYCL_EXTRA_TARGETS). The
        # SYCL_DEVICES or SYCL_TARGETS of sycl_make_args come in make_args.
        args += ["SYCL=1"] + list(SYCL_EXTRA_TARGETS)
        args += list(make_args)
        return [tc.get("make") or "make", "-C", HERE] + args, HERE, setup_sycl.build_environment(tc)
    elif backend == "cuda":
        args.append("CUDA=1")
        # Vulkan too where it builds, for the engines that run on it when their CUDA path
        # lacks the work (CUDA_WITH_VULKAN; the Windows CUDA package has both already): a
        # GGUF, Kimi K3's or Inkling's routed experts stay on the NVIDIA card
        if family.id in CUDA_WITH_VULKAN and tc.get("can_build_vulkan") and host_os() != "win32":
            args.append("VK=1")
        if not any(arg.startswith("CUDA_ARCH=") for arg in make_args):
            args.append(f"CUDA_ARCH={os.environ.get('CUDA_ARCH') or 'native'}")
    # qwen38 on Apple Silicon: built with its Metal layer (the prompt's matrix products and routed
    # experts on the GPU, docs/qwen38.md; COLI_METAL=0 at run time keeps the CPU), so that a
    # refresh keeps it instead of rebuilding a CPU engine over it
    if family.id == "qwen38" and host_os() == "darwin" and platform.machine() == "arm64" and backend == "cpu":
        args.append("METAL=1")
    args += list(make_args)
    if host_os() == "win32" and tc.get("msys2"):
        bash = os.path.join(tc["msys2"], "usr", "bin", "bash.exe")
        script = 'cd "$(cygpath -u "$1")" && shift && exec make "$@"'
        env = dict(os.environ, MSYSTEM="UCRT64", CHERE_INVOKING="1", MSYS2_PATH_TYPE="inherit")
        return [bash, "-lc", script, "colibri-build", HERE] + args, HERE, env
    return [tc.get("make") or "make", "-C", HERE] + args, HERE, dict(os.environ)


class BuildError(SetupError):
    """A build that failed: which backend, and where its log is."""

    def __init__(self, message, backend, log):
        super().__init__(message)
        self.backend = backend
        self.log = log


def build_log_name(backend):
    """One log per backend (logs/build-cuda.log, ...): when a failed CUDA build
    falls back to Vulkan, the CUDA log is still there to read."""
    return f"build-{backend}"


def build_engine(family, backend, tc, out=print, make_args=(), update=False):
    """make the engine; `update` for one already here (refresh_engine), where make
    redoes only what changed since it was built."""
    cmd, cwd, env = make_command(family, backend, tc, make_args)
    shown = [a for a in cmd if a == family.build_target or re.match(r"^[A-Z_]+=", a)
             or (backend == "sycl" and a in SYCL_EXTRA_TARGETS)]
    log_file = log_path(build_log_name(backend))
    if update:
        out(f"  updating: make {' '.join(shown)}  (only what changed since the last build; "
            f"log: {log_file})")
    else:
        out(f"  building: make {' '.join(shown)}  (a few minutes; log: {log_file})")
    write_state("build", engine=family.engine_artifact, backend=backend)
    with open(_ensure_log(build_log_name(backend)), "w", encoding="utf-8", errors="replace") as log:
        process = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
        tail = []
        for line in process.stdout:
            log.write(line)
            tail = (tail + [line.rstrip()])[-25:]
        process.wait()
    path = engine_path(HERE, family)
    if process.returncode != 0 or not os.path.exists(path):
        detail = "\n".join("    " + line for line in tail[-12:])
        raise BuildError(f"the {family.build_target} {BACKEND_NAME[backend]} build "
                         f"failed (full log: {log_file}):\n{detail}", backend, log_file)
    return path


def _ensure_log(name):
    path = log_path(name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


# ---------------------------------------------------------------- prebuilt releases


def release_asset_suffix(os_name=None, machine=None):
    os_name = os_name or host_os()
    machine = (machine or host_machine()).lower()
    if os_name.startswith("linux") and machine in ("x86_64", "amd64"):
        return "linux-x86_64.tar.gz"
    if os_name.startswith("linux") and machine in ("aarch64", "arm64"):
        return "linux-aarch64.tar.gz"
    if os_name == "darwin" and machine in ("arm64", "aarch64"):
        return "macos-arm64.tar.gz"
    if os_name == "win32" and machine in ("amd64", "x86_64"):
        return "windows-x86_64.zip"
    return None


def _api_get(url, timeout=30):
    request = urllib.request.Request(url, headers={"User-Agent": "colibri-setup",
                                                   "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def find_release(version, api=None, getter=None):
    """The release matching this checkout's version, else the latest one."""
    api = (api or os.environ.get("COLI_RELEASES_API") or RELEASES_API).rstrip("/")
    getter = getter or _api_get
    for url in (f"{api}/tags/v{version}", f"{api}/latest"):
        try:
            data = getter(url)
        except (urllib.error.URLError, OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("tag_name"):
            return {"tag": data["tag_name"],
                    "assets": {a["name"]: a["browser_download_url"] for a in data.get("assets", [])
                               if isinstance(a, dict) and a.get("name")}}
    return None


def parse_sha256sums(text):
    sums = {}
    for line in (text or "").splitlines():
        match = re.match(r"^([0-9a-fA-F]{64})\s+\*?(\S+)$", line.strip())
        if match:
            sums[match.group(2)] = match.group(1).lower()
    return sums


def _safe_members(names):
    for name in names:
        parts = name.replace("\\", "/").split("/")
        if name.startswith(("/", "\\")) or ".." in parts or re.match(r"^[A-Za-z]:", name):
            raise SetupError(f"refusing an archive member outside the folder: {name!r}")


def extract_archive(archive, dest):
    """Unpack a release archive (.zip or .tar.gz), refusing any member that
    would land outside `dest`."""
    os.makedirs(dest, exist_ok=True)
    if archive.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            names = zf.namelist()
            _safe_members(names)
            for name in names:
                zf.extract(name, dest)
    else:
        with tarfile.open(archive, "r:gz") as tf:
            members = [m for m in tf.getmembers() if m.isfile() or m.isdir()]
            _safe_members([m.name for m in members])
            extra = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
            for member in members:
                tf.extract(member, dest, **extra)
    for name in os.listdir(dest):
        path = os.path.join(dest, name)
        if os.path.isfile(path) and os.name == "posix" and "." not in name:
            os.chmod(path, 0o755)


def _download_asset(release, name, folder):
    """Download one asset of `release` (find_release) into `folder`, checked against
    the release's SHA256SUMS.txt when it has one. Returns the file's path."""
    url = release["assets"].get(name)
    if not url:
        raise SetupError(f"release {release['tag']} has no {name}")
    sums = {}
    if release["assets"].get("SHA256SUMS.txt"):
        try:
            request = urllib.request.Request(release["assets"]["SHA256SUMS.txt"],
                                             headers={"User-Agent": "colibri-setup"})
            with urllib.request.urlopen(request, timeout=30) as response:
                sums = parse_sha256sums(response.read().decode("utf-8", "replace"))
        except (urllib.error.URLError, OSError, http.client.HTTPException) as error:
            if isinstance(error, urllib.error.HTTPError):
                error.close()
            raise SetupError(f"cannot read SHA256SUMS.txt for {name}: {error}") from error
        if name not in sums:
            raise SetupError(f"release {release['tag']}: SHA256SUMS.txt has no valid SHA256 for {name}")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    # The asset size is not in the listing we keep; HEAD-less: let the server tell.
    request = urllib.request.Request(url, headers={"User-Agent": "colibri-setup"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
    except (urllib.error.URLError, OSError) as error:
        raise SetupError(f"cannot download {name}: {error}")
    if sums.get(name):
        import hashlib
        if hashlib.sha256(data).hexdigest() != sums[name]:
            raise SetupError(f"{name}: checksum does not match SHA256SUMS.txt")
    with open(path, "wb") as handle:
        handle.write(data)
    return path


def fetch_release_archive(version, out=print, getter=None):
    """Download (once) and unpack the release for this OS into runtime/.
    Returns (directory, tag)."""
    suffix = release_asset_suffix()
    if suffix is None:
        raise SetupError("no prebuilt release exists for this system; build from source")
    release = find_release(version, getter=getter)
    if release is None:
        raise SetupError("cannot reach the GitHub releases to fetch a prebuilt engine")
    tag = release["tag"]
    name = f"colibri-{tag}-{suffix}"
    if not release["assets"].get(name):
        raise SetupError(f"release {tag} has no {name}")
    runtime = os.path.join(setup_home(), "runtime")
    dest = os.path.join(runtime, f"colibri-{tag}")
    if os.path.isfile(os.path.join(dest, "coli")):
        return dest, tag
    out(f"  downloading the prebuilt engine {tag} ({name})")
    archive = _download_asset(release, name, runtime)
    staging = dest + ".partial"
    shutil.rmtree(staging, ignore_errors=True)
    extract_archive(archive, staging)
    shutil.rmtree(dest, ignore_errors=True)
    os.replace(staging, dest)
    return dest, tag


def fetch_release_cuda(directory, tag, out=print, getter=None):
    """Unpack the CUDA backend of release `tag` for Windows (RELEASE_CUDA_WIN32) over
    `directory`, the folder its main archive went into (fetch_release_archive), once.
    The engines it carries are the same builds with CUDA added, so they replace the
    ones there; coli_cuda.dll goes in last, so with it there the rest is too. False
    when the release has none (one from before the backend was built)."""
    if os.path.isfile(os.path.join(directory, "coli_cuda.dll")):
        return True
    release = find_release(tag[1:] if tag.startswith("v") else tag, getter=getter)
    if release is None or release["tag"] != tag:
        raise SetupError(f"cannot reach release {tag} to fetch its CUDA backend")
    name = f"colibri-{tag}-{RELEASE_CUDA_WIN32}"
    if not release["assets"].get(name):
        return False
    out(f"  downloading the CUDA backend of {tag} ({name})")
    archive = _download_asset(release, name, os.path.dirname(directory))
    staging = directory + ".cuda"
    shutil.rmtree(staging, ignore_errors=True)
    extract_archive(archive, staging)
    for entry in sorted(os.listdir(staging), key=lambda entry: entry == "coli_cuda.dll"):
        os.replace(os.path.join(staging, entry), os.path.join(directory, entry))
    shutil.rmtree(staging, ignore_errors=True)
    return True


# ---------------------------------------------------------------- the engine


def current_version():
    try:
        from version import __version__
        return __version__
    except ImportError:
        return "0"


def resolve_engine(family, entry, decision, tc, out=print, allow_prebuilt=True):
    """Make sure an engine for this family exists. Returns
    {"launcher_dir", "engine", "backend", "source"}; may lower the backend to
    "cpu" when only a prebuilt engine without it is possible."""
    local = engine_path(HERE, family)
    if os.path.exists(local):
        have = binary_backend(local)
        if decision["backend"] == "cpu" or decision["backend"] in binary_backends(local):
            make_args = decision.get("make_args", ()) if have == decision["backend"] else ()
            source = refresh_engine(family, have, tc, local, out=out, make_args=make_args)
            return {"launcher_dir": HERE, "engine": local, "backend": decision["backend"],
                    "source": source}
        if not tc.get("can_build"):
            out(f"  the {family.engine_artifact} engine here is a {have} build; "
                f"keeping it, since nothing here can rebuild it")
            return {"launcher_dir": HERE, "engine": local, "backend": have if have != "cuda" else "cpu",
                    "source": "present"}
    if tc.get("can_build"):
        path = build_engine(family, decision["backend"], tc, out=out,
                            make_args=decision.get("make_args", ()))
        return {"launcher_dir": HERE, "engine": path, "backend": decision["backend"], "source": "built"}
    if not allow_prebuilt:
        raise SetupError(f"no compiler here to build {family.engine_artifact}: "
                         f"{package_hint(['build'])}")
    version = current_version()
    if release_asset_suffix() is None:
        raise SetupError(f"no compiler here, and no prebuilt engine is published for "
                         f"{host_os()}/{host_machine()}: {package_hint(['build'])}")
    # The prebuilt engines assume x86-64-v3: on an older processor they stop at their
    # first AVX2 instruction (#1979). A compiler builds one for this processor instead.
    # COLI_CPU_CHECK=0 trusts the archive anyway, as it does in the engines.
    missing = setup_hw.missing_for_prebuilt(setup_hw.detect_cpu())
    if missing and os.environ.get("COLI_CPU_CHECK") != "0":
        raise SetupError(f"this processor has no {', '.join(f.upper() for f in missing)}, which "
                         "the prebuilt engines need; with a compiler setup builds the engine for "
                         f"this processor: {package_hint(['build'])}")
    out("  no compiler found: using the prebuilt engine from the GitHub release")
    runtime, tag = fetch_release_archive(version, out=out)
    if entry is not None and setup_catalog.version_tuple(tag) < setup_catalog.version_tuple(entry.prebuilt_since):
        raise SetupError(f"the published release {tag} predates {entry.name}; build from source "
                         f"instead ({package_hint(['build'])}), or pick another model")
    engine = engine_path(runtime, family)
    if not os.path.exists(engine):
        raise SetupError(f"release {tag} has no {family.engine_artifact} engine for this system")
    backend = decision["backend"]
    if backend == "cuda" and host_os() == "win32":
        try:
            # a package without this engine (v2.1.0's has no glm53.exe): the release's
            # Vulkan engine, as when there is no package, and nothing downloaded for it
            if release_cuda_lacks(family.id, tag):
                raise SetupError(f"the {RELEASE_CUDA_WIN32} of release {tag} has no CUDA build "
                                 f"of {family.engine_artifact}")
            if not fetch_release_cuda(runtime, tag, out=out):
                raise SetupError(f"release {tag} has no {RELEASE_CUDA_WIN32}")
        except SetupError as error:
            out(f"  {error}: using Vulkan")
            backend = "vulkan"
    if backend != "cpu" and not prebuilt_runs(family, backend, runtime):
        out(f"  the prebuilt engine has no {backend} build; it needs a source checkout and a "
            f"compiler: {package_hint(['build', backend])}")
        backend = "cpu"
    return {"launcher_dir": runtime, "engine": engine, "backend": backend, "source": f"release {tag}"}


# Starting expert histories, one per catalog model that has one (profiles/<id>.coli_usage).
PROFILES_DIR = os.path.join(HERE, "profiles")


def seed_expert_profile(entry, model_dir, out=print):
    """Give a model with no expert history yet the one that ships for it.

    Every engine with an expert tier or pins reads <model>/.coli_usage at start
    (route_trace.h): the experts it routed to before, which the GPU's expert
    tier (and PIN=auto's RAM pins) fill first. A fresh install has none, so its
    first runs start cold. profiles/<id>.coli_usage is that history from a
    calibration session (chat in several languages, code, reasoning, JSON),
    copied in when the model has none. It is only a starting point: the engine
    adds every run's routing to it and saves it back, so a user's own history
    takes over as they use the model. An existing history is never replaced.
    Returns True when one was copied."""
    if entry is None or not model_dir:
        return False
    src = os.path.join(PROFILES_DIR, f"{entry.id}.coli_usage")
    dst = os.path.join(model_dir, ".coli_usage")
    if not os.path.isfile(src) or os.path.exists(dst) or not os.path.isdir(model_dir):
        return False
    try:
        shutil.copyfile(src, dst)
    except OSError:
        return False
    out(f"  expert profile: a starting history for {entry.name} (the experts its GPU tier "
        "loads first); your own use extends it")
    return True
# What the toolchain needs to build each kind of engine (toolchain()).
CAN_BUILD = {"cpu": "can_build", "vulkan": "can_build_vulkan", "cuda": "can_build_cuda",
             "sycl": "can_build_sycl"}


def refresh_engine(family, backend, tc, path, out=print, make_args=()):
    """An engine already here, brought up to date with the sources before it is
    used: make redoes what changed since it was built, and nothing when nothing
    did (about 0.02 s). Without this a checkout updated with `git pull` kept its
    old engine, since one with the right backend was found and used as it was,
    and the new code never ran (#1852). It is rebuilt as the kind it is (`backend`,
    from binary_backend), so a Vulkan engine used for the CPU stays a Vulkan one.
    With no toolchain for that kind, or when the rebuild fails, the engine that
    was here stays, the failure with a line. Returns "present" or "rebuilt"."""
    if not tc.get(CAN_BUILD.get(backend, "can_build")):
        return "present"
    before = os.stat(path).st_mtime_ns
    try:
        build_engine(family, backend, tc, out=out, make_args=make_args, update=True)
    except BuildError as error:
        if not os.path.exists(path):
            raise
        out(f"  could not update it (log: {error.log}); "
            f"keeping the {family.engine_artifact} engine that was here")
        return "present"
    if os.stat(path).st_mtime_ns == before:
        out("  up to date")
        return "present"
    out("  rebuilt: the sources changed since the last build")
    return "rebuilt"


def refresh_configured(cfg, out=print, tc=None):
    """The configured engine, brought up to date before a start (refresh_engine).
    A rerun of the setup, or `coli start`, used to start the engine as it was, so
    after a `git pull` the old code kept running (#1852). Only an engine built in
    this checkout: a prebuilt one from a release archive has no sources here. Not
    while a server runs: it keeps the engine it started with. Returns
    refresh_engine's answer, or None when there was nothing to check."""
    try:
        family = family_by_id(cfg.get("family"))
    except Exception:
        return None
    engine = cfg.get("engine") or ""
    if (not os.path.isfile(engine)
            or os.path.abspath(engine) != os.path.abspath(engine_path(HERE, family))):
        return None
    if server_status(cfg)["state"] != "stopped":
        return None
    tc = tc or toolchain()
    have = binary_backend(engine)
    # The CUDA variables the setup built it with: they come from the cards it kept; a SYCL
    # build's families from the Intel cards it kept.
    make_args = cuda_make_args(family, tc, cfg.get("nvidia") or []) if have == "cuda" else \
        sycl_make_args(sycl_cards(cfg.get("intel"), cfg.get("gpus") or "auto")) if have == "sycl" else ()
    return refresh_engine(family, have, tc, engine, out=out, make_args=make_args)


def engine_from_package(ui, family, hw, requested):
    """A terminal bundle's engine (setup_components): the release package for this machine, downloaded and checked;
    (engine_info, decision) as resolve_with_fallback's."""
    version = current_version()
    try:
        index, base = setup_components.load_index(version)
        pick = setup_components.choose(index, hw, family, requested, cuda_engines=tuple(CUDA_ENGINES),
                                       igpu_measured=tuple(VULKAN_IGPU_MEASURED))
        if pick["entry"] is None:
            raise SetupError(pick["reason"])
        ui.say(f"\nEngine: {family.engine_artifact} with {USING[pick['backend']]} ({pick['reason']})")
        folder = setup_components.pinned_for(pick["entry"], setup_home())
        if folder:   # `colibri update --rollback` chose it: kept until an update installs another
            ui.say(f"  the engine package rolled back to: {os.path.basename(folder)}")
        else:
            folder = setup_components.install(pick["entry"], base, setup_home(), index.get("version") or version, out=ui.say)
    except setup_components.ComponentError as error:
        raise SetupError(str(error))
    engine = engine_path(folder, family)
    if not os.path.isfile(engine):
        raise SetupError(f"the engine package {os.path.basename(folder)} has no {family.engine_artifact} engine")
    decision = {"backend": pick["backend"], "reason": pick["reason"], "missing": [], "gpu": pick["gpu"],
                "candidates": list(pick.get("candidates") or [])}
    info = {"launcher_dir": HERE, "engine": engine, "backend": pick["backend"],
            "source": f"engine package {os.path.basename(folder)}"}
    return info, decision


#: What measure_backends asks each candidate: two short answers, greedy, the second one timed (the first warms the
#: expert cache and the GPU's pipelines, as a user's first question does).
MEASURE_PROMPTS = ("In two sentences, why do rivers bend?", "Name five colours and a fruit of each colour.")
MEASURE_TOKENS = 64
MEASURE_LOAD_TIMEOUT = 1800
#: an answer is timed for this long at most: a slow candidate is read from the tokens it wrote by then (a machine
#: whose model streams from the disk wrote 64 tokens in five minutes, and each candidate answers twice)
MEASURE_ANSWER_S = 90


def _measure_answer(base, model, prompt, timeout=600, budget=None):
    """One streamed answer from the server at `base`: its decode tok/s (from the first token to the last), or
    None. Reasoning and content both count: either is a token the engine wrote. After `budget` seconds the answer
    is left and the rate read from the tokens so far."""
    budget = MEASURE_ANSWER_S if budget is None else budget
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "stream": True,
                       "max_tokens": MEASURE_TOKENS, "temperature": 0,
                       "stream_options": {"include_usage": True},
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    request = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
    first = last = None
    chunks = 0
    usage = None
    started = time.perf_counter()
    cut = False
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            if time.perf_counter() - started > budget:
                cut = True
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            try:
                event = json.loads(line[5:])
            except ValueError:
                continue
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    chunks += 1
    tokens = chunks if cut else (usage or {}).get("completion_tokens") or chunks
    if first is None or last is None or last <= first or tokens < (3 if cut else 8):
        return None
    return round((tokens - 1) / (last - first), 2)


def measure_backends(ui, cfg, candidates, family, hw, ctx=0):
    """Each candidate backend started as `coli start` would (same engine, same plan), timed on a short answer
    after a warm one, and stopped; the run configuration of the fastest, with every speed in "measured".
    A candidate that does not start or answer is passed over (a Vulkan device lost, a driver too old): what
    stays is one that ran here."""
    ui.say(f"\nMeasuring which is faster here: {', '.join(USING[b] for b in candidates)} "
           "(once, a short answer each)")
    speeds, best = {}, None
    for backend in candidates:
        # on this machine only: the timing is local, and a server for the network would refuse to start before the
        # launch gives it its key (COLI_API_KEY comes after the setup)
        trial = dict(cfg, host="127.0.0.1", backend=backend, env=run_environment(backend, cfg["engine"], family, hw),
                     args=launcher_args(backend, cfg["model_dir"], "127.0.0.1", cfg["port"], ctx, family))
        if backend == "cpu":
            trial["env"]["COLI_CUDA"] = "0"   # a CUDA engine would put its tier on the card by itself
        speed, why = None, ""
        try:
            start_server(trial, background=True, open_browser=False, out=lambda *_: None, wait=1.0, ui=False)
            deadline = time.time() + MEASURE_LOAD_TIMEOUT
            status = server_status(trial)
            while status["state"] == "loading" and time.time() < deadline:
                time.sleep(2)
                status = server_status(trial)
            if status["state"] != "ready":
                why = "it did not start" if status["state"] == "stopped" else "it took too long to load"
            else:
                shown = "127.0.0.1" if trial["host"] in ("0.0.0.0", "") else trial["host"]
                base = f"http://{shown}:{trial['port']}"
                model = status.get("model_id") or "colibri"
                _measure_answer(base, model, MEASURE_PROMPTS[0])
                speed = _measure_answer(base, model, MEASURE_PROMPTS[1])
                if speed is None:
                    why = "its answer was too short to time"
        except (OSError, ValueError, SetupError, urllib.error.URLError) as error:
            why = str(error)
        finally:
            stop_server(trial, out=lambda *_: None)
        speeds[backend] = speed
        ui.say(f"  {USING[backend]}: " + (f"{speed:g} tok/s" if speed else f"passed over ({why})"))
        if speed and (best is None or speed > speeds[best]):
            best = backend
    if best is None:
        ui.say("  no candidate answered: keeping the first one (`coli logs` has the server's log)")
        best = candidates[0]
        trial_speed = None
    else:
        trial_speed = speeds[best]
        ui.say(f"  using {USING[best]}" + (f", the faster here ({trial_speed:g} tok/s)" if len(candidates) > 1 else ""))
    chosen = dict(cfg, backend=best, env=run_environment(best, cfg["engine"], family, hw),
                  args=launcher_args(best, cfg["model_dir"], cfg["host"], cfg["port"], ctx, family),
                  measured={b: v for b, v in speeds.items()})
    if best == "cpu":
        chosen["env"]["COLI_CUDA"] = "0"
        chosen["gpu"] = None
    else:
        chosen["gpu"] = cfg.get("gpu") or ((hw.get("gpu") or {}).get("vulkan") or {}).get("name")
    return chosen


def missing_line(kind, hint):
    """A GPU path's missing package, as the setup prints it"""
    if kind == "sycl":
        return f"  to use the Intel card with the SYCL backend:  {hint}"
    return f"  to use the GPU through {kind.upper()}, first run:  {hint}"


def resolve_with_fallback(ui, family, entry, decision, tc, hw, requested, failed=(), gpus="auto"):
    """resolve_engine, and when a build fails the next backend that can work
    instead of a stop: CUDA, then Vulkan, then the CPU (choose_backend again,
    without the backends that failed). With someone at the terminal it asks
    first; with --yes it goes ahead. Either way it says which build failed and
    where its log is. A CPU build that fails still stops the setup.

    Returns (engine_info, decision, failed): the decision the engine was built
    for, and the backends whose build failed, which the run configuration
    keeps so that a resumed setup does not build them again."""
    failed = list(failed)
    while True:
        try:
            return resolve_engine(family, entry, decision, tc, out=ui.say), decision, failed
        except BuildError as error:
            if error.backend == "cpu":
                raise
            failed.append(error.backend)
            following = choose_backend(hw, family, tc, requested, exclude=tuple(failed), gpus=gpus)
            following.pop("sycl_install", None)    # offered before the build, not again here
            ui.say(f"  {error}")
            if ui.interactive and not ui.confirm(
                    f"  Build for {USING[following['backend']]} instead?", True):
                raise
            following["reason"] = (f"the {BACKEND_NAME[error.backend]} build failed "
                                   f"(full log: {error.log}): using {USING[following['backend']]}")
            decision = following
            ui.say(f"\nEngine: {family.engine_artifact} with {_backend_label(decision)} "
                   f"({decision['reason']})")
            for kind, hint in decision["missing"]:
                ui.say(missing_line(kind, hint))


# ---------------------------------------------------------------- the run configuration


def ui_port_for(port):
    """the chat UI's port beside an API's (`coli web`): 790 above it, 8790 for the usual 8000, so two
    gateways on one machine get two UIs; below it where that would pass 65535"""
    port = int(port)
    return port + 790 if port + 790 <= 65535 else port - 790


def urls(host, port):
    shown = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    base = f"http://{shown}:{port}"
    return {"browser": f"http://{shown}:{ui_port_for(port)}/", "openai_base_url": f"{base}/v1",
            "anthropic_base_url": base}


def run_environment(backend, engine, family, hw, tc=None, host=None):
    """The environment `coli start` adds for the chosen backend. A SYCL build (an Intel card's, or
    one kept for the CPU) gets the oneAPI library folders it loads (setup_sycl.runtime_environment),
    so it starts without setvars.sh. A packaged engine needs COLI_ENGINE_DIR."""
    env = {}
    if tc and (backend == "sycl" or "sycl" in binary_backends(engine)):
        env.update(setup_sycl.runtime_environment(tc))
    if engine and os.path.dirname(os.path.abspath(engine)) != os.path.abspath(HERE):
        env["COLI_ENGINE_DIR"] = os.path.dirname(os.path.abspath(engine))
    if backend == "cuda" and engine and host_os() == "win32" and \
            windows_gpu_dll(engine, family.id if family else "") == "coli_hip.dll":
        # backend_loader.c binds amdhip64_7.dll only from the folder COLI_HIP_RUNTIME_DIR names: the AMD driver's
        runtime = setup_components.windows_hip_runtime_dir()
        if runtime:
            env["COLI_HIP_RUNTIME_DIR"] = runtime
    if backend == "vulkan":
        env["COLI_VULKAN"] = "1"
        shaders = os.path.join(os.path.dirname(engine), "shaders")
        if os.path.isdir(shaders):
            env["COLI_VK_SHADERS"] = shaders
        icd = (hw.get("gpu") or {}).get("vulkan_icd")
        if icd:
            env["VK_ICD_FILENAMES"] = icd
            env["VK_DRIVER_FILES"] = icd
        if family.id == "glm":
            # docs/vulkan.md: the GLM engine's OpenMP spin starves the I/O pool
            # under Vulkan. With the tune off the launcher no longer sets the
            # physical-core team, so set it here (#718).
            env["COLI_NO_OMP_TUNE"] = "1"
            cores = (hw.get("cpu") or {}).get("physical_cores")
            if cores:
                env["OMP_NUM_THREADS"] = str(cores)
    if host == "0.0.0.0":
        # Direct API clients connecting to a LAN IP while bound to 0.0.0.0 send
        # that IP as Host, which openai_server.py's DNS-rebinding guard rejects
        # unless COLI_ALLOWED_HOSTS allows it.
        env.setdefault("COLI_ALLOWED_HOSTS", "*")
    return env


def applies_plan(backend, family):
    """Whether the recorded run passes --auto-tier, which applies the plan the setup
    prints (the expert cache, RAM_GB) and a `coli tune` profile. CUDA always did. On
    Vulkan or the CPU a family with a fixed default cap needs it too, or it runs that
    default whatever the plan said: Qwen3.6 at 8 slots a layer, 3.6 tok/s where the
    plan gives 17.5 (#2003). The GLM engines and OLMoE size their cache themselves
    (implicit cap 0) and keep doing so."""
    return backend in ("cuda", "sycl") or family is None or family.limits.implicit_cap != 0


def launcher_args(backend, model_dir, host, port, ctx=0, family=None, gpus="auto"):
    """What `coli start` runs. The SYCL backend's cards are the ones the setup checked (`gpus`)."""
    args = ["web", "--model", model_dir, "--host", host, "--port", str(port)]
    if backend == "cuda":
        args += ["--gpu", "auto"]
    elif backend == "sycl":
        args += ["--gpu", gpus or "auto"]
    if applies_plan(backend, family):
        args.append("--auto-tier")
    if ctx:
        args += ["--ctx", str(int(ctx))]
    return args


def check_ctx(ctx, family):
    """`coli setup --ctx`: a context the family can hold, checked before anything is
    built or downloaded (#2011)."""
    if ctx < 0:
        raise SetupError("--ctx must be a number of tokens, or 0 for the automatic context")
    if ctx and family.limits.max_context and ctx > family.limits.max_context:
        raise SetupError(f"--ctx {ctx} exceeds what {family.display_name} supports "
                         f"({family.limits.max_context} tokens)")


def saved_ctx(cfg):
    """Read the chosen context from a pending or older ready configuration."""
    if not cfg:
        return 0
    if "ctx" in cfg:
        return cfg["ctx"]
    args = cfg.get("args") or []
    if "--ctx" in args:
        return int(args[args.index("--ctx") + 1])
    return 0


def make_config(*, model_dir, family, entry, engine_info, hw, host, port, status="ready", ctx=0,
                tc=None, gpus="auto"):
    backend = engine_info["backend"]
    env = run_environment(backend, engine_info["engine"], family, hw, tc, host=host)
    cfg = {
        "status": status,
        "model": {"id": entry.id if entry else None,
                  "name": entry.name if entry else family.display_name,
                  "repo": entry.repo if entry else None,
                  "revision": entry.revision if entry else None},
        "model_dir": model_dir,
        "family": family.id,
        "launcher": launcher_in(engine_info["launcher_dir"]),
        "engine": engine_info["engine"],
        "engine_source": engine_info.get("source"),
        "backend": backend,
        "gpu": engine_info.get("gpu"),
        "env": env,
        "args": launcher_args(backend, model_dir, host, port, ctx, family, gpus),
        "ctx": ctx,
        "host": host,
        "port": port,
        "urls": urls(host, port),
        "gpus": gpus,
    }
    if env.get("LD_LIBRARY_PATH") and tc and tc.get("sycl_lib_dirs"):
        # what every `coli` command puts in front of LD_LIBRARY_PATH (setup_sycl.apply_saved_runtime)
        cfg["sycl_lib_dirs"] = list(tc["sycl_lib_dirs"])
    return cfg


def launcher_in(directory):
    """The `coli` that runs engines from `directory`. An installed layout keeps
    the engines in libexec/colibri and the launcher in bin/: then it is the
    launcher this process was started from."""
    candidate = os.path.join(directory, "coli")
    if os.path.isfile(candidate):
        return candidate
    started = os.path.realpath(sys.argv[0]) if sys.argv and sys.argv[0] else ""
    if os.path.basename(started) == "coli" and os.path.isfile(started):
        return started
    return candidate


def equivalent_command(cfg):
    env = " ".join(f"{k}={_quote(v)}" for k, v in cfg.get("env", {}).items())
    cmd = " ".join(_quote(a) for a in ["coli"] + cfg.get("args", []))
    if host_os() == "win32":
        sets = "".join(f'set "{k}={v}" && ' for k, v in cfg.get("env", {}).items())
        return f"{sets}{cmd}"
    return f"{env} {cmd}".strip()


def _quote(value):
    value = str(value)
    if host_os() != "win32":
        return shlex.quote(value)
    return value if re.match(r"^[A-Za-z0-9_./:=,+-]+$", value) else json.dumps(value, ensure_ascii=False)


# ---------------------------------------------------------------- server control


def serve_pidfile(port):
    return os.path.join(tempfile.gettempdir(), f"coli-serve-{port}.pid")


def _pid_alive(pid):
    if not pid:
        return False
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            k32.GetExitCodeProcess.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL
            handle = k32.OpenProcess(0x1000, False, pid)
            if not handle:
                return False
            try:
                code = wintypes.DWORD()
                return bool(k32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
            finally:
                k32.CloseHandle(handle)
        except (OSError, AttributeError):
            return False
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def _process_start_time(pid):
    """When `pid` started, in time.time() seconds; None when it cannot be read."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
            k32.GetProcessTimes.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL
            handle = k32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                return None
            try:
                times = [wintypes.FILETIME() for _ in range(4)]
                if not k32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
                    return None
                created = times[0].dwHighDateTime << 32 | times[0].dwLowDateTime
                return created / 1e7 - 11644473600         # 100 ns ticks since 1601
            finally:
                k32.CloseHandle(handle)
        except (OSError, AttributeError):
            return None
    try:
        with open(f"/proc/{pid}/stat", "rb") as handle:
            stat = handle.read()
        with open("/proc/uptime", "rb") as handle:
            uptime = float(handle.read().split()[0])
        ticks = int(stat[stat.rindex(b")") + 2:].split()[19])   # field 22, starttime
        return time.time() - uptime + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        if os.path.isdir("/proc/self"):
            return None
    try:   # no /proc (macOS, the BSDs): elapsed time as [[DD-]HH:]MM:SS
        out = subprocess.run(["ps", "-o", "etime=", "-p", str(pid)], capture_output=True,
                             text=True, timeout=5, stdin=subprocess.DEVNULL).stdout.strip()
        days, _, clock = out.rpartition("-")
        seconds = 0
        for part in clock.split(":"):
            seconds = seconds * 60 + int(part)
        return time.time() - seconds - int(days or 0) * 86400
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def pidfile_outlived_its_serve(path, pid):
    """`pid` started after the pidfile at `path` was written: the serve that wrote it is gone
    (SIGKILL, OOM) and another process reuses its PID, which `coli stop` must not kill and
    `coli start` must not take for a running server (#3383). False when a time is unreadable."""
    started = _process_start_time(pid)
    try:
        written = os.path.getmtime(path)
    except OSError:
        return False
    # shortcut: Linux/macOS rebuild the start from the clock now, so a wall clock stepped
    # forward since the serve started can misread it as stale; coli stop's cmdline scan
    # still finds such a serve. 2 s covers ps's one-second resolution.
    return started is not None and started > written + 2


def _get_json(url, timeout=2.0, *, require_colibri=False):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            if require_colibri and (response.headers.get("Server") or "").split()[:1] != ["colibri"]:
                return response.status, None
            return response.status, json.loads(response.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as error:
        error.close()
        return error.code, None
    except (urllib.error.URLError, OSError, ValueError):
        return None, None


def port_free(host, port):
    """Nothing answers on `port`, and a server could bind it now. Connecting alone took
    a port nobody listens on for a free one even when a socket held it -- in the
    ephemeral range, the local end of some outgoing connection -- and the server then
    failed with "Address already in use" (test_setup_flow on a busy CI runner)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        if sock.connect_ex(("127.0.0.1" if host in ("0.0.0.0", "") else host, port)) == 0:
            return False
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if os.name != "nt":
                # as the server binds (socketserver's allow_reuse_address): a port in
                # TIME_WAIT is free for it. On Windows the option would let the probe
                # share a port that is in use, so it is left off there.
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host or "0.0.0.0", port))
    except socket.gaierror:
        return True               # not an IPv4 address: the connect above is all there is
    except OSError:
        return False
    return True


def pick_port(host, preferred, tries=20):
    # 0 is "any port" to bind() and a negative value makes connect_ex raise
    # OverflowError. Neither is a port setup can advertise.
    if preferred < 1:
        raise SetupError("port must be from 1 to 65535; "
                         "rerun `coli setup --port PORT`")
    if preferred > 65535:
        raise SetupError("no higher port is available (maximum 65535); "
                         "rerun `coli setup --port PORT` with a lower port")
    last = min(preferred + tries - 1, 65535)
    for port in range(preferred, last + 1):
        if port_free(host, port):
            return port
    raise SetupError(f"ports {preferred}-{last} are all in use; pass --port")


def last_turn_speed(profile):
    """tok/s of the last finished turn from /profile, prompt time included."""
    turns = (profile or {}).get("turns") or []
    if not turns:
        return None
    turn = turns[-1]
    wall, tokens = turn.get("wall_s") or 0, turn.get("completion_tokens") or 0
    return round(tokens / wall, 2) if wall > 0 and tokens else None


# The servers this process started in the background, by port: until one writes its
# pidfile (a slow start can take longer than start_server's wait), its state is
# "loading", so a second start in the same process (MCP's start, which a lock
# serializes) does not launch another server beside it.
_BACKGROUND_STARTS = {}


def serve_pidfile_entry(port):
    """(pid, model) from the pidfile `coli serve` writes for `port` ("<pid> <its --model>"); None for what it lacks."""
    try:
        with open(serve_pidfile(port), encoding="utf-8") as handle:
            parts = handle.read().split(None, 1)
        return int(parts[0]), (parts[1].strip() or None) if len(parts) > 1 else None
    except (OSError, ValueError, IndexError):
        return None, None


def served_model(cfg):
    """The model this setup's server is started with: the --model of its arguments, else its model folder."""
    args = list(cfg.get("args") or [])
    if "--model" in args and args.index("--model") + 1 < len(args):
        return args[args.index("--model") + 1]
    return cfg.get("model_dir")


def same_path(a, b):
    if not a or not b:
        return False
    def norm(p):
        return os.path.normcase(os.path.realpath(os.path.expanduser(p)))
    return norm(a) == norm(b)


def server_status(cfg):
    """This setup's server: "ready", "loading" or "stopped". A colibri that another setup started on the same port
    (another folder's, a terminal's with another model: the pidfile names the model it serves) is not this one's:
    this setup then counts as stopped, a start moves to another port, and "other" says what holds the port."""
    port, host = int(cfg["port"]), cfg.get("host", DEFAULT_HOST)
    pid, serving = serve_pidfile_entry(port)
    if pid is not None and pidfile_outlived_its_serve(serve_pidfile(port), pid):
        pid = serving = None
    started = _BACKGROUND_STARTS.get(port)
    ours = started is not None and started.poll() is None
    if pid is None and ours:
        pid = started.pid
    alive = _pid_alive(pid)
    other = None
    mine = served_model(cfg)   # a setup that names no model cannot tell another's server from its own
    if alive and not ours and serving and mine and not same_path(serving, mine):
        other = {"pid": pid, "model": serving}
        alive = False
    shown = "127.0.0.1" if host in ("0.0.0.0", "") else host
    code, health = (None, None) if other else _get_json(f"http://{shown}:{port}/health", require_colibri=True)
    if code == 200 and isinstance(health, dict) and health.get("status") == "ok":
        state = "ready"
    elif alive:
        state = "loading"
    else:
        state = "stopped"
    out = {"state": state, "pid": pid if alive else None, "urls": urls(host, port),
           "model": (cfg.get("model") or {}).get("name"), "model_dir": cfg.get("model_dir"),
           "backend": cfg.get("backend"), "model_id": None, "tokens_per_second": None,
           "last_turn": None}
    if other:
        out["other"] = other
    if state == "ready":
        _, profile = _get_json(f"http://{shown}:{port}/profile")
        turns = (profile or {}).get("turns") or []
        if turns:
            out["last_turn"] = turns[-1]
            out["tokens_per_second"] = last_turn_speed(profile)
        if health and health.get("arch"):
            out["arch"] = health["arch"]
        _, models = _get_json(f"http://{shown}:{port}/v1/models")
        data = (models or {}).get("data") or []
        if data and isinstance(data[0], dict):
            out["model_id"] = data[0].get("id")
    return out


def start_server(cfg, *, background=False, open_browser=True, out=print, wait=5.0, ui=True):
    """Start what the configuration describes. Foreground returns the server's
    exit code; background returns the status after `wait` seconds. ui=False: the
    API alone (`coli web --no-ui`), for the desktop app, which shows its own UI."""
    status = server_status(cfg)
    if status["state"] in ("ready", "loading"):
        out(f"  colibri is already running ({status['state']}) on port {cfg['port']}")
        return status if background else 0
    host = cfg.get("host", DEFAULT_HOST)
    if not port_free(host, int(cfg["port"])):
        new_port = pick_port(host, int(cfg["port"]) + 1)
        out(f"  port {cfg['port']} is taken by another program; using {new_port}")
        cfg = dict(cfg, port=new_port, urls=urls(host, new_port),
                   args=_replace_arg(cfg["args"], "--port", str(new_port)))
        save_config(cfg)
    launcher = cfg["launcher"]
    if not os.path.isfile(launcher):
        raise SetupError(f"the launcher {launcher} is gone; run `coli setup` again")
    args = list(cfg["args"])
    try:
        family = family_by_id(cfg.get("family"))
    except Exception:
        family = None
    if "--auto-tier" not in args and applies_plan(cfg.get("backend"), family):
        args.append("--auto-tier")   # a setup from before #2003: its plan applies too
    cmd = [sys.executable, launcher] + args
    if not open_browser and "--no-browser" not in cmd:
        cmd.append("--no-browser")
    if not ui and "--no-ui" not in cmd:
        cmd.append("--no-ui")
    env = server_environment(cfg)
    if not background:
        print_urls(cfg, out, ui)
        out("  stop: press Ctrl+C here (or close this window)\n")
        sys.stdout.flush()      # ours before the server's, when the output is a file
        process = subprocess.Popen(cmd, env=env)
        note_foreground_start(process.pid, cmd)
        try:
            return process.wait()
        except KeyboardInterrupt:
            # The server got the same Ctrl+C and drains its engine; give it the
            # time `coli stop` gives, rather than killing it mid-save.
            try:
                return process.wait(timeout=35)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                process.terminate()
                return 130
    log = _ensure_log("serve")
    handle = open(log, "a", encoding="utf-8", errors="replace")
    handle.write(f"\n--- start {time.strftime('%Y-%m-%d %H:%M:%S')}: {' '.join(cmd)}\n")
    handle.flush()
    kwargs = {"stdin": subprocess.DEVNULL, "stdout": handle, "stderr": subprocess.STDOUT, "env": env}
    if sys.platform == "win32":
        # A hidden console of its own (CREATE_NO_WINDOW), in a new process group:
        # it outlives this window, and the engine .exe it starts inherits the
        # hidden console instead of opening one (DETACHED_PROCESS would).
        kwargs["creationflags"] = 0x00000200 | 0x08000000
    else:
        kwargs["start_new_session"] = True
    process = spawn_detached(cmd, **kwargs)
    handle.close()
    _BACKGROUND_STARTS[int(cfg["port"])] = process
    deadline = time.time() + wait
    while time.time() < deadline and process.poll() is None:
        time.sleep(0.25)
        if server_status(cfg)["state"] == "ready":
            break
    if process.poll() is not None:
        raise SetupError(f"the server exited at once (code {process.returncode}); "
                         f"see {log}:\n" + tail_file(log, 15))
    status = server_status(cfg)
    status.update(state=status["state"] if status["state"] != "stopped" else "loading",
                  pid=process.pid, log=log)
    out(f"  started in the background (pid {process.pid}); "
        + ("ready. " if status["state"] == "ready" else "the model is loading (`coli status` "
           "says when it is ready). ") + f"Log: {log}")
    print_urls(cfg, out, ui)
    return status


def server_environment(cfg):
    """The environment the server starts in: the configuration's, then this process's (what the
    user sets explicitly wins), the oneAPI folders a SYCL engine loads kept in front of the user's
    own LD_LIBRARY_PATH."""
    env = dict(cfg.get("env") or {})
    env.update(os.environ)
    saved = (cfg.get("env") or {}).get("LD_LIBRARY_PATH")
    if saved and os.environ.get("LD_LIBRARY_PATH"):
        env["LD_LIBRARY_PATH"] = setup_sycl.merge_paths(saved.split(os.pathsep), os.environ["LD_LIBRARY_PATH"])
    env["PYTHONUNBUFFERED"] = "1"
    return env


def run_sycl_checks(cfg, out=print, forward=True):
    """The Level Zero checks (setup_sycl.level_zero_checks) for a SYCL configuration: the engine's
    folder, the cards of --gpu (numbered as the setup numbered them, when it named them), the
    environment start_server gives the server, the first forward with the configuration's own
    arguments. Not the first forward while a colibri server runs: its engine holds the card. The
    output of each program in logs/check-sycl.log. Returns the rows."""
    gpus = cfg.get("gpus") or "auto"
    expected = None
    if gpus != "auto":
        expected = {card["index"]: card["pci_address"] for card in cfg.get("intel") or []
                    if card.get("index") is not None and card.get("pci_address")}
    env = server_environment(cfg)
    env["COLI_COLOR"] = "0"
    log = log_path("check-sycl")
    if forward is True:
        status = server_status(cfg)
        if status["state"] != "stopped":
            forward = (f"the first forward: a colibri server is running on port {cfg['port']} ({status['state']}) "
                       "and its engine holds the card; after `coli stop`, `coli doctor --gpu` checks it")
        else:
            def forward(devices):
                return setup_sycl.check_forward(
                    cfg["launcher"], cfg["args"], devices, gpus, env, log,
                    stop=lambda port: stop_server(dict(cfg, port=port), out=lambda *_: None))
    return setup_sycl.level_zero_checks(os.path.dirname(cfg["engine"]), gpus, env=env, expected=expected,
                                        forward=forward, say=out, log_path=log)


def note_foreground_start(pid, cmd):
    """A server in the foreground prints to its terminal, not to serve.log; say so
    in the log, so that `coli logs` (often run from another terminal) points there
    instead of showing an older background run's lines as if they were this one's
    (#1852). Best effort: a log that cannot be written changes nothing else."""
    try:
        with open(_ensure_log("serve"), "a", encoding="utf-8", errors="replace") as handle:
            handle.write(f"\n--- start {time.strftime('%Y-%m-%d %H:%M:%S')} in the foreground "
                         f"(pid {pid}): {' '.join(cmd)}\n"
                         f"--- its output goes to the terminal that started it, not to this log; "
                         f"`coli start --background` writes it here\n")
    except OSError:
        pass


def spawn_detached(cmd, **kwargs):
    """Start a process that outlives this call, and reap it when it exits.

    Without the waiter a long-lived parent (the MCP server) keeps the exited
    child as a zombie: kill(pid, 0) then still succeeds, `coli stop` waits its
    whole drain window for a process that is already gone, and a finished
    install reads as still running."""
    process = subprocess.Popen(cmd, **kwargs)
    threading.Thread(target=process.wait, name=f"reap-{process.pid}", daemon=True).start()
    return process


def _replace_arg(args, flag, value):
    args = list(args)
    if flag in args:
        args[args.index(flag) + 1] = value
    else:
        args += [flag, value]
    return args


def print_urls(cfg, out=print, ui=True):
    # from the host and port, not the saved "urls": a setup from before the chat UI
    # saved the API's port as the browser's address (a setup with no port keeps its own)
    port = cfg.get("port")
    link = urls(cfg.get("host", DEFAULT_HOST), port) if port else cfg["urls"]
    if ui:
        out(f"  Browser:             {link['browser']}")
    out(f"  OpenAI base URL:     {link['openai_base_url']}")
    out(f"  Anthropic base URL:  {link['anthropic_base_url']}")


def stop_server(cfg, out=print):
    coli = COLI_SCRIPT
    if not os.path.isfile(coli):
        coli = cfg["launcher"]
    # coli prints UTF-8 (it reconfigures stdout on Windows); the locale codec
    # (cp1252 there) would raise on its box-drawing characters.
    result = subprocess.run([sys.executable, coli, "stop", "--port", str(cfg["port"])],
                            capture_output=True, encoding="utf-8", errors="replace", timeout=120,
                            env=dict(os.environ, COLI_COLOR="0"), stdin=subprocess.DEVNULL)
    text = (result.stdout + result.stderr).strip()
    lines = [re.sub(r"\x1b\[[0-9;]*m", "", line).strip() for line in text.splitlines()]
    # Keep what `coli stop` reports, not its banner.
    keep = ("stopping", "stopped", "nothing running", "forced", "would stop", "could not stop",
            "more rights")
    lines = [line for line in lines if any(word in line for word in keep)]
    for line in lines:
        out(f"  {line}")
    return {"stopped": result.returncode == 0 and "nothing running" not in text,
            "output": "\n".join(lines)}


def tail_file(path, lines=100):
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 256 * 1024))
            data = handle.read().decode("utf-8", "replace")
    except OSError:
        return ""
    return "\n".join(data.splitlines()[-lines:])


# ---------------------------------------------------------------- the interactive flow


class UI:
    def __init__(self, interactive, quiet=False, stream=None):
        self.interactive = interactive
        self.quiet = quiet
        self.stream = stream or sys.stdout
        self.tty = self.stream.isatty() if hasattr(self.stream, "isatty") else False
        self._last_progress = 0.0
        self._last_line = ""

    def say(self, text=""):
        if not self.quiet:
            self._end_progress()
            print(text, file=self.stream, flush=True)

    def ask(self, question, default=""):
        if not self.interactive:
            return default
        self._end_progress()
        try:
            answer = input(f"{question} ").strip()
        except EOFError:
            return default
        return answer or default

    def confirm(self, question, default=True):
        if not self.interactive:
            return default
        answer = self.ask(f"{question} [{'Y/n' if default else 'y/N'}]", "")
        if not answer:
            return default
        return answer.lower().startswith("y")

    def progress(self, line, force=False):
        if self.quiet:
            return
        now = time.time()
        if self.tty:
            if force or now - self._last_progress >= 0.25:
                pad = max(0, len(self._last_line) - len(line))
                self.stream.write("\r" + line + " " * pad)
                self.stream.flush()
                self._last_line = line
                self._last_progress = now
        elif force or now - self._last_progress >= 30:
            print(line, file=self.stream, flush=True)
            self._last_progress = now

    def _end_progress(self):
        if self.tty and self._last_line:
            self.stream.write("\n")
            self.stream.flush()
            self._last_line = ""


def human_size(value):
    value = value or 0
    if value >= 100 * GB:
        return f"{value / GB:.0f} GB"
    if value >= GB:
        return f"{value / GB:.1f} GB"
    return f"{value / 1e6:.1f} MB"


def _fmt_eta(seconds):
    if seconds is None or seconds <= 0 or seconds > 30 * 86400:
        return "?"
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


MENU_ROWS = 6


def choose_model(ui, rows, wanted=None, show_all=False):
    if wanted:
        for row in rows:
            if row["entry"].id == wanted:
                if not row["fits"]:
                    ui.say(f"  note: {row['entry'].name}: {row['reason']}")
                return row["entry"]
        raise SetupError(f"unknown model {wanted!r}; `coli setup --list` shows the choices")
    fitting = [r for r in rows if r["fits"]]
    if not show_all:
        # A short menu: the recommendation first, then the next smallest
        # downloads. --all lists every model, --model picks any of them.
        fitting, more = fitting[:MENU_ROWS], fitting[MENU_ROWS:]
    else:
        more = []
    if not fitting:
        raise SetupError("no model in the catalog fits this machine:\n" +
                         "\n".join(f"    {r['entry'].name}: {r['reason']}" for r in rows))
    ui.say("Models that fit this machine")
    measured = any(r.get("est") for r in fitting)
    if measured:
        ui.say("  (the speed is an estimate of decode here: the bytes a token reads over the "
               "bandwidth that serves them, as measured on this machine)")
    else:
        ui.say(f"  ({setup_catalog.FITS_EXPLAINED})")
    for number, row in enumerate(fitting, 1):
        entry, est = row["entry"], row.get("est")
        runs = "runs from RAM" if entry.size_class == "small" else "streams from the SSD"
        if est:
            runs = f"~{est['tok_s']:g} tok/s, {BACKEND_NAME[est['backend']]}"
        if entry.modality == "image":
            runs = "makes images"
        tag = "  [recommended]" if row["recommended"] else ""
        ui.say(f"  {number:>2}) {entry.name:<32} {entry.disk_gb:>7.0f} GB   {runs:<22}{tag}".rstrip())
        ui.say(f"      {entry.summary}; {est['where'] if est else row['reason']}"
               + (f"; {entry.license_note}" if entry.license_note else ""))
    hidden = [r for r in rows if not r["fits"]]
    if more:
        ui.say(f"  ({len(more)} more fit too: `--all` lists them, `--model ID` picks one)")
    if hidden and show_all:
        ui.say("  Not offered here:")
        for row in hidden:
            ui.say(f"      {row['entry'].name}: {row['reason']}")
    elif hidden:
        ui.say(f"  ({len(hidden)} more need more RAM or disk: `coli setup --list` shows why)")
    default = next((i for i, r in enumerate(fitting, 1) if r["recommended"]), 1)
    while True:
        answer = ui.ask(f"Choose a model [Enter = {default}]:", str(default))
        if answer.isdigit() and 1 <= int(answer) <= len(fitting):
            return fitting[int(answer) - 1]["entry"]
        ui.say(f"  type a number from 1 to {len(fitting)}")


def choose_host(ui, interfaces=None, default=DEFAULT_HOST):
    """Prompt the user to pick a listen address when multiple IPv4 interfaces
    exist (at least one non-loopback address alongside 127.0.0.1). Includes an
    explicit 0.0.0.0 option for all interfaces."""
    if not ui.interactive:
        return default
    if interfaces is None:
        interfaces = setup_hw.detect_interfaces()
    if len(interfaces) < 2:
        return default
    options = []
    for iface in interfaces:
        ip = iface["ip"]
        if iface.get("loopback"):
            label = "loopback (this machine only)"
        else:
            label = iface.get("name") or ip
        options.append((ip, label))
    options.append(("0.0.0.0", "all interfaces (allow network traffic)"))
    default_index = next((i for i, (ip, _) in enumerate(options, 1) if ip == default), 1)
    ui.say("\nNetwork interface to listen on")
    for number, (ip, label) in enumerate(options, 1):
        tag = "  [default]" if number == default_index else ""
        ui.say(f"  {number:>2}) {ip:<16} {label}{tag}")
    while True:
        answer = ui.ask(f"Choose an interface [Enter = {default_index}]:", str(default_index))
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1][0]
        ui.say(f"  type a number from 1 to {len(options)}")


def is_loopback_host(host):
    return (host or "").strip("[]").lower() in ("127.0.0.1", "localhost", "::1")


def choose_bind_auth(ui, host, env=None):
    """When binding beyond localhost, openai_server.py (#SEC-6) refuses to start
    unless COLI_API_KEY is set or COLI_ALLOW_INSECURE_BIND=1. Prompt interactively
    for either an API key or explicit confirmation; returns (host, extra_env)."""
    if is_loopback_host(host):
        return host, {}
    env = os.environ if env is None else env
    if env.get("COLI_API_KEY") or env.get("COLI_ALLOW_INSECURE_BIND") == "1":
        return host, {}
    if not ui.interactive:
        return host, {}
    ui.say(f"\n  note: colibri requires authentication when listening beyond localhost ({host}).")
    ui.say("  Enter an API key (recommended), or leave blank to choose unauthenticated access.")
    while True:
        key = ui.ask("  COLI_API_KEY [Enter = none]:", "")
        if key:
            return host, {"COLI_API_KEY": key}
        if ui.confirm(f"  Allow unauthenticated access on {host}? (sets COLI_ALLOW_INSECURE_BIND=1)", False):
            ui.say(f"  warning: anyone reachable via {host} can use colibri without a key.")
            return host, {"COLI_ALLOW_INSECURE_BIND": "1"}
        ui.say(f"  keeping localhost ({DEFAULT_HOST}) instead of {host}.")
        return DEFAULT_HOST, {}


def models_root_for(entry, explicit=None):
    """Where the model goes: --dir, else ~/colibri-models; on Windows a fixed
    drive with room when the home drive has none."""
    if explicit:
        return os.path.abspath(os.path.expanduser(explicit))
    root = default_models_root()
    need = entry.disk_gb * GB * 1.02 + 2 * GB if entry else 0
    free = setup_hw.disk_free(root)
    if sys.platform == "win32" and entry and free is not None and free < need:
        for drive in setup_hw.windows_fixed_drives():
            candidate = os.path.join(drive, "colibri-models")
            if (setup_hw.disk_free(drive) or 0) >= need:
                return candidate
    return root


def download_model(ui, entry, model_dir, *, via_windows="auto", verify=True, extra_dirs=()):
    """List, check space, pick the transport, download with progress. Shards already
    whole in extra_dirs (a model split across drives) are neither counted as missing
    nor fetched again."""
    token = setup_download.hf_token()
    # said before the first request, so a network that does not answer is not a blank
    # screen (#2970)
    ui.say(f"  listing the files on {urllib.parse.urlsplit(setup_download.endpoint()).hostname}")
    files = setup_download.list_repo_files(entry.repo, entry.revision, include=entry.include,
                                           exclude=entry.exclude, token=token)
    if not files:
        raise SetupError(f"{entry.repo}: the repository lists no files")
    total = sum(f["size"] for f in files)
    have = setup_download.bytes_present(model_dir, files, extra_dirs) if os.path.isdir(model_dir) else 0
    free = setup_hw.disk_free(model_dir)
    if free is not None and free < (total - have) + 1 * GB:
        raise SetupError(f"{model_dir}: {(total - have) / GB:.0f} GB still to download, "
                         f"{free / GB:.0f} GB free. Free some space or pass --dir.")
    curl = None
    # The probe costs about 15 s: worth it only when the download takes longer
    # than that at a good speed.
    if setup_hw.is_wsl() and via_windows != "no" and (via_windows == "yes" or total - have > 2 * GB):
        curl = _maybe_windows_transport(ui, entry, files, token, via_windows)
    if have:
        ui.say(f"  resuming: {human_size(have)} of {human_size(total)} already here")
    started = time.time()
    # (time, bytes received this run). `done` counts everything on disk, so the
    # percentage stays the fraction of the model that is here. Speed uses
    # `fresh` only: a resume checks the files already present before any new
    # bytes arrive, and those bytes are not transfer speed. While that check
    # reports fresh == 0 the window slides forward, so its time is not part of
    # the rate either.
    samples = [(started, 0)]
    window = 10.0

    def progress(event):
        now = time.time()
        fresh = max(0, event.get("fresh", 0))
        if fresh < samples[-1][1]:
            samples[:] = [(now, fresh)]
        elif fresh == 0:
            samples[:] = [(now, 0)]
        else:
            samples.append((now, fresh))
            cutoff = now - window
            while len(samples) > 2 and samples[1][0] <= cutoff:
                samples.pop(0)
        span = samples[-1][0] - samples[0][0]
        gained = samples[-1][1] - samples[0][1]
        rate = gained / span if span >= 0.5 and gained > 0 else 0.0
        eta = (event["total"] - event["done"]) / rate if rate > 0 else None
        pct = 100.0 * event["done"] / event["total"] if event["total"] else 100.0
        width = 24
        filled = int(width * pct / 100)
        ui.progress(f"  [{'#' * filled}{'.' * (width - filled)}] {pct:5.1f}%  "
                    f"{human_size(event['done'])}/{human_size(event['total'])}  "
                    f"{setup_download.human_rate(rate)}  {_fmt_eta(eta)} left")
        write_state_throttled("download", model=entry.id, file=event["file"], done=event["done"],
                              total=event["total"], rate=rate, eta_seconds=eta, model_dir=model_dir)

    write_state("download", model=entry.id, done=have, total=total, model_dir=model_dir)
    setup_download.download_repo(entry.repo, entry.revision, model_dir, files, token=token,
                                 progress=progress, curl=curl, verify=verify, extra_dirs=extra_dirs,
                                 notify=lambda text: ui.say(f"  {text}"))
    ui.progress(f"  [{'#' * 24}] 100.0%  {human_size(total)}  done", force=True)
    ui.say("")
    return total


_STATE_LAST = {"t": 0.0}


def write_state_throttled(phase, **fields):
    now = time.time()
    if now - _STATE_LAST["t"] >= 1.0:
        _STATE_LAST["t"] = now
        write_state(phase, **fields)


def _maybe_windows_transport(ui, entry, files, token, via_windows):
    curl = setup_download.windows_curl()
    if not curl:
        if via_windows == "yes":
            ui.say("  curl.exe was not found on the Windows side; downloading from WSL")
        return None
    biggest = max(files, key=lambda f: f["size"])
    url = setup_download.file_url(entry.repo, entry.revision, biggest["path"])
    if via_windows == "yes":
        ui.say("  downloading through Windows (curl.exe), as requested")
        return curl
    ui.say("  WSL: measuring the download speed from Linux and from Windows (about 15 s)...")
    linux = setup_download.probe_throughput(url, token=token)
    windows = setup_download.probe_throughput_windows(url, curl, token=token)
    ui.say(f"    from WSL: {setup_download.human_rate(linux)}   "
           f"from Windows: {setup_download.human_rate(windows)}")
    if windows and (not linux or windows > 2 * linux):
        ui.say("    WSL's own network is much slower here (a known WSL issue; on one machine "
               "63 KB/s against 3.3 MB/s from Windows).")
        if ui.confirm("  Download through Windows (curl.exe) into the same folder?", True):
            return curl
    return None


def run_post_install(entry, launcher_dir, model_dir, ui):
    """The catalog's post-download steps: (tool under tools/, file it creates).
    A step whose file is already there is done."""
    for tool, creates in (entry.post_install if entry else ()):
        if os.path.exists(os.path.join(model_dir, creates)):
            continue
        script = os.path.join(launcher_dir, "tools", f"{tool}.py")
        ui.say(f"  writing {creates} (tools/{tool}.py)")
        result = subprocess.run([sys.executable, script, model_dir], capture_output=True,
                                encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
        if result.returncode != 0 or not os.path.exists(os.path.join(model_dir, creates)):
            raise SetupError(f"tools/{tool}.py failed: {(result.stderr or result.stdout).strip()[-400:]}")


def plan_summary(model_dir, ctx=0, gpus=None):
    """The real planner on the downloaded files: (one line, warnings). `gpus`: the cards the
    run will use when the configuration names them (the SYCL backend's --gpu numbers)."""
    kwargs = {"context": ctx} if ctx else {}
    if gpus and gpus != "auto":
        kwargs["gpu_indices"] = [int(n) for n in gpus.split(",")]
    try:
        from resource_plan import build_plan
        plan = build_plan(model_dir, **kwargs)
    except Exception as error:  # the plan is advice here; `coli plan` reports it fully
        return f"plan not available ({error})", []
    ram = plan["tiers"]["ram"]
    line = (f"dense part {ram['dense_bytes'] / GB:.1f} GB in RAM, expert cache "
            f"{ram['expert_cache_bytes'] / GB:.1f} GB ({ram['cache_slots_per_layer']} per layer), "
            f"projected hit rate {100 * plan.get('projected_hit_rate', 0):.0f}%")
    return line, list(plan.get("warnings") or [])


def describe_existing(cfg):
    model = cfg.get("model") or {}
    return f"{model.get('name') or cfg.get('family')} in {cfg.get('model_dir')} ({cfg.get('backend')})"


def gpu_now_buildable(cfg, tc=None):
    """True when the last setup ran on the CPU for want of a GPU package and
    that package is here now. Looks at the toolchain only: no hardware probe,
    so a plain rerun stays a fast start."""
    pending = cfg.get("gpu_pending") or []
    if not pending or cfg.get("backend") != "cpu":
        return False
    tc = tc or toolchain()
    for kind in pending:
        if not tc.get(f"can_build_{kind}"):
            continue
        if kind == "sycl":
            # the compiler is here; the runtime, ocloc and the cards' render nodes too (the
            # cards the last setup kept: no hardware probe here)
            cards = sycl_cards(cfg.get("intel"), cfg.get("gpus") or "auto")
            needs, groups = setup_sycl.needs_for(
                [dict(card, render_access=os.access(card["render_node"], os.R_OK | os.W_OK))
                 if card.get("render_node") else card for card in cards], tc)
            if not cards or needs or groups:
                continue
            return True
        if kind == "cuda":
            # A toolkit is here, but it has to build for the cards the last
            # setup found (kept in the configuration: no hardware probe here).
            try:
                family = family_by_id(cfg.get("family"))
            except Exception:
                continue
            if cuda_problem(cfg.get("nvidia") or [], family, tc) is not None:
                continue
        return True
    return False


def cuda_unused(cfg):
    """Why a saved run configuration that is not on CUDA should be, or None. The
    backend was the setup's own choice (requested auto), the setup found NVIDIA cards
    this engine's CUDA path runs on, and the configured engine runs CUDA now: the
    release's windows-x86_64-cuda.zip unpacked beside it, or a CUDA build put in its
    place. The saved choice kept COLI_VULKAN=1 and ran Vulkan on such a box without a
    word (#2091). Looks at the configuration and the engine file only: no hardware
    probe, so a plain rerun stays a fast start."""
    if cfg.get("backend") == "cuda" or (cfg.get("requested_backend") or "auto") != "auto":
        return None
    cards = cfg.get("nvidia") or []
    engine = cfg.get("engine") or ""
    try:
        family = family_by_id(cfg.get("family"))
    except Exception:
        return None
    if not cards or not os.path.isfile(engine) or \
            not prebuilt_runs(family, "cuda", os.path.dirname(engine)):
        return None
    sms = [setup_hw.compute_cap_sm(card.get("compute_cap")) for card in cards]
    if host_os() == "win32":
        if family.id not in WINDOWS_CUDA_ENGINES or sms[0] is None or sms[0] < WINDOWS_CUDA_FLOOR:
            return None
        where = f"{windows_cuda_dll(family.id)} beside the engine"
    else:
        floor = CUDA_ENGINES.get(family.id, {}).get("min_compute")
        if family.id not in CUDA_ENGINES or any(floor and sm is not None and sm < floor for sm in sms):
            return None
        where = "a CUDA build of the engine"
    card = cards[0]
    detail = f" (compute {card['compute_cap']})" if card.get("compute_cap") else ""
    return f"{nvidia_name(card)}{detail} with {where}"


def use_cuda(cfg, reason, out=print):
    """The run configuration moved to CUDA (cuda_unused) and saved: same engine and
    launcher, without the variables run_environment set for Vulkan, with the GPU's
    arguments (launcher_args). Returns it."""
    family = family_by_id(cfg["family"])
    vulkan = set(run_environment("vulkan", cfg["engine"], family,
                                 {"gpu": {"vulkan_icd": "-"}, "cpu": {"physical_cores": 1}}))
    vulkan.add("COLI_VK_SHADERS")
    env = {k: v for k, v in (cfg.get("env") or {}).items() if k not in vulkan}
    args = list(cfg.get("args") or [])
    if "--gpu" not in args:
        args += ["--gpu", "auto"]
    if "--auto-tier" not in args:
        args.append("--auto-tier")
    out(f"CUDA from now on: {reason}; the last setup saved {USING.get(cfg.get('backend'), cfg.get('backend'))}.")
    return save_config(dict(cfg, backend="cuda", gpu=cfg["nvidia"][0].get("name"), env=env,
                            args=args, gpu_pending=[]))


def release_cuda_missing(cfg):
    """The release tag whose CUDA backend the configured engine is missing, or None:
    the engine is the Windows release's (fetch_release_archive, in runtime/colibri-<tag>)
    without coli_cuda.dll, on a card that backend runs on, with the backend left to the
    setup, and that release's package has this engine (release_cuda_lacks). A setup from
    before the backend came with the release left it so (#2091)."""
    if host_os() != "win32" or cfg.get("backend") == "cuda" or \
            (cfg.get("requested_backend") or "auto") != "auto":
        return None
    folder = os.path.dirname(os.path.abspath(cfg.get("engine") or ""))
    tag = os.path.basename(folder)[len("colibri-"):]
    if (os.path.dirname(folder) != os.path.abspath(os.path.join(setup_home(), "runtime"))
            or not os.path.basename(folder).startswith("colibri-") or cfg.get("no_release_cuda") == tag
            or os.path.isfile(os.path.join(folder, "coli_cuda.dll"))):
        return None
    cards = cfg.get("nvidia") or []
    sm = setup_hw.compute_cap_sm(cards[0].get("compute_cap")) if cards else None
    if cfg.get("family") not in WINDOWS_CUDA_ENGINES or release_cuda_lacks(cfg.get("family"), tag) \
            or sm is None or sm < WINDOWS_CUDA_FLOOR:
        return None
    return tag


def add_release_cuda(cfg, tag, out=print):
    """The CUDA backend fetched beside a configured release engine (release_cuda_missing),
    for cuda_unused to take. A release that has none is noted in the configuration and
    not asked again; one that cannot be reached now is asked again at the next setup."""
    out(f"Release {tag} has a CUDA backend for the NVIDIA card: fetching it.")
    try:
        if fetch_release_cuda(os.path.dirname(cfg["engine"]), tag, out=out):
            return cfg
        out(f"  release {tag} has no {RELEASE_CUDA_WIN32}: keeping {USING.get(cfg.get('backend'), 'Vulkan')}")
        return save_config(dict(cfg, no_release_cuda=tag))
    except SetupError as error:
        out(f"  {error}; the next setup tries again")
    return cfg


def split_dirs_name(family_id):
    """The variable the family's engine reads extra shard folders from, or ""."""
    try:
        return family_by_id(family_id).split_dirs_env
    except Exception:
        return ""


def extra_shard_dirs(family_id, saved_env=None):
    """The folders besides model_dir the engine will read shards from (a model split
    across drives): its family's split variable as start_server hands it over, the
    environment's value over the saved configuration's. Before, the launcher looked
    in model_dir only: shards moved to a second drive with K3_DIRS made `coli start`
    refuse a working setup, `coli status` call it unfinished, and a rerun of
    `coli setup` would have downloaded them again (#2091)."""
    name = split_dirs_name(family_id)
    if not name:
        return []
    value = os.environ.get(name)
    if value is None:
        value = (saved_env or {}).get(name, "")
    return setup_download.split_dirs(value)


def remember_split_dirs(cfg, out=print):
    """The split variable set in this environment, kept in the run configuration, so
    `coli start` from any shell reads the same folders. Returns the configuration
    (saved when it changed)."""
    name = split_dirs_name(cfg.get("family"))
    value = os.environ.get(name) if name else None
    if not value or (cfg.get("env") or {}).get(name) == value:
        return cfg
    out(f"  shards also read from: {', '.join(setup_download.split_dirs(value))} ({name}, kept for coli start)")
    return save_config(dict(cfg, env=dict(cfg.get("env") or {}, **{name: value})))


def config_ready(cfg):
    if not cfg or cfg.get("status") != "ready":
        return False
    if not os.path.isdir(cfg.get("model_dir") or ""):
        return False
    model = cfg.get("model") or {}
    if model.get("repo") and not setup_download.is_complete(
            cfg["model_dir"], extra_shard_dirs(cfg.get("family"), cfg.get("env"))):
        return False
    try:
        entry = setup_catalog.by_id(model["id"]) if model.get("id") else None
    except KeyError:
        entry = None  # a local folder or a catalog entry no longer listed
    if entry and any(not os.path.isfile(os.path.join(cfg["model_dir"], creates))
                     for _, creates in entry.post_install):
        return False
    return os.path.isfile(cfg.get("engine") or "") and os.path.isfile(cfg.get("launcher") or "")


def offer_sycl_install(ui, a, decision, hw, family, tc, requested, failed=(), gpus="auto"):
    """The SYCL path's install step (choose_backend's "sycl_install"): what the Intel card still
    needs here, the packages, the repository they come from and the exact commands, then those
    commands run (setup_sycl.run_install: each printed first and logged in logs/install-sycl.log)
    only after a yes at the terminal, or with --install. --yes alone, --json and the MCP never
    install anything system-wide. Returns (decision, tc, hw): after an install that worked, the
    toolchain and the cards read again and the backend chosen again; otherwise the commands as a
    missing item and the setup going on down the chain, without asking again whether to continue
    on the CPU. An explicit --backend sycl stops instead."""
    offer = decision.get("sycl_install")
    if not offer:
        return decision, tc, hw
    plan = offer["plan"]
    log = log_path("install-sycl")
    cards = ", ".join(f"{intel_name(card)}, card {card.get('index')}" for card in offer["cards"])
    ui.say(f"\nThe SYCL backend runs {family.display_name} on the Intel card ({cards}). "
           "This machine still needs:")
    for line in setup_sycl.describe_plan(plan, log):
        ui.say(line)
    install = False
    if not plan["steps"]:
        ui.say("  The setup cannot install these itself.")
    elif getattr(a, "json", False):
        pass        # nobody to say yes: --json and the MCP never install
    elif getattr(a, "install", False):
        install = True
        ui.say("  --install: installing them now.")
    elif ui.interactive:
        install = ui.confirm("  Install them now?", False)
    else:
        ui.say("  Not installed: --yes alone changes nothing on the system (--install installs them).")
    if install and not setup_sycl.can_run_steps():
        ui.say("  sudo is not available here: run the commands as root, then rerun `coli setup`.")
        install = False
    if install:
        write_state("install", backend="sycl")
        ok, step = setup_sycl.run_install(plan, log, ui.say)
        if ok:
            tc = toolchain()
            hw = dict(hw, gpu=dict(hw.get("gpu") or {}, intel=setup_hw.detect_intel()))
            again = choose_backend(hw, family, tc, requested, exclude=tuple(failed), gpus=gpus)
            if not again.get("sycl_install"):
                ui.say(f"  installed (log: {log})")
                return again, tc, hw
            left = again["sycl_install"]
            if not left["needs"] and plan["relogin"]:
                ui.say("  installed; the Intel card's group counts from your next login.")
                plan = dict(left["plan"], steps=[], manual=[], relogin=True)
            else:
                ui.say(f"  installed, but the SYCL backend still lacks: "
                       f"{', '.join(setup_sycl.NEED_WHAT[need] for need in left['needs'])} (log: {log})")
                plan = left["plan"]
            decision = again
        else:
            ui.say(f"  the install stopped at: {step['show']} (log: {log})")
    hint = sycl_hint(plan)
    if requested == "sycl":
        raise SetupError(f"the SYCL backend needs what is listed above: {hint}")
    decision = dict(decision, missing=list(decision["missing"]) + [("sycl", hint)], asked=True)
    decision.pop("sycl_install", None)
    return decision, tc, hw


def cmd_setup(a, ui=None):
    if a.port is not None and not 1 <= a.port <= 65535:
        raise SetupError("port must be from 1 to 65535; "
                         "rerun `coli setup --port PORT`")
    interactive = sys.stdin.isatty() and not a.yes and not a.json
    ui = ui or UI(interactive, quiet=a.json)
    ui.say("colibri setup\n")
    cfg = load_config()
    picking = bool(a.pick or a.model_dir or a.reconfigure)
    requested_ctx = getattr(a, "ctx", None)

    if a.list:
        hw = setup_hw.detect(models_root_for(None, a.dir))
        rows = _recommend_for(hw, a.dir, "cpu" if a.no_gpu else (a.backend or "auto"))
        if a.json:
            print(json.dumps([setup_catalog.as_dict(r) for r in rows], indent=2))
        else:
            for row in rows:
                entry = row["entry"]
                mark = "*" if row["recommended"] else " "
                est = row.get("est")
                speed = f"~{est['tok_s']:g} tok/s {BACKEND_NAME[est['backend']]}" if est else row["status"]
                ui.say(f" {mark} {entry.id:<26} {entry.disk_gb:>7.0f} GB  {speed:<20} "
                       f"{est['where'] if est else row['reason']}")
        return 0

    write_state("starting")
    overriding = bool(a.backend or a.no_gpu or a.host is not None or a.port is not None
                      or getattr(a, "gpu", None) or getattr(a, "install", False))
    if cfg and not picking and not overriding and config_ready(cfg):
        cfg = remember_split_dirs(cfg, out=ui.say)
        tag = release_cuda_missing(cfg)
        if tag:
            cfg = add_release_cuda(cfg, tag, out=ui.say)
        reason = cuda_unused(cfg)
        if reason:
            cfg = use_cuda(cfg, reason, out=ui.say)
        if gpu_now_buildable(cfg):
            ui.say("The GPU packages are installed now: rebuilding the engine for the GPU.\n")
        else:
            ui.say(f"Already set up: {describe_existing(cfg)}")
            try:
                seeded = setup_catalog.by_id((cfg.get("model") or {}).get("id"))
            except KeyError:
                seeded = None      # a model given by folder: no catalog entry, no profile
            seed_expert_profile(seeded, cfg.get("model_dir"), out=ui.say)
            if requested_ctx is not None:
                check_ctx(requested_ctx, family_by_id(cfg.get("family")))
                args = list(cfg["args"])
                if "--ctx" in args:
                    index = args.index("--ctx")
                    del args[index:index + 2]
                if requested_ctx:
                    args += ["--ctx", str(requested_ctx)]
                cfg = dict(cfg, args=args, ctx=requested_ctx)
                save_config(cfg)
                ui.say(f"  context: {requested_ctx or 'automatic'} from now on")
            refresh_configured(cfg, out=ui.say)
            write_state("ready", model=(cfg.get("model") or {}).get("id"),
                        model_dir=cfg["model_dir"])
            return _finish(ui, cfg, a)
    # A setup that stopped half way (pending), or a finished one whose engine or
    # files went missing (ready, but not runnable): continue with the same choice.
    resume = cfg if (cfg and cfg.get("status") in ("pending", "ready") and not picking) else None
    ctx = requested_ctx if requested_ctx is not None else saved_ctx(resume)

    ui.say("Your machine")
    probe_root = models_root_for(None, a.dir or (resume or {}).get("models_root"))
    hw = setup_hw.detect(probe_root)
    ui.say(setup_hw.format_report(hw))
    ui.say("")
    if (hw["memory"].get("total") or 0) and hw["memory"].get("available") and \
            hw["memory"]["available"] < 0.6 * hw["memory"]["total"]:
        ui.say(f"  note: only {hw['memory']['available'] / GB:.1f} GB of RAM is free right now; "
               "closing other programs gives the model more room.\n")

    entry = None
    resume_dir = None
    if resume and not (resume.get("model") or {}).get("id"):
        resume_dir = resume.get("model_dir")
    if a.model_dir or resume_dir:
        model_dir = os.path.abspath(os.path.expanduser(a.model_dir or resume_dir))
        from family_registry import resolve_model
        try:
            family = resolve_model(model_dir).descriptor
        except Exception as error:
            raise SetupError(f"{model_dir}: not a model colibri recognises ({error})")
    else:
        if resume and resume.get("model", {}).get("id"):
            try:
                entry = setup_catalog.by_id(resume["model"]["id"])
            except KeyError:
                raise SetupError(f"the model of the last setup ({resume['model']['id']}) is not in "
                                 "the catalog any more: run `coli setup --reconfigure`")
            ui.say(f"Resuming the setup of {entry.name}.")
        else:
            import model_fit
            fit = machine_fit(hw, models_root_for(None, a.dir))
            ui.say(f"Measured: {model_fit.describe(fit)}\n")
            rows = _recommend_for(hw, a.dir, "cpu" if a.no_gpu else (a.backend or "auto"), fit=fit)
            entry = choose_model(ui, rows, wanted=a.pick, show_all=a.all)
        family = family_by_id(entry.family)
        root = models_root_for(entry, a.dir) if not resume else os.path.dirname(resume["model_dir"])
        model_dir = resume["model_dir"] if resume else os.path.join(root, entry.id)
        for warning in setup_hw.path_warnings(model_dir, hw["os"].get("wsl")):
            ui.say(f"  warning: {warning}")
            if not ui.confirm("  Use this folder anyway?", False if ui.interactive else True):
                raise SetupError("pass --dir with a folder on the Linux disk")
        ui.say(f"\nModel: {entry.name} ({entry.repo}) -> {model_dir}")

    check_ctx(ctx, family)
    if a.host is not None:
        host = a.host
    elif resume and resume.get("host"):
        host = resume["host"]
    elif ui.interactive:
        host = choose_host(ui, default=DEFAULT_HOST)
    else:
        host = DEFAULT_HOST
    resume_env = (resume or {}).get("env") or {}
    host_env = {}
    if not is_loopback_host(host):
        host, host_env = choose_bind_auth(ui, host, env={**resume_env, **os.environ})
        if not host_env:
            for k in ("COLI_API_KEY", "COLI_ALLOW_INSECURE_BIND"):
                if k in resume_env:
                    host_env[k] = resume_env[k]
    port = int(a.port or (resume or {}).get("port") or DEFAULT_PORT)
    requested = "cpu" if a.no_gpu else (a.backend or (resume or {}).get("requested_backend") or "auto")
    # the Intel cards the SYCL backend runs on and the Level Zero checks test: --gpu, else
    # COLI_GPUS (when it names cards), else the last run's choice, else auto
    gpus = parse_gpus(getattr(a, "gpu", None)) if getattr(a, "gpu", None) else None
    if gpus is None and os.environ.get("COLI_GPUS"):
        try:
            gpus = parse_gpus(os.environ["COLI_GPUS"])
        except SetupError:
            gpus = None
    gpus = gpus or (resume or {}).get("gpus") or "auto"
    pending = {"status": "pending", "model": {"id": entry.id if entry else None,
                                              "name": entry.name if entry else family.display_name,
                                              "repo": entry.repo if entry else None,
                                              "revision": entry.revision if entry else None},
               "model_dir": model_dir, "models_root": os.path.dirname(model_dir),
               "family": family.id, "host": host, "port": port, "requested_backend": requested,
               "ctx": ctx, "gpus": gpus}
    if not resume or picking:
        save_config(pending)
    elif requested_ctx is not None:
        save_config(dict(resume, status="pending", ctx=ctx))

    if setup_components.active():   # a terminal bundle: the release's engine package, nothing built
        engine_info, decision = engine_from_package(ui, family, hw, requested)
        failed, tc = [], None
    else:
        engine_info, decision, failed, tc = None, None, [], toolchain()
    # A build that failed in the run this one resumes is not tried again; a new
    # choice (another model, --reconfigure, --backend) starts clean.
    if engine_info is None:
        failed = [] if (a.backend or a.no_gpu or picking or not resume) else \
            [b for b in (resume.get("failed_builds") or []) if b in ("cuda", "vulkan", "sycl")]
        decision = choose_backend(hw, family, tc, requested, exclude=tuple(failed), gpus=gpus)
        decision, tc, hw = offer_sycl_install(ui, a, decision, hw, family, tc, requested, failed, gpus)
        if failed:
            decision["reason"] = (f"the {BACKEND_NAME[failed[-1]]} build failed in the last run "
                                  f"(log: {log_path(build_log_name(failed[-1]))}): "
                                  f"using {USING[decision['backend']]}")
        ui.say(f"\nEngine: {family.engine_artifact} with {_backend_label(decision)} "
               f"({decision['reason']})")
        for note in decision.get("notes") or []:
            ui.say(f"  {note}")
        for kind, hint in decision["missing"]:
            ui.say(missing_line(kind, hint))
    if decision.get("asked"):
        pass        # the user answered the install question already: on down the chain
    elif engine_info is None and decision["missing"] and ui.interactive and decision["backend"] == "cpu":
        if not ui.confirm("  Continue on the CPU for now (rerun after installing to switch)?", True):
            raise SetupError("stopped so you can install the GPU packages; rerun afterwards")
    elif engine_info is None and decision.get("gpu_unused") and ui.interactive and decision["backend"] == "cpu":
        # nothing to install would change it: ask before the download, not after (#2846)
        if not ui.confirm(f"  Continue with {family.display_name} on the CPU?", True):
            raise SetupError("stopped before the download; `coli setup --reconfigure` "
                             "picks another model")
    if engine_info is None:
        engine_info, decision, failed = resolve_with_fallback(ui, family, entry, decision, tc, hw,
                                                              requested, failed, gpus)
    if failed:
        current = load_config()
        if current:
            save_config(dict(current, failed_builds=failed))
    engine_info["gpu"] = decision.get("gpu") if engine_info["backend"] != "cpu" else None
    ui.say(f"  engine ready: {engine_info['engine']} ({engine_info['backend']}, {engine_info['source']})")

    if entry is not None:
        extra = extra_shard_dirs(family.id, (resume or {}).get("env"))
        if setup_download.is_complete(model_dir, extra):
            ui.say("\nDownload: already complete")
        else:
            ui.say(f"\nDownload: {entry.repo} ({human_size(entry.disk_gb * GB)}); safe to "
                   "interrupt, rerun to continue")
            download_model(ui, entry, model_dir, via_windows=a.via_windows, verify=not a.no_verify,
                           extra_dirs=extra)
        run_post_install(entry, engine_info["launcher_dir"], model_dir, ui)
        seed_expert_profile(entry, model_dir, out=ui.say)

    sycl_run = engine_info["backend"] == "sycl"
    if sycl_run:
        # the planner lists the cards with coli-sycl-list, which loads libsycl: the oneAPI
        # library folders this configuration will keep, in front of this process's path as
        # every later `coli` command puts them (setup_sycl.apply_saved_runtime)
        setup_sycl.apply_saved_runtime(os.environ, {"sycl_lib_dirs": list(tc.get("sycl_lib_dirs") or [])})
    line, warnings = plan_summary(model_dir, ctx, gpus if sycl_run else None)
    ui.say(f"\nPlan: {line}")
    for warning in warnings:
        ui.say(f"  plan warning: {warning}")

    cfg = make_config(model_dir=model_dir, family=family, entry=entry, engine_info=engine_info,
                      hw=hw, host=host, port=port, ctx=ctx, tc=tc, gpus=gpus)
    if host_env:
        cfg["env"].update(host_env)
    cfg["requested_backend"] = requested
    # A GPU this setup found but could not build for: a rerun checks whether
    # the packages arrived and rebuilds (gpu_now_buildable).
    cfg["gpu_pending"] = ([kind for kind, _hint in decision["missing"]]
                          if engine_info["backend"] == "cpu" and requested == "auto" else [])
    # The cards a pending CUDA build has to serve: a rerun checks the toolkit
    # against them without probing the hardware again.
    cfg["nvidia"] = [{"name": card.get("name"), "compute_cap": card.get("compute_cap")}
                     for card in (hw.get("gpu") or {}).get("nvidia") or []]
    # the Intel cards, for the same: a rerun rebuilds the SYCL engine for their families and
    # checks their render nodes without the PCI probe
    cfg["intel"] = [{key: card.get(key) for key in ("index", "name", "family", "pci_address", "device_id",
                                                    "driver", "render_node", "integrated")}
                    for card in (hw.get("gpu") or {}).get("intel") or []]
    cfg["failed_builds"] = failed
    measured = (resume or {}).get("measured") if (resume or {}).get("engine") == cfg["engine"] and \
        (resume or {}).get("model_dir") == model_dir else None
    if decision.get("candidates") and len(decision["candidates"]) > 1 and not getattr(a, "no_measure", False):
        if measured and all(b in measured for b in decision["candidates"]):
            fastest = max(decision["candidates"], key=lambda b: measured.get(b) or 0)
            ui.say(f"\nMeasured before: {', '.join(f'{USING[b]} {measured.get(b) or 0:g} tok/s' for b in decision['candidates'])}; "
                   f"using {USING[fastest]}")
            cfg.update(backend=fastest, env=run_environment(fastest, cfg["engine"], family, hw),
                       args=launcher_args(fastest, model_dir, host, port, ctx, family), measured=measured)
            if fastest == "cpu":
                cfg["env"]["COLI_CUDA"] = "0"
                cfg["gpu"] = None
            else:
                cfg["gpu"] = cfg.get("gpu") or ((hw.get("gpu") or {}).get("vulkan") or {}).get("name")
        else:
            cfg = measure_backends(ui, cfg, decision["candidates"], family, hw, ctx)
    # the shard folders of a split model: the last run's, unless this environment names others
    split = split_dirs_name(family.id)
    if split and ((resume or {}).get("env") or {}).get(split):
        cfg["env"].setdefault(split, resume["env"][split])
    if engine_info["backend"] == "sycl":
        # The Level Zero checks before the configuration is ready: a failure stops here, the
        # configuration stays pending, and a rerun checks again.
        ui.say("\nLevel Zero checks on the Intel card (the SYCL backend)")
        write_state("check", backend="sycl")
        rows = run_sycl_checks(cfg, out=ui.say)
        failed_row = setup_sycl.checks_failed(rows)
        if failed_row:
            raise SetupError(f"the Intel card did not pass the Level Zero check {failed_row['id']}: "
                             f"{failed_row['summary']} (log: {log_path('check-sycl')})")
        ui.say("  The Intel card is working as expected.")
    cfg = save_config(cfg)
    cfg = remember_split_dirs(cfg, out=ui.say)
    write_state("ready", model=cfg["model"].get("id"), model_dir=model_dir)
    ui.say(f"\nSaved the run configuration: {config_path()}")
    ui.say(f"  same as: {equivalent_command(cfg)}")
    return _finish(ui, cfg, a)


def machine_fit(hw, root):
    """The machine as model_fit's estimates read it: setup_hw's report, the RAM's bandwidth and the
    cores' vector work measured now (about three seconds), the cards' from the CUDA driver, the
    disk under `root`."""
    import model_fit
    probe = setup_hw._probe_cuda_child() if (hw.get("gpu") or {}).get("nvidia") else None
    return model_fit.machine_from_hw(
        hw, model_fit.measure_ram_bandwidth(avail_bytes=(hw.get("memory") or {}).get("available")),
        model_fit.disk_kind(root), (probe or {}).get("devices"), model_fit.measure_cpu_gbs())


def _recommend_for(hw, explicit_dir, requested="auto", tc=None, fit=None):
    """The catalog for this machine: each model with its estimated speed on the backend the
    setup would give its engine here (choose_backend), the best one marked."""
    root = models_root_for(None, explicit_dir)
    free = setup_hw.disk_free(root)
    downloaded = {}
    for entry in setup_catalog.catalog():
        manifest = setup_download.read_manifest(os.path.join(root, entry.id))
        if manifest:
            downloaded[entry.id] = setup_download.bytes_present(os.path.join(root, entry.id),
                                                                manifest.get("files", []),
                                                                extra_shard_dirs(entry.family))
    if fit is None:
        fit = machine_fit(hw, root)
    tc = tc if tc is not None else toolchain()
    backends = {}
    for family_id in {e.family for e in setup_catalog.catalog()}:
        try:
            backends[family_id] = choose_backend(hw, family_by_id(family_id), tc, requested)["backend"]
        except Exception:   # a family the registry does not know: the CPU's estimate
            backends[family_id] = "cpu"
    return setup_catalog.recommend(hw["memory"].get("total"), free, os_name=host_os(),
                                   machine=hw["os"].get("machine"), downloaded=downloaded,
                                   fit=fit, backends=backends)


def _finish(ui, cfg, a):
    if a.json:
        result = {"config": cfg, "config_path": config_path()}
        if not a.no_start:
            result["status"] = start_server(cfg, background=True, open_browser=not a.no_browser,
                                            out=lambda *_: None)
            result["config"] = load_config() or cfg
            write_state("started", urls=result["status"]["urls"])
        print(json.dumps(result, indent=2))
        return 0
    if a.no_start:
        ui.say("\nReady. Start it with:  coli start   (stop: coli stop)")
        print_urls(cfg, ui.say)
        return 0
    ui.say("\nStarting colibri")
    if a.background:
        status = start_server(cfg, background=True, open_browser=not a.no_browser, out=ui.say)
        write_state("started", urls=status["urls"])
        ui.say("  stop: coli stop")
        return 0
    return start_server(cfg, background=False, open_browser=not a.no_browser, out=ui.say)


def cmd_start(a):
    cfg = load_config()
    if not cfg or not config_ready(cfg):
        raise SetupError("nothing is set up yet (or the setup did not finish): run `coli setup`")
    say = (lambda *_: None) if getattr(a, "json", False) else print
    reason = cuda_unused(cfg)
    if reason:
        cfg = use_cuda(cfg, reason, out=say)
    refresh_configured(cfg, out=say)
    ui = not getattr(a, "no_ui", False)
    if getattr(a, "json", False):
        print(json.dumps(start_server(cfg, background=True, open_browser=not a.no_browser,
                                      out=lambda *_: None, ui=ui), indent=2))
        return 0
    if a.background:
        start_server(cfg, background=True, open_browser=not a.no_browser, ui=ui)
        print("  stop: coli stop")
        return 0
    return start_server(cfg, background=False, open_browser=not a.no_browser, ui=ui)


def status_report():
    cfg = load_config()
    state = read_state()
    report = {"configured": bool(cfg), "config_path": config_path(), "setup": None,
              "server": None, "install": None}
    if cfg:
        report["setup"] = {"status": cfg.get("status"), "model": cfg.get("model"),
                           "model_dir": cfg.get("model_dir"), "backend": cfg.get("backend"),
                           "engine": cfg.get("engine"), "env": cfg.get("env"),
                           "ready": config_ready(cfg)}
        if cfg.get("port"):
            cfg.setdefault("host", DEFAULT_HOST)
            report["server"] = server_status(cfg)
    if state:
        state = dict(state)
        state["running"] = (_pid_alive(state.get("pid")) and state.get("phase")
                            not in ("ready", "error", "done", "started", "interrupted"))
        report["install"] = state
    return report


def cmd_status(a):
    report = status_report()
    if a.json:
        print(json.dumps(report, indent=2))
        return 0
    if not report["configured"]:
        print("colibri is not set up yet: run `coli setup`")
        return 1
    setup = report["setup"]
    model = setup.get("model") or {}
    print(f"{'model':<10}{model.get('name')}  ({setup.get('model_dir')})")
    print(f"{'engine':<10}{setup.get('engine')}  [{setup.get('backend')}]")
    install = report.get("install") or {}
    if install.get("running") and install.get("phase") == "download" and install.get("total"):
        pct = 100.0 * install.get("done", 0) / install["total"]
        print(f"{'install':<10}downloading {pct:.1f}%  ({install.get('done', 0) / GB:.1f}/"
              f"{install['total'] / GB:.1f} GB, {setup_download.human_rate(install.get('rate'))})")
    elif install.get("running"):
        print(f"{'install':<10}{install.get('phase')}")
    elif not setup.get("ready"):
        print(f"{'install':<10}unfinished"
              + (f" ({install['message']})" if install.get("message") else "")
              + ": run `coli setup` to continue")
    server = report.get("server") or {}
    print(f"{'server':<10}{server.get('state', 'not configured')}"
          + (f" (pid {server['pid']})" if server.get("pid") else ""))
    if server.get("other"):
        print(f"{'':<10}another colibri serves on this port (pid {server['other']['pid']}, "
              f"{server['other']['model']}): a start here moves to the next free port")
    if server:
        for key, label in (("browser", "browser"), ("openai_base_url", "openai"),
                           ("anthropic_base_url", "anthropic")):
            print(f"{label:<10}{server['urls'][key]}")
        if server.get("model_id"):
            print(f"{'model id':<10}{server['model_id']}  (the `model` field for API requests)")
        if server.get("tokens_per_second"):
            print(f"{'speed':<10}{server['tokens_per_second']} tok/s on the last answer "
                  "(prompt time included)")
        launched = (load_config() or {}).get("launch") or {}
        if launched:
            import launch
            print(f"{'launch':<10}{launch.plan_line(launched)}")
            if launched.get("access") in ("lan", "tailscale"):
                for line in launch.access_lines(load_config(), launched, tunnel=False)[:1]:
                    print(f"{'access':<10}{line.strip()}")
            if launched.get("api_key"):
                print(f"{'key':<10}{launched['api_key'][:14]}...  (colibri key prints it)")
    return 0


def cmd_logs(a):
    name = "install" if a.install else "serve"
    path = log_path(name)
    text = tail_file(path, a.lines)
    if not text:
        print(f"no {name} log yet ({path})")
        cfg = load_config() if name == "serve" else None
        try:
            status = server_status(cfg) if cfg and cfg.get("port") else None
        except (OSError, ValueError, KeyError):
            status = None
        if status and status["state"] != "stopped":
            # Started some other way (`coli serve` in a terminal): its output is there.
            print(f"colibri is running ({status['state']}"
                  + (f", pid {status['pid']}" if status.get("pid") else "")
                  + "), started in the foreground: its output is in the terminal that "
                  "started it; `coli start --background` writes it to this log instead")
        return 1
    print(text)
    return 0


def configured_port(default=DEFAULT_PORT):
    cfg = load_config()
    try:
        return int(cfg["port"]) if cfg and cfg.get("port") else default
    except (TypeError, ValueError):
        return default


def run(handler, a):
    """Entry for coli: SetupError ends the command with its message, no traceback."""
    try:
        return handler(a) or 0
    except SetupError as error:
        write_state("error", message=str(error))
        print(f"\nsetup stopped: {error}", file=sys.stderr)
        return 1
    except setup_download.DownloadError as error:
        write_state("error", message=str(error))
        print(f"\ndownload stopped: {error}\nRun the same command again to continue.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        write_state("interrupted")
        print("\ninterrupted. Run the same command again to continue where it stopped.",
              file=sys.stderr)
        return 130


