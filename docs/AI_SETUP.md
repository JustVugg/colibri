# Setting up colibri with an AI coding assistant

This page is written for an AI coding assistant that a user asked to install,
start, check or stop colibri on their machine. Every step is a command with a
machine-readable result. A person can follow it too; the one-step path for
people is `START-HERE.bat` (Windows) or `./start-here.sh` (Linux, macOS), see
[quickstart.md](quickstart.md).

If your client speaks the Model Context Protocol, the same operations are
available as tools: see [MCP_SERVER.md](MCP_SERVER.md).

## Ground rules

- **Ask before downloading.** Models are 19 GB to 1.6 TB. Show the user the
  recommended model, its size and where it will go, and get a yes.
- **Ask before installing system packages.** The setup does not run `sudo`,
  `apt`, `pacman` or `winget` by itself. When it needs a package it prints the
  exact command; show it to the user and run it only with their consent. The
  one place it can install is the SYCL backend's (an Intel card, see
  [When a GPU package is missing](#when-a-gpu-package-is-missing)): it shows
  the packages and commands and runs them only after a yes at its own
  terminal, or with `--install`. Pass `--install` only after the user has seen
  that list and agreed; `--yes` alone never installs anything.
- **Reruns are safe.** Every step is idempotent. If a command stops (network,
  timeout, Ctrl+C), run the same command again: it continues where it stopped.
- **Prefer the Linux disk on WSL.** Never put the model under `/mnt/c` (or any
  `/mnt/<drive>`): the engine streams the model from disk, and that path is
  many times slower. The default, `~/colibri-models`, is right.

## 0. Prerequisites

Python 3.10 or newer and a copy of the repository.

```bash
python3 --version                              # Windows: py -3 --version
git clone https://github.com/JustVugg/colibri  # or use the folder the user already has
cd colibri
```

On Windows run the commands below from PowerShell or cmd in the repository
folder, with `py -3 c\coli` where this page writes `python3 c/coli`. If Python
is missing on Windows, `winget install -e --id Python.Python.3.12 --scope user`
installs it for the current user (ask first).

A C compiler is optional. With one (gcc and make on Linux, Xcode tools on
macOS, MSYS2 UCRT64 on Windows) the engine is built for this machine, with the
GPU when one is usable. Without one, the prebuilt engine from the GitHub
release is used, which runs on the CPU.

## 1. Look at the machine

```bash
python3 c/setup_hw.py --json             # RAM, disk, CPU features, GPUs
python3 c/coli setup --list --json       # every model against this machine
```

`setup_hw.py --json` reports `memory.total` and `memory.available` (bytes),
`disk.free_bytes` for `~/colibri-models` (pass another folder as an argument),
`cpu.features`, `gpu.vulkan` (the Vulkan device the engine would use, with its
`type`, `integrated` or `discrete`, and `budget_bytes` or `device_local_bytes`),
`gpu.vulkan_icd` (a driver manifest found under the home folder, typical on
WSL) and `gpu.nvidia` (from nvidia-smi, each card with its `compute_cap`,
for example `7.0`, or null when nothing reported it).

`setup --list --json` returns one object per model:

| Field | Meaning |
|---|---|
| `id` | what `--model` takes |
| `download_gb` | size of the download |
| `ram_min_gb`, `ram_good_gb` | below the first it does not run; from the second it runs as measured |
| `dense_gb` | the part that always stays in RAM |
| `runs` | `from RAM` (small models) or `streams experts from the SSD` (large ones) |
| `status` | `good`, `tight`, `needs-ram`, `needs-disk` or `unsupported` |
| `fits`, `reason` | whether it can be installed here, and why |
| `recommended` | exactly one model is the default |
| `estimate` | for a text model that fits: `backend` (cuda, vulkan, cpu), `tier` (`gpu` every weight on the card, `hybrid` half on the card and half in RAM, `ram`, `ssd` experts streamed from the disk), `tok_s` the estimated decode speed, `where` in words |

"Fits" means: the dense part, which always stays in RAM, plus a minimum
expert cache fit in RAM, and the download fits on the disk.

Tell the user the recommendation and the alternatives that fit, with their
sizes and estimated speeds. The recommendation is the most capable model whose
estimate reaches 20 tok/s here, a slower one discounted by how far it falls
short; a model that streams from the SSD counts at half its estimate.

## 2. Install

Non-interactive, with the model the user chose:

```bash
python3 c/coli setup --yes --model qwen36-35b --no-start
```

What it does, in order: detects the hardware, picks the engine build (see
[How the engine build is chosen](#how-the-engine-build-is-chosen)), builds or
fetches the engine, downloads the model with resume, runs the planner on the
files, and writes the run configuration. It prints each step.

The download can take hours. If your command runner has a time limit, start
it detached and poll the status instead of waiting:

```bash
# Linux, macOS, WSL
nohup python3 c/coli setup --yes --model qwen36-35b --no-start > colibri-setup.log 2>&1 &
```

```powershell
# Windows
Start-Process -WindowStyle Hidden py -ArgumentList '-3','c\coli','setup','--yes','--model','qwen36-35b','--no-start' `
  -RedirectStandardOutput colibri-setup.log -RedirectStandardError colibri-setup.err
```

Then poll every minute or so:

```bash
python3 c/coli status --json
```

`install.phase` moves through `build`, `download`, `ready` (configured) and
`started` (server launched), with `install` (the SYCL backend's packages, after
a yes) before `build` and `check` (the Level Zero checks on an Intel card)
before `ready`; `error` and `interrupted` end it early, and
`install.running` says whether the install process is still alive. During the
download `install.done` and `install.total` are bytes and `install.rate` is
bytes per second. On `error`, `install.message` says why; fix the cause and
rerun the same setup command.

### The setup options

| Option | Effect |
|---|---|
| `--yes`, `-y` | no questions: the recommendation and every default |
| `--model ID` | the model to install (ids from `--list`) |
| `--model-dir DIR` | use a model already on disk instead of downloading |
| `--dir DIR` | where models are downloaded (default `~/colibri-models`) |
| `--backend auto\|cpu\|vulkan\|cuda\|sycl` | force the engine build (`auto`: see below); `--no-gpu` is `--backend cpu`; `sycl` is the SYCL backend for an Intel card |
| `--gpu CARDS` | the Intel cards the SYCL backend runs on and the Level Zero checks test: `auto` (default; `COLI_GPUS` when it is set) or numbers such as `1` or `0,1`, as `coli-sycl-list` numbers them; kept for `coli start` |
| `--install` | install what the SYCL backend still needs (packages, Intel's oneAPI repository) without asking; every command is printed first and logged. Only with the user's consent |
| `--host H`, `--port N` | where the server listens (default `127.0.0.1:8000`) |
| `--ctx N` | the context the server starts with, kept for `coli start` (default: automatic, from the memory there is); a rerun with `--ctx` on a finished setup changes it, `--ctx 0` restores automatic, and an interrupted setup keeps the choice |
| `--no-start` | stop after writing the configuration |
| `--background` | start the server detached at the end |
| `--no-browser` | do not open a browser tab |
| `--reconfigure` | choose again even if a setup is complete |
| `--list`, `--all` | show the catalog against this machine and exit |
| `--via-windows auto\|yes\|no` | WSL only: download through Windows' `curl.exe` |
| `--no-verify` | skip the checksums of downloaded files |
| `--json` | machine-readable result (implies `--yes` and a background start) |

The configuration starts the server with `--auto-tier`, so the expert cache the
setup's `Plan:` line prints (and a `coli tune` profile) is the one the engine gets:
on CUDA for every model, on Vulkan and the CPU for the families with a fixed default
cache (Qwen3.6, Qwen3.8, Kimi K3, Inkling, DeepSeek V4 and V4.1, MiMo). The GLM
engines and OLMoE size their cache themselves there. A setup written before this
started those families' Vulkan or CPU engine on the default (eight slots a layer for
Qwen3.6), and `coli start` now adds the flag to it.

On a completed setup, explicit `--backend`, `--no-gpu`, `--gpu`, `--install`,
`--host` and `--port` update the saved configuration for the same model. Options left out keep their
saved values.

### How the engine build is chosen

With `--backend auto` (the default):

1. **CUDA**, for an NVIDIA card, when all of these hold:
   - the engine has a CUDA path on Linux: Qwen3.6 (with Qwen3-Coder and
     Qwen3.8-27B), Qwen3.8 Flash Next, GLM-5.2/5.3 (the `colibri` engine; not
     GLM-5.3-Flash), Kimi K3, Inkling, DeepSeek V4 Flash and Mistral 5 Nano;
   - a CUDA toolkit (`nvcc`) is installed;
   - the toolkit builds for every NVIDIA card here. The card's compute
     capability comes from `nvidia-smi` (`gpu.nvidia[].compute_cap` in
     `setup_hw.py --json`, for example `7.0` for a V100). The toolkit's list
     comes from `nvcc --list-gpu-arch`, or from its version for an nvcc too
     old to answer. CUDA 13 dropped Maxwell, Pascal and Volta (compute 5.x to
     7.2), and Blackwell (compute 12.0) needs CUDA 12.8 or newer;
   - the engine's own CUDA code supports the card and the toolkit.
     DeepSeek V4 Flash needs compute 6.0 or newer and CUDA 12.0 or newer, and
     below CUDA 12.8 the setup builds it with `NO_TC=1`. Mistral 5 Nano needs
     compute 7.0 or newer and CUDA 12.0 or newer.
2. **The SYCL backend**, for an Intel card on Linux, when all of these hold:
   - the card is on the PCI list with a kernel driver bound (`xe`, or `i915`
     for a Data Center GPU Max) and this user can open its render node (the
     `render` group). `setup_hw.py --json` lists the cards under
     `gpu.intel[]`, with the family the build compiles for: `bmg` (the Arc
     B-series and Arc Pro B50, B60, B70) or `pvc` (Data Center GPU Max). No
     oneAPI is needed to find them;
   - the engine was measured on the SYCL backend: today Qwen3.6 (with
     Qwen3-Coder and Qwen3.8-27B). The other engines whose link line takes
     the SYCL objects (Qwen3.8 Flash Next, GLM-5.2/5.3, GLM-5.3-Flash, Kimi K3,
     DeepSeek V4.1 Flash, MiMo, Ergo, Qwen-Image) build with `--backend sycl`;
     their chain ops the SYCL backend lacks are empty and they take their
     other path ([sycl.md](sycl.md#what-is-not-ported)). OLMoE, Laya,
     GLiNER2.5-Decide, Inkling and DeepSeek V4 Flash get no SYCL object on
     their link line, and Hy4-Flash calls `coli_cuda_hy4_attention`, which the
     SYCL backend does not define: none of these six links with `SYCL=1`. A card of no family the build knows also needs
     `--backend sycl`, and gets a SPIR-V build (`SYCL_TARGETS=spir64`) the
     driver compiles at first use;
   - the oneAPI DPC++/C++ compiler (`icpx`, on the `PATH`, under
     `/opt/intel/oneapi/compiler/*/bin` or from `ONEAPI_ROOT` / `CMPLR_ROOT`),
     a C++ compiler for its host code, `ocloc`, the Level Zero loader
     (`libze_loader`), the GPU's compute runtime (`libze_intel_gpu`) and hwloc
     are installed. When one is missing the setup offers to install it first
     (below).

   The build is `make <engine> SYCL=1 SYCL_DEVICES=<family>` in oneAPI's
   environment (the setup reads `setvars.sh` for make; nothing to source by
   hand), with `coli-sycl-list` and `sycl/tests/test_sycl_hello` beside the
   engine. An NVIDIA card next to the Intel one keeps CUDA first unless
   `--backend sycl` asks for the Intel card.
3. **Vulkan**, when a Vulkan GPU answered and the Vulkan headers and `glslc`
   are installed. On an integrated GPU, which shares the CPU's RAM, only the
   engines measured faster there (today Qwen3.6, Qwen3-Coder and Qwen3.8)
   use it, unless `--backend vulkan` asks for it.
4. **The CPU** otherwise.

When the toolkit cannot build for the card, the setup does not try. It says
why and what to install, and takes the next backend:

```
Engine: qwen36 with VULKAN (the CUDA 13.0 toolkit cannot build for the Tesla V100-SXM2-16GB (compute 7.0, dropped in CUDA 13): using Vulkan; install a CUDA 12.x toolkit for the CUDA path)
```

With `--backend cuda` the same check stops the setup before any build, with
the same reason. `--backend auto` then takes the next backend.

If a build still fails, the setup prints the end of the log and the log's
path, then moves to the next backend: CUDA, then the SYCL backend, then
Vulkan, then the CPU. With someone at the terminal it asks first; with `--yes`
it goes ahead. A setup resumed later does not retry a backend whose build
failed. A failed CPU build stops the setup. Each backend has its own log,
`logs/build-cuda.log`, `logs/build-sycl.log`, `logs/build-vulkan.log` or
`logs/build-cpu.log`, so the log of the failed build is still there after the
fallback.

### The Level Zero checks (an Intel card)

A setup on the SYCL backend ends with three checks on the cards it will use,
before it saves the configuration as ready. Each runs after the one before
passed and prints a pass line with the card's name:

```
Level Zero checks on the Intel card (the SYCL backend)
  [SYCL] pass: card 1, Intel(R) Arc(TM) Pro B60 Graphics (0000:46:00.0): listed on Level Zero, driver 1.17.39758+21, no device opened
  [SYCL] pass: card 1, Intel(R) Arc(TM) Pro B60 Graphics: a kernel over 4194304 words, copied there and back, bit-exact against the host
  [SYCL] pass: card 1, Intel(R) Arc(TM) Pro B60 Graphics: the engine's first forward, 2 tokens of a greedy answer (log: ...)
  The Intel card is working as expected.
```

1. `coli-sycl-list --json` lists the cards on Level Zero, without opening one,
   at the PCI addresses the setup numbered them by.
2. `sycl/tests/test_sycl_hello` opens each card through the backend, copies a
   buffer there, runs a kernel, copies it back and compares it bit for bit
   with the same arithmetic on the host.
3. The engine itself, started as the configuration starts it on a port of its
   own, writes a short greedy answer (16 tokens at most, for the model the
   server lists): tokens must come out, and its log must name each card as
   one the engine opened (`[SYCL] device N: <name>, ...`). This one is skipped while a
   colibri server runs, since its engine holds the card.

A failure stops the setup with the reason and `logs/check-sycl.log`, which
holds every program's output; the configuration stays pending, and a rerun
checks again. `coli doctor --gpu` (or `--gpu 1`) runs the same checks later
on a SYCL engine, with the model the setup configured when `--model` is not
given, and adds their rows (`gpu.sycl.list`, `gpu.sycl.kernel`,
`gpu.sycl.forward`) to its report.

### When a GPU package is missing

If the machine has a GPU that the build cannot use yet, the setup continues
on the CPU and prints a line like:

```
  to use the GPU through VULKAN, first run:  sudo apt install libvulkan-dev glslc mesa-vulkan-drivers
```

Show that command to the user. If they run it (or let you run it), run
`python3 c/coli setup --yes --no-start` again: the setup remembers that a GPU
was waiting for packages, sees that they are there, rebuilds the engine for
the GPU and rewrites the configuration. The download is not repeated.

An Intel card is the one case where the setup installs, after asking. It
lists what the SYCL backend still needs, the packages, the repository each
comes from (the compiler from Intel's oneAPI repository, with its signing key
and list file; the compute runtime, `ocloc` and hwloc from the distribution)
and the exact commands, with `sudo`:

```
The SYCL backend runs Qwen3.6-35B-A3B on the Intel card (Intel Arc Pro B60, card 1). This machine still needs:
  - the oneAPI DPC++/C++ compiler (icpx): intel-oneapi-compiler-dpcpp-cpp (Intel's oneAPI repository, https://apt.repos.intel.com/oneapi)
  Intel's oneAPI repository is added first: https://apt.repos.intel.com/oneapi, signed with the key at https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB (kept in /usr/share/keyrings/oneapi-archive-keyring.gpg), listed in /etc/apt/sources.list.d/oneAPI.list
  The commands (sudo asks for your password; each is logged in ~/.local/share/colibri/logs/install-sycl.log):
    curl -fsSL https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB | sudo gpg --dearmor --yes -o /usr/share/keyrings/oneapi-archive-keyring.gpg
    echo 'deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main' | sudo tee /etc/apt/sources.list.d/oneAPI.list > /dev/null
    sudo apt-get update
    sudo apt-get install -y intel-oneapi-compiler-dpcpp-cpp
  Install them now? [y/N]
```

- **Yes** (or `--install`): each command is printed as it runs, with its
  output, and logged in `logs/install-sycl.log`; the setup then reads the
  toolchain again and builds for the card. A command that fails stops the
  install; the setup says which and goes on down the chain.
- **No**, or `--yes` without `--install`, or `--json` (and so the MCP
  install tool): nothing is installed. The setup prints the commands as a
  `to use the Intel card with the SYCL backend:` line and goes on with
  Vulkan or the CPU, as for any missing GPU package; a rerun after installing
  them switches to the card. With `--backend sycl` the setup stops instead.

On Debian and Ubuntu the packages are `intel-oneapi-compiler-dpcpp-cpp`,
`intel-opencl-icd`, `libze-intel-gpu1`, `libze1`, `intel-ocloc` and
`libhwloc15`; on Fedora `intel-oneapi-compiler-dpcpp-cpp`,
`intel-compute-runtime`, `oneapi-level-zero`, `intel-ocloc` and `hwloc-libs`.
A release whose own compute runtime predates the card (Ubuntu before 25.04,
Debian before 13) and the RHEL family get the runtime from Intel's packages
(<https://dgpu-docs.intel.com>), which the setup names and does not install;
other systems get the list in words. A render node this user cannot open
adds `sudo usermod -aG render <user>`, which counts from the next login.

The setup keeps the oneAPI library folders the engine loads in the
configuration (`sycl_lib_dirs`, and `LD_LIBRARY_PATH` in its environment), so
`coli start`, `coli run` and every other `coli` command find the runtime
without sourcing `setvars.sh`.

On Windows the GPU build needs MSYS2 with its UCRT64 packages; the line names
them. The prebuilt Windows engine runs on the CPU.

### WSL

The setup measures the download speed from WSL and from Windows with a short
ranged request when the download is larger than a few GB. If Windows is much
faster (it can be: 63 KB/s against 3.3 MB/s was measured on one machine), it
downloads through Windows' `curl.exe` into the same Linux folder. Force it with
`--via-windows yes`, or disable it with `--via-windows no`.

A Vulkan driver installed by hand under the home folder (Mesa's Dozen driver is
the usual one on WSL) is found and written into the run configuration as
`VK_ICD_FILENAMES`.

## 3. Start

```bash
python3 c/coli start --background --no-browser
python3 c/coli status --json
```

Wait until `server.state` is `ready` (`loading` first; loading takes from
seconds to minutes depending on the model). Then give the user:

| Field in `status --json` | Use |
|---|---|
| `server.urls.browser` | the chat, for the user |
| `server.urls.openai_base_url` | `.../v1`, for OpenAI-compatible clients |
| `server.urls.anthropic_base_url` | for Anthropic-compatible clients (they append `/v1/messages`) |
| `server.model_id` | the `model` value API requests must send |
| `server.tokens_per_second` | speed of the last answer, prompt time included |

A quick check that it answers:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "<server.model_id>", "messages": [{"role": "user", "content": "Hello"}]}'
```

`python3 c/coli start` without `--background` runs in the foreground and opens
the browser: that is what a person wants, not a tool call.

If the configured port is taken by another program, the server moves to the
next free port and the configuration is updated; read the URLs from
`status`.

## 4. Check, read the logs, stop

```bash
python3 c/coli status          # human-readable; --json for the fields above
python3 c/coli logs -n 50      # server log of a background start (a foreground one prints to its terminal)
python3 c/coli logs --install  # log of a detached install
python3 c/coli stop            # stops the configured server and its engine
```

`coli stop` without `--port` stops the server the setup configured. Rerunning
`python3 c/coli setup` later starts the configured server directly (in the
foreground; add `--background --no-browser` for a detached start), with no
download. Before it starts, `make` brings the engine up to date with the sources:
nothing to do (a fraction of a second) unless they changed, as after a `git pull`,
and then only what changed is rebuilt. `coli start` does the same.

## Files

Everything the setup writes lives in one folder: `~/.local/share/colibri` on
Linux, `~/Library/Application Support/colibri` on macOS,
`%LOCALAPPDATA%\colibri` on Windows. `COLI_SETUP_HOME` overrides it.

| File | Content |
|---|---|
| `setup.json` | the run configuration: model, engine, backend, environment, launcher arguments, URLs; for the SYCL backend also the cards (`intel`, `gpus`) and the oneAPI library folders (`sycl_lib_dirs`) |
| `install-state.json` | phase and progress of the current or last install |
| `logs/serve.log`, `logs/install.log`, `logs/build-<backend>.log` | logs (one build log per backend: `cuda`, `sycl`, `vulkan`, `cpu`) |
| `logs/install-sycl.log` | the commands that installed what the SYCL backend needs, after the user's yes, and their output |
| `logs/check-sycl.log` | the Level Zero checks: `coli-sycl-list`, `test_sycl_hello` and the engine's first forward, with their output |
| `runtime/` | a prebuilt release, when there is no compiler |

The model folder holds `.colibri-download.json`, which lists the files and
says when the download is complete. Partial files end in `.part`.

`HF_TOKEN` (or the token `hf auth login` saved) is used for gated repositories.
`HF_ENDPOINT` points the downloads at a mirror.

## Troubleshooting

| Symptom | What to do |
|---|---|
| `download stopped: ...` | rerun the same command; it resumes from the bytes on disk |
| `checksum mismatch` | the partial file was removed; rerun |
| `needs N GB free for the download` | pass `--dir` with a folder on a bigger disk |
| `the published release ... predates <model>` | there is no compiler and the last release cannot run that model: install the compiler (the message names the command) or pick another model |
| `... toolkit cannot build for the <card> (compute X.Y, ...)` | the setup took Vulkan or the CPU; for CUDA, install the toolkit the line names and rerun with `--reconfigure` |
| `the Intel card did not pass the Level Zero check gpu.sycl.<check>` | read the reason and `logs/check-sycl.log`: an empty card list is the driver, the render group or the compute runtime; a kernel that differs from the host is the card or its driver; then rerun the setup, or `coli doctor --gpu` |
| `the <engine> CUDA build failed (full log: ...)` | the setup moved to the next backend; the log says why the CUDA build failed |
| `Already set up: ...` but the user wants another model | `--reconfigure`, or `--model ID` |
| `server.state` stays `loading` | `coli logs -n 50`; large models take minutes to load |
| `plan warning: RAM budget cannot hold one expert slot` | the model does not fit in the free RAM: close programs or choose a smaller model. With a large `--ctx`, the launch's refusal names the largest `--ctx` that starts (`--ctx N is the most that starts now`) |
