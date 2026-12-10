# Colibri.app for macOS

## Install (Apple Silicon Mac)

```bash
git clone https://github.com/Mr-OpenR/colibri ~/colibri
~/colibri/mac/install.sh
```

The installer checks the Command Line Tools, installs `libomp` and Python 3.13
with Homebrew if they are missing, builds the app, and puts it in `~/Applications`.
Open **Colibri** from there, or from Spotlight. Homebrew itself is installed from
https://brew.sh if the Mac doesn't have it yet.

- Update: `cd ~/colibri && git pull && mac/install.sh`
- Remove the app: `~/colibri/mac/install.sh --uninstall` (the checkout stays)

The checkout must stay in `~/colibri`, because the app stores that path.

## About the app

A double-clickable app that sets colibrì up and opens its chat in the browser.
It runs the same `start-here.sh` as the Terminal route, in a Terminal window, so
you see the progress and can stop it with Ctrl+C.

## Build it by hand

```bash
git clone https://github.com/JustVugg/colibri
cd colibri
mac/build-app.sh
```

This creates `Colibri.app` in the checkout. Double-click it.

## What happens

1. Terminal opens, and the launcher checks the Command Line Tools. If they are
   missing it starts Apple's installer; open the app again when it finishes.
2. If Homebrew is installed and `libomp` is not, it asks once whether to install
   it. Without `libomp` the engine builds and runs on one core.
3. `start-here.sh` runs. On the first run it finds your hardware, asks which
   model (Return takes the recommendation), builds the engine and downloads the
   model. The download can be interrupted and resumed.
4. The chat opens at <http://127.0.0.1:8000/>. Later runs skip straight to it.

To stop colibri, press Ctrl+C in its Terminal window, or run `c/coli stop`.

## Notes

- Requirements: a Mac with 8 GB of RAM or more, 22 GB free on disk for the smallest
  model, and Python 3.10 or newer (`brew install python`, or from python.org).
- The app is built on your Mac, so macOS does not quarantine it. Keep it in the
  checkout: it remembers the checkout's path, so moving only the app breaks it.
  Rerun `mac/build-app.sh` after moving the checkout.
- On macOS the setup builds the CPU engine. The Apple GPU (Metal) backend is
  opt-in and experimental, see `docs/metal.md`.
- The first run can download many gigabytes. The model question shows the size.

## Apple Silicon settings

When the launcher runs on an Apple Silicon Mac it sets these, taken from the
project's own Mac Studio measurements (`docs/METAL-M1ULTRA-FMT2-REPORT.md`,
`docs/ENVIRONMENT.md`):

| Variable | Value | Why |
|---|---|---|
| `METAL=1` | build | Builds the Metal GPU path. Setup keeps it on rebuilds, as the build config tracks it. |
| `ARCH=native` | build | `-mcpu=native` on the Mac, so the M2's int8 kernels are used. |
| `COLI_METAL=1` | run | Turns on the Metal backend. |
| `DIRECT=1` | run | Direct reads for expert slabs, a large win on fast internal SSDs. Measure it on your machine. |
| `PIPE=1` | run | Loads experts asynchronously while matmul runs. The main lever measured on the Mac Studio. |

`caffeinate -i` keeps the Mac awake during the download and the chat.

The launcher also offers, once and with your password, to raise the GPU's
wired-memory limit (`iogpu.wired_limit_mb`) to leave 10 GB to macOS. It resets at
restart, and it is only offered on 32 GB or more.

To return to the defaults, unset these variables in your shell, or edit the
launcher in `Colibri.app/Contents/Resources/start.command`.

### Measure the best settings for your model

The worker count and other knobs depend on the model and the SSD. After the
first model is installed, run:

```bash
c/coli tune
```

It measures the candidates on your model and keeps the fastest safe one.

### Notes and limits

- Metal changes prefill numerics. Greedy outputs stay close to the CPU engine,
  but on near-tie logits a token can differ. For bit-exact prefill, set
  `COLI_METAL_GEMM_MIN=100000`.
- The Qwen3.6 engine on Metal needs a clang with `#embed` and the macOS 15 SDK.
  If the build fails for that reason, the launcher stops with the compiler message.
- These settings were measured on other Mac Studio machines (M1 Ultra, M4 Max).
  No M2 Max measurements exist yet, so the best settings may differ on this chip.
  `c/coli tune` is the way to confirm them.
- macOS 27 is not in the repository's test matrix (it has macOS 26 reports only),
  so nothing here is verified on it.
