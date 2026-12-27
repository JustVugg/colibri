---
title: "Install colibri"
description: "One command installs the colibri terminal; `colibri launch` picks a model, fetches the engine for your computer and runs it."
---

# Install colibri

colibri installs as a **terminal**: the `colibri` command with a Python of its own. Nothing else is installed and
nothing is compiled: no Python, no compiler, no CUDA toolkit, no administrator rights. The engines come later, one
package for your computer, when `colibri launch` needs them.

## Linux and macOS

```sh
curl -fsSL https://github.com/JustVugg/colibri/releases/latest/download/install.sh | sh
```

## Windows (PowerShell)

```powershell
irm https://github.com/JustVugg/colibri/releases/latest/download/install.ps1 | iex
```

Or download the repository and double-click `START-HERE.bat`. Open a new terminal afterwards so the `colibri`
command is on your PATH (there is also a `colibri` entry in the Start menu).

## Then

```sh
colibri launch
```

`colibri launch` walks through a few screens; Esc goes back one, F1 or ? explains the screen you are on.

| Screen | What you choose |
|---|---|
| Start | a preset you saved, set up from the beginning, or model files you already have (a folder or a `.gguf`) |
| Model | every model colibri runs. Type to search; the last row searches the Hugging Face Hub for any GGUF of an architecture colibri runs (it reads the file's first megabytes to check before anything is downloaded) |
| Version | a GGUF model's versions (UD-Q4_K_XL, Q8_0, ...) and colibri's own int4 or the original checkpoint, each with its size, the speed this computer should reach and whether it fits. The star marks the one that suits this computer |
| Folder | where the files go, with the free space |
| Context | automatic, or 8K to 1M (up to what the model holds) |
| Pictures | a model with a vision tower: on, or text only (the tower is not downloaded) |
| Parallel requests | how many requests are answered at once |
| Access | this computer, your network, a Cloudflare quick tunnel or Tailscale; the port (p) and the API key (k) |
| Tuning | No (the default) starts now; Yes first measures a few engine settings on this computer and keeps one only when it is more than 3% faster with the same text, for this computer and model and every later start (several minutes, the computer busy) |
| Save | a name for the preset, then Enter launches |

The launch shows its stages with their bars: the engine (the package for your computer, checked against the
release's signed index), the model (downloaded with resume, a GGUF linked where it lies, nothing converted), the
settings, the backend measured where two could run, the tuning when asked for, the server, the access. Then the monitor opens on the running
model; leaving it keeps the model serving.

## The commands

| Command | What it does |
|---|---|
| `colibri launch` | the screens above |
| `colibri launch qwen4` | a model by any part of its name, its suggested version |
| `colibri launch glm-5.3-flash UD-IQ2_XXS` | a model and one of its versions (`int4` picks colibri's own) |
| `colibri launch unsloth/Qwen3.6-35B-A3B-GGUF` | any GGUF repository on the Hub |
| `colibri launch ~/models/my.gguf` | a GGUF you already have, linked where it is |
| `colibri launch work` | the preset you saved as "work" |
| `colibri launch qwen4 --tune` | tunes colibri for this computer and model before it serves (the Tuning screen's Yes); a preset does not keep it |
| `colibri plan qwen4` | what `colibri launch qwen4` would do: the files, the download, the expected speed. Changes nothing |
| `colibri status` | what is serving, its addresses, the last answer's speed |
| `colibri stop` | stops the model (and its tunnel) |
| `colibri monitor` | the running model, live: Overview, Requests, Speed (each answer and where its time went), Memory, Log, Connect; c opens the chat, w the chat page in the browser, s stops the model |
| `colibri key` | the running launch's API key (`colibri key --new` makes another) |
| `colibri presets` | the launches you saved (`colibri presets delete NAME`) |
| `colibri connect` | the apps that can use the model; `colibri connect opencode --write` writes its settings, `--check` sends one prompt and one tool call the way the app does |
| `colibri update` | the newest engine and terminal, from the signed index; the engine switches only after it starts. A model serving starts again on them (asked; `--restart` / `--no-restart` without asking); if it does not start on the new engine, the one before is taken back by itself. Older engine packages go, the one before stays for `colibri update --rollback`, which keeps it until an update installs another and does not offer the one it left again (`--force` does) |
| `colibri models` | the models on disk (`inspect`, `remove`, `move NAME --to FOLDER`) |
| `colibri components` | the engine packages on disk (`verify` checks every file) |
| `colibri downloads` | the download in progress |
| `colibri complete bash` | tab completion (also `zsh`, `fish`, `powershell`) |

Every launch choice is also an option (`colibri launch --help`), for scripts. Without a terminal, `colibri launch`
needs the model named and `--yes` before it downloads anything.

## Which engine package

| Your computer | The package |
|---|---|
| NVIDIA card, Linux x86-64 or aarch64 (DGX Spark) | CUDA with the runtime linked in (the driver is all it needs), Vulkan beside it |
| NVIDIA card, Windows | Vulkan and CUDA in one package; the faster on this computer is measured |
| AMD Radeon, Linux with ROCm | ROCm (HIP) for RDNA2, RDNA3, Strix Halo and RDNA4, Vulkan beside it; the faster is measured |
| AMD Radeon, Windows with the AMD driver | HIP (coli_hip.dll, on the driver's own runtime) for RDNA3, Strix Halo and RDNA4, Vulkan beside it; the faster is measured |
| AMD or Intel graphics anywhere else | Vulkan |
| Apple silicon | Metal |
| no graphics card | the CPU |

A CUDA or ROCm package carries one engine: a computer fetches only the one its model runs (tens of MB).

## Apps

opencode, pi, Claude Code (through colibri's `/v1/messages`), Codex CLI, aider, Cline, Continue, and anything that
speaks the OpenAI or Anthropic API. `colibri connect` lists them.

## Trust

The release's index lists every package with its SHA-256 and is signed (Ed25519). The terminal carries the
project's public keys and refuses an index none of them signed, a package whose SHA-256 is not the index's, a
package file that does not match the package's own list, an index served at a version's address that is not that
version, and an index from GitHub older than the newest this computer already took (an older release served again;
`colibri update --version X` asks for one by number). A package is unpacked only inside its own folder: no absolute paths, no `..`, no links that lead out.

The signing key is not on GitHub. The release job builds the packages and uploads an unsigned index to a draft
release; the maintainer then checks, on their own machine, that every archive the index names is the file GitHub
holds (name, size and SHA-256), and signs the index there. Getting into the GitHub account or a CI run is not enough
to make a terminal take a package. A second key, kept offline, can sign when the first is lost and drop it.

The first install trusts the download from GitHub over HTTPS, as it trusts the install script itself; from then on
every engine and terminal update must carry the signature.

A build to try before it is published can be pointed at with `COLIBRI_FEED=FOLDER` (signed with your own key:
`COLIBRI_FEED_KEY`).

Beyond this computer (your network, a tunnel, Tailscale) the server asks for an API key, which `colibri launch`
makes for you. Your network can be opened without one if you turn it off (k on the Access screen); a Cloudflare
tunnel, a public address, always takes one.

## Releasing (maintainers)

1. Push the tag. The release job builds every package and makes a **draft** release with them and the unsigned
   index (`colibri-components.json`).
2. On your machine: `python3 c/tools/release_sign.py release vX.Y.Z`. It reads the draft, checks every archive the
   index names against GitHub's own SHA-256 and size, shows what it found, asks for the key's passphrase, uploads
   `colibri-components.json.sig`, reads both back and checks them, and offers to publish the draft.

The key: `~/.colibri-release/sign.key`, under a passphrase (`release_sign.py protect KEY` puts a key kept in the clear
under one). Keep a copy of the key file and of its passphrase apart, for example in a password manager. The spare
key's file belongs offline (a USB stick in a drawer), not on the machine that signs.
