<p align="center">
  <img src="assets/colibri-logo.svg" width="560" alt="colibrì: tiny engine, immense model">
</p>

<p align="center">
  <a href="https://justvugg.github.io/colibri"><img src="https://img.shields.io/badge/website-justvugg.github.io%2Fcolibri-1f6feb" alt="Website"></a>
  <a href="https://github.com/JustVugg/colibri/releases"><img src="https://img.shields.io/github/v/release/JustVugg/colibri?color=2ea043" alt="Latest release"></a>
</p>

<p align="center">
  <a href="https://justvugg.github.io/colibri"><b>Website</b></a> ·
  <a href="https://discord.gg/RXV83nSZdk"><b>Discord</b></a> ·
  English · <a href="README.fa.md">Persian</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.zh-TW.md">繁體中文</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.pt-BR.md">Português (Brasil)</a> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a>
</p>

**Tiny engine, immense model.** colibri runs very large open models on the
machine you already have. A mixture-of-experts model of hundreds of billions of
parameters uses only a small part of itself for each token, so colibri keeps
that part in RAM and reads the rest, the experts, from the disk when the model
asks for them. Pure C, one file per model family, no GPU required.

Thirteen engines run today. Ten are for language models: **GLM-5.2/5.3** (which
also runs **Mistral-Large-4**), **GLM-5.3-Flash**, **Inkling**, **Kimi K3** (and K3.1 Pro),
**DeepSeek V4 Flash**, **DeepSeek V4.1 Flash**, **MiMo-V2.6 Flash** (and Pro),
**Qwen3.8-Flash-Next** (which also runs **Qwen4-35B-A3B**), **Qwen3.6** (which also runs Qwen3-Coder, the dense
Qwen3.8-27B, **Flint**, **Muse Spark Open** and **LFM3-VL**) and **OLMoE**. One
draws pictures: **Qwen-Image-2.1**. Two answer decisions: **Laya** and
**GLiNER2.5-Decide**, with a third decision model, **Clef**, on the Qwen3.6
engine. The language models also run from the GGUF files already published,
read as they are ([GGUF](docs/gguf.md)), on the CPU, on any GPU through Vulkan
and on NVIDIA cards through CUDA. [Which one for my machine](#which-model-for-my-machine)

```
$ ./coli chat
  colibri v2.4.0 · GLM-5.2 · 744B MoE · int4 · streaming CPU
  ✓ ready in 32s · resident 9.9 GB
  › ciao!
  ◆ Ciao! Come posso aiutarti oggi?
```

<p align="center">
  <a href="https://www.buymeacoffee.com/justvugg"><img src="https://img.buymeacoffee.com/button-api/?text=Buy%20me%20a%20coffee&emoji=&slug=justvugg&button_colour=FFDD00&font_colour=000000&font_family=Poppins&outline_colour=000000&coffee_colour=ffffff" alt="Buy me a coffee" height="40"></a>
  <br>
  <sub>colibri is free and open source. If it has earned a place on your machine, a coffee helps pay for the next engine and the next speedup.</sub>
</p>

<a id="get-started"></a>
<a id="the-one-step-way"></a>

## Get started in one step

You need a computer with **8 GB of RAM** at the very least (16 GB or more is
better), **22 GB free on the disk** for the smallest model, and an internet
connection. A graphics card is optional.

**Windows**

1. On this page click **Code**, then **Download ZIP**, and unzip it.
2. Double-click **`START-HERE.bat`** in the unzipped folder. If Python is
   missing, it offers to install it for you.

**Linux** (Ubuntu and Debian; other distributions have the same packages under
their own names)

```bash
sudo apt install git python3 build-essential
git clone https://github.com/JustVugg/colibri
cd colibri
./start-here.sh
```

**macOS** (with [Homebrew](https://brew.sh))

```bash
xcode-select --install
brew install libomp git python
git clone https://github.com/JustVugg/colibri
cd colibri
./start-here.sh
```

You answer one question, which model, and Enter takes the recommendation. Then
the setup:

1. **looks at your machine**: RAM, free disk, CPU and GPUs;
2. **recommends the model that runs best there**: it measures your RAM's
   bandwidth (two seconds), reads each card's memory and bandwidth and the
   disk's kind, and estimates every model's decode speed on the backend it
   would use (all on the card, half on the card and half in RAM, in RAM, or
   streaming from the disk). The default is the most capable one that decodes
   smoothly, and the menu shows each one's estimate;
3. **gets the engine**: it builds it for your machine when a compiler is there,
   otherwise it downloads the prebuilt one, which runs on the CPU and, on x86-64
   Linux and Windows, on a Vulkan GPU too. It builds
   for your GPU when that pays: CUDA for an NVIDIA card on Linux when the CUDA toolkit is installed,
   otherwise Vulkan. On a discrete GPU it always does; on an integrated GPU,
   which shares the CPU's RAM, only for the models measured faster there
   (Qwen3.6, Qwen3-Coder and Qwen3.8-Flash-Next). If a package is missing it
   prints the exact command to install it and carries on with the CPU; run the
   setup again afterwards and it rebuilds for the GPU;
4. **downloads the model** with progress and resume: stop it whenever you like,
   run it again and it continues where it stopped;
5. **starts colibri and opens the chat** in your browser, and prints the
   addresses other apps can use:

```
Starting colibri
  Browser:             http://127.0.0.1:8000/
  OpenAI base URL:     http://127.0.0.1:8000/v1
  Anthropic base URL:  http://127.0.0.1:8000
  stop: press Ctrl+C here (or close this window)
```

**Next time**, run `START-HERE.bat` or `./start-here.sh` again: colibri starts
straight away, with no download and no build. `c/coli status` shows what is
installed and whether it runs, `c/coli stop` stops it (`c\coli.cmd status` and
`c\coli.cmd stop` on Windows).

Options go after `./start-here.sh` or `START-HERE.bat`:

| Option | What it does |
|---|---|
| `--list` | every model against this machine, and why one does not fit |
| `--model ID` | install that model (the ids are in [the tables below](#which-model-for-my-machine)) |
| `--yes` | no questions: take the recommendation |
| `--dir DIR` | put the models on another disk (default `~/colibri-models`) |
| `--backend vulkan`, `cuda` or `cpu` | choose the engine build yourself; `--no-gpu` is `--backend cpu` |
| `--model-dir DIR` | use a model you already downloaded |
| `--reconfigure` | choose another model |

What each step does, in detail: [docs/quickstart.md](docs/quickstart.md#the-one-step-way).

### If something goes wrong

| What you see | What to do |
|---|---|
| it stopped during the download | run the same command again: it resumes from the bytes already on disk |
| `to use the GPU through ..., first run: <command>` | run that command, then the setup again: it rebuilds for the GPU and does not download again |
| `the ... build failed`, for example `Unsupported gpu architecture` when the installed CUDA toolkit no longer supports the card | the setup checks the toolkit against the card first and picks Vulkan by itself, saying why; if a build still fails it offers the next one (Vulkan, then the CPU). `./start-here.sh --backend vulkan` forces Vulkan; `--no-gpu` stays on the CPU |
| `needs N GB free for the download` | `--dir` with a folder on a bigger disk |
| on WSL, the model folder is under `/mnt/c` | keep it on the Linux disk (the default, `~/colibri-models`): `/mnt/c` is many times slower |
| you updated the checkout (`git pull`) | run `./start-here.sh` again: it rebuilds the engine when the sources changed, then starts it |
| anything else | `c/coli logs -n 50` shows the log of a server started in the background (one started in the foreground prints to its own terminal) and `c/coli logs --install` the setup's; open an [issue](https://github.com/JustVugg/colibri/issues) with the last lines the setup printed |

### Let your AI assistant set it up

If you use an AI coding assistant, it can do all of this for you. Ask it:

> Set up colibri on this machine following docs/AI_SETUP.md from https://github.com/JustVugg/colibri

[docs/AI_SETUP.md](docs/AI_SETUP.md) gives the assistant every step as a
command with a machine-readable result, and tells it to ask you before it
downloads a model or installs a system package. Assistants that speak the Model
Context Protocol can use colibri's MCP server instead: `coli mcp` offers tools
to detect the hardware, recommend a model, install, start, stop and check it
([docs/MCP_SERVER.md](docs/MCP_SERVER.md)).

### Or by hand

To choose each step yourself (a prebuilt release or a source build, any model
from the tables below, then `coli chat`, `coli web` or `coli serve`), see
[Install by hand](#install-by-hand), or the
[Quick Start guide](docs/quickstart.md) for every platform step by step.

## What colibri is, and why

A mixture-of-experts model is huge on disk and small per token. GLM-5.2 has
744B parameters, uses about 40B for each token, and only about 11 GB of those
change from one token to the next: the routed experts.

<p align="center">
  <img src="docs/media/sparse.png" width="880" alt="only about 5.4% of parameters are active per token">
</p>

So the model does not have to fit in fast memory; it has to be **placed**. The
dense part (attention, shared experts, embeddings) stays in RAM. The routed
experts stay on the disk and are read when the router asks for them, through a
cache that learns which experts your work uses. A GPU, when there is one, holds
the hottest experts and the dense layers. Where a weight sits changes how fast
the answer comes, not which weights or which router decisions produce it.

Why: to run models of this size on hardware people already own, to watch them
work (the chat's expert map shows every expert as it fires), and to keep the engine
small enough that anyone can measure it and make it faster. colibri is also an
open research platform: an optimisation earns its place with a reproducible
end-to-end measurement, and the default policy never silently changes model
precision or router semantics. Less fast memory may cost speed; it must not
quietly redefine the model. [How it works](#how-it-works) has the details.

## Which model for my machine

The setup estimates how fast each model decodes on your machine
([`c/model_fit.py`](c/model_fit.py): the bytes a token reads over the bandwidth
that serves them, plus a cost a layer, fitted to the speeds measured below) and
recommends the most capable one that decodes smoothly, 20 tok/s or more, the
slower ones discounted by how far they fall short; one that streams experts
from the disk counts at half its estimate. `./start-here.sh --list` shows them
all with their estimates against your machine. The tables follow
the setup's own catalog ([`c/setup_catalog.py`](c/setup_catalog.py)); the
downloads are the sizes Hugging Face lists for each repository.

- **RAM** is two numbers: below the first the model does not start, from the
  second it runs as measured.
- **GPU** is what the setup can build for that engine ([GPUs](#gpus)).
  *Integrated too* means it also uses an integrated GPU, where these engines
  were measured faster; the others use a discrete GPU only.
- **Measured** is what was timed on the machine named, decode speed for the
  chat models. The letters are machines listed under the tables. A blank means
  nobody has measured it yet.

**Small models, which run from RAM**

| Model | `--model` | Download | RAM | GPU | Measured |
|---|---|---|---|---|---|
| **Qwen3.6-35B-A3B**: chat with thinking and tools | `qwen36-35b` | 23 GB | 10 / 20 GB | CUDA, Vulkan (integrated too) | 6.0 tok/s on the CPU, 9.9 with Vulkan on the integrated GPU (A); 30.0 with CUDA (C) |
| **Qwen4-35B-A3B** UD-Q4_K_XL: chat with thinking, pictures and tools, its MTP head (unsloth's GGUF, [qwen38.md](docs/qwen38.md#qwen4-35b-a3b)) | `qwen4-35b` | 37 GB | 10 / 28 GB | CUDA, Vulkan | 78-106 tok/s with CUDA, 72-133 with the DFlash2 drafter, 61-65 with Vulkan; 9.6-13 on the CPU (D); 9.1-11.1 on the CPU, 10.2-11.7 with Vulkan on the 4 GB card (E) |
| Qwen4-35B-A3B GSQ-RCO IQ3_XXS: the same in 3.25 bits a weight, 14 GB of weights for the card (ISTA-DASLab's GGUF) | `qwen4-35b-iq3` | 38 GB | 8 / 18 GB | CUDA, Vulkan | 105-132 tok/s with CUDA, 79-80 with Vulkan; the IQ2_S build 118-140 with CUDA (D) |
| Qwen3-Coder-30B-A3B UD-Q4_K_XL: code and tool calls, no thinking (unsloth's GGUF) | `qwen3-coder` | 17.7 GB | 8 / 18 GB | CUDA, Vulkan (integrated too) | 123.9-124.8 tok/s with CUDA, 107.5-109.0 with Vulkan (D); 26.1-27.5 on the CPU (A) |
| Qwen3-Coder-30B-A3B UD-Q3_K_XL: 3-bit experts, for 16 GB | `qwen3-coder-q3` | 13.8 GB | 7 / 15 GB | CUDA, Vulkan (integrated too) | 28.9-30.4 tok/s on the CPU (A) |
| **Inkling-2-Mini** UD-Q4_K_XL: chat, pictures and tools, Apache 2.0 (unsloth's GGUF) | `inkling2-mini` | 18 GB | 6 / 21 GB | CUDA, Vulkan | 42.5-43.2 tok/s with CUDA, 40.1-41.1 with Vulkan, a 2.9K-token prompt at 1212 and 830 tok/s; 8.0-8.1 on the CPU (D) |
| Inkling-2-Mini UD-IQ2_XXS: the same with 2-bit experts, for 8 to 16 GB | `inkling2-mini-iq2` | 9 GB | 4 / 12 GB | CUDA, Vulkan | 47.7-49.3 tok/s with CUDA, 47.1-47.7 with Vulkan, the prompt at 942 and 810 tok/s; 8.4 on the CPU (D) |
| **Ternary-Bonsai-2.5-27B**: Qwen3.8-27B with every weight -1, 0 or +1, thinking and tools, its MTP head, Apache 2.0 (Prism ML's GGUF, [gguf.md](docs/gguf.md#prism-mls-ternary-files-prismhadamard)) | `bonsai-27b` | 7.9 GB | 10 / 12 GB | CUDA, Vulkan | 6.8-7.5 tok/s on the CPU, 9.2-14.8 with its MTP head (A); 29.8-41.5 with CUDA, 44.3-74.7 with its MTP head, 17.9-21.6 with Vulkan, 17.6-30.6 with its MTP head (D) |
| **Qwen3.8-27B** UD-Q4_K_XL: dense, thinking and tools, its MTP head (unsloth's GGUF) | `qwen38-27b` | 18 GB | 20 / 24 GB | CUDA, Vulkan | 39.4-57.5 tok/s with CUDA, 18.5-26.9 with Vulkan (D); 5.3-7.8 on the CPU (A) |
| Qwen3.8-27B UD-IQ2_XXS: the same in 2-bit weights with its MTP head, for 8 to 12 GB cards | `qwen38-27b-iq2` | 9 GB | 10 / 12 GB | CUDA, Vulkan | 46.4-71.9 tok/s with CUDA, 15.8-18.6 with Vulkan on 12 GB (D); 7.3-10.3 on the CPU (A) |
| **Flint** UD-Q4_K_XL: 40B MoE, 2.5B active, text and tools, Apache 2.0 (unsloth's GGUF) | `flint` | 25 GB | 8 / 28 GB | CUDA, Vulkan | 87.6-90.6 tok/s with CUDA, 69.4-82.3 with Vulkan (D); 9.9-18.8 on the CPU (A) |
| Flint UD-Q3_K_XL: 3-bit experts, for 16 to 24 GB of RAM | `flint-q3` | 18 GB | 7 / 21 GB | CUDA, Vulkan | 115.8-119.2 tok/s with CUDA, 102.1-106.9 with Vulkan, a 2.5K-token prompt at 2995 and 2656 tok/s (D); 16.6-24.3 on the CPU (A) |
| Ternary-Bonsai-2-9B: the same at 9B | `bonsai-9b` | 2.6 GB | 4 / 6 GB | CUDA, Vulkan | 100.9-105.2 tok/s with CUDA, 56.8-60.5 with Vulkan (D); 21.6-23.3 on the CPU (A) |
| Ternary-Bonsai-2-4B: the same at 4B | `bonsai-4b` | 1.2 GB | 3 / 4 GB | CUDA, Vulkan | 175.7-183.0 tok/s with CUDA, 109.2-110.6 with Vulkan (D); 34.8-39.2 on the CPU (A) |
| **Qwen3.5-9B** Q4_K_M: official Qwen checkpoint, Apache 2.0 (unsloth's GGUF, [gguf.md](docs/gguf.md#small-official-qwen-ggufs)) | `qwen3.5-9b` | 5.68 GB | 7 / 9 GB | CUDA, Vulkan | 5.64-5.84 tok/s on the CPU (E) |
| **Qwen3.5-4B** Q4_K_M | `qwen3.5-4b` | 2.74 GB | 5 / 7 GB | CUDA, Vulkan | 10.10-10.25 tok/s on the CPU (E) |
| **Qwen3.5-2B** Q4_K_M | `qwen3.5-2b` | 1.28 GB | 3 / 5 GB | CUDA, Vulkan | 21.52-21.84 tok/s on the CPU (E) |
| **Qwen3.5-0.8B** Q4_K_M | `qwen3.5-0.8b` | 0.53 GB | 2 / 4 GB | CUDA, Vulkan | 43.63-45.82 tok/s on the CPU (E) |
| **Qwen3-4B** Q4_K_M | `qwen3-4b` | 2.50 GB | 4 / 6 GB | CUDA, Vulkan | 11.32-12.02 tok/s on the CPU (E) |
| **Qwen3-1.7B** Q4_K_M | `qwen3-1.7b` | 1.11 GB | 3 / 5 GB | CUDA, Vulkan | 23.14-25.11 tok/s on the CPU (E) |
| **Qwen3-0.6B** Q4_K_M | `qwen3-0.6b` | 0.40 GB | 2 / 4 GB | CUDA, Vulkan | 64.85-65.56 tok/s on the CPU (E) |
| **Qwen-Image-2.1**: text to picture, non-commercial licence; with less RAM, [its GGUFs](docs/qwen-image.md#gguf-unsloth): 10 GB on disk, a 5.9 GB peak | `qwen-image-2.1` | 33 GB | 12 / 18 GB | CUDA, Vulkan | one 768x512 picture in 2 min 40 s (8 Zen 4 cores, CPU); its int8 transformer 0.79 s a 512x512 step with CUDA (D) |

**Large models, whose experts stream from the disk** (the disk sets the speed:
a fast NVMe drive helps most)

| Model | `--model` | Download | RAM | GPU | Measured |
|---|---|---|---|---|---|
| DeepSeek V4 Flash REAP 150B: 132 of the 256 experts | `deepseek-v4-flash-reap` | 85 GB | 16 / 32 GB | CUDA, Vulkan | |
| **DeepSeek V4 Flash** (284B): tools | `deepseek-v4-flash` | 167 GB | 16 / 32 GB | CUDA, Vulkan | 0.93 tok/s with 32 GB (Ryzen 7 5800X), 1.24 with 63 GB (Ryzen 9 5950X), CPU only; 1.5-1.6 with CUDA (RTX 5080, 32 GB, two NVMe) |
| **MiMo-V2.6 Flash** (309B): vision and tools | `mimo-v2.6-flash` | 172 GB | 32 / 52 GB | CUDA, Vulkan | 2.34-3.37 tok/s (A, CPU) |
| **Qwen3.8-Flash-Next** (125B + 51B n-gram): vision and tools | `qwen38-flash-next` | 186 GB | 24 / 32 GB | CUDA, Vulkan (integrated too) | 1.91-2.56 tok/s with 32-96 experts per layer; 3.99 with the optional int4 experts (A, CPU) |
| **Qwen3.8-Flash-Next** UD-IQ2_XS: 2-bit experts and its MTP head (unsloth's GGUF) | `qwen38-flash-next-iq2xs` | 80 GB | 16 / 54 GB | CUDA, Vulkan (integrated too) | 55.8-56.6 tok/s with CUDA, 36.3-36.7 with Vulkan, half on the card; 7.5-8.2 on the CPU (D) |
| Qwen3.8-Flash-Next UD-IQ3_XXS: 3-bit experts and its MTP head (unsloth's GGUF) | `qwen38-flash-next-iq3` | 88 GB | 16 / 62 GB | CUDA, Vulkan (integrated too) | 41.5-41.6 tok/s with CUDA, 33.0-33.4 with Vulkan, half on the card (D) |
| **GLM-5.2** (744B): the reference model, with the MTP head | `glm-5.2` | 429 GB | 16 / 24 GB | CUDA, Vulkan | 0.05-0.1 tok/s cold on a 25 GB laptop; 1.83 on a 128 GB Ryzen AI Max+ 395; 9.0-9.2 on 6x RTX 5090 |
| GLM-5.3 (744B): the same engine, no MTP head | `glm-5.3` | 419 GB | 16 / 24 GB | CUDA, Vulkan | |
| **Inkling** (975B): int4 experts, bf16 dense weights | `inkling` | 514 GB | 120 / 128 GB as downloaded; 25 GB after a [dense conversion](docs/inkling.md) | CUDA, Vulkan | 0.25 tok/s (Ryzen 9 7900, 187 GB, RTX A6000) |
| MiMo-V2.6 Pro (1.02T): vision and tools | `mimo-v2.6-pro` | 564 GB | 54 / 64 GB | CUDA, Vulkan | 0.66-0.79 tok/s (A, CPU) |
| **Kimi K3** (2.8T): the largest | `kimi-k3` | 1.56 TB | 32 / 64 GB | CUDA, Vulkan | about 9.4 s per token, experts read at 6.3 GB/s |
| **Kimi K3.1 Pro** (2.8T): K3 with sparse attention past 2048 tokens | `kimi-k3.1-pro` | 1.56 TB | 32 / 64 GB | CUDA, Vulkan | |

<a id="other-supported-models"></a>

**By hand: a conversion or preparation step after the download**

| Model | Download, then on disk | RAM | GPU | Measured |
|---|---|---|---|---|
| **OLMoE** (7B): small, to learn the tools on | 14 GB, 7 GB after conversion to int8 | 8 GB | Vulkan | 22-23 tok/s (A, CPU) |
| Qwen3.8-27B (dense): text and images | 56 GB, 51 GB after conversion | 20 GB in int4, 30 GB in int8 | Vulkan | 3.45 tok/s in int4, 2.1 in int8 (16-thread CPU server) |
| **GLM-5.3-Flash** (321B): vision and tools | 328 GB, converted shard by shard to 195 GB | 25 GB | CUDA, Vulkan | about 20 s per token warm, 44 s cold (6 cores, 25 GB, ordinary disk) |
| **DeepSeek V4.1 Flash** (552B): vision and tools, no conversion but a one-off preparation | 510 GB | about 18 GB plus the expert cache (24.8 GB peak with 8 per layer) | Vulkan | 0.21-0.24 tok/s (16-thread CPU server holding 68% of the experts) |
| **Hy4-Flash** | 220B-A12B | LatentMoE + Gated-MLA/DSA + SWA + iHC + Engram (hy4_flash, int4g64 / GGUF) |
| **Ergo** | 1.1T-A55B | GQA, sliding window + global NoPE layers, relu² MoE with per-expert norms (ergo, the MXFP4 release as it is / GGUF, CPU and CUDA) |
| **NemoChonk-Nano** | 95B-A7B | Gated DeltaProduct + DSA attention, latent MoE with a shortcut expert, MTP head, contexts to 1M (nemochonk, int4g64 / MXFP4 experts, CPU and CUDA) |
| **Qwen3-ASR** | 1.7B, 0.6B | speech to text: Whisper-style audio encoder + Qwen3 decoder, served at `POST /v1/audio/transcriptions` (qwen3_asr, BF16 safetensors / Q8_0 GGUF, CPU) |

<a id="from-a-gguf"></a>

**From a GGUF: the published files, read as they are**

`./coli import` takes the first file of a GGUF (its other parts next to it) and writes a model
directory beside it; `--model` that directory, as any other ([gguf.md](docs/gguf.md)). Nothing is
converted or quantized again: the blocks run as the file holds them, from IQ1_S to Q8_0, F16, BF16
and MXFP4. The engines of every chat model above read GGUFs too
([the architectures](docs/gguf.md#supported-architectures)); these models come as GGUFs:

| Model | GGUF | GPU | Measured |
|---|---|---|---|
| **Mistral-Large-4** (1T, 52B active): text, pictures, reasoning and tools | unsloth, UD-IQ1_S 233 GB | CUDA, Vulkan | 1.34-1.36 tok/s with CUDA, 1.16-1.17 with Vulkan (D) |
| **Muse Spark Open** (816B, 42B active): text and tools, under Meta's licence agreement | unsloth, UD-IQ1_S 176 GB to UD-Q4_K_XL 505 GB | CUDA, Vulkan | 1.55-1.58 tok/s with Vulkan, 1.34-1.40 with CUDA, 0.83-0.89 on the CPU (D) |
| **Inkling-2-Small** (594B, 17B active): text, pictures and tools, Apache 2.0 ([inkling.md](docs/inkling.md#inkling-2-small)) | unsloth, UD-IQ1_S 171.7 GB to UD-Q4_K_XL 354 GB, pictures through its mmproj; or our int4 g64 from the NVFP4 release | CUDA, Vulkan | UD-IQ1_S: 2.80-2.87 tok/s with CUDA, 2.75-2.82 with Vulkan (D) |
| **Inkling-2-Mini** (26.4B, 3.4B active, its middle layers three times): text, pictures and tools, Apache 2.0 ([inkling.md](docs/inkling.md#inkling-2-mini)) | unsloth, UD-IQ2_XXS 8.5 GB to UD-Q4_K_XL 17.6 GB, pictures through its mmproj; or our int4 g64 from the NVFP4 release | CUDA, Vulkan | UD-Q4_K_XL: 42.5-43.2 tok/s with CUDA, 40.1-41.1 with Vulkan, a 2.9K-token prompt at 1212 and 830 tok/s, 8.0-8.1 on the CPU (D) |
| **Flint** (40B, 2.5B active): text and tools, Apache 2.0 ([qwen36.md](docs/qwen36.md#flint)) | unsloth, UD-IQ1_M 11.4 GB to BF16 79.6 GB | CUDA, Vulkan | UD-Q4_K_XL: 87.6-90.6 tok/s with CUDA, 69.4-82.3 with Vulkan (D), 9.9-18.8 on the CPU (A) |
| **Qwen3.8-27B** (dense): text, thinking and tools, its MTP head ([qwen36.md](docs/qwen36.md#the-dense-27b)) | unsloth, UD-IQ2_XXS 7.2 GB to UD-Q4_K_XL 17.7 GB | CUDA, Vulkan | UD-Q4_K_XL with its head: 39.4-57.5 tok/s with CUDA, 18.5-26.9 with Vulkan (D), 5.3-7.8 on the CPU (A) |
| **Ternary-Bonsai-2.5-27B**, **2-9B**, **2-4B** (dense, every weight -1, 0 or +1): thinking and tools, Apache 2.0 ([gguf.md](docs/gguf.md#prism-mls-ternary-files-prismhadamard)) | Prism ML, Q2_0 1.2 GB (4B) to 7.9 GB (2.5-27B with its MTP head) | CUDA, Vulkan | 2.5-27B with its head: 44.3-74.7 tok/s with CUDA, 17.6-30.6 with Vulkan (D), 9.2-14.8 on the CPU (A) |
| **LFM3-VL-2B**: text, pictures and tools, LFM Open License | LiquidAI, QAD-Q4_0 to BF16 (or the checkpoint, converted) | CUDA, Vulkan | Q4_K_M: 235.1 tok/s with CUDA, 214.1 with Vulkan, 34.5 on the CPU (D) |
| **Qwen-Image-2.1** and its **Turbo**: text to picture, non-commercial licence ([qwen-image.md](docs/qwen-image.md#gguf-unsloth)) | unsloth, Q2_K 2.5 GB to F16 14.2 GB, with a Qwen3-VL-8B-Instruct GGUF as the text encoder | CUDA, Vulkan | Turbo Q4_K_M, 1024x1024 in 8 steps: 24 s with CUDA (1.6 s a step), 47 s with Vulkan (4.2 s a step) (D); at 512x512 8.4-9.3 s a step on the CPU (A) |
| **Qwen4-35B-A3B** (35B, 3B active, a 20B n-gram table): text, pictures, thinking and tools ([qwen38.md](docs/qwen38.md#qwen4-35b-a3b)) | unsloth, UD-IQ1_M 22 GB to Q8_0 60 GB with the n-gram table; ISTA-DASLab's GSQ-RCO, IQ2_S 13.4 GB to IQ3_S 16.6 GB, the n-gram table apart (BF16 41 GB or Q8_0 22 GB, linked on import); pictures through its mmproj | CUDA, Vulkan | UD-Q4_K_XL: 78-106 tok/s with CUDA, 61-65 with Vulkan, 9.6-13 on the CPU (D), 9.1-11.1 on the CPU and 10.2-11.7 with Vulkan on a 4 GB card (E) |
| **Qwen3-Coder-30B-A3B**: code and tool calls, Apache 2.0 ([qwen36.md](docs/qwen36.md#unsloths-ggufs-the-setups-qwen3-coder)) | unsloth, UD-IQ1_S 8.9 GB to UD-Q8_K_XL 36.0 GB | CUDA, Vulkan | UD-Q4_K_XL: 123.9-124.8 tok/s with CUDA, 107.5-109.0 with Vulkan (D), 26.1-27.5 on the CPU (A) |

The larger models of the tables above from their GGUFs, on the same machine: [Benchmarks](#large-models-on-the-same-machine).

**Decision models** (they answer [System One](#system-one-a-decision-with-a-probability) questions, they do not chat)

| Model | Download, then on disk | RAM | GPU | Measured |
|---|---|---|---|---|
| **Laya** (Convai Innovations), English | 0.85 GB | 1.7 GB | CPU, CUDA | 219 ms for one question, 882 ms for three (B); twelve in 0.69 s with CUDA, 11.4-13.0 s on the CPU (D) |
| **GLiNER2.5-Decide** (fastino), English | 1.95 GB | 1.9 GB | CPU, CUDA | 294 ms for one question, 897 ms for three (B, under load); twelve in 0.16-0.21 s with CUDA, 2.0-2.6 s on the CPU (D) |
| **Clef** (Cloudflare): Qwen3.8-27B with a decision head, it also chats | 55 GB, 52 GB after conversion | 19 GB in int4 to 55 GB in f16 | CPU | 20.4 s per request in int8 (A) |

The machines:
**A** a Ryzen 7 PRO 8700GE desktop (8 cores, 61-64 GB DDR5, NVMe, integrated
Radeon 780M);
**B** an i7-1355U laptop;
**C** an RTX 3070 8 GB in a Threadripper 3945WX box, with the dense layers and
the DeltaNet layers on the card (per-row int4 container);
**D** an i5-13500 with 62 GB of RAM, an RTX PRO 4000 Blackwell SFF (24 GB) and two
NVMe drives in an md array: the machine of [the benchmark tables](#benchmarks);
**E** an Intel Core i5-10500H laptop (6 cores / 12 threads, up to 4.5 GHz,
32 GB DDR4, NVMe, GTX 1650 4 GB, unused for these measurements except the Qwen4-35B-A3B Vulkan ones).
Each number comes from its model's page in [docs/](docs/) or from
[the benchmark tables](docs/benchmarks.md), with the exact settings.

Each family has its page: [qwen36.md](docs/qwen36.md) (Qwen3.6, Qwen3-Coder,
Qwen3.8-27B, Flint, Muse Spark Open, LFM3-VL), [mistral-large4.md](docs/mistral-large4.md),
[gguf.md](docs/gguf.md), [qwen38.md](docs/qwen38.md) (Qwen3.8-Flash-Next, Qwen4-35B-A3B), [deepseek-v4.md](docs/deepseek-v4.md),
[deepseek-v41.md](docs/deepseek-v41.md), [mimo.md](docs/mimo.md),
[glm53-flash.md](docs/glm53-flash.md), [inkling.md](docs/inkling.md),
[kimi_k3.md](docs/kimi_k3.md), [qwen-image.md](docs/qwen-image.md),
[laya.md](docs/laya.md), [gliner_decide.md](docs/gliner_decide.md),
[clef.md](docs/clef.md), and GLM-5.2 in the [Quick Start](docs/quickstart.md#3-get-the-model).
Checkpoints with the same architecture as a supported one, such as
KAT-Coder v2.5 on the Qwen3.6 engine, run unchanged.

## GPUs

### No GPU needed

Every engine runs on the CPU with nothing else installed. A GPU is a faster
place to keep weights, not a requirement: for the large models the disk sets
the speed, for the small ones the RAM.

### Vulkan: any GPU

Every MoE engine can use any GPU with a Vulkan 1.2 driver (AMD, Intel, NVIDIA,
integrated or discrete) in two ways:

- **the expert tier**: a cache of routed experts in GPU memory, filled at
  startup from the experts your past conversations used and adapting while you
  chat. The GPU computes the experts it holds while the CPU computes the rest;
- **the dense chain**: a whole layer recorded as one GPU submission, with the
  model's running state kept on the GPU from one layer to the next.

Measured on the integrated Radeon 780M of machine A, the model files dropped
from the page cache before each run, 100 tokens decoded
([vulkan.md](docs/vulkan.md#the-chain-on-a-radeon-780m)):

| | CPU | Vulkan, expert tier | Vulkan, tier and dense chain |
|---|---|---|---|
| Qwen3.6-35B-A3B, decode | 6.0 tok/s | 8.0 tok/s | **9.9 tok/s** |
| Qwen3.6-35B-A3B, a 512-token prompt | 35.7 s | 12.2 s | **9.5 s** |
| Qwen3.8-Flash-Next (int4 experts), decode | 3.5 tok/s | **3.8 tok/s** | 3.2 tok/s |
| Qwen3.8-Flash-Next, a 512-token prompt | 43.6 s | 38.7 s | **30.1 s** |
| OLMoE, decode (warm) | **23.1 tok/s** | 12.8 tok/s | 17.3 tok/s |

An integrated GPU shares the CPU's RAM. What it saves is the work and the disk
reads of the experts it holds, so it pays on a model like Qwen3.6, and a small
model whose experts already sit in RAM, like OLMoE, can lose. That is why the
setup turns Vulkan on for an integrated GPU only for Qwen3.6, Qwen3-Coder and
Qwen3.8-Flash-Next, and why each engine decides for itself whether to run the
dense chain there (Qwen3.6 yes, Qwen3.8 no). `--backend vulkan` asks for Vulkan
anyway.

**Turning the GPU on or off.** `coli setup --backend vulkan` uses the GPU for any
model, and `coli setup --backend cpu` (or `--no-gpu`) keeps everything on the
CPU. An engine built with Vulkan uses the GPU only with `COLI_VULKAN=1` in the
environment of `coli chat`, `serve` or `web` (the setup sets it when it chose
Vulkan); without it, the engine runs on the CPU. With the GPU on, `COLI_VK_CHAIN=0`
keeps the expert tier and runs the dense layers on the CPU. On an integrated GPU,
try both: on a laptop with an Intel Iris Xe (Core i7-1355U), Qwen3.6 decoded
2.1 tok/s on the CPU, 1.7 to 1.9 with Vulkan, and 2.1 with the dense chain off.

On a discrete GPU the setup builds Vulkan for every engine (CUDA first, where
the engine has it and the toolkit is installed), with the dense layers on the
card. That is the case the design is for. On an RTX PRO 4000 (24 GB, machine D)
Qwen3.6-35B-A3B decodes at 92.9 tok/s and reads a prompt at 2,076, OLMoE at
299.4 and 6,867 ([the table](#three-backends-on-one-machine)). A model larger
than the card keeps the experts the card cannot hold in a host pool in RAM, and
in every step the CPU computes those while the card computes its own, in the
same frame: Qwen3.8-Flash-Next IQ2_XS (68 GB) decodes at 50.6 tok/s there
([vulkan.md](docs/vulkan.md#the-routed-experts-in-the-frame-vk_dmoeh)). A user measured Qwen3.6 at 17 to 19 tok/s on a
Tesla V100 16 GB ([#1852](https://github.com/JustVugg/colibri/issues/1852)).
Numbers from your card are welcome.

**Cards without Resizable BAR** now work. Such a card (every Turing card,
Ampere cards on their launch firmware, older AMD cards with the option off)
lets the CPU write only about 256 MB of its memory directly; colibri now copies
the weights in through a staging buffer, on its own. The path is tested by
forcing it and by emulating the small window on three devices, and it costs
nothing measurable on the 780M; it has not been measured on a card without
Resizable BAR ([vulkan.md](docs/vulkan.md#memory-placement-without-resizable-bar)).

CI checks every engine's Vulkan path against the CPU's tokens on a software
driver. The GPU adds numbers in a different order, and keeps some activations
in f32 where the CPU rounds them, so a long answer can drift from the CPU's by
a word ([vulkan.md](docs/vulkan.md#the-other-engines)).

### CUDA: NVIDIA cards

The setup builds CUDA on Linux when the CUDA toolkit is installed, for the
engines that have a CUDA path: GLM-5.2/5.3 and Mistral-Large-4, GLM-5.3-Flash,
Inkling, Kimi K3, DeepSeek V4 Flash, DeepSeek V4.1 Flash, MiMo-V2.6,
Qwen3.8-Flash-Next, Qwen3.6 with the models it runs, OLMoE and the decision
engines (Laya, GLiNER2.5-Decide). On
Windows the CUDA engine is a separate DLL ([windows.md](docs/windows.md)), and
every release ships it built: `colibri-<version>-windows-x86_64-cuda.zip` has
`coli_cuda.dll` (cards of compute capability 7.5 and newer) and the colibri,
glm53, qwen36, qwen38, kimi_k3, deepseek_v41, mimo, inkling, olmoe, laya and
gliner_decide engines that load it,
with DeepSeek V4's own CUDA DLLs.
Unpack it over the main archive and the setup picks CUDA.

- **Every layer on the card** for Qwen3.6, Qwen3.8 and OLMoE: the dense layers,
  the attention and the routed experts the card holds run as one chain, and the
  experts it does not hold run on the CPU. On an RTX PRO 4000,
  Qwen3.6-35B-A3B UD-Q4_K_M decodes at 104.8 tok/s and reads a prompt at 3,491,
  OLMoE at 354.6 and 10,418 ([the table](#three-backends-on-one-machine)).
- **DeepSeek V4 Flash, MiMo-V2.6 and Qwen-Image on the chain too**, the host running only the
  routed experts the card does not hold. On the same card: DeepSeek V4 Flash UD-IQ1_S reads a
  1000-token prompt at 54.6-59.2 tok/s after the first answer and decodes the fourth at 11.1-11.3
  (27.4-28.0 and 7.0 without the chain);
  MiMo-V2.6-Flash Q2_K_S reads a 2,832-token prompt in 86.9 s instead of 296.5; Qwen-Image-2.1
  Turbo draws 1024x1024 in 8 steps in 23.7 s, against 46.6 with Vulkan ([cuda.md](docs/cuda.md)).
- **A routed-expert tier on the card for every engine** (`cu_tier.h`), and the
  dense matrices on it for DeepSeek V4, V4.1, Kimi K3, GLM-5.3 and MiMo
  (`cu_dense.h`).
- **A GGUF's blocks on the card** (`cuda_bd.cuh`): every ggml block type of 32
  weights or more, each row as the file has it; a prompt goes through the
  tensor cores ([gguf.md](docs/gguf.md)).
- **The VRAM expert tier** keeps the hottest experts on the card, chosen from
  measured routing; misses compute on the CPU at the same time. Qwen3.6 on two
  8 GB cards (RTX 3070 and Quadro RTX 4000) decoded 11.3 tok/s with a warm
  history ([qwen36-cuda-tier.md](docs/qwen36-cuda-tier.md)); GLM-5.2 on six
  RTX 5090 with every expert resident, 9.0-9.2 tok/s
  ([benchmarks.md](docs/benchmarks.md)); DeepSeek V4 Flash on an RTX 5080,
  1.5-1.6 tok/s and a 3,324-token prompt in 90 s
  ([deepseek-v4.md](docs/deepseek-v4.md)).
- **Qwen3.6's DeltaNet layers on the card** (`Q36_DN_GPU=1`,
  opt-in). Each of Qwen3.6's 30 DeltaNet layers used to copy its data between
  the card and the CPU four times per token; now a decode token runs the whole layer
  on the card, with its recurrent state kept in VRAM. On an RTX 3070 with the
  dense layers in VRAM: 25.4 to 30.0 tok/s
  ([qwen36-cuda-tier.md](docs/qwen36-cuda-tier.md#the-deltanet-layer-on-the-card-q36_dn_gpu1)).
- **Older cards.** If the CUDA toolkit no longer compiles for your card (CUDA
  13 and a V100, in [#1852](https://github.com/JustVugg/colibri/issues/1852)),
  the setup sees it before building and uses the card through Vulkan, saying
  why; a CUDA 12.x toolkit brings the CUDA path back.
  DeepSeek V4's CUDA tier also builds for Pascal, Volta and Turing
  (`CUDA_ARCH=portable-pre-ampere NO_TC=1`).

All of it: [docs/cuda.md](docs/cuda.md).

### Intel GPUs (SYCL)

An Intel card on Linux (Arc Pro B-series, Arc B-series, Data Center GPU Max) runs the same engines through a SYCL backend built with oneAPI's compiler:
`coli setup --backend sycl` installs what is missing after asking, builds the engine and checks the card with Level Zero tests. Qwen3.6-35B-A3B is qualified on the Arc Pro B60,
one to four cards. Performance depends on expert placement and prompt length. What is measured, what is not ported and the switches: [docs/sycl.md](docs/sycl.md),
[docs/qwen36-sycl-tier.md](docs/qwen36-sycl-tier.md); the install flow: [docs/quickstart.md](docs/quickstart.md#intel-gpus-the-sycl-backend).

[Optional oneDNN attention](docs/sycl.md#optional-onednn-attention) handles eligible
FP16 KV prompt chunks on SYCL. Both the build and runtime switches default to off.
[Adaptive expert routing](docs/sycl.md#grouped-qwen36-experts) is opt-in for Qwen3.6.
It uses grouped CPU or GPU computation when some experts remain in host RAM.
The experimental 4× YaRN option covers direct Qwen3.6-35B-A3B text requests only.
The context limit includes generated tokens. Available memory and quality depend on the workload.

### Apple Silicon

A Metal backend does the expert math on the unified-memory GPU for several
engines ([docs/metal.md](docs/metal.md)). The release's macOS archive has
`colibri`, `inkling` and `kimi_k3` built with it: `COLI_METAL=1` (`K3_METAL=1`
for Kimi K3) turns it on, and without it they run on the CPU. From source,
build with `METAL=1`; the one-step setup builds for the CPU.

### Intel NPU (experimental)

On Windows laptops with an Intel Core Ultra NPU ("Intel AI Boost"), an opt-in
lane runs the routed experts of Inkling-2 GGUF **prompt chunks** on the NPU
through OpenVINO (`coli run --npu`, an `NPU=1` build and the optional
`coli_npu.dll` helper). Decode stays on the CPU, where it is faster. The lane
checks that its graphs really execute on the NPU, computes in fp16, and is
measured, limitations included, in [docs/intel-npu.md](docs/intel-npu.md).

<a id="system-one-mode-ask-a-closed-question"></a>

## System One: a decision with a probability

Most of what people ask a model for is a choice, not a paragraph: which queue,
which verdict, yes or no. `POST /v1/systemone` takes a state (text or JSON) and
typed questions, and answers each one with the probability of every allowed
option and a confidence. Nothing is generated, so no answer can fall outside
your list, and "the model is not sure" is a number you can put a threshold on.

```bash
curl -s http://127.0.0.1:8000/v1/systemone -H 'Content-Type: application/json' -d '{
  "state": "340 lines, 8 files, no tests. CI is green but nothing covers that path.",
  "questions": {
    "review": {"type": "choice", "instructions": "What should the reviewer do?",
               "criteria": {"merge": null, "request changes": null, "close": null}},
    "risky":  {"type": "noul", "instructions": "Is this change risky?"}}}'
```

A `choice` comes back with the chosen label, a probability for every label and a
`confidence` from 0 (flat) to 1 (certain); a `noul` with the probability of yes;
a `score` with the expected level.

Who answers:

- **Any chat model colibri runs**, by scoring: it reads the probability of each
  option instead of writing an answer. Many questions about one document read
  the document once: on Qwen3.6, four questions about one document came back
  5.7x faster than generating the same answers on the same CPU box.
- **Three decision models**, natively, in one forward pass with the calibration
  their authors fitted: [Laya](docs/laya.md) (Convai Innovations),
  [GLiNER2.5-Decide](docs/gliner_decide.md) (fastino) and [Clef](docs/clef.md)
  (Cloudflare; it also chats). Their sizes and speeds are in
  [the decision models table](#which-model-for-my-machine).

**Open WebUI and the Ollama clients.** `coli gateway` is Ollama's API (port 11434,
`/api/chat`, `/api/tags`, `/api/pull`, ...) in front of `coli serve`: Open WebUI, the
Ollama libraries and the editors that talk to Ollama run on colibri unchanged, with
the model switched by the request's name. [docs/openwebui.md](docs/openwebui.md).

**Switching from Jev.** The request and the reply are those of TypeSafe's Jev
API, so a Jev client switches to colibri by changing its base URL and nothing
else: `TYPESAFE_BASE_URL=http://127.0.0.1:8000` (the key it already sends is
accepted by a server started without `COLI_API_KEY`). The two official SDKs,
unmodified, are tested against `coli serve`.

The same mode is in the terminal (`/decide merge | request changes | close` in
`coli chat`) and on the chat's System One page. The request and reply in
full, the scoring rules and where it does not help:
[docs/systemone.md](docs/systemone.md).

## The chat in the browser

`coli web` starts the model and the chat in front of it, and opens the chat in the browser; so
does the one-step setup. `coli ui` opens the same chat next to a `coli serve` that already
runs, on this machine or another. Reasoning in its own block, the formulas a model writes in
LaTeX drawn as math, pictures for models with a vision tower (and Qwen-Image's edits of one),
documents (PDF, Word, OpenDocument, PowerPoint, web pages, text) read into the message, web
search, the expert map, a live monitor, System One, the Models page, and coding agents opened
already pointed at colibri. Seven languages, a light and a dark theme. See
[ui/README.md](ui/README.md).

<p align="center">
  <img src="docs/media/ui/ui-chat.png" width="900" alt="the chat UI: a question, the reasoning folded, the answer, and its speed">
</p>
<p align="center"><em>LFM3-VL-2B on an i5-13500's CPU, 32 tok/s.</em></p>

<p align="center">
  <img src="docs/media/ui/ui-monitor.png" width="900" alt="the monitor: the model's state, its speed, the tokens written, the prompt, the engine's CPU and RAM">
</p>
<p align="center"><em>The <strong>monitor</strong> while LFM3-VL-2B writes: 31.6 tok/s, the prompt read in 0.1 s, 2.1 GB of RAM.</em></p>

<p align="center">
  <img src="docs/media/ui/ui-experts.png" width="900" alt="the chat with the expert map open: a cell per expert in each of OLMoE's 16 blocks">
</p>
<p align="center"><em>OLMoE with the <strong>expert map</strong> open beside the chat: a cell per expert in each block, white when chosen in this step,
amber when used in this answer.</em></p>

<p align="center">
  <img src="docs/media/ui/ui-systemone.png" width="900" alt="the System One page: a pull request read once, a probability for every allowed answer, and how sure the model is">
</p>
<p align="center"><em><strong>System One</strong>: give the model a document and the only answers it may pick. Here Qwen3.6-35B on an RTX PRO 4000
reads a pull request that breaks a cache's size limit: <strong>request changes at 81%</strong>, entropy 0.56 (unsure), 98 tokens read, 0 generated.</em></p>

The monitor's **profiling** shows where each turn spent its time, phase by phase
(waiting for experts, their matmuls, attention, the LM head), turn after turn.

### The terminal UI

`coli tui` is the same chat in a terminal, one C file with no libraries: the
conversations, the answer streamed with its reasoning folded, the monitor (`F2`)
with the engine's CPU and RAM, the GPU and its VRAM and every turn's profile, the
expert map (`ctrl+e`), and the chat page's hummingbird, drawn as a picture where
the terminal draws sixel (Windows Terminal, foot, WezTerm). It attaches to a
running `coli serve`, or starts one with `--model`. See [docs/tui.md](docs/tui.md).
`coli chat` stays the classic chat, a line at a time, that a script or a pipe can drive too.

<p align="center">
  <img src="docs/media/tui/tui-chat.png" width="900" alt="the terminal UI: the conversations, a question, the reasoning folded, the answer, its speed, and the hummingbird on the input box">
</p>
<p align="center"><em>Qwen3.8-Flash-Next on an RTX PRO 4000 through <code>coli serve</code>, at a 64K context.</em></p>

## Use it from other apps

`coli serve` (which the setup starts for you) is one server with several APIs:

- **OpenAI-compatible**: `/v1/chat/completions`, `/v1/completions` and
  `/v1/models`, with streaming, JSON replies, stop sequences and logprobs;
- **Anthropic-compatible**: `/v1/messages`, so Claude Code and the Anthropic
  SDKs work against it;
- **tool calling** on every chat engine except Inkling and OLMoE, each in its
  model's native format ([the per-engine table](docs/api.md#tool-calling-support));
- **images in** on GLM-5.3-Flash, DeepSeek V4.1 Flash, MiMo-V2.6,
  Qwen3.8-Flash-Next, Qwen3.8-27B, LFM3-VL and Mistral-Large-4 (from a GGUF, with
  the `mmproj` file next to it): a path in a `coli chat` message, an
  attachment in `coli web` or `coli ui`, or an `image_url` part;
- **documents in** on every chat engine: `/file PATH` in `coli chat` (or
  `coli chat --file PATH`) sends a text file's or a PDF's text with the next
  message. Only a file named that way is read, never a path inside a message;
  it must be a regular file with a text suffix or `.pdf`, within 64 MiB and
  2 million characters. A PDF is parsed in a separate process with a time and
  memory limit, by `pdftotext` (poppler) or `pypdf`;
- **pictures out** with Qwen-Image-2.1 on `POST /v1/images/generations`, and a picture edited on
  `POST /v1/images/edits`,
  and drawn inside the terminal by `coli chat`
  ([qwen-image.md](docs/qwen-image.md));
- **decisions** on `POST /v1/systemone` ([above](#system-one-a-decision-with-a-probability));
- **several conversations at once** on every text engine: `coli serve
  --kv-slots N` keeps up to 16, each with its own cache, and decodes their next
  tokens together ([api.md](docs/api.md#isolated-kv-contexts)).

Coding CLIs and editors connect as to any OpenAI-compatible provider: base URL
`http://127.0.0.1:8000/v1`, the model id `coli status` prints, any non-empty key
([docs/api.md](docs/api.md#connect-a-coding-cli-or-editor)).

## How it works

<p align="center">
  <img src="docs/media/token-path.png" width="880" alt="route, union, place, overlap, learn">
</p>

Every layer of every token walks the same five steps: route, union, place,
overlap, learn. The design goal is that **placement only ever decides speed**:
the router's decisions and the weights' precision are the same whether an
expert answered from VRAM, from RAM or from disk.

<p align="center">
  <img src="docs/media/tiers.png" width="880" alt="VRAM, RAM and NVMe as three tiers of expert residency">
</p>

- **A JIT for weights.** A compiler JIT never compiles the whole program: it
  watches what runs and compiles the hot paths. colibri makes the same bet
  about weights. Measured routing heat decides which experts earn VRAM, RAM or
  disk: a per-layer LRU cache, plus a pinned hot set learned from your own
  conversations (`.coli_usage`, updated every turn). colibri gets faster the
  more you use it. It works because routing has measurable structure (the
  [expert atlas](https://github.com/JustVugg/colibri/issues/175)).
- **Never wait for the disk twice.** An expert's three matrices are read in one
  `pread`; a pool of loaders reads the missing experts while the resident ones
  compute; a batch of positions reads each expert once; a router-lookahead
  thread can prefetch the next layer (GLM-5.2's routing is 71.6% predictable
  one layer ahead). `DIRECT=1` (O_DIRECT) is often a large win on fast NVMe drives and
  neutral or worse on others: measure it on yours ([tuning.md](docs/tuning.md)).
- **More than one SSD.** `COLI_MODEL_MIRROR=/second/glm52_i4 ./coli chat --model /fast/glm52_i4`
  reads from a copy on a second drive. Two NVMe drives on independent
  controllers measured +37.5% decode; a partial mirror on a smaller drive works
  too ([multidisk.md](docs/multidisk.md)).
- **From a laptop to a rack.** On a 25 GB laptop every expert streams from
  disk, slowly and correctly; on a large host every expert is resident
  (`CUDA_EXPERT_GB=auto PIN_GB=all`) and the disk drops out of decoding.
  `COLI_NUMA=1` spreads the resident weights over the memory controllers of a
  multi-socket host, and a local cluster mode runs routed experts on other
  machines ([cluster.md](docs/cluster.md)).
- **A faithful model.** Every engine is checked in CI against its model's
  reference implementation on a tiny fixture. GLM-5.2's MLA attention keeps a
  compressed KV state (576 floats per token instead of 32,768, 57x smaller)
  that survives restarts, so a conversation reopens with no prompt to read
  again.
- **Speculation that earns its keep.** GLM-5.2's int8 MTP head drafts 2.2-2.8
  tokens per forward when it pays; Qwen3.8-Flash-Next's MTP head, on by default, adds
  16-20% with the same output, and prompt lookup 6-7% on code edits. Qwen3.6's
  head (`Q36_MTP=1`) takes its decode from 99.7-104.5 to 115.8-120.1 tok/s on
  CUDA and from 83.2-83.8 to 99.9-109.3 on Vulkan (an RTX PRO 4000). DeepSeek
  V4.1's DSpark head drafts as deep as its confidence says, and a gate skips the
  drafts that cannot pay. Where drafting costs more than it saves (DeepSeek V4)
  it stays off ([speculative.md](docs/speculative.md),
  [tuning.md](docs/tuning.md#speculation-and-reproducibility)).

The engine is one C file per model family (`c/colibri.c` for GLM-5.2) over
shared headers, with no BLAS and no Python at runtime: Python runs only the
setup, the launcher, the converters and the API gateway.

<a id="what-it-achieves"></a>

## Benchmarks

<p align="center">
  <img src="docs/media/ladder.png" width="880" alt="measured GLM-5.2 decode speed by hardware class">
</p>

The same engine and the same int4 container: the hardware only changes where
the experts live. GLM-5.2 decode, from [the full tables](docs/benchmarks.md):

- **6x RTX 5090, every expert resident:** 5.8-6.8 tok/s, 9.0-9.2 with selective
  NUMA interleave ([experiment log](docs/experiments/glm52-6x5090-2026-07-12.md));
- **128 GB, CPU only** (Ryzen AI Max+ 395): 1.83 tok/s warm
  ([#200](https://github.com/JustVugg/colibri/issues/200));
- **a single RTX 5070 Ti laptop-class box:** 1.07 tok/s
  ([#273](https://github.com/JustVugg/colibri/issues/273));
- **the 25 GB laptop where this started:** 0.05-0.1 tok/s cold, the honest
  floor.

### Three backends on one machine

An i5-13500 with 62 GB of RAM and an RTX PRO 4000 Blackwell SFF (24 GB, 70 W),
each model served by `coli serve`: a fresh 450-token prompt, then a 128-token
streamed answer, the request's HTTP included; the better of two runs, tok/s.

| GGUF | CUDA prompt | CUDA decode | Vulkan prompt | Vulkan decode | CPU prompt | CPU decode |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.6-35B-A3B UD-Q4_K_M | 3,491 | 104.8 | 2,076 | 92.9 | 122.6 | 13.9 |
| LFM3-VL-2B Q4_K_M | 12,317 | 235.1 | 8,174 | 214.1 | 286.5 | 34.5 |
| OLMoE-1B-7B-0125-Instruct Q4_K_M | 10,418 | 354.6 | 6,867 | 299.4 | 279.9 | 47.4 |
| LFM3-VL-2B F16 | 11,524 | 103.4 | 7,767 | 99.3 | 49.7 | 6.4 |
| Qwen3.8-Flash-Next IQ2_XS (68 GB: the experts the card cannot hold stay in RAM) | 217.1 | 51.4 | 214.3 | 50.6 | 38.3 | 9.3 |

### Large models on the same machine

Machine D again, each model from its published GGUF through `coli serve`: what
neither the card nor the RAM holds comes from the two NVMe drives. Tokens per
second, from each model's page:

| GGUF | size | backend | prompt | decode |
|---|---:|---|---:|---:|
| Inkling-Small UD-IQ2_XXS | 77 GB | Vulkan | 15.1-33.1 | 10.92-11.53 ([vulkan.md](docs/vulkan.md)) |
| Qwen3.8-Flash-Next UD-IQ3_XXS | 84 GB | CUDA | 478-492 | 41.5 † |
| Qwen3.8-Flash-Next UD-IQ3_XXS | 84 GB | Vulkan | 276 | 33.0-33.4 † |
| MiMo-V2.6-Flash Q2_K_S | 106 GB | CUDA | 2,832 tokens in 86.9 s | 5.4-8.7 ([cuda.md](docs/cuda.md#mimo-v26-on-cuda-every-layer-on-the-cuda-chain-mimo_cuchainh)) |
| MiMo-V2.6-Flash Q2_K_S | 106 GB | Vulkan | 8.2 | 7.8 ([gguf.md](docs/gguf.md)) |
| DeepSeek V4 Flash 0731 UD-IQ2_XXS | 85 GB | Vulkan | 19.7-20.4 | 6.18-6.25 ([vulkan.md](docs/vulkan.md)) |
| DeepSeek V4 Flash UD-IQ1_S | 83 GB | CUDA | 54.6-59.2 | 9.4-11.3 ‡ |
| DeepSeek V4 Flash UD-IQ1_S | 83 GB | Vulkan | 21.1-21.3 | 6.6-7.1 ‡ |
| DeepSeek V4.1 Flash UD-IQ1_S | | Vulkan | 31.8 over 3,403 tokens | 5.01-5.29 ([deepseek-v41.md](docs/deepseek-v41.md)) |
| GLM-5.3-Flash UD-IQ2_XXS | 95 GB | CUDA | 17.1-17.5 | 5.2 † |
| GLM-5.3-Flash UD-IQ2_XXS | 95 GB | Vulkan | 20.9-23.4 | 5.2-6.0 ‡ |
| Muse Spark Open UD-IQ1_S | 176 GB | Vulkan | 5.0-5.3 | 1.55-1.58 ([qwen36.md](docs/qwen36.md#muse-spark-open)) |
| Mistral-Large-4 UD-IQ1_S | 233 GB | CUDA | 240 tokens in 66-82 s | 1.34-1.36 ([mistral-large4.md](docs/mistral-large4.md)) |
| GLM-5.2 UD-IQ1_S | 202 GB | Vulkan | | 0.633-0.658 ([gguf.md](docs/gguf.md)) |
| Kimi K3 UD-IQ1_S | 594 GB | Vulkan | 31 tokens in 46.5 s | 0.349 ([gguf.md](docs/gguf.md)) |

† Measured for 2.2.0 on machine D: a 1000-token prompt, then 300 tokens of decode.
‡ Measured for 2.3.0 on machine D the same way, four answers a server: the prompt after the first
answer, the decode of the later ones.

### Long contexts and agents

- **A 256k context at the speed of 64k.** Qwen3.8-Flash-Next IQ2_XS on the CUDA
  chain of machine D, at a context of 262,144 tokens: prompt 15.6 -> 151 tok/s,
  decode 9.6 -> 42.9 (the RAM plan at one prompt segment, K/V in float16 on the
  card; at 65,536 it reads 208 and decodes 52.2, at 131,072 190 and 51.9)
  ([qwen38.md](docs/qwen38.md)).
- **An agent's turns read only what is new.** A short request between two turns
  (an agent asking for the conversation's title) parks the conversation instead
  of taking its state, on every engine (`COLI_PARK`). Hermes Agent's second turn
  on Qwen3.8-Flash-Next, 14,810 tokens: 86 s -> 4.9 s
  ([qwen38.md](docs/qwen38.md#an-agents-turns)).
- **KV caches in float16**: GLM-5.3 at 131,072 tokens holds 11.9 GB instead of
  23.9 ([CHANGELOG](CHANGELOG.md)).

Quality is measured, not assumed: the int4 container's cost and the
quantization ablations are in
[benchmarks.md](docs/benchmarks.md#quality-benchmark). To add your machine,
run `coli speedtest` (or type `/benchmark` in the chat page) and post its report,
which opens as a pre-filled issue; for numbers beyond it, follow
[the benchmark protocol](docs/benchmarking.md).

## Install by hand

<a id="1-get-colibri"></a>

**1. The program.** Take the archive for your platform from
[Releases](https://github.com/JustVugg/colibri/releases) (Linux x86_64 and aarch64,
macOS, Windows; no compiler needed, only [Python 3](https://www.python.org/downloads/)
for the launcher and the API) and unpack it, then `python3 coli info`. The Linux
and Windows engines have Vulkan built in, with their `shaders/` beside them, and
the macOS ones Metal; for an NVIDIA card on Windows add the CUDA archive. The
aarch64 archive (a Raspberry Pi 4 or 5, Graviton, Ampere) is plain armv8-a and runs on
the CPU: a core with the dot-product instructions is faster with an engine built on it
([quickstart](docs/quickstart.md)). Or build from source with `gcc` (or clang) and
OpenMP; on FreeBSD x86-64, `gmake` builds with the base system's clang and its OpenMP:

```bash
git clone https://github.com/JustVugg/colibri && cd colibri/c
./setup.sh                                # checks gcc/OpenMP, builds, self-tests
make qwen36 VK=1                          # one engine, here with Vulkan (CUDA=1 for CUDA)
```

<a id="2-get-the-model"></a>

**2. A model.** Any download in [the tables above](#which-model-for-my-machine):
the setup's ids map to Hugging Face repositories, and each model's page has the
download and conversion command. For GLM-5.2 use the group-scaled (gs64)
container with the int8 MTP head,
[`mastouri/GLM-5.2-colibri-int4-g64-with-int8-mtp`](https://huggingface.co/mastouri/GLM-5.2-colibri-int4-g64-with-int8-mtp)
(429 GB), or [`Justvugg/GLM-5.3-colibri-int4-g64`](https://huggingface.co/Justvugg/GLM-5.3-colibri-int4-g64)
for GLM-5.3 (419 GB, no MTP head). Not the older per-row int4 mirrors: they
measure about 9 points worse on quality and caused the looping answers of
[#455](https://github.com/JustVugg/colibri/issues/455). `./coli convert --model
/nvme/glm52_i4` builds the same container from the FP8 release, shard by shard,
without ever needing its 756 GB on disk at once. How to check the MTP head and
the rest: [quickstart.md](docs/quickstart.md#3-get-the-model). A GGUF you
already have needs no conversion: `./coli import` its first file
([above](#from-a-gguf)).

<a id="3-run-it"></a>

**3. Run it.** From `c/` in a source checkout, or from the unpacked release.
The launcher reads the model's `config.json` and picks the engine and its chat
template, so the commands are the same for every model:

```bash
./coli chat  --model /nvme/qwen36          # the classic chat in the terminal, a line at a time (scripts and pipes too)
./coli web   --model /nvme/qwen36          # API + the chat UI, opens a browser
./coli serve --model /nvme/qwen36          # the API alone
./coli plan  --model /nvme/qwen36          # where the model will live: VRAM, RAM, disk
./coli doctor --model /nvme/qwen36         # read-only check: is everything ready?
./coli tune  --model /nvme/qwen36          # measure and save this machine's fastest safe settings
./coli speedtest                           # speed test of the running model: a report to paste into an issue
./coli import /nvme/Flint-UD-Q4_K_XL.gguf  # a GGUF: writes Flint-UD-Q4_K_XL.colibri next to it
./coli ui                                  # the chat UI alone, next to a running coli serve
./coli tui                                 # the full-screen chat in the terminal, with the monitor and the expert map (on a running coli serve, or --model)
```

On Windows a release archive ships `coli.cmd` (`coli.cmd chat --model
D:\qwen36`); from a source checkout use `py -3 c\coli`. The `.exe` files are
the engines, not the launcher. Every option and variable:
[SETTINGS.md](docs/SETTINGS.md), [ENVIRONMENT.md](docs/ENVIRONMENT.md).

## Research, and how to help

colibri wants frontier models to depend less on scarce hardware and to cost
less to run. That means changing how weights are stored and moved, deciding
what lives in VRAM, RAM or storage, overlapping CPU and GPU work, and testing
new ways to decode. Nothing is kept because it is conventional, and nothing is
adopted because a microbenchmark looks fast: the deciding result is end-to-end
inference on real machines, with quality measured alongside speed. The open
questions:

| hypothesis | evidence so far | experiment still needed |
|---|---|---|
| Routing history can place experts better than plain LRU | learned pins improve repeated workloads, but can overfit a prompt | held-out, cross-session A/Bs across coding, chat, multilingual, and long-context workloads |
| Multiple SSDs can turn independent bandwidth into decode speed | two independent NVMe drives measured +37.5% decode; a slower third drive was neutral after weighted striping ([measurements](docs/multidisk.md#what-has-been-measured)) | reproduce across drive speeds, controller layouts, and cache states |
| A hardware-aware planner can approach each machine's best configuration automatically | RAM/VRAM budgets and several backends are detected today, and the setup picks the build | compare the generated plan with a controlled parameter sweep across laptops, workstations, NUMA hosts, and multi-GPU systems |
| Lossless or quality-bounded representations can reduce weight movement enough to matter | format and quantization ablations exist, with correctness/quality gates | reproduce quality, bytes moved, latency, and cost per useful token together, not compression ratio alone |
| Routing-aware speculation can pay before near-full residency | MTP and grammar drafts work, but MTP has also measured a 32% loss around 85% expert hit | map the break-even surface across acceptance, expert hit rate, batch union, and draft depth |
| CPU/GPU overlap can hide transfer and synchronization rather than merely move the bottleneck | CUDA, Metal and Vulkan wins exist, but fast CPUs, integrated GPUs and low residency can erase them | per-stage profiles and one-variable A/Bs across PCIe, unified-memory, and full-resident machines, and more discrete cards for the Vulkan tier and chain than the one measured (an RTX PRO 4000) |

Want to help? Pick a row and publish the negative results too. Record the
hardware, commit, model, exact command, prompt, cache state, throughput, time
to first token, expert hit rate, bytes read and a quality check; change one
variable, repeat, and attach the raw logs. Start with
[CONTRIBUTING.md](CONTRIBUTING.md) and [the benchmark protocol](docs/benchmarking.md),
then [open an issue](https://github.com/JustVugg/colibri/issues/new). A
well-controlled failure is worth more here than an unexplained fast number.

## Documentation

| topic | doc |
|---|---|
| The one-step setup and the manual install, every platform | [quickstart.md](docs/quickstart.md) |
| Setting up through an AI assistant, and the MCP server | [AI_SETUP.md](docs/AI_SETUP.md), [MCP_SERVER.md](docs/MCP_SERVER.md) |
| The API: OpenAI, Anthropic, tools, KV slots | [api.md](docs/api.md) |
| System One and the decision models | [systemone.md](docs/systemone.md), [laya.md](docs/laya.md), [gliner_decide.md](docs/gliner_decide.md), [clef.md](docs/clef.md) |
| GGUF files: the architectures, the two modes, what each engine does with the blocks | [gguf.md](docs/gguf.md) |
| The models on the Qwen3.6 engine (Flint, Muse Spark Open, LFM3-VL) and Mistral-Large-4 | [qwen36.md](docs/qwen36.md), [mistral-large4.md](docs/mistral-large4.md) |
| The chat UI (`coli ui`) | [ui/README.md](ui/README.md) |
| The terminal UI (`coli tui`) | [tui.md](docs/tui.md) |
| Vulkan: the expert tier, the dense chain, cards without Resizable BAR | [vulkan.md](docs/vulkan.md) |
| CUDA, and Qwen3.6's CUDA tier | [cuda.md](docs/cuda.md), [qwen36-cuda-tier.md](docs/qwen36-cuda-tier.md) |
| Intel GPUs (SYCL), and Qwen3.6's tier on them | [sycl.md](docs/sycl.md), [qwen36-sycl-tier.md](docs/qwen36-sycl-tier.md) |
| Apple Silicon, Windows | [metal.md](docs/metal.md), [windows.md](docs/windows.md) |
| NPUs: Intel (OpenVINO), AMD Ryzen AI (XDNA2) | [intel-npu.md](docs/intel-npu.md), [xdna.md](docs/xdna.md) |
| Tuning, the learning cache, prefetch | [tuning.md](docs/tuning.md) |
| Speculative decoding: the MTP heads, prompt lookup, the gate | [speculative.md](docs/speculative.md) |
| Several SSDs, several machines | [multidisk.md](docs/multidisk.md), [cluster.md](docs/cluster.md) |
| Benchmarks and how to measure | [benchmarks.md](docs/benchmarks.md), [benchmarking.md](docs/benchmarking.md) |
| Every option and environment variable | [SETTINGS.md](docs/SETTINGS.md), [ENVIRONMENT.md](docs/ENVIRONMENT.md) |
| Grammar-forced drafts, and the experimental embedding ABIs | [grammar-draft.md](docs/grammar-draft.md), [segment-runtime.md](docs/segment-runtime.md), [edge-runtime.md](docs/edge-runtime.md) |

## Repo layout

```
start-here.sh, START-HERE.bat   the one-step setup (Linux and macOS, Windows)
Makefile                        root build/check entry point
c/
├── colibri.c             GLM-5.2/5.3, Mistral-Large-4  (make glm)
├── glm53.c               GLM-5.3-Flash  (make glm53)
├── inkling.c             Inkling  (make inkling)
├── kimi_k3.c             Kimi K3  (make kimi_k3)
├── deepseek_v4.c         DeepSeek V4 Flash  (make deepseek-v4)
├── deepseek_v41.c        DeepSeek V4.1 Flash  (make deepseek_v41)
├── mimo.c                MiMo-V2.6 Flash and Pro  (make mimo)
├── qwen38.c              Qwen3.8-Flash-Next  (make qwen38)
├── qwen36.c              Qwen3.6, Qwen3-Coder, Qwen3.8-27B, Flint, Muse Spark,
│                         LFM3-VL, Clef  (make qwen36)
├── olmoe.c               OLMoE  (make olmoe)
├── qwenimage.c           Qwen-Image-2.1  (make qwenimage)
├── laya.c                Laya  (make laya)
├── gliner_decide.c       GLiNER2.5-Decide  (make gliner_decide)
├── tui.c                 the terminal UI, a client of coli serve  (make colibri-tui)
│
├── st.h, quant.h, idot.h        safetensors reads, container decoders, integer kernels
├── expert_ffn.h, expert_store.h routed-expert kernel and streaming expert cache
├── tok.h, json.h, compat.h      tokenizer, JSON, Windows/macOS shims
├── route_trace.h, kv_prefix.h   routing telemetry (.coli_usage), KV prefix reuse
├── gguf.h, park.h               GGUF reader, a conversation parked between an agent's turns
├── decide_serve.h               the decision engines' side of System One
│
├── backend_cuda.*, cu_tier.h, cuda_chain.cu   optional CUDA tier and chains (CUDA=1)
├── backend_metal.*       optional Metal tier  (METAL=1)
├── backend_vulkan.*, vk_tier.c, vk_chain.c   optional Vulkan tier and dense chain (VK=1)
│
├── coli                  user-facing CLI
├── setup_*.py            the one-step setup: hardware, catalog, downloads, flow
├── mcp_server.py         the MCP server (coli mcp)
├── openai_server.py      OpenAI- and Anthropic-compatible HTTP gateway
├── resource_plan.py      RAM/VRAM planner behind coli plan and coli doctor
├── tools/                conversion, fixtures and benchmarks
└── tests/                dependency-free C and Python tests
ui/                       the chat UI (coli web, coli ui)
desktop/                  Tauri desktop shell around the chat UI
docker/                   container images
docs/                     reference docs, experiments, media
site/                     the website
```

**One `.c` per model family, over shared single headers.** An engine owns its
architecture and nothing else; anything two engines both need lives in a header
they both include, so a fix reaches all of them at once. From the repository
root, `make`, `make check` and `make clean` delegate to the engine Makefile.

## Supporting the project

colibri started as a one-person project on a 12-core laptop with 25 GB of RAM;
today its numbers come from a community of real machines. If it is useful to
you:

- star the repository and share it;
- open issues with benchmark numbers from your hardware: datapoints move this
  project more than anything else;
- join the [Discord community](https://discord.gg/RXV83nSZdk) to discuss
  experiments, hardware results and research directions;
- reach out through GitHub issues to sponsor development or donate hardware.

## Why "colibrì"

The hummingbird weighs a few grams, hovers in place, and visits a thousand
flowers a day. This engine keeps a 744-billion-parameter giant alive on
hummingbird rations: 25 GB of RAM, twelve CPU cores, and a lot of disk patience.

## Acknowledgements

colibri is an engine; the minds it runs are a gift. Thank you to the teams who
release their weights in the open: **Z.ai** (GLM), **Moonshot AI** (Kimi),
**Alibaba Qwen**, **DeepSeek**, **Xiaomi** (MiMo), **Thinking Machines**
(Inkling), **Allen AI** (OLMoE), **Convai Innovations** (Laya), **fastino**
(GLiNER2.5-Decide) and **Cloudflare** (Clef); to the people who publish
converted containers; and to every contributor who benchmarked, bisected,
replicated an atlas run or sent a patch. Third-party code in this repository
and its licences: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The project's expert placement, compression, and routing experiments also build
on ideas and evidence from the following open research and systems work:

- [REAP](https://github.com/CerebrasResearch/reap) and
  [EASY-EP](https://github.com/RUCAIBox/EASYEP) for output-aware and
  domain-specific expert importance.
- [SERE](https://github.com/JL-Cheng/SERE) for similarity-based expert
  re-routing, and [ReMoE](https://github.com/BUAA-OSCAR/ReMoE) for
  cache-locality-aware router fine-tuning.
- [MC-SMoE](https://github.com/UNITES-Lab/MC-SMoE) for routing-guided expert
  merging and compression.
- [MoBE](https://github.com/inclusionAI/MoBE) and
  [D²-MoE](https://github.com/lliai/D2MoE) for shared expert bases and
  low-rank expert deltas.
- [HybriMoE](https://github.com/PKU-SEC-Lab/HybriMoE) for hybrid CPU/GPU expert
  scheduling, [ScMoE](https://arxiv.org/abs/2404.05019) for overlapping expert
  communication with computation, and
  [OD-MoE](https://arxiv.org/abs/2512.03927) for distributed on-demand expert
  loading.
- [vLLM](https://github.com/vllm-project/vllm),
  [llama.cpp](https://github.com/ggml-org/llama.cpp), and
  [kTransformers](https://github.com/kvcache-ai/ktransformers) for the open
  inference systems and expert-offload work that make comparisons reproducible.

The engine also stands on concrete engineering work, not only ideas. Each of
these is used or reimplemented in the tree today:

- [safetensors](https://github.com/huggingface/safetensors): the container
  every engine reads (`c/st.h`), including its fp8 and I64 dtypes.
- [tiktoken](https://github.com/openai/tiktoken): `c/tok.h` reimplements its
  `byte_pair_encode` exactly, merging the adjacent pair whose concatenation has
  the lowest vocab id, so a tiktoken-derived vocabulary needs no merges list.
- [llama.cpp](https://github.com/ggml-org/llama.cpp): the GBNF grammar subset
  in `c/grammar.h` follows its syntax and its set-of-stacks PDA, and the Metal
  path borrows its `newBufferWithBytesNoCopy` residency trick.
- [vLLM](https://github.com/vllm-project/vllm): the reference for output
  semantics the engine matches position by position (e.g. where the final norm
  lands relative to the LM head).
- [transformers](https://github.com/huggingface/transformers): the oracle:
  CI reproduces a random-init model token for token against it.
- [DietGPU](https://github.com/facebookresearch/dietgpu): the GPU ANS codec
  behind the experimental compressed expert tier (`COLI_ANS`).
- [rocWMMA](https://github.com/ROCm/rocWMMA): the HIP backend maps CUDA's
  `nvcuda::wmma` fragment/mma_sync API onto it (`c/backend_gpu_compat.h`), which
  is what lets one .cu source compile for both vendors.

## License

Apache 2.0, Copyright 2026 Vincenzo Fornaro. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Each model keeps the licence its authors gave it (GLM-5.2 weights are released by Z.ai under MIT; Qwen-Image-2.1 is for non-commercial use only).

## Community macOS app

[Colibri for macOS](https://github.com/Satoru-ita/colibri-macos) is an independently maintained SwiftUI client for Apple Silicon Macs running macOS 26 or later. Its [releases](https://github.com/Satoru-ita/colibri-macos/releases) include the app and installation information.
