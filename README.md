<p align="center">
  <img src="assets/colibri-logo.svg" width="480" alt="colibrì: tiny engine, immense model">
</p>

<h3 align="center">Very large AI models on the computer you already have.</h3>
<p align="center">Chat, code and pictures, on your own machine. Free and open source, no account.</p>

<p align="center">
  <a href="#install"><b>Install</b></a> · <a href="#models">Models</a> · <a href="#hardware">Hardware</a> ·
  <a href="#apps">Apps</a> · <a href="#help">Help</a> · <a href="#support-colibri">Support</a>
</p>

<p align="center">
  <a href="https://github.com/JustVugg/colibri/releases/latest"><img src="https://img.shields.io/github/v/release/JustVugg/colibri?label=download&color=2ea043" alt="Download colibri"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/JustVugg/colibri" alt="Apache 2.0 license"></a>
  <a href="https://justvugg.github.io/colibri"><img src="https://img.shields.io/badge/website-justvugg.github.io%2Fcolibri-1f6feb" alt="Website"></a>
  <a href="https://discord.gg/RXV83nSZdk"><img src="https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=fff" alt="Discord"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="README.fa.md">Persian</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.zh-TW.md">繁體中文</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.pt-BR.md">Português (Brasil)</a> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a></sub></p>

A mixture-of-experts model of hundreds of billions of parameters uses only a small part of itself for each word. colibri
keeps that part in RAM or on the graphics card and reads the rest from the disk when the model asks for it, so models
far larger than your memory run on an ordinary computer. Nothing leaves your machine.

<a id="get-started"></a>

## Install

### Desktop app

**[Download colibri for Windows, Linux or Mac →](https://github.com/JustVugg/colibri/releases/latest)**

Install the app, choose a model, and start chatting. On first start the app downloads the engine for your computer and
the model, measures which backend is fastest there and starts it. The installers are not signed yet: if Windows or
macOS warns, see [the app's guide](desktop/README.md#the-installers).

<sub>Files: `colibri-<version>-windows-x86_64-setup.exe` · `colibri-<version>-macos-arm64.dmg` ·
`colibri-<version>-linux-x86_64.AppImage` · `colibri-<version>-linux-x86_64.deb` · `colibri-<version>-linux-aarch64.deb`</sub>

<p align="center">
  <img src="docs/media/desktop/desktop-chat.png" width="900" alt="the colibri window: a question, the reasoning folded, the answer and its speed">
</p>

### Terminal

Prefer the terminal? Install colibri, then run **`colibri launch`**. Nothing is compiled and nothing else is installed:
colibri brings its own Python, and the engine for your computer comes when it is needed.

**Linux / Mac**

```sh
curl -fsSL https://github.com/JustVugg/colibri/releases/latest/download/install.sh | sh
```

**Windows PowerShell**

```powershell
irm https://github.com/JustVugg/colibri/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
colibri launch
```

It asks which model, where to put it, the context and who may use it, then downloads and serves it.
[Terminal guide](docs/install.md).

[From the source code](docs/guide.md#get-started-in-one-step) (`./start-here.sh`, `START-HERE.bat`) ·
[Build by hand](docs/guide.md#install-by-hand) · [Docker](docker/README.md)

## Models

Choose a model in the app or with `colibri launch`: it downloads the files and says whether your computer is big enough.
**Memory** is your RAM and your graphics card's memory added together. The first number starts the model, the second runs
it at full speed. A model larger than your memory still runs: the parts it does not hold are read from the disk, so a
fast SSD matters.

**Fits a normal computer**

<details>
<summary><b>Qwen4-35B-A3B</b> · chat, pictures and tools · from 8 GB</summary>

| Version | Download | Memory: to start · best |
| --- | --- | --- |
| UD-Q4_K_XL (Unsloth) | 37.1 GB | 10 GB · 28 GB |
| GSQ-RCO IQ3_XXS (ISTA-DASLab) | 38.2 GB | 8 GB · 18 GB |

The download includes the n-gram table, read a few rows at a time from the disk. [Guide](docs/qwen38.md#qwen4-35b-a3b)

</details>

<details>
<summary><b>Qwen3.6-35B-A3B</b> · chat and tools · from 10 GB</summary>

| Version | Download | Memory: to start · best |
| --- | --- | --- |
| colibri int4 | 23.1 GB | 10 GB · 20 GB |

Unsloth's GGUF files run too, also the one with the MTP head (faster answers). [Guide](docs/qwen36.md)

</details>

<details>
<summary><b>Qwen3-Coder-30B-A3B</b> · code and tools · from 7 GB</summary>

| Version | Download | Memory: to start · best |
| --- | --- | --- |
| UD-Q4_K_XL (Unsloth) | 17.7 GB | 8 GB · 18 GB |
| UD-Q3_K_XL (Unsloth) | 13.8 GB | 7 GB · 15 GB |
| colibri int4 | 19.4 GB | 8 GB · 18 GB |

</details>

<details>
<summary><b>Inkling-2-Mini</b> · chat and pictures · from 4 GB</summary>

| Version | Download | Memory: to start · best |
| --- | --- | --- |
| UD-Q4_K_XL (Unsloth) | 18.3 GB | 6 GB · 21 GB |
| UD-IQ2_XXS (Unsloth) | 9.1 GB | 4 GB · 12 GB |

[Guide](docs/inkling.md)

</details>

<details>
<summary><b>Qwen3.8-27B</b> · a dense model: chat and tools · from 10 GB</summary>

| Version | Download | Memory: to start · best |
| --- | --- | --- |
| UD-Q4_K_XL (Unsloth) | 17.7 GB | 20 GB · 24 GB |
| UD-IQ2_XXS (Unsloth) | 8.6 GB | 10 GB · 12 GB |

</details>

<details>
<summary><b>Flint</b> · chat · from 7 GB</summary>

| Version | Download | Memory: to start · best |
| --- | --- | --- |
| UD-Q4_K_XL (Unsloth) | 25.1 GB | 8 GB · 28 GB |
| UD-Q3_K_XL (Unsloth) | 18.5 GB | 7 GB · 21 GB |

</details>

<details>
<summary><b>Small models</b> · Ternary-Bonsai-2.5, Qwen3.5, Qwen3, LFM3-VL, OLMoE · from 2 GB</summary>

| Version | Download | Memory: to start · best |
| --- | --- | --- |
| Ternary-Bonsai-2.5-27B Q2_0 | 7.9 GB | 10 GB · 12 GB |
| Ternary-Bonsai-2 9B · 4B, Q2_0 | 2.6 GB · 1.2 GB | 4 GB · 3 GB to start |
| Qwen3.5 9B · 4B · 2B · 0.8B, Q4_K_M | 5.7 · 2.7 · 1.3 · 0.5 GB | 7 · 5 · 3 · 2 GB to start |
| Qwen3 4B · 1.7B · 0.6B, Q4_K_M | 2.5 · 1.1 · 0.4 GB | 4 · 3 · 2 GB to start |

LFM3-VL-2B (Liquid AI, pictures) and OLMoE-1B-7B (AllenAI) run from their published GGUF files.

</details>

**Larger than your memory**

<details>
<summary><b>Qwen3.8-Flash-Next</b> · chat and tools · from 16 GB</summary>

| Version | Download | Memory: to start · best |
| --- | --- | --- |
| UD-IQ2_XS (Unsloth) | 80 GB | 16 GB · 54 GB |
| UD-IQ3_XXS (Unsloth) | 88 GB | 16 GB · 62 GB |
| FP8, the original | 186 GB | 24 GB · 32 GB |

[Guide](docs/qwen38.md)

</details>

<details>
<summary><b>DeepSeek V4 Flash and DeepSeek V4.1 Flash</b> · chat with a context of up to 1M tokens · from 16 GB</summary>

| Version | Download | Memory: to start · best |
| --- | --- | --- |
| V4 Flash REAP 150B (fewer experts) | 85 GB | 16 GB · 32 GB |
| V4 Flash UD-Q2_K_XL (Unsloth) | 97 GB | 16 GB · 32 GB |
| V4 Flash, the original | 167 GB | 16 GB · 32 GB |

V4.1 Flash runs from Unsloth's or ISTA-DASLab's GGUF files, the engram table in the same files or in one of its own. [V4 guide](docs/deepseek-v4.md) · [V4.1 guide](docs/deepseek-v41.md)

</details>

<details>
<summary><b>GLM-5.2/5.3 and GLM-5.3-Flash</b> · chat and tools · from 16 GB</summary>

| Version | Download | Memory: to start · best |
| --- | --- | --- |
| GLM-5.3-Flash UD-IQ2_XXS (Unsloth) | 102 GB | 16 GB · 32 GB |
| GLM-5.3, colibri int4 | 419 GB | 16 GB · 24 GB |
| GLM-5.2, colibri int4 with its MTP head | 429 GB | 16 GB · 24 GB |

Unsloth's GLM-5.2 and GLM-5.3 GGUF files run too. [GLM-5.3-Flash guide](docs/glm53-flash.md)

</details>

<details>
<summary><b>MiMo-V2.6 Flash and Pro</b> · chat · from 16 GB</summary>

| Version | Download | Memory: to start · best |
| --- | --- | --- |
| Flash IQ2_XXS | 112 GB | 16 GB · 32 GB |
| Flash, the original | 172 GB | 32 GB · 52 GB |
| Pro, the original | 564 GB | 54 GB · 64 GB |

[Guide](docs/mimo.md)

</details>

<details>
<summary><b>Kimi K3 and K3.1 Pro</b> · chat and tools · from 32 GB</summary>

| Version | Download | Memory: to start · best |
| --- | --- | --- |
| K3, the original | 1561 GB | 32 GB · 64 GB |
| K3.1 Pro, the original | 1561 GB | 32 GB · 64 GB |

Unsloth's GGUF files run too. [Guide](docs/kimi_k3.md)

</details>

<details>
<summary><b>Inkling and Inkling-2-Small</b> · chat and pictures · from 120 GB</summary>

| Version | Download | Memory: to start · best |
| --- | --- | --- |
| Inkling, colibri int4 | 514 GB | 120 GB · 128 GB |

Inkling-2-Small and Inkling-Small run from Unsloth's GGUF files. [Guide](docs/inkling.md)

</details>

<details>
<summary><b>More large models</b> · Mistral-Large-4, Muse Spark Open, NemoChonk-Nano, Hy4-Flash, Ergo</summary>

- **Mistral-Large-4** (1T, pictures), from Unsloth's GGUF files · [guide](docs/mistral-large4.md)
- **Muse Spark Open** (816B), from Unsloth's GGUF files
- **NemoChonk-Nano** (95B, pictures), from Unsloth's GGUF files or Mistral's release · [guide](docs/nemochonk.md)
- **Hy4-Flash** (Tencent, pictures), from AngelSlim's GGUF files
- **Ergo** (1.1T), from its GGUF file · [guide](docs/ergo.md)

</details>

**Pictures and decisions**

<details>
<summary><b>Qwen-Image-2.1</b> · makes pictures from text · from 12 GB</summary>

| Version | Download | Memory: to start · best |
| --- | --- | --- |
| Qwen-Image-2.1 | 33.1 GB | 12 GB · 18 GB |
| Qwen-Image-2.1-Turbo (fewer steps) | 32.5 GB | 12 GB · 18 GB |

[Guide](docs/qwen-image.md)

</details>

<details>
<summary><b>Laya, GLiNER2.5-Decide, Clef</b> · answer a question with a probability</summary>

Small models that classify, extract or decide, through [System One](docs/systemone.md).

</details>

colibri reads the published GGUF files as they are ([GGUF](docs/gguf.md)), or its own int4.
Not sure what fits? [Choose a model for your computer](docs/guide.md#which-model-for-my-machine).

<a id="gpus"></a>

## Hardware

| Hardware | Systems | Guide |
| --- | --- | --- |
| **No graphics card**: every engine runs on the CPU | Windows, Linux, macOS | [CPU](docs/guide.md#no-gpu-needed) |
| **NVIDIA** GeForce RTX, RTX PRO and data-center cards (CUDA) | Windows, Linux | [CUDA](docs/cuda.md) · [Windows](docs/windows.md) |
| **Any GPU with Vulkan 1.2**: AMD, Intel, NVIDIA, integrated or discrete | Windows, Linux | [Vulkan](docs/vulkan.md) |
| **AMD** Radeon and Instinct with ROCm (HIP) | Linux, Windows | [HIP](GPU_BACKENDS.md) |
| **Apple Silicon** (Metal) | macOS | [Mac](docs/metal.md) |
| **NVIDIA DGX Spark** | Linux ARM64 | [DGX Spark](docs/dgx-spark.md) |

A fast NVMe drive helps the large models most: for them the disk sets the speed.

<a id="use-it-from-other-apps"></a>

## Apps

**Claude Code · Codex CLI · opencode · pi · aider · Cline · Continue**, and anything that speaks the OpenAI or Anthropic
API.

Run **`colibri connect`** to see the settings for your app. [API](docs/api.md) · [MCP server](docs/MCP_SERVER.md)

## Help

[The guide](docs/guide.md) · [All guides](docs) · [If something goes wrong](docs/guide.md#if-something-goes-wrong) ·
[Report a bug](https://github.com/JustVugg/colibri/issues/new/choose) · [Discord](https://discord.gg/RXV83nSZdk) ·
[Benchmarks](docs/guide.md#benchmarks) · [How it works](docs/guide.md#how-it-works) · [Contribute](CONTRIBUTING.md)

<a id="supporting-the-project"></a>

## Support colibri

<p align="center">
  <a href="https://www.buymeacoffee.com/justvugg"><img src="https://img.buymeacoffee.com/button-api/?text=Buy%20me%20a%20coffee&emoji=&slug=justvugg&button_colour=FFDD00&font_colour=000000&font_family=Poppins&outline_colour=000000&coffee_colour=ffffff" alt="Buy me a coffee" height="40"></a>
</p>

colibri started as a one-person project on a laptop. Star the repository and share it, and send your measurements in a
[performance report](https://github.com/JustVugg/colibri/issues/new/choose): numbers from real machines move this
project more than anything else.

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
