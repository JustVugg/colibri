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

<p align="center"><sub><b>English</b> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.zh-TW.md">繁體中文</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.pt-BR.md">Português (Brasil)</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.de.md">Deutsch</a> · <a href="README.ru.md">Русский</a></sub></p>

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

| | Models |
| --- | --- |
| **On one graphics card or in RAM** | Qwen4-35B-A3B, Qwen3.6-35B-A3B, Qwen3-Coder-30B-A3B, Inkling-2-Mini, Flint, Qwen3.8-27B, Ternary-Bonsai-2.5, LFM3-VL, OLMoE, Qwen3.5 and Qwen3 |
| **Larger than your memory, the experts read from the disk** | GLM-5.2/5.3, GLM-5.3-Flash, Kimi K3 and K3.1 Pro, DeepSeek V4 Flash, DeepSeek V4.1 Flash, MiMo-V2.6 Flash and Pro, Qwen3.8-Flash-Next, Inkling and Inkling-2-Small, Mistral-Large-4, Muse Spark Open, NemoChonk-Nano, Hy4-Flash, Ergo |
| **Pictures** | Qwen-Image-2.1 |
| **Decisions with a probability** | Laya, GLiNER2.5-Decide, Clef ([System One](docs/systemone.md)) |

They run from the GGUF files already published, read as they are ([GGUF](docs/gguf.md)), or from colibri's own int4.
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
