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

Every version below runs as it is published: colibri reads the GGUF files' blocks as they are, from 1 bit to BF16, or
its own int4. Choose one in the app or with `colibri launch`, which says whether your computer is big enough. **From N GB**
is the memory to start the model, RAM and graphics card together; more memory makes it faster. A model larger than your
memory still runs: the parts it does not hold are read from the disk, so a fast SSD matters.

**Fits a normal computer**

<details>
<summary><b>Qwen4-35B-A3B</b> · chat, pictures and tools · from 8 GB</summary>

| From | Versions | Download |
| --- | --- | --- |
| **Unsloth** | UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-IQ2_XS, UD-IQ2_S, UD-IQ2_M, UD-Q2_K_XL, UD-IQ3_XXS, UD-IQ3_S, UD-Q3_K_XL, UD-IQ4_XS, UD-IQ4_NL, UD-Q4_K_S, UD-Q4_K_M, UD-Q4_K_XL, UD-Q5_K_S, UD-Q5_K_M, UD-Q5_K_XL, UD-Q6_K, UD-Q6_K_XL, Q8_0, UD-Q8_K_XL, BF16 | 21-113 GB |
| **ISTA-DASLab** GSQ-RCO | IQ2_S, Q2_K_XL, Q3_K_XXS, IQ3_XXS, IQ3_S, Q3_K, Q3_K_XL, Q4_K_S | 13-21 GB, and the n-gram table (22 or 41 GB) |
| **Faster answers** | its MTP head (in the files), the DFlash2 drafter (RadixArk) |  |

[Guide](docs/qwen38.md#qwen4-35b-a3b)

</details>

<details>
<summary><b>Qwen3.6-35B-A3B</b> · chat and tools · from 10 GB</summary>

| From | Versions | Download |
| --- | --- | --- |
| **Unsloth** | UD-IQ1_M, UD-IQ2_XXS, UD-IQ2_M, UD-Q2_K_XL, UD-IQ3_XXS, UD-IQ3_S, UD-Q3_K_S, UD-Q3_K_M, UD-Q3_K_XL, UD-IQ4_XS, UD-IQ4_NL, UD-IQ4_NL_XL, UD-Q4_K_S, MXFP4_MOE, UD-Q4_K_M, UD-Q4_K_XL, UD-Q5_K_S, UD-Q5_K_M, UD-Q5_K_XL, UD-Q6_K, UD-Q6_K_XL, Q8_0, UD-Q8_K_XL, BF16 | 10-69 GB |
| **Unsloth** with the MTP head | the same versions, for faster answers | 11-71 GB |
| **colibri** | int4 in groups of 64 | 23 GB |

[Guide](docs/qwen36.md)

</details>

<details>
<summary><b>Qwen3-Coder-30B-A3B</b> · code and tools · from 7 GB</summary>

| From | Versions | Download |
| --- | --- | --- |
| **Unsloth** | UD-TQ1_0, UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-IQ2_M, Q2_K, Q2_K_L, UD-Q2_K_XL, UD-IQ3_XXS, Q3_K_S, UD-Q3_K_XL, Q3_K_M, IQ4_XS, IQ4_NL, Q4_0, Q4_K_S, UD-Q4_K_XL, Q4_K_M, Q4_1, Q5_K_S, Q5_K_M, UD-Q5_K_XL, Q6_K, UD-Q6_K_XL, Q8_0, UD-Q8_K_XL, BF16 | 8-61 GB |
| **colibri** | int4 | 19 GB |

[Guide](docs/qwen36.md#unsloths-ggufs-the-setups-qwen3-coder)

</details>

<details>
<summary><b>Inkling-2-Mini</b> · chat, pictures and tools · from 4 GB</summary>

| From | Versions | Download |
| --- | --- | --- |
| **Unsloth** | UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-IQ4_XS, UD-Q4_K_M, UD-Q4_K_XL, UD-Q8_K_XL | 8-23 GB |
| **ISTA-DASLab** GSQ-RCO | IQ2_S, Q2_K_XL, IQ3_XXS, IQ3_S | 9-11 GB |
| **colibri** | int4 in groups of 64, from the NVFP4 release |  |

[Guide](docs/inkling.md#inkling-2-mini)

</details>

<details>
<summary><b>Qwen3.8-27B</b> · a dense model: chat and tools · from 10 GB</summary>

| From | Versions | Download |
| --- | --- | --- |
| **Unsloth** | UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-IQ2_XS, UD-IQ2_S, UD-Q2_K_XL, UD-IQ3_XXS, UD-IQ3_S, UD-Q3_K_XL, UD-IQ4_XS, UD-Q4_K_S, Q4_0, UD-Q4_K_M, Q4_1, UD-Q4_K_XL, UD-Q5_K_S, UD-Q5_K_M, UD-Q5_K_XL, UD-Q6_K, UD-Q6_K_M, UD-Q6_K_L, UD-Q6_K_XL, UD-Q8_K_L, Q8_0, UD-Q8_K_XL, BF16 | 6-55 GB |
| **ISTA-DASLab** GSQ-RCO | IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, each also with its MTP head | 8-12 GB |
| **Faster answers** | its MTP head, the DFlash2 drafter (z-lab) |  |
| **Ternary-Bonsai-2.5-27B** (Prism ML) | the same model with every weight -1, 0 or +1: Q2_0, PQ2_0, TQ1_0, PTQ1_0, with its MTP head | 6-8 GB |

[Guide](docs/qwen36.md#the-dense-27b)

</details>

<details>
<summary><b>Flint</b> · chat and tools · from 7 GB</summary>

| From | Versions | Download |
| --- | --- | --- |
| **Unsloth** | UD-IQ1_M, UD-IQ2_XXS, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL, Q8_0, BF16 | 11-80 GB |

[Guide](docs/qwen36.md#flint)

</details>

<details>
<summary><b>Small models</b> · Ternary-Bonsai-2, Qwen3.5, Qwen3, LFM3-VL, OLMoE · from 2 GB</summary>

| From | Versions | Download |
| --- | --- | --- |
| **Ternary-Bonsai-2** 27B, 9B, 4B (Prism ML) | Q2_0, TQ1_0, Q8_0, BF16 | 1-15 GB |
| **Qwen3.5** 9B, 4B, 2B, 0.8B (Unsloth) | UD-IQ2_XXS to BF16, 22 versions each | 0.3-18 GB |
| **Qwen3** 4B, 1.7B, 0.6B (Unsloth) | UD-IQ1_S to BF16, 26 versions each | 0.2-8 GB |
| **LFM3-VL-2B** (Liquid AI, pictures) | Q4_0, Q4_K_M, Q5_K_M, NVFP4, Q6_K, Q8_0, BF16, F16 | 1-3.5 GB |
| **OLMoE-1B-7B** (AllenAI) | Q2_K, Q3_K_S, Q3_K_M, Q3_K_L, Q4_0, Q4_K_S, Q4_K_M, Q5_0, Q5_K_S, Q5_K_M, Q6_K, Q8_0, F16 | 3-14 GB |

[GGUF guide](docs/gguf.md)

</details>

**Larger than your memory**

<details>
<summary><b>Qwen3.8-Flash-Next</b> · chat and tools · from 16 GB</summary>

| From | Versions | Download |
| --- | --- | --- |
| **Unsloth** | UD-IQ1_S, UD-IQ1_M, UD-Q2_0, UD-IQ2_XS, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-IQ4_XS, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL, Q8_0, BF16 | 66-354 GB |
| **ISTA-DASLab** GSQ-RCO | Q2_0, IQ2_XS, IQ3_XXS, IQ3_S; for code, the Coder IQ1_M | 58-84 GB |
| **Qwen** | FP8, the original | 186 GB |
| **Faster answers** | its MTP head, the DFlash2 drafter (incoai) |  |

[Guide](docs/qwen38.md)

</details>

<details>
<summary><b>DeepSeek V4 Flash</b> · chat and tools, a context of up to 1M tokens · from 16 GB</summary>

| From | Versions | Download |
| --- | --- | --- |
| **Unsloth** | UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-IQ2_M, UD-Q2_K_XL, UD-IQ3_XXS, UD-IQ3_S, UD-Q3_K_M, UD-Q3_K_XL, UD-IQ4_NL, UD-IQ4_XS, UD-Q4_K_XL, UD-Q8_K_XL | 83-162 GB |
| **REAP 150B** (puwaer, fewer experts) | Q2_K, IQ3_XXS, Q3_K_M, MXFP4_MOE; or its FP4 and FP8 checkpoint | 62-85 GB |
| **DeepSeek** | FP4 and FP8, the original | 167 GB |

[Guide](docs/deepseek-v4.md)

</details>

<details>
<summary><b>DeepSeek V4.1 Flash</b> · chat, pictures and tools, 552B</summary>

| From | Versions | Download |
| --- | --- | --- |
| **Unsloth** (1214 and 1017) | UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-Q2_K_XL, UD-IQ3_XXS, UD-IQ3_S, UD-Q3_K_XL, UD-Q4_K_XL, UD-Q8_K_XL, Q8_0, BF16 | 233-699 GB with the engram table |
| **ISTA-DASLab** GSQ-RCO (1214) | IQ1_S, IQ1_M, IQ2_XXS | 104-139 GB, and the engram table (111 GB, read from the disk) |
| **ISTA-DASLab** GSQ-RCO (1017) | IQ1_M, IQ2_XXS, IQ2_XS; for code, the Coder IQ2_XXS | 72-155 GB |

[Guide](docs/deepseek-v41.md)

</details>

<details>
<summary><b>GLM-5.2/5.3 and GLM-5.3-Flash</b> · chat and tools · from 16 GB</summary>

| From | Versions | Download |
| --- | --- | --- |
| **Unsloth**: GLM-5.3-Flash | UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-IQ4_XS, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL, Q8_0, BF16 | 93-642 GB |
| **Unsloth**: GLM-5.3 | UD-IQ1_S, UD-IQ1_M, UD-IQ2_M, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-IQ4_XS, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL, Q8_0, BF16 | 217-1508 GB |
| **Unsloth**: GLM-5.2 | UD-IQ1_S to BF16, 22 versions | 217-1508 GB |
| **colibri** | GLM-5.3 and GLM-5.2 in int4, GLM-5.2 with its MTP head | 419-429 GB |

[GLM-5.3-Flash guide](docs/glm53-flash.md)

</details>

<details>
<summary><b>MiMo-V2.6 Flash and Pro</b> · chat, pictures and tools · from 16 GB</summary>

| From | Versions | Download |
| --- | --- | --- |
| **ggml-org** | Flash: Q2_K_S, Q2_K, MXFP4. Pro: Q2_K, MXFP4 | 106-554 GB |
| **Blaze-Workshop** | Flash: IQ2_XXS, IQ2_S, MXFP4 | 109-170 GB |
| **Xiaomi** | Flash and Pro, the originals | 172 GB, 564 GB |

[Guide](docs/mimo.md)

</details>

<details>
<summary><b>Kimi K3 and K3.1 Pro</b> · chat and tools, 2.8T parameters · from 32 GB</summary>

| From | Versions | Download |
| --- | --- | --- |
| **Unsloth**: Kimi K3 | UD-Q1_0, UD-TQ1_0, UD-TQ2_0, UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-Q2_K_XL, UD-Q4_K_XL, UD-Q8_K_XL | 466-1561 GB |
| **Moonshot** | K3 and K3.1 Pro, the originals | 1561 GB |

[Guide](docs/kimi_k3.md)

</details>

<details>
<summary><b>Inkling, Inkling-Small and Inkling-2-Small</b> · chat, pictures and tools</summary>

| From | Versions | Download |
| --- | --- | --- |
| **Unsloth**: Inkling-2-Small | UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-Q4_K_XL, Q8_0, UD-Q8_K_XL | 172-484 GB |
| **Unsloth**: Inkling-Small | UD-IQ1_S to BF16, 23 versions | 75-527 GB |
| **colibri** | Inkling in int4; Inkling-2-Small in int4 from the NVFP4 release | 514 GB |

[Guide](docs/inkling.md)

</details>

<details>
<summary><b>NemoChonk-Nano</b> · chat and pictures, 95B</summary>

| From | Versions | Download |
| --- | --- | --- |
| **Unsloth** | UD-IQ2_XXS, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-Q4_K_XL, UD-Q8_K_XL | 27-58 GB |
| **ISTA-DASLab** GSQ-RCO | IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S | 28-40 GB |
| **Mistral** | the release, converted once to int4 | 51 GB |

[Guide](docs/nemochonk.md)

</details>

<details>
<summary><b>Mistral-Large-4, Muse Spark Open, Hy4-Flash, Ergo</b> · the largest</summary>

| From | Versions | Download |
| --- | --- | --- |
| **Unsloth**: Mistral-Large-4 (1T, pictures) | UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL, Q8_0, BF16 | 233-2099 GB |
| **Unsloth**: Muse Spark Open (816B) | UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-IQ2_S, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-Q4_K_XL | 176-506 GB |
| **AngelSlim**: Hy4-Flash (220B, pictures) | IQ2_AH, Q3_K, Q4_K_M, Q8_0, the SPARK 4-bit builds | 135-168 GB |
| **antirez**: Ergo (1.1T) | IQ2_XXS with Q2_K | 368 GB |

[Mistral-Large-4 guide](docs/mistral-large4.md) · [Ergo guide](docs/ergo.md)

</details>

**Pictures, speech and decisions**

<details>
<summary><b>Qwen-Image-2.1 and its Turbo</b> · pictures from text · from 12 GB</summary>

| From | Versions | Download |
| --- | --- | --- |
| **Unsloth** | Q2_K, Q3_K_S, Q3_K_M, Q3_K_XL, Q4_K_S, Q4_K_M, Q5_K_S, Q5_K_M, Q6_K, Q6_K_XL, Q8_0, F16, both models | 2.5-14 GB, and a text encoder |
| **Qwen** | the originals | 33 GB |

[Guide](docs/qwen-image.md)

</details>

<details>
<summary><b>Laya, GLiNER2.5-Decide, Clef</b> · answer a question with a probability</summary>

Small models that classify, extract or decide, through [System One](docs/systemone.md).

</details>

<details>
<summary><b>Qwen3-ASR</b> · speech to text, 1.7B and 0.6B</summary>

A Whisper-style audio encoder with a Qwen3 decoder, on the CPU from the BF16 release or a Q8_0 GGUF, served at
`POST /v1/audio/transcriptions`.

</details>

Not sure what fits? [Choose a model for your computer](docs/guide.md#which-model-for-my-machine).

<a id="gpus"></a>

## Hardware

| Hardware | Systems | Guide |
| --- | --- | --- |
| **No graphics card**: every engine runs on the CPU | Windows, Linux, macOS | [CPU](docs/guide.md#no-gpu-needed) |
| **NVIDIA** GeForce RTX, RTX PRO and data-center cards (CUDA) | Windows, Linux | [CUDA](docs/cuda.md) · [Windows](docs/windows.md) |
| **Any GPU with Vulkan 1.2**: AMD, Intel, NVIDIA, integrated or discrete | Windows, Linux | [Vulkan](docs/vulkan.md) |
| **AMD** Radeon and Instinct with ROCm (HIP) | Linux, Windows | [HIP](GPU_BACKENDS.md) |
| **Intel** Arc Pro B-series, Arc B-series, Data Center GPU Max (SYCL) | Linux | [SYCL](docs/sycl.md) |
| **Apple Silicon** (Metal) | macOS | [Mac](docs/metal.md) |
| **NVIDIA DGX Spark** | Linux ARM64 | [DGX Spark](docs/dgx-spark.md) |

A fast NVMe drive helps the large models most: for them the disk sets the speed.

<a id="use-it-from-other-apps"></a>

## Apps

**Claude Code · Codex CLI · opencode · pi · aider · Cline · Continue**, and anything that speaks the OpenAI or Anthropic
API.

Run **`colibri connect`** to see the settings for your app. [API](docs/api.md) · [MCP server](docs/MCP_SERVER.md)

**Open WebUI** runs on colibri through `coli gateway`: [Open WebUI](docs/openwebui.md).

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

## Community Blood port

[Colibri Blood](https://github.com/mickaelfree/colibri-blood/blob/blood/blood/README.md) is an independently maintained port for Linux x86-64. It supports a subset of GGUF models through a command-line interface and an optional GTK 4 app. The fork documents its [CUDA and Vulkan checks against llama.cpp](https://github.com/mickaelfree/colibri-blood/blob/blood/blood/KERNEL-BENCHMARKS.md).
