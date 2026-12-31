# Ministral 3 on colibri

`c/ministral` runs [Ministral 3 3B Instruct](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16)
(Apache-2.0), text only, on the CPU or a Vulkan GPU, on Linux, Windows and macOS. It reads the
Hugging Face folder as downloaded (BF16, F16 or F32, no conversion) or a
llama.cpp GGUF with the release's `tokenizer.json` beside it. It is a separate
engine from the one for Mistral-Large-4 ([mistral-large4.md](mistral-large4.md)).

## Download

About 7.7 GB:

```sh
hf download mistralai/Ministral-3-3B-Instruct-2512-BF16 \
   --exclude consolidated.safetensors --local-dir ~/Models/ministral3-3b
```

`coli setup` lists it as `ministral-3-3b` and does the same.

## 8B and 14B

The same engine reads them: the architecture is the 3B's with more and wider layers.
**Neither has been run on colibri with real weights.**

| Model | Layers, hidden | BF16 download | 4-bit GGUF (Q4_K_M) |
| --- | --- | --- | --- |
| 8B | 34, 4096 | about 17.6 GB | about 5.2 GB |
| 14B | 40, 5120 | about 28 GB | about 8.2 GB |

`coli setup` lists the BF16 releases as `ministral-3-8b` and `ministral-3-14b`. They
want about 20 and 31 GB of RAM. The repositories without `-BF16` in the name hold FP8
weights, which this engine refuses.

With less RAM, use a GGUF. Put it in a folder with the release's `config.json` and
`tokenizer.json`, and pass the folder (one GGUF per folder). A GGUF runs on the CPU only.

```sh
D=~/colibri-models/ministral3-8b
hf download unsloth/Ministral-3-8B-Instruct-2512-GGUF \
   Ministral-3-8B-Instruct-2512-Q4_K_M.gguf --local-dir $D
hf download mistralai/Ministral-3-8B-Instruct-2512-BF16 config.json tokenizer.json --local-dir $D
./c/coli chat --model $D
```

## Build and run

Linux (gcc) and macOS (`brew install libomp` first):

```sh
make -C c ministral
./c/coli chat --model ~/Models/ministral3-3b
./c/coli web --model ~/Models/ministral3-3b
./c/coli serve --model ~/Models/ministral3-3b
```

Windows, in the MSYS2 **UCRT64** shell (see [windows.md](windows.md)):

```sh
make -C c ministral.exe
python c/coli chat --model D:/Models/ministral3-3b
```

The engine also runs on its own: `c/ministral MODEL -p "..." -n 64`, or
`c/ministral MODEL --chat`.

## GPU

Vulkan (NVIDIA, AMD, Intel). Build with `VK=1`, then pass `--gpu auto`:

```sh
sudo apt install libvulkan-dev glslc          # Debian/Ubuntu: headers and shader compiler
make -C c ministral VK=1
./c/coli chat --model ~/Models/ministral3-3b --gpu auto
```

On Windows (UCRT64) install `mingw-w64-ucrt-x86_64-vulkan-headers` and
`mingw-w64-ucrt-x86_64-shaderc`, then `make -C c ministral.exe VK=1`.

The whole model goes on the device: 16-bit weights when they fit in free video
memory, otherwise each row is quantized to 8 bits at load (about 3.5 GB plus the
cache for the 3B, so a 6 GB card). `MINISTRAL_VK_BITS=16` or `8` decides it.
8-bit answers differ somewhat from 16-bit ones. A GGUF runs on the CPU and says so.

### A context larger than the card

When the weights and the cache of `--ctx` tokens do not fit, the first layers go
on the GPU and the others run on the CPU with their cache in RAM. The engine says
how it split them:

```
[ministral] GPU: N of 26 layers on the device, M on the CPU with X GB of cache in RAM
```

Every layer on the CPU makes generation slower. A split also stores the GPU
layers' cache as float16, which is slightly less precise than float32.
`MINISTRAL_GPU_LAYERS=N` puts at most N layers on the GPU (0: none).

## What it needs

The weights are memory-mapped, and every token reads all of them: keep about
10 GB of RAM free for the BF16 release, or it reads from disk at every token.
On the CPU the speed is set by memory bandwidth. A quantized GGUF is smaller
and reads less per token.

## Limits

No images, no CUDA or Metal backend. The context is 4096 tokens unless
`CTX` (or `--ctx`) says otherwise.

## Tests

`make -C c ministral-tiny-check` builds the engine and runs it on a generated tiny checkpoint and compares it with `transformers`'
answers; it needs no download and no PyTorch. `python3 tools/check_ministral.py`
is the wider comparison, and needs PyTorch and `transformers`.

