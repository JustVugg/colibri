# Third-party notices

Portions of `backend_cuda_dsv4.cu`, including the DeepSeek-V4 GPU router
selection algorithm, are adapted from `ds4_cuda.cu` in the ds4 project:
https://github.com/antirez/ds4

Two parts of the qwen36 Metal kernels are adapted from ds4 at commit
`0aaea5a238fb41a35106a551e73c8409dfb751ac`: the keep-alive (the
`q36_keepalive` kernel in `c/metal/qwen36.metal`, and the thread and second
command queue that run it in `c/qwen36_metal.m`) from ds4's tensor-parallel
keep-alive (`kernel_dsv4_tp_keepalive` in `metal/dsv4_misc.metal`, and
`ds4_metal.m`), and the fast delta-rule scan `q36_dn_scan` in
`c/metal/qwen36.metal` from `kernel_qwen4_gdn_scan_r4` in `metal/qwen4.metal`.

MIT License

Copyright (c) 2026 The ds4.c authors
Copyright (c) 2023-2026 The ggml authors
Copyright (c) 2023 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

The pinned DeepSeek-V4 reference runner in `c/tools/dsv4_vllm_reference.py`
executes an unmodified vLLM checkout (commit
`ffd46bfab2128bb84146050e98b51a617c6575ab`) as a behavioural oracle for the
native port; no vLLM code is vendored.

## Swiftlet qpack and MLX affine Metal GEMV

`c/qpack.c` and `c/qpack.h` implement the Swiftlet qpack v1 container schema
documented by `Sources/SwiftletCore/Qpack.swift` at the commit linked below.
The reader is a new portable implementation for Colibri and does not copy
Swift source code.

The MLX affine Q4/Q8 kernels in `c/backend_metal.mm` are adapted from
`gemv_affine_fast` and `gemv_affine_fast8` in Swiftlet:
https://github.com/leonickson1/Swiftlet at commit
`b3a04676748c7597800c5bcc8b80a32508f9f43d`.

Swiftlet is licensed under Apache License 2.0. The kernels were modified for
Colibri's checked descriptor, batched dispatch, buffer ownership, and fallback
contract. This repository's `LICENSE` contains the applicable Apache 2.0 text.

## DeepGEMM sm120 headers (fetched, not vendored: `c/third_party/deepgemm/`)

The DeepSeek V4 CUDA tier's DeepGEMM flavour (`make cuda-dsv4-dg-dll`,
`Makefile.deepseek-v4 DEEPGEMM=1`) compiles against headers that
`c/tools/fetch_deepgemm.sh` checks out at a pinned commit into the gitignored
`c/third_party/deepgemm/`; nothing from them is committed to this repository.
What that checkout contains, and the licences that apply when you build with it:

- DeepGEMM (MIT, Copyright (c) 2025 DeepSeek), from the community sm120 port
  https://github.com/bvolpato/DeepGEMM branch `sm120-full` @
  39fb4447a062b418fd08ce17cd308adb28559417, with
  `c/patches-deepgemm-sm120-msvc.patch` applied at fetch time. License text:
  `c/third_party/deepgemm/LICENSE` after the fetch.
- NVIDIA CUTLASS / CuTe (BSD-3-Clause), the `third-party/cutlass` submodule of
  that commit @ f3fde58372d33e9a5650ba7b80fc48b3b49d40c8. License text:
  `c/third_party/deepgemm/third-party/cutlass/LICENSE.txt` after the fetch.

## Swiftlet qpack installers (`c/tools/qpack_*install*.py`)

Swiftlet (https://github.com/leonickson1/Swiftlet) is licensed under Apache
License 2.0. This repository's `LICENSE` contains the applicable Apache 2.0
text.

`c/tools/qpack_install_policy.py` adapts the source-bound resume and
manifest-last completion policy from Swiftlet's `StreamingInstaller.swift` at
commit `86246618ba2af30334227e09ff84a6a7182c2a40`. It is a new
transport-neutral Python implementation and does not copy Swift source code.

`c/tools/qpack_http_install.py` is a new Python HTTP frontend over that policy.
It interoperates with Hugging Face-hosted Swiftlet qpack repositories but does
not copy Swiftlet or huggingface_hub source code.

`c/tools/qpack_mirror_install.py` and the static-mirror support in
`c/tools/qpack_http_install.py` interoperate with the `hashes.json` schema
emitted by Swiftlet's `scripts/verify_container.py`. They are new Python
implementations with stricter path, transport, credential, resume, and digest
validation; no Swiftlet source code is copied.

## Mistral 5 Nano reference (`c/tools/make_nemochonk_tiny.py`)

Parts of the float32 Torch reference in `c/tools/make_nemochonk_tiny.py` (the
gated DeltaProduct recurrence, the lightning indexer, the wide residual
streams, the latent MoE) are adapted from vLLM's Mistral 5 implementation in
Mistral's vLLM fork, `mistral/Mistral5-NemoChonk-Preview`
(`vllm/models/mistral/mistral_large5`). vLLM is licensed under the Apache
License 2.0 (Copyright contributors to the vLLM project); this repository's
`LICENSE` contains the applicable Apache 2.0 text. The file carries the same
attribution in its header. The GGUF writer and the tests
are new Python code.

## LLVM OpenMP runtime (`libomp.dylib`, macOS engine packages)

The macOS engine packages carry the build machine's `libomp.dylib`, the LLVM
project's OpenMP runtime (https://openmp.llvm.org), with its install name
changed to load from the package. It is licensed under the Apache License 2.0
with LLVM Exceptions (https://llvm.org/LICENSE.txt).

## Intel DPCT helper headers

The files under `c/sycl/include/dpct/` are Intel Corporation's helper
headers distributed with the Intel DPC++ Compatibility Tool. They carry
the SPDX license identifier `Apache-2.0 WITH LLVM-exception`. See the
[license and LLVM exception](https://llvm.org/LICENSE.txt) and the
copyright and license notices in the individual headers. The
[SYCL migration notes](c/sycl/MIGRATION.md) describe their generation.
