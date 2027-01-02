#!/usr/bin/env python3
"""Remove build artifacts. Used by `make clean` so it works from any shell.

Works from cmd.exe, PowerShell, Git Bash, or MSYS2 — no `rm` or POSIX
`for` loop required. Silently ignores files that don't exist.
"""
import glob
import os
import shutil

# Files (relative to c/) to remove if present.
FILES = [
    "colibri", "colibri.exe",
    "inkling", "inkling.exe",
    "kimi_k3", "kimi_k3.exe",
    "olmoe", "olmoe.exe",
    # Missing here means `make clean` leaves the binary in place, and a rebuild
    # with different EXTRA_CFLAGS then reports "up to date". That is how the
    # `Qwen3.6 tiny oracle` job re-ran an UN-INSTRUMENTED binary from its ASan
    # step for as long as it existed (#1262), reporting green while the
    # sanitizer had never run. test_family_registry keeps this list and the
    # registry in step.
    "qwen36", "qwen36.exe",
    "qwen38", "qwen38.exe",
    "tests/qwen4_moe_layers", "tests/qwen4_moe_layers.exe",
    "tests/qwen38_ple_cache_bench", "tests/qwen38_ple_cache_bench.exe",
    "glm53", "glm53.exe",
    "glm", "glm.exe",                       # pre-rename name of the colibri engine
    "iobench", "iobench.exe",
    "qwen36-canonical", "qwen36-canonical.exe",
    "backend_cuda.o", "backend_loader.o", "qwen36_tier.o",
    # VK=1, XDNA=1 and METAL=1 (qwen36's qpack) objects. Left behind once
    # their .d is cleaned, an object would sit in the tree with no record of
    # the headers it read.
    "backend_vulkan.o", "vk_tier.o", "vk_chain.o", "backend_xdna.o", "qwen36_qpack.o", "qpack.o",
    "backend_cuda_test", "backend_cuda_test.exe",
    "mxfp4_expert_cuda_test", "mxfp4_expert_cuda_test.exe",
    "backend_cuda_bench", "backend_cuda_bench.exe",
    "backend_metal.o", "backend_metal_test", "qwen36_metal.o",
    "coli_cuda.dll", "coli_cuda.lib", "coli_cuda.exp",
    "nemochonk_cuda.dll", "nemochonk_cuda.lib", "nemochonk_cuda.exp",
    # hipcc emits an import library, export file and PDB alongside the DLL.
    "coli_hip.dll", "coli_hip.lib", "coli_hip.exp", "coli_hip.pdb",
    "tests/compat_prefetch_module.dll",
    "libcoli_xdna.so",                      # `make xdna-helper` (Linux)
    "backend_npu.o", "coli_npu.dll",        # NPU=1 and tools/build_npu_helper.cmd
    "deepseek_v4", "deepseek_v4.exe", "deepseek_v4.cflags", "deepseek_v4.cudaflags",
    "deepseek_v4.ldflags",
    "deepseek_v41", "deepseek_v41.exe",
    "hy4_flash", "hy4_flash.exe",
    "ergo", "ergo.exe",
    "mimo", "mimo.exe",
    "nemochonk", "nemochonk.exe", "libnemochonk_gpu.so", "nemochonk_hip.dll",
    "qwenimage", "qwenimage.exe",
    "laya", "laya.exe",
    "gliner_decide", "gliner_decide.exe",
    "qwen3_asr", "qwen3_asr.exe",
    "muse_glimmer", "muse_glimmer.exe",
    "colibri-tui", "colibri-tui.exe",
    "native_quant.o", "native_quant_parallel.o", "native_quant_dual.o",
    "native_quant_batch_avx512.o", "native_quant_fp4_rows16.o",
]
# Test binaries and V4 unit objects. The test globs deliberately have no
# extension: on Unix that is what a built test IS, and matching only
# "tests/test_*.exe" (as this did) meant `make clean` removed nothing at all on
# Linux and macOS.
#
# That is not a tidiness problem -- it silently invalidates verification. Change a
# compile flag, run `make clean && make test-c`, and the stale binaries built
# with the OLD flags are re-run and reported as passing. CONTRIBUTING's
# `make check` starts with exactly that sequence.
#
# KEEP_EXT is the safety rail: a source file must never match. Everything the
# repo tracks under tests/ carries one of these extensions, and directories
# (tests/fixtures/) are skipped by the isfile() check. Object files are not in
# it, so COLI_V4_UNIT_*.o is removed by the same rule rather than a second one.
#
# tests/*_probe* is here for the same reason. The XDNA physical qualification
# probe is built by an explicit `make tests/xdna_physical_probe$(EXE)` and
# matched none of the test_/bench_/fuzz_ prefixes, so it survived every clean.
# A stale probe does not just waste space -- it is the owner that PRODUCES
# physical execution evidence, and a stale one reports PASS for code that is no
# longer in the tree.
#
# *.d are the dependency files -MMD writes beside each binary and object
# (#1741). A stale one only adds prerequisites, but clean should leave nothing
# the build made, and removing it forces the rebuild that writes a fresh one.
# They land wherever an output does: c/ and tests/ for the engines and tests,
# tools/ for the ctypes library; build/segment/ and build/ownership/ go as
# whole directories below.
ARTIFACT_GLOBS = ["tests/test_*", "tests/bench_*", "tests/fuzz_*",
                  "tests/*_probe*", "tests/xdna_fake_helper*", "tests/nc_mma_check_*", "tests/npu_fake_helper*", "COLI_V4_UNIT_*.o",
                  "*.d", "tests/*.d", "tools/*.d",
                  # helper objects the tests link (#1741), one unit per command
                  "tests/*.o",
                  # SYCL=1: the fat objects and the device-link object in sycl/, the
                  # host-only profile test and the dispatch test (sycl/README.md)
                  "sycl/*.o", "sycl/*.d", "sycl/tests/test_*", "cuda_chain_test*", "sycl_chain_test*", "sycl_backend_test*", "coli-sycl-list*",
                  # the Qwen3.8 FP8 stage exporters (tests/export_qwen38_fp8_*), built on demand like the
                  # probe: one outliving its .d would be a built target whose headers are untracked
                  "tests/export_*"]
KEEP_EXT = (".c", ".h", ".cc", ".cpp", ".cu", ".mm", ".py", ".txt", ".json",
            ".md", ".bin", ".sh", ".toml", ".yml", ".yaml")
# Directories to remove. build/segment/ holds only build output (the
# segment-library objects, their .d and the archive); an object left there
# without its .d would be a built target whose headers are untracked (#1741).
# omp_spin/ holds the Windows gcc builds' OpenMP runtime archive (Makefile, OMP_SPIN_LIB).
DIRS = ["tests/__pycache__", "build/ownership", "build/segment", "omp_spin"]

def clean():
    """Remove everything above, relative to the current directory."""
    removed = 0
    for f in FILES:
        if os.path.exists(f):
            os.remove(f)
            removed += 1
    for pattern in ARTIFACT_GLOBS:
        for f in glob.glob(pattern):
            if not os.path.isfile(f):      # tests/fixtures/ and friends
                continue
            if f.endswith(KEEP_EXT):       # never a source file
                continue
            os.remove(f)
            removed += 1
    for d in DIRS:
        if os.path.isdir(d):
            shutil.rmtree(d)
            removed += 1
    return removed


# Guarded, so that reading FILES -- which tests/test_clean_ownership.py does, to
# check it against the release registry -- cannot delete the build products the
# rest of the suite is running against. Importing this module must be inert.
if __name__ == "__main__":
    print(f"clean: removed {clean()} files/dirs")
