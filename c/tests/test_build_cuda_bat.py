"""build_cuda.bat builds the same coli_cuda.dll as the Makefile's `cuda-dll`.

The script once compiled backend_cuda.cu alone: the DLL loaded, but without
cuda_chain.cu it had no chain export, so every engine that asks for the dense
chain logged "the CUDA backend has no chain (an older DLL)" and fell to the
per-matrix path on Windows. Both recipes are read as text: no nvcc needed.
"""
import re
import unittest
from pathlib import Path

C_DIR = Path(__file__).resolve().parents[1]


def _sources(text):
    return sorted(set(re.findall(r"\b([A-Za-z0-9_]+\.cu)\b", text)))


def _makefile_recipe():
    lines = (C_DIR / "Makefile").read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("cuda-dll:"))
    recipe = []
    for line in lines[start + 1:]:
        if not line.startswith("\t"):
            break
        recipe.append(line)
    return "\n".join(recipe)


def _bat_nvcc_call():
    text = (C_DIR / "build_cuda.bat").read_text(encoding="utf-8")
    call = re.search(r'^"%NVCC%".*?-o coli_cuda\.dll', text, re.S | re.M)
    if call is None:
        raise AssertionError("build_cuda.bat: no nvcc call that writes coli_cuda.dll")
    return call.group(0)


class BuildCudaBatTests(unittest.TestCase):
    def test_the_script_compiles_the_makefiles_sources(self):
        make_sources = _sources(_makefile_recipe())
        self.assertIn("cuda_chain.cu", make_sources)
        self.assertEqual(_sources(_bat_nvcc_call()), make_sources)

    def test_the_script_keeps_denormals(self):
        # the Makefile pins -ftz=false for the fmt=8 parity kernels
        self.assertIn("-ftz=false", _bat_nvcc_call())


if __name__ == "__main__":
    unittest.main()
