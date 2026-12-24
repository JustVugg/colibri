"""Check the SYCL attention ABI and thread imports. Run directly after oneAPI setvars."""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


def sources():
    c = Path(__file__).resolve().parents[1]
    src = c / "sycl"
    names = set(re.findall(r"\b(coli_sycl_dnnl_\w+)\s*\(", (src / "coli_sycl.h").read_text()))
    for suffix in ("attn_on", "attn", "release"):
        name = "coli_sycl_dnnl_" + suffix
        if name not in names:
            raise ValueError(f"missing header declaration {name}")
    forbidden = r"\b(?:pthread_create|thrd_create|clone3?|v?fork|posix_spawnp?|_M_start_thread|host_task)\b"
    for stem in ("stubs", "dnnl"):
        file = src / f"coli_sycl_{stem}.cpp"
        code = re.sub(r"/\*.*?\*/|//[^\n]*", "", file.read_text(), flags=re.S)
        bad = re.search(forbidden + r"|\bstd\s*::\s*(?:j?thread|async)\b", code)
        if bad:
            raise ValueError(f"{file.name} uses {bad.group()}")
        if stem == "stubs":
            found = set(re.findall(r"COLI_SYCL_WEAK\s+\w+\s+(coli_sycl_dnnl_\w+)\s*\(", code))
            if found != names:
                raise ValueError(f"stub mismatch {sorted(found ^ names)}")
    return c, src, names, forbidden


class AttentionSources(unittest.TestCase):
    def test_no_thread_or_missing_stub(self):
        sources()


def check():
    c, src, names, forbidden = sources()
    cc = [os.environ.get("ICPX", "icpx"), "-std=c++17", "-fsycl", "-fp-model=precise",
          "-DCOLI_GPU_PORTABLE_ONLY=1", "-I.", "-Isycl", "-Isycl/include", "-c"]
    with tempfile.TemporaryDirectory() as work:
        obj = Path(work) / "check.o"

        def symbols(file, binding, options=()):
            subprocess.run([*cc, *options, file, "-o", obj], cwd=c, check=True,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            nm = subprocess.check_output(["nm", "-C", obj], text=True)
            bad = re.search(forbidden, nm)
            if bad:
                raise ValueError(f"{file.name} uses {bad.group()}")
            return set(re.findall(rf"^ *[0-9a-f]* +{binding} (coli_sycl_dnnl_\w+\(.*\))$", nm, re.M))

        # Let the compiler spell the parameter types, including SYCL's inline namespace.
        ref = Path(work) / "decl.cpp"
        ref.write_text('#include "coli_sycl.h"\n' + "".join(
            f"auto ref_{name} = &{name};\n" for name in sorted(names)))
        expected = symbols(ref, "U")
        if len(expected) != len(names):
            raise ValueError("could not recover all header signatures")
        for stem, binding in (("stubs", "W"), ("dnnl", "T")):
            file = src / f"coli_sycl_{stem}.cpp"
            root = os.environ.get("DNNLROOT")
            if stem == "dnnl" and not root:
                continue
            actual = symbols(file, binding, ["-I" + root + "/include"] if stem == "dnnl" else ())
            if actual != expected:
                raise ValueError(f"{file.name} expected {binding}, mismatch {sorted(expected ^ actual)}")


if __name__ == "__main__":
    try:
        check()
    except (OSError, ValueError, subprocess.CalledProcessError) as err:
        detail = getattr(err, "stderr", None)
        print("FAIL sycl-dnnl-no-thread:", detail.decode().splitlines()[0] if detail else err)
        raise SystemExit(1)
    print("PASS sycl-dnnl-no-thread")
