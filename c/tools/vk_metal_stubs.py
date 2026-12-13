"""vk_metal_stubs.c: the Vulkan backend's functions the Metal build does not run, as a device that cannot.

Every function of backend_vulkan.h, vk_chain.h and vk_tier.h that the chain engines and tests/test_vk_chain.c
call (their undefined symbols, listed in the file given) and the Metal build does not define (vk_metal.c,
vk_metal_tier.c, vk_tier.c): int, size_t and the other numbers return 0, pointers NULL, void nothing. A chain
engine reads 0 from a *_ready call and an op as "this device cannot": an op the chain needs stops the chain.

    python3 tools/vk_metal_stubs.py symbols.txt > vk_metal_stubs.c
"""
import re
import sys

HEADERS = ("backend_vulkan.h", "vk_chain.h", "vk_tier.h")
HAVE = ("vk_metal.c", "vk_mla_layer.h", "vk_metal_tier.c", "vk_tier.c")   # what the Metal build defines (vk_metal.c includes vk_mla_layer.h)


def strip(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def main():
    syms = [line.strip() for line in open(sys.argv[1]) if line.strip()]
    src = "\n".join(strip(open(h).read()) for h in HEADERS)
    have = set()
    for f in HAVE:
        have |= set(re.findall(r"^[A-Za-z_][\w \*]*?\b(\w+)\s*\([^;]*?\)\s*\{", strip(open(f).read()), flags=re.M | re.S))
    out = ["/* vk_metal_stubs.c -- made by tools/vk_metal_stubs.py: the backend's functions vk_metal.c does not run,",
           " * as a device that cannot (0, NULL, nothing). Do not edit: run the tool again. */",
           "#include <stddef.h>", "#include <stdint.h>", '#include "backend_vulkan.h"', '#include "vk_chain.h"',
           '#include "vk_tier.h"', "#pragma clang diagnostic ignored \"-Wunused-parameter\"", ""]
    for s in syms:
        if s in have:
            continue
        m = re.search(r"(?:^|[;}\n])\s*([A-Za-z_][\w\s\*]*?\b" + re.escape(s) + r"\s*\(([^;{]*?)\))\s*;", src, flags=re.S)
        if not m:
            sys.exit(f"no declaration of {s}")
        decl = " ".join(m.group(1).split())
        ret = decl[: decl.index(s)].strip()
        params = m.group(2).strip()
        # unnamed parameters get names: a definition needs them before C23
        named = []
        for i, p in enumerate([q.strip() for q in params.split(",")] if params and params != "void" else []):
            if "(" in p:                       # a function pointer: named already or not, keep it
                named.append(p if re.search(r"\(\s*\*\s*\w+\s*\)", p) else p.replace("(*)", f"(*a{i})"))
            elif re.search(r"[\w\]]\s*$", p) and len(p.replace("*", " ").split()) > 1 and not p.endswith("*"):
                last = p.replace("*", " ").split()[-1]
                named.append(p if last not in ("int", "char", "float", "double", "size_t", "uint64_t", "uint32_t",
                                               "int64_t", "long", "unsigned", "void") and not p.rstrip().endswith("]")
                             else f"{p} a{i}")
            else:
                named.append(f"{p} a{i}")
        head = f"{ret} {s}({', '.join(named) if named else 'void'})"
        if ret == "void" or ret.endswith("static void"):
            body = "{}"
        elif "*" in ret:
            body = "{ return NULL; }"
        else:
            body = "{ return 0; }"
        out.append(f"{head} {body}")
    print("\n".join(out))


if __name__ == "__main__":
    main()
