"""The plan and the engine have to agree about the engine.

Both checks here are the same defect in two costumes: a shared mechanism that
every engine (or the planner) adopted and one engine did not, with no error at
the point of divergence.

  * `context_env` -- every family declares the environment variable that caps its
    context, `coli --ctx` sets it, and resource_plan.py sizes the buffers it
    implies from that number. deepseek_v41 read none of them, so the planner
    budgeted 0.02 GiB of compressed KV and index keys where the engine allocated
    6.25 GiB for the checkpoint's own 1,048,576-position ceiling.

  * `supports_accelerator` -- resource_plan.py refuses a VRAM budget and drops
    the GPUs for a CPU-only engine, with a comment saying that announcing a tier
    nobody can execute is worse than saying nothing. The flag defaults to True,
    so an engine has to opt out, and the two CPU-only engines did not: `coli
    plan` offered DeepSeek V4.1 a "296.0 GB hot tier ... 100% projected expert
    residency" on eight H200s it cannot address.

The accelerator check derives "CPU-only" from the build rule rather than from a
list, so it cannot rot: an engine whose link line carries no backend object is
CPU-only, and the registry has to say so.
"""
import re
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import family_registry as fr  # noqa: E402


# VK_OBJ/VK_SPV are not on the list: since #1830 every engine links the Vulkan
# backend in a VK=1 build, and in the engines that link nothing else it only puts
# the resident matrices on the device, opt-in (COLI_VULKAN=1), with no VRAM tier
# for the planner to size and no GPU for it to select. What the flag promises is
# exactly that tier and that selection, so a Vulkan-only engine stays CPU-only to
# the planner.
BACKEND_OBJECTS = ("CUDA_OBJ", "METAL_OBJ", "INK_CUDA_OBJ", "QWEN36_TIER_OBJ", "NC_CUDA_OBJ")
# The exception: ministral has no CUDA tier, but with VK=1 it puts the whole model and
# its KV cache on the device (ministral_vk.h), and `coli --gpu` is how that is asked for.
VULKAN_WHOLE_MODEL = ("ministral",)


def engine_rule(artifact: str) -> str:
    """The Makefile prerequisites and recipe for one engine, or ''."""
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    match = re.search(rf"^{re.escape(artifact)}\$\(EXE\):.*?(?=\n\S|\Z)",
                      makefile, re.M | re.S)
    return match.group(0) if match else ""


class RegistryEngineAgreementTest(unittest.TestCase):
    def test_every_engine_reads_its_declared_context_variable(self):
        for family in fr.FAMILIES:
            if family.modality != "text":
                # No context window to cap: the launcher refuses --ctx for an
                # image model instead of setting a variable (coli, env_for_engine).
                self.assertEqual(family.limits.context_env, "", family.id)
                continue
            with self.subTest(family=family.id):
                env = family.limits.context_env
                source = (ROOT / f"{family.engine_artifact}.c").read_text(
                    encoding="utf-8", errors="replace")
                self.assertTrue(
                    f'getenv("{env}")' in source,
                    f"{family.id} declares context_env={env!r} but "
                    f"{family.engine_artifact}.c never reads it, so `coli --ctx` "
                    f"is silently ignored and the planner and the engine disagree "
                    f"about how much state the context costs")

    def test_a_cpu_only_engine_does_not_claim_an_accelerator(self):
        for family in fr.FAMILIES:
            if family.engine_artifact == "deepseek_v4":
                continue  # built by Makefile.deepseek-v4, linked with the CUDA tier
            with self.subTest(family=family.id):
                rule = engine_rule(family.engine_artifact)
                self.assertTrue(rule, f"no Makefile rule for {family.engine_artifact}")
                # $(QWEN36_METAL_OBJ) alone (qwen36_metal.o: the Metal kernels qwenimage's opt-in
                # projections use, #3074) is no tier backend: qwen36 links $(METAL_OBJ) beside it
                has_backend = any(obj in rule.replace("$(QWEN36_METAL_OBJ)", "") for obj in BACKEND_OBJECTS)
                if family.engine_artifact in VULKAN_WHOLE_MODEL:
                    has_backend = has_backend or "$(VK_OBJ)" in rule
                self.assertEqual(
                    has_backend, family.supports_accelerator,
                    f"{family.id}: the build rule "
                    f"{'links' if has_backend else 'links no'} backend object but the "
                    f"registry says supports_accelerator="
                    f"{family.supports_accelerator}; the planner trusts the registry, "
                    f"so the two have to agree")


if __name__ == "__main__":
    unittest.main()
