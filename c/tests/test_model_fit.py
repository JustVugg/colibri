#!/usr/bin/env python3
"""model_fit.py: the decode speeds it estimates against the ones measured, and the model `coli
setup` offers first on the machines people have.

CALIBRATION are runs of `coli serve` (100 tokens of decode after a prompt of about 550): machine
D is an i5-13500 with 62 GB (its RAM read at 33-44 GB/s, model_fit's probe; its cores' vector work
at 977-1024 GB/s, measure_cpu_gbs) and an RTX PRO 4000 Blackwell SFF (24 GB, 432 GB/s from the
CUDA driver); ds a Ryzen 7 PRO 8700GE with 62 GB at 61.9 GB/s (912 GB/s of vector work); L an
i7-1355U laptop under WSL with 27 GB at 35 GB/s and 288-304 GB/s of vector work; B60 one Arc Pro B60 (24 GB,
456 GB/s by its name) on the SYCL backend, whose decode is c/sycl/README.md's (1,000 tokens, 2026-12-19). The geometry is the files' (ui/models.py's header reads). An estimate is held to the
measurement within its tier's error: a fifth on the card and in RAM, a quarter half on the card
half in RAM, and a factor for the models that stream from the disk, whose misses depend on the
engine's cache (the pick counts those at half, model_fit.sure_speed)."""
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

C = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(C))
import model_fit  # noqa: E402
import setup_catalog  # noqa: E402

GB = 10**9


def entry(family, resident, experts, dense, expert_read, layers, cost=""):
    return types.SimpleNamespace(family=family, cost=cost, resident_gb=resident, experts_gb=experts,
                                 dense_read_gb=dense, active_gb=dense + expert_read, layers=layers, tpf=0,
                                 modality="text", rank=1, disk_gb=resident + experts)


def machine(ram, gbs, cards=(), integrated=None, disk="nvme", cpu_gbs=None):
    return {"ram": ram * GB, "ram_avail": ram * GB * 0.8, "ram_gbs": gbs, "cpu_gbs": cpu_gbs, "integrated": integrated,
            "disk": disk, "disk_gbs": model_fit.DISK_GBS[disk],
            "cards": [{"name": n, "vram": v * GB, "gbs": model_fit.card_gbs(n, v * GB)} for n, v in cards]}


D = machine(67.19, 40.0, [("NVIDIA RTX PRO 4000 Blackwell SFF Edition", 25.66)], cpu_gbs=1000.0)
DS = machine(66.45, 61.9, integrated="AMD Radeon 780M Graphics", cpu_gbs=912.0)
L = machine(27.31, 35.2, integrated="Intel(R) Iris(R) Xe Graphics", cpu_gbs=296.0)
Q36 = entry("qwen36", 2.96, 18.12, 1.94, 0.566, 40)
INK_Q4 = entry("inkling", 1.82, 15.8, 1.328, 0.9875, 48, "inkling2")
INK_IQ2 = entry("inkling", 1.22, 7.25, 0.977, 0.453, 48, "inkling2")
Q38_IQ2 = entry("qwen38", 8.88, 42.28, 4.399, 0.826, 48)
Q38_IQ3 = entry("qwen38", 8.66, 50.29, 4.001, 0.982, 48)
GLM53F = entry("glm53", 6.67, 95.16, 6.278, 2.643, 46)
V4F = entry("deepseek_v4", 6.99, 75.55, 6.688, 1.77, 43)
B60 = dict(machine(256, 100.0, cpu_gbs=1000.0),
           cards=[{"name": "Intel Arc Pro B60", "vram": 24480 * 2**20, "gbs": 456.0, "backend": "sycl"}])

#: (name, model, machine, backend, tier, measured decode tok/s, the error held to)
CALIBRATION = (
    ("Qwen3.6 int4", Q36, D, "cuda", "gpu", 110.3, 0.2),
    ("Qwen3.6 int4", Q36, D, "vulkan", "gpu", 99.0, 0.2),
    ("Qwen3.6 int4 on ds", Q36, DS, "cpu", "ram", 19.8, 0.2),
    ("Qwen3.6 int4", Q36, D, "cpu", "ram", 14.25, 0.2),
    ("Qwen3.8-Flash-Next UD-IQ2_XS", entry("qwen38", 8.88, 42.28, 4.399, 0.826, 48), D, "cpu", "ram", 7.85, 0.2),
    ("Inkling-2-Mini UD-Q4_K_XL", INK_Q4, D, "cuda", "gpu", 41.0, 0.2),
    ("Inkling-2-Mini UD-Q4_K_XL", INK_Q4, D, "vulkan", "gpu", 39.3, 0.2),
    ("Inkling-2-Mini UD-Q4_K_XL", INK_Q4, D, "cpu", "ram", 8.05, 0.2),
    ("Inkling-2-Mini UD-IQ2_XXS", INK_IQ2, D, "cuda", "gpu", 46.4, 0.2),
    ("Inkling-2-Mini UD-IQ2_XXS", INK_IQ2, D, "vulkan", "gpu", 46.1, 0.2),
    # IQ2_XXS's codebooks cost the CPU more than its bytes say: the one estimate past a fifth
    ("Inkling-2-Mini UD-IQ2_XXS", INK_IQ2, D, "cpu", "ram", 8.4, 0.35),
    # a CPU short of vector work: paced by its cores, not by its RAM (11.1 tok/s from the RAM alone)
    ("Inkling-2-Mini UD-IQ2_XXS on L", INK_IQ2, L, "cpu", "ram", 3.0, 0.2),
    ("Qwen3.8-Flash-Next UD-IQ2_XS", Q38_IQ2, D, "cuda", "hybrid", 56.2, 0.25),
    ("Qwen3.8-Flash-Next UD-IQ2_XS", Q38_IQ2, D, "vulkan", "hybrid", 36.5, 0.25),
    ("Qwen3.8-Flash-Next UD-IQ3_XXS", Q38_IQ3, D, "cuda", "hybrid", 41.55, 0.25),
    ("Qwen3.8-Flash-Next UD-IQ3_XXS", Q38_IQ3, D, "vulkan", "hybrid", 33.2, 0.25),
    ("GLM-5.3-Flash UD-IQ2_XXS", GLM53F, D, "cuda", "ssd", 5.2, 0.7),
    ("GLM-5.3-Flash UD-IQ2_XXS", GLM53F, D, "vulkan", "ssd", 5.55, 0.7),
    ("DeepSeek V4 Flash UD-IQ1_S", V4F, D, "cuda", "ssd", 6.1, 0.7),
    ("DeepSeek V4 Flash UD-IQ1_S", V4F, D, "vulkan", "ssd", 6.45, 0.7),
    ("Qwen3.6 int4 on one Arc Pro B60", Q36, B60, "sycl", "gpu", 81.75, 0.2),
)


class Calibration(unittest.TestCase):
    def test_estimates_against_the_measured_runs(self):
        for name, model, where, backend, tier, measured, error in CALIBRATION:
            with self.subTest(model=name, backend=backend):
                est = model_fit.estimate(model, where, backend)
                self.assertEqual(est["tier"], tier)
                self.assertLess(abs(est["tok_s"] / measured - 1), error, est)

    def test_a_cpu_short_of_vector_work_slows_the_cpu_share_only(self):
        self.assertEqual(model_fit.cpu_slowdown(D), 1.0)
        self.assertEqual(model_fit.cpu_slowdown(DS), 1.0)
        self.assertEqual(model_fit.cpu_slowdown(machine(32, 40)), 1.0)   # not measured: as before
        self.assertAlmostEqual(model_fit.cpu_slowdown(L), model_fit.CPU_PACE_GBS / 296.0)
        # the card's share does not move: every weight on the card, the same estimate either way
        slow_d = dict(D, cpu_gbs=100.0)
        self.assertEqual(model_fit.estimate(INK_IQ2, slow_d, "cuda"), model_fit.estimate(INK_IQ2, D, "cuda"))
        self.assertLess(model_fit.estimate(INK_IQ2, slow_d, "cpu")["tok_s"],
                        model_fit.estimate(INK_IQ2, D, "cpu")["tok_s"] / 5)
        self.assertIn("computes 3.0x slower", model_fit.describe(L))
        self.assertNotIn("computes", model_fit.describe(D))

    def test_the_card_bandwidth_from_the_driver_and_from_the_name(self):
        # the RTX PRO 4000 SFF: 9001 MHz on a 192-bit bus, as cuDeviceGetAttribute 36 and 37 say
        self.assertAlmostEqual(model_fit.driver_gbs({"memory_clock_khz": 9001000, "memory_bus_bits": 192}), 432.0, 0)
        self.assertIsNone(model_fit.driver_gbs({"memory_clock_khz": 0, "memory_bus_bits": 192}))
        self.assertEqual(model_fit.card_gbs("NVIDIA GeForce RTX 4090"), 1008)
        self.assertEqual(model_fit.card_gbs("NVIDIA GeForce RTX 4090 Laptop GPU"), 576)
        self.assertEqual(model_fit.card_gbs("NVIDIA RTX PRO 4000 Blackwell SFF Edition"), 432)
        self.assertEqual(model_fit.card_gbs("NVIDIA RTX PRO 4000 Blackwell"), 672)
        self.assertEqual(model_fit.card_gbs("AMD Radeon RX 7900 XTX"), 960)
        self.assertEqual(model_fit.card_gbs("Some new card", 16 * GB), 500)
        self.assertIsNone(model_fit.card_gbs("Some new card"))

    def test_a_card_from_the_driver_in_the_machine(self):
        hw = {"memory": {"total": 64 * GB, "available": 50 * GB},
              "gpu": {"nvidia": [{"name": "NVIDIA RTX PRO 4000 Blackwell SFF Edition", "total_bytes": 25 * GB,
                                  "pci_bus_id": "00000000:01:00.0"}], "vulkan": None}}
        devices = [{"name": "NVIDIA RTX PRO 4000 Blackwell SFF Edition", "pci_bus_id": "0000:01:00.0",
                    "memory_clock_khz": 9001000, "memory_bus_bits": 192}]
        m = model_fit.machine_from_hw(hw, 43.3, "nvme", devices)
        self.assertEqual((round(m["cards"][0]["gbs"]), m["cards"][0]["source"]), (432, "driver"))
        m = model_fit.machine_from_hw(hw, 43.3, "nvme", None)
        self.assertEqual((m["cards"][0]["gbs"], m["cards"][0]["source"]), (432.0, "name"))
        self.assertEqual(m["disk_gbs"], model_fit.DISK_GBS["nvme"])

    def test_the_intel_cards_count_for_the_sycl_backend_alone(self):
        b60 = {"index": 1, "name": "Arc Pro B60", "family": "bmg", "integrated": False, "total_bytes": 24480 * 2**20}
        igpu = {"index": 0, "name": "Arc Graphics", "family": None, "integrated": True, "total_bytes": None}
        hw = {"memory": {"total": 64 * GB, "available": 50 * GB},
              "gpu": {"nvidia": [], "vulkan": None, "intel": [igpu, b60]}}
        m = model_fit.machine_from_hw(hw, 40.0, "nvme")
        self.assertEqual(m["cards"], [{"name": "Intel Arc Pro B60", "vendor": "Intel", "kind": "discrete",
                                       "vram": 24480 * 2**20, "gbs": 456.0, "source": "name", "backend": "sycl"}])
        self.assertEqual(model_fit.estimate(Q36, m, "sycl")["tier"], "gpu")
        self.assertEqual(model_fit.estimate(Q36, m, "cuda")["tier"], "ram")     # not a CUDA card
        self.assertIn("Intel Arc Pro B60 26 GB at 456 GB/s", model_fit.describe(m))
        # a Vulkan driver lists the same card: named once
        hw["gpu"]["vulkan"] = {"name": "Intel(R) Arc(TM) Pro B60 Graphics", "type": "discrete", "vendor": "Intel",
                               "device_local_bytes": 24 * GB}
        m = model_fit.machine_from_hw(hw, 40.0, "nvme")
        self.assertEqual(model_fit.describe(m).count("B60"), 1)
        self.assertEqual(model_fit.estimate(Q36, m, "vulkan")["tier"], "gpu")
        self.assertEqual(model_fit.card_gbs("Arc Pro B70"), 608)
        self.assertEqual(model_fit.card_gbs("Intel Data Center GPU Max 1100"), 1229)

    def test_a_block_devices_kind(self):
        def device(root, name, rotational=None, model=None):
            d = os.path.join(root, name)
            os.makedirs(os.path.join(d, "queue")); os.makedirs(os.path.join(d, "device"))
            for rel, text in (("queue/rotational", rotational), ("device/model", model)):
                if text is not None:
                    with open(os.path.join(d, rel), "w") as f:
                        f.write(text + "\n")
            return d
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(model_fit._block_kind(device(root, "nvme0n1", "0")), "nvme")
            self.assertEqual(model_fit._block_kind(device(root, "sda", "0", "Samsung SSD 870")), "ssd")
            self.assertEqual(model_fit._block_kind(device(root, "sdb", "1", "ST8000DM004-2CX1")), "hdd")
            self.assertEqual(model_fit._block_kind(device(root, "sdc", "1")), "hdd")
            self.assertIsNone(model_fit._block_kind(device(root, "sdd")))
            # WSL2's disk: Hyper-V says rotational for a file on any drive
            self.assertIsNone(model_fit._block_kind(device(root, "sde", "1", "Virtual Disk    ")))
            self.assertEqual(model_fit._block_kind(device(root, "sdf", "0", "Virtual Disk")), "ssd")


class TheMeasurements(unittest.TestCase):
    def test_the_ram_probe_answers(self):
        gbs = model_fit.measure_ram_bandwidth(cpus=2, mb=16, seconds=0.1, runs=1)
        self.assertIsNotNone(gbs)
        self.assertGreater(gbs, 0.5)
        self.assertLess(gbs, 5000)

    def test_the_isascii_scan_answers(self):
        gbs = model_fit._scan_gbs(64 << 10, 1, 0.1, 1, "ascii")
        self.assertIsNotNone(gbs)
        self.assertGreater(gbs, 0.5)

    def test_windows_counts_the_cores_with_isascii_in_memchr_terms(self):
        # the UCRT's memchr reads a fraction of glibc's (#3395): on Windows the probe runs CPython's own
        # isascii and scales it by the CPU's vector units; elsewhere, or without AVX2, memchr as before
        calls = []
        def scan(nbytes, procs, seconds, runs, kernel="find"):
            calls.append(kernel)
            return 130.0
        saved = model_fit._scan_gbs, model_fit._win_vector_class
        try:
            model_fit._scan_gbs = scan
            for vec, want, kernel in (("avx512", 130.0 * 7.3, "ascii"), ("avx2", 130.0 * 4.5, "ascii"),
                                      ("arm64", 130.0 * 3.3, "ascii"), (None, 130.0, "find")):
                calls.clear()
                model_fit._win_vector_class = lambda vec=vec: vec
                self.assertAlmostEqual(model_fit.measure_cpu_gbs(cpus=4), want, places=1)
                self.assertEqual(calls, [kernel])
        finally:
            model_fit._scan_gbs, model_fit._win_vector_class = saved
        if os.name != "nt":
            self.assertIsNone(model_fit._win_vector_class())

    def test_the_disk_kind_is_one_of_four(self):
        self.assertIn(model_fit.disk_kind(str(C)), ("nvme", "ssd", "hdd", None))
        self.assertIn(model_fit.disk_kind(str(C / "no" / "such" / "folder")), ("nvme", "ssd", "hdd", None))


def pick(where, backend, disk_gb=4000):
    families = {e.family for e in setup_catalog.catalog()}
    backends = {f: backend for f in families} if isinstance(backend, str) else backend
    rows = setup_catalog.recommend(where["ram"], disk_gb * GB, fit=where, backends=backends)
    chosen = [r for r in rows if r["recommended"]]
    return (chosen[0]["entry"].id, chosen[0]["est"]) if chosen else (None, None)


class ThePick(unittest.TestCase):
    """The model each kind of machine gets first, from the catalog's measured geometry."""

    def test_a_laptop_with_8_gb_and_no_card(self):
        self.assertEqual(pick(machine(8, 25), "cpu")[0], "inkling2-mini-iq2")

    def test_a_laptop_with_16_gb_runs_a_model_from_ram(self):
        model, est = pick(machine(16, 40, integrated="Intel(R) Iris(R) Xe Graphics"), "cpu")
        self.assertEqual((model, est["tier"]), ("inkling2-mini-iq2", "ram"))

    def test_a_desktop_with_32_gb_and_no_card(self):
        self.assertEqual(pick(machine(32, 50), "cpu")[0], "flint-q3")   # 2 GB a token of 2.5B active: from RAM fastest

    def test_a_small_card_holds_the_dense_part_and_some_experts(self):
        model, est = pick(machine(32, 45, [("NVIDIA GeForce RTX 3060", 12)]), "cuda")
        # the ternary 27B (7.9 GB) fits the card whole, ahead of Qwen3.6-35B-A3B half on it
        self.assertEqual((model, est["tier"]), ("bonsai-27b", "gpu"))
        self.assertGreater(est["tok_s"], model_fit.SMOOTH)
        rows = setup_catalog.recommend(32 * GB, 1000 * GB, fit=machine(32, 45, [("NVIDIA GeForce RTX 3060", 12)]),
                                       backends={"qwen36": "cuda"})
        est = {r["entry"].id: r.get("est") for r in rows}["qwen36-35b"]
        self.assertEqual(est["tier"], "hybrid")   # the next one: the dense part and some experts on the card
        self.assertGreater(est["tok_s"], model_fit.SMOOTH)

    def test_a_24_gb_card_runs_qwen38_half_on_it(self):
        for name, backend in (("NVIDIA GeForce RTX 4090", "cuda"), ("AMD Radeon RX 7900 XTX", "vulkan")):
            with self.subTest(card=name):
                model, est = pick(machine(64, 60, [(name, 24)]), backend)
                self.assertEqual((model, est["tier"]), ("qwen38-flash-next-iq3", "hybrid"))

    def test_a_model_that_streams_counts_at_half_its_estimate(self):
        """128 GB and an RTX 5090: the official FP8 Qwen3.8 streams a little from the disk at an
        estimated 26 tok/s; the 3-bit one runs from the card and RAM at 128: the latter"""
        rows = setup_catalog.recommend(128 * GB, 4000 * GB, fit=machine(128, 80, [("NVIDIA GeForce RTX 5090", 32)]),
                                       backends={f: "cuda" for f in ("qwen36", "qwen38", "inkling", "mimo", "glm", "kimi",
                                                                      "deepseek_v4")})
        est = {r["entry"].id: r.get("est") for r in rows}
        self.assertEqual(est["qwen38-flash-next"]["tier"], "ssd")
        self.assertGreater(est["qwen38-flash-next"]["tok_s"], model_fit.SMOOTH)
        self.assertEqual([r["entry"].id for r in rows if r["recommended"]], ["qwen38-flash-next-iq3"])

    def test_a_mac_runs_from_its_fast_ram(self):
        model, est = pick(machine(64, 200), "cpu")
        self.assertEqual((model, est["tier"]), ("qwen38-flash-next-iq2xs", "ram"))

    def test_a_workstation_with_two_cards_runs_mimo(self):
        model, est = pick(machine(256, 120, [("NVIDIA GeForce RTX 3090", 24)] * 2), "cuda")
        self.assertEqual((model, est["tier"]), ("mimo-v2.6-flash", "hybrid"))

    def test_a_gpu_server_runs_the_largest_model_that_is_smooth(self):
        model, est = pick(machine(1024, 300, [("NVIDIA H100 80GB HBM3", 80)] * 8), "cuda", 16000)
        self.assertEqual((model, est["tier"]), ("mimo-v2.6-pro", "gpu"))

    def test_the_780m_runs_qwen36(self):
        model, est = pick(DS, {"qwen36": "vulkan", "qwen38": "vulkan"})
        self.assertEqual(model, "qwen36-35b")
        self.assertIn("integrated GPU", est["where"])

    def test_the_disk_and_the_ram_still_decide(self):
        self.assertEqual(pick(machine(4, 20), "cpu")[0], None)
        model, _ = pick(machine(64, 60, [("NVIDIA GeForce RTX 4090", 24)]), "cuda", disk_gb=60)
        self.assertEqual(model, "qwen38-27b")   # Qwen3.8's 80 GB do not fit the disk; the dense 27B's 17.7 on the card do

    def test_the_menu_lists_the_smooth_ones_by_capability_then_the_rest(self):
        rows = setup_catalog.recommend(67 * GB, 160 * GB, fit=D,
                                       backends={f: "cuda" for f in ("qwen36", "qwen38", "inkling", "deepseek_v4")})
        listed = [r for r in rows if r.get("est")]
        self.assertTrue(listed[0]["recommended"])
        sure = [model_fit.sure_speed(r["est"]) >= model_fit.SMOOTH for r in listed[1:]]
        self.assertEqual(sure, sorted(sure, reverse=True))
        smooth = [r["entry"].rank for r in listed[1:] if model_fit.sure_speed(r["est"]) >= model_fit.SMOOTH]
        self.assertEqual(smooth, sorted(smooth, reverse=True))


class TheCatalogFigures(unittest.TestCase):
    def test_every_text_entry_has_its_geometry(self):
        for e in setup_catalog.CATALOG:
            with self.subTest(entry=e.id):
                if e.modality != "text":
                    continue
                if e.experts_gb:   # a dense model (the ternary ones) reads all of it, no expert past the dense part
                    self.assertGreater(e.active_gb, e.dense_read_gb)
                else:
                    self.assertEqual(e.active_gb, e.dense_read_gb)
                self.assertGreater(e.layers, 0)
                self.assertLessEqual(e.active_gb, e.resident_gb + e.experts_gb)
                self.assertLess(e.resident_gb + e.experts_gb, e.disk_gb * 1.05 + 1)

    def test_a_mirror_takes_the_entry_it_replaces_figures_and_a_new_one_rough_ones(self):
        import json
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "extra.json")
            with open(path, "w") as f:
                json.dump([{"id": "qwen36-35b", "family": "qwen36", "name": "Mirror", "repo": "me/mirror",
                            "disk_gb": 23.1, "ram_min_gb": 10, "ram_good_gb": 20, "dense_gb": 3.5, "rank": 30,
                            "size_class": "small", "summary": "test"},
                           {"id": "new-one", "family": "qwen36", "name": "New", "repo": "me/new", "disk_gb": 10,
                            "ram_min_gb": 4, "ram_good_gb": 12, "dense_gb": 2, "rank": 5, "size_class": "small",
                            "summary": "test"}], f)
            with mock.patch.dict(os.environ, {"COLI_SETUP_CATALOG": path}):
                mirror, new = setup_catalog.by_id("qwen36-35b"), setup_catalog.by_id("new-one")
        self.assertEqual((mirror.repo, mirror.active_gb), ("me/mirror", 2.51))
        g = model_fit.geometry(new)
        self.assertTrue(g["rough"])
        self.assertEqual(g["resident"], 2 * GB)


class GgufLink(unittest.TestCase):
    def test_the_model_file_among_its_heads_and_parts(self):
        sys.path.insert(0, str(C / "tools"))
        import gguf_link
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "UD-IQ2_XS").mkdir()
            for name in ("UD-IQ2_XS/M-UD-IQ2_XS-00001-of-00003.gguf", "UD-IQ2_XS/M-UD-IQ2_XS-00002-of-00003.gguf",
                         "mtp-M-Q8_0.gguf", "mmproj-F16.gguf"):
                (root / name).write_bytes(b"")
            self.assertEqual(gguf_link.model_gguf(root).name, "M-UD-IQ2_XS-00001-of-00003.gguf")
            (root / "other.gguf").write_bytes(b"")
            with self.assertRaises(SystemExit):
                gguf_link.model_gguf(root)

    def test_an_ngram_table_shipped_apart(self):
        """ISTA-DASLab's Qwen4 GGUFs: the build's first part, the n-gram table once for every build in
        ngram/; the link step finds the build, the importer links the table as its last part."""
        sys.path.insert(0, str(C / "tools"))
        import gguf_link
        import gguf_import
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ngram").mkdir()
            first = root / "Q-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
            first.write_bytes(b"build")
            (root / "ngram" / "Q-ngram-Q8_0.gguf").write_bytes(b"table q8")
            (root / "mmproj-Q-BF16.gguf").write_bytes(b"")
            self.assertEqual(gguf_link.model_gguf(root), first)
            parts = gguf_import.split_parts(first)
            self.assertEqual([p.name for p in parts], [first.name, "Q-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"])
            self.assertEqual(parts[1].read_bytes(), b"table q8")
            self.assertEqual(gguf_import.split_parts(first), parts)   # linked once: the second import finds the part
            # two tables: the BF16 one, the checkpoint's precision
            other = root / "Q-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
            other.write_bytes(b"build 2")
            (root / "ngram" / "Q-ngram-BF16.gguf").write_bytes(b"table bf16")
            self.assertEqual(gguf_import.split_parts(other)[1].read_bytes(), b"table bf16")
            # a part missing before the last one is not a table's: still incomplete
            (root / "R-00001-of-00003.gguf").write_bytes(b"")
            with self.assertRaises(SystemExit):
                gguf_import.split_parts(root / "R-00001-of-00003.gguf")


if __name__ == "__main__":
    unittest.main()
