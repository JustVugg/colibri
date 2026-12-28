"""qwen36 on a container whose weights were chosen by someone else.

Two shapes the published advisories fixed in other engines and qwen36 never got:

  - an all-NaN router row. NaN > best is false for every expert, so the top-k pick
    stayed at -1 -- and route_select pads with -1 by design when fewer than K are
    eligible -- and expert_get() took -1 as an index and as a file offset
    (GHSA-5xpg-vw35-2687 in inkling, kimi_k3 and olmoe).
  - an e_score_correction_bias longer than n_experts. The buffer was n_experts
    floats; the copy was as long as the file said (GHSA-pmq2-6f2p-hjvf in inkling).

And qwen36_meta.json's per-head widths. The attention takes one width per head,
head_dim: a k_head_dim, v_head_dim, q_head_dim or o_in that disagrees with it is
refused at load. The tests resize the projections to match each width, so nothing
else in the container stops it first.

Needs the converted tiny container and its reference, which take PyTorch to build:
the Qwen3.6 tiny job of ci.yml makes them and runs this after its sanitizer build,
so a heap error is a diagnostic here and not a matter of luck.

  QWEN36_TINY_C=qwen36_tiny_c QWEN36_TINY_REF=qwen36_tiny/ref_full.json \
      python3 -m unittest -v tests.test_qwen36_hostile_weights
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from safetensors_edit import add_f32, copy_fixture, fill_nan, reshape  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
ENGINE = next((p for p in (HERE / "qwen36.exe", HERE / "qwen36") if p.exists()), None)
FIXTURE = Path(os.environ.get("QWEN36_TINY_C", ""))
REFERENCE = Path(os.environ.get("QWEN36_TINY_REF", ""))
SANITIZER = ("ERROR: AddressSanitizer", "runtime error:")


def run_engine(snapshot, **extra):
    environment = {**os.environ, "SNAP": str(snapshot), "COLI_DENSE_I8": "0", **extra}
    return subprocess.run([str(ENGINE), "1", "8", str(REFERENCE)], env=environment,
                          capture_output=True, text=True, errors="replace", timeout=600)


def edit_meta(snapshot, **fields):
    path = Path(snapshot) / "qwen36_meta.json"
    meta = json.loads(path.read_text())
    meta.update(fields)
    path.write_text(json.dumps(meta))


@unittest.skipUnless(ENGINE, "qwen36 engine is not built")
@unittest.skipUnless(FIXTURE.name and (FIXTURE / "config.json").is_file()
                     and REFERENCE.is_file(),
                     "QWEN36_TINY_C / QWEN36_TINY_REF not set to the converted tiny fixture")
class Qwen36HostileWeightsTest(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.snapshot = copy_fixture(FIXTURE, Path(self.scratch.name) / "model")

    def tearDown(self):
        self.scratch.cleanup()

    def assertNoSanitizerReport(self, run):
        for marker in SANITIZER:
            self.assertNotIn(marker, run.stderr, run.stderr[-4000:])

    def test_an_all_nan_router_degrades_instead_of_indexing_minus_one(self):
        fill_nan(self.snapshot, "model.layers.0.mlp.gate.weight")
        run = run_engine(self.snapshot)
        self.assertNoSanitizerReport(run)
        # The tokens are wrong -- the router is garbage -- so the reference
        # comparison fails, but the process must finish rather than die on a signal.
        self.assertGreaterEqual(run.returncode, 0, run.stderr[-4000:])
        self.assertIn("[router] non-finite logits", run.stderr)

    def test_the_cache_route_pads_are_not_passed_on_as_minus_one(self):
        # route_select ranks nothing on a NaN row and pads all K slots with -1,
        # a different producer of the same id than the plain loop above.
        fill_nan(self.snapshot, "model.layers.0.mlp.gate.weight")
        run = run_engine(self.snapshot, CACHE_ROUTE="1")
        self.assertNoSanitizerReport(run)
        self.assertGreaterEqual(run.returncode, 0, run.stderr[-4000:])
        self.assertIn("[router] non-finite logits", run.stderr)

    def test_a_correction_bias_longer_than_n_experts_is_refused(self):
        add_f32(self.snapshot, "model.layers.0.mlp.gate.weight",
                "model.layers.0.mlp.gate.e_score_correction_bias", 4096)
        run = run_engine(self.snapshot)
        self.assertNoSanitizerReport(run)
        self.assertEqual(run.returncode, 1, run.stderr[-4000:])
        self.assertIn("e_score_correction_bias", run.stderr)
        self.assertIn("refusing", run.stderr)

    def assertRefusedFor(self, run, field):
        self.assertNoSanitizerReport(run)
        self.assertEqual(run.returncode, 1, run.stderr[-4000:])
        self.assertRegex(run.stderr, r"\[cfg\] [^\n]*" + re.escape(field) + r"[^\n]*refusing")

    def widen(self, snapshot, meta, projection, shape):
        """Every attention layer's `projection` declared as `shape`, so it loads with the edited meta."""
        for layer, kind in enumerate(meta["layer_types"]):
            if kind == "full_attention":
                reshape(snapshot, f"model.layers.{layer}.self_attn.{projection}.weight", shape)

    def test_key_heads_wider_than_head_dim_are_refused(self):
        # k_head_dim at twice head_dim, with key and value projections of that
        # width: the attention keeps head_dim floats of query, output and k_norm
        # per head and would go through k_head_dim of each.
        meta = json.loads((self.snapshot / "qwen36_meta.json").read_text())
        wide = 2 * meta["head_dim"]
        for projection in ("k_proj", "v_proj"):
            self.widen(self.snapshot, meta, projection, [meta["kv_heads"] * wide, meta["hidden"]])
        edit_meta(self.snapshot, k_head_dim=wide, v_head_dim=wide)
        self.assertRefusedFor(run_engine(self.snapshot), "k_head_dim")

    def test_per_head_widths_the_attention_does_not_take_are_refused(self):
        # Each width with the projections it shapes resized to match, so the
        # container loads and only the width itself is wrong.
        meta = json.loads((self.snapshot / "qwen36_meta.json").read_text())
        head, heads, kv, hidden = meta["head_dim"], meta["q_heads"], meta["kv_heads"], meta["hidden"]
        narrow = head // 2
        cases = (
            ("k_head_dim", {"k_head_dim": narrow, "v_head_dim": narrow},
             {"k_proj": [kv * narrow, hidden], "v_proj": [kv * narrow, hidden]}),
            ("v_head_dim", {"v_head_dim": 2 * head}, {}),
            ("q_head_dim", {"q_head_dim": narrow}, {"q_proj": [heads * narrow, hidden]}),
            ("q_head_dim", {"q_head_dim": head + narrow}, {"q_proj": [heads * (head + narrow), hidden]}),
            ("o_in", {"o_in": heads * head - 8}, {"o_proj": [hidden, heads * head - 8]}),
        )
        for field, fields, shapes in cases:
            with self.subTest(**fields):
                with tempfile.TemporaryDirectory() as scratch:
                    snapshot = copy_fixture(FIXTURE, Path(scratch) / "model")
                    for projection, shape in shapes.items():
                        self.widen(snapshot, meta, projection, shape)
                    edit_meta(snapshot, **fields)
                    self.assertRefusedFor(run_engine(snapshot), field)


if __name__ == "__main__":
    unittest.main()
