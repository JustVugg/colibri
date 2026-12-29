"""The dashboard's Brain tab lights up from a HITS line the engine prints
after every turn: which experts the turn routed, one bit each, packed 8 per
hex pair, over the same rows and columns as EMAP. olmoe.c printed EMAP (the
grid) but never HITS, so on OLMoE the grid stayed dark. This test drives the
engine over stdio the way the gateway does and reads the turn to its last
line.

It needs a converted OLMoE container with a tokenizer.json and a built
`olmoe`. Set OLMOE_TINY to the container; without it the test is skipped
with the reason on the record. CI builds the tiny checkpoint from
tools/make_olmoe_tiny.py, converts it, and adds the byte tokenizer.
"""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ENGINE = HERE / ("olmoe.exe" if sys.platform == "win32" else "olmoe")
FIXTURE = Path(os.environ.get("OLMOE_TINY", ""))
MAXTOK = 3


def one_turn(prompt=b"abcabcabc"):
    """Run the engine in serve mode, submit one prompt, return the protocol
    lines from READY (DATA payloads consumed) up to and including the grid the
    engine resends after the turn's HITS.
    stdin stays open for the whole turn: the engine polls it per token and an
    EOF there is a cancel, which is what a `printf | ./olmoe` pipe gets."""
    env = dict(os.environ, SNAP=str(FIXTURE), SERVE="1")
    p = subprocess.Popen([str(ENGINE), "4", "8"], env=env, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    try:
        while True:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError("engine exited before READY: "
                                   + p.stderr.read().decode(errors="replace")[-2000:])
            if b"READY" in line:
                break
        p.stdin.write(f"SUBMIT 7 0 {len(prompt)} {MAXTOK} 0 1\n".encode() + prompt + b"\n")
        p.stdin.flush()
        lines, hits = [], False
        for _ in range(200):
            line = p.stdout.readline()
            if not line:
                raise RuntimeError("engine closed mid-turn: "
                                   + p.stderr.read().decode(errors="replace")[-2000:])
            text = line.decode("latin-1").rstrip("\n")
            kind = text.split(" ", 1)[0]
            if kind == "DATA":
                p.stdout.read(int(text.split()[2]))
                p.stdout.readline()
                continue
            lines.append(text)
            hits = hits or kind == "HITS"
            if hits and kind == "EMAP":
                return lines
        raise RuntimeError("no HITS and grid within 200 lines after SUBMIT:\n" + "\n".join(lines[-10:]))
    finally:
        p.stdin.close()
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            p.kill()


@unittest.skipUnless(ENGINE.exists(), "olmoe is not built")
@unittest.skipUnless((FIXTURE / "config.json").is_file() and (FIXTURE / "tokenizer.json").is_file(),
                     "OLMOE_TINY not set to a converted OLMoE container with a tokenizer")
class OlmoeDashboardHitsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lines = one_turn()
        cls.config = json.loads((FIXTURE / "config.json").read_text())

    def line(self, kind):
        found = [l for l in self.lines if l.startswith(kind + " ")]
        self.assertEqual(len(found), 1, f"expected exactly one {kind} line, got {found}")
        return found[0].split()

    def test_hits_closes_the_turn_after_done(self):
        kinds = [l.split(" ", 1)[0] for l in self.lines]
        self.assertIn("DONE", kinds)
        self.assertLess(kinds.index("DONE"), kinds.index("HITS"),
                        "HITS belongs to the turn it describes: after DONE, with PROF")

    def test_hits_has_the_grid_shape(self):
        """Rows and columns must be EMAP's, or the Brain tab paints the bits on
        the wrong cells: every layer here is a MoE layer."""
        _, rows, cols, hexs = self.line("HITS")
        self.assertEqual(int(rows), self.config["num_hidden_layers"])
        self.assertEqual(int(cols), self.config["num_experts"])
        self.assertEqual(len(hexs), ((int(rows) * int(cols) + 7) // 8) * 2)
        self.assertNotEqual(int(hexs, 16), 0,
                            "a 9-token prompt through MoE layers routed no expert at all")

    def test_tiers_counts_the_grid(self):
        """#3523: the Monitor's VRAM, RAM and disk figures are TIERS's, the grid's colours EMAP's,
        at boot and after the turn. TIERS printed VRAM 0 while EMAP coloured the device's experts:
        the two count the same experts now, each once."""
        pairs, tiers = [], None
        for line in self.lines:
            if line.startswith("TIERS "):
                tiers = line.split()
            elif line.startswith("EMAP ") and tiers:
                pairs.append((tiers, line.split()))
                tiers = None
        self.assertEqual(len(pairs), 2, "a TIERS before each grid: at boot and after the turn")
        for tiers, (_, rows, cols, hexs) in pairs:
            codes = [int(hexs[k:k + 2], 16) >> 6 for k in range(0, len(hexs), 2)]
            self.assertEqual([int(x) for x in tiers[1:4]], [codes.count(2), codes.count(1), codes.count(0)],
                             "TIERS vram ram disk against EMAP")
            self.assertEqual(sum(int(x) for x in tiers[1:4]), int(rows) * int(cols))
            if int(tiers[1]) == 0:
                self.assertEqual(float(tiers[4]), 0.0, "no VRAM GB without VRAM experts")
        self.assertGreater(int(pairs[1][0][1]) + int(pairs[1][0][2]), 0, "the turn's experts held after it")

    def test_prof_still_has_its_ten_fields(self):
        prof = self.line("PROF")
        self.assertEqual(len(prof), 10)
        self.assertEqual(int(prof[3]), MAXTOK, "completion tokens")
        # #1449: forwards is now counted, not derived. Serve mode steps the
        # prompt once and then one step per token except the last (nothing
        # reads past the reply), so a max_tok-limited turn is MAXTOK forwards.
        self.assertEqual(int(prof[9]), MAXTOK, "prefill call plus one step per token but the last")

    def test_prof_phases_are_measured(self):
        """#1449: disk, matmul, attention and lm_head were literal zeros. They
        are per-turn measurements now; on a tiny fixture the head can round to
        0.000, the MoE and attention cannot both."""
        prof = [float(x) for x in self.line("PROF")[1:9]]
        wall, disk, wait, matmul, attention, head = prof[0], prof[3], prof[4], prof[5], prof[6], prof[7]
        self.assertEqual(wait, 0.0)
        self.assertGreaterEqual(min(disk, matmul, attention, head), 0.0)
        self.assertGreater(matmul + attention, 0.0)
        self.assertLessEqual(matmul + attention + head, wall * 1.05 + 0.05)


if __name__ == "__main__":
    unittest.main()
