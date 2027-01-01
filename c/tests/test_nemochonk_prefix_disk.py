"""NemoChonk's system prompts on disk (nemochonk.c's nc_pd_*, NC_PREFIX_DISK=1): a fresh engine takes the system prompt an
earlier one read from its file, and answers with the logits of an engine that read the whole prompt, to the last digit.

The engine compared with keeps the store on and the disk off, so it cuts the prompt at the same places: on a card the
cuts move the last bits by themselves.

Each engine here is a new process, so nothing comes from the prefix store in memory. The model, the harness and the GPU
switches (NC_TEST_CUDA=1, NC_TEST_METAL=1) are test_nemochonk_prefix_store.py's.
"""
import os
import re
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_nemochonk_prefix_store as base  # noqa: E402
from test_nemochonk_prefix_store import ENGINE, OTHER, Q1, Q2, SYSTEM, chat, logits, ntok, system_turn  # noqa: E402

HEAD = struct.Struct("<8sQQQQii")      # NcPdHead


@unittest.skipUnless(ENGINE.exists(), "nemochonk is not built")
class NemochonkPrefixDisk(base.Fixture, unittest.TestCase):
    N = 12

    def setUp(self):
        self.at = self.dir / self.id().rsplit(".", 1)[1]

    def run1(self, prompt, **env):
        """One request to a new engine: its bytes and its log."""
        e = self.spawn(**dict({"NC_PREFIX_DISK": "1", "NC_PREFIX_DIR": str(self.at)}, **env))
        out = e.ask("r", prompt, max_tok=self.N)
        return out, e.close()

    def same(self, log, k, prompt, out):
        fresh, want = self.run1(prompt, NC_PREFIX_DISK="0")
        self.assertEqual(out, fresh, "bytes differ from a fresh read")
        self.assertEqual(logits(log, k), logits(want), "logits differ from a fresh read")

    def files(self):
        return sorted(self.at.glob("*")) if self.at.exists() else []

    def taken(self, log):
        return [int(p) for p in re.findall(r"disk: a system prompt of (\d+) tokens from", log)]

    def test_a_new_engine_takes_the_system_prompt(self):
        P = ntok(system_turn())
        _, log = self.run1(chat(Q1))
        self.assertEqual(self.taken(log), [])
        self.assertEqual(len(self.files()), 1, log[-3000:])
        data = self.files()[0].read_bytes()
        self.assertEqual(HEAD.unpack_from(data)[5], P)
        out, log = self.run1(chat(Q2))
        self.assertEqual(self.taken(log), [P], log[-3000:])
        self.assertIn(f"[PREFIX] reusing {P} of", log)
        self.same(log, 0, chat(Q2), out)
        self.assertEqual([f.read_bytes() for f in self.files()], [data])

    def test_what_comes_from_disk_goes_to_the_store(self):
        self.run1(chat(Q1))
        e = self.spawn(NC_PREFIX_DISK="1", NC_PREFIX_DIR=str(self.at))
        e.ask("a", chat(Q1), max_tok=self.N)
        e.ask("b", chat(Q1, system=OTHER), max_tok=self.N)
        out = e.ask("c", chat(Q2), max_tok=self.N)
        log = e.close()
        self.assertEqual(self.taken(log), [ntok(system_turn())], log[-3000:])
        self.assertIn(f"[PREFIX] {ntok(system_turn())} of {ntok(chat(Q2))} prompt tokens from the store", log)
        self.same(log, 2, chat(Q2), out)

    def test_a_conversation_is_never_written(self):
        long = Q1 * 4
        self.run1(b"<s>[INST]" + long + b"[/INST]" + long + b"</s>[INST]" + Q2 + b"[/INST]")     # no system prompt
        self.assertEqual(self.files(), [])
        self.run1(chat(long))
        ids = self.files()[0].read_bytes()[HEAD.size:][:4 * ntok(system_turn())]
        text = bytes(i for i, in struct.iter_unpack("<i", ids) if 32 <= i < 127)
        self.assertEqual(len(self.files()), 1)
        self.assertEqual(text, SYSTEM)

    def test_a_damaged_file_is_deleted_and_the_prompt_read(self):
        self.run1(chat(Q1))
        path = self.files()[0]
        good = path.read_bytes()
        flipped = bytearray(good)
        flipped[len(good) // 2] ^= 1
        for bad in (good[:-7], good[:20], b"", good + b"x", bytes(flipped)):
            with self.subTest(size=len(bad)):
                path.write_bytes(bad)
                out, log = self.run1(chat(Q2))
                self.assertIn("is not whole: deleted", log)
                self.assertEqual(self.taken(log), [])
                self.same(log, 0, chat(Q2), out)
                self.assertEqual(path.read_bytes(), good)        # written again

    def test_another_model_or_setting_takes_nothing(self):
        self.run1(chat(Q1))
        _, log = self.run1(chat(Q2), NC_PCHUNK="64")
        self.assertEqual(self.taken(log), [])
        params = self.dir / "params.json"
        was = params.stat()
        try:
            os.utime(params, (was.st_atime, was.st_mtime - 100))
            _, log = self.run1(chat(Q2))
            self.assertEqual(self.taken(log), [])
        finally:
            os.utime(params, (was.st_atime, was.st_mtime))
        _, log = self.run1(chat(Q2))
        self.assertEqual(self.taken(log), [ntok(system_turn())])

    def test_the_cap_keeps_the_last_used(self):
        self.run1(chat(Q1))
        first = self.files()[0]
        cap = str(1.5 * first.stat().st_size / 1048576)
        self.run1(chat(Q1, system=OTHER), NC_PREFIX_DISK_MB=cap)
        self.assertEqual(len(self.files()), 1)
        self.assertNotEqual(self.files(), [first])
        (self.at / "mine.bin").write_bytes(b"not the engine's")
        self.run1(chat(Q1), NC_PREFIX_DISK_MB=cap)
        self.assertEqual(self.files(), sorted([first, self.at / "mine.bin"]))
        self.run1(chat(Q1, system=OTHER), NC_PREFIX_DISK_MB="0.001")       # a file over the cap is not written
        self.assertEqual(self.files(), sorted([first, self.at / "mine.bin"]))

    def test_off_unless_asked_and_never_through_a_link(self):
        for env in ({"NC_PREFIX_DISK": "0"}, {"COLI_PREFIX_STORE": "0"}, {"COLI_KV_PREFIX": "0"}):
            with self.subTest(**env):
                self.run1(chat(Q1), **env)
                self.assertEqual(self.files(), [])
        real = self.dir / "elsewhere"
        real.mkdir()
        try:
            self.at.symlink_to(real, target_is_directory=True)
        except OSError:
            self.skipTest("no symlinks here")
        _, log = self.run1(chat(Q1))
        self.assertIn("is a link", log)
        self.assertEqual(list(real.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
