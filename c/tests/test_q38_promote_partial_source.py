"""Qwen3.8's CUDA chain takes the partial pool's promotions only where the pool lacks experts.

A host pool that holds every expert the card leaves, but not the card's own (a RAM cap that leaves
room for the card's set), took the partial pool's promotions too (#3168): a promotion put out of the
card an expert RAM held nowhere else, which the file then gave back. An RTX 5090 with Qwen3.8
Flash-Next IQ1_M at --ram 16 pooled 1671 of 1671 and read 0.3-1.4 GB from the file a request, its
decode 15-55% slower than without. The case needs a real model and a card of the right size, so this
pins the choice at source level: the branch that keeps the card's set comes before the partial one,
and it is the pool holding every expert the card leaves that takes it.
"""
import re
import unittest
from pathlib import Path

SRC = (Path(__file__).resolve().parent.parent / "qwen38_cuda_chain.h").read_text(encoding="utf-8")


class PartialPromotions(unittest.TestCase):
    def test_a_pool_with_every_left_expert_keeps_the_cards_set(self):
        full = SRC.index("if (ch->pool_n == all && full) q38cc_promote_init(ch, m);")
        tail = SRC[full:full + 4000]
        keep = re.search(r"else if \([^\n]*ch->pool_n >= left\)(?: \{)?\n\s*fprintf\(stderr, \"\[chain\] qwen38: the host pool holds every expert the card leaves", tail)
        self.assertIsNotNone(keep, "no branch keeps the card's set where the pool holds every expert it leaves")
        partial = tail.index("ch->promo_partial = 1")
        self.assertLess(keep.start(), partial, "the partial pool's promotions come before the branch that keeps the card's set")


if __name__ == "__main__":
    unittest.main()
