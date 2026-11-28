"""The qwen38 chain's host-share thread (COLI_CUDA_CHAIN_HOST_THREAD): a decode step's hybrid
layers' host shares leave the recording thread at the layer's signal.

Under WDDM, with another program on the card, the recording thread blocked in the driver (the
context lock a cudaSetDevice takes) after a layer's signal. When the share was served by that
thread, or handed over only after the layer was recorded, the device spun on a word nobody could
write: 30 s, then the chain was lost. A blocked driver call cannot be staged in a test, so this
pins the shape at source level:

- the forward hands the share over (the pool's server or the host-share thread) after
  q38cc_dm_layer_a (the routes and the signal) and before q38cc_dm_layer_b (the wait and the sum);
- the frame's results wait for q38cc_hs_join; a lost frame gives the jobs up and lets the device go;
- the thread writes the word of a job it cannot serve, so the device never waits on a failure;
- q38cc_dm_serve, which runs on that thread, calls no chain op but pointer and state reads, and its
  spin also stops on a give-up;
- COLI_CUDA_CHAIN_HOST_THREAD=0 keeps the old path, read once.

  python -m unittest tests.test_qwen38_host_share_source
"""
import re
import unittest
from pathlib import Path

C = Path(__file__).resolve().parent.parent


def find(text, needle, start=0, where=""):
    at = text.find(needle, start)
    if at < 0:
        raise AssertionError(f"{where}: no {needle!r}")
    return at


def body(text, signature):
    """The function from its signature to its closing brace at column 0."""
    at = find(text, signature, where=signature)
    end = text.find("\n}", at)
    return text[at:end + 2]


class Qwen38HostShareSourceTest(unittest.TestCase):
    def setUp(self):
        self.h = (C / "qwen38_cuda_chain.h").read_text(encoding="utf-8").replace("\r\n", "\n")

    def test_the_share_is_handed_over_between_the_signal_and_the_sum(self):
        h = self.h
        a = find(h, "ok = q38cc_dm_layer_a(ch, m, l, i, n, &v);", where="forward")
        srv = find(h, "q38cc_srv_post(sv, i, n, v,", a, where="forward")
        hs = find(h, "q38cc_hs_post(ch, m, i, n, v); posted = hs_used = pend_hs = 1;", a, where="forward")
        b = find(h, "ok = ok && q38cc_dm_layer_b(ch, m, i, n, v);", a, where="forward")
        self.assertLess(a, srv)
        self.assertLess(srv, hs)
        self.assertLess(hs, b)
        self.assertLess(b, find(h, "if (posted) v = 0;", a, where="forward"))
        self.assertIn("const int hs = dm && q38cc_hs_on(ch, n);", h)
        # the layer after a share the thread serves stays op by op, as after one the recording thread serves
        self.assertIn("!pend_v && !pend_hs && (!pending || routed == ch->dm_y)", h)

    def test_the_results_wait_for_the_thread(self):
        h = self.h
        join = find(h, "if (hs_used) ok = q38cc_hs_join(!ok) && ok;", where="forward")
        gave = find(h, 'cc_host_wait_gave_up(ch->dm_hfl, "qwen38"))) goto lost;', join, where="forward")
        self.assertLess(join, gave)

    def test_a_lost_frame_gives_the_jobs_up_and_lets_the_device_go(self):
        lost = self.h[find(self.h, "lost:   /* a frame failed: the device is gone (or would not take a command)"):]
        lost = lost[:lost.index("\n}")]
        self.assertIn("(void)q38cc_hs_join(1);", lost)
        self.assertIn("((volatile unsigned *)cc_ptr(ch->dm_hfl))[0] = ch->dm_seq;", lost)

    def test_the_thread_writes_the_word_of_a_failed_job(self):
        f = body(self.h, "static void *q38cc_hs_main(void *arg) {")
        self.assertIn("q38cc_dm_serve(ch, h->m[k], h->li[k], h->ln[k], h->lv[k])", f)
        fail = f[find(f, "if (!ok) {"):]
        self.assertIn("((volatile unsigned *)cc_ptr(ch->dm_hfl))[0] = h->lv[k];", fail[:400])
        self.assertIn("Q38CC_ST(&h->done, d + 1);", f)
        join = body(self.h, "static int q38cc_hs_join(int fail) {")
        self.assertIn("if (fail) Q38CC_ST(&g_q38cc_hs_abort, 1);", join)
        self.assertIn("Q38CC_ST(&h->err, 0); Q38CC_ST(&g_q38cc_hs_abort, 0);", join)

    def test_serve_makes_no_chain_op_and_stops_on_a_give_up(self):
        f = body(self.h, "static int q38cc_dm_serve(Q38CChain *ch, Model *m, int i, int n, unsigned v) {")
        ops = set(re.findall(r"\bcc_[a-z_]+\(", f))
        self.assertLessEqual(ops, {"cc_ptr(", "cc_lost(", "cc_host_word_skip("}, sorted(ops))
        self.assertIn("__atomic_load_n(&g_q38cc_hs_abort, __ATOMIC_ACQUIRE)", f)

    def test_the_switch_is_read_once(self):
        self.assertEqual(self.h.count('getenv("COLI_CUDA_CHAIN_HOST_THREAD")'), 1)
        on = body(self.h, "static int q38cc_hs_on(Q38CChain *ch, int n) {")
        self.assertIn("if (n > Q38CC_DM_ROWS || !ch->dm_on) return 0;", on)
        self.assertIn("if (!(e && *e == '0'))", on)


if __name__ == "__main__":
    unittest.main()
