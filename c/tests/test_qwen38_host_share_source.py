"""The qwen38 CUDA chain's host-share thread: a decode step's hybrid layers' host shares leave the
recording thread at the signal.

A hybrid layer's stream waits (cc_wait_host) for the host's word. When the recording thread served
the share only once it had recorded the layer after, a CUDA call of that layer that waited for the
stream (a launch past the driver's queue, a synchronization, a driver call waiting for the
context's lock while another program used the card under WDDM) left the device spinning on a word
nobody could write: COLI_CUDA_HOST_WAIT_S later the chain was lost and the CPU computed from there.
tests/test_qwen38_cuda_chain.c stages that with a fake device; this pins the shape at source level:

- q38cc_dm_route hands the share over (the pool's server or the host-share thread) right after
  cc_signal and before any later call of the recording (the shared expert, the device's experts,
  cc_wait_host, the sum), and q38cc_dm_layer waits for the same word whoever serves it;
- the forward's decode step goes through q38cc_dm_step, which serves inline only a share nobody
  took; the frame's results wait for q38cc_hs_join; a lost frame gives the jobs up and lets the
  device go (q38cc_hs_lost) before its cc_finish;
- the thread writes the word of a job it cannot serve, so the device never waits on a failure;
- q38cc_dm_serve, which runs on that thread, calls no chain op but the pointer and state reads
  (cc_ptr, cc_lost, cc_host_word_skip), and its spin also stops on a give-up;
- the thread starts with the first share handed to it (never where every expert is on the card);
- COLI_CUDA_CHAIN_HOST_THREAD=0 keeps the old path, read once, and is registered.

  python -m unittest tests.test_qwen38_host_share_source
"""
import re
import unittest
from pathlib import Path

C = Path(__file__).resolve().parent.parent


def read(name):
    return (C / name).read_text(encoding="utf-8").replace("\r\n", "\n")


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
        self.h = read("qwen38_cuda_chain.h")

    def test_route_hands_the_share_over_at_the_signal(self):
        # q38cc_dm_route and q38cc_dm_route_gu are q38cc_dm_route_sh with the shared expert's whole or gate-up half
        f = body(self.h, "static int q38cc_dm_route_sh(Q38CChain *ch, Model *m, Layer *l, int i, int n, unsigned *v, "
                         "struct Q38CCSrv *sv, int hs, int *posted,")
        sig = find(f, "cc_signal(ch->dm_dfl, 0, *v)", where="q38cc_dm_route_sh")
        srv = find(f, "q38cc_srv_post(sv, i, n, *v,", sig, where="q38cc_dm_route_sh")
        hs = find(f, "q38cc_hs_post(ch, m, i, n, *v)) *posted = 2;", sig, where="q38cc_dm_route_sh")
        shared = find(f, "q38cc_shared(ch, m, l, i, n)", sig, where="q38cc_dm_route_sh")
        self.assertLess(srv, hs)
        self.assertLess(hs, shared)
        self.assertIn("if (posted) *posted = 0;", f)
        # the device's experts, its wait and the sum are recorded after the route
        f = body(self.h, "static int q38cc_dm_layer(Q38CChain *ch, Model *m, Layer *l, int i, int n, unsigned *v, "
                         "struct Q38CCSrv *sv, int hs, int *posted) {")
        route = find(f, "q38cc_dm_route(ch, m, l, i, n, &vw, sv, hs, posted)", where="q38cc_dm_layer")
        card = find(f, "q38cc_dm_card(ch, m, i, n)", route, where="q38cc_dm_layer")
        find(f, "q38cc_dm_layer_b(ch, m, i, n, vw)", card, where="q38cc_dm_layer")   # the word the device waits for
        self.assertIn("*v = posted && *posted ? 0 : vw;", f)   # posted NULL: a graph segment's call
        # the other steps (a prompt's, the lanes', layer-major) ask for no hand-over
        self.assertEqual(len(re.findall(r"q38cc_dm_route(?:_gu)?\(ch, m, l, i, n, v, NULL, 0, NULL\)", self.h)), 2)   # _gu: the gate-up half
        # the forward posts nothing to the pool's server itself any more: the route does
        self.assertEqual(len(re.findall(r"q38cc_srv_post\(sv, i, n,", self.h)), 1)
        # the layer after a share the thread serves stays op by op, as after one the recording thread serves
        self.assertIn("!pend_v && !after_hs && (!pending || routed == ch->dm_y)", self.h)

    def test_the_forward_serves_only_what_nobody_took(self):
        h = self.h
        self.assertIn("const int hs = dm && q38cc_hs_on(ch, n);", h)
        # the layer's own handover (hs_prev: the next layer stays op by op), every one joined (hs_used)
        self.assertIn("ok = q38cc_dm_step(ch, m, l, i, n, sv, hs, &pend_i, &pend_v, &hs_prev);", h)
        self.assertIn("hs_used |= hs_prev;", h)
        f = body(h, "static int q38cc_dm_step(Q38CChain *ch, Model *m, Layer *l, int i, int n, Q38CCSrv *sv, int hs, int *pend_i, "
                    "unsigned *pend_v,")
        lay = find(f, "q38cc_dm_layer(ch, m, l, i, n, &v, sv, hs, &posted)", where="q38cc_dm_step")
        srv = find(f, "if (ok && *pend_v) ok = q38cc_dm_serve(ch, m, *pend_i, n, *pend_v);", lay, where="q38cc_dm_step")
        self.assertIn("if (posted == 2) *hs_used = 1;", f[lay:srv])
        self.assertIn("*pend_i = i; *pend_v = v;", f[srv:])

    def test_the_results_wait_for_the_join(self):
        h = self.h
        wait = find(h, "ok = ok && (n > Q38CC_DM_ROWS ? cc_finish() : cc_submit(1));", where="forward")
        join = find(h, "if (hs_used) ok = q38cc_hs_join(!ok) && ok;", wait, where="forward")
        srv = find(h, "if (sv) { ok = q38cc_srv_close(sv, ok, ch->dm_seq) && ok;", wait, where="forward")
        gave = find(h, 'cc_host_wait_gave_up(ch->dm_hfl, "qwen38")', wait, where="forward")
        self.assertLess(join, srv)
        self.assertLess(join, gave)

    def test_a_lost_frame_gives_the_jobs_up_and_lets_the_device_go(self):
        lost = self.h[find(self.h, "lost:   /* a frame failed"):]
        lost = lost[:lost.index("\n}")]
        self.assertLess(lost.index("q38cc_hs_lost(ch);"), lost.index("if (!cc_lost()) cc_finish();"))
        self.assertLess(lost.index("q38cc_hs_lost(ch);"), lost.index("q38cc_recover(m, pos_base);"))
        f = body(self.h, "static void q38cc_hs_lost(Q38CChain *ch) {")
        self.assertIn("(void)q38cc_hs_join(1);", f)
        self.assertIn("((volatile unsigned *)cc_ptr(ch->dm_hfl))[0] = ch->dm_seq;", f)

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

    def test_the_switch_is_read_once_and_registered(self):
        self.assertEqual(self.h.count('getenv("COLI_CUDA_CHAIN_HOST_THREAD")'), 1)
        on = body(self.h, "static int q38cc_hs_on(Q38CChain *ch, int n) {")
        self.assertIn("if (!ch->dm_on) return 0;", on)
        self.assertIn("g_q38cc_hs_state = e && *e == '0' ? -1 : 2;", on)
        # the thread starts for the first share handed to it, never where every expert is on the card
        self.assertNotIn("pthread_create", on)
        up = body(self.h, "static int q38cc_hs_up(void) {")
        self.assertIn("pthread_create(&g_q38cc_hs.th, NULL, q38cc_hs_main, &g_q38cc_hs)", up)
        post = body(self.h, "static int q38cc_hs_post(Q38CChain *ch, Model *m, int i, int n, unsigned v) {")
        self.assertTrue(post.split("\n")[1].strip().startswith("if (!q38cc_hs_up()) return 0;"))
        self.assertIn('{"COLI_CUDA_CHAIN_HOST_THREAD", CE_BOOL, CE_QWEN38, 0, NULL},', read("coli_env.h"))
        env = (C.parent / "docs" / "ENVIRONMENT.md").read_text(encoding="utf-8")
        self.assertIn("| `COLI_CUDA_CHAIN_HOST_THREAD` | on |", env)


if __name__ == "__main__":
    unittest.main()
