/* inkling2_cuchain_park.h -- a conversation parked on the device, included by inkling2_cuchain.h among one
 * layer's pieces, after the ring helpers it uses.
 * The short request after a long conversation (park.h) kept the conversation's first n rows and its convolution
 * states by downloading every state the device held (ink2cc_sync_host: 1.25 GB of halves at 32K, converted one
 * by one into 2.5 GB of floats) and copying n rows of them: 1.9 s before the short request's first token. Here
 * the same rows stay on the device, as they are (the cache's halves or floats): a copy of n rows of each state
 * layer's K and V (a sliding layer's ring rows, min(n, cap)) and of the convolution states, in the stream before
 * the short request's frames. The host's K/V and states are left as they are; the dev->host ranges the restore
 * sets say where they are stale, as after any prompt (the lazy sync). A buffer on the device when the device
 * keeps COLI_PARK_VRAM_HEADROOM_MB (256) free after it, else in mapped host memory (the same layout, the same
 * copies), else the host's copy (0 here). COLI_PARK_DEV=0 keeps the host's copy. The bytes are copied as they are: bit-identical. */
static int ink2cc_park_dev_wanted(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_PARK_DEV"); on = !(e && *e == '0'); }
    return on;
}
static void ink2cc_park_dev_drop(Model *m) {
    Ink2CuChain *ch = ink2cc_of(m);
    if (!ch) return;
    cc_free(ch->pk_buf); ch->pk_buf = NULL;
    ch->pk_on = 0;
}
/* the regions of state layer v's K (V: kv = 1) between the cache (rows of cap, head-major) and the park buffer at
 * off floats, n rows a head; to_park 1 from the cache into the buffer. Offsets and counts in floats. */
static int ink2cc_park_regions(Ink2CuChain *ch, const Cfg *c, int v, int n, size_t off, int to_park) {
    const int KV = L_KV(c, v), hd = L_HD(c, v), cap = ch->cap[v], rows = n < cap ? n : cap;
    const size_t es = ch->kvh ? 2 : sizeof(float), run_b = (size_t)rows * hd * es, head_b = (size_t)cap * hd * es;
    CcRegion *rg = ink2cc_rg(ch, (size_t)KV);
    if (!rg || run_b % 4 || head_b % 4) return 0;
    for (int h = 0; h < KV; h++) {
        const size_t cache = (size_t)h * (head_b / 4), park = off + (size_t)h * (run_b / 4);
        rg[h] = to_park ? (CcRegion){park, cache, run_b / 4} : (CcRegion){cache, park, run_b / 4};
    }
    return KV;
}
static size_t ink2cc_park_floats(Ink2CuChain *ch, const Cfg *c, int n, size_t *csd_off) {
    size_t f = 0;
    const size_t es = ch->kvh ? 2 : sizeof(float);
    for (int v = 0; v < ch->NS; v++) {
        const int rows = n < ch->cap[v] ? n : ch->cap[v];
        f += 2 * ((size_t)L_KV(c, v) * rows * L_HD(c, v) * es / 4);
    }
    *csd_off = f;
    return f + ch->csd_n;
}
/* 1: the conversation's n rows and states are parked on the device (or in mapped host memory); 0: not (the caller
 * keeps the host's copy). The device must hold the whole state: no rows or states the host wrote still to go up. */
static int ink2cc_park_dev_save(Model *m, int n) {
    Ink2CuChain *ch = ink2cc_of(m);
    if (!ch || !ch->single || !ink2cc_park_dev_wanted()) return 0;
    ink2cc_flush_books(m);
    Cfg *c = &m->c;
    if (!ch->ok || ch->failed || cc_lost() || ch->pk_on || n <= 0 || !ch->rings || ch->cs_where == INK2CC_HOST ||
        ch->max_t != m->max_t || ch->hostK != m->K)
        return 0;
    const size_t es = ch->kvh ? 2 : sizeof(float);
    int maxkv = 1;
    for (int v = 0; v < ch->NS; v++) {
        const int rows = n < ch->cap[v] ? n : ch->cap[v];
        if (ch->dlo[v] < ch->dhi[v] || !ch->kc[v] || !ch->vc[v] || ch->cap[v] != kv_ring_rows(c, v, m->max_t) ||
            ((size_t)rows * L_HD(c, v) * es) % 4 || ((size_t)ch->cap[v] * L_HD(c, v) * es) % 4)
            return 0;
        if (L_KV(c, v) > maxkv) maxkv = L_KV(c, v);
    }
    if (!ink2cc_rg(ch, (size_t)maxkv)) return 0;   /* every failure past here is the device's */
    size_t csd_off = 0;
    const size_t fl = ink2cc_park_floats(ch, c, n, &csd_off), bytes = fl * sizeof(float);
    static int head_mb = -1;   /* COLI_PARK_VRAM_HEADROOM_MB, read once */
    if (head_mb < 0) { const char *hr = getenv("COLI_PARK_VRAM_HEADROOM_MB"); head_mb = hr && atoi(hr) >= 0 ? atoi(hr) : 256; }
    const size_t head = (size_t)head_mb << 20;
    size_t free_b = 0, tot_b = 0;
    CcBuf *b = NULL;
    int where = 0;   /* 1 device, 2 mapped host */
    if (coli_cuda_mem_info(g_ink_cuda_dev, &free_b, &tot_b) && free_b >= bytes + head && (b = cc_buf(bytes, CC_DEV_NOZERO))) where = 1;
    else if ((b = cc_buf(bytes, CC_DOWN))) where = 2;
    if (!b) return 0;
    int ok = cc_begin() && ink2cc_rings_normalize(ch, c);
    size_t off = 0;
    for (int v = 0; v < ch->NS && ok; v++) {
        int k = ink2cc_park_regions(ch, c, v, n, off, 1);
        ok = k > 0 && cc_copy_regions(b, ch->kc[v], ch->rg, k);
        const int rows = n < ch->cap[v] ? n : ch->cap[v];
        off += (size_t)L_KV(c, v) * rows * L_HD(c, v) * es / 4;
        k = ok ? ink2cc_park_regions(ch, c, v, n, off, 1) : 0;
        ok = k > 0 && cc_copy_regions(b, ch->vc[v], ch->rg, k);
        off += (size_t)L_KV(c, v) * rows * L_HD(c, v) * es / 4;
    }
    if (ok && off != csd_off) ok = 0;
    if (ok && ch->csd_n) {
        CcRegion r = {csd_off, 0, ch->csd_n};
        ok = cc_copy_regions(b, ch->rings, &r, 1);
    }
    ok = ok && cc_submit(0);
    if (!ok) {
        cc_free(b);
        ink2cc_recover(m, m->kv_len);
        return 0;
    }
    for (int v = 0; v < ch->NS; v++) {
        ch->pk_lo[v] = ch->dev_lo[v]; ch->pk_hi[v] = ch->dev_hi[v];
        ch->pk_kc[v] = ch->kc[v]; ch->pk_vc[v] = ch->vc[v];
    }
    ch->pk_buf = b; ch->pk_n = n; ch->pk_csd_off = csd_off; ch->pk_gen = ch->mirror_gen; ch->pk_on = 1;
    if (getenv("COLI_PREFIX_LOG"))
        fprintf(stderr, "[PREFIX] parked on the %s: %d rows, %.1f MiB\n", where == 1 ? "device" : "host (mapped)", n,
                (double)bytes / 1048576.0);
    return 1;
}
/* whether the parked rows can come back after a request that held `written` positions (16 more a verify may have
 * written): the same caches, the request inside the rows kept apart, and a ring the request did not swap where
 * only its first rows are kept */
static int ink2cc_park_dev_ready(Model *m, int written) {
    Ink2CuChain *ch = ink2cc_of(m);
    if (!ch || !ch->pk_on || !ch->ok || ch->failed || cc_lost() || ch->pk_gen != ch->mirror_gen ||
        ch->max_t != m->max_t || written + 16 > ch->pk_n)
        return 0;
    for (int v = 0; v < ch->NS; v++)
        if (ch->pk_n < ch->cap[v] && (ch->kc[v] != ch->pk_kc[v] || ch->vc[v] != ch->pk_vc[v])) return 0;
    return 1;
}
/* the parked rows and states back into the current caches; the device holds the conversation again, newer than
 * the host over [0, max(its old dev->host range, n)). Frees the buffer. */
static void ink2cc_park_dev_restore(Model *m) {
    Ink2CuChain *ch = ink2cc_of(m);
    Cfg *c = &m->c;
    if (!ch || !ch->pk_on) return;
    ink2cc_flush_books(m);
    const int n = ch->pk_n;
    int ok = cc_begin();
    size_t off = 0;
    for (int v = 0; v < ch->NS && ok; v++) {
        const int rows = n < ch->cap[v] ? n : ch->cap[v];
        const size_t step = (size_t)L_KV(c, v) * rows * L_HD(c, v) * (ch->kvh ? 2 : sizeof(float)) / 4;
        int k = ink2cc_park_regions(ch, c, v, n, off, 0);
        ok = k > 0 && cc_copy_regions(ch->kc[v], ch->pk_buf, ch->rg, k);
        off += step;
        k = ok ? ink2cc_park_regions(ch, c, v, n, off, 0) : 0;
        ok = k > 0 && cc_copy_regions(ch->vc[v], ch->pk_buf, ch->rg, k);
        off += step;
    }
    if (ok && ch->csd_n) {
        CcRegion r = {0, ch->pk_csd_off, ch->csd_n};
        ok = cc_copy_regions(ch->rings, ch->pk_buf, &r, 1);
    }
    ok = ok && cc_submit(0);
    ink2cc_park_dev_drop(m);   /* cc_free waits for the copies */
    if (!ok) { ink2cc_recover(m, m->kv_len); return; }
    ink2cc_drop_graph(ch);
    if (ch->ring_sel) memset(ch->ring_sel, 0, (size_t)4 * ch->NS);
    for (int v = 0; v < ch->NS; v++) {
        ch->dlo[v] = ch->dhi[v] = 0;
        ch->dev_lo[v] = 0;
        ch->dev_hi[v] = ch->pk_lo[v] < ch->pk_hi[v] && ch->pk_hi[v] > n ? ch->pk_hi[v] : n;
    }
    ch->cs_where = INK2CC_DEV; ch->host_zero = 0;
}
