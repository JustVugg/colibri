/* ministral_vk.h -- ministral.c's forward on a Vulkan GPU (make ministral VK=1, then
 * COLI_VULKAN=1, which `coli --gpu` sets). Included by ministral.c only.
 *
 * The model lives on the device: weights, KV cache and the residual stream. When the context
 * asked for does not fit, the first layers stay there and the rest run on the CPU with their
 * cache in RAM (the residual stream crosses once per forward). The cache is
 * float32 as on the CPU, float16 when only that fits.
 * A forward records its layers into the dense chain (vk_chain.h) and reads back logits.
 * Weights keep their 16 bits where they fit in free device memory, else every matrix is
 * quantized to int8 per output row at load (MINISTRAL_VK_BITS=8 or 16 decides it).
 * Hugging Face safetensors only: a GGUF runs on the CPU. */
#include "backend_vulkan.h"
#include "vk_chain.h"

typedef struct { ColiVkTensor *q, *k, *v, *o, *gate, *up, *down; VkcBuf *K, *V; } VkLayer;
static struct {
    int on, rows, kv16, layers;
    VkLayer *L;
    ColiVkTensor *head;
    VkcBuf *w, *x, *n, *q, *kt, *vt, *att, *out, *g, *u, *cs, *csq, *logits;
} G;

static ColiVkTensor *vkm_tensor(const Mat *a, int bits) {
    ColiVkTensor *t = NULL;
    if (bits == 16) {
        int fmt = a->type == GQ_BF16 ? 11 : a->type == GQ_F16 ? 14 : 10;
        return coli_vk_tensor_ensure(&t, a->w, NULL, fmt, a->in, a->out, 0) ? t : NULL;
    }
    int8_t *q = xmalloc((size_t)a->in * a->out);
    float *sc = xmalloc((size_t)a->out * sizeof(float));
    const int64_t rb = gq_row_bytes(a->type, a->in);
    #pragma omp parallel
    {
        float *row = xmalloc((size_t)a->in * sizeof(float));
        #pragma omp for
        for (int o = 0; o < a->out; o++) {
            if (gq_dequant_row(a->type, a->w + rb * o, row, a->in)) DIE("cannot decode weights");
            float mx = 0;
            for (int i = 0; i < a->in; i++) if (fabsf(row[i]) > mx) mx = fabsf(row[i]);
            const float s = mx > 0 ? mx / 127.f : 1.f;
            sc[o] = s;
            for (int i = 0; i < a->in; i++) q[(size_t)o * a->in + i] = (int8_t)lrintf(row[i] / s);
        }
        free(row);
    }
    int ok = coli_vk_tensor_ensure(&t, q, sc, 1, a->in, a->out, 0);
    free(q); free(sc);
    return ok ? t : NULL;
}

static size_t vkm_bytes(const Model *m, int bits) {
    size_t n = 0;
    const Cfg *c = &m->c;
    const size_t D = c->hidden, Q = (size_t)c->heads * c->hd, KV = (size_t)c->kv_heads * c->hd, F = c->inter;
    n += (size_t)c->layers * (2 * Q * D + 2 * KV * D + 3 * F * D);
    n += (size_t)c->vocab * D;                  /* the output head; the embedding stays on the host */
    return n * (bits / 8);
}

/* A layer's matrices on the device, and its K and V for the whole context. */
static size_t vkm_layer_bytes(const Model *m, int bits, int kv16) {
    const Cfg *c = &m->c;
    const size_t D = c->hidden, Q = (size_t)c->heads * c->hd, KV = (size_t)c->kv_heads * c->hd, F = c->inter;
    return (2 * Q * D + 2 * KV * D + 3 * F * D) * (bits / 8) + (size_t)m->ctx * KV * (kv16 ? 4 : 8);
}

/* 1: the model, or its first layers, is on the device. 0: run on the CPU (says why). */
static int vkm_init(Model *m, int chunk) {
    const char *on = getenv("COLI_VULKAN");
    if (!coli_vk_init_env("ministral") || !on) return 0;
    atexit(coli_vk_shutdown);
    const Cfg *c = &m->c;
    const size_t D = c->hidden, Q = (size_t)c->heads * c->hd, KV = (size_t)c->kv_heads * c->hd, F = c->inter;
    if (m->is_gguf) { fprintf(stderr, "[ministral] GPU: a GGUF is not supported on the GPU yet, using the CPU\n"); return 0; }
    if (!vkc_init() || !vkc_kvh_ready() || c->hd > 256) {
        fprintf(stderr, "[ministral] GPU: the device or its shaders cannot run this model, using the CPU\n");
        return 0;
    }
    atexit(vkc_shutdown);
    const size_t free_b = coli_vk_free_bytes(), cache16 = (size_t)c->layers * m->ctx * KV * 4;   /* K and V */
    const size_t spare = (size_t)512 << 20;          /* work buffers, the driver, the desktop */
    const char *e = getenv("MINISTRAL_VK_BITS"), *cap = getenv("MINISTRAL_GPU_LAYERS");
    int bits = e ? atoi(e) : vkm_bytes(m, 16) + 2 * cache16 + spare < free_b ? 16 : 8;
    if (bits != 16) bits = 8;
    G.kv16 = vkm_bytes(m, bits) + 2 * cache16 + spare >= free_b;
    G.layers = c->layers;
    /* Does it all fit? If not, as many layers as do, with their cache; the rest and theirs
     * stay in RAM. MINISTRAL_GPU_LAYERS caps the number. */
    const size_t fixed = (size_t)c->vocab * D * (bits / 8) + spare;     /* the output head and work buffers */
    const int asked = cap && *cap ? atoi(cap) : c->layers;
    if (asked < c->layers || vkm_bytes(m, bits) + (G.kv16 ? cache16 : 2 * cache16) + spare >= free_b) {
        G.kv16 = 1;
        const size_t fit = free_b > fixed ? (free_b - fixed) / vkm_layer_bytes(m, bits, 1) : 0;
        G.layers = fit < (size_t)c->layers ? (int)fit : c->layers;
        if (asked < G.layers) G.layers = asked;
        if (G.layers < 1) {
            fprintf(stderr, "[ministral] GPU: no layer goes on the device (%.1f GB free), using the CPU\n", free_b / 1e9);
            return 0;
        }
    }
    G.rows = chunk;
    G.L = calloc((size_t)G.layers, sizeof *G.L);
    if (!G.L) DIE("out of memory");
    int ok = 1;
    for (int i = 0; ok && i < G.layers; i++) {
        const Layer *l = &m->L[i];
        VkLayer *g = &G.L[i];
        ok = (g->q = vkm_tensor(&l->q, bits)) && (g->k = vkm_tensor(&l->k, bits)) && (g->v = vkm_tensor(&l->v, bits))
          && (g->o = vkm_tensor(&l->o, bits)) && (g->gate = vkm_tensor(&l->gate, bits))
          && (g->up = vkm_tensor(&l->up, bits)) && (g->down = vkm_tensor(&l->down, bits))
          && (g->K = vkc_buf((size_t)m->ctx * KV * (G.kv16 ? 2 : 4), VKC_DEV)) && (g->V = vkc_buf((size_t)m->ctx * KV * (G.kv16 ? 2 : 4), VKC_DEV));
    }
    ok = ok && (G.head = vkm_tensor(&m->head, bits));
    const size_t S = (size_t)chunk;
    ok = ok && (G.w = vkc_buf(((size_t)2 * c->layers + 1) * D * 4, VKC_UP))
      && (G.x = vkc_buf(S * D * 4, VKC_DEV)) && (G.n = vkc_buf(S * D * 4, VKC_DEV))
      && (G.q = vkc_buf(S * Q * 4, VKC_DEV)) && (G.kt = vkc_buf(S * KV * 4, VKC_DEV))
      && (G.vt = vkc_buf(S * KV * 4, VKC_DEV)) && (G.att = vkc_buf(S * Q * 4, VKC_DEV))
      && (G.out = vkc_buf(S * D * 4, VKC_DEV)) && (G.g = vkc_buf(S * F * 4, VKC_DEV))
      && (G.u = vkc_buf(S * F * 4, VKC_DEV)) && (G.cs = vkc_buf(S * c->hd * 4, VKC_UP))
      && (G.csq = vkc_buf(S * c->hd * 4, VKC_UP)) && (G.logits = vkc_buf(S * c->vocab * 4, VKC_DOWN));
    if (!ok) {
        fprintf(stderr, "[ministral] GPU: could not put the model on the device, using the CPU\n");
        return 0;       /* what was made is released at exit */
    }
    float *w = vkc_ptr(G.w);
    for (int i = 0; i < c->layers; i++) {
        memcpy(w + (size_t)2 * i * D, m->L[i].norm_in, D * 4);
        memcpy(w + ((size_t)2 * i + 1) * D, m->L[i].norm_post, D * 4);
    }
    memcpy(w + (size_t)2 * c->layers * D, m->norm, D * 4);
    for (int i = 0; i < G.layers; i++) {      /* their cache is on the device now */
        free(m->L[i].K); free(m->L[i].V);
        m->L[i].K = m->L[i].V = NULL;
    }
    const double on_device = (G.layers * vkm_layer_bytes(m, bits, G.kv16) + (size_t)c->vocab * D * (bits / 8)) / 1e9;
    fprintf(stderr, "[ministral] GPU: %d-bit weights, %d-bit cache, %.1f GB on the device\n", bits,
            G.kv16 ? 16 : 32, on_device);
    if (G.layers < c->layers)
        fprintf(stderr, "[ministral] GPU: %d of %d layers on the device, %d on the CPU with %.1f GB of cache in RAM\n",
                G.layers, c->layers, c->layers - G.layers,
                (double)(c->layers - G.layers) * m->ctx * KV * 8 / 1e9);
    return G.on = 1;
}

/* forward() on the device, S <= G.rows tokens */
static void vkm_forward(Model *m, const int *ids, int S, float *logits, int all) {
    const Cfg *c = &m->c;
    const int D = c->hidden, H = c->heads, KVH = c->kv_heads, hd = c->hd, Q = H * hd, KV = KVH * hd;
    const int F = c->inter, p0 = m->pos, h2 = hd / 2, first = all ? 0 : S - 1;
    #define GPU(x) do { if (!(x)) DIE("GPU step failed (" #x ")"); } while (0)
    float *x = xmalloc((size_t)S * D * sizeof(float)), *cs = vkc_ptr(G.cs), *csq = vkc_ptr(G.csq);
    for (int s = 0; s < S; s++) {
        if (ids[s] < 0 || ids[s] >= c->vocab) DIE("token id %d outside the vocabulary", ids[s]);
        gq_dequant_row(m->embed.type, m->embed.w + (int64_t)ids[s] * gq_row_bytes(m->embed.type, D), x + (int64_t)s * D, D);
        float temp = 1.f;
        if (c->temp_beta != 0 && c->yarn_orig)
            temp = 1.f + c->temp_beta * logf(1.f + floorf((float)(p0 + s) / c->yarn_orig));
        for (int j = 0; j < h2; j++) {
            float a = (float)(p0 + s) * m->inv_freq[j];
            float co = cosf(a) * m->rope_scale, si = sinf(a) * m->rope_scale;
            cs[s * hd + 2 * j] = co;         cs[s * hd + 2 * j + 1] = si;
            csq[s * hd + 2 * j] = co * temp; csq[s * hd + 2 * j + 1] = si * temp;   /* the query's temperature */
        }
    }
    VkcRegion *kr = xmalloc((size_t)S * KVH * sizeof *kr);
    for (int s = 0; s < S; s++)
        for (int k = 0; k < KVH; k++)               /* rows [s][head] into the head-major cache (halves) */
            kr[s * KVH + k] = (VkcRegion){ .dst = ((size_t)k * m->ctx + p0 + s) * hd,
                                           .src = ((size_t)s * KVH + k) * hd, .n = (size_t)hd };
    GPU(vkc_begin());
    GPU(vkc_write(G.x, 0, x, (size_t)S * D * 4));
    int layers = 0;
    for (int li = 0; li < G.layers; li++) {
        VkLayer *l = &G.L[li];
        VkcNorm nm = { S, D, 1, 0, D, 0, 0, D, 0, 2 * li * D, 0, 0, c->eps, 1.f };
        GPU(vkc_norm(G.x, G.w, G.n, &nm));
        GPU(vkc_matmul(l->q, G.n, 0, G.q, 0, S));
        GPU(vkc_matmul(l->k, G.n, 0, G.kt, 0, S));
        GPU(vkc_matmul(l->v, G.n, 0, G.vt, 0, S));
        VkcRope rq = { S * H, H, 0, Q, hd, h2, 0, hd }, rk = { S * KVH, KVH, 0, KV, hd, h2, 0, hd };
        GPU(vkc_rope(G.q, G.csq, &rq));
        GPU(vkc_rope(G.kt, G.cs, &rk));
        GPU((G.kv16 ? vkc_copy_regions_h : vkc_copy_regions)(l->K, G.kt, kr, S * KVH));
        GPU((G.kv16 ? vkc_copy_regions_h : vkc_copy_regions)(l->V, G.vt, kr, S * KVH));
        VkcAttn at = { .S = S, .H = H, .KVH = KVH, .hd = hd, .pos_base = p0, .cap = m->ctx, .q_row = Q, .q_seg = hd,
                       .o_row = Q, .scale = 1.f / sqrtf((float)hd) };
        GPU((G.kv16 ? vkc_attn_h : vkc_attn)(G.q, l->K, l->V, G.att, NULL, NULL, &at));
        GPU(vkc_matmul(l->o, G.att, 0, G.out, 0, S));
        VkcEw add = { VKC_EW_ADD, S * D, D, 1, 0, 0, 0, 0, 0, 0, 0, 1.f };
        GPU(vkc_ew(G.x, G.x, G.out, NULL, NULL, &add));
        VkcNorm np = { S, D, 1, 0, D, 0, 0, D, 0, (2 * li + 1) * D, 0, 0, c->eps, 1.f };
        GPU(vkc_norm(G.x, G.w, G.n, &np));
        GPU(vkc_matmul(l->gate, G.n, 0, G.g, 0, S));
        GPU(vkc_matmul(l->up, G.n, 0, G.u, 0, S));
        VkcEw act = { VKC_EW_SWIGLU, S * F, F, 1, 0, 0, 0, 0, 0, 0, 0, 1.f };
        GPU(vkc_ew(G.g, G.g, G.u, NULL, NULL, &act));
        GPU(vkc_matmul(l->down, G.g, 0, G.out, 0, S));
        GPU(vkc_ew(G.x, G.x, G.out, NULL, NULL, &add));
        GPU(vkc_layer_recorded(&layers));
    }
    if (G.layers < c->layers) {       /* the other layers on the CPU, then the head on the device */
        GPU(vkc_submit(1));
        GPU(vkc_read(G.x, 0, x, (size_t)S * D * 4));
        cpu_layers(m, G.layers, x, S);
        float *n = xmalloc((size_t)(S - first) * D * sizeof(float));
        cpu_final_norm(m, n, x, first, S);
        GPU(vkc_begin());
        GPU(vkc_write(G.n, 0, n, (size_t)(S - first) * D * 4));
        free(n);
    } else {
        VkcNorm last = { S - first, D, 1, first * D, D, 0, 0, D, 0, 2 * c->layers * D, 0, 0, c->eps, 1.f };
        GPU(vkc_norm(G.x, G.w, G.n, &last));
    }
    GPU(vkc_matmul(G.head, G.n, 0, G.logits, 0, S - first));
    GPU(vkc_submit(1));
    memcpy(logits, vkc_ptr(G.logits), (size_t)(S - first) * c->vocab * sizeof(float));
    m->pos += S;
    free(x); free(kr);
    #undef GPU
}
