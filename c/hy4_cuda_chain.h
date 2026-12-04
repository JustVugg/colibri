/* hy4_cuda_chain.h -- Hy4-Flash CUDA Graph capture/replay manager (HY4_CC_GRAPH).
 *
 * Host-side C99/C++17 header managing a single captured cudaGraphExec_t per
 * shape_key with a fixed device-pointer staging buffer (Hy4CcStepParams) so
 * per-step dynamic parameters (pos, kv_len, n_sel, token_id) update on every
 * decode step via cudaMemcpyAsync BEFORE cudaGraphLaunch — ZERO recapture!
 *
 * Usage pattern per decode step:
 *   Hy4CcStepParams step = { pos, kv_len, n_sel, token_id };
 *   Hy4CcGraphStatus st = hy4cc_graph_begin_or_replay(&g, shape_key, &step);
 *   if (st == HY4CC_GRAPH_ERROR) { ... handle error ... }
 *   if (st == HY4CC_GRAPH_CAPTURE) {
 *       // Enqueue kernels on g.stream using hy4cc_graph_d_pos(&g), etc.
 *       ...
 *       if (hy4cc_graph_end(&g) != 0) { ... handle capture/launch error ... }
 *   }
 *   // If st == HY4CC_GRAPH_REPLAYED, the step is already queued on g.stream.
 */
#ifndef COLI_HY4_CUDA_CHAIN_H
#define COLI_HY4_CUDA_CHAIN_H

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef HY4CC_HOST_RING
#define HY4CC_HOST_RING 8
#endif

typedef struct {
    int pos;        /* current decode token position (0, 1, 2, ...) */
    int kv_len;     /* active KV cache length (pos + 1, or min(pos + 1, swa_window)) */
    int n_sel;      /* DSA sparse selected token count (0 when dense/SWA) */
    int token_id;   /* current input token id (optional) */
} Hy4CcStepParams;

typedef enum {
    HY4CC_GRAPH_ERROR    = -1,
    HY4CC_GRAPH_CAPTURE  =  0,
    HY4CC_GRAPH_REPLAYED =  1
} Hy4CcGraphStatus;

typedef struct {
    cudaStream_t     stream;
    int              owns_stream;
    cudaGraph_t      graph;
    cudaGraphExec_t  exec;
    int              captured;     /* 1 once exec is instantiated and valid */
    int              capturing;    /* 1 while stream capture is active */
    int              enabled;      /* 1 unless HY4_CC_GRAPH=0 or disabled on error */
    uint64_t         shape_key;    /* invalidates & recaptures if changed */
    uint64_t         captures;     /* total successful graph captures */
    uint64_t         replays;      /* total successful graph replays */
    Hy4CcStepParams *h_ring;       /* pinned host ring [HY4CC_HOST_RING] */
    unsigned         h_ring_idx;   /* next slot in h_ring */
    Hy4CcStepParams *d_step;       /* fixed device staging pointer (never moves) */
} Hy4CcGraph;

/* Fixed device-pointer accessors (safe to bake into captured graph kernels). */
static inline const int *hy4cc_graph_d_pos(const Hy4CcGraph *g) {
    return g && g->d_step ? &g->d_step->pos : NULL;
}

static inline const int *hy4cc_graph_d_kv_len(const Hy4CcGraph *g) {
    return g && g->d_step ? &g->d_step->kv_len : NULL;
}

static inline const int *hy4cc_graph_d_n_sel(const Hy4CcGraph *g) {
    return g && g->d_step ? &g->d_step->n_sel : NULL;
}

static inline const int *hy4cc_graph_d_token_id(const Hy4CcGraph *g) {
    return g && g->d_step ? &g->d_step->token_id : NULL;
}

/* Initialize a Hy4CcGraph manager.
 * If stream == NULL, creates a non-blocking CUDA stream owned by this manager.
 * Respects HY4_CC_GRAPH=0 env var to disable graph capture cleanly.
 * Returns 0 on success, -1 on CUDA error. */
static inline int hy4cc_graph_init(Hy4CcGraph *g, cudaStream_t stream) {
    if (!g) return -1;
    memset(g, 0, sizeof(*g));

    const char *env = getenv("HY4_CC_GRAPH");
    g->enabled = (env && atoi(env) == 0) ? 0 : 1;

    if (stream != NULL) {
        g->stream = stream;
        g->owns_stream = 0;
    } else {
        cudaError_t err = cudaStreamCreateWithFlags(&g->stream, cudaStreamNonBlocking);
        if (err != cudaSuccess) {
            fprintf(stderr, "[hy4cc] cudaStreamCreateWithFlags failed: %s\n", cudaGetErrorString(err));
            return -1;
        }
        g->owns_stream = 1;
    }

    cudaError_t err = cudaHostAlloc((void **)&g->h_ring,
                                    (size_t)HY4CC_HOST_RING * sizeof(Hy4CcStepParams),
                                    cudaHostAllocDefault);
    if (err != cudaSuccess) {
        fprintf(stderr, "[hy4cc] cudaHostAlloc(h_ring) failed: %s\n", cudaGetErrorString(err));
        if (g->owns_stream) cudaStreamDestroy(g->stream);
        memset(g, 0, sizeof(*g));
        return -1;
    }
    memset(g->h_ring, 0, (size_t)HY4CC_HOST_RING * sizeof(Hy4CcStepParams));

    err = cudaMalloc((void **)&g->d_step, sizeof(Hy4CcStepParams));
    if (err != cudaSuccess) {
        fprintf(stderr, "[hy4cc] cudaMalloc(d_step) failed: %s\n", cudaGetErrorString(err));
        cudaFreeHost(g->h_ring);
        if (g->owns_stream) cudaStreamDestroy(g->stream);
        memset(g, 0, sizeof(*g));
        return -1;
    }
    err = cudaMemsetAsync(g->d_step, 0, sizeof(Hy4CcStepParams), g->stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "[hy4cc] cudaMemsetAsync(d_step) failed: %s\n", cudaGetErrorString(err));
        cudaFree(g->d_step);
        cudaFreeHost(g->h_ring);
        if (g->owns_stream) cudaStreamDestroy(g->stream);
        memset(g, 0, sizeof(*g));
        return -1;
    }
    return 0;
}

/* Destroy captured graph/exec while keeping stream and staging buffers intact. */
static inline void hy4cc_graph_invalidate(Hy4CcGraph *g) {
    if (!g) return;
    if (g->exec != NULL) {
        cudaGraphExecDestroy(g->exec);
        g->exec = NULL;
    }
    if (g->graph != NULL) {
        cudaGraphDestroy(g->graph);
        g->graph = NULL;
    }
    g->captured = 0;
    g->capturing = 0;
    g->shape_key = 0;
}

/* Upload per-step dynamic parameters to fixed device staging buffer d_step.
 * Always called outside stream capture so every replay sees updated pos/kv_len. */
static inline int hy4cc_graph_update_step(Hy4CcGraph *g, const Hy4CcStepParams *step) {
    if (!g || !g->h_ring || !g->d_step || !step) return -1;
    unsigned slot = (g->h_ring_idx++) & (HY4CC_HOST_RING - 1u);
    g->h_ring[slot] = *step;
    cudaError_t err = cudaMemcpyAsync(g->d_step, &g->h_ring[slot],
                                      sizeof(Hy4CcStepParams),
                                      cudaMemcpyHostToDevice, g->stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "[hy4cc] step H2D staging failed: %s\n", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

/* Begin capture or replay the instantiated CUDA graph for shape_key.
 * Always stages *step (if non-null) into fixed d_step on g->stream first.
 * Returns:
 *   HY4CC_GRAPH_REPLAYED (1): graph launched; caller skips enqueuing kernels.
 *   HY4CC_GRAPH_CAPTURE  (0): caller enqueues kernels on g->stream then calls hy4cc_graph_end().
 *   HY4CC_GRAPH_ERROR   (-1): CUDA error occurred. */
static inline Hy4CcGraphStatus hy4cc_graph_begin_or_replay(Hy4CcGraph *g,
                                                           uint64_t shape_key,
                                                           const Hy4CcStepParams *step) {
    if (!g || !g->d_step) return HY4CC_GRAPH_ERROR;

    if (step != NULL) {
        if (hy4cc_graph_update_step(g, step) != 0) {
            return HY4CC_GRAPH_ERROR;
        }
    }

    if (!g->enabled) {
        g->capturing = 0;
        return HY4CC_GRAPH_CAPTURE;
    }

    if (g->captured && g->shape_key == shape_key && g->exec != NULL) {
        cudaError_t err = cudaGraphLaunch(g->exec, g->stream);
        if (err != cudaSuccess) {
            fprintf(stderr, "[hy4cc] cudaGraphLaunch(replay) failed: %s\n", cudaGetErrorString(err));
            return HY4CC_GRAPH_ERROR;
        }
        g->replays++;
        return HY4CC_GRAPH_REPLAYED;
    }

    if (g->captured) {
        hy4cc_graph_invalidate(g);
    }

    cudaError_t err = cudaStreamBeginCapture(g->stream, cudaStreamCaptureModeThreadLocal);
    if (err != cudaSuccess) {
        fprintf(stderr, "[hy4cc] cudaStreamBeginCapture failed: %s\n", cudaGetErrorString(err));
        g->capturing = 0;
        return HY4CC_GRAPH_ERROR;
    }
    g->capturing = 1;
    g->shape_key = shape_key;
    return HY4CC_GRAPH_CAPTURE;
}

/* Finish stream capture, instantiate cudaGraphExec_t, and launch it for the
 * captured step so the first step produces output identically to replays.
 * If capture was not active (e.g. HY4_CC_GRAPH=0), this is a no-op returning 0.
 * Returns 0 on success, -1 on CUDA error. */
static inline int hy4cc_graph_end(Hy4CcGraph *g) {
    if (!g) return -1;
    if (!g->capturing) return 0;
    g->capturing = 0;

    cudaError_t err = cudaStreamEndCapture(g->stream, &g->graph);
    if (err != cudaSuccess || g->graph == NULL) {
        fprintf(stderr, "[hy4cc] cudaStreamEndCapture failed: %s\n", cudaGetErrorString(err));
        if (g->graph) { cudaGraphDestroy(g->graph); g->graph = NULL; }
        return -1;
    }

    err = cudaGraphInstantiateWithFlags(&g->exec, g->graph, 0);
    if (err != cudaSuccess || g->exec == NULL) {
        fprintf(stderr, "[hy4cc] cudaGraphInstantiateWithFlags failed: %s\n", cudaGetErrorString(err));
        cudaGraphDestroy(g->graph);
        g->graph = NULL;
        g->exec = NULL;
        return -1;
    }

    err = cudaGraphLaunch(g->exec, g->stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "[hy4cc] cudaGraphLaunch(initial) failed: %s\n", cudaGetErrorString(err));
        hy4cc_graph_invalidate(g);
        return -1;
    }

    g->captured = 1;
    g->captures++;
    return 0;
}

/* Free all CUDA graph, staging buffer, and owned stream resources. */
static inline void hy4cc_graph_free(Hy4CcGraph *g) {
    if (!g) return;
    if (g->stream != NULL) {
        cudaStreamSynchronize(g->stream);
    }
    hy4cc_graph_invalidate(g);
    if (g->d_step != NULL) {
        cudaFree(g->d_step);
        g->d_step = NULL;
    }
    if (g->h_ring != NULL) {
        cudaFreeHost(g->h_ring);
        g->h_ring = NULL;
    }
    if (g->owns_stream && g->stream != NULL) {
        cudaStreamDestroy(g->stream);
    }
    memset(g, 0, sizeof(*g));
}

#ifdef __cplusplus
}
#endif

#endif /* COLI_HY4_CUDA_CHAIN_H */
