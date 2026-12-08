/* Offline b10809 client for the frozen ordinary E1 reference sequence.
 * Keeps model evaluation in the installed llama.cpp/ggml libraries. */
#include "llama.h"
#include <mach-o/dyld.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { VOCAB = 248320, PROMPT = 8, FULL = 38, TOPK = 8 };

typedef struct {
    FILE *file;
    int end;
    int rows;
    bool unusable;
} Routes;

static void fail(const char *reason) {
    fprintf(stderr, "REFERENCE_FAILURE %s\n", reason);
    exit(EXIT_FAILURE);
}

static void phase(const char *name) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now)) fail("monotonic clock");
    fprintf(stderr, "C30E_MEM %llu %ld %s -\n",
            (unsigned long long)now.tv_sec * 1000000000ULL + now.tv_nsec,
            (long)getpid(), name);
}

static FILE *output(const char *dir, const char *name) {
    char path[4096];
    int len = snprintf(path, sizeof path, "%s/%s", dir, name);
    if (len < 0 || (size_t)len >= sizeof path) fail("output path");
    FILE *file = fopen(path, "wbx");
    if (!file) fail("exclusive output creation");
    return file;
}

static void save_vocab(const struct llama_vocab *vocab, const char *dir) {
    FILE *file = output(dir, "vocab.nul");
    for (int i = 0; i < VOCAB; i++) {
        const char *piece = llama_vocab_get_text(vocab, i);
        if (!piece) fail("vocabulary entry missing");
        size_t size = strlen(piece) + 1;
        if (fwrite(piece, 1, size, file) != size) fail("vocabulary write");
    }
    if (fclose(file)) fail("vocabulary close");
}

/* These are ordinary named graph tensors at b10809. Read their actual
 * strides: the top-k tensor can be a view over the full argsort. */
static bool export_route(struct ggml_tensor *tensor, bool ask, void *data) {
    Routes *routes = data;
    if (!routes->rows || routes->unusable) return !ask;
    int layer, used;
    bool ids = sscanf(tensor->name, "ffn_moe_topk-%d%n", &layer, &used) == 1
               && tensor->name[used] == '\0';
    bool norm = !ids && sscanf(tensor->name, "ffn_moe_weights_norm-%d%n", &layer, &used) == 1
                && tensor->name[used] == '\0';
    bool scaled = !ids && !norm &&
                  sscanf(tensor->name, "ffn_moe_weights_scaled-%d%n", &layer, &used) == 1
                  && tensor->name[used] == '\0';
    if (ask) return ids || norm || scaled;
    if (!ids && !norm && !scaled) return true;
    if (!tensor->buffer || !ggml_backend_buffer_is_host(tensor->buffer) || !tensor->data ||
        layer < 0 || layer >= 40 || tensor->type != (ids ? GGML_TYPE_I32 : GGML_TYPE_F32) ||
        tensor->ne[0] != (scaled ? 1 : TOPK) || tensor->ne[1] != (scaled ? TOPK : routes->rows) ||
        tensor->ne[2] != (scaled ? routes->rows : 1) || tensor->ne[3] != 1) {
        fprintf(stderr, "REFERENCE_ROUTES_UNAVAILABLE tensor=%s\n", tensor->name);
        routes->unusable = true;
        return true;
    }
    for (int row = 0; row < routes->rows; row++) {
        if (fprintf(routes->file, "%d %d %d %s", routes->end, layer, row,
                    ids ? "ids" : scaled ? "scaled" : "norm") < 0)
            fail("route write");
        for (int k = 0; k < TOPK; k++) {
            size_t offset = scaled ? k * tensor->nb[1] + row * tensor->nb[2]
                                   : k * tensor->nb[0] + row * tensor->nb[1];
            const char *cell = (const char *)tensor->data + offset;
            int written;
            if (ids) {
                int32_t value;
                memcpy(&value, cell, sizeof value);
                written = fprintf(routes->file, " %d", value);
            } else {
                float value;
                memcpy(&value, cell, sizeof value);
                written = fprintf(routes->file, " %a", (double)value);
            }
            if (written < 0) fail("route value write");
        }
        if (fputc('\n', routes->file) == EOF) fail("route write");
    }
    return true;
}

static void loaded_images(void) {
    for (uint32_t i = 0; i < _dyld_image_count(); i++) {
        const char *name = _dyld_get_image_name(i);
        if (name && strncmp(name, "/System/", 8) && strncmp(name, "/usr/lib/", 9))
            fprintf(stderr, "REFERENCE_IMAGE %s\n", name);
    }
}

int main(int argc, char **argv) {
    if (argc != 6 || (strcmp(argv[1], "check") && strcmp(argv[1], "replay")))
        fail("usage: MODE CPU_MODULE GGUF FROZEN_IDS OUTPUT_DIR");
    bool check = !strcmp(argv[1], "check");
    llama_token ids[FULL];
    FILE *input = fopen(argv[4], "r");
    if (!input) fail("frozen IDs open");
    for (int i = 0; i < FULL; i++)
        if (fscanf(input, "%d", &ids[i]) != 1 || ids[i] < 0 || ids[i] >= VOCAB)
            fail("invalid frozen ID");
    char extra;
    if (fscanf(input, " %c", &extra) != EOF || ferror(input) || fclose(input))
        fail("trailing or unreadable input");
    phase("loading");
    if (!ggml_backend_load(argv[2])) fail("pinned CPU backend load");
    llama_backend_init();
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu || ggml_backend_dev_count() != 1 || ggml_backend_reg_count() != 1)
        fail("CPU must be the only registered device and backend");
    fprintf(stderr, "REFERENCE_BACKEND %s\n", ggml_backend_dev_name(cpu));
    ggml_backend_dev_t no_offload[] = {NULL};
    struct llama_model_params mp = llama_model_default_params();
    mp.devices = no_offload;
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false;
    mp.load_mtp = false;
    mp.vocab_only = check;
    struct llama_model *model = llama_model_load_from_file(argv[3], mp);
    if (!model) fail("model API load");
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    // The metadata-only load does not initialize the trunk's layer geometry.
    if (!vocab || llama_vocab_n_tokens(vocab) != VOCAB || (!check && llama_model_n_layer(model) != 40))
        fail("reference model geometry");
    fprintf(stderr, "REFERENCE_VOCAB size=%d bos=%d eos=%d add_bos=%d add_eos=%d\n",
            VOCAB, llama_vocab_bos(vocab), llama_vocab_eos(vocab),
            llama_vocab_get_add_bos(vocab), llama_vocab_get_add_eos(vocab));
    for (int i = 0; i < FULL; i++) fprintf(stderr, "%s%d", i ? " " : "REFERENCE_IDS ", ids[i]);
    fputc('\n', stderr);
    save_vocab(vocab, argv[5]);
    if (!check) {
        Routes routes = {.file = output(argv[5], "routes.txt")};
        struct llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 64;
        cp.n_batch = cp.n_ubatch = PROMPT;
        cp.n_seq_max = 1;
        cp.n_threads = cp.n_threads_batch = 1;
        cp.ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT;
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.offload_kqv = cp.op_offload = false;
        cp.cb_eval = export_route;
        cp.cb_eval_user_data = &routes;
        struct llama_context *ctx = llama_init_from_model(model, cp);
        if (!ctx || llama_n_threads(ctx) != 1 || llama_n_threads_batch(ctx) != 1)
            fail("pinned reference context");
        fprintf(stderr, "REFERENCE_CONTEXT n_ctx=%u n_batch=%u n_ubatch=%u threads=1\n",
                llama_n_ctx(ctx), llama_n_batch(ctx), llama_n_ubatch(ctx));
        struct llama_batch batch = llama_batch_init(PROMPT, 0, 1);
        phase("prefill");
        for (int end = PROMPT; end < FULL; end++) {
            int rows = end == PROMPT ? PROMPT : 1;
            bool capture = end == 8 || end == 9 || end == 37;
            routes.end = end;
            routes.rows = capture ? rows : 0;
            batch.n_tokens = rows;
            for (int row = 0; row < rows; row++) {
                int pos = end - rows + row;
                batch.token[row] = ids[pos];
                batch.pos[row] = pos;
                batch.n_seq_id[row] = 1;
                batch.seq_id[row][0] = 0;
                batch.logits[row] = row == rows - 1;
            }
            if (llama_decode(ctx, batch)) fail("teacher-forced decode");
            if (llama_memory_seq_pos_max(llama_get_memory(ctx), 0) != end - 1)
                fail("logical sequence position");
            if (capture) {
                const float *logits = llama_get_logits_ith(ctx, rows - 1);
                if (!logits) fail("missing predictor");
                for (int i = 0; i < VOCAB; i++)
                    if (!isfinite(logits[i])) fail("non-finite predictor");
                char name[32];
                snprintf(name, sizeof name, "end%d.f32", end);
                FILE *file = output(argv[5], name);
                if (fwrite(logits, sizeof *logits, VOCAB, file) != VOCAB || fclose(file))
                    fail("predictor write");
                fprintf(stderr, "REFERENCE_CAPTURE end=%d pos=%d values=%d\n", end, end - 1, VOCAB);
            }
            if (end == PROMPT) phase("decode");
        }
        if (fclose(routes.file)) fail("route close");
        llama_batch_free(batch);
        llama_free(ctx);
    }
    loaded_images();
    llama_model_free(model);
    llama_backend_free();
    phase("teardown");
    fprintf(stderr, "REFERENCE_DONE mode=%s\n", argv[1]);
    return 0;
}
