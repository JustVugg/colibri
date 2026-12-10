/* inkling2_cuda_profile.h -- where Inkling-2's single-conversation CUDA forward (inkling2_cuchain_single.h) runs:
 * on a card and a checkpoint it was measured on together, and nowhere else. Included by inkling2_cuchain.h.
 * Its kernels were tuned on one card and checked bit for bit against one file's logits, so another card or
 * another quantization keeps the public chain until someone measures it. Qwen3.6's profile is the model
 * (qwen36_cuda_profile.h's cards, qwen36_cuda_checkpoint.h's digest and stamp), with two differences: a
 * gguf_import folder names its GGUF wherever it is, and one file is the whole identity.
 *
 * To open the forward to more: a file in ink2_checkpoints, and a row in ink2_cuda_pairs for each card it was
 * measured on. */
#ifndef INKLING2_CUDA_PROFILE_H
#define INKLING2_CUDA_PROFILE_H

#include "inkling2_cuda_device.h"     /* Qwen card classes plus the exact PRO 6000 Server SKU */
#include "qwen36_cuda_checkpoint.h"   /* a file's digest, its stamp and the same-file checks */

/* ---- the checkpoints and the cards ---------------------------------------------------------------- */

/* the shape config.json gives the model: a folder's config.json is not part of the file's digest */
typedef struct { int layers, hidden, inter, experts, topk, vocab; } Ink2Shape;
typedef struct {
    Q36CheckpointFile file;   /* the model's GGUF as its repository has it; the name is the stamp's only */
    Ink2Shape shape;
} Ink2Checkpoint;

enum { INK2_CHECKPOINT_NONE, INK2_MINI_UD_Q4_K_XL, INK2_CHECKPOINTS };
static const Ink2Checkpoint ink2_checkpoints[INK2_CHECKPOINTS] = {
    /* unsloth/Inkling-2-Mini-GGUF, revision 8078d149286eec7193795413b9e0643da6d11fa1 */
    [INK2_MINI_UD_Q4_K_XL] = {{"Inkling-2-Mini-UD-Q4_K_XL.gguf", INT64_C(17629760736),
                               "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3"},
                              {24, 2304, 1152, 128, 8, 200058}},
};

static const struct { int card, checkpoint; } ink2_cuda_pairs[] = {
    {Q36_GPU_L4, INK2_MINI_UD_Q4_K_XL},
    {INK2_GPU_PRO6000_SERVER, INK2_MINI_UD_Q4_K_XL},
};

static inline int ink2_cuda_pair(int card, int checkpoint) {
    for (size_t i = 0; i < sizeof ink2_cuda_pairs / sizeof ink2_cuda_pairs[0]; i++)
        if (ink2_cuda_pairs[i].card == card && ink2_cuda_pairs[i].checkpoint == checkpoint) return 1;
    return 0;
}

/* ---- the opened file against the table ------------------------------------------------------------ */

/* The stamp of the last file verified, in the model's folder: the digest reads the whole file, the stamp says
 * it is the file that was read. One line, qwen36_cuda_checkpoint.h's, under a header of its own. */
#define INK2_CHECKPOINT_CACHE ".colibri-inkling2-cuda-checkpoint-v1"
#define INK2_CHECKPOINT_CACHE_HEADER "inkling2 checkpoint v1\n"

static int ink2_checkpoint_cache_has(const char *path, const char *line) {
#if defined(__linux__) || defined(__APPLE__)
    char text[sizeof INK2_CHECKPOINT_CACHE_HEADER + Q36_CHECKPOINT_LINE];
    const size_t head = sizeof INK2_CHECKPOINT_CACHE_HEADER - 1;
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC), same = 0;
    struct stat st;
    if (fd < 0) return 0;
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == geteuid() && !(st.st_mode & 022) &&
        q36_checkpoint_cache_fs(fd)) {
        const ssize_t n = read(fd, text, sizeof text - 1);
        if (n > (ssize_t)head) {
            text[n] = 0;
            same = !memcmp(text, INK2_CHECKPOINT_CACHE_HEADER, head) && !strcmp(text + head, line);
        }
    }
    close(fd);
    return same;
#else
    (void)path; (void)line;
    return 0;
#endif
}

static void ink2_checkpoint_cache_write(const char *path, const char *line) {
#if defined(__linux__) || defined(__APPLE__)
    char temp[2100];
    int n = snprintf(temp, sizeof temp, "%s.XXXXXX", path);
    if (n < 0 || (size_t)n >= sizeof temp) return;
    int fd = mkstemp(temp);
    if (fd < 0) return;
    FILE *f = fdopen(fd, "w");
    if (!f) { close(fd); unlink(temp); return; }
    int ok = fputs(INK2_CHECKPOINT_CACHE_HEADER, f) >= 0 && fputs(line, f) >= 0;
    if (fclose(f) != 0) ok = 0;
    if (!ok || rename(temp, path) != 0) unlink(temp);
#else
    (void)path; (void)line;
#endif
}

/* 1 when the file the engine holds open at fd, which path still names, has file's bytes. A stamp from an
 * earlier run stands for the digest while the file's identity and times are the ones it recorded. */
static int ink2_checkpoint_verify(int fd, const char *path, const char *folder, const Q36CheckpointFile *file) {
    struct stat before;
    if (fd < 0 || !path || fstat(fd, &before) != 0 || !S_ISREG(before.st_mode) || before.st_size != file->bytes)
        return 0;
#ifdef _WIN32
    BY_HANDLE_FILE_INFORMATION win_before, opened, named;
    if (!q36_checkpoint_fd_info(fd, &win_before)) return 0;
#else
    struct stat opened, named;
#endif
    char cache[2048], line[Q36_CHECKPOINT_LINE];
    const int cached = folder && q36_checkpoint_path(cache, sizeof cache, folder, INK2_CHECKPOINT_CACHE);
    int stamp = q36_checkpoint_stamp(line, file, fd, &before);
    const int known = stamp && cached && ink2_checkpoint_cache_has(cache, line);
    if (!known) {
        fprintf(stderr, "[CUDA] inkling2: verifying the CUDA profile's checkpoint weights (%.1f GB)\n",
                (double)file->bytes / 1e9);
        if (!q36_checkpoint_digest(fd, file)) return 0;
        if (!stamp) stamp = q36_checkpoint_stamp(line, file, fd, &before);   /* the file's clock tick has passed */
    }
#ifdef _WIN32
    if (!q36_checkpoint_fd_info(fd, &opened) || !q36_checkpoint_same_win_info(&win_before, &opened) ||
        !q36_checkpoint_path_info(path, &named) || !q36_checkpoint_same_win_info(&opened, &named)) return 0;
#else
    if (fstat(fd, &opened) != 0 || !q36_checkpoint_same_file(&before, &opened) ||
        stat(path, &named) != 0 || !q36_checkpoint_same_file(&opened, &named)) return 0;
#endif
    if (!known && stamp && cached) ink2_checkpoint_cache_write(cache, line);
    return 1;
}

/* The checkpoint of the table the engine opened, when card is one it was measured on; INK2_CHECKPOINT_NONE
 * otherwise. The model's GGUF is the first file the index opened (st_init_gguf): a vision tower's file after
 * it is not part of the identity, a replica (st.h's MIRROR) could serve bytes this did not read. The size
 * and the shape are asked first, so that a card or a file outside the table costs no read. */
static int ink2_cuda_checkpoint(int card, const shards *s, const char *folder, const Ink2Shape *shape) {
    if (s->nfd < 1 || s->nrep) return INK2_CHECKPOINT_NONE;
    for (int k = INK2_CHECKPOINT_NONE + 1; k < INK2_CHECKPOINTS; k++) {
        const Ink2Checkpoint *c = &ink2_checkpoints[k];
        if (!ink2_cuda_pair(card, k) || s->sizes[0] != c->file.bytes || memcmp(shape, &c->shape, sizeof *shape))
            continue;
        if (ink2_checkpoint_verify(s->fds[0], s->paths[0], folder, &c->file)) return k;
    }
    return INK2_CHECKPOINT_NONE;
}

#endif
