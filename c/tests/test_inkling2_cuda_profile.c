/* inkling2_cuda_profile.h: the pairs of a card and a checkpoint, and a file checked against its row: the
 * right bytes pass, the same size with other bytes does not, a stamp stands for the digest only while the
 * file is the one that was read, and a file or a card outside the table costs no read. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../compat.h"
#include "../st.h"
#include "../inkling2_cuda_profile.h"
#include "../inkling2_request_policy.h"

static int checks, failures;
static void ck(int cond, const char *what) {
    checks++;
    if (!cond) { failures++; fprintf(stderr, "FAIL: %s\n", what); }
}

static void request_rows(void) {
    const int card = INK2_GPU_PRO6000_SERVER;
    Ink2RequestPolicy first = ink2_request_policy(card, 0, 64, 1);
    Ink2RequestPolicy again = ink2_request_policy(card, 0, 64, 0);
    ck(first.row && again.row && first.row != again.row, "cold and warm 64 are distinct rows");
    ck(first.prefill == (INK2_PROMPT | INK2_ROUTE | INK2_PARK) && first.decode == (INK2_ALL & ~INK2_PARK),
       "first 64 has distinct permissions before and after the first token");
    ck(again.prefill == first.prefill && again.decode == INK2_ALL, "warm 64 keeps its own decode policy");
    Ink2RequestPolicy cold = ink2_request_policy(card, 0, 512, 1);
    Ink2RequestPolicy warm = ink2_request_policy(card, 0, 512, 0);
    ck(cold.row && warm.row && cold.row != warm.row && cold.prefill != warm.prefill, "512 cold vs in sequence");
    const Ink2RequestPolicy outside[] = {
        ink2_request_policy(card, 1, 511, 0), ink2_request_policy(card, 1, 512, 0),
        ink2_request_policy(card, 0, 513, 1), ink2_request_policy(Q36_GPU_PRO6000, 0, 512, 1),
        ink2_request_policy(Q36_GPU_L4, 0, 512, 1), ink2_request_policy(Q36_GPU_NONE, 0, 512, 1)
    };
    for (size_t i = 0; i < sizeof outside / sizeof outside[0]; i++)
        ck(!outside[i].row && outside[i].prefill == INK2_ALL && outside[i].decode == INK2_ALL,
           "no overrides for reused prefixes, neighbouring shapes or unqualified devices");
}

static void table(void) {
    ck(ink2_cuda_pair(Q36_GPU_L4, INK2_MINI_UD_Q4_K_XL), "the L4 and the Mini's UD-Q4_K_XL are a pair");
    const char *server = "NVIDIA RTX PRO 6000 Blackwell Server Edition";
    const int pro = q36_cuda_device_profile(12, 0, server, (size_t)96 << 30);
    const int kind = ink2_cuda_card_kind(pro, 12, 0, server);
    ck(pro == Q36_GPU_PRO6000 && kind == INK2_GPU_PRO6000_SERVER && ink2_cuda_single_kernels(kind) &&
       ink2_cuda_pair(kind, INK2_MINI_UD_Q4_K_XL), "the qualified PRO 6000 Server and GGUF");
    ck(!ink2_cuda_pair(pro, INK2_MINI_UD_Q4_K_XL), "an old backend's broad PRO 6000 tag is insufficient");
    ck(!ink2_cuda_single_kernels(ink2_cuda_card_kind(pro, 12, 0, "NVIDIA RTX PRO 6000 Blackwell Workstation Edition")) &&
       !ink2_cuda_single_kernels(ink2_cuda_card_kind(pro, 12, 0, "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition")) &&
       !ink2_cuda_single_kernels(ink2_cuda_card_kind(pro, 12, 1, server)), "neighbouring SKUs and SMs stay off");
    ck(!ink2_cuda_pair(kind, INK2_CHECKPOINT_NONE) && ink2_cuda_single_kernels(Q36_GPU_L4), "keep checkpoint and L4 gates");
    ck(!ink2_cuda_pair(Q36_GPU_A100, INK2_MINI_UD_Q4_K_XL), "an A100 is not");
    ck(!ink2_cuda_pair(Q36_GPU_NONE, INK2_CHECKPOINT_NONE) && !ink2_cuda_pair(Q36_GPU_L4, INK2_CHECKPOINT_NONE),
       "no checkpoint is no pair");
    for (size_t i = 0; i < sizeof ink2_cuda_pairs / sizeof ink2_cuda_pairs[0]; i++) {
        const int k = ink2_cuda_pairs[i].checkpoint;
        ck(ink2_cuda_pairs[i].card != Q36_GPU_NONE && k > INK2_CHECKPOINT_NONE && k < INK2_CHECKPOINTS, "a pair's row");
    }
    for (int k = INK2_CHECKPOINT_NONE + 1; k < INK2_CHECKPOINTS; k++) {
        const Ink2Checkpoint *c = &ink2_checkpoints[k];
        ck(c->file.name && c->file.bytes > 0 && c->file.sha256 && strlen(c->file.sha256) == 64 &&
           strspn(c->file.sha256, "0123456789abcdef") == 64, "a checkpoint's file");
        ck(c->shape.layers > 0 && c->shape.hidden > 0 && c->shape.experts >= c->shape.topk, "a checkpoint's shape");
    }
}

#if defined(__linux__) || defined(__APPLE__)
static void hex_digest(const char *data, size_t n, char out[65]) {
    EvidenceSha256 s;
    unsigned char raw[32];
    evidence_sha256_init(&s);
    evidence_sha256_update(&s, (const unsigned char *)data, n);
    evidence_sha256_final(&s, raw);
    for (int i = 0; i < 32; i++) snprintf(out + 2 * i, 3, "%02x", raw[i]);
}
static int put(const char *path, const char *data) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    const int ok = fputs(data, f) >= 0;
    return fclose(f) == 0 && ok;
}

static void files(void) {
    char dir[] = "/tmp/ink2-profile-XXXXXX", path[512], other[512], cache[512], sha[65];
    if (!mkdtemp(dir)) { ck(0, "a folder for the test"); return; }
    snprintf(path, sizeof path, "%s/weights.gguf", dir);
    snprintf(other, sizeof other, "%s/other.gguf", dir);
    snprintf(cache, sizeof cache, "%s/%s", dir, INK2_CHECKPOINT_CACHE);
    const char *bytes = "the weights of quantization A\n", *wrong = "the weights of quantization B\n";
    ck(strlen(bytes) == strlen(wrong), "the two fixtures have one size");
    hex_digest(bytes, strlen(bytes), sha);
    const Q36CheckpointFile file = {"weights.gguf", (int64_t)strlen(bytes), sha};
    const Q36CheckpointFile longer = {"weights.gguf", (int64_t)strlen(bytes) + 1, sha};
    ck(put(path, bytes) && put(other, wrong), "the fixtures");

    int fd = open(path, O_RDONLY), fo = open(other, O_RDONLY);
    ck(fd >= 0 && fo >= 0, "the fixtures open");
    ck(ink2_checkpoint_verify(fd, path, dir, &file) == 1, "the measured bytes pass");
    ck(ink2_checkpoint_verify(fo, other, dir, &file) == 0, "other bytes of the same size do not");
    ck(ink2_checkpoint_verify(fd, path, dir, &longer) == 0, "another size does not");
    ck(ink2_checkpoint_verify(fd, other, dir, &file) == 0, "a path that names another file does not");
    ck(ink2_checkpoint_verify(fd, path, NULL, &file) == 1, "no folder for the stamp: the digest alone");

    /* a stamp is written only once the file's clock tick has passed, and only on a file system that keeps
     * inode numbers and subsecond times: elsewhere every start reads the file */
    struct stat st;
    char line[Q36_CHECKPOINT_LINE];
    sleep(2);
    ck(ink2_checkpoint_verify(fd, path, dir, &file) == 1, "the measured bytes pass again");
    if (fstat(fd, &st) == 0 && q36_checkpoint_stamp(line, &file, fd, &st)) {
        ck(ink2_checkpoint_cache_has(cache, line), "the stamp names the file that was read");
        ck(ink2_checkpoint_verify(fd, path, dir, &file) == 1, "and stands for its digest");
        ck(put(path, wrong), "the file rewritten in place");
        ck(fstat(fd, &st) == 0 && (!q36_checkpoint_stamp(line, &file, fd, &st) || !ink2_checkpoint_cache_has(cache, line)),
           "the stamp no longer names it");
        ck(ink2_checkpoint_verify(fd, path, dir, &file) == 0, "and its new bytes do not pass");
    } else {
        printf("inkling2 cuda profile: this file system keeps no stamp, the digest ran each time\n");
    }
    close(fd); close(fo);

    /* the table's rows against a file of another size, another shape, another card: no read (fd -1 would fail one) */
    static shards s;
    char *name = path;
    const Ink2Checkpoint *mini = &ink2_checkpoints[INK2_MINI_UD_Q4_K_XL];
    Ink2Shape shape = mini->shape;
    s.nfd = 1; s.fds[0] = -1; s.paths[0] = name; s.sizes[0] = mini->file.bytes - 1;
    ck(ink2_cuda_checkpoint(Q36_GPU_L4, &s, dir, &shape) == INK2_CHECKPOINT_NONE, "another size is not the checkpoint");
    s.sizes[0] = mini->file.bytes; shape.hidden++;
    ck(ink2_cuda_checkpoint(Q36_GPU_L4, &s, dir, &shape) == INK2_CHECKPOINT_NONE, "another shape is not");
    shape = mini->shape;
    ck(ink2_cuda_checkpoint(Q36_GPU_A100, &s, dir, &shape) == INK2_CHECKPOINT_NONE, "a card outside the table has none");
    s.nrep = 1;
    ck(ink2_cuda_checkpoint(Q36_GPU_L4, &s, dir, &shape) == INK2_CHECKPOINT_NONE, "a mirrored model has none");
    s.nrep = 0; s.nfd = 0;
    ck(ink2_cuda_checkpoint(Q36_GPU_L4, &s, dir, &shape) == INK2_CHECKPOINT_NONE, "no open file has none");
    s.nfd = 1;
    ck(ink2_cuda_checkpoint(Q36_GPU_L4, &s, dir, &shape) == INK2_CHECKPOINT_NONE, "the right size and no file to read has none");

    unlink(path); unlink(other); unlink(cache); rmdir(dir);
}
#else
static void files(void) { printf("inkling2 cuda profile: the file checks run on Linux and macOS\n"); }
#endif

int main(void) {
    table();
    request_rows();
    files();
    if (failures) { fprintf(stderr, "inkling2 cuda profile: %d of %d checks failed\n", failures, checks); return 1; }
    printf("inkling2 cuda profile: %d checks passed\n", checks);
    return 0;
}
