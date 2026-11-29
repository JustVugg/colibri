/* Reuse the actual native tokenizer, not an approximate Python tokenizer.
 * No model load, main(), CUDA build flag or inference call. */
#define QWEN36_NO_MAIN
#include "../../qwen36.c"

int main(int argc, char **argv) {
    if (argc != 5) return 2;
    int cap = atoi(argv[3]), generation = atoi(argv[4]);
    if (cap < 1 || generation < 0 || generation > cap) return 2;
    load_tokenizer(argv[1]);
    if (!g_tok) return 3;
    FILE *f = fopen(argv[2], "rb");
    if (!f) return 3;
    if (fseek(f, 0, SEEK_END)) { fclose(f); return 3; }
    long size = ftell(f);
    if (size < 0 || size > 16 * 1024 * 1024 || fseek(f, 0, SEEK_SET)) {
        fclose(f); return 3;
    }
    char *text = malloc((size_t)size + 1);
    if (!text) { fclose(f); return 3; }
    if (fread(text, 1, (size_t)size, f) != (size_t)size) {
        fclose(f); free(text); return 3;
    }
    fclose(f);
    text[size] = 0;
    if (memchr(text, 0, (size_t)size)) { free(text); return 2; }
    int *ids = NULL, count = 0;
    encode_text(text, &ids, &count); /* native q36_serve_start adds no BOS */
    int fits = count <= cap && generation <= cap - count;
    printf("{\"native_prompt_tokens\":%d,\"generation_budget\":%d,"
           "\"capacity\":%d,\"fits\":%s,\"gpu_jobs\":0}\n",
           count, generation, cap, fits ? "true" : "false");
    free(ids); free(text);
    return fits ? 0 : 4;
}
