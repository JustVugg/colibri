/* Host-only. Check Q and K lane pairing and boundaries against an independent
 * rotation count calculation, including both ends of the interpolation ramp. */
#define main qwen36_main_unused
#include "../qwen36.c"
#undef main
int main(void) {
    if (!coli_env_find("Q36_YARN") || !coli_env_find("Q36_MMPROJ") ||
        !coli_env_find("Q36_MAXT")) goto fail;
    if (q36_cli_limit(NULL) != 262144 || q36_cli_limit("0") != 262144 ||
        q36_cli_limit("4") != 1010000 || q36_cli_limit("4x") || q36_cli_limit("2")) goto fail;
    int enabled = q36_cli_limit("4");
    if (q36_request_limit(enabled, 8448, 512) != 262144 ||
        q36_request_limit(enabled, 262143, 1) != 262144 ||
        q36_request_limit(enabled, 262143, 2) != 1010000 ||
        q36_request_limit(enabled, 1009999, 1) != 1010000 ||
        q36_request_limit(q36_cli_limit("0"), 262144, 1) != 262144) goto fail;
    setenv("Q36_MAXT", "1010001", 1);
    if (qwen36_max_ctx() != 262144) goto fail;
    g_q36_limit = q36_cli_limit("4");
    if (qwen36_max_ctx() != 1010000) goto fail;
    setenv("Q36_MAXT", "262145", 1);
    if (qwen36_max_ctx() != 262145) goto fail;
    unsetenv("Q36_MAXT");
    if (qwen36_max_ctx() != 8192) goto fail;
    const int pos[] = {0, 1, 4095, 262143, 262144, 262145, 524287, 999999, 1009999};
    const double k = 32. / log(1.e7), base = 262144. / (2 * acos(-1.));
    const double lo = floor(k * log(base/32)), hi = ceil(k * log(base));
    const float amp = (float)(1 + log(4.) / 10);
    for (int mode = 0; mode < 2; ++mode) {
        if (mode) q36_yarn_init();
        for (size_t t = 0; t < sizeof pos / sizeof *pos; ++t) {
            float input[258], *x = input + 1;
            for (int i = -1; i <= 256; ++i) x[i] = i < 32 ? 1.f : i < 64 ? 0.f : 3.f;
            rope_head_partial(x, pos[t], 64, 256, 1.e7f);
            for (int i = 0; i < 32; ++i) {
                float w = powf(1.e7f, -i / 32.f), scale = 1;
                if (mode) {
                    double r = fmax(0, fmin(1, (i-lo)/(hi-lo)));
                    float f = 1.f / (float)pow(1.e7, i / 32.);
                    w = (float)(f * (1-r)) + (float)(f * r / 4);
                    scale = amp;
                }
                float a = w * pos[t];
                if (!isfinite(x[i]) || !isfinite(x[i+32]) ||
                    fabs(x[i] - cos(a)*scale) > 2.e-6 || fabs(x[i+32] - sin(a)*scale) > 2.e-6) {
                    printf("FAIL qwen36_yarn: mode %d position %d lane %d\n", mode, pos[t], i);
                    return 1;
                }
            }
            for (int i = -1; i <= 256; ++i) {
                if ((i < 0 && x[i] != 1) || (i >= 64 && x[i] != 3)) {
                    puts("FAIL qwen36_yarn: guard or tail"); return 1;
                }
            }
        }
    }
    puts("PASS qwen36_yarn");
    return 0;
fail:
    puts("FAIL qwen36_yarn: CLI limits");
    return 1;
}
