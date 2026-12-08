/* coli_cuda_vision_linear and coli_cuda_vision_blocks (a Qwen vision tower's matrices and whole blocks
 * on the card, qwen38_vision.h) against the same arithmetic in double precision: y = x w^T for row
 * counts below, at and past a tile; and x through two blocks (LayerNorm, qkv, the 2D RoPE's rotation,
 * attention over every row, proj, LayerNorm, fc1, GELU-tanh, fc2, both residuals) for a row count
 * below a query block, one past it and one past the MLP's slice of rows, so the slices and the
 * second block's weights (uploaded while the first computes) are both in the run. A head width the
 * attention does not take is refused and x left as it was. */
#include "../backend_cuda.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static unsigned rng_state = 20261206u;
static float rnd() { rng_state = rng_state * 1664525u + 1013904223u; return ((rng_state >> 8) / 16777216.0f) * 2.f - 1.f; }
static std::vector<float> rnd_vec(size_t n, float scale) { std::vector<float> v(n); for (auto &x : v) x = rnd() * scale; return v; }

/* the largest |got - ref| over the largest |ref| */
static double rel_err(const float *got, const std::vector<double> &ref) {
    double worst = 0, mag = 0;
    for (size_t i = 0; i < ref.size(); i++) { worst = fmax(worst, fabs(got[i] - ref[i])); mag = fmax(mag, fabs(ref[i])); }
    return worst / (mag > 0 ? mag : 1);
}

static int check_linear(int S, int I, int O) {
    auto x = rnd_vec((size_t)S * I, 1.f), w = rnd_vec((size_t)O * I, 0.1f);
    std::vector<float> y((size_t)S * O, -7.f);
    if (!coli_cuda_vision_linear(0, y.data(), x.data(), w.data(), S, I, O)) { printf("FAIL linear %d x %d x %d: refused\n", S, I, O); return 1; }
    std::vector<double> ref((size_t)S * O);
    for (int s = 0; s < S; s++)
        for (int o = 0; o < O; o++) {
            double a = 0;
            for (int i = 0; i < I; i++) a += (double)x[(size_t)s * I + i] * w[(size_t)o * I + i];
            ref[(size_t)s * O + o] = a;
        }
    const double e = rel_err(y.data(), ref);
    printf("%s linear S=%4d I=%4d O=%4d: worst error %.2e of the largest output\n", e < 1e-5 ? "ok  " : "FAIL", S, I, O, e);
    return e < 1e-5 ? 0 : 1;
}

struct Block { std::vector<float> n1w, n1b, n2w, n2b, qkvw, qkvb, projw, projb, fc1w, fc1b, fc2w, fc2b; };

static void ref_ln(std::vector<double> &y, const std::vector<double> &x, const std::vector<float> &w, const std::vector<float> &b, int n, int H, double eps) {
    for (int r = 0; r < n; r++) {
        double mean = 0, var = 0;
        for (int i = 0; i < H; i++) mean += x[(size_t)r * H + i];
        mean /= H;
        for (int i = 0; i < H; i++) { const double d = x[(size_t)r * H + i] - mean; var += d * d; }
        var /= H;
        const double inv = 1.0 / sqrt(var + eps);
        for (int i = 0; i < H; i++) y[(size_t)r * H + i] = (x[(size_t)r * H + i] - mean) * inv * w[i] + b[i];
    }
}
static void ref_lin(std::vector<double> &y, const std::vector<double> &x, const std::vector<float> &w, const std::vector<float> &b, int n, int I, int O) {
    for (int r = 0; r < n; r++)
        for (int o = 0; o < O; o++) {
            double a = b[o];
            for (int i = 0; i < I; i++) a += x[(size_t)r * I + i] * w[(size_t)o * I + i];
            y[(size_t)r * O + o] = a;
        }
}

static int check_blocks(int n, int heads, int D, int inter) {
    const int H = heads * D, half = D / 2;
    const double eps = 1e-6;
    std::vector<Block> blk(2);
    for (auto &b : blk) {
        b.n1w = rnd_vec(H, 0.2f); for (auto &v : b.n1w) v += 1.f;
        b.n1b = rnd_vec(H, 0.1f);
        b.n2w = rnd_vec(H, 0.2f); for (auto &v : b.n2w) v += 1.f;
        b.n2b = rnd_vec(H, 0.1f);
        b.qkvw = rnd_vec((size_t)3 * H * H, 1.f / sqrtf((float)H)); b.qkvb = rnd_vec((size_t)3 * H, 0.1f);
        b.projw = rnd_vec((size_t)H * H, 1.f / sqrtf((float)H)); b.projb = rnd_vec(H, 0.1f);
        b.fc1w = rnd_vec((size_t)inter * H, 1.f / sqrtf((float)H)); b.fc1b = rnd_vec(inter, 0.1f);
        b.fc2w = rnd_vec((size_t)H * inter, 1.f / sqrtf((float)inter)); b.fc2b = rnd_vec(H, 0.1f);
    }
    /* the 2D RoPE's tables as q38_vision_forward makes them: rows of a grid 32 wide */
    std::vector<float> ct((size_t)n * D), st((size_t)n * D);
    for (int i = 0; i < n; i++) {
        const int row = i / 32, col = i % 32, freqs = half / 2;
        for (int f = 0; f < freqs; f++) {
            const float inv = 1.f / powf(10000.f, (float)(2 * f) / (float)half);
            ct[(size_t)i * D + f] = cosf(row * inv); st[(size_t)i * D + f] = sinf(row * inv);
            ct[(size_t)i * D + freqs + f] = cosf(col * inv); st[(size_t)i * D + freqs + f] = sinf(col * inv);
        }
        for (int k = 0; k < half; k++) { ct[(size_t)i * D + half + k] = ct[(size_t)i * D + k]; st[(size_t)i * D + half + k] = st[(size_t)i * D + k]; }
    }
    auto x0 = rnd_vec((size_t)n * H, 1.f);
    std::vector<double> x(x0.begin(), x0.end()), t((size_t)n * H), qkv((size_t)n * 3 * H), att((size_t)n * H), mlp((size_t)n * inter), tmp((size_t)n * H), s(n);
    for (const auto &b : blk) {
        ref_ln(t, x, b.n1w, b.n1b, n, H, eps);
        ref_lin(qkv, t, b.qkvw, b.qkvb, n, H, 3 * H);
        for (int i = 0; i < n; i++)
            for (int part = 0; part < 2; part++)
                for (int h = 0; h < heads; h++) {
                    double *p = &qkv[((size_t)i * 3 + part) * H + (size_t)h * D];
                    for (int d = 0; d < half; d++) {
                        const double a = p[d], c = p[d + half];
                        p[d] = a * ct[(size_t)i * D + d] - c * st[(size_t)i * D + d];
                        p[d + half] = c * ct[(size_t)i * D + d + half] + a * st[(size_t)i * D + d + half];
                    }
                }
        const double scale = 1.0 / sqrt((double)D);
        for (int h = 0; h < heads; h++)
            for (int i = 0; i < n; i++) {
                double best = -1e300, sum = 0;
                for (int j = 0; j < n; j++) {
                    double a = 0;
                    for (int d = 0; d < D; d++) a += qkv[(size_t)i * 3 * H + (size_t)h * D + d] * qkv[(size_t)j * 3 * H + H + (size_t)h * D + d];
                    s[j] = a * scale; if (s[j] > best) best = s[j];
                }
                for (int j = 0; j < n; j++) { s[j] = exp(s[j] - best); sum += s[j]; }
                for (int d = 0; d < D; d++) {
                    double a = 0;
                    for (int j = 0; j < n; j++) a += s[j] / sum * qkv[(size_t)j * 3 * H + 2 * H + (size_t)h * D + d];
                    att[(size_t)i * H + (size_t)h * D + d] = a;
                }
            }
        ref_lin(tmp, att, b.projw, b.projb, n, H, H);
        for (size_t i = 0; i < x.size(); i++) x[i] += tmp[i];
        ref_ln(t, x, b.n2w, b.n2b, n, H, eps);
        ref_lin(mlp, t, b.fc1w, b.fc1b, n, H, inter);
        for (auto &v : mlp) v = 0.5 * v * (1.0 + tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
        ref_lin(tmp, mlp, b.fc2w, b.fc2b, n, inter, H);
        for (size_t i = 0; i < x.size(); i++) x[i] += tmp[i];
    }
    std::vector<ColiCudaVisBlock> cb(2);
    for (int l = 0; l < 2; l++) {
        const Block &b = blk[l];
        cb[l] = ColiCudaVisBlock{b.n1w.data(), b.n1b.data(), b.n2w.data(), b.n2b.data(), b.qkvw.data(), b.qkvb.data(),
                                 b.projw.data(), b.projb.data(), b.fc1w.data(), b.fc1b.data(), b.fc2w.data(), b.fc2b.data()};
    }
    std::vector<float> got = x0;
    if (!coli_cuda_vision_blocks(0, got.data(), n, heads, D, inter, (float)eps, ct.data(), st.data(), cb.data(), 2)) {
        printf("FAIL blocks n=%d D=%d: refused\n", n, D); return 1;
    }
    const double e = rel_err(got.data(), x);
    printf("%s blocks n=%4d heads=%d D=%3d inter=%d: worst error %.2e of the largest output\n", e < 1e-4 ? "ok  " : "FAIL", n, heads, D, inter, e);
    return e < 1e-4 ? 0 : 1;
}

int main() {
    int dev = 0;
    if (!coli_cuda_init(&dev, 1)) return 77;
    int fails = 0;
    fails += check_linear(1, 64, 33);
    fails += check_linear(37, 1152, 300);
    fails += check_linear(300, 512, 1152);
    fails += check_linear(1000, 1536, 1152);   /* the tower's patch embedding, more tiles of rows */
    fails += check_blocks(37, 4, 72, 512);
    fails += check_blocks(300, 4, 72, 512);   /* past a block of queries (128), keys over many tiles */
    fails += check_blocks(9000, 1, 64, 96);    /* past the MLP's slice of 8192 rows */
    float x[2 * 48], c[2 * 48] = {0}, s[2 * 48] = {0};
    for (int i = 0; i < 2 * 48; i++) x[i] = 5.f;
    ColiCudaVisBlock none{};
    if (coli_cuda_vision_blocks(0, x, 2, 1, 48, 8, 1e-6f, c, s, &none, 1) || x[0] != 5.f) { printf("FAIL: D=48 taken, or x written\n"); fails++; }
    else printf("ok   D=48 refused, x untouched\n");
    printf(fails ? "vision blocks: %d FAILED\n" : "vision blocks: all passed\n", fails);
    return fails ? 1 : 0;
}
