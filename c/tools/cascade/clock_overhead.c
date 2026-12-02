/* CPU-only calibration of the identical diagnostic clock helper. */
#include <stdio.h>
#include <windows.h>
static double clock_s(void) {
    LARGE_INTEGER q, f;
    QueryPerformanceCounter(&q); QueryPerformanceFrequency(&f);
    return (double)q.QuadPart / (double)f.QuadPart;
}
int main(void) {
    volatile double sink = 0.;
    double before = clock_s();
    for (int i = 0; i < 100000; ++i) {
        double a = clock_s(), b = clock_s();
        sink += b-a;
    }
    double elapsed = clock_s()-before;
    printf("{\"pairs\":100000,\"elapsed_s\":%.9f,\"upper_mean_pair_s\":%.12f,\"sink\":%.9f}\n",
           elapsed,elapsed/100000.,sink);
    return 0;
}
