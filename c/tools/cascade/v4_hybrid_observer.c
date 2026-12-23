/* Private separate TU: only extern references, never counter definitions. */
#include "hybrid_oracle.h"

void *observer_address(int ref, int index) {
    void *candidate[] = {&g_v4_hyb_fill_bw, &g_v4_hyb_host_bw, &g_v4_hyb_gpu_n,
                         &g_v4_hyb_cpu_n, &g_v4_hyb_upload_n, &g_v4_hyb_skip_n};
    void *reference[] = {&reference_g_v4_hyb_fill_bw, &reference_g_v4_hyb_host_bw,
                         &reference_g_v4_hyb_gpu_n, &reference_g_v4_hyb_cpu_n,
                         &reference_g_v4_hyb_upload_n, &reference_g_v4_hyb_skip_n};
    return ref ? reference[index] : candidate[index];
}
void observer_store(int ref, int index, unsigned long long u, double d) {
    if (index < 2) *(double *)observer_address(ref, index) = d;
    else *(unsigned long long *)observer_address(ref, index) = u;
}
double observer_double(int ref, int index) {
    return *(double *)observer_address(ref, index);
}
unsigned long long observer_unsigned(int ref, int index) {
    return *(unsigned long long *)observer_address(ref, index);
}
void observer_increment(int ref, int index) {
    ++*(unsigned long long *)observer_address(ref, index);
}
