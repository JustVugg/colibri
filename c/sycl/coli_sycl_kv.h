/* Explicit KV backing for the statically linked SYCL chain. */
#ifndef COLI_SYCL_KV_H
#define COLI_SYCL_KV_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* After backend init, the selected device count if all share the peer
 * context and are usable, otherwise 1. No chain initialization required. */
int cc_sycl_kv_devices(void);

/* owner is an index into coli_cuda_device_at(), or -1 for mapped host USM.
 * The current chain is the sole consumer. Use cc_free before shutdown.
 * The caller budgets host RAM and device reserves. Failure returns NULL. */
struct CcBuf *cc_sycl_kv_buf(size_t bytes, int owner);

#ifdef __cplusplus
}
#endif
#endif
