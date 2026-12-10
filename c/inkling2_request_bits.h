#ifndef INKLING2_REQUEST_BITS_H
#define INKLING2_REQUEST_BITS_H
enum { INK2_PDL=1, INK2_HOST=2, INK2_PROMPT=4, INK2_ROUTE=8, INK2_PARK=16, INK2_S1=32, INK2_ALL=63 };
#ifdef __cplusplus
/* Host-side TLS shared between translation units of the CUDA backend. Zero
 * denies nothing to other engines or a caller outside the request scope. */
inline unsigned &ink2_backend_denied() { static thread_local unsigned denied; return denied; }
#endif
#endif
