/* Per-request permissions for the verified Inkling checkpoint. Never infer the
 * phase from the forward width: the last prompt row may run single-row ops. */
#ifndef INKLING2_REQUEST_POLICY_H
#define INKLING2_REQUEST_POLICY_H
#include "inkling2_cuda_device.h"
#include "inkling2_request_bits.h"
typedef struct { unsigned char row, prefill, decode; } Ink2RequestPolicy;
static inline Ink2RequestPolicy ink2_request_policy(int verified_card, int reused, int fresh, int cold) {
    static const struct { int tokens, cold; unsigned char p,d; } rules[] = {
        {64,1,28,47},{512,0,46,47},{64,0,28,63},{512,1,45,63},
        {2048,-1,30,46},{4096,-1,60,62},{8192,-1,28,63},{16384,-1,12,46},{32768,-1,13,47},
        {876,-1,29,62},{2341,-1,15,62},{4938,-1,62,46},{6673,-1,13,46},
        {8268,-1,12,46},{9303,-1,29,62},{9780,-1,13,47},{10371,-1,12,63}
    };
    if (verified_card==INK2_GPU_PRO6000_SERVER && !reused)
        for (unsigned i=0;i<sizeof rules/sizeof rules[0];++i)
            if (rules[i].tokens==fresh && (rules[i].cold<0 || rules[i].cold==!!cold)) {
                Ink2RequestPolicy r={(unsigned char)(i+1),rules[i].p,rules[i].d}; return r;
            }
    Ink2RequestPolicy outside={0, INK2_ALL, INK2_ALL}; return outside;
}
#endif
