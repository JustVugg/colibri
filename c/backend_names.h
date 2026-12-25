/* backend_names.h -- the words the engine's messages use for the device it runs on.
 *
 * A message that names the device goes through these, so that the same source says "CUDA" on a CUDA build
 * (its text byte for byte what it always was) and never says it on a SYCL build (-DCOLI_SYCL, the Intel
 * cards: docs/ai-engineering/arc/design/sycl-naming.md). They are string literals, for concatenation:
 *
 *     fprintf(stderr, COLI_GPU_TAG " device %d: %s\n", ...);       "[CUDA] device ..."   "[SYCL] device ..."
 *     fprintf(stderr, "lm_head on " COLI_GPU_DEV " %d\n", dev);    "on CUDA dev 1"       "on card 1"
 *     "the " COLI_GPU_W " chain"                                   "the CUDA chain"      "the device chain"
 *     "(" COLI_GPU_SW "_CHAIN=0: the CPU)"                          "(COLI_CUDA_CHAIN=0"  "(COLI_SYCL_CHAIN=0"
 *
 * The engine-to-backend contract (coli_cuda_*, cuda_chain.h) keeps its names; only what a user reads is here. */
#ifndef COLI_BACKEND_NAMES_H
#define COLI_BACKEND_NAMES_H

#ifdef COLI_SYCL
#define COLI_GPU_TAG     "[SYCL]"          /* the log prefix */
#define COLI_GPU_NAME    "SYCL"            /* the backend, on its own: "keeps SYCL" */
#define COLI_GPU_W       "device"          /* before a noun: "the device chain", "the device tier" */
#define COLI_GPU_DEV     "card"            /* "on card 1" */
#define COLI_GPU_DEVICE  "card"            /* "layers on card 0" */
#define COLI_GPU_DEVS    "cards"
#define COLI_GPU_CARD    "card"            /* "the card" */
#define COLI_GPU_BACKEND "SYCL backend"
#define COLI_GPU_INIT    "the backend's start"
#define COLI_GPU_SW      "COLI_SYCL"       /* the switches: COLI_SYCL=1, COLI_SYCL_CHAIN, ... (coli_env_sycl_aliases) */
#define COLI_GPU_SWN     "SYCL_"           /* the ones without COLI_: SYCL_EXPERT_GB */
#else
#define COLI_GPU_TAG     "[CUDA]"
#define COLI_GPU_NAME    "CUDA"
#define COLI_GPU_W       "CUDA"
#define COLI_GPU_DEV     "CUDA dev"
#define COLI_GPU_DEVICE  "CUDA device"
#define COLI_GPU_DEVS    "CUDA devices"
#define COLI_GPU_CARD    "CUDA card"
#define COLI_GPU_BACKEND "CUDA backend"
#define COLI_GPU_INIT    "coli_cuda_init"
#define COLI_GPU_SW      "COLI_CUDA"
#define COLI_GPU_SWN     "CUDA_"
#endif

#endif /* COLI_BACKEND_NAMES_H */
