/* coli_env_sycl_aliases(): on a SYCL build every COLI_CUDA<suffix> switch is also read as COLI_SYCL<suffix>
 * (COLI_CUDA=1 as COLI_SYCL=1), every CUDA_<suffix> as SYCL_<suffix>. Compiled with -DCOLI_SYCL (the header
 * alone, no SYCL runtime). */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../compat.h"
#include "../coli_env.h"

#ifndef COLI_SYCL
#error "test_env_sycl_alias.c is built with -DCOLI_SYCL"
#endif

static void clear(void) {
    const char *n[] = {"COLI_SYCL", "COLI_CUDA", "COLI_SYCL_CHAIN", "COLI_CUDA_CHAIN", "COLI_SYCL_CHAIN_SPLIT",
        "COLI_CUDA_CHAIN_SPLIT", "SYCL_EXPERT_GB", "CUDA_EXPERT_GB", "COLI_GPU", "COLI_GPUS", "COLI_ENV_STRICT",
        "COLI_SYCL_NOT_A_ROW", "COLI_SYCL_PROFILE", "COLI_CUDA_PROFILE", "COLI_SYCL_TIMING"};
    for (unsigned i = 0; i < sizeof n / sizeof n[0]; i++) unsetenv(n[i]);
}

int main(void) {
    clear();
    assert(coli_env_find("COLI_CUDA") && coli_env_find("COLI_CUDA_CHAIN") && coli_env_find("CUDA_EXPERT_GB"));
    assert(!coli_env_find("COLI_SYCL") && !coli_env_find("COLI_SYCL_CHAIN") && !coli_env_find("SYCL_EXPERT_GB"));
    assert(coli_env_sycl_row("COLI_SYCL") == coli_env_find("COLI_CUDA"));
    assert(coli_env_sycl_row("COLI_SYCL_CHAIN") == coli_env_find("COLI_CUDA_CHAIN"));
    assert(coli_env_sycl_row("SYCL_EXPERT_GB") == coli_env_find("CUDA_EXPERT_GB"));
    assert(!coli_env_sycl_row("COLI_SYCL_NOT_A_ROW") && !coli_env_sycl_row("COLI_GPU") && !coli_env_sycl_row("COLI_GPUS"));
    assert(!coli_env_sycl_row("COLI_SYCL_XMX"));                 /* a row of its own: no alias */
    assert(coli_env_find("COLI_SYCL_PROFILE") && coli_env_find("COLI_CUDA_PROFILE"));
    assert(!coli_env_sycl_row("COLI_SYCL_PROFILE"));             /* the one suffix with two meanings */

    /* the alias fills the CUDA name when only the SYCL name is set */
    setenv("COLI_SYCL_CHAIN", "0", 1); setenv("COLI_SYCL_CHAIN_SPLIT", "1", 1); setenv("SYCL_EXPERT_GB", "3.5", 1);
    setenv("COLI_SYCL", "1", 1);
    coli_env_sycl_aliases();
    assert(!strcmp(getenv("COLI_CUDA_CHAIN"), "0") && !strcmp(getenv("COLI_CUDA_CHAIN_SPLIT"), "1"));
    assert(!strcmp(getenv("CUDA_EXPERT_GB"), "3.5") && !strcmp(getenv("COLI_CUDA"), "1"));
    assert(!strcmp(getenv("COLI_SYCL_CHAIN"), "0"));             /* the alias stays: a re-exec reads it again */
    coli_env_sycl_aliases();                                     /* idempotent, and silent: one value */
    assert(!strcmp(getenv("COLI_CUDA_CHAIN"), "0"));
    clear();

    /* both set to different values: the COLI_CUDA one wins */
    setenv("COLI_SYCL", "0", 1); setenv("COLI_CUDA", "1", 1);
    coli_env_sycl_aliases();
    assert(!strcmp(getenv("COLI_CUDA"), "1"));
    clear();

    /* COLI_PROFILE: the SYCL name is the backend's own and is no alias */
    setenv("COLI_SYCL_PROFILE", "bmg-sg16", 1);
    coli_env_sycl_aliases();
    assert(!getenv("COLI_CUDA_PROFILE"));
    clear();

    /* the timing: COLI_SYCL_TIMING is a row of its own and is read as COLI_CUDA_PROFILE */
    assert(coli_env_find("COLI_SYCL_TIMING") && coli_env_sycl_row("COLI_SYCL_TIMING") == coli_env_find("COLI_CUDA_PROFILE"));
    setenv("COLI_SYCL_TIMING", "1", 1);
    coli_env_sycl_aliases();
    assert(!strcmp(getenv("COLI_CUDA_PROFILE"), "1"));
    setenv("COLI_SYCL_PROFILE", "bmg-sg16", 1);                  /* the device profile does not leak into it */
    coli_env_sycl_aliases();
    assert(!strcmp(getenv("COLI_CUDA_PROFILE"), "1") && !strcmp(getenv("COLI_SYCL_PROFILE"), "bmg-sg16"));
    clear();
    setenv("COLI_SYCL_TIMING", "0", 1); setenv("COLI_CUDA_PROFILE", "1", 1);   /* both set: COLI_CUDA_PROFILE wins */
    coli_env_sycl_aliases();
    assert(!strcmp(getenv("COLI_CUDA_PROFILE"), "1"));
    clear();

    /* COLI_GPU and COLI_GPUS keep their meaning: untouched */
    setenv("COLI_GPU", "1", 1); setenv("COLI_GPUS", "0,1", 1);
    coli_env_sycl_aliases();
    assert(!getenv("COLI_CUDA") && !strcmp(getenv("COLI_GPU"), "1") && !strcmp(getenv("COLI_GPUS"), "0,1"));
    clear();

    /* the registry check knows the alias names: no "unknown variable" for them */
    const int base = coli_env_check(CE_QWEN, "qwen36");
    setenv("COLI_SYCL_CHAIN", "1", 1); setenv("COLI_SYCL", "1", 1); setenv("SYCL_EXPERT_GB", "2", 1);
    assert(coli_env_check(CE_QWEN, "qwen36") == base);
    setenv("COLI_SYCL_NOT_A_ROW", "1", 1);
    assert(coli_env_check(CE_QWEN, "qwen36") == base + 1);
    clear();
    puts("test_env_sycl_alias: ok");
    return 0;
}
