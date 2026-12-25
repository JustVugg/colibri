#pragma once
#include <stddef.h>

/* dev owns the consumer queues. owner is the ordinal backing a device
 * allocation, or -1 for host USM. Both queues drain on dev before release. */
struct CcBuf { int kind, dev, owner; size_t bytes; float *d; void *h; };
