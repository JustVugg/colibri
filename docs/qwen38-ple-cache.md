# PLE row cache

`Q38_PLE_CACHE_MB` sets an optional MiB ceiling for decoded PLE rows and their
64-bit tags. The default is zero. A loaded model owns its cache, so requests
share rows without sharing recurrent state. Unloading the model releases the
cache. Direct-mapped slots replace collisions; a lookup copies under a mutex,
and misses read outside the mutex. Concurrent misses may read the same row
twice. The cache preserves the existing deduplication and contiguous reads.

The expert caches track expert pins and large blocks; their indices scale with
the expert universe. PLE needs a bounded index over a much larger row universe,
so this cache uses one tag per resident row and the existing PLE read API.

The allocation includes row payloads and tags, stops at the table size, and
falls back to uncached reads if allocation fails. `2048` is a 2 GiB setting to
measure with a real model, not a default. FP32 cached rows may cost more memory
than the source's quantized rows. With a Segment memory limit, the expert cache takes its reserved slots and
scales first. The PLE cache can use the remaining bytes.

With `COLI_TIMERS=1`, the PLE I/O line includes cache hits, queries, allocation
size, and payload bytes read through the table reader. Queries count rows after
prefill deduplication. Payload bytes are not physical SSD traffic.

## Generated-fixture experiment

```sh
python c/tools/make_qwen38_tiny.py --out /tmp/qwen38-tiny
make -C c tests/qwen38_ple_cache_bench
python c/tools/bench_qwen38_ple_cache.py --fixture /tmp/qwen38-tiny \
  --hardware-json /tmp/hardware.json --out /tmp/ple-ab
python c/experiment_manifest.py /tmp/ple-ab/manifest.json
```

`hardware.json` supplies `cpu`, `ram`, `storage`, and `os` strings. The runner
alternates arms, uses two CPU threads, warms each process once, and checks a
hash of every greedy token and logit's bits across repeated reset requests.
It records at least three decode samples per arm and hashes the raw evidence.
The tiny table fits in a few KiB; this experiment measures the reader path,
not the throughput or SSD traffic of a released checkpoint.
