# Qwen3.6 adaptive expert placement on SYCL

Set `QT_ADAPTIVE=1` with `COLI_CUDA_EXPERT_ARENA=2` for the native grouped INT4 tier on one card. The RAM cache must retain all experts. Unset `QT_ADAPTIVE` to restore the usual policy. No changes to the model, quantization or router are required.

The warm start fills layers in order of total historical routes, then experts within each layer in order of their individual counts. Ties use ascending IDs. This gives complete layers priority so the chain can process them entirely on the device. Existing device placement and per-device budgets still apply.

When pinned staging is available on one device, the uploader sends up to eight adjacent, ready staging buffers to adjacent device slots with one contiguous transfer. Each slot contains three signed INT4 matrices, three scale blocks and any trailing padding. The loader converts planar data before upload. A lone ready slot can go immediately. If no pinned buffer is available for a loader, the normal slot upload handles that expert.

When the last partial layer has two or more slots, the tier keeps one of them free for a prediction. Every 16 layer-zero route ticks it compares the most requested absent expert with the coldest eligible resident from an incomplete layer. The score combines decaying route history and recent requests. The existing promotion threshold requires the new score to exceed the old score plus one quarter rounded down and four. An outstanding upload, busy issue group or missing source defers prediction.

The uploader can repack the prediction during a forward. Device upload waits for the chain to release its hold. The previous expert stays available until the copy and all three tensor views succeed. A decode group still open at publication, a failed upload or shutdown discards the replacement. Both changed table entries are reported on success. Pinned mode replaces the usual LFRU swaps, chain promotions and prefill replanning. Without a spare it keeps the warm selection.

## Limits and checks

* A fixed arena cannot release individual slots to the device allocator. The spare stays inside its allocation.
* Multiple devices and a refused pinned pool can still use the layer order with a native INT4 arena. Their existing transfer and swap paths remain active. Streaming, other formats and a refused arena retain the usual policy.
* The tier prints its selected mode, successfully copied slots and transfers, and installed versus queued predictions. A successful transfer can be discarded at publication. Counts exclude pageable fallback copies. Batch sizes depend on loader timing.
* `c/tests/test_qwen36_tier_adaptive.c` uses the CPU fake backend. Compile with `-DCOLI_CUDA -DCOLI_SYCL -fopenmp -pthread` and link with `-lm`. It checks slot bytes and scales, accounting, readiness, rejection, decode overlap, cancellation and staging fallback. Speed, quality and hardware error handling require separate device tests.
