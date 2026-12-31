# NemoChonk: a decode step's MXFP4 experts on the CPU together, in int8

One variable: `NC_CPU_Q8`. `nc_cpu_experts` (#3669) computes a block's GGUF experts in one parallel region a projection and left the snapshot's MXFP4 to the float path, one expert at a time. With `NC_CPU_Q8=1` they go the same way, on the int8 kernel Kimi K3 and MiMo already use (`matmul_mxfp4_i8`'s, activations quantized a group of 32, as the card's kernels take them).

A Ryzen 5 7600 (6 cores), 27 GB of RAM for WSL2, an RTX 4070 12 GB, NemoChonk-Nano's own container. A new process a run, the arms alternated, 19 tokens of prompt and 31 greedy steps, about 130 experts a step on the CPU. The page cache is kept and three warm-up runs come first, so nearly every expert is in RAM.

| 8 runs an arm | off | on | change |
|---|---|---|---|
| decode, median tok/s | 27.6 | 38.6 | +40% |
| lowest and highest | 19.1, 28.8 | 22.2, 41.1 | |

Both arms have two slow runs. I have not found why; the machine's RAM is about half of the container, so some experts may have come from the drive again.

The CPU part alone, one block's experts, random codes, best of 9:

| experts | float, one by one | int8, together |
|---|---|---|
| 1 | 0.132 ms | 0.095 ms |
| 3 | 0.552 ms | 0.261 ms |
| 6 | 0.833 ms | 0.471 ms |

**Where it does nothing.** On replies long enough that the experts come from the drive (160 tokens here), one run an arm gave 5.4 and 5.6 tok/s: the drive decides.

**Tried and left out.** An AVX-512 VNNI version of the kernel. For six experts together it gave 0.444 ms against 0.455 for AVX2: the RAM is the limit by then.

**The numbers change in their last bits.** The int8 activations move an expert's output by about 1%, as they do on the card. The reply is the same in the 8 runs with it, and in 3 of the 8 without; the other 5 differ, since which experts the CPU takes varies from run to run. On my fork, which scores forced tokens (and leaves out about 2.5% of the weight of the picks, in every run here), int8 on the CPU gave a mean of 1.455 on 1,274 tokens of French, against 1.458 to 1.463 in five runs in float: no loss that shows.

One machine, one model. The raw lines are in `nemochonk-cpu-q8-2026-12-31-raw.txt`, the manifest is `nemochonk-cpu-q8-2026-12-31.json`.
