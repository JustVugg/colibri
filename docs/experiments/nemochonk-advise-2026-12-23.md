# NemoChonk: a step's missing experts asked of the OS

One variable: `NC_ADVISE`. The shards are mapped, so an expert that neither the card nor the page cache holds used to be read a fault at a time by the thread that copied or multiplied it. With `NC_ADVISE=1` the engine calls `madvise(MADV_WILLNEED)` on a step's missing experts as soon as the router has picked them, then goes on as before.

The machine has too little RAM for the model's 48 GB of experts: a Ryzen 5 7600, 27 GB of RAM for WSL2, an RTX 4070 12 GB (2081 of the 14336 experts on the card) and one NVMe drive. Each run is a new process with the page cache dropped, a 1577-token prompt, then 95 greedy steps. The two arms are the same binary, alternated.

| drive's `read_ahead_kb` | | off | on | change |
|---|---|---|---|---|
| 128 (Linux's default), 6 runs an arm | decode, tok/s | 6.18 | 9.57 | +55% |
| | prompt, s | 37.6 | 25.0 | -33% |
| 8192 (what WSL2 sets), 3 runs an arm | decode, tok/s | 3.85 | 9.97 | +159% |
| | prompt, s | 23.0 | 19.6 | -14% |

These are medians. At 128 KB the slowest decode with the advice (8.22) is above the fastest without (6.50), but the runs with it spread more, 8.22 to 10.87, and I have not found why. The reply is the same text in all 18 runs, and the engine counts the same hits and misses in each. At 8192 KB a fault reads far more than the expert: 96 GB over a run, against 66 with the advice.

The size of a request matters. Linux cuts a `MADV_WILLNEED` to the larger of the device's read-ahead and its largest request, without an error, so a first version that asked for an expert (3.3 MB) in one call changed nothing at 128 KB: 5.77, 5.79 and 6.87 tok/s against 5.77, 5.80 and 5.99. The engine asks in pieces of 128 KB.

What it costs when there is nothing to read: 43 µs for an expert the page cache already holds, on one thread. A step's missing ones are shared between the threads. A machine whose RAM holds every expert only pays that; I have none to measure it on.

It is one machine and one model, on WSL2. The CPU path makes the same calls and I have not measured it. The raw lines are in `nemochonk-advise-2026-12-23-raw.txt`, the manifest is `nemochonk-advise-2026-12-23.json`.
