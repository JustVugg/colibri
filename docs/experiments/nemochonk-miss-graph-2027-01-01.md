# NemoChonk: graphs for a step that waits for the host

`dev` (9b0d5df3) against this change, default settings, experts on the card, in RAM and on one drive.

A Ryzen 5 7600, an RTX 4070 12 GB, NemoChonk-Nano's own container (54 GB) on a Crucial P5, WSL2, 25 GB for the engine and its page cache. A server a run, the page cache dropped before it, five questions, greedy, 4 runs an arm in crossed order:

| decode, tok/s | `dev` | graphs |
|---|---|---|
| median of the 20 answers | 20.1 | 23.4 |
| each run's median (answers 2 to 5) | 19.9, 20.5, 21.2, 22.6 | 23.0, 23.8, 23.9, 24.6 |

The runs vary by about 10% among themselves. The change also moves an expert block's last product in front of the next block's launches; the two were not measured apart.

The output does not change: in a run made deterministic (`NC_PROMOTE=0 NC_GPU_SHARE=1 NC_PF_CPU_ROWS=0`), the same tokens and the same printed logits as `dev`.

The raw lines are in `nemochonk-miss-graph-2027-01-01-raw.txt`, the manifest is `nemochonk-miss-graph-2027-01-01.json`.
