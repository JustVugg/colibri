# NemoChonk: the experts from two drives

One variable: `COLI_MODEL_MIRROR`, a whole copy of the model on a second drive. Each expert is read from one of the two, always the same, 42% from the first and 58% from the second (the startup probe: 1.7 and 2.4 GB/s).

A Ryzen 5 7600, an RTX 4070 12 GB, NemoChonk-Nano's own container (54 GB) on a Crucial P5, the copy on a Samsung 980, WSL2. A server a run, the page cache dropped before it, five questions one after the other, greedy. Medians over the runs' answers:

| RAM for the engine and its page cache | | one drive | two drives |
|---|---|---|---|
| 10 GB (2 runs an arm) | prompt | 2.55 s | 1.55 s |
| | decode | 9.3 tok/s | 10.8 tok/s |
| 25 GB (4 runs and 2) | prompt | 1.05 s | 0.9 s |
| | decode | 22.8 tok/s | 23.3 tok/s |

**With 25 GB it changes next to nothing.** The processor is the limit there: 85 to 92% busy on the missing experts, the first drive 50 to 60% busy alone and 15 to 30% with the copy.

The 10 GB are a limit set on the process (`MemoryMax=10G`), not a smaller machine. The day's first run, with the drive cold, is in the raw file and not in the table. The build was `dev` with this change, #3697, #3698 and the system prompts on disk, which was off.

The raw lines are in `nemochonk-mirror-2027-01-01-raw.txt`, the manifest is `nemochonk-mirror-2027-01-01.json`.
