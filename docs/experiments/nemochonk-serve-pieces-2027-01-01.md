# NemoChonk: a long prompt in the serve, in longer pieces

`dev` (9b0d5df3), where the serve hands a prompt to the card 8,192 tokens at a time, against pieces of `NC_PSUPER` (16,384 by default).

A Ryzen 5 7600, an RTX 4070 12 GB, NemoChonk-Nano's own container (54 GB) on a Crucial P5, WSL2, 25 GB for the engine and its page cache. A server a run, the page cache dropped before it, five short questions, then the long prompt. Seconds to read it:

| prompt | | 8,192 | `NC_PSUPER` |
|---|---|---|---|
| 11,690 tokens | median | 29.6 | 16.1 |
| | every run | 27.6, 31.6 | 16.0, 16.2 |
| 17,999 tokens | median | 39.5 | 28.9 |
| | every run | 39.0, 39.4, 39.5, 40.9, 42.2 | 28.3, 28.6, 28.9, 29.4, 39.4 |

The pieces go from two to one, and from three to two. Over a whole run with the longer prompt the drive read 127 GB before and 105 GB after (two runs an arm).

The 39.4 s run is a slow one from its fourth short question on (12 to 15 tok/s where the others have 20 to 25); I did not find why, and it stays in the median. One run with `NC_PSUPER=32768`, so a single piece: 18.1 s.

The raw lines are in `nemochonk-serve-pieces-2027-01-01-raw.txt`, the manifest is `nemochonk-serve-pieces-2027-01-01.json`.
