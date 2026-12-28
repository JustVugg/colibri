# NemoChonk: the prefix store

One variable: `COLI_PREFIX_STORE`. One engine answers five requests in turn: two system prompts of about 4000 tokens, two conversations on the first and two on the second, so the slot changes hands each time.

Ryzen 5 7600, 27 GB of RAM for WSL2, RTX 4070 12 GB, one NVMe drive, Mistral 5 Nano. Medians of three processes an arm, alternated, the page cache dropped before each. Both arms run with `NC_ADVISE=1`, which is another pull request.

| request | prompt tokens | read, off | read, on | first token, off | first token, on |
|---|---|---|---|---|---|
| first prompt | 4205 | 4205 | 4205 | 29.0 s | 24.6 s |
| another question on the same system prompt | 4203 | 4203 | 12 | 21.5 s | 2.5 s |
| another system prompt | 4050 | 4050 | 4050 | 18.8 s | 16.6 s |
| the first conversation goes on | 4262 | 4262 | 71 | 17.4 s | 2.0 s |
| another question on the second system prompt | 4050 | 4050 | 12 | 14.3 s | 0.5 s |

The first and third requests, whose system prompt nobody has read yet, differ by less than the runs do. The five requests take 133 MB of RAM.

**Without `NC_ADVISE` it was not always a win here.** A prompt is now cut where its messages start, and the small piece after the cut takes its own pass over the experts. When those came from the drive a fault at a time (one run an arm, `read_ahead_kb` 8192), three of the five first tokens came later: the first request's in 87 s instead of 25, the second system prompt's in 96 s instead of 29, the first conversation's next turn in 96 s instead of 49. The two others came sooner, 22 s instead of 30 and 16 s instead of 134. A machine whose RAM holds the experts has not been measured.

**The replies.** Within an arm the three runs agree to the last digit of every logit. Between the arms the first logit of a request differs by 0.2 to 0.4 on about 30, because the prompt is cut elsewhere and the sums round differently; two of the five replies are the same text and three part after some tokens, one of them because its prompt holds an earlier reply that had parted. That is the cut, not the store: a conversation taken back from the store gives, over 64 steps, the same logits to the last digit as the same conversation that never left the slot.

`NC_GPU_SHARE` is set because the engine measures the link at start to choose how many experts the CPU computes. One start of the nine I logged for this read 9.9 GB/s instead of 26.9, which moves that share and the last bits with it.

The manifest needs a rate, so its `tok_s` is the second request's prompt tokens over the time to its first token. The raw lines are in `nemochonk-prefix-store-2026-12-23-raw.txt`.
