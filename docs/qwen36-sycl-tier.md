# qwen36: the expert tier and the chain on Intel cards

The counterpart of [qwen36-cuda-tier.md](qwen36-cuda-tier.md) for the SYCL backend ([sycl.md](sycl.md)).
Qwen3.6-35B-A3B keeps all 10,240 routed experts in RAM, promotes the hot ones into card memory and computes
them there through the shared backend (`coli_cuda_*` entry points, here implemented in `c/sycl`), and runs
the dense trunk and every layer as one chain on the card. The engine, the tier (`c/qwen36_tier.c`) and the
chain driver (`c/qwen36_cuda_chain.h`) are the same files a CUDA build compiles; this page says what the
Intel cards do with them, with the names of a SYCL build (`COLI_SYCL=1`, `COLI_SYCL_<x>` for every
`COLI_CUDA_<x>` switch, `COLI_SYCL_*` for the Intel-only ones; the old names are accepted as aliases).
Everything below was measured on Arc Pro B60 cards (Battlemage, 24 GB) unless it says otherwise; the checkpoint
is the int4 container with groups of 64 (23.0 GB, 41 weight files).

> **Which engines.** The tier also serves Qwen3.8-Flash-Next (`c/qwen38.c`) in its FP8 streaming mode. On Intel
> that was measured on a Data Center GPU Max 1100 in November, not on the B60 ([sycl.md](sycl.md#engines-on-intel-cards)).
> Everything below describes Qwen3.6.

## The kernel profile for the int4 checkpoint

The Qwen3.6 chain selects a device profile for this checkpoint where the model's shape and the files qualify: on an
NVIDIA card a list of named cards ([qwen36-cuda-tier.md](qwen36-cuda-tier.md#cuda-kernel-profiles-for-the-int4-checkpoint)),
on an Intel card the Battlemage profile `Q36_GPU_BATTLEMAGE`, taken where the SYCL profile's architecture is `bmg`
(the Arc B-series and the Arc Pro B60 and B70; only a B60 was measured). The first start hashes the checkpoint's files
and keeps the stamp `.colibri-qwen36-cuda-checkpoint-v1` in the model directory; the engine's copies and originals on the measurement machine carry no stamp, because the runs used a symlink view of the model. The profile applies to one conversation slot, an empty or unset `COLI_DFLASH` and `Q36_MTP` other than
`1`. Its three features (the shared expert in one launch, the 256-wide router on one sub-group, the fused norms), their
switches and their numbers are in [sycl.md](sycl.md#the-device-chain-and-the-battlemage-profile):
**+2.4%, bit-exact**, 718 commands a decode token instead of 777. `COLI_SYCL_QWEN36_PROFILE=0` turns the profile off. The
profile also pre-allocates 1.3 GB of device scratch.

## How it works

- **Home device:** expert `eid` lives on card `eid % n_cards`; no duplicates. On one card every expert is home; on two cards the
  experts are homed by number, even on card 0 and odd on card 1, 5,120 slots each (`QT_HOME=expert`, the default).
- **Placement and heat:** as in the CUDA tier: routing heat decides who earns card memory, a warm start fills each card before the
  first token, promotions follow the conversation (`COLI_SYCL_CHAIN_PROMOTE`, on). On a B60 the experts' native int4 sit in one
  device arena a card (`COLI_SYCL_EXPERT_ARENA`), staged through page-locked buffers, so a restart costs 1.25 s of expert warm start
  where a Max without the arena took 9.5 to 11.5 s (November).
- **Decode promotions** preserve fully resident layers in the native INT4 arena. When all slots belong to complete
  layers, further requests for missing experts use the RAM copies. Memory pressure from a growing KV cache can still
  reduce the expert budget. See [promotion controls and transfer layout](sycl.md#qwen36-decode-promotions).
- **One card holds the model.** All 10,240 experts are 16.9 GB; with the trunk they fit one B60 in a 20.4 GB allowance. Loading on the
  B60 machine: 4.5 s for the resident weights and 11.2 to 11.5 s to put the experts on the card in the first runs, 3 s with the experts
  loaded in parallel on the rebased branch (`20261218-bm-*`, `20261219-arcdev-*`). A second card therefore adds bandwidth, not room.
- **Decode:** per layer the resident experts are routed and computed inside the chain's frame; an expert that is not resident runs on the
  CPU while the card works, and the join waits for it. With every expert resident, no expert runs on the host: "0.0 ms of routed experts on
  the host", 371 frames for 369 forwards on one card (`20261219-chk14-*`).
- **The CPU side:** the CPU team is bound (`OMP_PROC_BIND=close`, which the launcher's plan sets for a Qwen3.6 run with a card): unbound, two-card
  runs were bimodal, 83.91 then 65.63 tok/s ([sycl.md](sycl.md#measured-defaults-per-card-family)).

## Usage

```bash
make -C c qwen36 SYCL=1 SYCL_DEVICES=bmg ARCH=sapphirerapids
COLI_SYCL=1 COLI_GPUS=0 OMP_PROC_BIND=close OMP_NUM_THREADS=18 \
SNAP=/path/to/qwen36-35b-int4 N_NEW=200 ./c/qwen36 256 4 prompt.txt
```

`COLI_GPUS=0,1` runs on two cards; `coli run --gpu 0,1 --auto-tier` (and `coli serve`) plan the same through the launcher. The startup
lines begin with `[SYCL]` and name each card and its profile; the placement lines (`[place]`) say where the trunk went and why.
Reference settings of the measurements: 18 CPU threads, float32 KV, lookup drafts off (`COLI_LOOKUP=0`) so that runs compare, 128 or 1,000
generated tokens after a 23-token prompt, one user.

## Placement on one, two and four cards

The tier moves the routed experts, a small part of a token; the dense trunk (attention, the DeltaNet projections, the shared expert, the output
head) is read on every token, so on Qwen3.6 the placement decides the speed. The trunk's matrices on the B60 machine, int8:

| Component | Size | Per token |
|---|---|---|
| output head (`lmhead`) | 508.6 MB | one launch, 1,166 µs, 436 GB/s |
| DeltaNet input projection (`dnproj`) | 23.3 MB each, 30 layers | 68 µs each, 343 GB/s |
| each layer's output projection (2,048 x 4,096; `dnout` and the attention's o) | 8.4 MB each, 40 launches | 28 µs each, 300 GB/s |
| attention query projection (10 layers) | 16.8 MB each | 47 µs each, 357 GB/s |
| small matrices (shared expert gate and up, attention k and v, router) | 0.5 to 1 MB | the 6 µs floor of a launch |

`COLI_PLACE` is read as on CUDA: unset or `auto` is automatic, `off` places nothing, a hand-written list (`lmhead=0,dnproj=0,dnout=0,attnproj=0,shexp=0`) is
obeyed as written. `COLI_PLATFORM_DEFAULTS=0` removes the two B60 placement choices below.

- **One card:** the whole trunk and all 10,240 experts. One card runs this model at 76.4 to 76.8 tok/s (128 tokens, first token 0.14 s, 128 of 128 against the reference), and 81.5 to
  86.7 tok/s on 1,000 tokens depending on the profile and the branch (table below). The CPU alone reaches 6.1 to 6.5 tok/s at the baseline settings and
  46.9 to 47.9 at its best (30 threads, memory spread, preloaded experts).
- **Two cards:** each device is home to 5,120 experts. The B60 profile places the trunk on the first
  device. With host coordination, a planned KV mirror and the native INT4 arena, the experts can
  spill to RAM while the chain stays on. This also applies to three and four cards. The experimental
  [split](#the-two-card-split) keeps the stricter placement rule. Turning off the device chain or
  selecting layer-based placement disables this policy.
- **Three and four cards:** the first version of the automatic placement spread the trunk over every card (about 450 MB on each). The device chain needs every
  trunk matrix on one card, so it stayed off and a step cost 122 to 127 ms instead of 11.5 to 12.0: four cards 7.56 and 7.86 tok/s (82 of 128 against the reference),
  three cards 17.6 (the first-day guest). Putting the trunk on card 0 by hand (`COLI_PLACE="lmhead=0,dnproj=0,dnout=0,attnproj=0,shexp=0"`) gave 74.51 and 76.02
  tok/s, 128 of 128, score 2.269390. In those measurements the entire trunk and each card's share of experts fit, every expert keeping its card
  (`expert number % cards`; `c/qwen36_tier.c`, test `test_qwen36_b60_place.c`, which passes for 2, 3 and 4 cards): four cards **73.68, 73.39, 73.25 tok/s**
  (first token 0.20 to 0.21 s, 128 of 128, score 2.266064), three cards 75.49, two cards 76.12, one card 74.89 (`20261219-place4-*`). Four cards are not faster than one for one user.
- **The allowance:** the card's budget for experts is its free memory less the trunk, the chain's scratch and the KV mirrors. The gateway's default context
  (262,144 tokens, 10.7 GB of conversation state) left room for 9,006 of the 10,240 experts (allowance 16.6 GB instead of 21.6) and 298 were promoted during a 400-token reply. On a card the
  launcher now caps the context at the smaller of the host's memory and the smallest card's free memory: 65,536 tokens on a B60, 2.7 GB of float32 state
  (the card's float16 mirrors 1.25 GiB instead of 5.0), allowance **20.4 GB**, a budget of 18.59 GB for experts, **all 10,240 resident**, 0.0 ms of host experts
  (`20261219-chk14-*`). `--ctx` and `Q36_MAXT` still win.
- **The resident set under a long context:** with experts spilling to the host (the gateway's 262,144-token context, 504 promoted during the run) the tokens stayed equal to the
  reference at 30 and 60 threads, lookup off and on (`20261219-chk6-b-*`); an expert that moved from the host to the card computes other bits, so a second request after a
  promotion can differ from the first, which is why `coli tune` holds promotion still on a card.

### Host-tested memory planning for native INT4

With automatic expert sizing, one conversation slot and planned KV, the chain device
budgets two prompt workspaces and another 640 MiB before it allocates the fixed expert
arena. This covers a replacement that can overlap the old workspace and allows for setup
costs. The tier also reserves the KV mirror and its usual 1 GiB. By default a chunk has
4,096 rows. Static YaRN with a KV mirror above 18 GiB starts at 1,024 rows to leave room
on a 24 GiB B60. A smaller `COLI_SYCL_CHAIN_ROWS` leaves more room for experts.
A positive `SYCL_EXPERT_GB` overrides automatic sizing. The fixed arena cannot shrink during a request. With a full RAM cache
the CPU can still access experts outside the arena. The reservation is an estimate.
The host test `tests/test_qwen36_sycl_budget` checks allocation sizes on simulated
devices. Before warmup and growth the chain checks the reported free bytes,
including space for logits, pending KV, a 256 MiB driver margin, a 256 MiB
scratch allowance and the 256 MiB queue limit when oneDNN is requested.
It can lower even an explicit row count or decline the chain for that step.
The per-matrix path can still use the GPU. The allowances are estimates and
the allocations may race other software. Long-context hardware validation remains open.

## The dense chain on the card (`COLI_SYCL_CHAIN`, on by default)

Every layer of a decode step is one frame on the chain's queue: the norms, the DeltaNet projections, the convolution and the recurrence, the attention, the
router, the experts in the frame, the shared expert and the residual adds. One decode token is about 718 commands with the Battlemage profile (777 without); the
launches per token on the card were about 850 in the profiled run before the profile. Properties that matter:

- **One frame a token on one card, and on two with the split**: 1.003 frames a forward (1,003 frames for 1,000 forwards), against 81 for the old two-card path.
- **The multi-row rule:** a verify of several rows (lookup drafts, MTP) gives the bits of one-row steps. The chain test checks every op at 2, 3, 4 and 8 rows. A DeltaNet verify of three rows or more takes a table
  of device addresses for the copy of the ring and the state after each row (`snap_n`); the first SYCL port ignored it and a rejected draft's rollback swapped in stale state (6 of 128
  tokens right at depth 3), fixed and proved at depths 3 and 7 (128 of 128).
- **Hybrid flags are host tasks:** the chain's `cc_signal` and `cc_wait_host` are host tasks on the queue, never a kernel touching host memory with an atomic (an access violation that bans the
  context on these cards) nor a spin under the driver's hang check; a wait's host side naps 20 µs between polls. Between two cards the device-side flags of the split replace them.
- **Frame profile:** `COLI_SYCL_FRAME_PROF=1` times every command from its event once the frame has been waited for and prints the modal frame's table at shutdown; `2` also prints one
  frame command by command.

## The two-card split

Stages 0, 1 and 2a of the design (`design/two-cards.md` in the measurement log), in `c/sycl/chain_sycl.cpp`, `c/qwen36_cuda_chain.h` and `c/qwen36_tier.c`. The default route coordinates both cards through the host. With the experimental `COLI_SYCL_CHAIN_SPLIT=1` the engine sets the shared Level Zero context
(`COLI_SYCL_PEER_CONTEXT=1`) itself when the variable is unset; `COLI_SYCL_CHAIN_SPLIT=0` turns the split off.

| Stage | What is split | Cards 0 and 1, 1,000 tokens | One card |
|---|---|---|---|
| before | nothing: every layer's experts joined through the host | 68.49, 68.60, 68.58 tok/s, 81 frames a forward | 81.98, 81.56, 81.62 |
| 1 | a decode step's routed experts, the join on the device | 84.20, 84.20, 84.14 tok/s, 1.003 frames, device wait 4.1 ms a token | 81.53, 81.61, 81.76 |
| 2a | the prompt chunk's experts, and `lm_head` by vocabulary | **90.75, 90.44, 90.56** tok/s, device wait 3.4 to 3.5 ms | 81.52, 81.66, 82.32 |

(`20261219-chk21-*` and `-chk22`, alternating rounds on the PCIe 5.0 pair; the 1,000-token text is the same in all twelve runs of each proof (one md5 across the stages); greedy 128 of 128; score 2.266699 on one card and on two; chain test 382
checks at stage 1 and 395 at stage 2a, 365 on one card.) The first token on two cards is 0.21 to 0.24 s (stage 1: 0.42 to 0.44 s, because the chunk's experts were read over the bus). A 928-token prompt with 32 new tokens: two cards 30.1 and 29.1 tok/s, first token
0.72 to 0.76 s; one card 29.2 and 28.3, 0.69 to 0.73 s; stage 1 on two cards 15.7 and 15.7 at 1.66 s. On the PCIe 4.0 pair (cards 2 and 3) stage 2a gave 90.15, 90.00, 90.63 tok/s and stage 1 81.7 to 86.5 against 80.8 to 81.4 on one card (`20261219-two-*`, `20261219-two2-logs`).

The mechanism, in the chain table's five new ops: `peer_put` (one work-group's stores, a release fence at system scope and a flag; over 32,768 words, up to 64 work-groups, each fencing its stores, the last raising the flag), `peer_wait` (one
work-item spinning with acquire, bounded at about half a second; on a timeout the failure is counted in a host-visible word and the frame goes on), `moe_put`, `moe_join` and `peer_ok`. Per decode layer card 0 routes and stores the normalised
rows and routes into card 1; card 1 computes its experts and stores their unweighted down rows into card 0's `hid` slots; card 0 runs its own, waits and sums every slot in rank order. For a prompt chunk card 1's
grouped GEMMs store their rows in slot order into card 0's `dm_rem` and `moe_join` sums in rank order. `lm_head` rows 0 to 124,927 live on card 0 and 124,928 to 248,319 on card 1 (an int8 head on the first
card only; 0.24 GB more on each); each card copies its logits to the host and the host joins the halves per row. Fallbacks, each said once: `COLI_SYCL_CHAIN_SPLIT=0`, `COLI_SYCL_PEER_CONTEXT=0`, a pair that cannot share a context,
an expert on neither card, a GGUF's experts, a head that is not int8 rows on the first card.

Copy costs measured on this machine (`test_sycl_peer_copy`, `20261219-peer-copy`): 8 KB 14 to 20 µs each way on all four pairs; 1 MB 58 µs between cards 0 and 1 (18 GB/s), 110 µs between cards 2 and 3 (9.5 GB/s), 89 to 105 µs across pairs; a flag round trip
between resident kernels 6.3 to 6.4 µs (`test_sycl_peer_flag`). A hidden state's round trip is about 30 µs, half of a layer's expert work (62 µs).

Left: stage 2b (the dense half of each layer), the host's launch count (895 operations a forward against 690 on one card), the second copy of the head's half (0.24 GB on card 0) and the placement budget, which does not count the halves.

## Several users, one engine a card

An engine serves one user at a time. One engine on each card, each pinned to 14 cores of its card's half of the CPU, 1,000 new tokens each, started together (`20261219`): one user 79.02 tok/s; two users 82.83 + 78.63 = 161.5 tok/s; four users 80.33 + 78.75 + 77.24 + 76.74 = **313.1 tok/s**,
first token 0.16 to 0.39 s. A front end that spreads users over the engines is not written. On a Max 1100 one engine served eight requests at once at 208 tok/s (8 KV slots, November).

## Measured

Qwen3.6-35B-A3B int4 (groups of 64), one user, greedy, 23-token prompt, Arc Pro B60 machine of [sycl.md](sycl.md). Run directories are under `runs/` of the measurement log.

| Configuration | tok/s | Text and score |
|---|---|---|
| CPU, exact arithmetic (the reference), baseline settings | 6.39, 6.44, 6.51, 6.11, 6.30 (first token 7.5 to 8.3 s) | the reference, score 2.260724 |
| CPU, default arithmetic (int8 activations) | 6.82 | 47 of 128 against the exact run, score 2.279692 |
| CPU, exact, best settings (30 threads, `Q36_PRELOAD=1`, `COLI_NUMA=1`) | 46.88, 47.71, 47.82, 47.92 (first token 0.15 to 0.18 s) | 128 of 128, score 2.260724 |
| One card, first branch (`b27ed949`, 128 tokens) | 70.91, 70.22, 70.89 on card 0 (cards 1 to 3: 68.88 to 76.29) | 128 of 128 against the B60 reference; 82 of 128 against the CPU; score 2.266699 |
| One card, rebased branch (`d6f9f79c`) | 76.67, 65.32 | 128 of 128 |
| One card with the fused ops (1,000 tokens) | 84.15 to 84.84 | greedy 128 of 128, score 2.266699 |
| One card with the Battlemage profile (1,000 tokens) | 86.5 to 86.7 (84.4 to 84.8 with the profile off) | the same |
| One card, MTP head, one draft | 94.55, 95.41, 95.04 against 84.72, 84.65, 84.73 | the same text as plain decoding |
| One card, MTP head, three drafts | 102.78, 101.56 against 84.69 | the same text |
| Two cards, stage 2a (1,000 tokens) | 90.4 to 90.8 against 81.5 to 82.3 on one card | one card's bits |
| Four cards, trunk on card 0 | 73.3 to 73.7 | 128 of 128; score 2.266064 |
| Four users, one engine each | 313 in all | |

The card's profile (unitrace and VTune, one card): 11.7 ms a token, 10.9 ms of it on the card, about 850 launches, 2.37 GB read a token at 180 GB/s on average; the output head at 436 GB/s;
execution units active 17% and stalled 38% on memory in the decode average. About 150 tok/s is the ceiling for one user on one card with these weights; the five or six remaining items of 3 to 7% each are the router, the state update, the
small launches and the large matrices below the card's limit ([sycl.md](sycl.md#profiling-on-intel-cards)).

The Data Center GPU Max numbers for this model are November's, at the earlier backend commit `e31af166`: decode 78 to 79 tok/s on one card, eight requests at once 208 tok/s (every text the request's alone), two cards with one engine each and sixteen requests 413 tok/s, the first token of a 32K
prompt 26 s (119.9 s before the grouped attention and recurrence paths), a restart in 6.8 s (10.5 s the first start).

## Not done for this model

Prefill and first token under the Battlemage profile; long prompts beyond 928 tokens; MTP in the launcher's plan and the first token's 1.2 s wait with the head; fewer and larger kernel launches; the experts' kernels nearer the memory limit; stage 2b and the host's launch count;
three and four cards for one user beyond the trunk rule; unitrace and VTune on two and four cards; this branch on a Max 1100.
