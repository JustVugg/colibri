# qwen36 on the CPU: a step's int4 experts spread over the threads (2026-12-23)

A layer whose cache lacks some of the experts a step asks for: in token order, read again each time they were evicted (`Q36_EXPERT_JOBS=0`), or each read once, every thread taking an expert (the default). One binary, one variable: `Q36_EXPERT_JOBS`.

Commit `ed1a9ff53063df47dc1a01aba5eda7ba3c859ee6` on dev `57b4f9abf597`. Qwen3.6-35B-A3B in the published container `Kreuzzelg/qwen36-35b-a3b-colibri-i4-gs64` (int4 experts in groups of 64, a float16 trunk the engine holds as int8), cut to its first layers: the times are of those layers, the text they write means nothing.

Machine: AMD Ryzen 9 7940HX with Radeon Graphics, 8 CPUs in the container; 15.2 GiB in the virtual machine; Linux-6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.39, gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0. Two sessions of a quarter of an hour in one night, nothing else running. Medians of the counted rounds, the arms alternated,
after a warm-up not counted; every run's output is in the evidence files, less the blanks at the ends of its lines.

| case | session | rounds | first token | decode | expert reads |
|---|---|---|---|---|---|
| 8 layers, 64 slots of 256 a layer, 494 tokens of prompt, 256 more after the first; the model in RAM | 2 | 5 | 4.39 s → 0.76 s (5.8x) | 35.5 → 37.0 tok/s | 13,619 → 4,941 |
| the same, 32 more after the first | 1 | 3 | 4.47 s → 0.89 s (5.0x) | 30.1 → 29.5 tok/s | 10,871 → 2,231 |
| 4 layers, 224 slots, 494 tokens of prompt, 256 more after the first; the model in RAM | 2 | 5 | 0.78 s → 0.45 s (1.8x) | 58.5 → 58.9 tok/s | 1,161 → 1,114 |
| 4 layers, 224 slots, 1,598 tokens of prompt, 64 more after the first; the model in RAM | 1 | 3 | 1.78 s → 1.13 s (1.6x) | 47.6 → 46.3 tok/s | 1,762 → 1,083 |
| 8 layers, 64 slots, 38 tokens of prompt, 48 more after the first; the experts read from the disk | 1 | 3 | 6.57 s → 2.75 s (2.4x) | 7.0 → 10.4 tok/s | 1,719 → 1,576 |

Every counted run of both arms writes the same text and the same logits (`DUMP`).

## Against `dev` itself, in a server

`session-1/server.txt`, by `server.py`: a process a run, four prompts of 690 to 740 tokens one after the other, one token of answer each, the first 4
layers with a slot for every expert, the model in RAM, 4 threads. Four rounds, the arms alternated, the same answers in all. Seconds from a prompt to its token,
medians (`disk`, `moe` and `attn` in the file are the engine's own and cover the decode only):

| arm | first prompt | second | third | fourth |
|---|---|---|---|---|
| `dev` (`dev`) | 1.154 | 0.553 | 0.581 | 0.571 |
| `dev` with `Q36_EXPERT_JOBS=0`, which it does not know (`dev0`) | 1.155 | 0.564 | 0.576 | 0.545 |
| this change with `Q36_EXPERT_JOBS=0` (`off`) | 1.172 | 0.553 | 0.587 | 0.549 |
| this change (`jobs`) | 0.861 | 0.509 | 0.566 | 0.540 |

## Commands

Build:

    make -C c -j4 qwen36 ARCH=native

Run, one new process a run:

    SNAP=<model> N_NEW=257 COLI_LOOKUP=0 COLI_TEMP=0 OMP_NUM_THREADS=8 [Q36_EXPERT_JOBS=0] ./qwen36 64 4 prompt-ram.txt
    SNAP=<model> N_NEW=33 COLI_LOOKUP=0 COLI_TEMP=0 OMP_NUM_THREADS=8 [Q36_EXPERT_JOBS=0] ./qwen36 64 4 prompt-ram.txt
    SNAP=<model> N_NEW=257 COLI_LOOKUP=0 COLI_TEMP=0 OMP_NUM_THREADS=8 [Q36_EXPERT_JOBS=0] ./qwen36 224 4 prompt-ram224.txt
    SNAP=<model> N_NEW=65 COLI_LOOKUP=0 COLI_TEMP=0 OMP_NUM_THREADS=8 [Q36_EXPERT_JOBS=0] ./qwen36 224 4 prompt-ram224.txt
    SNAP=<model> N_NEW=49 COLI_LOOKUP=0 COLI_TEMP=0 OMP_NUM_THREADS=8 [Q36_EXPERT_JOBS=0] ./qwen36 64 4 prompt-mount.txt

Validate:

    python3 c/experiment_manifest.py docs/experiments/qwen36-expert-jobs-2026-12-23/session-*/manifest-*.json

## Files

| file | sha256 |
|---|---|
| `server.py` | `2adaf1bd3e38b4f6128f4394dc3344a854fe8044a7b1cf65d7683b465470a2b3` |
| `session-1/manifest-mount.json` | `dae49c15911e68a572f72e2d99c7584c26fa1bdda1bdf813e7f28809d563a008` |
| `session-1/manifest-ram.json` | `f7e4a2eed653729e0bb39a92997efebfa71272c12c04960a50469daf004cc79d` |
| `session-1/manifest-ram224.json` | `38edb8fedbdc12bf38282945847178ff7efd119d54d3f72e176446cff60a8aad` |
| `session-1/mount.txt` | `037accf079fc44545adc30a813fec728d2a6fb7e131ab3e41ee0a4a25eb3219c` |
| `session-1/prompt-mount.txt` | `9de7e92689c2b608731b49c20501e9aee49b546d2ddfcee7e338fb36811c48ed` |
| `session-1/prompt-ram.txt` | `b166801f1300eec7c1da7234c2fee9d6b7f25d6556bdc0d0c5c5dd367c361ce2` |
| `session-1/prompt-ram224.txt` | `cee2385e085c66b975aa1cbe81780579d8c9b1390f4eac94399b16e8ef24ef7e` |
| `session-1/ram.txt` | `a7833bceeee9608f751b3cf1fef975886f784e93705c001679d243920b89f560` |
| `session-1/ram224.txt` | `1edfdf7a7fbf354497257b4f29f29a32ee0782cf8a8468006eaf87784d887050` |
| `session-1/server.txt` | `3e68d11e863cae9ab9017e87fb516a9184560cf5f026f17646bb3c4436ce436b` |
| `session-2/manifest-ram.json` | `8cec59eba7cbdc9156fdbfb8d30ee252da60c866312f928069059758ed115da4` |
| `session-2/manifest-ram224.json` | `99fe3d27b96a748bc77475240eb51b0731a0bef03df17c743b9b3f63cb885990` |
| `session-2/prompt-ram.txt` | `b166801f1300eec7c1da7234c2fee9d6b7f25d6556bdc0d0c5c5dd367c361ce2` |
| `session-2/prompt-ram224.txt` | `b166801f1300eec7c1da7234c2fee9d6b7f25d6556bdc0d0c5c5dd367c361ce2` |
| `session-2/ram.txt` | `6b049272e5a0928ca59669a5202212e92a505df63fbe43ee301e9c949e98adef` |
| `session-2/ram224.txt` | `e2233509bbd4cf645564d3d27c43a975646dbbbf2cc44f0ee40d61f54c972fcd` |
