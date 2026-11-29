#!/bin/sh
# C29 deliberately occupies the six serving CPU workers; preserve live traffic.
set -eu
ROOT=/Users/creemac/colibri/colibri
OUT="$ROOT/researchLogs/logs/colibri-c12-workloads/phaseC29_gqa_decode_attention_gate.txt"
BIN=/private/var/folders/fg/jzz5sdhx72j1b9stwwz3jkyh0000gn/T/c29-gqa-attn
if pgrep -f '[c]olibri.cli serve.*--port 8001' >/dev/null &&
   [ "${C29_ALLOW_LIVE_SERVER:-0}" != 1 ]; then
    echo "Refusing to contend with the live server. Run in an authorized maintenance window." >&2
    exit 2
fi
cd "$ROOT"
clang -O3 -Xclang -fopenmp -I/opt/homebrew/opt/libomp/include \
    researchLogs/logs/colibri-c12-workloads/c29_gqa_decode_attention_gate.c -Ic \
    -o "$BIN" -lm -L/opt/homebrew/opt/libomp/lib -lomp
OMP_NUM_THREADS=6 "$BIN" | tee "$OUT"
