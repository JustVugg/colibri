#!/bin/sh
# C28 consumes the same CPU cores as serving; retain the live dataset and only
# run in an authorized idle maintenance window.
set -eu
ROOT=/Users/creemac/colibri/colibri
OUT="$ROOT/researchLogs/logs/colibri-c12-workloads/phaseC28_neon_decode_attention_gate.txt"
BIN=/private/var/folders/fg/jzz5sdhx72j1b9stwwz3jkyh0000gn/T/c28-neon-attn
if pgrep -f '[c]olibri.cli serve.*--port 8001' >/dev/null &&
   [ "${C28_ALLOW_LIVE_SERVER:-0}" != 1 ]; then
    echo "Refusing to contend with the live server. Run in an authorized maintenance window." >&2
    exit 2
fi
cd "$ROOT"
clang -O3 -Xclang -fopenmp -I/opt/homebrew/opt/libomp/include \
    researchLogs/logs/colibri-c12-workloads/c28_neon_decode_attention_gate.c -Ic \
    -o "$BIN" -lm -L/opt/homebrew/opt/libomp/lib -lomp
OMP_NUM_THREADS=6 "$BIN" | tee "$OUT"
