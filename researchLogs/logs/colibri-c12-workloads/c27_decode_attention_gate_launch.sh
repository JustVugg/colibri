#!/bin/sh
# C27 decode-attention gate launcher.
#
# This benchmark intentionally consumes the same CPU/Accelerate resources as
# serving. Do not run it alongside a real agent session. It refuses when a
# Colibri gateway is live unless C27_ALLOW_LIVE_SERVER=1 is set explicitly.
set -eu

ROOT=/Users/creemac/colibri/colibri
OUT="$ROOT/researchLogs/logs/colibri-c12-workloads/phaseC27_decode_attention_gate.txt"
BIN=/private/var/folders/fg/jzz5sdhx72j1b9stwwz3jkyh0000gn/T/c27-decode-attn

if pgrep -f '[c]olibri.cli serve.*--port 8001' >/dev/null &&
   [ "${C27_ALLOW_LIVE_SERVER:-0}" != 1 ]; then
    echo "Refusing to contend with the live server. Run when idle, or set C27_ALLOW_LIVE_SERVER=1 deliberately." >&2
    exit 2
fi

cd "$ROOT"
clang -O3 -Xclang -fopenmp -I/opt/homebrew/opt/libomp/include \
    researchLogs/logs/colibri-c12-workloads/c27_decode_attention_gate.c -Ic \
    -o "$BIN" -lm -framework Accelerate -L/opt/homebrew/opt/libomp/lib -lomp
{
    echo "=== VECLIB_MAXIMUM_THREADS=1 (outer OMP has the six host threads) ==="
    OMP_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=1 "$BIN"
    echo "=== VECLIB_MAXIMUM_THREADS=6 (nested/default Accelerate scheduling) ==="
    OMP_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6 "$BIN"
} | tee "$OUT"
