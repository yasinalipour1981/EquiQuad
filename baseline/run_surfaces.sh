#!/bin/sh
# eighteen runs of one minute for each two-dimensional equation, four at a time; the interpreter can be given as first argument
cd "$(dirname "$0")" || exit 1
PY=${1:-python}
for p in M1 M3; do for net in mlp kan; do for set in "0.1 32" "1 32" "1 64"; do for s in 42 1 2; do
    lr=${set% *}; echo "$p $net $lr $s ${set#* }"
done; done; done; done | xargs -P 4 -L 1 "$PY" -W ignore run_pinnies_2d.py 2>/dev/null
