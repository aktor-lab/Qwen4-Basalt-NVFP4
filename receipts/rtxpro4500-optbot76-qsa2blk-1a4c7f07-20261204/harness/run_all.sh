#!/usr/bin/env bash
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
set -uo pipefail
W=./qwen4-basalt/item88-qsa2blk
B=$W/bin/basalt-base-6fea4593; C=$W/bin/basalt-cand-1a4c7f07
for kind in ${KINDS:-pf dec}; do
  for L in "B1 $B basalt-6fea4593" "C1 $C basalt-1a4c7f07" "C2 $C basalt-1a4c7f07" "B2 $B basalt-6fea4593"; do
    set -- $L
    ~/.local/bin/desktop-gpu --timeout 3600 -- bash $W/harness/run_leg.sh $kind-$1 $2 $3 $kind; rc=$?
    echo "[rc=$rc] $kind-$1 $(date -u +%FT%TZ)"; [[ $rc -eq 0 ]] || { echo ABBA_ABORT; exit $rc; }
  done
done
echo ABBA_ALL_DONE
