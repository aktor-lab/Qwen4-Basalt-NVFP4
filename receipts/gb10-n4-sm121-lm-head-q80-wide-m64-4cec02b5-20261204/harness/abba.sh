#!/usr/bin/env bash
# Item #153 cold bracketed base/cand/cand/base decode+concurrency ABBA on DGX Spark #4 (8K calibrated, c=1,4,8,16,32, iterate). Prefill skipped.
I=$HOME/item153; mkdir -p $I/abba
run() { n=$1; shift; echo "$(date -Is) start $n"; bash $I/h/arm.sh $n "$@"; echo "$(date -Is) done $n rc=$?"; sleep 20; }
run DF_A1_base_4e74c440 A dflash2
run DF_B1_cand_4cec02b5 B dflash2
run DF_B2_cand_4cec02b5 B dflash2
run DF_A2_base_4e74c440 A dflash2
run PL_A1_base_4e74c440 A plain
run PL_B1_cand_4cec02b5 B plain
run PL_B2_cand_4cec02b5 B plain
run PL_A2_base_4e74c440 A plain
echo "$(date -Is) ALLDONE"
