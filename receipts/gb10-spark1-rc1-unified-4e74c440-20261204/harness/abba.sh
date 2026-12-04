#!/usr/bin/env bash
R=$HOME/qwen4/rc1-tier23
run() { n=$1; shift; echo "$(date -Is) start $n"; bash $R/arm.sh $n "$@"; echo "$(date -Is) done $n rc=$?"; sleep 5; }
run A1_base_1a4c7f07 A 8192 1,4,8 8848 8 3
run B1_rc_4e74c440   B 8192 1,4,8 8848 8 3
run B2_rc_4e74c440   B 8192 1,4,8 8848 8 3
run A2_base_1a4c7f07 A 8192 1,4,8 8848 8 3
echo "$(date -Is) ABBADONE"
run L32_rc_4e74c440    B 32768 1 34816 1 3
run L32_base_1a4c7f07  A 32768 1 34816 1 3
run L128_base_1a4c7f07 A 131072 1 135168 1 3
run L128_rc_4e74c440   B 131072 1 135168 1 3
echo "$(date -Is) ALLDONE"
