#!/usr/bin/env bash
# Internal run phase 1+2 on DGX Spark #1 (CAS 8925618a, zero builds):
# 1) baseline: DF2 default (df2_busy_slots=8) and Plain, DecodeBench short prompts c=1,2,4,8 + standard 8K qualify cells c=1,2,4,8.
# 2) DF2 batch-depth screen at c=2,4,8 (short prompts), bracketed by default-config arms at both ends.
set -u
R=$HOME/qwen4/db228; H=$R/h
run() { echo "$(date -Is) start $1 $4"; bash $H/arm.sh "$@"; echo "$(date -Is) done $1 rc=$?"; sleep 15; }
run BASE_DF  df2   db,q8k df2_busy_slots=8
run BASE_PL  plain db,q8k df2_busy_slots=8
run SCR_A0   df2 db248 df2_busy_slots=8
run SCR_S16  df2 db248 df2_busy_slots=16
run SCR_S0   df2 db248 df2_busy_slots=0
run SCR_W2   df2 db248 df2_busy_slots=8,df2_busy_window=2
run SCR_W3   df2 db248 df2_busy_slots=8,df2_busy_window=3
run SCR_C8x16 df2 db248 df2_busy_slots=16,df2_c8_cap=16
run SCR_C8x24 df2 db248 df2_busy_slots=16,df2_c8_cap=24
run SCR_C4x16 df2 db248 df2_busy_slots=16,df2_c4_cap=16,df2_c8_cap=24
run SCR_MT64 df2 db248 df2_busy_slots=16,df2_max_t=64
run SCR_A1   df2 db248 df2_busy_slots=8
echo "$(date -Is) ALLDONE"
