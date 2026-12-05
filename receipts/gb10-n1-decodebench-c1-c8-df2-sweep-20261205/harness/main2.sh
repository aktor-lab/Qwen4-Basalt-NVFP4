#!/usr/bin/env bash
# Internal run phase 3 on DGX Spark #1 (CAS 8925618a, zero builds): confirm the screen winner B = df2_c4_cap=16 (busy_slots=8 default kept)
# vs A = default DF2 in cold A->B->B->A (short DecodeBench c=2,4,8 + 8K iterate c=2,4,8), side arms c4_cap=12/20,
# then exact greedy parity (8K fixtures, c=1,2,4,8, 256 tok): Plain spec0, DF2 default, DF2+B; fail fast on engine error.
set -u
R=$HOME/qwen4/db228; H=$R/h; PY=$HOME/.venvs/sgbench/bin/python; G=$HOME/qwen4-work/sm121-39/guard.py
BIN=$HOME/qwen4-cas/8925618a0d99a0c38676f55f5eac693ab25de3ba5259f0125ce93edcb841b54c/basalt
run() { echo "$(date -Is) start $1 $4"; bash $H/arm.sh "$@"; echo "$(date -Is) done $1 rc=$?"; sleep 15; }
A=df2_busy_slots=8; B=df2_busy_slots=8,df2_c4_cap=16
run ABBA_A1 df2 db248,i8k $A
run ABBA_B1 df2 db248,i8k $B
run ABBA_B2 df2 db248,i8k $B
run ABBA_A2 df2 db248,i8k $A
run SIDE_C4x12 df2 db248 df2_busy_slots=8,df2_c4_cap=12
run SIDE_C4x20 df2 db248 df2_busy_slots=8,df2_c4_cap=20
mkdir -p $R/parity
export PAR_CONCS=1,2,4,8 PAR_TOKENS=256
par() { (cd $R/parity && PAR_EXP=$4 $PY $G $1 $PY $H/parity.py $1 $BIN $2 --out $R/parity); local r=$?; echo "$(date -Is) $1 rc=$r"; }
par PAR_spec0 spec0 x $A
par PAR_df2A dflash2 x $A
par PAR_df2B dflash2 x $B
for p in "df2A spec0" "df2B spec0" "df2B df2A"; do set -- $p
  # NOTE (post-run fix): the logged "exact=" in the original run was always 1 (it read $? after the redirect setup); the cmp_*.json "exact" field is authoritative.
  $PY $H/cmp.py $R/parity/PAR_$1.ids.json $R/parity/PAR_$2.ids.json > $R/parity/cmp_$1_vs_$2.json; rc=$?; echo "$(date -Is) cmp $1 vs $2 exact=$(( rc == 0 )) $(head -c 300 $R/parity/cmp_$1_vs_$2.json)"
done
echo "$(date -Is) ALLDONE"
