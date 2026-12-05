#!/usr/bin/env bash
# Internal run on DGX Spark #1 GB10 sm_121a: A = d77c9e3c4a, B = stacked RC 817913cb (4cec02b5 cherry-picked onto d77c9e3c).
# 1) Parity-first: exact greedy token IDs at c=1,4,8,16,32 (256 tok/slot, 8192-token prompts), DFlash2 (--spec 8) and Plain (--spec 0);
#    order A1,B1 (A/B check, fail fast) -> A2 (A/A) -> B2 (B/B, A2/B2). Fail fast on any mismatch.
# 2) Cold A->B->B->A per mode: --profile qualify (c=1,4,8) + high-C c=16,32 on the same fresh server. Prefill not benchmarked.
set -u
R=$HOME/qwen4/rc187; H=$R/h; PY=$HOME/.venvs/sgbench/bin/python; G=$HOME/qwen4-work/sm121-39/guard.py
. $HOME/qwen4/build/rc187/cas_env
cd $R; mkdir -p parity
echo "$(date -Is) sha A=$(sha256sum $BIN_A | cut -c1-16) B=$(sha256sum $BIN_B | cut -c1-16)"
par() { (cd parity && $PY $G $1 $PY $H/parity.py $1 $2 $3 --out $R/parity); local r=$?; echo "$(date -Is) $1 rc=$r"; [ $r -eq 0 ] || { echo "PARITY_ENGINE_FAIL $1"; echo ALLDONE_REJECT; exit 4; }; }
chk() { $PY $H/cmp.py parity/$1.ids.json parity/$2.ids.json > parity/$3.json; local r=$?; echo "$(date -Is) $3 exact=$((r==0)) $(head -c 400 parity/$3.json)"; [ $r -eq 0 ] || { echo "PARITY_FAIL $3"; echo ALLDONE_REJECT; exit 3; }; }
for m in dflash2 spec0; do
  par PAR_${m}_A1 $BIN_A $m; par PAR_${m}_B1 $BIN_B $m; chk PAR_${m}_A1 PAR_${m}_B1 AB_$m
  par PAR_${m}_A2 $BIN_A $m; chk PAR_${m}_A1 PAR_${m}_A2 AA_$m
  par PAR_${m}_B2 $BIN_B $m; chk PAR_${m}_B1 PAR_${m}_B2 BB_$m; chk PAR_${m}_A2 PAR_${m}_B2 A2B2_$m
done
grep -h "drafter: DFlash 2" parity/*.err | sort | uniq -c
echo "$(date -Is) PARITY_ALL_EXACT"
run() { echo "$(date -Is) start $1"; bash $H/arm.sh "$@"; echo "$(date -Is) done $1 rc=$?"; sleep 20; }
run DF_A1 A df2
run DF_B1 B df2
run DF_B2 B df2
run DF_A2 A df2
run PL_A1 A plain
run PL_B1 B plain
run PL_B2 B plain
run PL_A2 A plain
grep -h "drafter: DFlash 2" DF_*/engine.log 2>/dev/null | sort | uniq -c
echo "$(date -Is) ALLDONE"
