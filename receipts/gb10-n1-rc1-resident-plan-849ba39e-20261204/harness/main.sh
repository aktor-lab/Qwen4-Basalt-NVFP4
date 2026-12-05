#!/usr/bin/env bash
# optbot113: parity-first (spec0 then DFlash2: A1 base, B cand, A2 base; A/A + A/B exact), then cold A->B->A decode perf.
set -u
R=$HOME/qwen4/ob113; PY=$HOME/.venvs/sgbench/bin/python; G=$HOME/qwen4-work/sm121-39/guard.py
A=$HOME/qwen4/build/optbot84-rc1/src/bin/basalt; B=$HOME/qwen4/build/optbot113-rp/src/bin/basalt
cd $R; mkdir -p parity
echo "$(date -Is) sha A=$(sha256sum $A | cut -c1-16) B=$(sha256sum $B | cut -c1-16)"
par() { (cd parity && $PY $G $1 $PY $R/parity.py $1 $2 $3 --out $R/parity); echo "$(date -Is) $1 rc=$?"; }
for arm in spec0 dflash2; do
  par PAR_${arm}_A1_base $A $arm
  par PAR_${arm}_B1_cand $B $arm
  par PAR_${arm}_A2_base $A $arm
  $PY cmp.py parity/PAR_${arm}_A1_base.ids.json parity/PAR_${arm}_A2_base.ids.json > parity/AA_${arm}.json; aa=$?
  $PY cmp.py parity/PAR_${arm}_A1_base.ids.json parity/PAR_${arm}_B1_cand.ids.json > parity/AB_${arm}.json; ab=$?
  $PY cmp.py parity/PAR_${arm}_A2_base.ids.json parity/PAR_${arm}_B1_cand.ids.json > parity/A2B_${arm}.json
  echo "$(date -Is) PARITY $arm AA_exact=$((aa==0)) AB_exact=$((ab==0))"
  if [ $ab -ne 0 ] && [ $aa -eq 0 ]; then echo "PARITY_FAIL $arm: candidate diverges while A/A is reproducible"; echo ALLDONE_REJECT; exit 3; fi
done
run() { echo "$(date -Is) start $1"; bash $R/arm.sh "$@"; echo "$(date -Is) done $1 rc=$?"; sleep 20; }
run DF_A1_base_4e74c440 A
run DF_B1_cand_849ba39e B
run DF_A2_base_4e74c440 A
$PY analyze.py 1,8,16,32,64 1 DF_A1_base_4e74c440 DF_B1_cand_849ba39e DF_A2_base_4e74c440 > summary.json
echo "$(date -Is) ALLDONE"
