#!/usr/bin/env bash
# optbot143: parity-first (DFlash2 then spec0: A1 base, B1 cand, A2 base; A/A + A/B exact, c=1,4,8), nsys draft-head
# profile (c=1, DFlash2), then cold A->B->A decode perf at c=1,4,8. Every engine/server under guard.py (memguard 2.5/4s/1.0).
set -u
R=$HOME/qwen4/ob143; PY=$HOME/.venvs/sgbench/bin/python; G=$HOME/qwen4-work/sm121-39/guard.py
A=$HOME/qwen4-cas/481a9b54e5c0b06df821571249537d6879f5d4437a2417e2234757c5c209082d/basalt
B=$HOME/qwen4-cas/48b4e5c1ed6ebb2b60c59e2c101f6cb247f89dc202d1b0ed1d6a75dd3ed1991e/basalt
cd $R; mkdir -p parity prof
echo "$(date -Is) sha A=$(sha256sum $A | cut -c1-16) B=$(sha256sum $B | cut -c1-16)"
par() { (cd parity && $PY $G $1 $PY $R/parity.py $1 $2 $3 --out $R/parity); echo "$(date -Is) $1 rc=$?"; }
for arm in dflash2 spec0; do
  par PAR_${arm}_A1_base $A $arm
  par PAR_${arm}_B1_cand $B $arm
  par PAR_${arm}_A2_base $A $arm
  $PY cmp.py parity/PAR_${arm}_A1_base.ids.json parity/PAR_${arm}_A2_base.ids.json > parity/AA_${arm}.json; aa=$?
  $PY cmp.py parity/PAR_${arm}_A1_base.ids.json parity/PAR_${arm}_B1_cand.ids.json > parity/AB_${arm}.json; ab=$?
  $PY cmp.py parity/PAR_${arm}_A2_base.ids.json parity/PAR_${arm}_B1_cand.ids.json > parity/A2B_${arm}.json; a2b=$?
  echo "$(date -Is) PARITY $arm AA_exact=$((aa==0)) AB_exact=$((ab==0)) A2B_exact=$((a2b==0))"
  if [ $ab -ne 0 ] || [ $a2b -ne 0 ]; then echo "PARITY_FAIL $arm"; echo ALLDONE_REJECT; exit 3; fi
done
$PY cmp.py parity/PAR_spec0_A1_base.ids.json parity/PAR_dflash2_A1_base.ids.json > parity/X_spec0_vs_dflash2_base.json
echo "$(date -Is) diag base spec0 vs dflash2 exact=$((1-$?))"
# draft-head kernel profile: c=1, 128 tokens, DFlash2, one engine each
for side in A B; do
  bin=$A; [ $side = B ] && bin=$B
  (cd prof && PAR_CONCS=1 PAR_TOKENS=128 $PY $G PROF_$side nsys profile -t cuda,nvtx -s none --cpuctxsw=none -f true -o $R/prof/PROF_$side \
     $PY $R/parity.py PROF_$side $bin dflash2 --out $R/prof > PROF_$side.out 2>&1)
  echo "$(date -Is) prof $side rc=$?"
  nsys stats -q --report cuda_gpu_kern_sum --format csv -o $R/prof/PROF_$side $R/prof/PROF_$side.nsys-rep > /dev/null 2>&1
  nsys stats -q --report nvtx_sum --format csv -o $R/prof/PROF_$side $R/prof/PROF_$side.nsys-rep > /dev/null 2>&1
done
ls prof
run() { echo "$(date -Is) start $1"; bash $R/arm.sh "$@"; echo "$(date -Is) done $1 rc=$?"; sleep 20; }
run DF_A1_base_4e74c440 A
run DF_B1_cand_492674fb B
run DF_A2_base_4e74c440 A
$PY analyze.py 1,4,8 3 DF_A1_base_4e74c440 DF_B1_cand_492674fb DF_A2_base_4e74c440 > summary.json
echo "$(date -Is) ALLDONE"
