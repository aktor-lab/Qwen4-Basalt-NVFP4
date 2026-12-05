#!/usr/bin/env bash
# Internal run: Neon Strike #1 62efa29d (B) vs RC1 4e74c440 (A) on DGX Spark #1 GB10 sm_121a.
# Parity-first: DFlash2 (--spec 8) and Plain (--spec 0), A1/B1/A2 each, exact greedy token IDs at c=1,4,8 (256 tok/slot, 8192-token prompts);
# fail fast on any A/B or A/A mismatch. nsys c=1 DF2 launch count A vs B. Then cold A->B->A decode + E2E at c=1,8 for DF2 and Plain.
# Every engine/server under guard.py (memguard 2.5 GiB soft / 4 s / 1.0 GiB hard).
set -u
R=$HOME/qwen4/ns62; PY=$HOME/.venvs/sgbench/bin/python; G=$HOME/qwen4-work/sm121-39/guard.py
A=$HOME/qwen4-cas/481a9b54e5c0b06df821571249537d6879f5d4437a2417e2234757c5c209082d/basalt
B=$HOME/qwen4-cas/af003978a01a1fc3d5daf22a1c66f97132ee5e47908a75bf6f15f4841096cfb0/basalt
cd $R; mkdir -p parity prof
echo "$(date -Is) sha A=$(sha256sum $A | cut -c1-16) B=$(sha256sum $B | cut -c1-16)"
par() { (cd parity && $PY $G $1 $PY $R/parity.py $1 $2 $3 --out $R/parity); echo "$(date -Is) $1 rc=$?"; }
c() { $PY cmp.py parity/$1.ids.json parity/$2.ids.json > parity/$3.json; echo $?; }
fail=0
for m in dflash2 spec0; do
  par PAR_${m}_A1 $A $m; par PAR_${m}_B1 $B $m; par PAR_${m}_A2 $A $m; par PAR_${m}_B2 $B $m
done
for m in dflash2 spec0; do
  aa=$(c PAR_${m}_A1 PAR_${m}_A2 AA_$m); bb=$(c PAR_${m}_B1 PAR_${m}_B2 BB_$m)
  ab=$(c PAR_${m}_A1 PAR_${m}_B1 AB_$m); a2b=$(c PAR_${m}_A2 PAR_${m}_B2 A2B2_$m)
  echo "$(date -Is) PARITY $m AA_exact=$((aa==0)) BB_exact=$((bb==0)) AB_exact=$((ab==0)) A2B2_exact=$((a2b==0))"
  for f in AA_$m BB_$m AB_$m A2B2_$m; do echo "$f $(cat parity/$f.json)"; done
  if [ $aa -ne 0 ] || [ $bb -ne 0 ] || [ $ab -ne 0 ] || [ $a2b -ne 0 ]; then fail=1; fi
done
grep -h "drafter: DFlash 2" parity/*.err | sort | uniq -c
if [ $fail -ne 0 ]; then echo "PARITY_FAIL"; echo ALLDONE_REJECT; exit 3; fi
for w in A B; do
  bin=$A; [ $w = B ] && bin=$B
  (cd prof && PAR_CONCS=1 PAR_TOKENS=128 $PY $G PROF_$w nsys profile -t cuda,nvtx -s none --cpuctxsw=none -f true -o $R/prof/PROF_$w \
     $PY $R/parity.py PROF_$w $bin dflash2 --out $R/prof > PROF_$w.out 2>&1)
  echo "$(date -Is) prof $w rc=$?"
  nsys stats -q --report cuda_gpu_kern_sum --format csv -o $R/prof/PROF_$w $R/prof/PROF_$w.nsys-rep > /dev/null 2>&1
  nsys stats -q --report cuda_api_sum --format csv -o $R/prof/PROF_$w $R/prof/PROF_$w.nsys-rep > /dev/null 2>&1
done
run() { echo "$(date -Is) start $1"; bash $R/arm.sh "$@"; echo "$(date -Is) done $1 rc=$?"; sleep 20; }
run DF_A1 A df2
run DF_B1 B df2
run DF_A2 A df2
run PL_A1 A plain
run PL_B1 B plain
run PL_A2 A plain
$PY analyze.py 1,8 3 DF_A1 DF_B1 DF_A2 PL_A1 PL_B1 PL_A2 > summary.json
grep -h "drafter: DFlash 2" DF_*/engine.log | sort | uniq -c
echo "$(date -Is) ALLDONE"
