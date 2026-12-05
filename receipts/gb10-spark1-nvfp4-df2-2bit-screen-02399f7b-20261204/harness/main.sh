#!/usr/bin/env bash
# optbot159: parity-first on one binary (02399f7b): DFlash2 screen=0 (A1), screen=1 (B1), screen=0 (A2) + spec0;
# A/A + A/B exact at c=1,4,8; nsys c=1 for screen=0/1 (kernel dispatch); then cold A->B->A decode perf at c=1,4,8.
# Every engine/server under guard.py (memguard 2.5 GiB soft / 4 s / 1.0 GiB hard).
set -u
R=$HOME/qwen4/ob159; PY=$HOME/.venvs/sgbench/bin/python; G=$HOME/qwen4-work/sm121-39/guard.py
B=$HOME/qwen4-cas/dd5b2c91ca90fcafc70e72210e30b35aecafb6a9f825123f45f533dc91325ae8/basalt
cd $R; mkdir -p parity prof
echo "$(date -Is) sha B=$(sha256sum $B | cut -c1-16)"
par() { (cd parity && $PY $G $1 $PY $R/parity.py $1 $B $2 $3 --out $R/parity); echo "$(date -Is) $1 rc=$?"; }
par PAR_dflash2_A1_s0 dflash2 0
par PAR_dflash2_B1_s1 dflash2 1
par PAR_dflash2_A2_s0 dflash2 0
par PAR_spec0_s0 spec0 0
par PAR_spec0_s1 spec0 1
grep -h "drafter: DFlash 2" parity/*.err | sort | uniq -c
c() { $PY cmp.py parity/$1.ids.json parity/$2.ids.json > parity/$3.json; echo $?; }
aa=$(c PAR_dflash2_A1_s0 PAR_dflash2_A2_s0 AA_dflash2)
ab=$(c PAR_dflash2_A1_s0 PAR_dflash2_B1_s1 AB_dflash2)
a2b=$(c PAR_dflash2_A2_s0 PAR_dflash2_B1_s1 A2B_dflash2)
ss=$(c PAR_spec0_s0 PAR_spec0_s1 AB_spec0)
xa=$(c PAR_spec0_s0 PAR_dflash2_A1_s0 X_spec0_vs_dflash2_s0)
xb=$(c PAR_spec0_s0 PAR_dflash2_B1_s1 X_spec0_vs_dflash2_s1)
echo "$(date -Is) PARITY dflash2 AA_exact=$((aa==0)) AB_exact=$((ab==0)) A2B_exact=$((a2b==0)) spec0_s0_vs_s1_exact=$((ss==0)) spec0_vs_df2_s0_exact=$((xa==0)) spec0_vs_df2_s1_exact=$((xb==0))"
for f in AA_dflash2 AB_dflash2 A2B_dflash2 AB_spec0 X_spec0_vs_dflash2_s0 X_spec0_vs_dflash2_s1; do echo "$f $(cat parity/$f.json)"; done
if [ $ab -ne 0 ] || [ $a2b -ne 0 ] || [ $ss -ne 0 ]; then echo "PARITY_FAIL"; echo ALLDONE_REJECT; exit 3; fi
for scr in 0 1; do
  (cd prof && PAR_CONCS=1 PAR_TOKENS=128 $PY $G PROF_s$scr nsys profile -t cuda,nvtx -s none --cpuctxsw=none -f true -o $R/prof/PROF_s$scr \
     $PY $R/parity.py PROF_s$scr $B dflash2 $scr --out $R/prof > PROF_s$scr.out 2>&1)
  echo "$(date -Is) prof s$scr rc=$?"
  nsys stats -q --report cuda_gpu_kern_sum --format csv -o $R/prof/PROF_s$scr $R/prof/PROF_s$scr.nsys-rep > /dev/null 2>&1
done
for scr in 0 1; do echo "kernels s$scr: $(grep -ci 'screen' prof/PROF_s${scr}_cuda_gpu_kern_sum.csv) screen-named"; grep -i screen prof/PROF_s${scr}_cuda_gpu_kern_sum.csv | cut -c1-200; done
run() { echo "$(date -Is) start $1"; bash $R/arm.sh "$@"; echo "$(date -Is) done $1 rc=$?"; sleep 20; }
run DF_A1_s0 0
run DF_B1_s1 1
run DF_A2_s0 0
$PY analyze.py 1,4,8 3 DF_A1_s0 DF_B1_s1 DF_A2_s0 > summary.json
grep -h "drafter: DFlash 2" DF_*/engine.log | sort | uniq -c
echo "$(date -Is) ALLDONE"
