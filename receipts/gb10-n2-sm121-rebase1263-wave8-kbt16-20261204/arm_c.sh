#!/usr/bin/env bash
# Arm C: calibrated 8K c=1/4/8, reps 3. Order ABBA on df2_max_t=8, then BAAB on df2_max_t=40.
cd ~/qwen4-work/item19
W=~/qwen4-work; B=$W/wt-item19-base-40b56029; C=$W/wt-item19-cand-6bd4e414
run() { # name tree label t
  ./venv/bin/python run_bench_arm.py --out-dir arm_c/$1 --tree $2 --engine-label $3 -- --ple-io mapped --exp q80p_2048=1 --exp df2_max_t=$4 > arm_c/$1.out 2>&1
  echo "$1 rc=$? $(date +%T)" >> arm_c/progress.txt
}
mkdir -p arm_c
run base_t8_r1 $B basalt-40b56029 8
run cand_t8_r1 $C basalt-6bd4e414 8
run cand_t40_r1 $C basalt-6bd4e414 40
run base_t40_r1 $B basalt-40b56029 40
run cand_t8_r2 $C basalt-6bd4e414 8
run base_t8_r2 $B basalt-40b56029 8
run base_t40_r2 $B basalt-40b56029 40
run cand_t40_r2 $C basalt-6bd4e414 40
echo ALLDONE >> arm_c/progress.txt
