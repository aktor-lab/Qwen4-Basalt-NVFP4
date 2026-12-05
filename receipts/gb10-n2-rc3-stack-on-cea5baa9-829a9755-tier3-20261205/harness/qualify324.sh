#!/usr/bin/env bash
# Internal run Tier-3 --profile qualify on DGX Spark #6 (GB10 sm_121a, stock clocks), cold bracket A1 -> B1 -> B2 -> A2:
# B = RC3 GB10 stack 829a9755 (public cea5baa9 + 23f161be delta + 736b4dec delta), A = public cea5baa9. Each leg: DF2 (--spec 8 --dflash2
# RadixArk BF16, --max-running 8, c=1,4,8) then Plain (--spec 0, --max-running 32, c=1,4,8,16,32); prose/code/conv/structured
# reported separately, 8K ctx, 400 tok, 3 reps, no prefill sweep. Servers under memguard.sh 2.5/4s/1.0.
# Lasse (Maxrio9) & Niklas Lenz (Nipale-ai), equal collaborators. CallitaCrushes (MIT) credited for the q80p_center_seed + batch_vhead_screen pair.
set -uo pipefail
I=<work>/qwen4-work/run; H=$I/h; OUT=$I/out/qualify
export PATH=$HOME/venv-fitq/bin:$PATH
A=$(cat $I/binA.txt); B=$(cat $I/binB.txt)
mkdir -p $OUT
nvidia-smi -q -d CLOCK,PERFORMANCE > $OUT/stock-preflight.txt 2>&1
leg() { # name bin commit side src
  for mode in df2 plain; do
    if [ -f $OUT/${mode}_$1/receipt.json ]; then echo "cached ${mode}_$1"; continue; fi
    echo "=== ${mode}_$1 ($(date -u +%T)) ==="
    python3 $H/run_arm324.py --out-dir $OUT/${mode}_$1 --binary $2 --commit $3 --side $4 --leg-name ${mode}_$1 --src $5 --mode $mode || echo "ARM_RC_NONZERO ${mode}_$1"
  done
}
leg A1 $A cea5baa9 A $I/srcA
leg B1 $B 829a9755 B $I/src
leg B2 $B 829a9755 B $I/src
leg A2 $A cea5baa9 A $I/srcA
python3 $H/aggregate324.py $OUT $I/out/qualify_summary.json
echo QUALIFY_COMPLETE
