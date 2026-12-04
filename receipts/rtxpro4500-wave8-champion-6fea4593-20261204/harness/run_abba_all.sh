#!/usr/bin/env bash
set -euo pipefail
W=/work/qwen4-basalt/item72-6fea4593
C=$W/bin/basalt-cand-6fea4593
R=$W/bin/basalt-ref-6bd4e414
for MODE in dflash2 mtp spec0; do
  BR=${MODE}_vs_6bd4e414
  $W/run_abba_leg.sh $BR B1_6bd4e414 $R $MODE
  $W/run_abba_leg.sh $BR C1_6fea4593 $C $MODE
  $W/run_abba_leg.sh $BR C2_6fea4593 $C $MODE
  $W/run_abba_leg.sh $BR B2_6bd4e414 $R $MODE
done
echo ABBA_ALL_DONE
