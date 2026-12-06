#!/usr/bin/env bash
# Internal run run3: two qualify jobs as in run 1 (df2, then plain + Tier 2).
set -uo pipefail
cd <lab>
N=/scratch/work/rc3-sm120-on-d3ddafb4-pro6000-run3
P=d0be1bfa35c3fc02dc077d714ccb75a20479a64887f6a9d7a4fbc57a0bd24c9f
H=ba7e897946282e99ce8fa844d730fda6a06b48ab8a2dfdcd7c545ed4a36d83c9
for panel in df2 plain; do
  skip=""; [ $panel = plain ] || skip="SKIP_TIER2=1"
  the internal benchmark runner run --gpu RTX PRO 6000 box --profile qualify --job-id pro6000-run3-$panel \
    --remote-cmd "CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 CARD=pro6000 PANELS=$panel $skip ROOT=$N bash $N/harness/job2_qualify.sh" \
    --parent-binary $P --candidate-binary $H --cas-root <work>/qwen4-work/local/cas --timeout 2700 --json || exit 1
done
