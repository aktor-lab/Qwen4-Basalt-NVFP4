#!/bin/bash
# Internal run job 1 (per card): compact exact parity, 3 binaries x 5 modes (spec0/spec8/df2rel/df2nvfp4/default), c=1/4/8 incl.
# bgen8, 64 tok/row, then fast_gate Tier 1 (--quality-mode exact --parity-first --rc-stack), control C = d3ddafb4+d72817f5 vs
# candidate H = 96d5198d. Pre-built CAS binaries only; no builds. Under memguard.sh.
# Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators.
set -euo pipefail
: "${CARD:?}"; export CARD
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
D=$ROOT
H=$D/harness; cd $H
PG=$(ps -o pgid= $$ | tr -d ' ')
bash $H/memguard.sh start pid:$PG 4.0 $D/parity/memguard.log $D/parity/memguard.pid 4 2.0
trap 'bash $H/memguard.sh stop $D/parity/memguard.pid' EXIT
sha256sum -c $D/binaries.sha256
sha256sum -c $D/pack_profile.sha256
nvidia-smi -i 0 --query-gpu=name,driver_version,power.limit,power.default_limit,clocks.max.sm,persistence_mode --format=csv > $D/host_env.txt
python3 -u $H/parity359.py | tee -a $D/parity/parity.log
CAS=$(python3 -c 'import cfg359;print(cfg359.cas()["cas_root"])'); CD=$(python3 -c 'import cfg359;print(cfg359.cas()["C"])'); HD=$(python3 -c 'import cfg359;print(cfg359.cas()["H"])')
set +e
python3 $H/fast_gate.py --candidate 96d5198d-rc3-sm120-on-d3ddafb4 --track basalt --arch sm_120 --tier 1 --quality-mode exact --parity-first \
  --parity-tokens 3584 --rc-stack --parent-binary "$CAS/$CD" --candidate-binary "$CAS/$HD" --cas-root "$CAS" --timeout 600 \
  --parity-cmd-spec0 "cat $D/parity/spec0_parity.json" --parity-cmd-spec8 "cat $D/parity/spec8_parity.json" \
  --out $D/parity/gate_tier1.json > $D/parity/gate_tier1.log 2>&1
echo "TIER1_RC=$?"
set -e
python3 $H/gate359.py pass
echo PARITY_DONE
