#!/bin/bash
# Internal run job 3 (PRO 6000): long-context retrieval (16K/64K/~127K x 2 docs x 3 needles) + c=8 32K 900 s soak on the new head
# 96d5198d, README 96gb launcher with --context 132096 --max-running 8 (auto-DFlash2 default path). Same scope as GB10 internal run.
# Lasse (Maxrio9) & Niklas Lenz (Nipale-ai), equal collaborators.
set -euo pipefail
: "${CARD:?}"; export CARD
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
D=$ROOT; H=$D/harness; cd $H
sha256sum -c $D/binaries.sha256
python3 -u $H/longsoak359.py --arm H
for t in retrieval soak; do [ -f $D/longsoak/H/$t.json ] && python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));d.pop("rows",None);d.pop("args",None);print(sys.argv[2],json.dumps(d)[:1500])' $D/longsoak/H/$t.json $t; done
echo LONGSOAK_DONE
