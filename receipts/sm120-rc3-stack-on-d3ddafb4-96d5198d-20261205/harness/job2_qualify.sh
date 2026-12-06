#!/bin/bash
# Internal run job 2 (per card): Tier-3 --profile qualify cold ABBA on the README setup, A = public d3ddafb4, B = 96d5198d.
# PANELS env: "df2", "plain" or "df2,plain". After the last panel: analysis + fast_gate Tier 2 (parity rows reused, perf from DF2).
# Pre-built CAS binaries only; no builds. Under memguard.sh. Lasse (Maxrio9) & Niklas Lenz (Nipale-ai), equal collaborators.
set -euo pipefail
: "${CARD:?}"; export CARD
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
D=$ROOT; H=$D/harness; cd $H
PG=$(ps -o pgid= $$ | tr -d ' ')
mkdir -p $D/speed
bash $H/memguard.sh start pid:$PG 4.0 $D/speed/memguard-$PANELS.log $D/speed/memguard.pid 4 2.0
trap 'bash $H/memguard.sh stop $D/speed/memguard.pid' EXIT
sha256sum -c $D/binaries.sha256
python3 -u $H/abba359.py --panels "$PANELS"
python3 $H/analyze359.py | tee $D/speed/analysis.md
if [ -f $D/speed/plain/A2/leg_done.json ] && [ -f $D/speed/df2/A2/leg_done.json ] && [ "${SKIP_TIER2:-0}" != 1 ]; then
  python3 $H/gate359.py perf
  CAS=$(python3 -c 'import cfg359;print(cfg359.cas()["cas_root"])'); CD=$(python3 -c 'import cfg359;print(cfg359.cas()["C"])'); HD=$(python3 -c 'import cfg359;print(cfg359.cas()["H"])')
  C1=$(python3 -c "import json;print(json.load(open('$D/speed/perf_for_gate.json'))['base_8k_c1_tok_s'])")
  C8=$(python3 -c "import json;print(json.load(open('$D/speed/perf_for_gate.json'))['base_8k_c8_tok_s'])")
  set +e
  python3 $H/fast_gate.py --candidate 96d5198d-rc3-sm120-on-d3ddafb4 --track basalt --arch sm_120 --tier 2 --quality-mode exact --parity-first \
    --parity-tokens 3584 --rc-stack --parent-binary "$CAS/$CD" --candidate-binary "$CAS/$HD" --cas-root "$CAS" --timeout 600 \
    --parity-cmd-spec0 "cat $D/parity/spec0_parity.json" --parity-cmd-spec8 "cat $D/parity/spec8_parity.json" \
    --perf-cmd "cat $D/speed/perf_for_gate.json" --champion-c1 "$C1" --champion-c8 "$C8" --max-regression-pct 1.0 \
    --out $D/parity/gate_tier2.json > $D/parity/gate_tier2.log 2>&1
  echo "TIER2_RC=$?"
  set -e
  python3 -c "import json;print('TIER2', json.load(open('$D/parity/gate_tier2.json'))['status'])" || true
fi
echo QUALIFY_DONE_$PANELS
