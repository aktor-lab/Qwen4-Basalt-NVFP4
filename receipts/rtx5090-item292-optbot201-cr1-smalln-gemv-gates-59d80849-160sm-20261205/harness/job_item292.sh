#!/usr/bin/env bash
# Item #292 (card 003-optbot201-cr1-smalln-gemv-gates-160sm-screen) on system-a (RTX 5090, 170 SMs), lease_epoch 52.
# CR-1 59d80849 per-lever exact iterate screen: Tier-1 parity -> per-lever ABBA (spec8, spec0) -> Tier-2 -> nsys proof.
# Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai). Zero builds; container-built CAS binaries.
set -euo pipefail
W=/home/lasse/qwen4-work/item292-cr1-160sm-59d80849
CAS=/home/lasse/.cache/qwen4-cas
PD=${PARENT_DIGEST:?}
CD=${CAND_DIGEST:?}
cd "$W"
mkdir -p parity speed nsys
[ -d fixtures ] || cp -r /home/lasse/qwen4-work/item263-df2-window-cap-736b4dec/fixtures fixtures
[ -f speed/cal_cache.json ] || cp /home/lasse/qwen4-work/item282-cap16-highc-736b4dec/speed/cal_cache.json speed/cal_cache.json
printf '{"parent": "%s", "cand": "%s"}\n' "$CAS/$PD/basalt" "$CAS/$CD/basalt" > bins.json
sha256sum "$CAS/$PD/basalt" "$CAS/$CD/basalt" | tee binaries.sha256
grep -q "^$PD " binaries.sha256 && grep -q "^$CD " binaries.sha256
nvidia-smi --query-gpu=name,driver_version,power.limit,power.default_limit,clocks.max.sm,persistence_mode,multiprocessor_count --format=csv 2>/dev/null | tee host_env.txt \
  || nvidia-smi --query-gpu=name,driver_version,power.limit,power.default_limit,clocks.max.sm,persistence_mode --format=csv | tee host_env.txt
"$CAS/$CD/basalt" --version 2>&1 | head -3 || true
TC=(--parent-binary "$CAS/$PD" --candidate-binary "$CAS/$CD" --cas-root "$CAS")
echo "=== [1/5] fast_gate Tier-1 exact --parity-first per arm (spec0 + DF2 spec8; c=1 x5, c=4/8/4/8 slot reuse) ==="
ALL=PASS
for arm in B1 B2 B12 P; do
  set +e
  python3 harness/fast_gate.py --candidate 59d80849-cr1-$arm --track basalt --arch sm_120 --tier 1 --quality-mode exact --parity-first \
    --timeout 5400 "${TC[@]}" \
    --parity-cmd-spec0 "python3 $W/harness/parity_item292.py spec0 >> $W/parity/spec0.log && cat $W/parity/${arm}_spec0_parity.json" \
    --parity-cmd-spec8 "python3 $W/harness/parity_item292.py spec8 >> $W/parity/spec8.log && cat $W/parity/${arm}_spec8_parity.json" \
    --out parity/gate_tier1_$arm.json > parity/gate_tier1_$arm.log 2>&1
  set -e
  s=$(python3 -c "import json;print(json.load(open('parity/gate_tier1_$arm.json'))['status'])" 2>/dev/null || echo MISSING)
  echo "tier1 $arm $s"; [ "$s" = PASS ] || ALL=FAIL
done
tail -2 parity/spec0.log parity/spec8.log || true
python3 -c "
import json,sys
arms=['B1','B2','B12','P']; g={a: json.load(open(f'parity/gate_tier1_{a}.json'))['status'] for a in arms}
st='PASS' if all(v=='PASS' for v in g.values()) else 'FAIL'
json.dump({'status': st, 'per_arm': g, 'note': 'aggregate of fast_gate Tier-1 exact --parity-first per arm vs A_base'}, open('parity/gate_pass.json','w'), indent=1)
print('tier1 aggregate', st)"
[ "$ALL" = PASS ] || { echo "PARITY_FAIL: stopping before ABBA"; exit 3; }
echo "=== [2/5] per-lever cold ABBA A,B1,B2,B12,B12,B2,B1,A x (spec8, spec0), c=1,4,8 x prose,code,conv,structured ==="
python3 harness/abba_item292.py
echo "=== [3/5] analysis ==="
python3 harness/analyze_item292.py > speed/analysis.json
python3 -c "
import json; a=json.load(open('speed/analysis.json'))
for k,v in a['gate'].items(): print(k, v['verdict'], 'violations', len(v['violations']), 'wins', len(v['wins']))"
echo "=== [4/5] fast_gate Tier-2 exact --parity-first per arm x mode (parity rows reused, perf from ABBA) ==="
for arm in B1 B2 B12; do
  for panel in spec0 spec8; do
    python3 harness/perf_for_gate_item292.py speed/analysis.json $arm $panel > speed/perf_for_gate_${arm}_${panel}.json
    C1=$(python3 -c "import json;print(json.load(open('speed/perf_for_gate_${arm}_${panel}.json'))['base_8k_c1_tok_s'])")
    C8=$(python3 -c "import json;print(json.load(open('speed/perf_for_gate_${arm}_${panel}.json'))['base_8k_c8_tok_s'])")
    set +e
    python3 harness/fast_gate.py --candidate 59d80849-cr1-$arm-$panel --track basalt --arch sm_120 --tier 2 --quality-mode exact --parity-first \
      --timeout 600 "${TC[@]}" --champion-c1 "$C1" --champion-c8 "$C8" --max-regression-pct 1.0 \
      --perf-cmd "cat $W/speed/perf_for_gate_${arm}_${panel}.json" \
      --parity-cmd-spec0 "cat $W/parity/${arm}_spec0_parity.json" --parity-cmd-spec8 "cat $W/parity/${arm}_spec8_parity.json" \
      --out parity/gate_tier2_${arm}_${panel}.json > parity/gate_tier2_${arm}_${panel}.log 2>&1
    set -e
    echo "tier2 $arm $panel $(python3 -c "import json;print(json.load(open('parity/gate_tier2_${arm}_${panel}.json'))['status'])" 2>/dev/null || echo MISSING)"
  done
done
echo "=== [5/5] nsys kernel-launch proof (A, B1, B2, B12 x spec0, spec8) ==="
set +e
python3 harness/nsys_item292.py > nsys/nsys.log 2>&1; echo "NSYS_RC=$?"
set -e
tail -30 nsys/nsys.log
echo ITEM292_DONE
