#!/usr/bin/env bash
# Item #259 (card item239-gb10-rc3-unified-sm121) Tier-1 exact parity on DGX Spark #2 sm_121a.
# Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
set -euo pipefail
OUT="$HOME/qwen4-work/item259"
CAS="$HOME/qwen4-cas"
PARENT_BIN="$CAS/f9ed871f93ab4a319907612132646487811bea4bf60b4ba9667e36bd7beb8368/basalt"
CAND_BIN="$CAS/4cb5553f5e448d67bdc214e92fed6e5d2d6bc9096959cd7051645010126bc955/basalt"
test -x "$PARENT_BIN"; test -x "$CAND_BIN"
sha256sum "$PARENT_BIN" "$CAND_BIN" | tee "$OUT/cas_sha256.txt"
rm -rf "$OUT/parity"
echo "=== Item #259: exact greedy token-ID parity (c=1,2,4,8; spec0 + spec8) ==="
set +e
python3 "$OUT/parity-5161b1.py" --base-bin "$PARENT_BIN" --cand-bin "$CAND_BIN" --out-dir "$OUT/parity"
PRC=$?
set -e
echo "parity rc=$PRC"
echo "=== fast_gate.py --tier 1 --quality-mode exact --parity-first ==="
python3 "$HOME/qwen4/tools/fast_gate.py" \
  --candidate 5ca68ce9e1684cd159c28747287f95adb00d4ac7 --track basalt --arch sm_121 \
  --tier 1 --quality-mode exact --parity-first \
  --parity-cmd-spec0 "cat $OUT/parity/spec0_parity.json" \
  --parity-cmd-spec8 "cat $OUT/parity/spec8_parity.json" \
  --parent-binary "$PARENT_BIN" --candidate-binary "$CAND_BIN" --cas-root "$CAS" \
  --out "$OUT/fast_gate_tier1.json"
test "$PRC" -eq 0
echo "ITEM259_PARITY_T1_PASS"
