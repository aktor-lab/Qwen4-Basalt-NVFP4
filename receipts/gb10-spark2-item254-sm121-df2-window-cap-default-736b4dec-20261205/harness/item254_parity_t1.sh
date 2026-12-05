#!/usr/bin/env bash
set -euo pipefail
OUT="$HOME/qwen4-work/item254"
CAS="$HOME/qwen4-cas"
PARENT_DIGEST="f9ed871f93ab4a319907612132646487811bea4bf60b4ba9667e36bd7beb8368"
CAND_DIGEST="1e374e56b41fe22447b1186e895cd9f11b8b1c803ddd35579385e32cacb91bf8"
PARENT_BIN="$CAS/$PARENT_DIGEST/basalt"
CAND_BIN="$CAS/$CAND_DIGEST/basalt"

test -x "$PARENT_BIN"
test -x "$CAND_BIN"

echo "=== Item #254 Step 3: Exact greedy token-ID parity (c=1,2,4,8) ==="
python3 "$OUT/item254_parity.py" \
  --base-bin "$PARENT_BIN" \
  --cand-bin "$CAND_BIN" \
  --out-dir "$OUT/parity"

echo "=== Item #254 Step 3: fast_gate.py --tier 1 --quality-mode exact --parity-first ==="
python3 "$HOME/qwen4/tools/fast_gate.py" \
  --candidate 736b4dec48bc79e4ab8f7af3b73dd498aadd1dc1 \
  --track basalt \
  --arch sm_121 \
  --tier 1 \
  --quality-mode exact \
  --parity-first \
  --parity-cmd-spec0 "cat $OUT/parity/spec0_parity.json" \
  --parity-cmd-spec8 "cat $OUT/parity/spec8_parity.json" \
  --parent-binary "$PARENT_BIN" \
  --candidate-binary "$CAND_BIN" \
  --cas-root "$CAS" \
  --out "$OUT/fast_gate_tier1.json"

echo "ITEM254_PARITY_T1_PASS"
