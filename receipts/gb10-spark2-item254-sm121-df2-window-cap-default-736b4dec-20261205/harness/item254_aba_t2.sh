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

ABA_DIR="$OUT/aba"
CAL_CACHE="$OUT/cal_cache.json"
rm -rf "$ABA_DIR" "$CAL_CACHE"
mkdir -p "$ABA_DIR"

R="$OUT/item254_run_arm.py"
echo "=== Arm A1: parent 6278d542 (default flags) ==="
python3 "$R" --out-dir "$ABA_DIR/A1_parent" --engine-bin "$PARENT_BIN" --engine-label "basalt-rc2-6278d542-default" --cal-cache "$CAL_CACHE" --port 18254

echo "=== Arm B1: candidate 736b4dec (new default) ==="
python3 "$R" --out-dir "$ABA_DIR/B1_cand"   --engine-bin "$CAND_BIN"   --engine-label "basalt-736b4dec-sm121-cap-default" --cal-cache "$CAL_CACHE" --port 18254

echo "=== Arm A2: parent 6278d542 (default flags) ==="
python3 "$R" --out-dir "$ABA_DIR/A2_parent" --engine-bin "$PARENT_BIN" --engine-label "basalt-rc2-6278d542-default" --cal-cache "$CAL_CACHE" --port 18254

echo "=== Aggregating A1->B1->A2 results ==="
python3 "$OUT/item254_aggregate.py" "$ABA_DIR" "$OUT/aba_summary.json" "$OUT/perf_for_gate.json"

BASE_C1="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["base_8k_c1_tok_s"])' "$OUT/perf_for_gate.json")"
BASE_C8="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["base_8k_c8_tok_s"])' "$OUT/perf_for_gate.json")"

echo "=== Item #254 Step 4: fast_gate.py --tier 2 --quality-mode exact --parity-first ==="
python3 "$HOME/qwen4/tools/fast_gate.py" \
  --candidate 736b4dec48bc79e4ab8f7af3b73dd498aadd1dc1 \
  --track basalt \
  --arch sm_121 \
  --tier 2 \
  --quality-mode exact \
  --parity-first \
  --champion-c1 "$BASE_C1" \
  --champion-c8 "$BASE_C8" \
  --max-regression-pct 2.0 \
  --parity-cmd-spec0 "cat $OUT/parity/spec0_parity.json" \
  --parity-cmd-spec8 "cat $OUT/parity/spec8_parity.json" \
  --perf-cmd "cat $OUT/perf_for_gate.json" \
  --parent-binary "$PARENT_BIN" \
  --candidate-binary "$CAND_BIN" \
  --cas-root "$CAS" \
  --out "$OUT/fast_gate_tier2.json"

echo "ITEM254_ABA_T2_COMPLETE"
