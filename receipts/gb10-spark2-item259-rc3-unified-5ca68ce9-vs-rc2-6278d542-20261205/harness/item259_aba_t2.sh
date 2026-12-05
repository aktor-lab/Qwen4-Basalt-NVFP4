#!/usr/bin/env bash
# Item #259 cold A(RC2 6278d542)->B(RC3 5ca68ce9 + df2_nvfp4_head_screen=1)->A, 8K iterate c=1,4,8,16,32,64.
# Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
set -euo pipefail
OUT="$HOME/qwen4-work/item259"
CAS="$HOME/qwen4-cas"
PARENT_BIN="$CAS/f9ed871f93ab4a319907612132646487811bea4bf60b4ba9667e36bd7beb8368/basalt"
CAND_BIN="$CAS/4cb5553f5e448d67bdc214e92fed6e5d2d6bc9096959cd7051645010126bc955/basalt"
A_SRC="$HOME/qwen4-work/wt-item251-6278d542"
B_SRC="$HOME/qwen4-work/wt-item239-rc3-5ca68ce9"
EXP_A="a3b_down_stream_min=65,q80p_2048=1"
EXP_B="a3b_down_stream_min=65,q80p_2048=1,df2_nvfp4_head_screen=1"
test -x "$PARENT_BIN"; test -x "$CAND_BIN"
ABA_DIR="$OUT/aba"; CAL_CACHE="$OUT/cal_cache.json"
rm -rf "$ABA_DIR" "$CAL_CACHE"; mkdir -p "$ABA_DIR"
R="$OUT/item259_run_arm.py"
echo "=== Arm A1: RC2 6278d542 ==="
python3 "$R" --out-dir "$ABA_DIR/A1_parent" --engine-bin "$PARENT_BIN" --engine-label "basalt-rc2-6278d542" --serve-dir "$A_SRC" --exp "$EXP_A" --cal-cache "$CAL_CACHE"
echo "=== Arm B1: RC3 5ca68ce9 + df2_nvfp4_head_screen=1 ==="
python3 "$R" --out-dir "$ABA_DIR/B1_cand" --engine-bin "$CAND_BIN" --engine-label "basalt-rc3-5ca68ce9-screen1" --serve-dir "$B_SRC" --exp "$EXP_B" --cal-cache "$CAL_CACHE"
echo "=== Arm A2: RC2 6278d542 ==="
python3 "$R" --out-dir "$ABA_DIR/A2_parent" --engine-bin "$PARENT_BIN" --engine-label "basalt-rc2-6278d542" --serve-dir "$A_SRC" --exp "$EXP_A" --cal-cache "$CAL_CACHE"
echo "=== Aggregate ==="
python3 "$OUT/item259_aggregate.py" "$ABA_DIR" "$OUT/aba_summary.json" "$OUT/perf_for_gate.json"
BASE_C1="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["base_8k_c1_tok_s"])' "$OUT/perf_for_gate.json")"
BASE_C8="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["base_8k_c8_tok_s"])' "$OUT/perf_for_gate.json")"
echo "=== fast_gate.py --tier 2 --quality-mode exact --parity-first ==="
set +e
python3 "$HOME/qwen4/tools/fast_gate.py" \
  --candidate 5ca68ce9e1684cd159c28747287f95adb00d4ac7 --track basalt --arch sm_121 \
  --tier 2 --quality-mode exact --parity-first \
  --champion-c1 "$BASE_C1" --champion-c8 "$BASE_C8" --max-regression-pct 2.0 \
  --parity-cmd-spec0 "cat $OUT/parity/spec0_parity.json" \
  --parity-cmd-spec8 "cat $OUT/parity/spec8_parity.json" \
  --perf-cmd "cat $OUT/perf_for_gate.json" \
  --parent-binary "$PARENT_BIN" --candidate-binary "$CAND_BIN" --cas-root "$CAS" \
  --out "$OUT/fast_gate_tier2.json"
echo "fast_gate tier2 rc=$?"
echo "ITEM259_ABA_T2_COMPLETE"
