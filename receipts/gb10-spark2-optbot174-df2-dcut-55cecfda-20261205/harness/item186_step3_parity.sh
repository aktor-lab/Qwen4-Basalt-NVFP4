#!/usr/bin/env bash
set -euo pipefail

OUT="$HOME/qwen4-work/item186"
BASE_BIN="$HOME/qwen4-cas/481a9b54e5c0b06df821571249537d6879f5d4437a2417e2234757c5c209082d/basalt"
CAND_DIGEST="$(python3 -c 'import json; print(json.load(open("'"$OUT/tier0_55cecfda_sm121.json"'"))["binary_sha256"])')"
CAND_BIN="$HOME/qwen4-cas/$CAND_DIGEST/basalt"

echo "BASE_BIN=$BASE_BIN"
echo "CAND_BIN=$CAND_BIN"
test -x "$BASE_BIN"
test -x "$CAND_BIN"

echo "=== Phase 1: Exact greedy token-ID parity (c=1, c=4, c=8, c=16; spec_0 & spec_8 DFlash2; under memguard.sh) ==="
python3 "$OUT/item186_parity.py" \
  --base-bin "$BASE_BIN" \
  --cand-bin "$CAND_BIN" \
  --out-dir "$OUT/parity"

echo "=== Phase 2: fast_gate.py --tier 1 --quality-mode exact --parity-first ==="
python3 "$HOME/qwen4/tools/fast_gate.py" \
  --candidate 55cecfda-df2-dcut-sm121 \
  --track basalt \
  --arch sm_121 \
  --tier 1 \
  --quality-mode exact \
  --parity-first \
  --parity-cmd-spec0 "cat $OUT/parity/spec0_parity.json" \
  --parity-cmd-spec8 "cat $OUT/parity/spec8_parity.json" \
  --out "$OUT/fast_gate_tier1.json"

echo "STEP3_PARITY_GATE_COMPLETE"
