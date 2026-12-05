#!/usr/bin/env bash
# Item #286 GPU job (DGX Spark #2, lease 25): determinism repeat of spec0 + df2_s8 c=1/c=4 parity sessions.
set -uo pipefail
W=$HOME/qwen4-work/item286
cd $W; rm -rf $W/parity_repeat
$HOME/qwen4-work/item19/venv/bin/python $W/parity-965720.py --bin $HOME/qwen4-cas/f9ed871f93ab4a319907612132646487811bea4bf60b4ba9667e36bd7beb8368/basalt --out-dir $W/parity_repeat --modes spec0,df2_s8 > $W/parity_repeat.log 2>&1
grep -E "vs spec0|OVERALL|FAILED" $W/parity_repeat.log
$HOME/qwen4-work/item19/venv/bin/python - <<'PY'
import json
from pathlib import Path
W = Path.home() / "qwen4-work/item286"
def sl(d, m): r = json.loads((W / d / m / "rows.json").read_text()); return [r["rounds"]["c4"]["slots"][str(i)]["ids"] for i in range(4)], [x["ids"] for x in r["c1_rows"]]
out = {}
for m in ("spec0", "df2_s8"):
    a4, a1 = sl("parity", m); b4, b1 = sl("parity_repeat", m)
    out[m] = {"c1_same_as_run1": a1 == b1, "c4_slots_same_as_run1": [x == y for x, y in zip(a4, b4)]}
(W / "parity_repeat" / "determinism.json").write_text(json.dumps(out, indent=2) + "\n")
print("DETERMINISM", json.dumps(out))
PY
echo REPEAT_DONE
