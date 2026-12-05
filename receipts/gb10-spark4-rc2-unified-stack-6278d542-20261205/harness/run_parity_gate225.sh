#!/usr/bin/env bash
set -euo pipefail

I="$HOME/item225"
PY="$HOME/item153/venv/bin/python"
MODEL="$HOME/models/Qwen4-35B-A3B-NVFP4.basalt"
DF2="$HOME/models/RadixArk--Qwen4-35B-A3B-Dflash2"
PROF="$I/src/data/profiles/qwen4exp-40x256.prof"
EXP="a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40"

echo "=== [1] fast_gate.py --tier 1 --quality-mode exact --parity-first (c=1,4,8,16,32 + zero-slot repeat + w1->w8) ==="
"$PY" "$I/qwen4/tools/fast_gate.py" \
  --candidate 6278d54247f615a6103b7b917b87d6d173cfa13d \
  --track basalt \
  --arch sm_121 \
  --tier 1 \
  --quality-mode exact \
  --parity-first \
  --timeout 1800 \
  --parity-cmd-spec0 "$PY $I/h/parity_exact225.py spec0" \
  --parity-cmd-spec8 "$PY $I/h/parity_exact225.py spec8" \
  --out "$I/fast_gate_tier1.json" | tee "$I/fast_gate_tier1.stdout"

echo "=== [2] Cross-mode exact check (spec8 == spec0 on 6278d542) ==="
"$PY" - "$I/parity/spec0/summary.json" "$I/parity/spec8/summary.json" "$I/parity/cross_mode.json" <<'PY'
import json, sys
from pathlib import Path
s0 = json.loads(Path(sys.argv[1]).read_text())
s8 = json.loads(Path(sys.argv[2]).read_text())
eq = s0["token_ids"] == s8["token_ids"]
first = None if eq else next((i for i, (a, b) in enumerate(zip(s0["token_ids"], s8["token_ids"])) if a != b), min(len(s0["token_ids"]), len(s8["token_ids"])))
res = {"spec0_len": len(s0["token_ids"]), "spec8_len": len(s8["token_ids"]), "exact": eq, "first_diff": first}
Path(sys.argv[3]).write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps(res, indent=2))
if not eq:
    sys.exit(1)
PY

echo "=== [3] greedy_identity.py --slots (slot-0 ple_prev leak elimination proof: 4e74c440 vs 6278d542) ==="
SLOTS_TOOL="$I/h/greedy_identity_slots.py"
sed 's/"--batch"/"--max-running"/g' "$HOME/item182/src/tools/greedy_identity.py" > "$SLOTS_TOOL"
ln -sf "$HOME/item182/src/tools/model_file.py" "$I/h/model_file.py"
COMMON=(
  --model "$MODEL"
  --fixtures "$I/src/data/bench"
  --tokens 300
  --
  --kv int8
  --ple-io mapped
  --max-context 8848
  --expert-cache 10240
  --expert-profile "$PROF"
  --vram-elastic
  --adapt-swaps 0
  --peer-adapt-swaps 0
  --suffix-draft 0
  --exp "$EXP"
)

for side in base cand; do
  bin="$I/bin/$side/basalt"
  for mode in spec0 df2; do
    if [[ "$mode" == "spec0" ]]; then
      mflags=(--spec 0)
    else
      mflags=(--spec 8 --dflash2 "$DF2")
    fi
    log="$I/parity/slots_${side}_${mode}.log"
    echo "--- Running greedy_identity --slots ($side $mode) ---"
    set +e
    bash "$I/h/guarded225.sh" "slots_${side}_${mode}" "$PY" "$SLOTS_TOOL" --slots "$bin" "${COMMON[@]}" "${mflags[@]}" > "$log" 2>&1
    rc=$?
    set -e
    echo "rc=$rc"
    cat "$log"
    if [[ "$rc" -eq 2 ]]; then
      echo "ERROR: engine failure in slots_${side}_${mode}" >&2
      exit 2
    fi
  done
done

echo "=== [4] Verify slot-0 leak eliminated on 6278d542 ==="
"$PY" - "$I/parity" <<'PY'
import json, re, sys
from pathlib import Path
p = Path(sys.argv[1])
summary = {}
for side in ("base", "cand"):
    for mode in ("spec0", "df2"):
        txt = (p / f"slots_{side}_{mode}.log").read_text(errors="replace")
        alone_diffs = [ln for ln in txt.splitlines() if "GREEDY DIFFERS:" in ln and " alone " in ln]
        tok0_diffs = [ln for ln in txt.splitlines() if "GREEDY DIFFERS:" in ln and "token 0:" in ln]
        all_diffs = [ln for ln in txt.splitlines() if "GREEDY DIFFERS:" in ln]
        summary[f"{side}_{mode}"] = {
            "total_diffs": len(all_diffs),
            "alone_diffs": len(alone_diffs),
            "tok0_diffs": len(tok0_diffs),
            "alone_diff_lines": alone_diffs,
            "tok0_diff_lines": tok0_diffs,
        }
(p / "slots_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
for mode in ("spec0", "df2"):
    if summary[f"cand_{mode}"]["alone_diffs"] != 0 or summary[f"cand_{mode}"]["tok0_diffs"] != 0:
        print(f"FAIL: cand_{mode} still has alone or tok0 diffs!", file=sys.stderr)
        sys.exit(1)
print("SLOT-0 LEAK ELIMINATION VERIFIED!")
PY
