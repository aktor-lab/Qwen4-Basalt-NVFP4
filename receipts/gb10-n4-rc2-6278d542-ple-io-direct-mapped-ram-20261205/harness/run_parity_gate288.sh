#!/usr/bin/env bash
set -euo pipefail
I="$HOME/item288"
PY="$HOME/item153/venv/bin/python"
builds=$(pgrep -a -f 'nvcc|cc1plus|ninja|cmake|ptxas|cicc' | grep -v pgrep || true)
if [[ -n "$builds" ]]; then echo "ABORT: competing CPU build before parity gate: $builds" >&2; exit 3; fi
echo "=== fast_gate.py --tier 1 --quality-mode exact --parity-first (Item #288 --ple-io mapped/ram vs direct on RC2 6278d542) ==="
"$PY" "$I/qwen4/tools/fast_gate.py" \
  --candidate 6278d54247f615a6103b7b917b87d6d173cfa13d \
  --track basalt --arch sm_121 --tier 1 --quality-mode exact --parity-first --timeout 3600 \
  --parity-cmd-spec0 "$PY $I/h/parity_exact288.py spec0" \
  --parity-cmd-spec8 "$PY $I/h/parity_exact288.py spec8" \
  --out "$I/fast_gate_tier1.json" > "$I/fast_gate_tier1.stdout" 2>&1 || { tail -c 2000 "$I/fast_gate_tier1.stdout"; exit 1; }
tail -c 1500 "$I/fast_gate_tier1.stdout"; echo
"$PY" - "$I/parity/spec0/summary.json" "$I/parity/spec8/summary.json" "$I/parity/cross_mode.json" <<'PY'
import json, sys
from pathlib import Path
s0 = json.loads(Path(sys.argv[1]).read_text()); s8 = json.loads(Path(sys.argv[2]).read_text())
ok = True
for d in (s0, s8):
    print(d["mode"], "matched", d["matched_tokens"], "/", d["total_tokens"], "exact=", d["exact_match"], json.dumps(d["per_arm_vs_direct"]))
    ok &= d["exact_match"]
cross = {"direct_spec8_vs_spec0_exact": s0["direct_token_ids"] == s8["direct_token_ids"],
         "direct_spec8_vs_spec0_matched": sum(1 for a, b in zip(s0["direct_token_ids"], s8["direct_token_ids"]) if a == b),
         "direct_total": len(s0["direct_token_ids"]),
         "cand_spec8_vs_spec0_exact": s0["token_ids"] == s8["token_ids"]}
Path(sys.argv[3]).write_text(json.dumps(cross, indent=2) + "\n")
print("cross_mode:", json.dumps(cross))
sys.exit(0 if ok else 1)
PY
echo "PARITY_GATE_OK"
