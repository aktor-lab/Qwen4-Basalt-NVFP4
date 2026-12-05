#!/usr/bin/env bash
set -euo pipefail

I="$HOME/item273"
PY="$HOME/item153/venv/bin/python"

builds=$(pgrep -a -f 'nvcc|cc1plus|ninja|cmake|ptxas|cicc' | grep -v pgrep || true)
if [[ -n "$builds" ]]; then
  echo "ABORT: competing CPU build before parity gate: $builds" >&2
  exit 3
fi

echo "=== fast_gate.py --tier 1 --quality-mode exact --parity-first (Item #273 23f161be vs RC2 6278d542) ==="
"$PY" "$I/qwen4/tools/fast_gate.py" \
  --candidate 23f161be6309adb93b10ecdedd867e9d7462713c \
  --track basalt \
  --arch sm_121 \
  --tier 1 \
  --quality-mode exact \
  --parity-first \
  --timeout 1800 \
  --parity-cmd-spec0 "$PY $I/h/parity_exact273.py spec0" \
  --parity-cmd-spec8 "$PY $I/h/parity_exact273.py spec8" \
  --out "$I/fast_gate_tier1.json" | tee "$I/fast_gate_tier1.stdout"

echo "=== Verify neutral opt-out and cross-mode spec8==spec0 ==="
"$PY" - "$I/parity/spec0/summary.json" "$I/parity/spec8/summary.json" "$I/parity/cross_mode.json" <<'PY'
import json, sys
from pathlib import Path

s0 = json.loads(Path(sys.argv[1]).read_text())
s8 = json.loads(Path(sys.argv[2]).read_text())

for d in (s0, s8):
    print(
        d["mode"],
        "cand_vs_rc2:", d["matched_tokens"], "/", d["total_tokens"], "exact=", d["exact_match"],
        "optout_vs_rc2_c8:", d["details"]["neutral_optout_vs_rc2_c8"]["matched_tokens"], "/", d["details"]["neutral_optout_vs_rc2_c8"]["tokens"],
        "q80p_ignored_c1_cand=", {k: v["q80p_ignored"] for k, v in d["details"]["cells"]["c1"]["cand_meta"].items()},
    )
    if not d["exact_match"] or not d["neutral_optout_vs_rc2_c8_exact"]:
        sys.exit(1)

if any(v["q80p_ignored"] for v in s8["details"]["cells"]["c1"]["cand_meta"].values()):
    print("FAIL: q80p_2048=1 was ignored on spec8!", file=sys.stderr)
    sys.exit(1)

cross_matched = sum(1 for a, b in zip(s0["token_ids"], s8["token_ids"]) if a == b)
cross_total = len(s0["token_ids"])
cross_exact = s0["token_ids"] == s8["token_ids"]
cross = {
    "cand_spec8_vs_spec0_matched": cross_matched,
    "cand_spec8_vs_spec0_total": cross_total,
    "cand_spec8_vs_spec0_exact": cross_exact,
    "rc2_spec8_vs_spec0_exact": s0["reference_token_ids"] == s8["reference_token_ids"],
}
Path(sys.argv[3]).write_text(json.dumps(cross, indent=2) + "\n")
print("cross_mode:", json.dumps(cross))
if not cross_exact:
    sys.exit(1)
PY
echo "PARITY_GATE_OK"
