#!/usr/bin/env bash
set -euo pipefail

I="$HOME/item264"
PY="$HOME/item153/venv/bin/python"

builds=$(pgrep -a -f 'nvcc|cc1plus|ninja|cmake|ptxas|cicc' | grep -v pgrep || true)
if [[ -n "$builds" ]]; then
  echo "ABORT: competing CPU build before parity gate: $builds" >&2
  exit 3
fi

echo "=== fast_gate.py --tier 1 --quality-mode exact --parity-first (Item #264 f8139c09 pair vs baseline) ==="
"$PY" "$I/qwen4/tools/fast_gate.py" \
  --candidate f8139c0964d6ce33706b8f04aff020a3db16ae9d \
  --track basalt \
  --arch sm_121 \
  --tier 1 \
  --quality-mode exact \
  --parity-first \
  --timeout 1800 \
  --parity-cmd-spec0 "$PY $I/h/parity_exact264.py spec0" \
  --parity-cmd-spec8 "$PY $I/h/parity_exact264.py spec8" \
  --out "$I/fast_gate_tier1.json" | tee "$I/fast_gate_tier1.stdout"

echo "=== Verify neutral_vs_parent_c8 ==="
"$PY" - "$I/parity/spec0/summary.json" "$I/parity/spec8/summary.json" <<'PY'
import json, sys
from pathlib import Path
for p in sys.argv[1:]:
    d = json.loads(Path(p).read_text())
    print(d["mode"], "pair_vs_base:", d["matched_tokens"], "/", d["total_tokens"], "exact=", d["exact_match"],
          "neutral_vs_4e74_c8:", d["details"]["neutral_vs_parent_c8"]["matched_tokens"], "/", d["details"]["neutral_vs_parent_c8"]["tokens"],
          "q80p_ignored_c1_pair=", {k: v["q80p_ignored"] for k, v in d["details"]["cells"]["c1"]["pair_meta"].items()})
    if not d["exact_match"] or not d["neutral_vs_parent_c8_exact"]:
        sys.exit(1)
PY
echo "PARITY_GATE_OK"
