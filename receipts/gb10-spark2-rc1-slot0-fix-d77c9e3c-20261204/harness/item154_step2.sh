#!/usr/bin/env bash
set -euo pipefail

OUT="$HOME/qwen4-work/item154"
BASE_BIN="$HOME/qwen4-cas/481a9b54e5c0b06df821571249537d6879f5d4437a2417e2234757c5c209082d/basalt"
CAND_DIGEST="$(python3 -c 'import json; print(json.load(open("'"$OUT/tier0_d77c9e3c_sm121.json"'"))["binary_sha256"])')"
CAND_BIN="$HOME/qwen4-cas/$CAND_DIGEST/basalt"

echo "BASE_BIN=$BASE_BIN"
echo "CAND_BIN=$CAND_BIN"
test -x "$BASE_BIN"
test -x "$CAND_BIN"

echo "=== Phase 1: Exact parity + slot-0 admission parity (under memguard.sh) ==="
python3 "$OUT/item154_parity.py" \
  --base-bin "$BASE_BIN" \
  --cand-bin "$CAND_BIN" \
  --out-dir "$OUT/parity"

echo "=== Phase 2: fast_gate.py --tier 1 --quality-mode exact --parity-first ==="
python3 "$HOME/qwen4/tools/fast_gate.py" \
  --candidate d77c9e3c4a \
  --track basalt \
  --arch sm_121 \
  --tier 1 \
  --quality-mode exact \
  --parity-first \
  --parity-cmd-spec0 "cat $OUT/parity/spec0_parity.json" \
  --parity-cmd-spec8 "cat $OUT/parity/spec8_parity.json" \
  --out "$OUT/fast_gate_tier1.json"

echo "=== Phase 3: Cold bracketed ABBA speed_receipt.py --profile iterate (A1, B1, B2, A2; skip prefill) ==="
CAL_CACHE="$OUT/cal_cache.json"
rm -f "$CAL_CACHE"

python3 "$OUT/item154_run_arm.py" --out-dir "$OUT/abba/A1_4e74c440" --engine-bin "$BASE_BIN" --engine-label "basalt-rc1-4e74c440" --cal-cache "$CAL_CACHE" --port 18194
python3 "$OUT/item154_run_arm.py" --out-dir "$OUT/abba/B1_d77c9e3c" --engine-bin "$CAND_BIN" --engine-label "basalt-slot0-d77c9e3c" --cal-cache "$CAL_CACHE" --port 18194
python3 "$OUT/item154_run_arm.py" --out-dir "$OUT/abba/B2_d77c9e3c" --engine-bin "$CAND_BIN" --engine-label "basalt-slot0-d77c9e3c" --cal-cache "$CAL_CACHE" --port 18194
python3 "$OUT/item154_run_arm.py" --out-dir "$OUT/abba/A2_4e74c440" --engine-bin "$BASE_BIN" --engine-label "basalt-rc1-4e74c440" --cal-cache "$CAL_CACHE" --port 18194

echo "=== Phase 4: Aggregate ABBA & run fast_gate.py --tier 2 --quality-mode exact --parity-first ==="
python3 - "$OUT/abba" "$OUT/abba_summary.json" "$OUT/perf_for_gate.json" <<'PY'
import json, statistics, sys
from pathlib import Path

abba_dir = Path(sys.argv[1])
sum_path = Path(sys.argv[2])
gate_perf_path = Path(sys.argv[3])

arms = {}
for name in ("A1_4e74c440", "B1_d77c9e3c", "B2_d77c9e3c", "A2_4e74c440"):
    rec = json.loads((abba_dir / name / "receipt.json").read_text())
    mem = json.loads((abba_dir / name / "mem_stats.json").read_text())
    by_c = {}
    for cell in rec["cells"]:
        c = str(cell["concurrency"])
        by_c.setdefault(c, []).append(cell)
    arms[name] = {
        "valid_all": all(c.get("valid") for c in rec["cells"]),
        "cells": rec["cells"],
        "mem": mem,
        "agg_e2e_c1": statistics.mean(c["median_agg_tok_s"] for c in by_c["1"]),
        "agg_decode_c1": statistics.mean(c["median_agg_decode_tok_s"] for c in by_c["1"]),
        "stream_c1": statistics.mean(c["median_stream_tok_s"] for c in by_c["1"]),
        "agg_e2e_c8": statistics.mean(c["median_agg_tok_s"] for c in by_c["8"]),
        "agg_decode_c8": statistics.mean(c["median_agg_decode_tok_s"] for c in by_c["8"]),
        "stream_c8": statistics.mean(c["median_stream_tok_s"] for c in by_c["8"]),
    }

def avg(names, key):
    return round(statistics.mean(arms[n][key] for n in names), 3)

base_names = ["A1_4e74c440", "A2_4e74c440"]
cand_names = ["B1_d77c9e3c", "B2_d77c9e3c"]

summary = {"arms": arms, "comparison": {}}
for metric in ("agg_e2e_c1", "agg_decode_c1", "stream_c1", "agg_e2e_c8", "agg_decode_c8", "stream_c8"):
    b = avg(base_names, metric)
    c = avg(cand_names, metric)
    delta_pct = round(((c - b) / b) * 100.0, 3) if b else 0.0
    summary["comparison"][metric] = {
        "base_4e74c440": b,
        "cand_d77c9e3c": c,
        "delta_pct": delta_pct,
        "base_arms": [round(arms[n][metric], 3) for n in base_names],
        "cand_arms": [round(arms[n][metric], 3) for n in cand_names],
    }

sum_path.write_text(json.dumps(summary, indent=2) + "\n")
gate_perf = {
    "8k_c1_tok_s": summary["comparison"]["agg_decode_c1"]["cand_d77c9e3c"],
    "8k_c8_tok_s": summary["comparison"]["agg_decode_c8"]["cand_d77c9e3c"],
    "base_8k_c1_tok_s": summary["comparison"]["agg_decode_c1"]["base_4e74c440"],
    "base_8k_c8_tok_s": summary["comparison"]["agg_decode_c8"]["base_4e74c440"],
}
gate_perf_path.write_text(json.dumps(gate_perf, indent=2) + "\n")
print(json.dumps(summary["comparison"], indent=2))
PY

BASE_C1="$(python3 -c 'import json; print(json.load(open("'"$OUT/perf_for_gate.json"'"))["base_8k_c1_tok_s"])')"
BASE_C8="$(python3 -c 'import json; print(json.load(open("'"$OUT/perf_for_gate.json"'"))["base_8k_c8_tok_s"])')"

python3 "$HOME/qwen4/tools/fast_gate.py" \
  --candidate d77c9e3c4a \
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
  --out "$OUT/gate_pass.json"

echo "STEP2_COMPLETE"
