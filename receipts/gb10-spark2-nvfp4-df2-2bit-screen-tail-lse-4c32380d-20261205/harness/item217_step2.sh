#!/usr/bin/env bash
set -euo pipefail

OUT="$HOME/qwen4-work/item217"
RC1_BIN="$HOME/qwen4-cas/481a9b54e5c0b06df821571249537d6879f5d4437a2417e2234757c5c209082d/basalt"
PREV_BIN="$HOME/qwen4-cas/e1278a7463f50c4faa14def199f077f3378c842ffe8e3a011731931d08599a13/basalt"
CAND_DIGEST="$(python3 -c 'import json; print(json.load(open("'"$OUT/tier0_4c32380d_sm121.json"'"))["binary_sha256"])')"
CAND_BIN="$HOME/qwen4-cas/$CAND_DIGEST/basalt"

echo "RC1_BIN=$RC1_BIN"
echo "PREV_BIN=$PREV_BIN"
echo "CAND_BIN=$CAND_BIN"
test -x "$RC1_BIN"
test -x "$PREV_BIN"
test -x "$CAND_BIN"

echo "=== Phase 1: Exact greedy token-ID parity (c=1, c=4, c=8; spec_0 & spec_8 DFlash2; under memguard.sh) ==="
python3 "$OUT/item217_parity.py" \
  --base-bin "$RC1_BIN" \
  --cand-bin "$CAND_BIN" \
  --out-dir "$OUT/parity"

echo "=== Phase 2: fast_gate.py --tier 1 --quality-mode exact --parity-first ==="
python3 "$HOME/qwen4/tools/fast_gate.py" \
  --candidate 4c32380d-df2-screen1-tail-lse \
  --track basalt \
  --arch sm_121 \
  --tier 1 \
  --quality-mode exact \
  --parity-first \
  --parity-cmd-spec0 "cat $OUT/parity/spec0_parity.json" \
  --parity-cmd-spec8 "cat $OUT/parity/spec8_parity.json" \
  --out "$OUT/fast_gate_tier1.json"

echo "=== Phase 3: Cold bracketed ABBA + 02399f7b screen=1 check (speed_receipt.py --profile iterate, skip prefill) ==="
CAL_CACHE="$OUT/cal_cache.json"
rm -f "$CAL_CACHE"

python3 "$OUT/item217_run_arm.py" --out-dir "$OUT/abba/A1_screen0" --engine-bin "$CAND_BIN" --engine-label "basalt-4c32380d-screen0" --screen 0 --cal-cache "$CAL_CACHE" --port 18195
python3 "$OUT/item217_run_arm.py" --out-dir "$OUT/abba/B1_screen1" --engine-bin "$CAND_BIN" --engine-label "basalt-4c32380d-screen1-tail-lse" --screen 1 --cal-cache "$CAL_CACHE" --port 18195
python3 "$OUT/item217_run_arm.py" --out-dir "$OUT/abba/B2_screen1" --engine-bin "$CAND_BIN" --engine-label "basalt-4c32380d-screen1-tail-lse" --screen 1 --cal-cache "$CAL_CACHE" --port 18195
python3 "$OUT/item217_run_arm.py" --out-dir "$OUT/abba/A2_screen0" --engine-bin "$CAND_BIN" --engine-label "basalt-4c32380d-screen0" --screen 0 --cal-cache "$CAL_CACHE" --port 18195
python3 "$OUT/item217_run_arm.py" --out-dir "$OUT/abba/C1_02399f7b_screen1" --engine-bin "$PREV_BIN" --engine-label "basalt-02399f7b-screen1-notail" --screen 1 --cal-cache "$CAL_CACHE" --port 18195

echo "=== Phase 4: Aggregate ABBA & run fast_gate.py --tier 2 --quality-mode exact --parity-first ==="
python3 - "$OUT/abba" "$OUT/abba_summary.json" "$OUT/perf_for_gate.json" <<'PY'
import json, statistics, sys
from pathlib import Path

abba_dir = Path(sys.argv[1])
sum_path = Path(sys.argv[2])
gate_perf_path = Path(sys.argv[3])

arms = {}
for name in ("A1_screen0", "B1_screen1", "B2_screen1", "A2_screen0", "C1_02399f7b_screen1"):
    rec = json.loads((abba_dir / name / "receipt.json").read_text())
    mem = json.loads((abba_dir / name / "mem_stats.json").read_text())
    by_c = {}
    for cell in rec["cells"]:
        c = str(cell["concurrency"])
        by_c.setdefault(c, []).append(cell)
    telem = mem.get("engine_telemetry") or {}
    c1_acc = telem.get("c1_accept") or {}
    arms[name] = {
        "valid_all": all(c.get("valid") for c in rec["cells"]),
        "cells": rec["cells"],
        "mem": mem,
        "drafter_head_mode": telem.get("drafter_head_mode"),
        "drafter_total_mib": telem.get("drafter_total_mib"),
        "peak_rss_gib": round(mem["peak_rss_kib"] / 1048576.0, 3),
        "min_memavail_gib": round(mem["min_memavail_kib"] / 1048576.0, 3),
        "c1_engine_gen_tps": c1_acc.get("mean_gen_tps"),
        "c1_tok_per_window": c1_acc.get("mean_tok_per_window"),
        "c1_acc_per_window": c1_acc.get("mean_accepted_per_window"),
        "c1_off_per_window": c1_acc.get("mean_offered_per_window"),
        "c1_accept_rate": c1_acc.get("accept_rate"),
        "c1_drafts_accepted": c1_acc.get("total_drafts_accepted"),
        "c1_drafts_offered": c1_acc.get("total_drafts_offered"),
        "c1_ms_per_window": c1_acc.get("mean_ms_per_window"),
        "agg_e2e_c1": statistics.mean(c["median_agg_tok_s"] for c in by_c["1"]),
        "agg_decode_c1": statistics.mean(c["median_agg_decode_tok_s"] for c in by_c["1"]),
        "stream_c1": statistics.mean(c["median_stream_tok_s"] for c in by_c["1"]),
        "agg_e2e_c8": statistics.mean(c["median_agg_tok_s"] for c in by_c["8"]),
        "agg_decode_c8": statistics.mean(c["median_agg_decode_tok_s"] for c in by_c["8"]),
        "stream_c8": statistics.mean(c["median_stream_tok_s"] for c in by_c["8"]),
    }

def avg(names, key):
    vals = [arms[n][key] for n in names if arms[n].get(key) is not None]
    return round(statistics.mean(vals), 4) if vals else None

base_names = ["A1_screen0", "A2_screen0"]
cand_names = ["B1_screen1", "B2_screen1"]
prev_names = ["C1_02399f7b_screen1"]

summary = {"arms": arms, "comparison_vs_screen0": {}, "comparison_vs_02399f7b_screen1": {}}
metrics = (
    "agg_e2e_c1", "agg_decode_c1", "stream_c1", "c1_engine_gen_tps",
    "agg_e2e_c8", "agg_decode_c8", "stream_c8",
    "c1_tok_per_window", "c1_acc_per_window", "c1_off_per_window",
    "c1_accept_rate", "c1_drafts_accepted", "c1_drafts_offered", "c1_ms_per_window",
    "drafter_total_mib", "peak_rss_gib", "min_memavail_gib",
)
for metric in metrics:
    b = avg(base_names, metric)
    c = avg(cand_names, metric)
    p = avg(prev_names, metric)
    summary["comparison_vs_screen0"][metric] = {
        "screen0": b,
        "screen1_tail_lse": c,
        "delta_abs": round(c - b, 4) if (b is not None and c is not None) else None,
        "delta_pct": round(((c - b) / b) * 100.0, 3) if (b and c is not None) else None,
        "screen0_arms": [arms[n].get(metric) for n in base_names],
        "screen1_arms": [arms[n].get(metric) for n in cand_names],
    }
    summary["comparison_vs_02399f7b_screen1"][metric] = {
        "prev_02399f7b_screen1": p,
        "screen1_tail_lse": c,
        "delta_abs": round(c - p, 4) if (p is not None and c is not None) else None,
        "delta_pct": round(((c - p) / p) * 100.0, 3) if (p and c is not None) else None,
    }

sum_path.write_text(json.dumps(summary, indent=2) + "\n")
gate_perf = {
    "8k_c1_tok_s": summary["comparison_vs_screen0"]["agg_decode_c1"]["screen1_tail_lse"],
    "8k_c8_tok_s": summary["comparison_vs_screen0"]["agg_e2e_c8"]["screen1_tail_lse"],
    "base_8k_c1_tok_s": summary["comparison_vs_screen0"]["agg_decode_c1"]["screen0"],
    "base_8k_c8_tok_s": summary["comparison_vs_screen0"]["agg_e2e_c8"]["screen0"],
}
gate_perf_path.write_text(json.dumps(gate_perf, indent=2) + "\n")
print("=== vs screen=0 ===")
print(json.dumps(summary["comparison_vs_screen0"], indent=2))
print("=== vs 02399f7b screen=1 ===")
print(json.dumps(summary["comparison_vs_02399f7b_screen1"], indent=2))
PY

BASE_C1="$(python3 -c 'import json; print(json.load(open("'"$OUT/perf_for_gate.json"'"))["base_8k_c1_tok_s"])')"
BASE_C8="$(python3 -c 'import json; print(json.load(open("'"$OUT/perf_for_gate.json"'"))["base_8k_c8_tok_s"])')"

python3 "$HOME/qwen4/tools/fast_gate.py" \
  --candidate 4c32380d-df2-screen1-tail-lse \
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
