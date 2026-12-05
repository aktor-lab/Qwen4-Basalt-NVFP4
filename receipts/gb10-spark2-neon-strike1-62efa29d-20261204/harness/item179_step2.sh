#!/usr/bin/env bash
set -euo pipefail

OUT="$HOME/qwen4-work/item179"
BASE_BIN="$HOME/qwen4-cas/481a9b54e5c0b06df821571249537d6879f5d4437a2417e2234757c5c209082d/basalt"
CAND_DIGEST="$(python3 -c 'import json; print(json.load(open("'"$OUT/tier0_62efa29d_sm121.json"'"))["binary_sha256"])')"
CAND_BIN="$HOME/qwen4-cas/$CAND_DIGEST/basalt"

echo "BASE_BIN=$BASE_BIN"
echo "CAND_BIN=$CAND_BIN"
test -x "$BASE_BIN"
test -x "$CAND_BIN"

echo "=== Phase 1: Exact greedy token-ID parity (c=1, c=4, c=8; spec_0 & spec_8 DFlash2; under memguard.sh) ==="
python3 "$OUT/item179_parity.py" \
  --base-bin "$BASE_BIN" \
  --cand-bin "$CAND_BIN" \
  --out-dir "$OUT/parity"

echo "=== Phase 2: fast_gate.py --tier 1 --quality-mode exact --parity-first ==="
python3 "$HOME/qwen4/tools/fast_gate.py" \
  --candidate 62efa29d-neon-strike1-sm121 \
  --track basalt \
  --arch sm_121 \
  --tier 1 \
  --quality-mode exact \
  --parity-first \
  --parity-cmd-spec0 "cat $OUT/parity/spec0_parity.json" \
  --parity-cmd-spec8 "cat $OUT/parity/spec8_parity.json" \
  --out "$OUT/fast_gate_tier1.json"

echo "=== Phase 3a: Seed prompt calibration cache so all timed ABBA arms have 0 calibration probes ==="
CAL_CACHE="$OUT/cal_cache.json"
if [[ -f "$HOME/qwen4-work/item171/cal_cache.json" ]]; then
  cp -f "$HOME/qwen4-work/item171/cal_cache.json" "$CAL_CACHE"
  echo "Seeded $CAL_CACHE from verified GB10 item171 cal_cache.json"
else
  rm -f "$CAL_CACHE"
fi

echo "=== Phase 3b: Cold bracketed ABBA DFlash2 (--spec 8) speed_receipt.py --profile iterate (skip prefill) ==="
python3 "$OUT/item179_run_arm.py" --out-dir "$OUT/abba/df2_A1_4e74" --engine-bin "$BASE_BIN" --engine-label "basalt-4e74c440-df2" --mode df2 --cal-cache "$CAL_CACHE" --port 18196
python3 "$OUT/item179_run_arm.py" --out-dir "$OUT/abba/df2_B1_62ef" --engine-bin "$CAND_BIN" --engine-label "basalt-62efa29d-df2" --mode df2 --cal-cache "$CAL_CACHE" --port 18196
python3 "$OUT/item179_run_arm.py" --out-dir "$OUT/abba/df2_B2_62ef" --engine-bin "$CAND_BIN" --engine-label "basalt-62efa29d-df2" --mode df2 --cal-cache "$CAL_CACHE" --port 18196
python3 "$OUT/item179_run_arm.py" --out-dir "$OUT/abba/df2_A2_4e74" --engine-bin "$BASE_BIN" --engine-label "basalt-4e74c440-df2" --mode df2 --cal-cache "$CAL_CACHE" --port 18196

echo "=== Phase 3c: Cold bracketed ABBA Plain (--spec 0) speed_receipt.py --profile iterate (skip prefill) ==="
python3 "$OUT/item179_run_arm.py" --out-dir "$OUT/abba/plain_A1_4e74" --engine-bin "$BASE_BIN" --engine-label "basalt-4e74c440-plain" --mode plain --cal-cache "$CAL_CACHE" --port 18196
python3 "$OUT/item179_run_arm.py" --out-dir "$OUT/abba/plain_B1_62ef" --engine-bin "$CAND_BIN" --engine-label "basalt-62efa29d-plain" --mode plain --cal-cache "$CAL_CACHE" --port 18196
python3 "$OUT/item179_run_arm.py" --out-dir "$OUT/abba/plain_B2_62ef" --engine-bin "$CAND_BIN" --engine-label "basalt-62efa29d-plain" --mode plain --cal-cache "$CAL_CACHE" --port 18196
python3 "$OUT/item179_run_arm.py" --out-dir "$OUT/abba/plain_A2_4e74" --engine-bin "$BASE_BIN" --engine-label "basalt-4e74c440-plain" --mode plain --cal-cache "$CAL_CACHE" --port 18196

echo "=== Phase 4: Aggregate DF2 + Plain ABBA & run fast_gate.py --tier 2 --quality-mode exact --parity-first ==="
python3 - "$OUT/abba" "$OUT/abba_summary.json" "$OUT/perf_for_gate.json" <<'PY'
import json, statistics, sys
from pathlib import Path

abba_dir = Path(sys.argv[1])
sum_path = Path(sys.argv[2])
gate_perf_path = Path(sys.argv[3])

def load_arm(name: str) -> dict:
    rec = json.loads((abba_dir / name / "receipt.json").read_text())
    mem = json.loads((abba_dir / name / "mem_stats.json").read_text())
    by_c = {}
    by_wc = {}
    for cell in rec["cells"]:
        c = str(cell["concurrency"])
        by_c.setdefault(c, []).append(cell)
        by_wc[f"{cell['workload']}_c{c}"] = cell
    telem = mem.get("engine_telemetry") or {}
    c1_acc = telem.get("c1_accept") or {}
    c8_acc = telem.get("c8_accept") or {}
    return {
        "valid_all": all(c.get("valid") for c in rec["cells"]),
        "cal_probe_calls": (rec.get("calibration_cache") or {}).get("probe_calls"),
        "cells": rec["cells"],
        "by_wc": by_wc,
        "mem": mem,
        "all_resident_zero_doorbell": telem.get("all_resident_zero_doorbell"),
        "mapped_ple": telem.get("mapped_ple"),
        "peak_rss_gib": round(mem["peak_rss_kib"] / 1048576.0, 3),
        "min_memavail_gib": round(mem["min_memavail_kib"] / 1048576.0, 3),
        "c1_eng_tok_s": c1_acc.get("mean_engine_tok_s"),
        "c1_ms_per_tok": c1_acc.get("mean_ms_per_tok"),
        "c1_tok_per_window": c1_acc.get("mean_tok_per_window"),
        "c1_accept_rate": c1_acc.get("accept_rate"),
        "c1_drafts_accepted": c1_acc.get("total_drafts_accepted"),
        "c1_drafts_offered": c1_acc.get("total_drafts_offered"),
        "c1_ms_per_window": c1_acc.get("mean_ms_per_window"),
        "c8_eng_per_stream_tok_s": c8_acc.get("mean_engine_tok_s"),
        "agg_e2e_c1": statistics.mean(c["median_agg_tok_s"] for c in by_c["1"]),
        "agg_decode_c1": statistics.mean(c["median_agg_decode_tok_s"] for c in by_c["1"]),
        "stream_c1": statistics.mean(c["median_stream_tok_s"] for c in by_c["1"]),
        "code_c1_decode": by_wc["code_c1"]["median_stream_tok_s"],
        "code_c1_e2e": by_wc["code_c1"]["median_agg_tok_s"],
        "struct_c1_decode": by_wc["structured_c1"]["median_stream_tok_s"],
        "struct_c1_e2e": by_wc["structured_c1"]["median_agg_tok_s"],
        "agg_e2e_c8": statistics.mean(c["median_agg_tok_s"] for c in by_c["8"]),
        "agg_decode_c8": statistics.mean(c["median_agg_decode_tok_s"] for c in by_c["8"]),
        "stream_c8": statistics.mean(c["median_stream_tok_s"] for c in by_c["8"]),
        "code_c8_e2e": by_wc["code_c8"]["median_agg_tok_s"],
        "code_c8_stream": by_wc["code_c8"]["median_stream_tok_s"],
        "struct_c8_e2e": by_wc["structured_c8"]["median_agg_tok_s"],
        "struct_c8_stream": by_wc["structured_c8"]["median_stream_tok_s"],
    }

def compare_group(base_names: list[str], cand_names: list[str]) -> dict:
    arms = {n: load_arm(n) for n in base_names + cand_names}
    metrics = (
        "stream_c1", "agg_decode_c1", "agg_e2e_c1", "c1_eng_tok_s", "c1_ms_per_tok",
        "code_c1_decode", "code_c1_e2e", "struct_c1_decode", "struct_c1_e2e",
        "agg_e2e_c8", "stream_c8", "c8_eng_per_stream_tok_s",
        "code_c8_e2e", "code_c8_stream", "struct_c8_e2e", "struct_c8_stream",
        "c1_tok_per_window", "c1_accept_rate", "c1_ms_per_window",
        "peak_rss_gib", "min_memavail_gib",
    )
    comp = {}
    for metric in metrics:
        bvals = [arms[n].get(metric) for n in base_names if arms[n].get(metric) is not None]
        cvals = [arms[n].get(metric) for n in cand_names if arms[n].get(metric) is not None]
        b = round(statistics.mean(bvals), 4) if bvals else None
        c = round(statistics.mean(cvals), 4) if cvals else None
        b_max = round(max(bvals), 4) if bvals else None
        delta_pct = round(((c - b) / b) * 100.0, 3) if (b and c is not None) else None
        delta_vs_max_pct = round(((c - b_max) / b_max) * 100.0, 3) if (b_max and c is not None) else None
        delta_abs = round(c - b, 4) if (b is not None and c is not None) else None
        comp[metric] = {
            "base_4e74": b,
            "cand_62ef": c,
            "delta_abs": delta_abs,
            "delta_pct_vs_mean": delta_pct,
            "delta_pct_vs_max_ctrl": delta_vs_max_pct,
            "base_arms": bvals,
            "cand_arms": cvals,
        }
    return {"arms": arms, "comparison": comp}

summary = {
    "df2": compare_group(["df2_A1_4e74", "df2_A2_4e74"], ["df2_B1_62ef", "df2_B2_62ef"]),
    "plain": compare_group(["plain_A1_4e74", "plain_A2_4e74"], ["plain_B1_62ef", "plain_B2_62ef"]),
}
sum_path.write_text(json.dumps(summary, indent=2) + "\n")

gate_perf = {
    "8k_c1_tok_s": summary["df2"]["comparison"]["stream_c1"]["cand_62ef"],
    "8k_c8_tok_s": summary["df2"]["comparison"]["agg_e2e_c8"]["cand_62ef"],
    "base_8k_c1_tok_s": summary["df2"]["comparison"]["stream_c1"]["base_4e74"],
    "base_8k_c8_tok_s": summary["df2"]["comparison"]["agg_e2e_c8"]["base_4e74"],
    "plain_8k_c1_tok_s": summary["plain"]["comparison"]["stream_c1"]["cand_62ef"],
    "plain_base_8k_c1_tok_s": summary["plain"]["comparison"]["stream_c1"]["base_4e74"],
    "plain_8k_c8_tok_s": summary["plain"]["comparison"]["agg_e2e_c8"]["cand_62ef"],
    "plain_base_8k_c8_tok_s": summary["plain"]["comparison"]["agg_e2e_c8"]["base_4e74"],
}
gate_perf_path.write_text(json.dumps(gate_perf, indent=2) + "\n")
print("=== DF2 COMPARISON ===")
print(json.dumps(summary["df2"]["comparison"], indent=2))
print("=== PLAIN COMPARISON ===")
print(json.dumps(summary["plain"]["comparison"], indent=2))
PY

BASE_C1="$(python3 -c 'import json; print(json.load(open("'"$OUT/perf_for_gate.json"'"))["base_8k_c1_tok_s"])')"
BASE_C8="$(python3 -c 'import json; print(json.load(open("'"$OUT/perf_for_gate.json"'"))["base_8k_c8_tok_s"])')"

python3 "$HOME/qwen4/tools/fast_gate.py" \
  --candidate 62efa29d-neon-strike1-sm121 \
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
