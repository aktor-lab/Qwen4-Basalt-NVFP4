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

CAL_CACHE="$OUT/cal_cache.json"
if [[ -f "$HOME/qwen4-work/item179/cal_cache.json" ]]; then
  cp -f "$HOME/qwen4-work/item179/cal_cache.json" "$CAL_CACHE"
  echo "Seeded $CAL_CACHE from verified GB10 item179 cal_cache.json"
elif [[ -f "$HOME/qwen4-work/item171/cal_cache.json" ]]; then
  cp -f "$HOME/qwen4-work/item171/cal_cache.json" "$CAL_CACHE"
  echo "Seeded $CAL_CACHE from verified GB10 item171 cal_cache.json"
else
  rm -f "$CAL_CACHE"
fi

echo "=== Cold bracketed ABBA DFlash2 (--spec 8 --max-running 32, c=1,4,8,16,32, 8K calibrated, skip prefill) ==="
python3 "$OUT/item186_run_arm.py" --out-dir "$OUT/abba/df2_A1_4e74" --engine-bin "$BASE_BIN" --engine-label "basalt-4e74c440-df2-busy8" --arm-kind base --cal-cache "$CAL_CACHE" --port 18196
python3 "$OUT/item186_run_arm.py" --out-dir "$OUT/abba/df2_B1_55ce" --engine-bin "$CAND_BIN" --engine-label "basalt-55cecfda-df2-dcut"  --arm-kind cand --cal-cache "$CAL_CACHE" --port 18196
python3 "$OUT/item186_run_arm.py" --out-dir "$OUT/abba/df2_B2_55ce" --engine-bin "$CAND_BIN" --engine-label "basalt-55cecfda-df2-dcut"  --arm-kind cand --cal-cache "$CAL_CACHE" --port 18196
python3 "$OUT/item186_run_arm.py" --out-dir "$OUT/abba/df2_A2_4e74" --engine-bin "$BASE_BIN" --engine-label "basalt-4e74c440-df2-busy8" --arm-kind base --cal-cache "$CAL_CACHE" --port 18196

echo "=== Aggregate ABBA & run fast_gate.py --tier 2 --quality-mode exact --parity-first ==="
python3 - "$OUT/abba" "$OUT/abba_summary.json" "$OUT/perf_for_gate.json" <<'PY'
import json, statistics, sys
from pathlib import Path

abba_dir = Path(sys.argv[1])
sum_path = Path(sys.argv[2])
gate_perf_path = Path(sys.argv[3])

arms = ["df2_A1_4e74", "df2_B1_55ce", "df2_B2_55ce", "df2_A2_4e74"]
loaded = {}
for name in arms:
    rec = json.loads((abba_dir / name / "receipt.json").read_text())
    mem = json.loads((abba_dir / name / "mem_stats.json").read_text())
    by_c = {}
    by_wc = {}
    for cell in rec["cells"]:
        c = str(cell["concurrency"])
        by_c.setdefault(c, []).append(cell)
        by_wc[f"{cell['workload']}_c{c}"] = cell
    loaded[name] = {
        "valid_all": all(c.get("valid") for c in rec["cells"]),
        "cal_probe_calls": (rec.get("calibration_cache") or {}).get("probe_calls"),
        "by_c": by_c,
        "by_wc": by_wc,
        "mem": mem,
    }

def metric_for_c(arm_name: str, c_str: str, key: str) -> float:
    vals = [cell[key] for cell in loaded[arm_name]["by_c"][c_str]]
    return statistics.median(vals)

summary = {"arms": {}, "by_concurrency": {}}
for name in arms:
    m = loaded[name]["mem"]
    summary["arms"][name] = {
        "valid_all": loaded[name]["valid_all"],
        "cal_probe_calls": loaded[name]["cal_probe_calls"],
        "elapsed_s": m.get("elapsed_s"),
        "peak_rss_gib": round(m.get("peak_rss_kib", 0) / 1048576.0, 3),
        "min_memavail_gib": round(m.get("min_memavail_kib", 0) / 1048576.0, 3),
        "engine_telemetry": m.get("engine_telemetry"),
    }

for c_str in ["1", "4", "8", "16", "32"]:
    entry = {}
    for metric in ["median_stream_tok_s", "median_agg_tok_s", "median_agg_decode_tok_s", "median_ttft_s"]:
        a1 = metric_for_c("df2_A1_4e74", c_str, metric)
        b1 = metric_for_c("df2_B1_55ce", c_str, metric)
        b2 = metric_for_c("df2_B2_55ce", c_str, metric)
        a2 = metric_for_c("df2_A2_4e74", c_str, metric)
        base_m = (a1 + a2) / 2.0
        cand_m = (b1 + b2) / 2.0
        delta_pct = ((cand_m - base_m) / base_m * 100.0) if base_m > 0 else 0.0
        sep_pos = min(b1, b2) > max(a1, a2)
        sep_neg = max(b1, b2) < min(a1, a2)
        entry[metric] = {
            "A1": round(a1, 3), "B1": round(b1, 3), "B2": round(b2, 3), "A2": round(a2, 3),
            "base_mean": round(base_m, 3), "cand_mean": round(cand_m, 3),
            "delta_pct": round(delta_pct, 2),
            "brackets_separated": sep_pos or sep_neg,
            "direction": "win" if sep_pos else ("loss" if sep_neg else "overlap"),
        }
    per_wl = {}
    for wl in ["code", "structured"]:
        k = f"{wl}_c{c_str}"
        a1 = loaded["df2_A1_4e74"]["by_wc"][k]["median_stream_tok_s"]
        b1 = loaded["df2_B1_55ce"]["by_wc"][k]["median_stream_tok_s"]
        b2 = loaded["df2_B2_55ce"]["by_wc"][k]["median_stream_tok_s"]
        a2 = loaded["df2_A2_4e74"]["by_wc"][k]["median_stream_tok_s"]
        bm, cm = (a1 + a2) / 2.0, (b1 + b2) / 2.0
        per_wl[wl] = {
            "A1": round(a1, 3), "B1": round(b1, 3), "B2": round(b2, 3), "A2": round(a2, 3),
            "base_mean": round(bm, 3), "cand_mean": round(cm, 3),
            "delta_pct": round((cm - bm) / bm * 100.0, 2) if bm > 0 else 0.0,
        }
    entry["per_workload_stream_tok_s"] = per_wl
    summary["by_concurrency"][f"c{c_str}"] = entry

sum_path.write_text(json.dumps(summary, indent=2) + "\n")

c1_cand = summary["by_concurrency"]["c1"]["median_stream_tok_s"]["cand_mean"]
c8_cand = summary["by_concurrency"]["c8"]["median_stream_tok_s"]["cand_mean"]
c1_base = summary["by_concurrency"]["c1"]["median_stream_tok_s"]["base_mean"]
c8_base = summary["by_concurrency"]["c8"]["median_stream_tok_s"]["base_mean"]
gate_perf_path.write_text(json.dumps({
    "8k_c1_tok_s": c1_cand,
    "8k_c8_tok_s": c8_cand,
    "baseline_8k_c1_tok_s": c1_base,
    "baseline_8k_c8_tok_s": c8_base,
}, indent=2) + "\n")
print(json.dumps(summary["by_concurrency"], indent=2))
PY

CHAMP_C1="$(python3 -c 'import json; print(json.load(open("'"$OUT/perf_for_gate.json"'"))["baseline_8k_c1_tok_s"])')"
CHAMP_C8="$(python3 -c 'import json; print(json.load(open("'"$OUT/perf_for_gate.json"'"))["baseline_8k_c8_tok_s"])')"

python3 "$HOME/qwen4/tools/fast_gate.py" \
  --candidate 55cecfda-df2-dcut-sm121 \
  --track basalt \
  --arch sm_121 \
  --tier 2 \
  --quality-mode exact \
  --parity-first \
  --champion-c1 "$CHAMP_C1" \
  --champion-c8 "$CHAMP_C8" \
  --parity-cmd-spec0 "cat $OUT/parity/spec0_parity.json" \
  --parity-cmd-spec8 "cat $OUT/parity/spec8_parity.json" \
  --perf-cmd "cat $OUT/perf_for_gate.json" \
  --out "$OUT/gate_pass.json" || true

echo "STEP4_ABBA_COMPLETE"
