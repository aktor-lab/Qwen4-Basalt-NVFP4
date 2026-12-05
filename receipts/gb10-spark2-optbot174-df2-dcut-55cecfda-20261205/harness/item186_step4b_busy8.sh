#!/usr/bin/env bash
set -euo pipefail

OUT="$HOME/qwen4-work/item186"
BASE_BIN="$HOME/qwen4-cas/481a9b54e5c0b06df821571249537d6879f5d4437a2417e2234757c5c209082d/basalt"
CAND_DIGEST="$(python3 -c 'import json; print(json.load(open("'"$OUT/tier0_55cecfda_sm121.json"'"))["binary_sha256"])')"
CAND_BIN="$HOME/qwen4-cas/$CAND_DIGEST/basalt"
CAL_CACHE="$OUT/cal_cache.json"

echo "=== Step 4b-1: Exact parity spot-check for df2_busy_slots=8,df2_dcut=1 at c=4, c=8, c=16 ==="
python3 - "$CAND_BIN" "$OUT/parity" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "qwen4-work/item186"))
import item186_parity as p

cand_bin = sys.argv[1]
out_root = Path(sys.argv[2])
bench_dir = p.SRC / "data/bench"
conv = p.load_ids(bench_dir / "conv.ids")
struct = p.load_ids(bench_dir / "struct.ids")
prose = p.load_ids(bench_dir / "prose.ids")
prefill = p.load_ids(bench_dir / "prefill.ids")

fixtures = [
    ("f0_8k", ",".join(prefill[:8192])),
    ("f1_conv", ",".join(conv)),
    ("f2_struct", ",".join(struct)),
    ("f3_prose", ",".join(prose)),
]
for idx in range(4, 16):
    start = 8192 + (idx - 4) * 256
    fixtures.append((f"f{idx}_slice{idx - 3}", ",".join(prefill[start : start + 256])))

exp_busy8 = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40,df2_dcut=1"
mode_s8 = ["--spec", "8", "--dflash2", p.DRAFTER]

def flat(d, rname, n):
    return [tok for i in range(n) for tok in d["rounds"][rname]["slots"][str(i)]["ids"]]

results = {}
all_ok = True
for n, tag in [(4, "c4"), (8, "c8"), (16, "c16")]:
    batch = [(i, fixtures[i][0], fixtures[i][1]) for i in range(n)]
    cand = p.run_bgen_session(f"{tag}_cand_busy8_55ce_spec8", cand_bin, n, exp_busy8, mode_s8, [(tag, batch)], 128, out_root)
    base_s0 = json.loads((out_root / f"{tag}_base_4e74_spec0/rows.json").read_text())
    base_s8 = json.loads((out_root / f"{tag}_base_4e74_spec8/rows.json").read_text())
    c_ids = flat(cand, tag, n)
    b0_ids = flat(base_s0, tag, n)
    b8_ids = flat(base_s8, tag, n)
    ok = (c_ids == b0_ids) and (c_ids == b8_ids)
    all_ok = all_ok and ok
    results[tag] = {
        "exact_vs_base_spec0": c_ids == b0_ids,
        "exact_vs_base_spec8": c_ids == b8_ids,
        "tokens": len(c_ids),
        "engine_meta": cand["engine_meta"],
    }

rep = {"schema": "item186-parity-busy8/1", "overall_pass": all_ok, "results": results}
(out_root / "parity_busy8_summary.json").write_text(json.dumps(rep, indent=2) + "\n")
print(json.dumps(rep, indent=2), flush=True)
if not all_ok:
    sys.exit(1)
PY

echo "=== Step 4b-2: Follow-up cold ABBA (A2 -> C1 -> C2 -> A3) with df2_busy_slots=8,df2_dcut=1 ==="
python3 "$OUT/item186_run_arm.py" --out-dir "$OUT/abba/df2_C1_55ce_busy8" --engine-bin "$CAND_BIN" --engine-label "basalt-55cecfda-df2-dcut-busy8" --arm-kind cand_busy8 --cal-cache "$CAL_CACHE" --port 18196
python3 "$OUT/item186_run_arm.py" --out-dir "$OUT/abba/df2_C2_55ce_busy8" --engine-bin "$CAND_BIN" --engine-label "basalt-55cecfda-df2-dcut-busy8" --arm-kind cand_busy8 --cal-cache "$CAL_CACHE" --port 18196
python3 "$OUT/item186_run_arm.py" --out-dir "$OUT/abba/df2_A3_4e74"       --engine-bin "$BASE_BIN" --engine-label "basalt-4e74c440-df2-busy8"      --arm-kind base       --cal-cache "$CAL_CACHE" --port 18196

echo "=== Step 4b-3: Aggregate A2/C1/C2/A3 ABBA + per-arm engine telemetry + fast_gate --tier 2 ==="
python3 - "$OUT/abba" "$OUT/abba_busy8_summary.json" "$OUT/perf_busy8_for_gate.json" "$OUT/abba_all_engine_telemetry.json" <<'PY'
import json, re, statistics, sys
from pathlib import Path

abba_dir = Path(sys.argv[1])
sum_path = Path(sys.argv[2])
gate_perf_path = Path(sys.argv[3])
telem_path = Path(sys.argv[4])

arms = ["df2_A2_4e74", "df2_C1_55ce_busy8", "df2_C2_55ce_busy8", "df2_A3_4e74"]
loaded = {}
for name in arms:
    rec = json.loads((abba_dir / name / "receipt.json").read_text())
    mem = json.loads((abba_dir / name / "mem_stats.json").read_text())
    by_c, by_wc = {}, {}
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
    return statistics.median([cell[key] for cell in loaded[arm_name]["by_c"][c_str]])

summary = {"arms": {}, "by_concurrency": {}}
for name in arms:
    m = loaded[name]["mem"]
    summary["arms"][name] = {
        "valid_all": loaded[name]["valid_all"],
        "cal_probe_calls": loaded[name]["cal_probe_calls"],
        "elapsed_s": m.get("elapsed_s"),
        "peak_rss_gib": round(m.get("peak_rss_kib", 0) / 1048576.0, 3),
        "min_memavail_gib": round(m.get("min_memavail_kib", 0) / 1048576.0, 3),
    }

for c_str in ["1", "4", "8", "16", "32"]:
    entry = {}
    for metric in ["median_stream_tok_s", "median_agg_tok_s", "median_agg_decode_tok_s", "median_ttft_s"]:
        a1 = metric_for_c("df2_A2_4e74", c_str, metric)
        b1 = metric_for_c("df2_C1_55ce_busy8", c_str, metric)
        b2 = metric_for_c("df2_C2_55ce_busy8", c_str, metric)
        a2 = metric_for_c("df2_A3_4e74", c_str, metric)
        base_m, cand_m = (a1 + a2) / 2.0, (b1 + b2) / 2.0
        delta_pct = ((cand_m - base_m) / base_m * 100.0) if base_m > 0 else 0.0
        sep_pos = min(b1, b2) > max(a1, a2)
        sep_neg = max(b1, b2) < min(a1, a2)
        entry[metric] = {
            "A2": round(a1, 3), "C1": round(b1, 3), "C2": round(b2, 3), "A3": round(a2, 3),
            "base_mean": round(base_m, 3), "cand_mean": round(cand_m, 3),
            "delta_pct": round(delta_pct, 2),
            "brackets_separated": sep_pos or sep_neg,
            "direction": "win" if sep_pos else ("loss" if sep_neg else "overlap"),
        }
    per_wl = {}
    for wl in ["code", "structured"]:
        k = f"{wl}_c{c_str}"
        a1 = loaded["df2_A2_4e74"]["by_wc"][k]["median_stream_tok_s"]
        b1 = loaded["df2_C1_55ce_busy8"]["by_wc"][k]["median_stream_tok_s"]
        b2 = loaded["df2_C2_55ce_busy8"]["by_wc"][k]["median_stream_tok_s"]
        a2 = loaded["df2_A3_4e74"]["by_wc"][k]["median_stream_tok_s"]
        bm, cm = (a1 + a2) / 2.0, (b1 + b2) / 2.0
        per_wl[wl] = {
            "A2": round(a1, 3), "C1": round(b1, 3), "C2": round(b2, 3), "A3": round(a2, 3),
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

# Parse tail-244 session telemetry for all 7 arms
all_arms = ["df2_A1_4e74", "df2_B1_55ce", "df2_B2_55ce", "df2_A2_4e74", "df2_C1_55ce_busy8", "df2_C2_55ce_busy8", "df2_A3_4e74"]
telem = {}
for name in all_arms:
    txt = (abba_dir / name / "engine.log").read_text(errors="replace")
    idx = txt.rfind("100% VRAM resident")
    seg = txt[max(0, idx - 8000):] if idx > 0 else txt
    dcut_line = re.search(r"df2_dcut enabled:.*", seg)
    rows = []
    for m in re.finditer(
        r"prompt (\d+) tokens = \d+ reused \+ \d+ read in (\d+) ms \(([0-9.]+) tok/s\), (\d+) generated in (\d+) ms \(([0-9.]+) tok/s\)(?:, drafts accepted (\d+) of (\d+))?",
        seg,
    ):
        ptok, gtok, gms = int(m.group(1)), int(m.group(4)), int(m.group(5))
        acc = int(m.group(7)) if m.group(7) is not None else 0
        off = int(m.group(8)) if m.group(8) is not None else 0
        if ptok >= 7500 and gtok >= 150:
            rows.append((gtok, gms, acc, off))
    rows = rows[-244:]
    slices = {"c1": [(0, 2), (122, 124)], "c4": [(2, 10), (124, 132)], "c8": [(10, 26), (132, 148)], "c16": [(26, 58), (148, 180)], "c32": [(58, 122), (180, 244)]}
    by_c = {}
    for cname, rngs in slices.items():
        grp = [r for a, b in rngs for r in rows[a:b]]
        gt = sum(r[0] for r in grp); ms = sum(r[1] for r in grp); ac = sum(r[2] for r in grp); of = sum(r[3] for r in grp)
        wi = sum(max(1, r[0] - r[2]) for r in grp)
        by_c[cname] = {
            "n": len(grp),
            "eng_tps": round(gt / (ms / 1000.0), 2) if ms else 0,
            "acc": ac, "off": of, "acc_rate": round(ac / of, 4) if of else 0.0,
            "tok_per_win": round(gt / wi, 3) if wi else 0.0,
            "ms_per_win": round(ms / wi, 2) if wi else 0.0,
        }
    telem[name] = {"dcut_in_session": dcut_line.group(0) if dcut_line else None, "rows_found": len(rows), "by_c": by_c}
telem_path.write_text(json.dumps(telem, indent=2) + "\n")
print(json.dumps(summary["by_concurrency"], indent=2))
PY

CHAMP_C1="$(python3 -c 'import json; print(json.load(open("'"$OUT/perf_busy8_for_gate.json"'"))["baseline_8k_c1_tok_s"])')"
CHAMP_C8="$(python3 -c 'import json; print(json.load(open("'"$OUT/perf_busy8_for_gate.json"'"))["baseline_8k_c8_tok_s"])')"

python3 "$HOME/qwen4/tools/fast_gate.py" \
  --candidate 55cecfda-df2-dcut-busy8-sm121 \
  --track basalt \
  --arch sm_121 \
  --tier 2 \
  --quality-mode exact \
  --parity-first \
  --champion-c1 "$CHAMP_C1" \
  --champion-c8 "$CHAMP_C8" \
  --parity-cmd-spec0 "cat $OUT/parity/spec0_parity.json" \
  --parity-cmd-spec8 "cat $OUT/parity/spec8_parity.json" \
  --perf-cmd "cat $OUT/perf_busy8_for_gate.json" \
  --out "$OUT/gate_pass_busy8.json"

echo "STEP4B_BUSY8_COMPLETE"
