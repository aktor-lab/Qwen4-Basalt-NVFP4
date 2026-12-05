#!/usr/bin/env bash
set -euo pipefail

export PATH=/usr/local/cuda/bin:$PATH

OUT="$HOME/qwen4-work/item229"
CAS="$HOME/qwen4-cas"
PARENT_DIGEST="$(cat "$OUT/digest_parent.txt")"
CAND_DIGEST="$(cat "$OUT/digest_cand.txt")"
PARENT_BIN="$CAS/$PARENT_DIGEST/basalt"
CAND_BIN="$CAS/$CAND_DIGEST/basalt"
SRC_PARENT="$HOME/qwen4-work/wt-item229-20031013"
SRC_CAND="$HOME/qwen4-work/wt-item229-87f04e88"
BLD_CAND="$HOME/qwen4-work/build-item229-87f04e88-sm121"
MEMGUARD="$HOME/qwen4/fleet/memguard.sh"

echo "PARENT_BIN=$PARENT_BIN"
echo "CAND_BIN=$CAND_BIN"
test -x "$PARENT_BIN"
test -x "$CAND_BIN"

echo "=== Phase 0: C++ CPU tests, Python serve test_parallel.py, and GPU QSA rotary-offset bitwise parity tests ==="
CUDA_VISIBLE_DEVICES="" cmake -S "$SRC_CAND" -B "$BLD_CAND" -DBUILD_TESTING=ON > "$OUT/test_cfg.log" 2>&1
CUDA_VISIBLE_DEVICES="" cmake --build "$BLD_CAND" --target core_header_tests program_header_tests dec_commit_parity qsa_dec_fused_parity qsa_seg_parity -j 16 > "$OUT/test_build.log" 2>&1

echo "--- CPU CTests ---"
ctest --test-dir "$BLD_CAND" -R '^(core_header_tests|program_header_tests|version_flag_test|list_flags_test)$' --output-on-failure | tee "$OUT/ctest_cpu.log"

echo "--- Python serve unit tests (test_parallel.py) ---"
(cd "$SRC_CAND" && PYTHONPATH="$SRC_CAND" "$HOME/qwen4-work/item19/venv/bin/python" -m unittest -v serve.tests.test_parallel) 2>&1 | tee "$OUT/pytest_serve_parallel.log"

run_gpu_test() {
  local name="$1"
  shift
  echo ">>> GPU test: $name ($*)"
  "$@" > "$OUT/gputest_${name}.log" 2>&1 &
  local pid=$!
  local pf="$OUT/memguard_${name}.pid"
  "$MEMGUARD" start "pid:$pid" 2.5 "$OUT/memguard_${name}.log" "$pf" 4 1.0
  set +e
  wait "$pid"
  local rc=$?
  set -e
  "$MEMGUARD" stop "$pf" || true
  cat "$OUT/gputest_${name}.log"
  if [[ "$rc" -ne 0 ]]; then
    echo "ERROR: GPU test $name failed rc=$rc" >&2
    exit "$rc"
  fi
}

echo "--- GPU bitwise kernel parity tests (under memguard) ---"
run_gpu_test "dec_commit_parity" "$BLD_CAND/dec_commit_parity"
run_gpu_test "dec_commit_finisher" "$BLD_CAND/dec_commit_parity" --finisher
run_gpu_test "dec_commit_lazy" "$BLD_CAND/dec_commit_parity" --lazy
run_gpu_test "qsa_dec_fused_parity" "$BLD_CAND/qsa_dec_fused_parity" 20
run_gpu_test "qsa_seg_parity" "$BLD_CAND/qsa_seg_parity" 20

echo "=== Phase 1: Exact greedy token-ID parity (c=1, c=4, c=8; spec_0 & spec_8 DFlash2; 87f04e88 vs 20031013) ==="
python3 "$OUT/item229_parity.py" \
  --parent-bin "$PARENT_BIN" \
  --cand-bin "$CAND_BIN" \
  --out-dir "$OUT/parity"

echo "=== Phase 2: fast_gate.py --tier 1 --quality-mode exact --parity-first --arch sm_121 ==="
python3 "$HOME/qwen4/tools/fast_gate.py" \
  --candidate 87f04e88-upstream-0b319831-qsa-fixes \
  --track basalt \
  --arch sm_121 \
  --tier 1 \
  --quality-mode exact \
  --parity-first \
  --parity-cmd-spec0 "cat $OUT/parity/spec0_parity.json" \
  --parity-cmd-spec8 "cat $OUT/parity/spec8_parity.json" \
  --out "$OUT/fast_gate_tier1.json"

echo "=== Phase 3: Cold bracketed ABBA (A1->B1->B2->A2, speed_receipt.py --profile iterate, c=1,8, skip prefill) ==="
CAL_CACHE="$OUT/cal_cache.json"
rm -f "$CAL_CACHE"

python3 "$OUT/item229_run_arm.py" --out-dir "$OUT/abba/A1_parent_20031013" --engine-bin "$PARENT_BIN" --serve-dir "$SRC_PARENT" --engine-label "basalt-20031013-parent" --cal-cache "$CAL_CACHE" --port 18196
python3 "$OUT/item229_run_arm.py" --out-dir "$OUT/abba/B1_cand_87f04e88" --engine-bin "$CAND_BIN" --serve-dir "$SRC_CAND" --engine-label "basalt-87f04e88-cand" --cal-cache "$CAL_CACHE" --port 18196
python3 "$OUT/item229_run_arm.py" --out-dir "$OUT/abba/B2_cand_87f04e88" --engine-bin "$CAND_BIN" --serve-dir "$SRC_CAND" --engine-label "basalt-87f04e88-cand" --cal-cache "$CAL_CACHE" --port 18196
python3 "$OUT/item229_run_arm.py" --out-dir "$OUT/abba/A2_parent_20031013" --engine-bin "$PARENT_BIN" --serve-dir "$SRC_PARENT" --engine-label "basalt-20031013-parent" --cal-cache "$CAL_CACHE" --port 18196

echo "=== Phase 4: Aggregate ABBA & run fast_gate.py --tier 2 --quality-mode exact --parity-first --arch sm_121 ==="
python3 - "$OUT/abba" "$OUT/abba_summary.json" "$OUT/perf_for_gate.json" <<'PY'
import json, statistics, sys
from pathlib import Path

abba_dir = Path(sys.argv[1])
sum_path = Path(sys.argv[2])
gate_perf_path = Path(sys.argv[3])

arms = {}
for name in ("A1_parent_20031013", "B1_cand_87f04e88", "B2_cand_87f04e88", "A2_parent_20031013"):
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

base_names = ["A1_parent_20031013", "A2_parent_20031013"]
cand_names = ["B1_cand_87f04e88", "B2_cand_87f04e88"]

summary = {"arms": arms, "comparison_vs_parent_20031013": {}}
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
    b_arms = [arms[n].get(metric) for n in base_names]
    c_arms = [arms[n].get(metric) for n in cand_names]
    separated = False
    if all(x is not None for x in b_arms + c_arms):
        separated = (min(c_arms) > max(b_arms)) or (max(c_arms) < min(b_arms))
    summary["comparison_vs_parent_20031013"][metric] = {
        "parent_20031013": b,
        "cand_87f04e88": c,
        "delta_abs": round(c - b, 4) if (b is not None and c is not None) else None,
        "delta_pct": round(((c - b) / b) * 100.0, 3) if (b and c is not None) else None,
        "separated": separated,
        "parent_arms": b_arms,
        "cand_arms": c_arms,
    }

sum_path.write_text(json.dumps(summary, indent=2) + "\n")
gate_perf = {
    "8k_c1_tok_s": summary["comparison_vs_parent_20031013"]["stream_c1"]["cand_87f04e88"],
    "8k_c8_tok_s": summary["comparison_vs_parent_20031013"]["agg_e2e_c8"]["cand_87f04e88"],
    "base_8k_c1_tok_s": summary["comparison_vs_parent_20031013"]["stream_c1"]["parent_20031013"],
    "base_8k_c8_tok_s": summary["comparison_vs_parent_20031013"]["agg_e2e_c8"]["parent_20031013"],
}
gate_perf_path.write_text(json.dumps(gate_perf, indent=2) + "\n")
print("=== vs parent 20031013 ===")
print(json.dumps(summary["comparison_vs_parent_20031013"], indent=2))
PY

BASE_C1="$(python3 -c 'import json; print(json.load(open("'"$OUT/perf_for_gate.json"'"))["base_8k_c1_tok_s"])')"
BASE_C8="$(python3 -c 'import json; print(json.load(open("'"$OUT/perf_for_gate.json"'"))["base_8k_c8_tok_s"])')"

python3 "$HOME/qwen4/tools/fast_gate.py" \
  --candidate 87f04e88-upstream-0b319831-qsa-fixes \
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

echo "EVAL_COMPLETE"
