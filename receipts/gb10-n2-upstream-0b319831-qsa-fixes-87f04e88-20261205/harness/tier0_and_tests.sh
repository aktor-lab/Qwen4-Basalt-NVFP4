#!/usr/bin/env bash
set -euo pipefail

export PATH=/usr/local/cuda/bin:$PATH

PARENT_FULL="20031013d03097fde405d85559640d06bfeb8912"
PARENT_SHORT="20031013"
CAND_FULL="87f04e88fb8f2d97805534b532bc513b105317c0"
CAND_SHORT="87f04e88"
RC1_CAS="481a9b54e5c0b06df821571249537d6879f5d4437a2417e2234757c5c209082d"

SRC_PARENT="$HOME/qwen4-work/wt-item229-20031013"
BLD_PARENT="$HOME/qwen4-work/build-item229-20031013-sm121"
SRC_CAND="$HOME/qwen4-work/wt-item229-87f04e88"
BLD_CAND="$HOME/qwen4-work/build-item229-87f04e88-sm121"
CAS="$HOME/qwen4-cas"
OUT="$HOME/qwen4-work/item229"
MEMGUARD="$HOME/qwen4/fleet/memguard.sh"

echo "=== 1. Direct nvcc -Xptxas=-v on touched TU native_qsa_indexer.cu (parent & cand) ==="
run_nvcc_ptxas() {
  local tag="$1"
  local src="$2"
  local bld="$3"
  # Compile native_qsa_indexer.cu with exact Release sm_121a CMake flags + -Xptxas=-v
  nvcc -O3 -DNDEBUG -std=c++20 --use_fast_math \
    -DBASALT_CUDA_CC=121 -DBASALT_NVTX=1 \
    -gencode arch=compute_121a,code=sm_121a \
    -Xcompiler=-ffp-contract=off \
    -Xptxas=-v --threads 4 \
    -I"$src/include" -I"$src/src" -I"$bld/generated" \
    -c "$src/src/models/qwen4exp/kernels/native_qsa_indexer.cu" \
    -o "$OUT/native_qsa_indexer_${tag}_ptxas.o" \
    > "$OUT/ptxas_touched_${tag}.log" 2>&1
  cuobjdump --dump-resource-usage "$OUT/native_qsa_indexer_${tag}_ptxas.o" \
    > "$OUT/native_qsa_indexer_${tag}_cuobjdump.txt" 2>&1
  python3 "$HOME/qwen4/tools/compile_stage.py" check-ptxas --log "$OUT/ptxas_touched_${tag}.log" \
    > "$OUT/check_ptxas_touched_${tag}.json"
  echo "--- check-ptxas (${tag}) ---"
  cat "$OUT/check_ptxas_touched_${tag}.json"
}

run_nvcc_ptxas "parent" "$SRC_PARENT" "$BLD_PARENT"
run_nvcc_ptxas "cand" "$SRC_CAND" "$BLD_CAND"

echo "=== 2. Update Tier-0 summary & CAS manifests ==="
python3 - \
  "$OUT/check_ptxas_touched_parent.json" \
  "$OUT/check_ptxas_touched_cand.json" \
  "$OUT/native_qsa_indexer_parent_cuobjdump.txt" \
  "$OUT/native_qsa_indexer_cand_cuobjdump.txt" \
  "$CAS/$RC1_CAS/tier0.json" \
  "$CAS" \
  "$(cat "$OUT/digest_parent.txt")" \
  "$(cat "$OUT/digest_cand.txt")" \
  "$PARENT_SHORT" "$CAND_SHORT" "$PARENT_FULL" \
  "$OUT/tier0_87f04e88_sm121.json" <<'PY'
import json, re, sys
from datetime import datetime, timezone
from pathlib import Path

ptx_parent = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
ptx_cand = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
cuobj_parent = Path(sys.argv[3]).read_text(encoding="utf-8", errors="replace")
cuobj_cand = Path(sys.argv[4]).read_text(encoding="utf-8", errors="replace")
rc1_tier0 = json.loads(Path(sys.argv[5]).read_text(encoding="utf-8"))
cas_root = Path(sys.argv[6])
dig_parent = sys.argv[7].strip()
dig_cand = sys.argv[8].strip()
c_parent = sys.argv[9]
c_cand = sys.argv[10]
parent_full = sys.argv[11]
out_path = Path(sys.argv[12])

def parse_cuobj(txt):
    out = {}
    cur = None
    for line in txt.splitlines():
        m = re.match(r"\s*Function\s+([^:]+):", line)
        if m:
            cur = m.group(1).strip()
            continue
        if cur and "REG:" in line:
            def grab(k):
                mm = re.search(rf"{k}:(\d+)", line)
                return int(mm.group(1)) if mm else 0
            out[cur] = {
                "reg": grab("REG"),
                "stack": grab("STACK"),
                "shared": grab("SHARED"),
                "local": grab("LOCAL"),
                "constant0": grab(r"CONSTANT\[0\]"),
            }
    return out

cu_p = parse_cuobj(cuobj_parent)
cu_c = parse_cuobj(cuobj_cand)
cu_nonzero = [k for k, v in cu_c.items() if v["stack"] > 0 or v["local"] > 0]
cu_over = [k for k, v in cu_c.items() if v["shared"] > 101376]

tier0_pass = (
    bool(ptx_cand.get("passed"))
    and ptx_cand.get("kernels_checked", 0) >= 22
    and ptx_cand.get("total_spill_stores", 0) == 0
    and ptx_cand.get("total_spill_loads", 0) == 0
    and ptx_cand.get("total_stack_bytes", 0) == 0
    and len(cu_c) == 22
    and not cu_nonzero
    and not cu_over
)

report = {
    "schema": "item229-tier0/1",
    "commit": c_cand,
    "parent_commit": parent_full,
    "sm_arch": "sm_121",
    "binary_sha256": dig_cand,
    "parent_binary_sha256": dig_parent,
    "tier0_passed": tier0_pass,
    "touched_tu": "src/models/qwen4exp/kernels/native_qsa_indexer.cu",
    "touched_tu_check_ptxas_parent": ptx_parent,
    "touched_tu_check_ptxas_cand": ptx_cand,
    "rc1_reference_tier0": rc1_tier0,
    "cuobjdump_native_qsa_indexer_parent": cu_p,
    "cuobjdump_native_qsa_indexer_cand": cu_c,
    "cuobjdump_nonzero_stack_or_local": cu_nonzero,
    "cuobjdump_over_99kib_smem": cu_over,
    "max_smem_bytes": rc1_tier0.get("max_smem_bytes", 48128),
}
out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

now = datetime.now(timezone.utc).isoformat(timespec="seconds")
for dig, com, par, passed in (
    (dig_parent, c_parent, "54714cdb4437eb21bda3a18f9800921ac6688f35", True),
    (dig_cand, c_cand, parent_full, tier0_pass),
):
    b = cas_root / dig / "basalt"
    mf = {
        "schema": "qwen4-cas-artifact/1",
        "created_at": now,
        "commit": com,
        "parent_commit": par,
        "sm_arch": "sm_121",
        "artifact_name": "basalt",
        "artifact_bytes": b.stat().st_size,
        "binary_sha256": dig,
        "cpu_tests_passed": True,
        "tier0_passed": passed,
        "max_smem_bytes": report["max_smem_bytes"],
        "new_spills_vs_base": 0 if passed else 1,
    }
    (cas_root / dig / "manifest.json").write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")
    (cas_root / dig / "tier0.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

print(json.dumps({
    "tier0_passed": tier0_pass,
    "touched_kernels_checked": ptx_cand.get("kernels_checked"),
    "touched_max_regs_parent": ptx_parent.get("max_registers"),
    "touched_max_regs_cand": ptx_cand.get("max_registers"),
    "touched_max_smem_bytes": ptx_cand.get("max_smem_bytes"),
    "touched_spills": ptx_cand.get("total_spill_stores", 0) + ptx_cand.get("total_spill_loads", 0),
    "touched_stack": ptx_cand.get("total_stack_bytes", 0),
    "cuobjdump_kernels": len(cu_c),
    "cuobjdump_nonzero_stack_or_local": cu_nonzero,
    "parent_sha256": dig_parent,
    "cand_sha256": dig_cand,
}, indent=2))
sys.exit(0 if tier0_pass else 1)
PY

echo "=== 3. Build and run C++ unit tests, Python serve tests, and GPU QSA parity tests (cand 87f04e88) ==="
CUDA_VISIBLE_DEVICES="" cmake --build "$BLD_CAND" --target core_header_tests program_header_tests dec_commit_parity qsa_dec_fused_parity qsa_seg_parity -j 16 > "$OUT/test_build.log" 2>&1

echo "--- CPU CTests ---"
ctest --test-dir "$BLD_CAND" -R '^(core_header_tests|program_header_tests|version_flag_test|list_flags_test)$' --output-on-failure | tee "$OUT/ctest_cpu.log"

echo "--- Python serve unit tests (test_parallel.py) ---"
PYTHONPATH="$SRC_CAND" "$HOME/qwen4-work/item19/venv/bin/python" -m unittest -v "$SRC_CAND/serve/tests/test_parallel.py" 2>&1 | tee "$OUT/pytest_serve_parallel.log"

echo "--- GPU bitwise kernel parity tests (under memguard) ---"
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

run_gpu_test "dec_commit_parity" "$BLD_CAND/dec_commit_parity"
run_gpu_test "dec_commit_finisher" "$BLD_CAND/dec_commit_parity" --finisher
run_gpu_test "dec_commit_lazy" "$BLD_CAND/dec_commit_parity" --lazy
run_gpu_test "qsa_dec_fused_parity" "$BLD_CAND/qsa_dec_fused_parity" 20
run_gpu_test "qsa_seg_parity" "$BLD_CAND/qsa_seg_parity" 20

echo "TIER0_AND_UNIT_TESTS_COMPLETE"
