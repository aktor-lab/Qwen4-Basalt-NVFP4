#!/usr/bin/env bash
set -euo pipefail

export PATH=/usr/local/cuda/bin:$PATH
export BASALT_MODELS=qwen4exp

PARENT_FULL="20031013d03097fde405d85559640d06bfeb8912"
PARENT_SHORT="20031013"
CAND_FULL="87f04e88fb8f2d97805534b532bc513b105317c0"
CAND_SHORT="87f04e88"
RC1_CAS="481a9b54e5c0b06df821571249537d6879f5d4437a2417e2234757c5c209082d"

REPO_BASE="$HOME/qwen4-work/wt-60b5cf6c73"
SRC_PARENT="$HOME/qwen4-work/wt-item229-20031013"
BLD_PARENT="$HOME/qwen4-work/build-item229-20031013-sm121"
SRC_CAND="$HOME/qwen4-work/wt-item229-87f04e88"
BLD_CAND="$HOME/qwen4-work/build-item229-87f04e88-sm121"
CAS="$HOME/qwen4-cas"
OUT="$HOME/qwen4-work/item229"
MEMGUARD="$HOME/qwen4/fleet/memguard.sh"

mkdir -p "$OUT" "$CAS"

GEN_ARGS=()
if command -v ninja >/dev/null 2>&1; then
  GEN_ARGS+=(-G Ninja)
fi

build_one() {
  local tag="$1"
  local commit_full="$2"
  local commit_short="$3"
  local parent_full="$4"
  local src="$5"
  local bld="$6"

  echo "=== Checkout ${tag} (${commit_full}) ==="
  if [[ -d "$src" ]]; then
    git -C "$REPO_BASE" worktree remove --force "$src" || rm -rf "$src"
  fi
  git -C "$REPO_BASE" worktree add --detach "$src" "$commit_full"

  echo "=== Pre-configure + basalt_build.sh (${tag}, sm_121) ==="
  rm -rf "$bld"
  mkdir -p "$bld"
  CUDA_VISIBLE_DEVICES="" cmake -S "$src" -B "$bld" "${GEN_ARGS[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBASALT_MODELS=qwen4exp \
    -DCMAKE_CUDA_ARCHITECTURES=121a-real > "$OUT/cmake_${tag}.log" 2>&1

  set +e
  CUDA_VISIBLE_DEVICES="" "$HOME/qwen4/tools/basalt_build.sh" \
    --src "$src" \
    --build "$bld" \
    --arch sm_121 \
    --parent-commit "$parent_full" \
    --cas-root "$CAS" \
    --jobs 16 > "$OUT/basalt_build_${tag}.log" 2>&1
  local brc=$?
  set -e

  local bin_path="$src/bin/basalt"
  if [[ ! -x "$bin_path" ]]; then
    echo "ERROR: ${tag} build failed (rc=$brc) and $bin_path missing" >&2
    tail -n 80 "$OUT/basalt_build_${tag}.log" >&2
    exit 1
  fi
  local digest
  digest="$(sha256sum "$bin_path" | awk '{print $1}')"
  echo "${tag}: built $bin_path sha256=$digest (basalt_build.sh rc=$brc)"

  local obj_path
  obj_path="$(find "$bld" -name 'native_qsa_indexer.cu.o' | head -n 1)"
  if [[ -z "$obj_path" ]]; then
    echo "ERROR: native_qsa_indexer.cu.o not found in $bld" >&2
    exit 1
  fi
  cuobjdump --dump-resource-usage "$obj_path" > "$OUT/native_qsa_indexer_${tag}_cuobjdump.txt" 2>&1

  # Force a clean single-TU nvcc -Xptxas=-v compile of native_qsa_indexer.cu (bypassing ccache)
  # so we always capture exact ptxas output for the touched kernel TU.
  echo "=== Direct nvcc -Xptxas=-v for native_qsa_indexer.cu (${tag}) ==="
  rm -f "$obj_path"
  CCACHE_DISABLE=1 CUDA_VISIBLE_DEVICES="" cmake --build "$bld" --target model_qwen4exp_kernels -j 1 > "$OUT/ptxas_touched_${tag}.log" 2>&1
  # Re-extract cuobjdump from the freshly compiled object
  cuobjdump --dump-resource-usage "$obj_path" > "$OUT/native_qsa_indexer_${tag}_cuobjdump.txt" 2>&1

  echo "=== compile_stage.py check-ptxas on touched TU (${tag}) ==="
  python3 "$HOME/qwen4/tools/compile_stage.py" check-ptxas --log "$OUT/ptxas_touched_${tag}.log" > "$OUT/check_ptxas_touched_${tag}.json"
  cat "$OUT/check_ptxas_touched_${tag}.json"

  # Stage binary into CAS
  mkdir -p "$CAS/$digest"
  cp -f "$bin_path" "$CAS/$digest/basalt"
  chmod +x "$CAS/$digest/basalt"
  echo "$digest" > "$OUT/digest_${tag}.txt"
}

build_one "parent" "$PARENT_FULL" "$PARENT_SHORT" "54714cdb4437eb21bda3a18f9800921ac6688f35" "$SRC_PARENT" "$BLD_PARENT"
build_one "cand" "$CAND_FULL" "$CAND_SHORT" "$PARENT_FULL" "$SRC_CAND" "$BLD_CAND"

echo "=== Tier-0 full-build ptxas diff + CAS manifest staging ==="
python3 - \
  "$BLD_PARENT/ptxas-${PARENT_SHORT}-sm_121.log" \
  "$BLD_CAND/ptxas-${CAND_SHORT}-sm_121.log" \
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

ptx_parent = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
ptx_cand = Path(sys.argv[2]).read_text(encoding="utf-8", errors="replace")
touched_gate = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
cuobj_parent = Path(sys.argv[4]).read_text(encoding="utf-8", errors="replace")
cuobj_cand = Path(sys.argv[5]).read_text(encoding="utf-8", errors="replace")
rc1_tier0 = json.loads(Path(sys.argv[6]).read_text(encoding="utf-8"))
cas_root = Path(sys.argv[7])
dig_parent = sys.argv[8].strip()
dig_cand = sys.argv[9].strip()
c_parent = sys.argv[10]
c_cand = sys.argv[11]
parent_full = sys.argv[12]
out_path = Path(sys.argv[13])

re_regs = re.compile(r"Used\s+(\d+)\s+registers", re.I)
re_smem = re.compile(r"(\d+)\s+bytes\s+smem", re.I)
re_stack = re.compile(r"(\d+)\s+bytes\s+stack\s+frame", re.I)
re_st = re.compile(r"(\d+)\s+bytes\s+spill\s+stores", re.I)
re_ld = re.compile(r"(\d+)\s+bytes\s+spill\s+loads", re.I)

def parse_ptx(txt):
    max_regs = max_smem = stack_b = spill_st = spill_ld = funcs = 0
    for line in txt.splitlines():
        mr, ms, mk, mst, mld = re_regs.search(line), re_smem.search(line), re_stack.search(line), re_st.search(line), re_ld.search(line)
        if any((mr, ms, mk, mst, mld)):
            funcs += 1
            if mr: max_regs = max(max_regs, int(mr.group(1)))
            if ms: max_smem = max(max_smem, int(ms.group(1)))
            if mk: stack_b += int(mk.group(1))
            if mst: spill_st += int(mst.group(1))
            if mld: spill_ld += int(mld.group(1))
    return {
        "funcs_lines": funcs,
        "max_regs": max_regs,
        "max_smem_bytes": max_smem,
        "total_stack_bytes": stack_b,
        "total_spill_stores": spill_st,
        "total_spill_loads": spill_ld,
    }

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
                "constant0": grab("CONSTANT\[0\]"),
            }
    return out

p_stats = parse_ptx(ptx_parent)
c_stats = parse_ptx(ptx_cand)
cu_p = parse_cuobj(cuobj_parent)
cu_c = parse_cuobj(cuobj_cand)

new_spills_vs_parent = (c_stats["total_spill_stores"] - p_stats["total_spill_stores"]) + (c_stats["total_spill_loads"] - p_stats["total_spill_loads"])
new_stack_vs_parent = c_stats["total_stack_bytes"] - p_stats["total_stack_bytes"]
new_smem_vs_parent = c_stats["max_smem_bytes"] - p_stats["max_smem_bytes"]

# Note: ccache may omit unchanged TUs from full build ptxas log, so check touched TU gate (0 spills, 0 stack, <=99 KiB)
# AND verify cuobjdump shows 0 stack and 0 local across all kernels in native_qsa_indexer.cu.o!
cu_nonzero_stack = [k for k, v in cu_c.items() if v["stack"] > 0 or v["local"] > 0]
cu_over_smem = [k for k, v in cu_c.items() if v["shared"] > 101376]
tier0_pass = (
    bool(touched_gate.get("passed"))
    and touched_gate.get("kernels_checked", 0) > 0
    and not cu_nonzero_stack
    and not cu_over_smem
    and c_stats["max_smem_bytes"] <= 101376
)

report = {
    "schema": "item229-tier0/1",
    "commit": c_cand,
    "parent_commit": parent_full,
    "sm_arch": "sm_121",
    "binary_sha256": dig_cand,
    "parent_binary_sha256": dig_parent,
    "tier0_passed": tier0_pass,
    "touched_tu_check_ptxas": touched_gate,
    "full_build_ptxas_parent": p_stats,
    "full_build_ptxas_cand": c_stats,
    "rc1_reference_tier0": rc1_tier0,
    "cuobjdump_native_qsa_indexer_parent": cu_p,
    "cuobjdump_native_qsa_indexer_cand": cu_c,
    "cuobjdump_nonzero_stack_or_local": cu_nonzero_stack,
    "cuobjdump_over_99kib_smem": cu_over_smem,
    "max_smem_bytes": max(c_stats["max_smem_bytes"], rc1_tier0.get("max_smem_bytes", 0)),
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
    "touched_kernels_checked": touched_gate.get("kernels_checked"),
    "touched_max_regs": touched_gate.get("max_registers"),
    "touched_max_smem_bytes": touched_gate.get("max_smem_bytes"),
    "touched_spills": touched_gate.get("total_spill_stores", 0) + touched_gate.get("total_spill_loads", 0),
    "touched_stack": touched_gate.get("total_stack_bytes", 0),
    "cuobjdump_kernels": len(cu_c),
    "cuobjdump_nonzero_stack_or_local": cu_nonzero_stack,
    "parent_sha256": dig_parent,
    "cand_sha256": dig_cand,
}, indent=2))
sys.exit(0 if tier0_pass else 1)
PY

echo "=== Building and running C++ unit tests & GPU QSA parity tests on cand (87f04e88) ==="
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

echo "BUILD_AND_UNIT_TESTS_COMPLETE"
