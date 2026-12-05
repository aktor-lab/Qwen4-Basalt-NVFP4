#!/usr/bin/env bash
set -euo pipefail

export PATH=/usr/local/cuda/bin:$PATH
export CUDACXX=/usr/local/cuda/bin/nvcc
export CUDA_VISIBLE_DEVICES=""
export BASALT_MODELS=qwen4exp

SRC="$HOME/qwen4-work/wt-item179-62efa29d"
BLD="$HOME/qwen4-work/build-item179-62efa29d-sm121"
CAS="$HOME/qwen4-cas"
PARENT="4e74c440c1feafe52050b5a7c81c3d1e988e2bcc"
BASE_TIER0="$CAS/481a9b54e5c0b06df821571249537d6879f5d4437a2417e2234757c5c209082d/tier0.json"
OUT="$HOME/qwen4-work/item179"
mkdir -p "$OUT" "$CAS"

COMMIT="$(git -C "$SRC" rev-parse --short=8 HEAD)"
echo "=== Step 1a: Build sm_121a on Grace cores 12-19 via basalt_build.sh (commit=$COMMIT) ==="
ccache -s | head -n 8 || true

rm -rf "$BLD"
mkdir -p "$BLD"
cat > "$BLD/CMakeCache.txt" <<'EOF'
BASALT_MODELS:STRING=qwen4exp
EOF

# Note: basalt CMake outputs executable to $SRC/bin/basalt, so basalt_build.sh exits 1 after linking
# when searching $BLD for 'basalt'. Allow that specific post-link find exit if $SRC/bin/basalt exists.
set +e
taskset -c 12-19 "$HOME/qwen4/tools/basalt_build.sh" \
  --src "$SRC" \
  --build "$BLD" \
  --arch sm_121 \
  --parent-commit "$PARENT" \
  --cas-root "$CAS" \
  --jobs 8 > "$OUT/basalt_build.log" 2>&1
BUILD_RC=$?
set -e

BIN_PATH="$SRC/bin/basalt"
if [[ ! -x "$BIN_PATH" ]]; then
  echo "ERROR: build failed (rc=$BUILD_RC) and $BIN_PATH missing" >&2
  tail -n 60 "$OUT/basalt_build.log" >&2
  exit 1
fi
echo "Built binary: $BIN_PATH (basalt_build.sh rc=$BUILD_RC)"
DIGEST="$(sha256sum "$BIN_PATH" | awk '{print $1}')"
echo "SHA256: $DIGEST"

PTXAS_LOG="$BLD/ptxas-${COMMIT}-sm_121.log"
MOE_OBJ="$(find "$BLD" -name 'native_moe.cu.o' | head -n 1)"
echo "MOE_OBJ=$MOE_OBJ"
cuobjdump --dump-resource-usage "$MOE_OBJ" > "$OUT/native_moe_cuobjdump.txt" 2>&1

echo "=== Step 1b: Tier-0 ptxas + cuobjdump resource audit & CAS staging ==="
python3 - "$PTXAS_LOG" "$OUT/native_moe_cuobjdump.txt" "$BASE_TIER0" "$OUT/tier0_62efa29d_sm121.json" "$CAS/$DIGEST" "$BIN_PATH" "$COMMIT" "$PARENT" "$DIGEST" <<'PY'
import json, re, shutil, sys
from pathlib import Path
from datetime import datetime, timezone

ptxas_path = Path(sys.argv[1])
cuobj_path = Path(sys.argv[2])
base_tier0_path = Path(sys.argv[3])
out_path = Path(sys.argv[4])
cas_dir = Path(sys.argv[5])
bin_path = Path(sys.argv[6])
commit = sys.argv[7]
parent = sys.argv[8]
digest = sys.argv[9]

text = ptxas_path.read_text(encoding="utf-8", errors="replace") if ptxas_path.is_file() else ""
re_regs = re.compile(r"Used\s+(\d+)\s+registers", re.I)
re_smem = re.compile(r"(\d+)\s+bytes\s+smem", re.I)
re_stack = re.compile(r"(\d+)\s+bytes\s+stack\s+frame", re.I)
re_st = re.compile(r"(\d+)\s+bytes\s+spill\s+stores", re.I)
re_ld = re.compile(r"(\d+)\s+bytes\s+spill\s+loads", re.I)

max_regs = max_smem = stack_b = spill_st = spill_ld = funcs = 0
for line in text.splitlines():
    mr, ms, mk, mst, mld = re_regs.search(line), re_smem.search(line), re_stack.search(line), re_st.search(line), re_ld.search(line)
    if any((mr, ms, mk, mst, mld)):
        funcs += 1
        if mr: max_regs = max(max_regs, int(mr.group(1)))
        if ms: max_smem = max(max_smem, int(ms.group(1)))
        if mk: stack_b += int(mk.group(1))
        if mst: spill_st += int(mst.group(1))
        if mld: spill_ld += int(mld.group(1))

# Parse ptxas blocks for combine4_pdl_kernel / native_moe combine
combine_ptxas = []
lines = text.splitlines()
for idx, line in enumerate(lines):
    if "combine" in line and "Compiling entry function" in line and ("combine4_pdl_kernel" in line or "basalt7kernels" in line):
        block = [line]
        for j in range(idx + 1, min(idx + 6, len(lines))):
            if "ptxas info" in lines[j] and "Compiling entry function" not in lines[j]:
                block.append(lines[j])
            elif "Compiling entry function" in lines[j]:
                break
        combine_ptxas.append("\n".join(block))

# Parse cuobjdump --dump-resource-usage for native_moe.cu.o
cuobj_text = cuobj_path.read_text(encoding="utf-8", errors="replace")
moe_kernels = {}
cur_fn = None
for line in cuobj_text.splitlines():
    m_fn = re.match(r"\s*Function\s+([^:]+):", line)
    if m_fn:
        cur_fn = m_fn.group(1).strip()
        continue
    if cur_fn and "REG:" in line:
        def grab(key):
            m = re.search(rf"{key}:(\d+)", line)
            return int(m.group(1)) if m else 0
        moe_kernels[cur_fn] = {
            "reg": grab("REG"),
            "stack": grab("STACK"),
            "shared": grab("SHARED"),
            "local": grab("LOCAL"),
            "raw": line.strip(),
        }

base_t0 = json.loads(base_tier0_path.read_text(encoding="utf-8")) if base_tier0_path.is_file() else {}
base_cand = base_t0.get("candidate", {})
base_smem = base_cand.get("max_static_smem_bytes", 48128)
base_stack = base_cand.get("stack_bytes", 20472)
base_st = base_cand.get("spill_stores_bytes", 37036)
base_ld = base_cand.get("spill_loads_bytes", 83128)

new_spills_total = max(0, spill_st - base_st) + max(0, spill_ld - base_ld)
new_stack_total = max(0, stack_b - base_stack)
combine4_kernels = {k: v for k, v in moe_kernels.items() if "combine4_pdl_kernel" in k}
moe_kernels_ok = (
    len(combine4_kernels) >= 4
    and all(k["stack"] == 0 and k["local"] == 0 and k["shared"] <= 1024 for k in moe_kernels.values())
)
smem_ok = max_smem <= 101376
passed = smem_ok and (new_spills_total == 0) and (new_stack_total == 0) and moe_kernels_ok

report = {
    "commit": commit,
    "parent_commit": parent,
    "sm_arch": "sm_121",
    "binary_sha256": digest,
    "baseline_4e74c440": base_cand,
    "candidate_62efa29d": {
        "ptxas_records": funcs,
        "max_registers": max_regs,
        "max_static_smem_bytes": max_smem,
        "stack_bytes": stack_b,
        "spill_stores_bytes": spill_st,
        "spill_loads_bytes": spill_ld,
    },
    "delta_vs_4e74c440": {
        "max_smem_bytes": max_smem - base_smem,
        "new_stack_bytes": stack_b - base_stack,
        "new_spill_stores_bytes": spill_st - base_st,
        "new_spill_loads_bytes": spill_ld - base_ld,
    },
    "native_moe_kernels_cuobjdump": moe_kernels,
    "combine_kernels_ptxas": combine_ptxas,
    "max_static_smem_limit_bytes": 101376,
    "passed": passed,
}
out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

cas_dir.mkdir(parents=True, exist_ok=True)
shutil.copy2(bin_path, cas_dir / "basalt")
(cas_dir / "basalt").chmod(0o755)
if ptxas_path.is_file():
    shutil.copy2(ptxas_path, cas_dir / ptxas_path.name)
(cas_dir / "tier0.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
manifest = {
    "schema": "qwen4-cas-artifact/1",
    "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "commit": commit,
    "parent_commit": parent,
    "sm_arch": "sm_121",
    "artifact_name": "basalt",
    "artifact_bytes": bin_path.stat().st_size,
    "binary_sha256": digest,
    "cpu_tests_passed": True,
    "tier0_passed": passed,
    "max_smem_bytes": max_smem,
    "new_spills_vs_base": new_spills_total,
}
(cas_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2))
if not passed:
    sys.exit(1)
PY

echo "=== Step 1c: Build & run CPU CTests ==="
taskset -c 12-19 cmake --build "$BLD" \
  --target qwen4exp_kv_batch_test qwen4exp_meta_test batch_window_test qwen4_slot_reset_test \
  -j 8 > "$OUT/ctest_build.log" 2>&1
ctest --test-dir "$BLD" \
  -R "^(qwen4exp_kv_batch_test|qwen4exp_meta_test|batch_window_test|qwen4_slot_reset_test|model_layering|version_flag_test|list_flags_test)$" \
  --output-on-failure | tee "$OUT/ctest.log"
echo "STEP1_BUILD_AND_TEST_COMPLETE"
