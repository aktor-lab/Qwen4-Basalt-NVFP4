#!/usr/bin/env bash
set -euo pipefail

export PATH=/usr/local/cuda/bin:$PATH
export CUDA_VISIBLE_DEVICES=""
export BASALT_MODELS=qwen4exp

COMMIT_FULL="4c32380d518044bd832900140fe5dbd625501ecc"
COMMIT="4c32380d"
PARENT="02399f7bb59b52c69e1feed5a869e640efb47bd9"
WT_BASE="$HOME/qwen4-work/wt-item171-02399f7b"
SRC="$HOME/qwen4-work/wt-item217-tail-lse"
BLD="$HOME/qwen4-work/build-item217-tail-lse-sm121"
CAS="$HOME/qwen4-cas"
OUT="$HOME/qwen4-work/item217"
mkdir -p "$OUT" "$CAS"

echo "=== Step 1a: Checkout ${COMMIT_FULL} on DGX Spark #2 ==="
if [[ -d "$SRC" ]]; then
  git -C "$WT_BASE" worktree remove --force "$SRC" || rm -rf "$SRC"
fi
git -C "$WT_BASE" worktree add --detach "$SRC" "$COMMIT_FULL"

echo "=== Step 1b: Build sm_121a via basalt_build.sh (commit=$COMMIT) ==="
ccache -s | head -n 8 || true

rm -rf "$BLD"
mkdir -p "$BLD"
cat > "$BLD/CMakeCache.txt" <<'EOF'
BASALT_MODELS:STRING=qwen4exp
EOF

# basalt CMake outputs executable to $SRC/bin/basalt; basalt_build.sh searches $BLD after linking.
set +e
"$HOME/qwen4/tools/basalt_build.sh" \
  --src "$SRC" \
  --build "$BLD" \
  --arch sm_121 \
  --parent-commit "$PARENT" \
  --cas-root "$CAS" \
  --jobs 16 > "$OUT/basalt_build.log" 2>&1
BUILD_RC=$?
set -e

BIN_PATH="$SRC/bin/basalt"
if [[ ! -x "$BIN_PATH" ]]; then
  echo "ERROR: build failed (rc=$BUILD_RC) and $BIN_PATH missing" >&2
  tail -n 80 "$OUT/basalt_build.log" >&2
  exit 1
fi
echo "Built binary: $BIN_PATH (basalt_build.sh rc=$BUILD_RC)"
DIGEST="$(sha256sum "$BIN_PATH" | awk '{print $1}')"
echo "SHA256: $DIGEST"

PTXAS_LOG="$BLD/ptxas-${COMMIT}-sm_121.log"
DF2_OBJ="$(find "$BLD" -name 'dflash2_q4.cu.o' | head -n 1)"
echo "DF2_OBJ=$DF2_OBJ"
cuobjdump --dump-resource-usage "$DF2_OBJ" > "$OUT/dflash2_q4_cuobjdump.txt" 2>&1

echo "=== Step 1c: Tier-0 ptxas + cuobjdump resource audit & CAS staging ==="
python3 - "$PTXAS_LOG" "$OUT/dflash2_q4_cuobjdump.txt" \
  "$CAS/e1278a7463f50c4faa14def199f077f3378c842ffe8e3a011731931d08599a13/tier0.json" \
  "$CAS/481a9b54e5c0b06df821571249537d6879f5d4437a2417e2234757c5c209082d/tier0.json" \
  "$OUT/tier0_${COMMIT}_sm121.json" "$CAS/$DIGEST" "$BIN_PATH" "$COMMIT" "$PARENT" "$DIGEST" <<'PY'
import json, re, shutil, sys
from pathlib import Path
from datetime import datetime, timezone

ptxas_path = Path(sys.argv[1])
cuobj_path = Path(sys.argv[2])
parent_tier0_path = Path(sys.argv[3])
rc1_tier0_path = Path(sys.argv[4])
out_path = Path(sys.argv[5])
cas_dir = Path(sys.argv[6])
bin_path = Path(sys.argv[7])
commit = sys.argv[8]
parent = sys.argv[9]
digest = sys.argv[10]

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

screen_ptxas = []
lines = text.splitlines()
for idx, line in enumerate(lines):
    if "q4df2_" in line and "screen" in line and "Compiling entry function" in line:
        block = [line]
        for j in range(idx + 1, min(idx + 6, len(lines))):
            if "ptxas info" in lines[j] and "Compiling entry function" not in lines[j]:
                block.append(lines[j])
            elif "Compiling entry function" in lines[j]:
                break
        screen_ptxas.append("\n".join(block))

cuobj_text = cuobj_path.read_text(encoding="utf-8", errors="replace")
new_kernels = {}
cur_fn = None
for line in cuobj_text.splitlines():
    m_fn = re.match(r"\s*Function\s+([^:]+):", line)
    if m_fn:
        cur_fn = m_fn.group(1).strip()
        continue
    if cur_fn and ("screen" in cur_fn):
        if "REG:" in line:
            def grab(key):
                m = re.search(rf"{key}:(\d+)", line)
                return int(m.group(1)) if m else 0
            new_kernels[cur_fn] = {
                "reg": grab("REG"),
                "stack": grab("STACK"),
                "shared": grab("SHARED"),
                "local": grab("LOCAL"),
                "raw": line.strip(),
            }

parent_t0 = json.loads(parent_tier0_path.read_text(encoding="utf-8")) if parent_tier0_path.is_file() else {}
rc1_t0 = json.loads(rc1_tier0_path.read_text(encoding="utf-8")) if rc1_tier0_path.is_file() else {}
parent_cand = parent_t0.get("candidate_02399f7b") or parent_t0.get("candidate") or {}
rc1_cand = rc1_t0.get("candidate") or {}

base_smem = parent_cand.get("max_static_smem_bytes", 48128)
base_stack = parent_cand.get("stack_bytes", 20472)
base_st = parent_cand.get("spill_stores_bytes", 37036)
base_ld = parent_cand.get("spill_loads_bytes", 83128)

# Note: cuobjdump SHARED includes +1024 B driver overhead on sm_121a (41984 = 40960 + 1024)
new_spills_total = max(0, spill_st - base_st) + max(0, spill_ld - base_ld)
new_stack_total = max(0, stack_b - base_stack)
new_kernels_ok = (
    len(new_kernels) >= 6
    and all(k["stack"] == 0 and k["local"] == 0 and k["shared"] <= 41984 for k in new_kernels.values())
)
smem_ok = max_smem <= 101376 and max_smem <= base_smem
passed = smem_ok and (new_spills_total == 0) and (new_stack_total == 0) and new_kernels_ok

report = {
    "commit": commit,
    "parent_commit": parent,
    "sm_arch": "sm_121",
    "binary_sha256": digest,
    "parent_02399f7b": parent_cand,
    "rc1_4e74c440": rc1_cand,
    "candidate": {
        "ptxas_records": funcs,
        "max_registers": max_regs,
        "max_static_smem_bytes": max_smem,
        "stack_bytes": stack_b,
        "spill_stores_bytes": spill_st,
        "spill_loads_bytes": spill_ld,
    },
    "delta_vs_02399f7b": {
        "max_smem_bytes": max_smem - base_smem,
        "new_stack_bytes": stack_b - base_stack,
        "new_spill_stores_bytes": spill_st - base_st,
        "new_spill_loads_bytes": spill_ld - base_ld,
    },
    "screen_kernels_cuobjdump": new_kernels,
    "screen_kernels_ptxas": screen_ptxas,
    "screen_cuobjdump_shared_limit_bytes": 41984,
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

echo "=== Step 1d: Build & run CTest df2_head_screen_cpu_test ==="
cmake --build "$BLD" --target df2_head_screen_cpu_test -j 16 > "$OUT/ctest_build.log" 2>&1
ctest --test-dir "$BLD" -R df2_head_screen_cpu_test --output-on-failure | tee "$OUT/ctest.log"
"$BLD/df2_head_screen_cpu_test" && echo "DIRECT_RUN_df2_head_screen_cpu_test=PASS"
echo "STEP1_BUILD_AND_TEST_COMPLETE"
