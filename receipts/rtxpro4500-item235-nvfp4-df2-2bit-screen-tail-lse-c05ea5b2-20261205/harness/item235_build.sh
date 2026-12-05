#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=""
export CC=/usr/bin/gcc-15
export CXX=/usr/bin/g++-15
export CUDACXX=./qwen4-basalt/qwen4-basalt/overlay/bin/nvcc-gcc15
export LD_LIBRARY_PATH="./qwen4-basalt/qwen4-basalt/overlay/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export BASALT_MODELS=qwen4exp

QB="./qwen4-basalt/qwen4-basalt"
OUT="$QB/item235-df2-screen-tail-lse"
CAS="$HOME/.cache/qwen4-cas"
TMPBASE="/tmp/item235-build"
REPO="$TMPBASE/repo"
mkdir -p "$OUT" "$CAS" "$TMPBASE"

RC2_FULL="6278d54247f615a6103b7b917b87d6d173cfa13d"
RC2_SHORT="6278d542"
RC1_FULL="4e74c440c1feafe52050b5a7c81c3d1e988e2bcc"
REBASED_FULL="84a9e50b94474333d298c3d7287198cac8d9fd2a"
REBASED_SHORT="84a9e50b"
REBASED_PARENT="165cd3cc33c25e105fe1ac1fcd2c7cb462b35a7f"

echo "=== 1. Prepare /tmp shared clone from $QB/basalt-src ==="
rm -rf "$REPO"
git clone --local --shared --no-checkout "$QB/basalt-src" "$REPO"
git -C "$REPO" fetch /tmp/item235.bundle \
  "opt/qwen4-rc2-df2-2bit-screen-tail-lse:refs/heads/rc2-screen-tail-lse" \
  "release/qwen4-rc2-unified:refs/heads/rc2-unified" \
  "opt/qwen4-df2-2bit-screen-tail-lse:refs/heads/rc1-screen-tail-lse" || \
  git -C "$REPO" fetch /tmp/item235.bundle HEAD
# Ensure all commits are present
git -C "$REPO" rev-parse --verify "${RC2_FULL}^{commit}"
git -C "$REPO" rev-parse --verify "${REBASED_FULL}^{commit}"

build_and_stage() {
  local label="$1"
  local commit_full="$2"
  local commit_short="$3"
  local parent_full="$4"
  local src_dir="$TMPBASE/src-${label}"
  local bld_dir="$TMPBASE/bld-${label}"

  echo "=== Building ${label} (${commit_short}) on $(hostname -s) ==="
  rm -rf "$src_dir" "$bld_dir"
  git -C "$REPO" worktree add --detach "$src_dir" "$commit_full"
  mkdir -p "$bld_dir"
  cat > "$bld_dir/CMakeCache.txt" <<'EOF'
BASALT_MODELS:STRING=qwen4exp
EOF

  # Run official ~/qwen4/tools/basalt_build.sh (basalt links to $src_dir/bin/basalt)
  set +e
  "$HOME/qwen4/tools/basalt_build.sh" \
    --src "$src_dir" \
    --build "$bld_dir" \
    --arch sm_120 \
    --parent-commit "$parent_full" \
    --cas-root "$CAS" \
    --jobs 6 > "$OUT/build-${label}.log" 2>&1
  local brc=$?
  set -e

  local bin_path="$src_dir/bin/basalt"
  if [[ ! -x "$bin_path" ]]; then
    echo "ERROR: build failed for ${label} (rc=${brc}), binary missing at $bin_path" >&2
    tail -n 80 "$OUT/build-${label}.log" >&2
    exit 1
  fi
  echo "Built ${label}: $bin_path (basalt_build.sh rc=${brc})"

  # Force uncached compile of dflash2_q4.cu to capture complete sm_120a ptxas report for every kernel in dflash2_q4.cu
  echo "=== Capturing fresh sm_120a ptxas log for dflash2_q4.cu (${label}) ==="
  find "$bld_dir" -name 'dflash2_q4.cu.o' -delete
  CCACHE_DISABLE=1 cmake --build "$bld_dir" --target model_qwen4exp_kernels -j 2 \
    > "$OUT/ptxas-dflash2_q4-${label}.log" 2>&1
  set +e
  python3 "$HOME/qwen4/tools/compile_stage.py" check-ptxas \
    --log "$OUT/ptxas-dflash2_q4-${label}.log" \
    > "$OUT/tier0-dflash2_q4-${label}.json"
  local gate_rc=$?
  set -e
  echo "Tier-0 dflash2_q4 check-ptxas (${label}) rc=${gate_rc}"
  cat "$OUT/tier0-dflash2_q4-${label}.json"
  if [[ "$gate_rc" -ne 0 ]]; then
    echo "ERROR: Tier-0 ptxas gate FAILED for ${label} (spills/stack/smem violation)!" >&2
    exit "$gate_rc"
  fi

  # Stage into CAS with manifest + binary
  local digest
  digest="$(sha256sum "$bin_path" | awk '{print $1}')"
  echo "SHA256(${label})=${digest}"
  python3 "$HOME/qwen4/tools/compile_stage.py" stage \
    --artifact "$bin_path" \
    --cas-root "$CAS" \
    --commit "$commit_short" \
    --parent-commit "$parent_full" \
    --sm-arch sm_120 \
    --ptxas-log "$OUT/ptxas-dflash2_q4-${label}.log" \
    > "$OUT/cas-stage-${label}.json"
  cp -f "$bin_path" "$CAS/$digest/basalt"
  chmod +x "$CAS/$digest/basalt"
  cp -f "$OUT/ptxas-dflash2_q4-${label}.log" "$CAS/$digest/ptxas-dflash2_q4-${commit_short}-sm_120.log"
  cp -f "$OUT/tier0-dflash2_q4-${label}.json" "$CAS/$digest/tier0.json"

  # Build & run CPU tests on the rebased candidate
  if [[ "$label" == "rebased" ]]; then
    echo "=== Running CPU CTests (df2_head_screen_cpu_test + qwen4_slot_reset_test) ==="
    cmake --build "$bld_dir" --target df2_head_screen_cpu_test qwen4_slot_reset_test -j 6 \
      > "$OUT/ctest-build.log" 2>&1
    ctest --test-dir "$bld_dir" -R "df2_head_screen_cpu_test|qwen4_slot_reset_test" --output-on-failure \
      | tee "$OUT/ctest.log"
    "$bld_dir/df2_head_screen_cpu_test" && echo "DIRECT_DF2_HEAD_SCREEN_CPU_TEST=PASS"
    "$bld_dir/qwen4_slot_reset_test" && echo "DIRECT_QWEN4_SLOT_RESET_TEST=PASS"
  fi

  # Free /tmp space before next build
  git -C "$REPO" worktree remove --force "$src_dir" || rm -rf "$src_dir"
  rm -rf "$bld_dir"
}

build_and_stage "rc2" "$RC2_FULL" "$RC2_SHORT" "$RC1_FULL"
build_and_stage "rebased" "$REBASED_FULL" "$REBASED_SHORT" "$REBASED_PARENT"

rm -rf "$TMPBASE"
echo "ITEM235_BUILD_ALL_COMPLETE"
