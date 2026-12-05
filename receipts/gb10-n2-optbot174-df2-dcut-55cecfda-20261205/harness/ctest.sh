#!/usr/bin/env bash
set -euo pipefail

export PATH=/usr/local/cuda/bin:$PATH
export CUDACXX=/usr/local/cuda/bin/nvcc
export CUDA_VISIBLE_DEVICES=""
export BASALT_MODELS=qwen4exp

SRC="$HOME/qwen4-work/wt-item186-55cecfda"
BLD="$HOME/qwen4-work/build-item186-55cecfda-sm121"
OUT="$HOME/qwen4-work/item186"

taskset -c 12-19 cmake -S "$SRC" -B "$BLD" -DBUILD_TESTING=ON > "$OUT/ctest_cfg.log" 2>&1
taskset -c 12-19 cmake --build "$BLD" --target program_header_tests batch_window_test -j 8 > "$OUT/ctest_build.log" 2>&1
ctest --test-dir "$BLD" -R "^(program_header_tests|batch_window_test)$" --output-on-failure | tee "$OUT/ctest.log"

PROG_TEST_BIN="$(find "$BLD" "$SRC/bin" -maxdepth 3 -type f -name program_header_tests -executable 2>/dev/null | head -n 1)"
if [[ -n "$PROG_TEST_BIN" ]]; then
  echo "Running $PROG_TEST_BIN batch_plan directly..."
  "$PROG_TEST_BIN" batch_plan | tee "$OUT/batch_plan_direct.log"
fi
echo "CTEST_PASS_COMPLETE"
