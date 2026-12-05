#!/usr/bin/env bash
# Item #164 (RTX 5090 box, RTX 5090 sm_120): build candidate d77c9e3c and baseline 4e74c440 with the same toolchain,
# CPU CTest on the candidate, ptxas logs for Tier-0 comparison.
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
W=$HOME/qwen4-work/item164
CUDA=/usr/local/cuda-13.3
export PATH=$CUDA/bin:$PATH
cd "$W"
for t in cand base; do
  if [[ ! -d src-$t/.git ]]; then
    git clone -q "$HOME/qwen4-work/basalt-qwen4" "src-$t"
    git -C "src-$t" fetch -q "$W/tools/item164.bundle" "item164-$t:item164-$t"
    git -C "src-$t" checkout -q "item164-$t"
  fi
done
test "$(git -C src-cand rev-parse HEAD)" = d77c9e3c4ada6f3f6efa464d5132da921ee582e6
test "$(git -C src-base rev-parse HEAD)" = 4e74c440c1feafe52050b5a7c81c3d1e988e2bcc
command -v ccache >/dev/null && echo "ccache: yes" || echo "ccache: not installed (building without)"
nvcc --version | tail -1; g++ --version | head -1

conf() {  # $1 tag, $2 testing
  local t=$1
  CUDAFLAGS="-Xptxas=-v --threads 4" cmake -S "src-$t" -B "build-$t" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$CUDA/bin/nvcc \
    -DCMAKE_CUDA_ARCHITECTURES=120a-real -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=$2 > "conf-$t.log" 2>&1
}
conf cand ON
conf base OFF
# Both builds in parallel, 16 jobs each (32 cores).
( cmake --build build-cand -j 16 > build-cand.log 2>&1; echo "cand rc=$?" > build-cand.rc ) &
( cmake --build build-base --target basalt -j 16 > build-base.log 2>&1; echo "base rc=$?" > build-base.rc ) &
wait
cat build-cand.rc build-base.rc
grep -q "rc=0" build-cand.rc && grep -q "rc=0" build-base.rc
cp build-cand.log ptxas-d77c9e3c-sm_120.log; cp build-base.log ptxas-4e74c440-sm_120.log

echo "=== CTest -L cpu (candidate)"
ctest --test-dir build-cand -L cpu --output-on-failure 2>&1 | tee ctest.log
echo "=== qwen4_slot_reset_test direct"
B=$(find build-cand -maxdepth 3 -type f -name qwen4_slot_reset_test -executable | head -1)
"$B" 2>&1 | tee slot_reset_direct.log; echo "slot_reset_direct rc=${PIPESTATUS[0]}" | tee -a slot_reset_direct.log

mkdir -p bins
cp "$(find build-cand -maxdepth 3 -type f -name basalt -executable | head -1)" bins/basalt-cand-d77c9e3c
cp "$(find build-base -maxdepth 3 -type f -name basalt -executable | head -1)" bins/basalt-localbase-4e74c440
cp "$HOME/qwen4-work/item158-hc115-dense118/bins/basalt-base-4e74c440" bins/basalt-base-4e74c440
(cd bins && sha256sum basalt-* | tee SHA256SUMS)
echo "=== Tier-0 check-ptxas"
python3 tools/compile_stage.py check-ptxas --log ptxas-d77c9e3c-sm_120.log > tier0-cand.json; cat tier0-cand.json
python3 tools/compile_stage.py check-ptxas --log ptxas-4e74c440-sm_120.log > tier0-base.json || true
echo BUILD_DONE
