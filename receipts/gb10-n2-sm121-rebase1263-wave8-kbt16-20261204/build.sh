#!/usr/bin/env bash
# Item 19 build: sm_121 (BASALT_CUDA_CC=121), -j12, ccache, ptxas -v
set -euo pipefail
W=$HOME/qwen4-work
export PATH=/usr/local/cuda/bin:$PATH
export CCACHE_DIR=$W/ccache CCACHE_NOHASHDIR=1 CCACHE_MAXSIZE=30G
for tag in base-40b56029 cand-6bd4e414; do
  src=$W/wt-item19-$tag; bld=$W/build-item19-$tag
  export CCACHE_BASEDIR=$src
  cmake -S $src -B $bld -DCMAKE_BUILD_TYPE=Release -DBASALT_CUDA_CC=121 -DBASALT_MODELS=qwen4exp \
    -DBUILD_TESTING=ON -DCMAKE_CUDA_FLAGS=-Xptxas=-v \
    -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
    > $W/item19/config-$tag.log 2>&1
  t0=$(date +%s)
  cmake --build $bld -j12 --target basalt fp4_dense_tma_test hc_fused_parity mid_chain_parity > $W/item19/build-$tag.log 2>&1
  echo "$tag build_s=$(( $(date +%s)-t0 ))" >> $W/item19/build-times.txt
done
echo ALLDONE >> $W/item19/build-times.txt
