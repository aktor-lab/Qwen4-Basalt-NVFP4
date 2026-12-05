#!/usr/bin/env bash
set -euo pipefail
W=$HOME/qwen4-work
export PATH=/usr/local/cuda/bin:$PATH CUDACXX=/usr/local/cuda/bin/nvcc
B=$HOME/qwen4/tools/basalt_build.sh
for x in c05ea5b2 6278d542; do mkdir -p $W/build-item251-$x-sm121; cmake -S $W/wt-item251-$x -B $W/build-item251-$x-sm121 -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=121a-real > $W/item251/preseed_$x.log 2>&1 || { echo PRESEED_FAIL $x; tail -20 $W/item251/preseed_$x.log; exit 1; }; done
bash $B --src $W/wt-item251-c05ea5b2 --build $W/build-item251-c05ea5b2-sm121 --arch sm_121 --parent-commit 6278d54247f615a6103b7b917b87d6d173cfa13d --cas-root $HOME/qwen4-cas --jobs 16 > $W/item251/build_c05ea5b2.log 2>&1
echo CAND_DONE
bash $B --src $W/wt-item251-6278d542 --build $W/build-item251-6278d542-sm121 --arch sm_121 --parent-commit 26320e2b95581676ef9f8a4e35dd75b881ef867f --cas-root $HOME/qwen4-cas --jobs 16 > $W/item251/build_6278d542.log 2>&1
echo PARENT_DONE
