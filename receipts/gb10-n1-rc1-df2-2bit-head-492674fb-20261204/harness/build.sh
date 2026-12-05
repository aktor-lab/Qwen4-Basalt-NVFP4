#!/usr/bin/env bash
# optbot143 build: 492674fb sm_121a on DGX Spark #1 Grace cores 12-19, then relative Tier-0 ptxas diff vs 4e74c440.
set -u
W=$HOME/qwen4/build/optbot143-df2
export PATH=/usr/local/cuda/bin:$HOME/qwen4/ninja-pkg/bin:$PATH
export CUDACXX=/usr/local/cuda/bin/nvcc
export CCACHE_DIR=$HOME/qwen4-ccache
cd $W && rm -rf build-src && mkdir build-src && printf "BASALT_MODELS:STRING=qwen4exp\nBASALT_NVTX:BOOL=ON\nBASALT_BUILD_BENCH:BOOL=OFF\n" > build-src/CMakeCache.txt
taskset -c 12-19 bash $HOME/qwen4/tools/basalt_build.sh --src $W/src --build $W/build-src --arch sm_121 \
  --parent-commit 4e74c440c1feafe52050b5a7c81c3d1e988e2bcc --cas-root $HOME/qwen4-cas --target basalt --jobs 8 > build.out 2>&1
echo "BUILD_RC=$?" | tee build_status
python3 $HOME/qwen4/build/optbot84-rc1/ptxas-diff.py $HOME/qwen4/build/optbot84-rc1/rc-basalt-ptxas.log $W/build-src/ptxas-492674fb-sm_121.log > tier0.json
echo "TIER0_RC=$?" | tee -a build_status
cat tier0.json | head -30
sha256sum $W/src/bin/basalt   # the tree links to src/bin/basalt; basalt_build.sh find misses it (BUILD_RC=1 after a full link), staged to CAS by hand
