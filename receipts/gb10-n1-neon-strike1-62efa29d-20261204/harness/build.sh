#!/usr/bin/env bash
# Internal run build: 62efa29d sm_121a on DGX Spark #1 Grace cores 12-19, relative Tier-0 ptxas diff vs 4e74c440, CPU CTest (-L cpu).
set -u
W=$HOME/qwen4/build/neon62-s1
C=62efa29daa75f19cee7ca64c5e4896ee6bc0cf24
export PATH=/usr/local/cuda/bin:$HOME/qwen4/ninja-pkg/bin:$PATH
export CUDACXX=/usr/local/cuda/bin/nvcc
export CCACHE_DIR=$HOME/qwen4-ccache
cd $W && rm -rf build-src && mkdir build-src && printf "BASALT_MODELS:STRING=qwen4exp\nBASALT_NVTX:BOOL=ON\nBASALT_BUILD_BENCH:BOOL=OFF\nBUILD_TESTING:BOOL=ON\n" > build-src/CMakeCache.txt
taskset -c 12-19 bash $HOME/qwen4/tools/basalt_build.sh --src $W/src --build $W/build-src --arch sm_121 \
  --parent-commit 4e74c440c1feafe52050b5a7c81c3d1e988e2bcc --cas-root $HOME/qwen4-cas --target basalt --jobs 8 > build.out 2>&1
echo "BUILD_RC=$?" | tee build_status
ls -la $W/src/bin/basalt || { echo "NO_BINARY"; exit 2; }
grep -E "CMAKE_CUDA_ARCHITECTURES|BASALT_MODELS" $W/build-src/CMakeCache.txt
python3 $HOME/qwen4/build/optbot84-rc1/ptxas-diff.py $HOME/qwen4/build/optbot84-rc1/rc-basalt-ptxas.log $W/build-src/ptxas-${C}-sm_121.log > tier0.json
echo "TIER0_RC=$?" | tee -a build_status
head -c 3000 tier0.json; echo
taskset -c 12-19 cmake --build $W/build-src -j 8 > ctest_build.out 2>&1
echo "CTEST_BUILD_RC=$?" | tee -a build_status
taskset -c 12-19 ctest --test-dir $W/build-src -L cpu --output-on-failure > ctest.out 2>&1
echo "CTEST_RC=$?" | tee -a build_status
tail -15 ctest.out
sha256sum $W/src/bin/basalt
ls -la $HOME/qwen4-cas/$(sha256sum $W/src/bin/basalt | cut -d" " -f1)/ 2>&1
echo BUILD_SCRIPT_DONE
