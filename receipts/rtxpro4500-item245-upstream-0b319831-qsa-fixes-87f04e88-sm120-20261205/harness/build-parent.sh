#!/bin/bash
set -euo pipefail
R=./qwen4-basalt/qwen4-basalt
export TMPDIR=$R/tmp LD_LIBRARY_PATH=$R/overlay/lib64 PATH=$R/overlay/bin:$PATH
export CC=/usr/bin/gcc-15 CXX=/usr/bin/g++-15 CUDACXX=$R/overlay/bin/nvcc-gcc15 CUDAHOSTCXX=/usr/bin/g++-15 CUDAToolkit_ROOT=$R/overlay
cmake -S $R/src-item245-parent -B $R/item245/build-parent-sm120 -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp -DBASALT_CUDA_CC=120 -DBASALT_NVTX=ON -DBASALT_NVTX_INCLUDE_DIR=$R/overlay/include -DBUILD_TESTING=ON -DBASALT_BUILD_BENCH=OFF -DCUDAToolkit_ROOT=$R/overlay -DCMAKE_C_COMPILER=/usr/bin/gcc-15 -DCMAKE_CXX_COMPILER=/usr/bin/g++-15 -DCMAKE_CUDA_COMPILER=$R/overlay/bin/nvcc-gcc15 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15
exec ~/qwen4/tools/basalt_build.sh --src $R/src-item245-parent --build $R/item245/build-parent-sm120 --arch sm_120 --parent-commit 54714cdb4437eb21bda3a18f9800921ac6688f35 --cas-root ~/.cache/qwen4-cas --force
