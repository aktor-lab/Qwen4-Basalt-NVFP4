#!/bin/bash
set -euo pipefail
test "${CUDA_DEVICE_ORDER}" = PCI_BUS_ID
test "${CUDA_VISIBLE_DEVICES}" = 0
test ! -e /dev/nvidiactl
cd /work/build
/usr/bin/g++ -O3 -DNDEBUG -std=c++20 -DBASALT_CUDA_CC=120 -DBASALT_NVTX=1 \
    -I/work/src/include -isystem /usr/local/cuda/targets/x86_64-linux/include -o /work/hc-wide-test \
    /work/hc-wide-test.cpp libmodel_qwen4exp_kernels.a libkernels.a libkernels_tile.a libcore.a \
    libmodel_file.a libkernels_cpu.a libplatform.a libggml_quants.a \
    -L/usr/local/cuda/targets/x86_64-linux/lib -lcudart -lcudadevrt -lcudart_static -lrt -lpthread -ldl
