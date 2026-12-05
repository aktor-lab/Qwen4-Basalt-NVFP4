#!/usr/bin/env bash
# Env deviations from card: private ninja on PATH; CUDACXX pinned to CUDA 13.0.88 (cmake otherwise picks /usr/bin/nvcc 12.0)
export PATH=<lab>/ninja-pkg/bin:$PATH
export CUDACXX=/usr/local/cuda/bin/nvcc
cd <lab>/build/run-rc1
date -Is > build_started
bash <lab>/rc1-cmds/base_build.sh > base_build.out 2>&1; echo BASE_RC=$? >> build_status
bash <lab>/rc1-cmds/src_build.sh > src_build.out 2>&1; echo SRC_RC=$? >> build_status
date -Is > build_finished
