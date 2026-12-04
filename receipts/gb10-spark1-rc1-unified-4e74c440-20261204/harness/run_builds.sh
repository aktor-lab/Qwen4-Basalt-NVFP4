#!/usr/bin/env bash
# Env deviations from card: private ninja on PATH; CUDACXX pinned to CUDA 13.0.88 (cmake otherwise picks /usr/bin/nvcc 12.0)
export PATH=$HOME/qwen4/ninja-pkg/bin:$PATH
export CUDACXX=/usr/local/cuda/bin/nvcc
cd $HOME/qwen4/build/optbot84-rc1
date -Is > build_started
bash ~/qwen4/rc1-cmds/base_build.sh > base_build.out 2>&1; echo BASE_RC=$? >> build_status
bash ~/qwen4/rc1-cmds/src_build.sh > src_build.out 2>&1; echo SRC_RC=$? >> build_status
date -Is > build_finished
