#!/usr/bin/env bash
# Internal run: sm_121a build of private lab engine d3ddafb4 (parent RC2 6278d542) on DGX Spark #6 (nvcc 13.0.88, g++ 13.3.0,
# cmake 3.28.3, Makefiles, no ccache: same toolchain as parent A CAS 717907b3 built on DGX Spark #4).
# Lasse (Maxrio9) & Niklas Lenz (Nipale-ai), equal collaborators.
set -uo pipefail
I=$HOME/qwen4-work/run
export PATH=/usr/local/cuda/bin:$I/venv/bin:$PATH CUDACXX=/usr/local/cuda/bin/nvcc
S=$I/src; B=$I/build-d3ddafb4-sm121
mkdir -p $B $HOME/qwen4-cas
cmake -S $S -B $B -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=121a-real > $I/preseed.log 2>&1 || { echo PRESEED_FAIL; exit 1; }
bash $I/qwen4/tools/basalt_build.sh --src $S --build $B --arch sm_121 --parent-commit 6278d54247f615a6103b7b917b87d6d173cfa13d --cas-root $HOME/qwen4-cas --jobs 16 > $I/build.log 2>&1
echo BUILD_RC=$?
