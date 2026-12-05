#!/usr/bin/env bash
# Item #281: sm_121a build of 89c7e73c (RC2 6278d542 + upstream 0b319831 QSA fixes) on DGX Spark #6.
# Same toolchain as parent CAS 45dcccab (nvcc 13.0.88, g++ 13.3.0, Makefiles, no ccache).
# Lasse (Maxrio9) & Niklas Lenz (Nipale-ai), equal collaborators.
set -uo pipefail
I=$HOME/qwen4-work/item281
export PATH=/usr/local/cuda/bin:$HOME/qwen4-work/item253/venv/bin:$PATH CUDACXX=/usr/local/cuda/bin/nvcc
S=$I/src; B=$I/build
mkdir -p $B
cmake -S $S -B $B -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=121a-real > $I/preseed.log 2>&1 || { echo PRESEED_FAIL; exit 1; }
bash $I/q/tools/basalt_build.sh --src $S --build $B --arch sm_121 --parent-commit 6278d54247f615a6103b7b917b87d6d173cfa13d --cas-root $HOME/qwen4-cas --jobs 16 > $I/build_cand.log 2>&1
echo BUILD_RC=$?
