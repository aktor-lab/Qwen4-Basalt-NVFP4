#!/bin/bash
# Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Internal run diagnostics inside the debian:13 builder (CCD1-pinned):
#  1. parent 40b560297b native_grouped_parity (is the "plan: 7 entries > cap 4" exit inherited?)
#  2. candidate 60b5cf6c73 + one-line DDTree tree_accepted fix (uncommitted diagnostic, NOT the gated artifact)
set -euo pipefail
cd /work
git config --global --add safe.directory /work/src
export CCACHE_DIR=/work/ccache CCACHE_CPP2=true CCACHE_SLOPPINESS=file_macro,time_macros CCACHE_BASEDIR=/work
export PATH=/usr/local/cuda-13/bin:$PATH
CM="-G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13/bin/nvcc -DCMAKE_CUDA_FLAGS=-Xptxas=-v -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_C_COMPILER_LAUNCHER=ccache"
git -C src checkout -q --detach 40b560297b5a9730c86497d266a8801aacdb2d17
rm -rf build-parent-ngp
cmake -S src -B build-parent-ngp $CM > out/configure-parent-ngp.log 2>&1
nice -n 15 cmake --build build-parent-ngp --target native_grouped_parity -j10 > out/build-parent-ngp.log 2>&1
cp "$(find build-parent-ngp src/bin -maxdepth 3 -name native_grouped_parity -type f -newer out/configure-parent-ngp.log | head -1)" out/parent.native_grouped_parity
echo DONE parent-ngp
git -C src checkout -q --detach 60b5cf6c73c79376f404d514e1f64e85408dc11c
sed -i "s|\*r.tree_accepted = tree_keep;|*r.tree_accepted = tree_keep - 1;   // internal run diagnostic: accepted drafts, not kept rows|" src/src/models/qwen4exp/serve/qfn_solo.cpp
git -C src diff > out/treefix-diag.patch
nice -n 15 cmake --build build-c2wd --target basalt -j10 > out/build-c2wd-treefix.log 2>&1
cp src/bin/basalt out/c2wd-treefix
git -C src checkout -q -- src/models/qwen4exp/serve/qfn_solo.cpp
sha256sum out/c2wd-treefix out/parent.native_grouped_parity > out/diag-i8.sha256
echo DONE treefix
