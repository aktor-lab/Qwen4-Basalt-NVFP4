#!/bin/bash
# Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Internal run: inside the debian:13 builder container (CCD1-pinned). Own build dir so the ninja log holds every object.
set -euo pipefail
name=$1; sha=$2
cd /work
git config --global --add safe.directory /work/src
git -C src checkout -q --detach "$sha"
export CCACHE_DIR=/work/ccache CCACHE_CPP2=true CCACHE_SLOPPINESS=file_macro,time_macros CCACHE_BASEDIR=/work
export PATH=/usr/local/cuda-13/bin:$PATH
rm -rf build-$name
cmake -S src -B build-$name -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13/bin/nvcc -DCMAKE_CUDA_FLAGS=-Xptxas=-v -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_C_COMPILER_LAUNCHER=ccache > out/configure-$name.log 2>&1
nice -n 15 cmake --build build-$name --target basalt native_grouped_parity q80_vhead_parity -j${JOBS:-10} > out/build-$name.log 2>&1
cp src/bin/basalt out/$name
for t in native_grouped_parity q80_vhead_parity; do f=$(find build-$name src/bin -maxdepth 3 -name $t -type f | head -1); cp "$f" out/$name.$t; done
sha256sum out/$name out/$name.native_grouped_parity out/$name.q80_vhead_parity > out/$name.sha256
git -C src rev-parse HEAD > out/$name.commit
ccache -s | head -8 > out/ccache-$name.txt
echo DONE $name
