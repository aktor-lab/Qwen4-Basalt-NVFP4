#!/bin/bash
# Item #278 build on omarchy-itxed CCD1: basalt-lab cea5baa9 (d72817f5 c=8 DF2-NVFP4 exactness fix + auto-DF2 default)
# + toolchain-matched parent RC2 6278d542, sm_120a (overlay CUDA nvcc-gcc15 + g++-15), BUILD_TESTING=ON, zero source edits.
# Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
set -euo pipefail
R=./qwen4-basalt/qwen4-basalt
H=$HOME/q4b-item278
W=$H/work
mkdir -p $W $H/tmp
export TMPDIR=$H/tmp LD_LIBRARY_PATH=$R/overlay/lib64 PATH=$R/overlay/bin:$PATH
export CC=/usr/bin/gcc-15 CXX=/usr/bin/g++-15 CUDACXX=$R/overlay/bin/nvcc-gcc15 CUDAHOSTCXX=/usr/bin/g++-15 CUDAToolkit_ROOT=$R/overlay
T="taskset -c 6-11,18-23"
TESTS="mid_chain_parity dense_tc_parity ple_win_parity"
build_one() { # name commit parent
  local n=$1 c=$2 p=$3 src=$H/src-$1 b=$H/build-$1
  test "$(git -C $src rev-parse HEAD)" = $c
  $T cmake -S $src -B $b -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp -DBASALT_CUDA_CC=120 -DBASALT_NVTX=ON \
    -DBASALT_NVTX_INCLUDE_DIR=$R/overlay/include -DBUILD_TESTING=ON -DBASALT_BUILD_BENCH=OFF -DCUDAToolkit_ROOT=$R/overlay \
    -DCMAKE_C_COMPILER=/usr/bin/gcc-15 -DCMAKE_CXX_COMPILER=/usr/bin/g++-15 -DCMAKE_CUDA_COMPILER=$R/overlay/bin/nvcc-gcc15 \
    -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15 -DCMAKE_CUDA_FLAGS=-Xptxas=-v > $W/configure-$n.log 2>&1
  set +e
  $T ~/qwen4/tools/basalt_build.sh --src $src --build $b --arch sm_120 --parent-commit $p --cas-root ~/.cache/qwen4-cas --jobs 6 --force > $W/build-$n.out 2>&1
  echo "BUILD_RC_$n=$?"
  set -e
  tail -4 $W/build-$n.out
  local bin; bin=$(python3 ~/qwen4/tools/compile_stage.py find-binary --build-dir $b --target basalt --src-dir $src)
  local pt; pt=$(ls -1 $b/ptxas-*-sm_120.log | head -1)
  set +e; python3 ~/qwen4/tools/compile_stage.py check-ptxas --log $pt > $W/ptxas_gate-$n.json 2>&1; echo "PTXAS_RC_$n=$?"; set -e
  local s=$(sha256sum $bin | cut -d' ' -f1)
  if [[ ! -x ~/.cache/qwen4-cas/$s/basalt ]]; then
    python3 ~/qwen4/tools/compile_stage.py stage --artifact $bin --cas-root ~/.cache/qwen4-cas --commit ${c:0:8} --parent-commit $p \
      --sm-arch sm_120 --ptxas-log $pt --build-dir $b > $W/cas-stage-$n.json 2>&1 || true
    mkdir -p ~/.cache/qwen4-cas/$s; cp -fL $bin ~/.cache/qwen4-cas/$s/basalt; chmod +x ~/.cache/qwen4-cas/$s/basalt
  fi
  echo "$HOME/.cache/qwen4-cas/$s/basalt" > $W/bin-$n.txt
  echo "CAS_$n=$s"
  local t=$TESTS; [[ $n == cand ]] && t="$TESTS qwen4exp_drafter_default_test"
  $T cmake --build $b -j 6 --target $t > $W/tests-$n.out 2>&1; echo "TESTS_BUILD_RC_$n=$?"
}
build_one parent 6278d54247f615a6103b7b917b87d6d173cfa13d 26320e2b95581676ef9f8a4e35dd75b881ef867f
build_one cand cea5baa9b1fa5a67bdb62815c7d23471f8fbaa72 6278d54247f615a6103b7b917b87d6d173cfa13d
df -h $HOME | tail -1
echo BUILD_DONE
