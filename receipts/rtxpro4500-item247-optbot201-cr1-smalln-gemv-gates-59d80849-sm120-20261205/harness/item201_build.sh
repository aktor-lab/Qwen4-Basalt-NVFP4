#!/bin/bash
# Item #247 (Item201 CR-1) build on omarchy-itxed CCD1: 59d80849 sm_120a, ctest + Tier-0 ptxas.
# Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
set -euo pipefail
R=./qwen4-basalt/qwen4-basalt
W=$R/item201
SRC=$R/src-item201
B=$W/build-sm120
mkdir -p $W
if [[ ! -d $SRC/.git ]]; then
  git clone -q --shared --no-checkout $R/src-item214 $SRC
  git -C $SRC checkout -q --detach 59d808499a9445b494770f6e61606cb74bc1219e
fi
test "$(git -C $SRC rev-parse HEAD)" = 59d808499a9445b494770f6e61606cb74bc1219e
export TMPDIR=$R/tmp LD_LIBRARY_PATH=$R/overlay/lib64 PATH=$R/overlay/bin:$PATH
export CC=/usr/bin/gcc-15 CXX=/usr/bin/g++-15 CUDACXX=$R/overlay/bin/nvcc-gcc15 CUDAHOSTCXX=/usr/bin/g++-15 CUDAToolkit_ROOT=$R/overlay
T="taskset -c 6-11,18-23"
$T cmake -S $SRC -B $B -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp -DBASALT_CUDA_CC=120 -DBASALT_NVTX=ON -DBASALT_NVTX_INCLUDE_DIR=$R/overlay/include -DBUILD_TESTING=ON -DBASALT_BUILD_BENCH=OFF -DCUDAToolkit_ROOT=$R/overlay -DCMAKE_C_COMPILER=/usr/bin/gcc-15 -DCMAKE_CXX_COMPILER=/usr/bin/g++-15 -DCMAKE_CUDA_COMPILER=$R/overlay/bin/nvcc-gcc15 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15 > $W/configure.log 2>&1
set +e
$T ~/qwen4/tools/basalt_build.sh --src $SRC --build $B --arch sm_120 --parent-commit e9cbba9f6632c4bcf2d9cfea40014f59b9d77333 --cas-root ~/.cache/qwen4-cas --jobs 6 > $W/build.out 2>&1
echo "BUILD_RC=$?"
set -e
tail -5 $W/build.out
$T cmake --build $B --target qwen4exp_cr1_smalln_gates_test -j 6 > $W/test-build.out 2>&1
ctest --test-dir $B --output-on-failure -R qwen4exp_cr1_smalln_gates_test > $W/ctest.out 2>&1; echo "CTEST_RC=$?"
tail -5 $W/ctest.out
BIN=$(ls -1 $SRC/bin/basalt $B/basalt 2>/dev/null | head -1)
echo "BIN=$BIN"
PT=$B/ptxas-59d80849-sm_120.log
set +e; python3 ~/qwen4/tools/compile_stage.py check-ptxas --log $PT > $W/ptxas_gate.json 2>&1; echo "PTXAS_RC=$?"; set -e
if ! ls ~/.cache/qwen4-cas/*/manifest.json | xargs grep -l '"commit": "59d80849"' >/dev/null 2>&1; then
  python3 ~/qwen4/tools/compile_stage.py stage --artifact $BIN --cas-root ~/.cache/qwen4-cas --commit 59d80849 --parent-commit e9cbba9f6632c4bcf2d9cfea40014f59b9d77333 --sm-arch sm_120 --ptxas-log $PT > $W/cas-stage.json
  D=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print((d.get("staged") or d)["binary_sha256"])' $W/cas-stage.json)
  cp -f $BIN ~/.cache/qwen4-cas/$D/basalt; chmod +x ~/.cache/qwen4-cas/$D/basalt; echo "CAS_STAGED=$D"
fi
grep -E '"passed"|kernels_checked|total_spill|max_smem_bytes"|max_registers' $W/ptxas_gate.json | head
grep -E "dense_tc_one_splitk|gates_wide|dense_tc_one_kernel" -A2 $PT | grep -E "Compiling|registers|spill" | head -30
echo BUILD_DONE
