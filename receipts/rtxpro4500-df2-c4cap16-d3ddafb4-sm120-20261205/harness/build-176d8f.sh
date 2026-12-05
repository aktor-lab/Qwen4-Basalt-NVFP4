#!/bin/bash
# Item #256 build on RTX PRO 4500 box CCD1: basalt-lab RC2 d3ddafb4 (auto-DF2 default) sm_120a, Tier-0 ptxas.
# d3ddafb4 CAS 9bb44325 exists only on RTX 5090 box (unreachable from Site A); rebuild here, zero source/kernel edits.
# Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
set -euo pipefail
R=./qwen4-basalt/qwen4-basalt
W=$R/item256
SRC=$R/src-item256
B=$W/build-sm120
C=d3ddafb4cd75557d9fc17e2e5bcd7a6ae67aae3c
P=6278d54247f615a6103b7b917b87d6d173cfa13d
mkdir -p $W $R/tmp
git -C $R/src-item214 cat-file -e $C^{commit} 2>/dev/null || git -C $R/src-item214 fetch -q origin $C
if [[ ! -d $SRC/.git ]]; then
  git clone -q --shared --no-checkout $R/src-item214 $SRC
  git -C $SRC checkout -q --detach $C
fi
test "$(git -C $SRC rev-parse HEAD)" = $C
export TMPDIR=$R/tmp LD_LIBRARY_PATH=$R/overlay/lib64 PATH=$R/overlay/bin:$PATH
export CC=/usr/bin/gcc-15 CXX=/usr/bin/g++-15 CUDACXX=$R/overlay/bin/nvcc-gcc15 CUDAHOSTCXX=/usr/bin/g++-15 CUDAToolkit_ROOT=$R/overlay
export CUDAFLAGS=-Xptxas=-v
T="taskset -c 6-11,18-23"
$T cmake -S $SRC -B $B -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp -DBASALT_CUDA_CC=120 -DBASALT_NVTX=ON -DBASALT_NVTX_INCLUDE_DIR=$R/overlay/include -DBUILD_TESTING=OFF -DBASALT_BUILD_BENCH=OFF -DCUDAToolkit_ROOT=$R/overlay -DCMAKE_C_COMPILER=/usr/bin/gcc-15 -DCMAKE_CXX_COMPILER=/usr/bin/g++-15 -DCMAKE_CUDA_COMPILER=$R/overlay/bin/nvcc-gcc15 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15 -DCMAKE_CUDA_FLAGS=-Xptxas=-v > $W/configure.log 2>&1
set +e
$T <lab>/tools/basalt_build.sh --src $SRC --build $B --arch sm_120 --parent-commit $P --cas-root ~/.cache/qwen4-cas --jobs 6 > $W/build.out 2>&1
echo "BUILD_RC=$?"
set -e
tail -8 $W/build.out
BIN=$(ls -1 $SRC/bin/basalt $B/basalt 2>/dev/null | head -1)
echo "BIN=$BIN"; echo "$BIN" > $W/cand_bin.txt
PT=$(ls -1 $B/ptxas-*.log 2>/dev/null | head -1); echo "PTXAS_LOG=$PT"
set +e; python3 <lab>/tools/compile_stage.py check-ptxas --log $PT > $W/ptxas_gate.json 2>&1; echo "PTXAS_RC=$?"; set -e
grep -E '"passed"|kernels_checked|total_spill|total_stack' $W/ptxas_gate.json | head
D=$(ls ~/.cache/qwen4-cas/*/manifest.json | xargs grep -l '"commit": "d3ddafb4' | head -1 | xargs -r dirname)
if [[ -z "$D" ]]; then
  python3 <lab>/tools/compile_stage.py stage --artifact $BIN --cas-root ~/.cache/qwen4-cas --commit d3ddafb4 --parent-commit $P --sm-arch sm_120 --ptxas-log $PT > $W/cas-stage.json
  D=$HOME/.cache/qwen4-cas/$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print((d.get("staged") or d)["binary_sha256"])' $W/cas-stage.json)
  cp -f $BIN $D/basalt; chmod +x $D/basalt
fi
echo "CAS_DIR=$D"; sha256sum $D/basalt
echo BUILD_DONE
