#!/usr/bin/env bash
# Item #187: matched sm_121a pair on DGX Spark #1 Grace cores 12-19: base d77c9e3c4a vs stacked RC 817913cb (4cec02b5 cherry-picked onto d77c9e3c).
# Baseline-relative Tier-0 ptxas diff (0 new spills, <=99 KiB static smem), CPU CTest (-L cpu), stage both into ~/qwen4-cas.
set -u
W=$HOME/qwen4/build/rc187
BASE=d77c9e3c4ada6f3f6efa464d5132da921ee582e6
CAND=$(git -C $W/src rev-parse HEAD)
export PATH=/usr/local/cuda/bin:$HOME/qwen4/ninja-pkg/bin:$PATH
export CUDACXX=/usr/local/cuda/bin/nvcc
export CCACHE_DIR=$HOME/qwen4-ccache
cd $W
[ -d base/.git ] || [ -f base/.git ] || git -C src worktree add --detach $W/base $BASE
echo "base=$(git -C base rev-parse HEAD) cand=$CAND"
nvcc --version | tail -1
rm -f build_status
bld() { side=$1 parent=$2
  rm -rf build-$side && mkdir build-$side
  printf "BASALT_MODELS:STRING=qwen4exp\nBASALT_NVTX:BOOL=ON\nBASALT_BUILD_BENCH:BOOL=OFF\nBUILD_TESTING:BOOL=ON\nCMAKE_CUDA_ARCHITECTURES:STRING=121a-real\n" > build-$side/CMakeCache.txt
  taskset -c 12-19 bash $HOME/qwen4/tools/basalt_build.sh --src $W/$side --build $W/build-$side --arch sm_121 \
    --parent-commit $parent --cas-root $HOME/qwen4-cas --target basalt --jobs 8 --force > build_$side.out 2>&1
  echo "BUILD_${side}_RC=$?" | tee -a build_status
  ls -la $W/$side/bin/basalt || { echo "NO_BINARY_$side"; exit 2; }
  grep -E "^(CMAKE_CUDA_ARCHITECTURES|BASALT_MODELS)" build-$side/CMakeCache.txt
}
bld base 4e74c440c1feafe52050b5a7c81c3d1e988e2bcc
bld src $BASE
PB=$(ls build-base/ptxas-*-sm_121.log); PC=$(ls build-src/ptxas-*-sm_121.log); echo "ptxas logs: $PB $PC"
python3 $HOME/qwen4/build/optbot84-rc1/ptxas-diff.py $PB $PC > tier0.json; echo "TIER0_RC=$?" | tee -a build_status
python3 $HOME/qwen4/build/optbot84-rc1/ptxas-diff.py $HOME/qwen4/build/optbot84-rc1/rc-basalt-ptxas.log $PB > tier0_base_vs_rc1.json; echo "TIER0_BASE_VS_RC1_RC=$?" | tee -a build_status
python3 -c "import json;d=json.load(open('tier0.json'));print(json.dumps({k:d[k] for k in ('baseline','candidate','candidate_added_records','candidate_removed_records','new_or_increased_stack_spill_records','passed')},indent=1))"
for side in base src; do
  taskset -c 12-19 cmake --build build-$side -j 8 > ctest_build_$side.out 2>&1; echo "CTEST_BUILD_${side}_RC=$?" | tee -a build_status
  taskset -c 12-19 ctest --test-dir build-$side -L cpu --output-on-failure > ctest_$side.out 2>&1; echo "CTEST_${side}_RC=$?" | tee -a build_status
  tail -4 ctest_$side.out
done
for side in base src; do
  h=$(sha256sum $side/bin/basalt | cut -d" " -f1); mkdir -p $HOME/qwen4-cas/$h
  [ -f $HOME/qwen4-cas/$h/basalt ] || cp $side/bin/basalt $HOME/qwen4-cas/$h/basalt
  printf '{"commit":"%s","sm_arch":"sm_121a","host":"DGX Spark #1","item":187,"sha256":"%s"}\n' $(git -C $side rev-parse HEAD) $h > $HOME/qwen4-cas/$h/item187.json
  echo "CAS_$side=$HOME/qwen4-cas/$h/basalt"; sha256sum $HOME/qwen4-cas/$h/basalt
done | tee cas_paths
cat build_status
echo BUILD_SCRIPT_DONE
