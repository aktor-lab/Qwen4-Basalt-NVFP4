#!/usr/bin/env bash
# Item #153: matched sm_121a pair on DGX Spark #4 (base 4e74c440, cand 4cec02b5) + Tier-0 ptxas gate.
set -uo pipefail
export PATH=$HOME/item153/venv/bin:/usr/local/cuda/bin:$PATH
I=$HOME/item153
cd $I
if [ ! -x venv/bin/python ]; then
  python3 -m venv venv && venv/bin/pip install -q -r src/requirements.txt ninja aiohttp || exit 3
fi
which ninja nvcc; nvcc --version | tail -1
build() {
  side=$1
  rm -rf build/$side
  CUDAFLAGS="-Xptxas=-v --threads 4 -gencode arch=compute_121a,code=sm_121a" cmake -S $side -B build/$side -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121a-real -DBASALT_MODELS=qwen4exp > configure_$side.out 2>&1 || { echo "$side configure FAIL" >> build_status; return; }
  bash tools/basalt_build.sh --src $side --build build/$side --arch sm_121 \
    --parent-commit 4e74c440c1feafe52050b5a7c81c3d1e988e2bcc --cas-root cas --jobs 10 > build_$side.out 2>&1
  echo "$side basalt_build rc=$?" >> build_status
}
rm -f build_status
build base & build src & wait
cat build_status
BB=$(find build/base -maxdepth 3 -type f -name basalt -executable | head -1); CB=$(find build/src -maxdepth 3 -type f -name basalt -executable | head -1)
[ -n "$BB" ] && [ -n "$CB" ] || { echo BUILD_FAIL; tail -n 30 build_base.out build_src.out; exit 4; }
mkdir -p bin/base bin/src; cp $BB bin/base/basalt; cp $CB bin/src/basalt
sha256sum bin/base/basalt bin/src/basalt | tee shas
B=$(ls build/base/ptxas-*.log); C=$(ls build/src/ptxas-*.log)
python3 tools/compile_stage.py check-ptxas --log $C > tier0_abs_src.json; echo "abs check-ptxas src rc=$?"
python3 tools/compile_stage.py check-ptxas --log $B > tier0_abs_base.json; echo "abs check-ptxas base rc=$?"
python3 tools/ptxas-diff.py $B $C > tier0.json; echo "relative ptxas-diff rc=$?"
cat tier0.json | head -40
echo BUILD_DONE
