#!/bin/bash
# Internal run Phase A pass 2: C = d3ddafb4 + d72817f5 (parity control, lab ctl-d3ddafb4-d72817f5 @ d2d4f1ff) and H = new head 96d5198d (rc3-sm120-on-d3ddafb4 = 250fdaa9 + d72817f5),
# (private lab engine rc3-sm120-on-d3ddafb4 @ 250fdaa9) inside nvidia/cuda:13.0.2-devel-ubuntu24.04 (CUDA 13.0.88, GCC 13.3,
# glibc 2.39), the internal run toolchain. RTX PRO 4500 box CCD1 only (--cpuset-cpus=6-11,18-23, -j6, nice 19). Never on CPU host.
# Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
set -euo pipefail
T=<work>/qwen4-work/run
A=d2d4f1ffca298ffbb9ecb0f4a0faa905fce0193f
B=96d5198dce32ed8c315bca29c5dfb467d818a5bc
mkdir -p $T/logs
test "$(git -C $T/src-C rev-parse HEAD)" = $A
test "$(git -C $T/src-H rev-parse HEAD)" = $B
set +e
nice -n 19 docker run --rm --name build --hostname docker-ubuntu2404 --cpuset-cpus=6-11,18-23 --cpu-shares=64 --memory=12g \
  -v $T:$T -v <lab>:<lab>:ro -v <cas>:<cas> \
  -e HOME=$HOME -e CCACHE_DIR=$T/ccache -e CCACHE_MAXSIZE=3G \
  nvidia/cuda:13.0.2-devel-ubuntu24.04 nice -n 19 bash -c '
set -uo pipefail
apt-get update -qq >/dev/null && apt-get install -y -qq --no-install-recommends cmake git ccache python3 ca-certificates >/dev/null
git config --global --add safe.directory "*"
T='$T'
ldd --version | head -1
for arm in C H; do
  S=$T/src-$arm; Bd=$T/build-$arm
  # parent for the per-kernel ptxas delta: A (public) is gated against RC2 6278d542, B against A
  if [ $arm = C ]; then P=d3ddafb4cd75557d9fc17e2e5bcd7a6ae67aae3c; else P='$A'; fi
  echo "=== $arm $(git -C $S rev-parse --short=8 HEAD) $(date -u +%T)"
  cmake -S $S -B $Bd -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp -DBASALT_CUDA_CC=120 -DBUILD_TESTING=ON -DBASALT_BUILD_BENCH=OFF -DCMAKE_CUDA_FLAGS=-Xptxas=-v -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache > $T/logs/configure-$arm.log 2>&1
  <lab>/tools/basalt_build.sh --src $S --build $Bd --arch sm_120 --parent-commit $P --cas-root <cas> --jobs 6 --force > $T/logs/build-$arm.out 2>&1
  echo "BUILD_RC_$arm=$? (exit 1 expected only from the inherited absolute ptxas gate)"
  SHORT=$(git -C $S rev-parse --short=8 HEAD)
  PT=$Bd/ptxas-$SHORT-sm_120.log
  python3 <lab>/tools/compile_stage.py check-ptxas --log $PT > $T/logs/ptxas_gate-$arm.json 2>/dev/null; echo "PTXAS_GATE_RC_$arm=$?"
  BIN=$(python3 <lab>/tools/compile_stage.py find-binary --build-dir $Bd --target basalt --src-dir $S)
  echo "BIN_$arm=$BIN"
  python3 <lab>/tools/compile_stage.py stage --artifact $BIN --cas-root <cas> --commit $(git -C $S rev-parse HEAD) --parent-commit $P --sm-arch sm_120 --ptxas-log $PT --build-dir $Bd > $T/logs/cas-stage-$arm.json 2>$T/logs/cas-stage-$arm.err
  D=$(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print((d.get(\"staged\") or d)[\"binary_sha256\"])" $T/logs/cas-stage-$arm.json)
  cp -fL $BIN <cas>/$D/basalt; chmod +x <cas>/$D/basalt; echo "CAS_$arm=$D"
  cp -f $PT $T/logs/
  python3 <lab>/tools/compile_stage.py toolchain --build-dir $Bd > $T/logs/toolchain-$arm.json 2>&1 || true
  cmake --build $Bd -j6 --target core_header_tests program_header_tests qwen4exp_drafter_default_test qwen4_slot_reset_test > $T/logs/test-build-$arm.out 2>&1; [ $arm = H ] && cmake --build $Bd -j6 --target qwen4_df2_round_rows_test >> $T/logs/test-build-$arm.out 2>&1
  (cd $Bd && ctest --output-on-failure -R "^(core_header_tests|program_header_tests|qwen4exp_drafter_default_test|qwen4_df2_round_rows_test|qwen4_slot_reset_test)$" > $T/logs/ctest-$arm.log 2>&1); echo "CTEST_RC_$arm=$?"
done
chown -R 1000:1000 $T <cas> 2>/dev/null || true
'
echo "DOCKER_BUILD_DONE rc=$?"
