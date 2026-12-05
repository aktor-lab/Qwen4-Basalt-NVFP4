#!/bin/bash
# Item #292 (card 003-optbot201-cr1-smalln-gemv-gates-160sm-screen): toolchain-matched sm_120a builds of
# parent e9cbba9f + candidate CR-1 59d80849 inside nvidia/cuda:13.0.2-devel-ubuntu24.04 (CUDA 13.0, GCC 13.3, glibc 2.39)
# so both run on RTX 5090 box (Debian 13, glibc 2.41). CAS 142cb9a6 (host CUDA 13.4/GCC 15) needs GLIBC_2.43 and cannot load there.
# RTX PRO 4500 box CCD1 only (--cpuset-cpus=6-11,18-23, -j6). Zero source/kernel edits.
# Build trees live in /tmp tmpfs because ./qwen4-basalt is full (303 MB free); removed after staging.
# Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
set -euo pipefail
R=./qwen4-basalt/qwen4-basalt
T=/tmp/item292
P=e9cbba9f6632c4bcf2d9cfea40014f59b9d77333
C=59d808499a9445b494770f6e61606cb74bc1219e
mkdir -p $T/logs $T/ccache
for arm in parent cand; do
  S=$T/src-$arm; X=$P; [[ $arm == cand ]] && X=$C
  if [[ ! -d $S/.git ]]; then
    git clone -q --shared --no-checkout $R/src-item214 $S
    git -C $S checkout -q --detach $X
  fi
  test "$(git -C $S rev-parse HEAD)" = $X
done
set +e
docker run --rm --name item292-build --hostname item292-docker-ubuntu2404 --cpuset-cpus=6-11,18-23 \
  -v $T:$T -v $R/src-item214:$R/src-item214:ro -v $HOME/qwen4:$HOME/qwen4:ro -v $HOME/.cache/qwen4-cas:$HOME/.cache/qwen4-cas \
  -e HOME=$HOME -e CCACHE_DIR=$T/ccache -e CCACHE_MAXSIZE=2G \
  nvidia/cuda:13.0.2-devel-ubuntu24.04 bash -c '
set -uo pipefail
apt-get update -qq >/dev/null && apt-get install -y -qq --no-install-recommends cmake git ccache python3 ca-certificates >/dev/null
git config --global --add safe.directory "*"
T='$T'; P='$P'; C='$C'
for arm in parent cand; do
  S=$T/src-$arm; B=$T/build-$arm
  cmake -S $S -B $B -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp -DBASALT_CUDA_CC=120 -DBUILD_TESTING=ON -DBASALT_BUILD_BENCH=OFF -DCMAKE_CUDA_FLAGS=-Xptxas=-v > $T/logs/configure-$arm.log 2>&1
  $HOME/qwen4/tools/basalt_build.sh --src $S --build $B --arch sm_120 --parent-commit $P --cas-root $HOME/.cache/qwen4-cas --jobs 6 --force > $T/logs/build-$arm.out 2>&1
  echo "BUILD_RC_$arm=$? (exit 1 expected only from the inherited absolute ptxas gate)"
  SHORT=$(git -C $S rev-parse --short=8 HEAD)
  PT=$B/ptxas-$SHORT-sm_120.log
  python3 $HOME/qwen4/tools/compile_stage.py check-ptxas --log $PT > $T/logs/ptxas_gate-$arm.json 2>/dev/null; echo "PTXAS_GATE_RC_$arm=$?"
  BIN=$(python3 $HOME/qwen4/tools/compile_stage.py find-binary --build-dir $B --target basalt --src-dir $S)
  echo "BIN_$arm=$BIN"
  python3 $HOME/qwen4/tools/compile_stage.py stage --artifact $BIN --cas-root $HOME/.cache/qwen4-cas --commit $SHORT --parent-commit $P --sm-arch sm_120 --ptxas-log $PT --build-dir $B > $T/logs/cas-stage-$arm.json 2>$T/logs/cas-stage-$arm.err
  D=$(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print((d.get(\"staged\") or d)[\"binary_sha256\"])" $T/logs/cas-stage-$arm.json)
  cp -fL $BIN $HOME/.cache/qwen4-cas/$D/basalt; chmod +x $HOME/.cache/qwen4-cas/$D/basalt; echo "CAS_$arm=$D"
  cp -f $PT $T/logs/
  python3 $HOME/qwen4/tools/compile_stage.py toolchain --build-dir $B > $T/logs/toolchain-$arm.json 2>&1 || true
done
B=$T/build-cand
cmake --build $B -j6 --target qwen4exp_cr1_smalln_gates_test > $T/logs/test-build.out 2>&1
(cd $B && ctest --output-on-failure -R qwen4exp_cr1_smalln_gates_test > $T/logs/ctest-cand.log 2>&1); echo "CTEST_RC_cand=$?"
ldd --version | head -1
chown -R 1000:1000 $T $HOME/.cache/qwen4-cas 2>/dev/null || true
'
echo "DOCKER_BUILD_DONE rc=$?"
