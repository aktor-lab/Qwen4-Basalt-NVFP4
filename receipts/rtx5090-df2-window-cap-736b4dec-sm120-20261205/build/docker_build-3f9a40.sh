#!/bin/bash
# Item #263: toolchain-matched parent (6278d542) + candidate (736b4dec) sm_120a builds inside
# nvidia/cuda:13.0.2-devel-ubuntu24.04 (CUDA 13.0.88, GCC 13.3, glibc 2.39) so binaries run on RTX 5090 box (Debian 13, glibc 2.41).
# RTX PRO 4500 box CCD1 only. Zero source/kernel edits. Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
set -euo pipefail
R=./qwen4-basalt/qwen4-basalt
W=$R/item263
P=6278d54247f615a6103b7b917b87d6d173cfa13d
C=736b4dec48bc79e4ab8f7af3b73dd498aadd1dc1
if [[ ! -d $R/src-item263-parent/.git ]]; then
  git clone -q --shared --no-checkout $R/src-item214 $R/src-item263-parent
  git -C $R/src-item263-parent checkout -q --detach $P
fi
test "$(git -C $R/src-item263-parent rev-parse HEAD)" = $P
test "$(git -C $R/src-item263 rev-parse HEAD)" = $C
mkdir -p $W/docker-ccache
set +e; docker run --rm --name item263-build --hostname item263-docker-ubuntu2404 --cpuset-cpus=6-11,18-23 \
  -v $R:$R -v $HOME/qwen4:$HOME/qwen4:ro -v $HOME/.cache/qwen4-cas:$HOME/.cache/qwen4-cas \
  -e HOME=$HOME -e CCACHE_DIR=$W/docker-ccache -e CCACHE_MAXSIZE=4G \
  nvidia/cuda:13.0.2-devel-ubuntu24.04 bash -c '
set -euo pipefail
apt-get update -qq >/dev/null && apt-get install -y -qq --no-install-recommends cmake git ccache python3 ca-certificates >/dev/null
git config --global --add safe.directory "*"
R='$R'; W='$W'; P='$P'
for arm in parent cand; do
  if [[ $arm == parent ]]; then S=$R/src-item263-parent; X=$P; else S=$R/src-item263; X='$C'; fi
  B=$W/dbuild-$arm
  cmake -S $S -B $B -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp -DBASALT_CUDA_CC=120 -DBUILD_TESTING=ON -DBASALT_BUILD_BENCH=OFF -DCMAKE_CUDA_FLAGS=-Xptxas=-v > $W/dconfigure-$arm.log 2>&1
  set +e
  $HOME/qwen4/tools/basalt_build.sh --src $S --build $B --arch sm_120 --parent-commit $P --cas-root $HOME/.cache/qwen4-cas --jobs 12 --force > $W/dbuild-$arm.out 2>&1
  echo "BUILD_RC_$arm=$?"
  (cmake --build $B -j12 --target qwen4_df2_round_rows_test qwen4_slot_reset_test >/dev/null 2>&1; cd $B && ctest -R "qwen4_df2_round_rows_test|qwen4_slot_reset_test" > $W/dctest-$arm.log 2>&1); echo "CTEST_RC_$arm=$?"
  set -e
  BIN=$(ls -1 $S/bin/basalt 2>/dev/null || true); echo "BIN_$arm=$BIN"
  ls $B/ptxas-*.log || true
done
chown -R 1000:1000 $W $R/src-item263 $R/src-item263-parent $HOME/.cache/qwen4-cas 2>/dev/null || true
'
echo "DOCKER_BUILD_DONE rc=$?"
