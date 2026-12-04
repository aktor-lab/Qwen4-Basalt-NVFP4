#!/bin/bash
set -euo pipefail
test "${CUDA_DEVICE_ORDER}" = PCI_BUS_ID
test "${CUDA_VISIBLE_DEVICES}" = 0
test ! -e /dev/nvidiactl
DEBIAN_FRONTEND=noninteractive apt-get update -qq >/work/install.log 2>&1
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends -qq cmake ninja-build ccache git python3 >>/work/install.log 2>&1
git config --global --add safe.directory /work/src
nvcc --version
gcc -dumpfullversion
status=0
/home/lasse/qwen4/tools/basalt_build.sh --src /work/src --build /work/build --cas-root /scratch/cas --arch sm_120 --parent-commit 4e74c440c1feafe52050b5a7c81c3d1e988e2bcc --jobs 12 >/work/wrapper.log 2>&1 || status=$?
tail -12 /work/wrapper.log
if [[ "$status" != 0 ]]; then
    grep -q '^ERROR: built binary.*not found under /work/build' /work/wrapper.log
fi
test -x /work/src/bin/basalt
cmake --build /work/build --parallel 8 --target batch_window_test hc_fused_parity >/work/tests-build.log 2>&1
ctest --test-dir /work/build -R '^batch_window_test$' --output-on-failure | tee /work/cpu-tests.log
