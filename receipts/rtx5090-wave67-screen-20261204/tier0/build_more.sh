#!/bin/bash
cd ~/Work/runs/system-a-wave67-screen-20261204
until grep -q ALLDONE out/driver.log; do sleep 10; done
docker run --rm --name sysa-screen-build --cpuset-cpus 6-11,18-23 --memory 12g --user $(id -u):$(id -g) -e HOME=/tmp   -v $PWD:/work -v $PWD/cuda-13.3:/usr/local/cuda-13.3:ro -v $PWD/cuda-13.3:/usr/local/cuda-13:ro   qwen4-deb13-builder /work/build_one.sh parent-clean 86e1b56dcbc184d3ed40f9cf67dc6c6f75a3c7af >> out/driver.log 2>&1 || echo FAIL parent-clean >> out/driver.log
echo ALLDONE2 >> out/driver.log
