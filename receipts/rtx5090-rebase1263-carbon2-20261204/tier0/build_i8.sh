#!/bin/bash
set -u
cd ~/Work/runs/system-a-wave67-screen-20261204
name=c2wd; sha=60b5cf6c73c79376f404d514e1f64e85408dc11c
echo "START $name $(date -Is)" >> out/driver-i8.log
docker run --rm --name sysa-i8-build --cpuset-cpus 6-11,18-23 --memory 12g --user $(id -u):$(id -g) -e HOME=/tmp -e JOBS=10 -v $PWD:/work -v $PWD/cuda-13.3:/usr/local/cuda-13.3:ro -v $PWD/cuda-13.3:/usr/local/cuda-13:ro qwen4-deb13-builder /work/build_one_i8.sh $name $sha >> out/driver-i8.log 2>&1 || echo "FAIL $name" >> out/driver-i8.log
echo "END $name $(date -Is)" >> out/driver-i8.log
echo ALLDONE >> out/driver-i8.log
