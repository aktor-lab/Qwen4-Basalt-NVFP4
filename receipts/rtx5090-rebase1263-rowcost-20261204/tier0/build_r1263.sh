#!/bin/bash
set -u
cd ~/Work/runs/system-a-wave67-screen-20261204
for pair in rebase1263:40b560297b5a9730c86497d266a8801aacdb2d17 base-af7153c7:af7153c7a74427d1bcf4e1987166cdaafa551a76; do
  name=${pair%%:*}; sha=${pair##*:}
  echo "START $name $(date -Is)" >> out/driver-r1263.log
  docker run --rm --name sysa-r1263-build --cpuset-cpus 6-11,18-23 --memory 12g --user $(id -u):$(id -g) -e HOME=/tmp -e JOBS=10 -v $PWD:/work -v $PWD/cuda-13.3:/usr/local/cuda-13.3:ro -v $PWD/cuda-13.3:/usr/local/cuda-13:ro qwen4-deb13-builder /work/build_one_sep.sh $name $sha >> out/driver-r1263.log 2>&1 || echo "FAIL $name" >> out/driver-r1263.log
  echo "END $name $(date -Is)" >> out/driver-r1263.log
done
echo ALLDONE >> out/driver-r1263.log
