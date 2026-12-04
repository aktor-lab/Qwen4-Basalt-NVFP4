#!/bin/bash
set -u
cd ~/Work/runs/system-a-wave67-screen-20261204
for pair in wave7-hybrid:3075c5f22d294c154a6482ff12b87b0aa3fa69cc wave6-tma:92d60d8ee12ec93a1bc86b66a7672e8743283eb4 wave5-carbon2:f13df5e293cea0bc410b6c2227941a5a0218dd07 ctrl-wave6full:4849207c8c87c6ea02cdc9becf9b659561848569; do
  name=${pair%%:*}; sha=${pair##*:}
  docker run --rm --name sysa-screen-build --cpuset-cpus 6-11,18-23 --memory 12g --user $(id -u):$(id -g) -e HOME=/tmp     -v $PWD:/work -v $PWD/cuda-13.3:/usr/local/cuda-13.3:ro -v $PWD/cuda-13.3:/usr/local/cuda-13:ro     qwen4-deb13-builder /work/build_one.sh $name $sha >> out/driver.log 2>&1 || echo FAIL $name >> out/driver.log
done
echo ALLDONE >> out/driver.log
