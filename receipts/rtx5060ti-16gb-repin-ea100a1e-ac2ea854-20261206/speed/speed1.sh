#!/bin/bash
# Internal run follow-up, one speed arm on RTX 5060 Ti box (GPU 0 only): the exact shipped `tools/start.sh --tier 16gb` command
# (HTTP server via `basalt serve`, install root = 6278d542 serve/ + data/, the arm's binary in bin/), timed with
# qwen4 bench/speed_receipt.py --profile iterate (8K, prose/code/conv/structured, one concurrency per server start).
# argv: TAG CASDIR PROFILE MODE C. Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
set -eu
cd <work>/qwen4-bench/run
tag=$1; cas=$2; prof=$3; mode=$4; c=$5
mkdir -p logs/$tag tmp
avail(){ df -B1 --output=avail / | tail -1; }
test "$(avail)" -ge 16000000000
test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi -i 0 --query-gpu=name,driver_version,power.limit,power.default_limit,power.max_limit,clocks.max.sm,clocks_event_reasons.active --format=csv > logs/$tag/clock_state.csv
nvidia-smi -i 0 -q -d CLOCK | grep -A3 "Applications Clocks Setting\|Clock Policy" > logs/$tag/clock_policy.txt 2>/dev/null || true
sha256sum $cas/basalt > logs/$tag/binary.sha256
df2=(); [ "$mode" = dflash2 ] && df2=(--dflash2 /dflash2)
drafter=none; [ "$mode" = dflash2 ] && drafter=dflash2; [ "$mode" = mtp ] && drafter=mtp
name="brain0-$tag"
glibc=<work>/qwen4-bench/run/glibc244
docker run --name "$name" --rm --pull=never --read-only --network=none --device nvidia.com/gpu=0 \
  -e CUDA_VISIBLE_DEVICES=0 -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  --tmpfs /tmp:size=512m --shm-size=256m --memory=15g --memory-swap=15g --log-driver=none \
  -e TMPDIR=/tmp -e HOME=/work/tmp -e XDG_CACHE_HOME=/work/tmp/cache -e CUDA_CACHE_PATH=/work/tmp/cache/cuda \
  -e LD_LIBRARY_PATH=/data/lib -e PYTHONPATH=/work/pydeps -e PYTHONDONTWRITEBYTECODE=1 -e QWEN4_PLE_IO=auto \
  -v "$glibc/ld-linux-x86-64.so.2:/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2:ro" -v "$glibc/libc.so.6:/usr/lib/x86_64-linux-gnu/libc.so.6:ro" -v "$glibc/libm.so.6:/usr/lib/x86_64-linux-gnu/libm.so.6:ro" \
  -v <work>/runs/basalt5090:/data:ro -v <work>/runs/basalt-16gb-dflash2/dflash2:/dflash2:ro -v <work>/runs/basalt-bundled-85d2c8607e:/pack:ro \
  -v "$PWD/inst:/inst:ro" -v "$cas:/inst/bin:ro" -v "$PWD:/work" -w /work \
  python:3.12-slim bash -ec '
    tag=$1; prof=$2; mode=$3; c=$4; drafter=$5; shift 5
    test -c /dev/nvidia0 && test ! -e /dev/nvidia1
    bash /work/start16.sh --tier 16gb --model /pack/Qwen4-35B-A3B-NVFP4.basalt --basalt-bin /inst/bin/basalt \
      --profile "/work/prof/$prof" --mode "$mode" --max-running "$c" "$@" --dry-run > logs/$tag/command.txt
    grep -q -- "--expert-profile /work/prof/$prof" logs/$tag/command.txt || { echo "profile missing from start.sh command"; exit 1; }
    bash /work/start16.sh --tier 16gb --model /pack/Qwen4-35B-A3B-NVFP4.basalt --basalt-bin /inst/bin/basalt \
      --profile "/work/prof/$prof" --mode "$mode" --max-running "$c" "$@" > logs/$tag/server.log 2>&1 &
    srv=$!
    ok=0
    for i in $(seq 1 600); do
      kill -0 $srv 2>/dev/null || { echo "server exited"; tail -30 logs/$tag/server.log; exit 1; }
      if python3 -c "import urllib.request,sys; urllib.request.urlopen(\"http://127.0.0.1:8080/v1/models\", timeout=2)" 2>/dev/null; then ok=1; break; fi
      sleep 1
    done
    [ $ok = 1 ]
    python3 -c "import urllib.request; print(urllib.request.urlopen(\"http://127.0.0.1:8080/v1/models\").read().decode())" > logs/$tag/models.json
    rc=0
    timeout -k 5 2400 python3 -u /work/speed_receipt.py --base-url http://127.0.0.1:8080/v1 --model RadixArk--Qwen4-35B-A3B-NVFP4 \
      --engine "basalt-$tag" --quant nvfp4 --card rtx5060ti --drafter "$drafter" --profile iterate --gpu RTX 5060 Ti box \
      --contexts 8192 --concurrency "$c" --workloads prose,code,conv,structured --temperature 0 --clocks stock \
      --no-cal-cache --prompt-token-tolerance-pct 1 --nonce-seed v1 --out logs/$tag/receipt.json > logs/$tag/harness.log 2>&1 || rc=$?
    kill -TERM $srv 2>/dev/null || true; wait $srv 2>/dev/null || true
    exit $rc
  ' sh "$tag" "$prof" "$mode" "$c" "$drafter" "${df2[@]}" > logs/$tag/container.log 2>&1 &
job=$!
while kill -0 "$job" 2>/dev/null; do
  free=$(avail)
  row=$(nvidia-smi -i 0 --query-gpu=timestamp,memory.free,memory.used,utilization.gpu,power.draw,clocks.sm,clocks.mem,pstate --format=csv,noheader,nounits)
  echo "$row" >> logs/$tag/gpu.csv
  if ((free < 16000000000)) || (( $(cut -d, -f2 <<< "$row") < 300 )); then
    echo "GUARD STOP free_root=$free row=$row" >> logs/$tag/container.log; docker stop -t 5 "$name" || true; break
  fi
  sleep 2
done
rc=0; wait "$job" || rc=$?
test "$(avail)" -ge 16000000000 || exit 98
exit $rc
