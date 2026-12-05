#!/bin/bash
# Internal run: re-qualify the shipped Qwen4-Basalt-NVFP4 16 GB config on RTX 5060 Ti box (RTX 5060 Ti 16 GB, GPU 0 ONLY; RTX 5060 Ti box (GPU 1, off-limits) never touched).
# One sandboxed launch of measure337.py. Pack 85d2c8607e, engine 6278d542 (CAS 5ff94f81), profiles 2a49b086 (A) / ac2ea854 (B),
# external RadixArk DFlash2 drafter (50dd263e). Same glibc 2.44 overlay + CUDA 13 libs as internal runs.
# Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
set -eu
cd <work>/qwen4-bench/run
export TMPDIR=<work>/qwen4-bench/run/tmp
base=<work>/runs/basalt5090
dflash2_dir=<work>/runs/basalt-16gb-dflash2/dflash2
pack_dir=<work>/runs/basalt-bundled-85d2c8607e
cas_dir=<work>/qwen4-bench/run/cas/base
glibc=<work>/qwen4-bench/run/glibc244
tag=$1
shift
mkdir -p logs cache tmp
avail(){ df -B1 --output=avail / | tail -1; }
start=$(avail)
test "$start" -ge 16000000000
echo "$start" > "logs/$tag.root"
: > "logs/$tag.ram"
name="brain0-$tag"
docker run --name "$name" --rm --pull=never --read-only --network=none --device nvidia.com/gpu=0 \
  -e CUDA_VISIBLE_DEVICES=0 -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  --tmpfs /tmp:size=256m --shm-size=128m --memory=15g --memory-swap=15g --log-driver=none \
  -e TMPDIR=/work/tmp -e HOME=/work -e XDG_CACHE_HOME=/work/cache -e CUDA_CACHE_PATH=/work/cache/cuda \
  -e LD_LIBRARY_PATH=/data/lib \
  -v "$glibc/ld-linux-x86-64.so.2:/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2:ro" -v "$glibc/libc.so.6:/usr/lib/x86_64-linux-gnu/libc.so.6:ro" -v "$glibc/libm.so.6:/usr/lib/x86_64-linux-gnu/libm.so.6:ro" \
  -v "$base:/data:ro" -v "$dflash2_dir:/dflash2:ro" -v "$pack_dir:/pack:ro" -v "$cas_dir:/cas:ro" -v "$PWD:/work" -w /work \
  python:3.12-slim sh -ec 'ulimit -c 0; test -c /dev/nvidia0 && test ! -e /dev/nvidia1; exec timeout -k 5 ${TMO:-1800} python3 -B -u /work/measure337.py "$@"' sh "$tag" "$@" \
  > "logs/$tag.json" 2>"logs/$tag.error" &
job=$!
while kill -0 "$job" 2>/dev/null; do
  free=$(avail)
  echo "$free" >> "logs/$tag.root"
  row=$(nvidia-smi -i 0 --query-gpu=timestamp,memory.free,memory.used,utilization.gpu,power.draw,clocks.sm,power.limit,clocks.mem,pstate --format=csv,noheader,nounits)
  echo "$row" >> "logs/$tag.gpu"
  pid=$(pgrep -f '^/cas/basalt' | head -1 || true)
  ps=""
  if [ -n "$pid" ]; then ps=$(awk '/^(VmRSS|VmHWM|RssAnon|RssFile):/{printf "%s=%s ", $1, $2}' "/proc/$pid/status" 2>/dev/null || true); fi
  echo "$(date +%s.%N) $(awk '/^(MemAvailable|MemFree|Cached|SwapFree):/{printf "%s=%s ", $1, $2}' /proc/meminfo) pid=$pid $ps" >> "logs/$tag.ram"
  if ((free < 16000000000)) || (( $(cut -d, -f2 <<< "$row") < 512 )); then
    echo "GUARD STOP free_root=$free row=$row" >> "logs/$tag.error"
    docker stop -t 2 "$name" || true
    break
  fi
  sleep 1
done
rc=0
wait "$job" || rc=$?
echo "$start $(avail)" > "logs/$tag.root.end"
test "$(avail)" -ge 16000000000 || { echo "ROOT DISK FLOOR BREACHED!" >&2; exit 98; }
exit "$rc"
