#!/bin/bash
# Item #196 lm-head-q80-mma-wide-m64-sm120 (4cec02b5) vs RC1 4e74c440, 16 GB S128 gate.
# Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
set -eu
cd /home/lasse/qwen4-bench/item196
export TMPDIR=/home/lasse/qwen4-bench/item196/tmp
base=/home/lasse/runs/basalt5090
dflash2_dir=/home/lasse/runs/basalt-16gb-dflash2/dflash2
cas_dir=/home/lasse/qwen4-bench/item196/cas
# Candidate CAS 73538289 needs sqrtf@GLIBC_2.43 (relinked on Arch glibc 2.44); both arms run on the same
# pre-built glibc 2.44 (ld.so/libc/libm from omarchy-itxed, glibc244/SHA256SUMS) bind-mounted into the container.
glibc=/home/lasse/qwen4-bench/item196/glibc244
script=$1; tag=$2
shift 2
mkdir -p logs cache tmp
avail(){ df -B1 --output=avail / | tail -1; }
io_snap(){
  python3 -c '
import json
arc = {}
try:
    for line in open("/proc/spl/kstat/zfs/arcstats"):
        p = line.split()
        if len(p) == 3 and p[0] in ("prefetch_data_misses", "demand_data_misses", "prefetch_data_hits", "demand_data_hits", "size"):
            arc[p[0]] = int(p[2])
except Exception:
    pass
nv = {}
try:
    p = open("/sys/block/nvme0n1/stat").read().split()
    nv = {"reads": int(p[0]), "read_sectors": int(p[2]), "read_ms": int(p[3])}
except Exception:
    pass
print(json.dumps({"arc": arc, "nvme0n1": nv}))
'
}
start=$(avail)
test "$start" -ge 16000000000
echo "$start" > "logs/$tag.root"
echo brain1-not-probed > "logs/$tag.vault.before"
io_snap > "logs/$tag.io.before"
name="brain0-item196-$tag"
docker run --name "$name" --rm --pull=never --read-only --network=none --device nvidia.com/gpu=0 \
  -e CUDA_VISIBLE_DEVICES=0 -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e CTX -e NEW \
  --tmpfs /tmp:size=256m --shm-size=128m --memory=15g --memory-swap=15g --log-driver=none \
  -e TMPDIR=/work/tmp -e HOME=/work -e XDG_CACHE_HOME=/work/cache -e CUDA_CACHE_PATH=/work/cache/cuda \
  -e LD_LIBRARY_PATH=/data/lib \
  -v "$glibc/ld-linux-x86-64.so.2:/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2:ro" -v "$glibc/libc.so.6:/usr/lib/x86_64-linux-gnu/libc.so.6:ro" -v "$glibc/libm.so.6:/usr/lib/x86_64-linux-gnu/libm.so.6:ro" \
  -v "$base:/data:ro" -v "$dflash2_dir:/dflash2:ro" -v "$cas_dir:/cas:ro" -v "$PWD:/work" -w /work \
  python:3.12-slim sh -ec 'ulimit -c 0; test -c /dev/nvidia0 && test ! -e /dev/nvidia1; s=$1; shift; exec timeout -k 5 1500 python3 -B -u /work/$s "$@"' sh "$script" "$tag" "$@" \
  > "logs/$tag.json" 2>"logs/$tag.error" &
job=$!
while kill -0 "$job" 2>/dev/null; do
  free=$(avail)
  echo "$free" >> "logs/$tag.root"
  row=$(nvidia-smi -i 0 --query-gpu=timestamp,memory.free,memory.used,utilization.gpu,power.draw,clocks.sm,power.limit --format=csv,noheader,nounits)
  echo "$row" >> "logs/$tag.gpu"
  if ((free < 16000000000)) || (( $(cut -d, -f2 <<< "$row") < 768 )); then
    docker stop -t 2 "$name" || true
    break
  fi
  sleep 0.6
done
rc=0
wait "$job" || rc=$?
io_snap > "logs/$tag.io.after"
echo brain1-not-probed > "logs/$tag.vault.after"
echo "$start $(avail)" > "logs/$tag.root.end"
cmp -s "logs/$tag.vault.before" "logs/$tag.vault.after" || { echo "VAULT CHANGED!" >&2; exit 99; }
test "$(avail)" -ge 16000000000 || { echo "ROOT DISK FLOOR BREACHED!" >&2; exit 98; }
exit "$rc"
