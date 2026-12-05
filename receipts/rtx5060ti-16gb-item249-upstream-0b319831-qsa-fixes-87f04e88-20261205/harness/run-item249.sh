#!/bin/bash
# Item #249: 16 GB low-cache (S128/S256) gate on brain:0 of 87f04e88 (upstream 0b319831 QSA + session-cache fixes, CAS 33f5f8bf)
# vs toolchain-matched parent 20031013 (CAS 44a9f3cb, CUDA 13.4.92 + g++-15) and 16 GB RC2 champion 6278d542 (CAS a47d58bb).
# All three CAS need GLIBC_2.43: every arm runs on the pre-built glibc 2.44 overlay from Item #196 (bind-mounted, matched).
# Adds host-RAM telemetry: /proc/meminfo every tick, /proc/vmstat THP/compaction/reclaim counters before/after, engine /proc/<pid>/status.
# Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
set -eu
cd /home/lasse/qwen4-bench/item249
export TMPDIR=/home/lasse/qwen4-bench/item249/tmp
base=/home/lasse/runs/basalt5090
dflash2_dir=/home/lasse/runs/basalt-16gb-dflash2/dflash2
cas_dir=/home/lasse/qwen4-bench/item249/cas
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
vm = {}
for line in open("/proc/vmstat"):
    k, v = line.split()
    if k.startswith(("thp_", "compact_", "allocstall", "pgmajfault", "pgscan_direct", "pgsteal_direct", "pswp", "oom_kill", "pgfault")):
        vm[k] = int(v)
mi = {}
for line in open("/proc/meminfo"):
    k, v = line.split(":")
    mi[k] = int(v.split()[0])
print(json.dumps({"arc": arc, "nvme0n1": nv, "vmstat": vm, "meminfo": mi}))
'
}
start=$(avail)
test "$start" -ge 16000000000
echo "$start" > "logs/$tag.root"
echo brain1-not-probed > "logs/$tag.vault.before"
io_snap > "logs/$tag.io.before"
: > "logs/$tag.ram"
name="brain0-item249-$tag"
docker run --name "$name" --rm --pull=never --read-only --network=none --device nvidia.com/gpu=0 \
  -e CUDA_VISIBLE_DEVICES=0 -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e CTX -e NEW -e SLOTS \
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
  # host RAM: MemAvailable MemFree AnonHugePages Mlocked Unevictable SwapFree (kB) + engine VmRSS/VmHWM/VmLck/VmPin/RssAnon/RssFile (kB)
  pid=$(pgrep -f '^/cas/(base|cand|champ)/basalt' | head -1 || true)
  ps=""
  if [ -n "$pid" ]; then ps=$(awk '/^(VmRSS|VmHWM|VmLck|VmPin|RssAnon|RssFile|RssShmem):/{printf "%s=%s ", $1, $2}' "/proc/$pid/status" 2>/dev/null || true); fi
  echo "$(date +%s.%N) $(awk '/^(MemAvailable|MemFree|AnonHugePages|Mlocked|Unevictable|SwapFree|Cached):/{printf "%s=%s ", $1, $2}' /proc/meminfo) pid=$pid $ps" >> "logs/$tag.ram"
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
