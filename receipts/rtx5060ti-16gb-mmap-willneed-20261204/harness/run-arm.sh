#!/bin/bash
# Item #78. Equal collaborators Lasse (Maxrio9) and Niklas Lenz (Nipale-ai).
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
cd "$HOME/runs/item78-madv-willneed"
script=$1 tag=$2
shift 2
name="brain0-item78-$tag"
root_available() { df -B1 --output=avail / | tail -1; }
record() {
    root=$(root_available)
    read -r memavail swapfree < <(awk '/^MemAvailable:/ { a=$2 } /^SwapFree:/ { s=$2 } END {print a,s}' /proc/meminfo)
    read -r swapin swapout < <(awk '/^pswpin / { i=$2 } /^pswpout / { o=$2 } END {print i,o}' /proc/vmstat)
    printf '%s,%s,%s,%s,%s,%s,%s\n' "$(date +%s.%N)" "$root" "$memavail" "$swapfree" "$swapin" "$swapout" "$(nvidia-smi -i 0 --query-gpu=memory.free,utilization.gpu,temperature.gpu,power.draw,clocks.sm --format=csv,noheader,nounits)" >>"logs/$tag.monitor.csv"
    test "$root" -ge 16000000000 && test "$memavail" -ge 6291456
}
cleanup() { docker stop -t 4 "$name" >/dev/null 2>&1 || true; }
record
docker run --name "$name" --rm --pull=never --read-only --network=none --device nvidia.com/gpu=0 \
  -e CUDA_VISIBLE_DEVICES=0 -e CUDA_DEVICE_ORDER=PCI_BUS_ID --tmpfs /tmp:size=256m --shm-size=128m \
  --memory=15g --memory-swap=15g --log-driver=none \
  -e TMPDIR=/work/tmp -e HOME=/work -e XDG_CACHE_HOME=/work/cache -e CUDA_CACHE_PATH=/work/cache/cuda \
  -e LD_LIBRARY_PATH=/data/lib -v "$HOME/runs/basalt5090:/data:ro" \
  -v "$HOME/runs/basalt-16gb-dflash2/dflash2:/dflash2:ro" \
  -v "$HOME/runs/optbot61-cas-stage:/baseline:ro" -v "$PWD:/work" -w /work \
  python:3.12-slim sh -ec 'ulimit -c 0; test -c /dev/nvidia0 && test ! -e /dev/nvidia1; script=$1; shift; exec timeout -k 5 600 python3 -B -u "$script" "$@"' sh "$script" "$tag" "$@" \
  > "logs/$tag.json" 2> "logs/$tag.error" &
job=$!
trap cleanup EXIT
while kill -0 "$job" 2>/dev/null; do
    if ! record; then
        echo "Item #78 memory or root disk guard crossed" >> "logs/$tag.guard"
        exit 75
    fi
    sleep 1
done
wait "$job"
record
trap - EXIT
