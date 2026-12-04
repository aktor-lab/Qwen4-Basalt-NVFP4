#!/bin/bash
# Item #62 brain:0 (RTX 5060 Ti 16 GB) sandboxed GPU-0-only runner.
# Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
set -eu
cd /home/lasse/runs/basalt-16gb-wave8-champion-6fea4593
base=/home/lasse/runs/basalt5090
dflash2_dir=/home/lasse/runs/basalt-16gb-dflash2/dflash2
script=$1; tag=$2
shift 2
avail(){ df -B1 --output=avail / | tail -1; }
start=$(avail)
test "$start" -ge 16000000000
echo "$start" > "logs/$tag.root"
nvidia-smi -i 1 --query-compute-apps=pid,used_memory --format=csv > "logs/$tag.vault.before"
name="brain0-item62-$tag"
docker run --name "$name" --rm --pull=never --read-only --network=none --device nvidia.com/gpu=0 \
  -e CUDA_VISIBLE_DEVICES=0 -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  --tmpfs /tmp:size=256m --shm-size=128m --memory=15g --memory-swap=15g --log-driver=none \
  -e TMPDIR=/work/tmp -e HOME=/work -e XDG_CACHE_HOME=/work/cache -e CUDA_CACHE_PATH=/work/cache/cuda \
  -e LD_LIBRARY_PATH=/data/lib \
  -v "$base:/data:ro" -v "$dflash2_dir:/dflash2:ro" -v /home/lasse/.cache/qwen4-cas:/cas:ro -v "$PWD:/work" -w /work \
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
nvidia-smi -i 1 --query-compute-apps=pid,used_memory --format=csv > "logs/$tag.vault.after"
echo "$start $(avail)" > "logs/$tag.root.end"
cmp -s "logs/$tag.vault.before" "logs/$tag.vault.after" || { echo "VAULT CHANGED!" >&2; exit 99; }
test "$(avail)" -ge 16000000000 || { echo "ROOT DISK FLOOR BREACHED!" >&2; exit 98; }
exit "$rc"
