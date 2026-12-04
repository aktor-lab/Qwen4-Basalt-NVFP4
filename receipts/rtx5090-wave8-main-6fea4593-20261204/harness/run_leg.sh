#!/bin/bash
set -euo pipefail
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
arm=$1
bin_path=$2
engine_tag=$3
harness=$4   # sr or bx
max_running=${5:-8}
concurrency=${6:-1,4,8}
reps=${7:-3}
max_ctx=${8:-16384}

H=/home/lasse/qwen4-work/item64-screen
SRC=/home/lasse/qwen4-work/item4-screen/src-rebase1263
EXP="a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0,q80p_2048=1"
out="$H/speed/$arm"
mkdir -p "$out" "$out/cache"

exec 8>/home/lasse/qwen4-work/wave3/gpu.lock
flock -x 8

test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
until [[ $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits) == 0 ]]; do sleep 1; done
! ss -ltn | grep -q ":24982 "

flags=(
  --model /home/lasse/models/Qwen4-35B-A3B-NVFP4.basalt
  --max-context "$max_ctx"
  --expert-profile /home/lasse/qwen4-work/qwen4exp-40x256.prof
  --expert-cache 10240
  --resident-experts
  --ple-io direct
  --kv int8
  --adapt-swaps 0
  --peer-adapt-swaps 0
  --pool-workers 4
  --prefill-cpu-share 0
  --ram-reserve-mib 4096
  --vram-reserve-mib 1024
  --checkpoint-pool-mib 0
  --max-running "$max_running"
  --spec 8
  --prompt-cache 0
  --dflash2 /home/lasse/models/RadixArk--Qwen4-35B-A3B-Dflash2
  --exp "$EXP"
)
cmd=(env XDG_CACHE_HOME="$out/cache" PYTHONPATH="$SRC" /home/lasse/runs/basalt5090/py/bin/python -m serve.server
  --alias RadixArk--Qwen4-35B-A3B-NVFP4 --host 127.0.0.1 --port 24982 --gpu 0 --answer-room 0
  --engine-bin "$bin_path" "${flags[@]}")
printf "%q " "${cmd[@]}" > "$out/command.txt"

nvidia-smi --query-gpu=timestamp,memory.used,clocks.sm,clocks.mem,pstate,power.draw,power.limit,temperature.gpu \
  --format=csv,noheader,nounits -lms 100 > "$out/board.csv" &
mon=$!
setsid "${cmd[@]}" > "$out/server.log" 2>&1 &
srv=$!
cleanup() {
  kill -TERM -- "-$srv" 2>/dev/null || true
  wait "$srv" 2>/dev/null || true
  kill "$mon" 2>/dev/null || true
  wait "$mon" 2>/dev/null || true
}
trap cleanup EXIT

ready=0
for i in $(seq 1 120); do
  if ! kill -0 "$srv" 2>/dev/null; then
    echo "SERVER_EXITED_EARLY arm=$arm" >&2
    tail -n 40 "$out/server.log" >&2
    exit 2
  fi
  if curl -sf http://127.0.0.1:24982/v1/models >/dev/null 2>&1 && grep -q "weights  loaded" "$out/server.log" 2>/dev/null; then
    ready=1
    break
  fi
  sleep 1
done
if [[ "$ready" != "1" ]]; then
  echo "SERVER_TIMEOUT arm=$arm" >&2
  tail -n 40 "$out/server.log" >&2
  exit 3
fi

curl -s http://127.0.0.1:24982/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"RadixArk--Qwen4-35B-A3B-NVFP4","temperature":0,"max_tokens":48,"messages":[{"role":"user","content":"What is the capital of France? Answer in one short sentence."}]}' \
  > "$out/sanity.json" || true

if [[ "$harness" == "sr" ]]; then
  python3 /home/lasse/qwen4-work/item59-screen/speed_receipt.py \
    --base-url http://127.0.0.1:24982/v1 \
    --model RadixArk--Qwen4-35B-A3B-NVFP4 \
    --engine "$engine_tag" \
    --quant nvfp4 \
    --card rtx5090 \
    --drafter "spec8-dflash2-direct-int8" \
    --contexts 8192 \
    --concurrency "$concurrency" \
    --workloads code,prose,structured \
    --reps "$reps" \
    --max-tokens 400 \
    --calibrate-prompts \
    --nonce-seed abba-v1 \
    --out "$out/receipt.json" > "$out/harness.log" 2>&1
elif [[ "$harness" == "bx" ]]; then
  ( cd /home/lasse/qwen4-work/lane3-dflash2
    python3 bench_exact.py \
      --base-url http://127.0.0.1:24982/v1 \
      --model RadixArk--Qwen4-35B-A3B-NVFP4 \
      --engine "$engine_tag" \
      --drafter "spec8-dflash2-direct-int8" \
      --contexts 8192 \
      --concurrency "$concurrency" \
      --workloads code,prose,structured \
      --reps "$reps" \
      --max-tokens 400 \
      --timeout 600 \
      --cache-dir prompt-cache-r1263 \
      --raw-rows "$out/requests.jsonl" \
      --out "$out/receipt.json" > "$out/harness.log" 2>&1
  )
fi
nvidia-smi --query-gpu=memory.used,power.limit --format=csv,noheader,nounits > "$out/vram_end.txt"
echo "LEG_DONE arm=$arm $(date -u +%FT%TZ)"
