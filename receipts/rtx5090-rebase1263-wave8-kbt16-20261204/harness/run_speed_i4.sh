#!/bin/bash
set -eu
cd ~/qwen4-work/lane3-dflash2
exec 8>../wave3/gpu.lock
flock -x 8

arm=$1; binary=$2; spec=$3; exp_str=$4; ple=$5; kv=$6; max_ctx=$7; max_running=$8; contexts=$9; concurrency=${10}; workloads=${11}; reps=${12}; max_tokens=${13}
shift 13 || true

out=speed/$arm
mkdir -p "$out" "cache/$arm"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
until [[ $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits) == 0 ]]; do sleep 1; done
! ss -ltn | grep -q ":24982 "

flags=(
  --model /home/lasse/models/Qwen4-35B-A3B-NVFP4.basalt
  --max-context "$max_ctx"
  --expert-profile /home/lasse/qwen4-work/qwen4exp-40x256.prof
  --expert-cache 10240
  --resident-experts
  --ple-io "$ple"
  --kv "$kv"
  --adapt-swaps 0
  --peer-adapt-swaps 0
  --pool-workers 4
  --prefill-cpu-share 0
  --ram-reserve-mib "${RAM_RES:-4096}"
  --vram-reserve-mib 1024
  --checkpoint-pool-mib 0
  --max-running "$max_running"
  --spec "$spec"
  --prompt-cache 0
)
if [[ -n "$exp_str" ]]; then
  flags+=(--dflash2 /home/lasse/models/RadixArk--Qwen4-35B-A3B-Dflash2 --exp "$exp_str")
fi
cmd=(env XDG_CACHE_HOME="$PWD/cache/$arm" PYTHONPATH="${SRC:-$PWD/src}" /home/lasse/runs/basalt5090/py/bin/python -m serve.server --alias RadixArk--Qwen4-35B-A3B-NVFP4 --host 127.0.0.1 --port 24982 --gpu 0 --answer-room 0 --engine-bin "$PWD/$binary" "${flags[@]}" "$@")
printf "%q " "${cmd[@]}" > "$out/command.txt"

nvidia-smi --query-gpu=timestamp,memory.used,clocks.sm,clocks.mem,pstate,power.draw,power.limit,temperature.gpu --format=csv,noheader,nounits -lms 100 > "$out/board.csv" &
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

for i in $(seq 1 120); do
  kill -0 "$srv" 2>/dev/null || { tail -n 30 "$out/server.log"; exit 1; }
  if curl -sf http://127.0.0.1:24982/v1/models >/dev/null 2>&1 && grep -q "weights  loaded" "$out/server.log" 2>/dev/null; then
    break
  fi
  sleep 1
done
curl -sf http://127.0.0.1:24982/v1/models >/dev/null

if [[ -n "${SANITY:-}" ]]; then
  curl -s http://127.0.0.1:24982/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"RadixArk--Qwen4-35B-A3B-NVFP4\",\"temperature\":0,\"max_tokens\":48,\"messages\":[{\"role\":\"user\",\"content\":\"What is the capital of France? Answer in one short sentence.\"}]}" > "$out/sanity.json" || true
fi

python3 bench_exact.py \
  --base-url http://127.0.0.1:24982/v1 \
  --model RadixArk--Qwen4-35B-A3B-NVFP4 \
  --engine "$binary" \
  --drafter "spec${spec}-${exp_str}-${ple}-${kv}" \
  --contexts "$contexts" \
  --concurrency "$concurrency" \
  --workloads "$workloads" \
  --reps "$reps" \
  --max-tokens "$max_tokens" \
  --timeout "${TIMEOUT:-600}" \
  --cache-dir "${PCACHE:-prompt-cache}" --raw-rows "$out/requests.jsonl" \
  --out "$out/receipt.json" > "$out/harness.log" 2>&1
