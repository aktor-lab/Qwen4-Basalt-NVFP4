#!/bin/bash
set -euo pipefail
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Item #91 cold ABBA leg (RC 4e74c440 vs 1a4c7f07). kind=pf (long prefill 32768,131072 c=1 max-tokens 1) | dec (8192 c=1,4,8 max-tokens 400)
arm=$1; bin_path=$2; engine_tag=$3; kind=$4
H=/home/lasse/qwen4-work/item91-screen
SRC=/home/lasse/qwen4-work/item4-screen/src-rebase1263
EXP="df2_max_t=40,df2_solo_policy=0,a3b_down_stream_min=65"
if [[ "$kind" == "pf" ]]; then
  max_ctx=135168; max_running=1; contexts=32768,131072; conc=1; max_tokens=1; reps=3
else
  max_ctx=16384; max_running=8; contexts=8192; conc=1,4,8; max_tokens=400; reps=3
fi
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
  --expert-cache 10240 --resident-experts --ple-io direct --kv int8
  --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --pool-workers 4 --prefill-cpu-share 0
  --ram-reserve-mib 4096 --vram-reserve-mib 1024 --checkpoint-pool-mib 0
  --max-running "$max_running" --spec 8 --prompt-cache 0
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
for i in $(seq 1 180); do
  if ! kill -0 "$srv" 2>/dev/null; then echo "SERVER_EXITED_EARLY arm=$arm" >&2; tail -n 40 "$out/server.log" >&2; exit 2; fi
  if curl -sf http://127.0.0.1:24982/v1/models >/dev/null 2>&1 && grep -q "weights  loaded" "$out/server.log" 2>/dev/null; then ready=1; break; fi
  sleep 1
done
[[ "$ready" == "1" ]] || { echo "SERVER_TIMEOUT arm=$arm" >&2; tail -n 40 "$out/server.log" >&2; exit 3; }
curl -s http://127.0.0.1:24982/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"RadixArk--Qwen4-35B-A3B-NVFP4","temperature":0,"max_tokens":48,"messages":[{"role":"user","content":"What is the capital of France? Answer in one short sentence."}]}' \
  > "$out/sanity.json" || true
rc=0
python3 $H/harness/speed_receipt.py \
  --base-url http://127.0.0.1:24982/v1 --model RadixArk--Qwen4-35B-A3B-NVFP4 \
  --engine "$engine_tag" --quant nvfp4 --card rtx5090 --drafter dflash2 --temperature 0 \
  --contexts "$contexts" --concurrency "$conc" --workloads code,prose,structured \
  --reps "$reps" --max-tokens "$max_tokens" --calibrate-prompts --nonce-seed item91-abba-v1 \
  --out "$out/receipt.json" > "$out/harness.log" 2>&1 || rc=$?
nvidia-smi --query-gpu=memory.used,power.limit --format=csv,noheader,nounits > "$out/vram_end.txt"
echo "LEG_DONE arm=$arm rc=$rc $(date -u +%FT%TZ)"
