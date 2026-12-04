#!/bin/bash
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Item #98: RC1 4e74c440 high-concurrency sweep leg on RTX 5090.
# usage: leg.sh <arm> <df2|plain> <max_running> <max_ctx> <ctx> <conc_csv> <max_tokens> <reps>   (conc_csv=probe -> start/sanity/stop only)
set -uo pipefail
arm=$1; mode=$2; mr=$3; mctx=$4; ctx=$5; conc=$6; mt=$7; reps=$8
H=/home/lasse/qwen4-work/item98-profile
BIN=/home/lasse/qwen4-work/item91-screen/bins/basalt-rc-4e74c440
SRC=/home/lasse/qwen4-work/item4-screen/src-rebase1263
PORT=24983
out="$H/speed/$arm"; mkdir -p "$out/cache"
exec 8>/home/lasse/qwen4-work/wave3/gpu.lock; flock -x 8
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" || { echo GPU_BUSY; exit 9; }
flags=(--model /home/lasse/models/Qwen4-35B-A3B-NVFP4.basalt --max-context "$mctx"
  --expert-profile /home/lasse/qwen4-work/qwen4exp-40x256.prof
  --expert-cache 10240 --resident-experts --ple-io direct --kv int8
  --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --pool-workers 4 --prefill-cpu-share 0
  --ram-reserve-mib 4096 --vram-reserve-mib 1024 --checkpoint-pool-mib 0
  --max-running "$mr" --prompt-cache 0 --exp df2_max_t=40,df2_solo_policy=0,a3b_down_stream_min=65)
if [[ $mode == df2 ]]; then flags+=(--spec 8 --dflash2 /home/lasse/models/RadixArk--Qwen4-35B-A3B-Dflash2); drafter=dflash2; else flags+=(--spec 0); drafter=none; fi
cmd=(env XDG_CACHE_HOME="$out/cache" PYTHONPATH="$SRC" /home/lasse/runs/basalt5090/py/bin/python -m serve.server
  --alias RadixArk--Qwen4-35B-A3B-NVFP4 --host 127.0.0.1 --port $PORT --gpu 0 --answer-room 0 --engine-bin "$BIN" "${flags[@]}")
printf "%q " "${cmd[@]}" > "$out/command.txt"
nvidia-smi --query-gpu=timestamp,memory.used,clocks.sm,clocks.mem,pstate,power.draw,power.limit,temperature.gpu --format=csv,noheader,nounits -lms 200 > "$out/board.csv" &
mon=$!
ELOG=/home/lasse/.cache/basalt/696894912d25405a/engine.log; off=$(( $(stat -c %s $ELOG 2>/dev/null || echo 0) + 1 ))
setsid "${cmd[@]}" > "$out/server.log" 2>&1 & srv=$!
cleanup(){ kill -TERM -- "-$srv" 2>/dev/null; wait "$srv" 2>/dev/null; kill $mon 2>/dev/null; wait $mon 2>/dev/null; tail -c +$off $ELOG > "$out/engine.log" 2>/dev/null; }
trap cleanup EXIT
for i in $(seq 1 240); do
  kill -0 $srv 2>/dev/null || { echo "SERVER_EXITED arm=$arm"; tail -30 "$out/server.log"; exit 2; }
  curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && grep -q "weights  loaded" "$out/server.log" && break
  sleep 1
done
curl -s http://127.0.0.1:$PORT/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"RadixArk--Qwen4-35B-A3B-NVFP4","temperature":0,"max_tokens":48,"messages":[{"role":"user","content":"What is the capital of France? Answer in one short sentence."}]}' > "$out/sanity.json"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits > "$out/vram_loaded.txt"
[[ $conc == probe ]] && { echo PROBE_DONE; exit 0; }
IFS=, read -ra CS <<< "$conc"
for c in "${CS[@]}"; do
  echo "CELL_START c=$c $(date -u +%FT%T.%3NZ)" >> "$out/cells.txt"
  python3 /home/lasse/qwen4-work/item91-screen/harness/speed_receipt.py --base-url http://127.0.0.1:$PORT/v1 --model RadixArk--Qwen4-35B-A3B-NVFP4 \
    --engine basalt-rc-4e74c440 --quant nvfp4 --card rtx5090 --drafter $drafter --temperature 0 \
    --contexts "$ctx" --concurrency "$c" --workloads code,prose,structured --reps "$reps" --max-tokens "$mt" \
    --calibrate-prompts --nonce-seed item98-v1 --out "$out/receipt_c$c.json" >> "$out/harness.log" 2>&1
  echo "CELL_END c=$c rc=$? $(date -u +%FT%T.%3NZ)" >> "$out/cells.txt"
  kill -0 $srv 2>/dev/null || { echo "SERVER_DIED during c=$c"; tail -30 "$out/server.log"; break; }
done
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits > "$out/vram_end.txt"
echo "LEG_DONE arm=$arm $(date -u +%FT%TZ)"
