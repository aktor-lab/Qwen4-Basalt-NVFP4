#!/usr/bin/env bash
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Item #88 cold ABBA leg on RTX PRO 4500 box (RTX PRO 4500). kind=pf (32768,131072 c=1 max-tokens 1) | dec (8192 c=1,4,8 max-tokens 400)
set -euo pipefail
source ./qwen4-basalt/env.sh
W=./qwen4-basalt/item88-qsa2blk
QB=./qwen4-basalt
arm=$1; bin_path=$2; engine_tag=$3; kind=$4; PORT=${5:-24988}
EXP="a3b_down_stream_min=65,q80p_2048=1,df2_max_t=8,df2_solo_policy=0"
if [[ "$kind" == "pf" ]]; then
  max_ctx=135168; max_running=1; contexts=32768,131072; conc=1; max_tokens=1; reps=3; wls=code,prose,structured
else
  max_ctx=16384; max_running=8; contexts=8192; conc=1,4,8; max_tokens=400; reps=3; wls=conv,structured,prose
fi
out="$W/speed/$arm"
if [[ -f "$out/receipt.json" ]]; then echo "[reuse] $arm"; exit 0; fi
rm -rf "$out"; mkdir -p "$out/cache"
! ss -ltn | grep -q ":$PORT "
CMD=(env XDG_CACHE_HOME="$out/cache" "$PY" "$W/launch_capture.py" "$W/serve_src" "$bin_path" "$out/wire.log"
  --alias RadixArk--Qwen4-35B-A3B-NVFP4 --host 127.0.0.1 --port "$PORT" --gpu 0 --answer-room 0
  --model $QB/Qwen4-35B-A3B-NVFP4.basalt --max-context $max_ctx
  --expert-profile $QB/qwen4exp-40x256.prof --expert-cache 10240 --resident-experts
  --ple-io direct --kv int8 --adapt-swaps 0 --peer-adapt-swaps 0 --pool-workers 4 --prefill-cpu-share 0
  --ram-reserve-mib 4096 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --max-running $max_running --prompt-cache 0
  --exp "$EXP" --spec 8 --drafter dflash2 --dflash2 $QB/dflash2)
printf "%q " "${CMD[@]}" > "$out/command.txt"
ENGLOG=$HOME/.cache/basalt/f9104b240eb62bdc/engine.log; ENGOFF=$(stat -c %s "$ENGLOG" 2>/dev/null || echo 0)
nvidia-smi --query-gpu=timestamp,memory.used,clocks.sm,clocks.mem,pstate,power.draw,power.limit,temperature.gpu \
  --format=csv,noheader,nounits -lms 100 > "$out/board.csv" &
MON=$!
setsid "${CMD[@]}" > "$out/server.log" 2>&1 &
SRV=$!
cleanup() { kill -TERM -- "-$SRV" 2>/dev/null || true; wait "$SRV" 2>/dev/null || true; kill "$MON" 2>/dev/null || true; wait "$MON" 2>/dev/null || true; }
trap cleanup EXIT
ready=0
for i in $(seq 1 300); do
  kill -0 "$SRV" 2>/dev/null || { echo "SERVER_EXITED_EARLY $arm" >&2; tail -n 40 "$out/server.log" >&2; exit 2; }
  if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && grep -q "weights  loaded\|READY" "$out/server.log" 2>/dev/null; then ready=1; break; fi
  sleep 1
done
[[ "$ready" == 1 ]] || { echo "SERVER_TIMEOUT $arm" >&2; tail -n 40 "$out/server.log" >&2; exit 3; }
grep -q "expert cache 10240 slots," "$out/server.log" || echo "[warn] expert cache residency line not found" >&2
curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
  -d '{"model":"RadixArk--Qwen4-35B-A3B-NVFP4","temperature":0,"max_tokens":48,"messages":[{"role":"user","content":"What is the capital of France? Answer in one short sentence."}]}' \
  > "$out/sanity.json" || true
"$PY" "$W/speed_receipt.py" --base-url "http://127.0.0.1:$PORT/v1" --model RadixArk--Qwen4-35B-A3B-NVFP4 \
  --engine "$engine_tag" --quant nvfp4 --card rtxpro4500 --drafter spec8-dflash2-direct-int8 \
  --contexts $contexts --concurrency $conc --workloads $wls --reps $reps --max-tokens $max_tokens --temperature 0 \
  --calibrate-prompts --nonce-seed abba-v1 --out "$out/receipt.json.tmp" > "$out/harness.log" 2>&1
tail -c +$((ENGOFF+1)) "$ENGLOG" | grep -E "prompt chunk|borrows|elastic KV|expert cache [0-9]+ slots|swaps|error|warning" > "$out/engine_excerpt.log" || true
mv "$out/receipt.json.tmp" "$out/receipt.json"
nvidia-smi --query-gpu=memory.used,power.limit --format=csv,noheader,nounits > "$out/vram_end.txt"
echo "LEG_DONE $arm $(date -u +%FT%TZ)"
