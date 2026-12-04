#!/usr/bin/env bash
set -euo pipefail
source /work/qwen4-basalt/env.sh

WORKDIR=/work/qwen4-basalt/item72-6fea4593
BRACKET=$1   # e.g. dflash2_vs_40b56029
LEG=$2       # e.g. B1_base_40b56029
BIN=$3       # path to basalt binary
MODE=$4      # dflash2 | mtp
PORT=${5:-24972}

OUT="$WORKDIR/abba/$BRACKET/$LEG"
if [[ -f "$OUT/receipt.json" ]]; then
  echo "[reuse] $BRACKET/$LEG"
  exit 0
fi
mkdir -p "$OUT" "$WORKDIR/cache_abba/$BRACKET/$LEG"

EXP="a3b_down_stream_min=65,q80p_2048=1,df2_max_t=8"
ENGINE_FLAGS=(
  --model /work/qwen4-basalt/Qwen4-35B-A3B-NVFP4.basalt
  --max-context 16384
  --expert-profile /work/qwen4-basalt/qwen4exp-40x256.prof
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
  --max-running 8
  --prompt-cache 0
  --exp "$EXP"
)
if [[ "$MODE" == "dflash2" ]]; then
  ENGINE_FLAGS+=(--spec 8 --drafter dflash2 --dflash2 /work/qwen4-basalt/dflash2)
elif [[ "$MODE" == "spec0" ]]; then
  ENGINE_FLAGS+=(--spec 0)
elif [[ "$MODE" == "mtp" ]]; then
  ENGINE_FLAGS+=(--spec 8 --drafter mtp)
else
  echo "unknown mode $MODE" >&2
  exit 2
fi

CMD=(
  env XDG_CACHE_HOME="$WORKDIR/cache_abba/$BRACKET/$LEG"
  "$PY" "$WORKDIR/launch_capture.py" "$WORKDIR/serve_src" "$BIN" "$OUT/wire.log"
  --alias RadixArk--Qwen4-35B-A3B-NVFP4
  --host 127.0.0.1
  --port "$PORT"
  --gpu 0
  --answer-room 0
  "${ENGINE_FLAGS[@]}"
)
printf "%q " "${CMD[@]}" > "$OUT/command.txt"

nvidia-smi --query-gpu=timestamp,memory.used,clocks.sm,clocks.mem,pstate,power.draw,power.limit,temperature.gpu \
  --format=csv,noheader,nounits -lms 100 > "$OUT/board.csv" &
MON=$!

setsid "${CMD[@]}" > "$OUT/server.log" 2>&1 &
SRV=$!

cleanup() {
  kill -TERM -- "-$SRV" 2>/dev/null || true
  wait "$SRV" 2>/dev/null || true
  kill "$MON" 2>/dev/null || true
  wait "$MON" 2>/dev/null || true
}
trap cleanup EXIT

for i in $(seq 1 120); do
  kill -0 "$SRV" 2>/dev/null || { tail -n 40 "$OUT/server.log"; exit 1; }
  if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && grep -q "weights  loaded\|READY" "$OUT/server.log" 2>/dev/null; then
    break
  fi
  sleep 1
done
curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null

"$PY" "$WORKDIR/speed_receipt.py" \
  --base-url "http://127.0.0.1:$PORT/v1" \
  --model RadixArk--Qwen4-35B-A3B-NVFP4 \
  --engine "$(basename "$BIN")" \
  --quant nvfp4 \
  --card rtxpro4500 \
  --drafter "$MODE" \
  --contexts 8192 \
  --concurrency 1,4,8 \
  --workloads conv,struct,prose \
  --reps 2 \
  --max-tokens 400 \
  --temperature 0 \
  --calibrate-prompts \
  --nonce-seed "item72-abba-v1" \
  --out "$OUT/receipt.json" > "$OUT/harness.log" 2>&1

echo "[done] $BRACKET/$LEG"
