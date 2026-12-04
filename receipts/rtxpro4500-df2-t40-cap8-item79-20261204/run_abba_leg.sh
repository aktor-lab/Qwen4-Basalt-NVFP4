#!/usr/bin/env bash
# Item #79 cold ABBA leg: df2_max_t=8 (A) vs df2_max_t=40,df2_c4_cap=8,df2_c8_cap=8 (B), both df2_solo_policy=0, on 6fea459319.
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
set -euo pipefail
source <WORK_DIR>/qwen4-basalt/env.sh
WORKDIR=<WORK_DIR>/qwen4-basalt/item79-df2t40cap8
BRACKET=$1   # ctx8k | ctx32k
LEG=$2       # B1_t8 | C1_t40cap8 | C2_t40cap8 | B2_t8
ARM=$3       # t8 | t40cap8
PORT=${4:-24979}
BIN=$WORKDIR/bin/basalt-cand-6fea4593
OUT="$WORKDIR/abba/$BRACKET/$LEG"
if [[ -f "$OUT/receipt.json" ]]; then echo "[reuse] $BRACKET/$LEG"; exit 0; fi
rm -rf "$OUT" "$WORKDIR/cache_abba/$BRACKET/$LEG"; mkdir -p "$OUT" "$WORKDIR/cache_abba/$BRACKET/$LEG"
case $ARM in
  t8) EXP="a3b_down_stream_min=65,q80p_2048=1,df2_max_t=8,df2_solo_policy=0";;
  t40cap8) EXP="a3b_down_stream_min=65,q80p_2048=1,df2_max_t=40,df2_c4_cap=8,df2_c8_cap=8,df2_solo_policy=0";;
  *) echo "bad arm $ARM" >&2; exit 2;;
esac
case $BRACKET in
  ctx8k) MAXCTX=16384; MAXRUN=8; CTXS=8192; CONCS=1,4,8; WLS=code,prose,structured,conv;;
  ctx32k) MAXCTX=36864; MAXRUN=4; CTXS=32768; CONCS=1; WLS=code,prose,structured;;
  *) echo "bad bracket" >&2; exit 2;;
esac
CMD=(env XDG_CACHE_HOME="$WORKDIR/cache_abba/$BRACKET/$LEG" "$PY" "$WORKDIR/launch_capture.py" "$WORKDIR/serve_src" "$BIN" "$OUT/wire.log"
  --alias RadixArk--Qwen4-35B-A3B-NVFP4 --host 127.0.0.1 --port "$PORT" --gpu 0 --answer-room 0
  --model <WORK_DIR>/qwen4-basalt/Qwen4-35B-A3B-NVFP4.basalt --max-context $MAXCTX
  --expert-profile <WORK_DIR>/qwen4-basalt/qwen4exp-40x256.prof --expert-cache 10240 --resident-experts
  --ple-io direct --kv int8 --adapt-swaps 0 --peer-adapt-swaps 0 --pool-workers 4 --prefill-cpu-share 0
  --ram-reserve-mib 4096 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --max-running $MAXRUN --prompt-cache 0
  --exp "$EXP" --spec 8 --drafter dflash2 --dflash2 <WORK_DIR>/qwen4-basalt/dflash2)
printf "%q " "${CMD[@]}" > "$OUT/command.txt"
nvidia-smi --query-gpu=timestamp,memory.used,clocks.sm,clocks.mem,pstate,power.draw,power.limit,temperature.gpu --format=csv,noheader,nounits -lms 100 > "$OUT/board.csv" &
MON=$!
setsid "${CMD[@]}" > "$OUT/server.log" 2>&1 &
SRV=$!
cleanup() { kill -TERM -- "-$SRV" 2>/dev/null || true; wait "$SRV" 2>/dev/null || true; kill "$MON" 2>/dev/null || true; wait "$MON" 2>/dev/null || true; }
trap cleanup EXIT
for i in $(seq 1 240); do
  kill -0 "$SRV" 2>/dev/null || { tail -n 40 "$OUT/server.log"; exit 1; }
  if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && grep -q "weights  loaded\|READY" "$OUT/server.log" 2>/dev/null; then break; fi
  sleep 1
done
curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null
grep -q "expert cache 10240 slots," "$OUT/server.log" || echo "[warn] expert cache residency line not found" >&2
"$PY" "$WORKDIR/speed_receipt.py" --base-url "http://127.0.0.1:$PORT/v1" --model RadixArk--Qwen4-35B-A3B-NVFP4 \
  --engine "basalt-6fea4593-$ARM" --quant nvfp4 --card rtxpro4500 --drafter dflash2 \
  --contexts $CTXS --concurrency $CONCS --workloads $WLS --reps 3 --max-tokens 400 --temperature 0 \
  --calibrate-prompts --nonce-seed abba-v1 --out "$OUT/receipt.json" > "$OUT/harness.log" 2>&1
echo "[done] $BRACKET/$LEG"
