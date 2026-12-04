#!/bin/bash
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Item #98 nsys steady-state decode captures. usage: prof.sh <arm> <df2|plain> <max_ctx> <ctx> <cpt> <conc_csv> [graph_trace=node]
set -uo pipefail
arm=$1; mode=$2; mctx=$3; ctx=$4; cpt=$5; conc=$6; gt=${7:-node}
H=/home/lasse/qwen4-work/item98-profile
BIN=/home/lasse/qwen4-work/item91-screen/bins/basalt-rc-4e74c440
SRC=/home/lasse/qwen4-work/item4-screen/src-rebase1263
NSYS=/opt/nvidia/nsight-systems/2026.1.3/bin/nsys; [[ -x $NSYS ]] || NSYS=/usr/local/cuda-13.3/bin/nsys
PORT=24984; SESS=item98-$arm
out="$H/nsys/$arm"; mkdir -p "$out"
exec 8>/home/lasse/qwen4-work/wave3/gpu.lock; flock -x 8
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" || { echo GPU_BUSY; exit 9; }
flags=(--model /home/lasse/models/Qwen4-35B-A3B-NVFP4.basalt --max-context "$mctx"
  --expert-profile /home/lasse/qwen4-work/qwen4exp-40x256.prof
  --expert-cache 10240 --resident-experts --ple-io direct --kv int8
  --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --pool-workers 4 --prefill-cpu-share 0
  --ram-reserve-mib 4096 --vram-reserve-mib 1024 --checkpoint-pool-mib 0
  --max-running 64 --prompt-cache 0 --exp df2_max_t=40,df2_solo_policy=0,a3b_down_stream_min=65)
if [[ $mode == df2 ]]; then flags+=(--spec 8 --dflash2 /home/lasse/models/RadixArk--Qwen4-35B-A3B-Dflash2); else flags+=(--spec 0); fi
ELOG=/home/lasse/.cache/basalt/696894912d25405a/engine.log; off=$(( $(stat -c %s $ELOG) + 1 ))
cmd=($NSYS launch --session-new=$SESS --trace=cuda,nvtx,osrt --cuda-graph-trace=$gt --trace-fork-before-exec=true
  env PYTHONPATH="$SRC" /home/lasse/runs/basalt5090/py/bin/python -m serve.server
  --alias RadixArk--Qwen4-35B-A3B-NVFP4 --host 127.0.0.1 --port $PORT --gpu 0 --answer-room 0 --engine-bin "$BIN" "${flags[@]}")
printf "%q " "${cmd[@]}" > "$out/command.txt"
nvidia-smi --query-gpu=timestamp,memory.used,clocks.sm,clocks.mem,pstate,power.draw,power.limit,temperature.gpu --format=csv,noheader,nounits -lms 200 > "$out/board.csv" & mon=$!
setsid "${cmd[@]}" > "$out/server.log" 2>&1 & srv=$!
cleanup(){ pkill -f "load.py http://127.0.0.1:$PORT" 2>/dev/null; $NSYS shutdown --session=$SESS --kill sigterm >/dev/null 2>&1; kill -TERM -- "-$srv" 2>/dev/null; sleep 3; pkill -TERM -f "serve.server .*--port $PORT"; sleep 5; pkill -KILL -f "basalt-rc-4e74c440 --serve"; wait $srv 2>/dev/null; kill $mon 2>/dev/null; tail -c +$off $ELOG > "$out/engine.log"; }
trap cleanup EXIT
for i in $(seq 1 300); do
  kill -0 $srv 2>/dev/null || { echo SERVER_EXITED; tail -30 "$out/server.log"; exit 2; }
  curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && grep -q "weights  loaded" "$out/server.log" && break; sleep 1
done
# warm: one short + one ctx request
python3 $H/harness/load.py http://127.0.0.1:$PORT/v1 1 $ctx $cpt $out/warm.json 64 > /dev/null 2>&1
IFS=, read -ra CS <<< "$conc"
for c in "${CS[@]}"; do
  rm -f $out/ready_c$c.json
  python3 $H/harness/load.py http://127.0.0.1:$PORT/v1 $c $ctx $cpt $out/ready_c$c.json $(( mctx - ctx - 600 )) > $out/load_c$c.log 2>&1 & lp=$!
  for i in $(seq 1 600); do [[ -f $out/ready_c$c.json ]] && break; kill -0 $lp 2>/dev/null || break; sleep 0.5; done
  [[ -f $out/ready_c$c.json ]] || { echo "NOT_READY c=$c"; kill $lp; continue; }
  sleep 4   # let all slots settle into steady decode
  echo "CAP_START c=$c $(date -u +%FT%T.%3NZ)" >> $out/caps.txt
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits > $out/vram_c$c.txt
  $NSYS start --session=$SESS --sample=none --cpuctxsw=none -o $out/c$c --force-overwrite=true >> $out/nsys_ctl.log 2>&1
  sleep 3
  $NSYS stop --session=$SESS >> $out/nsys_ctl.log 2>&1
  echo "CAP_END c=$c $(date -u +%FT%T.%3NZ)" >> $out/caps.txt
  sleep 6   # uninstrumented steady window for engine per-window stats
  kill $lp; wait $lp 2>/dev/null
  for i in $(seq 1 120); do [[ $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits) -lt 5 ]] && break; sleep 0.5; done
  sleep 2
done
echo PROF_DONE $arm
