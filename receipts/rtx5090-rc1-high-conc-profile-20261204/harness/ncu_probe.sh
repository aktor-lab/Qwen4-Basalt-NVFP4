#!/bin/bash
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Item #98: ncu hardware-counter permission probe (no sudo) on RC1 4e74c440, kernels hc_fused / native_gu_stream / native_down_stream.
H=/home/lasse/qwen4-work/item98-profile; out=$H/ncu; mkdir -p $out
NCU=/opt/nvidia/nsight-compute/2026.2.1/ncu; [ -x $NCU ] || NCU=/usr/local/cuda-13.3/bin/ncu
exec 8>/home/lasse/qwen4-work/wave3/gpu.lock; flock -x 8
$NCU --version > $out/ncu_version.txt 2>&1
cat /proc/driver/nvidia/params | grep -i Profiling > $out/driver_profiling_param.txt
PORT=24985
setsid timeout 360 $NCU --target-processes all -k regex:"hc_fused_kernel|native_gu_stream_kernel|native_down_stream_kernel" --launch-count 3 \
  --metrics dram__bytes_read.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,sm__warps_active.avg.pct_of_peak_sustained_active,launch__occupancy_limit_registers,launch__occupancy_limit_shared_mem \
  -o $out/probe --force-overwrite \
  env PYTHONPATH=/home/lasse/qwen4-work/item4-screen/src-rebase1263 /home/lasse/runs/basalt5090/py/bin/python -m serve.server \
  --alias RadixArk--Qwen4-35B-A3B-NVFP4 --host 127.0.0.1 --port $PORT --gpu 0 --answer-room 0 --engine-bin /home/lasse/qwen4-work/item91-screen/bins/basalt-rc-4e74c440 \
  --model /home/lasse/models/Qwen4-35B-A3B-NVFP4.basalt --max-context 4096 --expert-profile /home/lasse/qwen4-work/qwen4exp-40x256.prof \
  --expert-cache 10240 --resident-experts --ple-io direct --kv int8 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --pool-workers 4 \
  --prefill-cpu-share 0 --max-running 8 --spec 0 --prompt-cache 0 > $out/ncu_probe.log 2>&1 & p=$!
for i in $(seq 1 300); do curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $p 2>/dev/null || break; sleep 1; done
curl -s -m 120 http://127.0.0.1:$PORT/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"RadixArk--Qwen4-35B-A3B-NVFP4","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}' > $out/probe_reply.json
sleep 5
kill -TERM -- -$p 2>/dev/null; sleep 5; pkill -TERM -f "serve.server .*--port $PORT"; sleep 5; pkill -KILL -f "basalt-rc-4e74c440 --serve"
grep -E "ERR_NVGPUCTRPERM|==PROF==|==ERROR==|==WARNING==" $out/ncu_probe.log | sort | uniq -c | head -20 > $out/ncu_probe_summary.txt
echo NCU_PROBE_DONE
