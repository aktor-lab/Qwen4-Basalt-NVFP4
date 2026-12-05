#!/usr/bin/env bash
# Item #260 driver: exact greedy parity (fail fast) -> cold bracketed ABBA (decode + concurrency only; prefill skipped).
# Same Unified RC2 6278d542 CAS binary (a47d58bb) in every arm. No sudo, no prlimit, stock power/clocks.
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
cd /scratch/work/item260-rc2-ple-ram-busy16-6278d542
{ date -u +%FT%TZ; hostname; uname -r; echo "ulimit -l: $(ulimit -l)"; echo "ulimit -Hl: $(ulimit -Hl)";
  echo "THP enabled: $(cat /sys/kernel/mm/transparent_hugepage/enabled)"; free -m; grep -E 'MemAvailable|AnonHugePages' /proc/meminfo;
  cat /proc/driver/nvidia/version; ls -l /usr/lib/x86_64-linux-gnu/libcuda.so.1; nvidia-smi 2>&1 | head -2 || true;
  sha256sum /scratch/cas/a47d58bbc9809a7a7ae15f059e13b695d5f1ec0420c3652a3b64054925b97b0f/basalt; } > host_env.txt 2>&1
python3 -u harness/run_parity.py
python3 -c 'import json,sys; d=json.load(open("parity/summary.json")); sys.exit(0 if d["all_pass"] else 1)' || { echo "PARITY NOT PASSED - refusing ABBA"; exit 3; }
H="python3 -u harness/run_abba.py"
$H --bracket abc --mode df2   --concurrencies 1 --reps-c1 6
$H --bracket abc --mode df2   --concurrencies 4,8,16,32,64
$H --bracket abc --mode plain --concurrencies 1,4,8,16,32,64
$H --bracket cd  --mode df2   --concurrencies 1,8,16,32
ps -eo stat=,comm= | awk '$1 ~ /^T/ {print "WARN stopped proc left:", $0}'
echo "ALL ABBA DONE"
