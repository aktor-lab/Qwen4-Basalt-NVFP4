#!/usr/bin/env bash
# Item #250 cold bracketed ABBA driver (decode + concurrency only; prefill skipped). Same CAS binary in every arm.
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
cd /scratch/work/item250-callita-ple-io-ram-4e74c440
python3 -c 'import json,sys; d=json.load(open("parity/summary.json")); sys.exit(0 if d["all_pass"] and "fail" not in d else 1)' || { echo "PARITY NOT PASSED - refusing ABBA"; exit 3; }
H="python3 -u harness/run_abba.py"
# DF2 c=1 with extra reps (24 steady samples/leg) to resolve RTX 5090 box's 3.11% A-spread
$H --bracket ab  --mode df2   --concurrencies 1 --reps-c1 8
# DF2 c=4..64: symmetric A1->B1->C1->C2->B2->A2 (B vs A, C vs A, C vs B)
$H --bracket abc --mode df2   --concurrencies 4,8,16,32,64
# Plain c=1..64: A1->B1->B2->A2
$H --bracket ab  --mode plain --concurrencies 1,4,8,16,32,64
ps -eo stat=,comm= | awk '$1 ~ /^T/ {print "WARN stopped proc left:", $0}'
echo "ALL ABBA DONE"
