#!/usr/bin/env bash
# Item #237 per-flag cold ABBA driver (decode + concurrency only; prefill skipped).
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
cd /scratch/work/item237-callita-perflag-f8139c09
H="python3 -u harness/run_abba.py"
$H --arm arm1  --mode df2   --concurrencies 1
$H --arm arm1  --mode plain --concurrencies 1
$H --arm arm2b --mode df2   --concurrencies 4,8
$H --arm arm3  --mode df2   --concurrencies 1,4
$H --arm arm4  --mode df2   --concurrencies 1
$H --arm arm5  --mode df2   --concurrencies 1,4,8,16,32,64
$H --arm arm5  --mode plain --concurrencies 1,4,8,16,32,64
echo "ALL ABBA DONE"
