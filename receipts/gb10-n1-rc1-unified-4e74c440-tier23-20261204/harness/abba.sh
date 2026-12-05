#!/usr/bin/env bash
# Internal run cold bracketed base/RC/RC/base decode+concurrency ABBA, DFlash2 then MTP. Prefill sweeps skipped (Owner Directive 2026-12-04 17:56 CET).
R=$HOME/qwen4/rc1-tier23b
run() { n=$1; shift; echo "$(date -Is) start $n"; bash $R/arm.sh $n "$@"; echo "$(date -Is) done $n rc=$?"; sleep 20; }
run DF_A1_base_1a4c7f07 A dflash2
run DF_B1_rc_4e74c440   B dflash2
run DF_B2_rc_4e74c440   B dflash2
run DF_A2_base_1a4c7f07 A dflash2
run MTP_A1_base_1a4c7f07 A mtp
run MTP_B1_rc_4e74c440   B mtp
run MTP_B2_rc_4e74c440   B mtp
run MTP_A2_base_1a4c7f07 A mtp
echo "$(date -Is) ALLDONE"
