#!/bin/bash
# Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Internal run phase 5: c=8 only, df2_max_t=40, fixed-prompt harness, three more interleaved P/C pairs, to size the
# -0.6% c=8 difference seen in phase 4 against the run-to-run spread.
. <work>/qwen4-work/screen/lib_i26.sh; echo $$ > driver.pgid
b8() {  # b8 <tag> <binary> <src>
  ( cd <work>/qwen4-work/lane3-dflash2; export PCACHE=prompt-cache-r1263 SANITY=1 SRC=$3
    [[ -s speed/i26x8-$1/receipt.json ]] || { rm -rf speed/i26x8-$1; ./run_speed_i4.sh i26x8-$1 $2 8 "df2_max_t=40,$X" direct int8 16384 8 8192 8 code,prose,structured 3 400 >/dev/null 2>speed-i26x8-$1.err; }
    python3 -c "
import json,sys,statistics as s
r=json.load(open(sys.argv[1])); v=[x[\"median_agg_tok_s\"] for x in r[\"cells\"]]; print(\"B8\", sys.argv[2], round(s.mean(v),2), v)" speed/i26x8-$1/receipt.json $1 )
}
b8 C-r3 $C $CSRC; b8 P-r3 $P $PSRC; b8 P-r4 $P $PSRC; b8 C-r4 $C $CSRC; b8 C-r5 $C $CSRC; b8 P-r5 $P $PSRC
echo PHASE5DONE
