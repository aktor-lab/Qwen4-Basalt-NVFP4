#!/bin/bash
# Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Internal run phase 4: cross-check with the internal runs fixed-prompt harness (bench_exact.py via run_speed_i4.sh: exact 8192
# prompt tokens, same texts every run, so draft acceptance does not change between runs). Same server flags.
# Run because the speed_receipt.py c=8 decode metric at df2_max_t=40 put the candidate ~2% under the control mean.
. <work>/qwen4-work/screen/lib_i26.sh; echo $$ > driver.pgid
bx() {  # bx <tag> <binary> <src> <exp>
  ( cd <work>/qwen4-work/lane3-dflash2; export PCACHE=prompt-cache-r1263 SANITY=1 SRC=$3
    [[ -s speed/i26x-$1/receipt.json ]] || { rm -rf speed/i26x-$1; ./run_speed_i4.sh i26x-$1 $2 8 "$4" direct int8 16384 8 8192 1,4,8 code,prose,structured 3 400 >/dev/null 2>speed-i26x-$1.err; }
    python3 - speed/i26x-$1/receipt.json $1 <<"PY"
import json,sys,statistics as s
r=json.load(open(sys.argv[1])); m=lambda c,k: round(s.mean(x[k] for x in r["cells"] if x["concurrency"]==c),2)
print("BX", sys.argv[2], json.dumps({"c1":m(1,"median_stream_tok_s"),"c4":m(4,"median_agg_tok_s"),"c8":m(8,"median_agg_tok_s"),"vram":r["peak_vram_mib"]}))
PY
  )
}
bx P-t40-r1 $P $PSRC "df2_max_t=40,$X"
bx C-t40-r1 $C $CSRC "df2_max_t=40,$X"
bx C-t40-r2 $C $CSRC "df2_max_t=40,$X"
bx P-t40-r2 $P $PSRC "df2_max_t=40,$X"
bx P-t8-r1 $P $PSRC "df2_max_t=8,$X"
bx C-t8-r1 $C $CSRC "df2_max_t=8,$X"
bx C-t8-r2 $C $CSRC "df2_max_t=8,$X"
bx P-t8-r2 $P $PSRC "df2_max_t=8,$X"
bx C-t40-q80p-r1 $C $CSRC "df2_max_t=40,$X,q80p_2048=1"
bx C-t40-q80p-r2 $C $CSRC "df2_max_t=40,$X,q80p_2048=1"
echo PHASE4DONE
