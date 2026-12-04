#!/bin/bash
# Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Part 2: #1263 rebase 40b560297b perf arms B/C/D on RTX 5090, each preceded by its own token-ID parity cells
# (compared with the same-toolchain af7153c7 baseline by cmp_base.py), closed by a champion control.
H=~/qwen4-work/item4-screen; cd $H; echo $$ > driver.pgid
R=bins/i4/rebase1263
arm() {  # arm <tag> <exp-without-max_t> <width>
  local tag=$1 extra=$2 w=$3
  python3 $H/parity_cmd.py --tag $tag --binary $R --spec 8 --width $w --extra-exp "$extra" > /dev/null 2> gates/$tag.parity.err; echo "PARITYCELLS $tag rc=$?"
  SRC=$H/src-rebase1263 PCACHE=prompt-cache-r1263 SANITY=1 ./perf_i4.sh i4-$tag $R 8 "df2_max_t=$w,$extra" direct int8 > gates/$tag.perf.json 2> gates/$tag.perf.err
  echo "PERF $tag rc=$? $(cat gates/$tag.perf.json)"
}
arm r1263-B-t8 "df2_solo_policy=0" 8
arm r1263-C-t8-q80p "df2_solo_policy=0,q80p_2048=1" 8
arm r1263-B-t40 "df2_solo_policy=0" 40
arm r1263-D-t8-dsm1 "df2_solo_policy=0,a3b_down_stream_min=1" 8
arm r1263-D-t8-dsm1000000 "df2_solo_policy=0,a3b_down_stream_min=1000000" 8
# upstream #1263 baseline with its own MTP drafter (no --dflash2), reference only
SRC=$H/src-af7153c7 PCACHE=prompt-cache-r1263 SANITY=1 ./perf_i4.sh i4-base-af7153c7-mtp8 bins/i4/base-af7153c7 8 "" direct int8 > gates/base-af7153c7-mtp8.perf.json 2> gates/base-af7153c7-mtp8.perf.err
echo "PERF base-af7153c7-mtp8 rc=$? $(cat gates/base-af7153c7-mtp8.perf.json)"
./perf_i4.sh i4-r1263-ctrlA3-champ bins/i4/champ 8 "df2_max_t=8,df2_solo_policy=0" direct int8 > gates/r1263-ctrlA3-champ.perf.json 2> gates/r1263-ctrlA3-champ.perf.err
echo "PERF ctrlA3-champ rc=$? $(cat gates/r1263-ctrlA3-champ.perf.json)"
python3 cmp_base.py r1263:0 r1263:8 r1263-B-t8:8 r1263-C-t8-q80p:8 r1263-B-t40:40 r1263-D-t8-dsm1:8 r1263-D-t8-dsm1000000:8
echo R1263DONE
