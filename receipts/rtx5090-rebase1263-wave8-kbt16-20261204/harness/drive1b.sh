#!/bin/bash
# Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Internal run phase 1b: sequence-matched af7153c7 spec-0 oracles for the reset cells, plus champion controls per mode.
. <work>/qwen4-work/screen/lib_i26.sh
B=bins/i4/base-af7153c7
python3 reset_i26.py --tag base-spec0-mr8 --binary $B --spec 0 --width 0 --mr 8
python3 reset_i26.py --tag base-spec0-mr1 --binary $B --spec 0 --width 0 --mr 1
python3 reset_i26.py --tag base-spec0-det --binary $B --spec 0 --width 0 --mr 1 --det 1
python3 reset_i26.py --tag champ-spec8-t8-mr8 --binary $P --spec 8 --width 8 --extra-exp "$X" --mr 8
python3 reset_i26.py --tag champ-spec8-t8-det --binary $P --spec 8 --width 8 --extra-exp "$X" --mr 1 --det 1
python3 reset_i26.py --tag w8hc-spec0-mr8 --binary $C --spec 0 --width 0 --mr 8
python3 reset_i26.py --tag w8hc-spec8-t40-q80p-mr1 --binary $C --spec 8 --width 40 --extra-exp "$X,q80p_2048=1" --mr 1
echo ---; python3 cmp_reset_i26.py && echo RESET_ALL_PASS || echo RESET_FAIL
echo PHASE1BDONE
