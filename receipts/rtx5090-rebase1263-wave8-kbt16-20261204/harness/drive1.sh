#!/bin/bash
# Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Internal run phase 1 (Arm B): token-ID parity cells for every candidate configuration, then multi-request reset cells.
# Parity first: no timing runs until this prints PARITY_ALL_PASS.
. <work>/qwen4-work/screen/lib_i26.sh; echo $$ > driver.pgid
par w8hc $C 0 0 ""
par w8hc $C 8 8 "$X"
par w8hc-t40 $C 8 40 "$X"
par w8hc-t40-q80p $C 8 40 "$X,q80p_2048=1"
par w8hc-t8-q80p $C 8 8 "$X,q80p_2048=1"
python3 cmp_i26.py; prc=$?
rrc=0
python3 reset_i26.py --tag w8hc-spec8-t8-mr8 --binary $C --spec 8 --width 8 --extra-exp "$X" --mr 8 || rrc=1
python3 reset_i26.py --tag w8hc-spec8-t8-mr1 --binary $C --spec 8 --width 8 --extra-exp "$X" --mr 1 || rrc=1
python3 reset_i26.py --tag w8hc-spec8-t8-det --binary $C --spec 8 --width 8 --extra-exp "$X" --mr 1 --det 1 || rrc=1
python3 reset_i26.py --tag w8hc-spec8-t40-mr1 --binary $C --spec 8 --width 40 --extra-exp "$X" --mr 1 || rrc=1
python3 reset_i26.py --tag w8hc-spec0-mr1 --binary $C --spec 0 --width 0 --mr 1 || rrc=1
python3 reset_i26.py --tag champ-spec8-t8-mr1 --binary $P --spec 8 --width 8 --extra-exp "$X" --mr 1 || echo "(control reset cell failed; informational)"
[[ $prc == 0 && $rrc == 0 ]] && echo PARITY_ALL_PASS || echo "PARITY_FAIL prc=$prc rrc=$rrc"
echo PHASE1DONE
