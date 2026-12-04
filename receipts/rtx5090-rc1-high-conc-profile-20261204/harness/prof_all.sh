#!/bin/bash
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
cd /home/lasse/qwen4-work/item98-profile

P=harness/prof.sh
$P df2-8k   df2   16384 8192 5.3 1,8,16,32,64
$P plain-8k plain 16384 8192 5.3 1,8,16,32,64
$P df2-2k   df2   8192  2048 5.3 64
$P plain-2k plain 8192  2048 5.3 64
echo PROF_ALL_DONE $(date -u +%FT%TZ)
