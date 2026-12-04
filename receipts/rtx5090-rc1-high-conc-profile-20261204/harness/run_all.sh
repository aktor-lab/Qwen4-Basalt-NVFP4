#!/bin/bash
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
cd /home/lasse/qwen4-work/item98-profile
L=harness/leg.sh
$L df2-8k   df2   64 12288 8192 1,4,8,16,32,64 1024 2
$L plain-8k plain 64 12288 8192 1,4,8,16,32,64 1024 2
$L df2-2k   df2   64 4096 2048 16,32,64 1024 2
$L plain-2k plain 64 4096 2048 16,32,64 1024 2
echo ALL_DONE $(date -u +%FT%TZ)
