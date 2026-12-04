#!/bin/bash
cd /home/lasse/qwen4-work/item98-profile
for c in 16 32 64; do harness/prof.sh plain-8k-c$c plain 16384 8192 5.3 $c; done
echo PROF3_DONE
