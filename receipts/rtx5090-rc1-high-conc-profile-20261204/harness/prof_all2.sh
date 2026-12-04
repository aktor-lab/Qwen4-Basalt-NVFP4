#!/bin/bash
cd /home/lasse/qwen4-work/item98-profile
while ps -eo args | grep -q "^/bin/bash harness/prof_all\.sh$"; do sleep 5; done
harness/prof.sh plain-8k-r plain 16384 8192 5.3 8,16,32,64
echo PROF2_DONE
