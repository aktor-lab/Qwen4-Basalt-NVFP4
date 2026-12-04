#!/bin/bash
cd /home/lasse/qwen4-work/item98-profile
while ps -eo args | grep -q "^/bin/bash harness/prof_all3"; do sleep 5; done
harness/ncu_probe.sh
