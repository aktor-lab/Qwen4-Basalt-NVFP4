#!/usr/bin/env bash
# Qwen4-35B-A3B NVFP4 on the NVIDIA RTX PRO 4500 Blackwell.
# Verified Basalt revision 6bd4e4148035c62dc48501e44976f39dec952ab3 (Maxrio9/basalt, branch qwen4-nvfp4, Wave-8).
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
# Note: Pass --dflash2 /path/to/RadixArk--Qwen4-35B-A3B-Dflash2 for full DFlash2 speed
#       (358.30 8K c=1 / 523.00 8K c=4 agg / 356.69 32K c=1).
#       For 32K c=4 (491.33 tok/s agg), override with:
#       --exp df2_max_t=8,df2_solo_policy=0,q80p_2048=0 --vram-reserve-mib 5600
set -euo pipefail

if (( $# < 1 )); then
    echo "Usage: $0 MODEL.basalt [additional Basalt serve options]" >&2
    exit 2
fi
model=$(realpath -- "$1")
shift
config_dir=$(cd -- "$(dirname -- "$0")" && pwd)
exec "${BASALT_BIN:-basalt}" serve "$model" \
    --expert-profile "$config_dir/qwen4exp-40x256.prof" --resident-experts \
    --expert-cache 10240 --kv int8 --ple-io direct \
    --max-context 32768 --max-running 4 \
    --vram-reserve-mib 6200 --ram-reserve-mib 4096 --prompt-cache 0 \
    --spec 8 --exp df2_max_t=8,df2_solo_policy=0,q80p_2048=1 "$@"
