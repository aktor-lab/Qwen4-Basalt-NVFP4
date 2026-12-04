#!/usr/bin/env bash
# Qwen4-35B-A3B NVFP4 on the NVIDIA RTX PRO 4500 Blackwell.
# Verified Basalt revision 40b560297b5a9730c86497d266a8801aacdb2d17 (Maxrio9/basalt, branch qwen4-nvfp4).
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
# Note: Pass --dflash2 /path/to/RadixArk--Qwen4-35B-A3B-Dflash2 for full DFlash2 speed
#       (356.94 8K c=1 / 517.58 8K c=4 agg / 350.53 32K c=1).
#       For 32K c=4 (477.92 tok/s agg), override with:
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
