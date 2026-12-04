#!/usr/bin/env bash
# Qwen4-35B-A3B NVFP4 on the NVIDIA RTX PRO 4500 Blackwell.
# Verified Basalt revision 9e73848824f1dee1f1fdd4bbc0feed39036e488d.
# Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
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
    --kv int8 --ple-io direct --max-context 32768 --max-running 1 \
    --vram-reserve-mib 6200 --ram-reserve-mib 4096 --prompt-cache 0 \
    --spec 8 "$@"
