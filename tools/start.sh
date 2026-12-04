#!/usr/bin/env bash
# Qwen4-35B-A3B NVFP4 Launcher for Basalt (Blackwell sm_120 & sm_121)
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) & Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Upstream credit: jesdga95/basalt (PR #1263), Qwen/Qwen4-35B-A3B, RadixArk/Qwen4-35B-A3B-Dflash2
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)

TIER=""
MODEL="${QWEN4_MODEL:-}"
DRAFTER="${QWEN4_DFLASH2:-}"
if [[ -z "${BASALT_BIN:-}" ]]; then
    if [[ -x "./bin/basalt" ]]; then
        BASALT_BIN="./bin/basalt"
    else
        BASALT_BIN="bin/basalt"
    fi
fi
PROFILE="${QWEN4_EXPERT_PROFILE:-$REPO_ROOT/configs/profiles/qwen4exp-40x256.prof}"
CONTEXT=""
MAX_RUNNING=""
MODE=""
PLE_IO=""
KV_FMT=""
HOST="127.0.0.1"
PORT="8080"
GPU_INDEX="0"
DRY_RUN=0
EXTRA_ARGS=()

usage() {
    cat <<'EOF'
Usage: tools/start.sh --tier <tier> --model <path/to/Qwen4-35B-A3B-NVFP4.basalt> [options] [-- <extra basalt args>]

Tiers:
  16gb          RTX 5060 Ti 16 GB (sm_120) — direct PLE, INT8 KV, mmap experts; default built-in MTP (--spec 8, 8K-128K) or --mode dflash2 at 8K (6fea4593: 127.65 c=1 / 181.43 c=4 / 218.82 c=8 decode)
  32gb-5090     RTX 5090 32 GB (sm_120) — full-residency DFlash2, direct PLE + INT8 KV (Wave-8 6bd4e414; df2_max_t=40,df2_solo_policy=0,q80p_2048=1 at <=8704 ctx)
  32gb-pro4500  RTX PRO 4500 32 GB Workstation (sm_120) — full-residency DFlash2, direct PLE + INT8 KV, desktop VRAM reserve (Wave-8 4e74c440; df2_max_t=8,df2_solo_policy=0,q80p_2048=1; use q80p_2048=0 + --vram-reserve-mib 5600 for 32K c=4)
  96gb          RTX PRO 6000 96 GB (sm_120) — full-residency DFlash2 (a3b_down_stream_min=65,df2_max_t=8,q80p_2048=0; 493.03 c=1 / 957.52 c=4 / 1,215.40 c=8 / 2,114.45 c=64 decode) or --mode mtp, direct PLE + INT8 KV (Qwen4 RC1 Unified 4e74c440; speed-neutral vs 6fea4593, ~22K tok/s 32K/131K int8 QSA prefill)
  spark         DGX Spark GB10 121 GiB (sm_121) — mapped unified-memory PLE + full-graph DFlash2 (--exp q80p_2048=1; --max-running 1 adds a3b_down_stream_min=1000000 for 100.77 tok/s solo)

Options:
  --tier <name>          Hardware tier (required)
  --model <file>         Path to Qwen4-35B-A3B-NVFP4.basalt (or env QWEN4_MODEL)
  --dflash2 <dir>        Path to RadixArk/Qwen4-35B-A3B-Dflash2 (or env QWEN4_DFLASH2)
  --basalt-bin <bin>     Path to basalt binary (default: $BASALT_BIN or 'bin/basalt')
  --profile <file>       Path to qwen4exp-40x256.prof (default: configs/profiles/qwen4exp-40x256.prof)
  --mode <mode>          Override speculative mode: dflash2 | mtp | plain
  --context <tokens>     Override --max-context (e.g. 8704, 33280, 65536, 131072, 524288)
  --max-running <n>      Override --max-running
  --ple-io <mode>        Override --ple-io (ram | direct | mapped)
  --kv <fmt>             Override --kv (fp16 | int8)
  --gpu <index>          GPU index (default: 0; sets CUDA_DEVICE_ORDER=PCI_BUS_ID)
  --host <addr>          Bind host when using HTTP serve wrapper (default: 127.0.0.1)
  --port <port>          Bind port when using HTTP serve wrapper (default: 8080)
  --dry-run              Print the exact resolved command and exit 0
  -h, --help             Show this help message
EOF
}

while (( $# > 0 )); do
    case "$1" in
        --tier)         TIER="${2:?missing value for --tier}"; shift 2 ;;
        --model)        MODEL="${2:?missing value for --model}"; shift 2 ;;
        --dflash2)      DRAFTER="${2:?missing value for --dflash2}"; shift 2 ;;
        --basalt-bin)   BASALT_BIN="${2:?missing value for --basalt-bin}"; shift 2 ;;
        --profile)      PROFILE="${2:?missing value for --profile}"; shift 2 ;;
        --mode)         MODE="${2:?missing value for --mode}"; shift 2 ;;
        --context)      CONTEXT="${2:?missing value for --context}"; shift 2 ;;
        --max-running)  MAX_RUNNING="${2:?missing value for --max-running}"; shift 2 ;;
        --ple-io)       PLE_IO="${2:?missing value for --ple-io}"; shift 2 ;;
        --kv)           KV_FMT="${2:?missing value for --kv}"; shift 2 ;;
        --gpu)          GPU_INDEX="${2:?missing value for --gpu}"; shift 2 ;;
        --host)         HOST="${2:?missing value for --host}"; shift 2 ;;
        --port)         PORT="${2:?missing value for --port}"; shift 2 ;;
        --dry-run)      DRY_RUN=1; shift ;;
        -h|--help)      usage; exit 0 ;;
        --)             shift; EXTRA_ARGS+=("$@"); break ;;
        *)              EXTRA_ARGS+=("$1"); shift ;;
    esac
done

if [[ -z "$TIER" ]]; then
    echo "Error: --tier is required (16gb|32gb-5090|32gb-pro4500|96gb|spark)." >&2
    usage >&2
    exit 2
fi

if [[ -z "$MODEL" ]]; then
    if (( DRY_RUN )); then
        MODEL="<path/to/Qwen4-35B-A3B-NVFP4.basalt>"
    else
        echo "Error: --model <path/to/Qwen4-35B-A3B-NVFP4.basalt> (or QWEN4_MODEL) is required." >&2
        exit 2
    fi
fi

ARGS=()

case "$TIER" in
    16gb)
        : "${MODE:=mtp}"
        : "${CONTEXT:=8704}"
        : "${MAX_RUNNING:=1}"
        : "${PLE_IO:=direct}"
        : "${KV_FMT:=int8}"
        if [[ "$MODE" == "dflash2" ]] && (( CONTEXT > 8704 )); then
            echo "Warning: 16 GB DFlash2 is verified at 8K only (6fea4593); use --mode mtp for 32K-128K context." >&2
        fi
        EXPERT_CACHE=6400
        if [[ "$MODE" == "dflash2" ]]; then
            # 6fea4593 8K receipt slots: c=1 6300, c=4 6200, c=8 5600.
            if (( MAX_RUNNING <= 1 )); then
                EXPERT_CACHE=6300
            elif (( MAX_RUNNING <= 4 )); then
                EXPERT_CACHE=6200
            else
                EXPERT_CACHE=5600
            fi
        elif [[ "$MODE" == "plain" ]]; then
            EXPERT_CACHE=7000
        elif (( CONTEXT >= 131072 )); then
            EXPERT_CACHE=5700
        elif (( CONTEXT >= 32768 )) && (( MAX_RUNNING == 1 )); then
            EXPERT_CACHE=6000
        elif (( MAX_RUNNING >= 4 )); then
            EXPERT_CACHE=5600
        fi
        ARGS+=(
            --gpu "$GPU_INDEX"
            --kv "$KV_FMT"
            --ple-io "$PLE_IO"
            --mmap-experts
            --kv-resident 0
            --expert-cache "$EXPERT_CACHE"
            --pool-workers 8
            --adapt-swaps 0
            --prefill-cpu-share 0
            --vram-reserve-mib 1024
            --ram-reserve-mib 6144
            --checkpoint-pool-mib 0
            --prompt-cache 0
            --max-context "$CONTEXT"
            --max-running "$MAX_RUNNING"
        )
        ;;
    32gb-5090)
        : "${MODE:=dflash2}"
        : "${CONTEXT:=8704}"
        : "${MAX_RUNNING:=8}"
        : "${PLE_IO:=direct}"
        : "${KV_FMT:=int8}"
        ARGS+=(
            --gpu "$GPU_INDEX"
            --kv "$KV_FMT"
            --ple-io "$PLE_IO"
            --resident-experts
            --prompt-cache 0
            --max-context "$CONTEXT"
            --max-running "$MAX_RUNNING"
        )
        if (( CONTEXT >= 131072 )); then
            ARGS+=(--kv-resident 0)
        fi
        ;;
    32gb-pro4500)
        : "${MODE:=dflash2}"
        : "${CONTEXT:=33024}"
        : "${MAX_RUNNING:=4}"
        : "${PLE_IO:=direct}"
        : "${KV_FMT:=int8}"
        ARGS+=(
            --gpu "$GPU_INDEX"
            --kv "$KV_FMT"
            --ple-io "$PLE_IO"
            --resident-experts
            --expert-cache 10240
            --vram-reserve-mib 6200
            --ram-reserve-mib 4096
            --prompt-cache 0
            --max-context "$CONTEXT"
            --max-running "$MAX_RUNNING"
        )
        ;;
    96gb)
        : "${MODE:=dflash2}"
        : "${CONTEXT:=8704}"
        : "${MAX_RUNNING:=8}"
        : "${PLE_IO:=direct}"
        : "${KV_FMT:=int8}"
        ARGS+=(
            --gpu "$GPU_INDEX"
            --kv "$KV_FMT"
            --ple-io "$PLE_IO"
            --resident-experts
            --expert-cache 10240
            --adapt-swaps 0
            --peer-adapt-swaps 0
            --prompt-cache 0
            --max-context "$CONTEXT"
            --max-running "$MAX_RUNNING"
        )
        ;;
    spark)
        : "${MODE:=dflash2}"
        : "${CONTEXT:=8704}"
        : "${MAX_RUNNING:=8}"
        : "${PLE_IO:=mapped}"
        ARGS+=(
            --gpu "$GPU_INDEX"
            --ple-io "$PLE_IO"
            --expert-cache 10240
            --vram-elastic
            --adapt-swaps 0
            --peer-adapt-swaps 0
            --prompt-cache 0
            --max-context "$CONTEXT"
            --max-running "$MAX_RUNNING"
        )
        if [[ -n "$KV_FMT" ]]; then
            ARGS+=(--kv "$KV_FMT")
        fi
        ;;
    *)
        echo "Error: unknown --tier '$TIER'. Expected one of: 16gb, 32gb-5090, 32gb-pro4500, 96gb, spark." >&2
        exit 2
        ;;
esac

if [[ -f "$PROFILE" ]]; then
    ARGS+=(--expert-profile "$PROFILE")
fi

case "$MODE" in
    plain)
        ARGS+=(--spec 0)
        ;;
    mtp)
        ARGS+=(--spec 8)
        if [[ "$TIER" == "96gb" ]]; then
            # 6fea4593 MTP bracket: 481.31 c=1 / 1,174.87 c=8 decode (23,032 MiB).
            ARGS+=(--drafter mtp --exp "a3b_down_stream_min=65,df2_max_t=8,q80p_2048=0")
        fi
        ;;
    dflash2)
        if [[ -z "$DRAFTER" ]]; then
            if (( DRY_RUN )); then
                DRAFTER="<path/to/RadixArk--Qwen4-35B-A3B-Dflash2>"
            else
                echo "Error: --dflash2 <path/to/RadixArk--Qwen4-35B-A3B-Dflash2> (or QWEN4_DFLASH2) is required for --mode dflash2." >&2
                exit 2
            fi
        fi
        ARGS+=(--spec 8 --dflash2 "$DRAFTER")
        case "$TIER" in
            32gb-5090)
                # Wave-8 champion (6bd4e414), 8K: +9-12% c=1 decode over 40b56029 + zero_slot race fix.
                # Best 8K flags: df2_max_t=40,df2_solo_policy=0,q80p_2048=1. 64K/512K receipts
                # were measured with df2_max_t=8, so longer contexts keep it.
                if (( CONTEXT <= 8704 )); then
                    ARGS+=(--exp "df2_max_t=40,df2_solo_policy=0,q80p_2048=1")
                else
                    ARGS+=(--exp "df2_max_t=8,df2_solo_policy=0")
                fi
                ;;
            96gb)
                # Wave-8 + basalt main (9de6226b) champion (6fea4593) on official #1263 pack, Tier-3 cold ABBA:
                #   DFlash2 decode: 493.03 c=1 / 957.52 c=4 / 1,215.40 c=8 (23,126 MiB);
                #   c=32 1,707.09 / c=64 2,114.45 with --max-running 64 --context 16384 (37,306 MiB, 0 OOMs).
                ARGS+=(--exp "a3b_down_stream_min=65,df2_max_t=8,q80p_2048=0")
                ;;
            16gb)
                # Wave-8 + basalt main (9de6226b) champion (6fea4593), 8K partial residency:
                #   127.65 c=1 / 181.43 c=4 / 218.82 c=8 decode (384/384 solo + zero_slot parity).
                ARGS+=(--exp "df2_max_t=8,a3b_down_stream_min=65")
                ;;
            32gb-pro4500)
                # Wave-8 champion (4e74c440): 358.30 8K c=1 (354.73 pooled), 523.00 8K c=4 agg, 356.69 32K c=1.
                # For 32K c=4 (491.33 tok/s agg), override with:
                #   -- --exp df2_max_t=8,df2_solo_policy=0,q80p_2048=0 --vram-reserve-mib 5600
                ARGS+=(--exp "df2_max_t=8,df2_solo_policy=0,q80p_2048=1")
                ;;
            spark)
                # GB10 #1263 rebase champion (d77c9e3c):
                #   Balanced default (c=1..8): --exp q80p_2048=1 (97.51 c=1, 90.95 c=4, 102.86 c=8)
                #   Solo c=1 peak (100.77 tok/s): --exp q80p_2048=1,a3b_down_stream_min=1000000
                if (( MAX_RUNNING == 1 )); then
                    ARGS+=(--exp "q80p_2048=1,a3b_down_stream_min=1000000")
                else
                    ARGS+=(--exp "q80p_2048=1")
                fi
                ;;
        esac
        ;;
    *)
        echo "Error: unknown --mode '$MODE'. Expected: dflash2, mtp, or plain." >&2
        exit 2
        ;;
esac

CMD=("$BASALT_BIN" serve --model "$MODEL" --host "$HOST" --port "$PORT" "${ARGS[@]}" "${EXTRA_ARGS[@]}")

if (( DRY_RUN )); then
    printf 'CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=%s' "$GPU_INDEX"
    for arg in "${CMD[@]}"; do
        printf ' %q' "$arg"
    done
    printf '\n'
    exit 0
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
exec "${CMD[@]}"
