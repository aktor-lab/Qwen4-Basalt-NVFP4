#!/usr/bin/env bash
# Qwen4-35B-A3B NVFP4 Launcher for Basalt (Blackwell sm_120 & sm_121)
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) & Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Upstream credit: jesdga95/basalt (PR #1263, PR #1845 boernerpascal & woodsonl, #1427 florian862-art),
#                  ashhart/TensorFold (#6324 & #6582 ronald337k), sliderforthewin/Looped-Qwen4-35B-A3B &
#                  jasontitus/loopedqwen (Jason Titus, MIT), alesha-pro/Looped-Qwen3.8-Flash-Next (Alexey / @superalesha),
#                  Apple (arXiv:2610.02185), EMNLP 2026 (arXiv:2609.24196),
#                  Qwen/Qwen4-35B-A3B, Enntity/Qwen4-35B-A3B-NVFP4,
#                  RadixArk/Qwen4-35B-A3B-Dflash2, Jesus Gulfo (jesdga) for jesdga/Qwen4-35B-A3B-Basalt
#
# Engine: this launcher runs whatever --basalt-bin points at; scripts/install.sh builds the pin
# from ENGINE_PIN.json. RTX 5090 on 32gb-5090: RC3 63b439c9 (qwen4-nvfp4-rtx5090, 96d5198d + 5 host-only
# multi-image fixes). Other cards on 32gb-5090/32gb-pro4500 (RTX PRO 4000/4500/5000): 27d7d9038 (d3ddafb4 +
# 5 host-only multi-image fixes). 96gb (RTX PRO 6000): RC5 a012d6df (hc_fused_batched=1 +
# dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32 + dense_tc_mtile_smem_x=1 +
# native_q80_unmasked_mma=1 + 5 multi-image fixes). 16gb: dfly2-qsa 6be170295 (default DFly2-QSA
# at 64K ctx, --expert-cache 6300, --checkpoint-pool-mib 0; optional --preset speed for 8K ec=6875;
# opt-in --mode mtp / --mode dflash2 / --mode plain preserved). GB10 (spark): 98c56e3f8 (fe4aa1ed8 +
# exact FP32 fused GDN conv+chunk prefill; opt-in B2_EXT --exp gdn_state_dtype=fp8_scaled for c>=64,
# preserving RC5 48f559942 + Windows fseek64 loader fix a230e1794 + opt-in B2 --exp gdn_state_dtype=fp16_scaled
# for c>=8; default launch stays 100% exact FP32 and passes explicit --drafter dflash2-nvfp4).
# Pack handling:
#   - Bundled-DF2 packs — default Pack B-Q6K (46,176,596,756 B) and alternative 85d2c8607e
#     (46,176,601,478 B): 32gb-5090/32gb-pro4500/96gb omit --dflash2 (7b1c97c15, 7b4773dbe, and eee32b19b
#     auto-select dflash2-nvfp4); spark (98c56e3f8) passes --spec 8 --drafter dflash2-nvfp4
#     (explicit --dflash2 <dir> override still works).
#     16gb defaults to --mode dfly2 (BF16 aktor-lab/DFly2-QSA-Qwen4-35B-A3B @ 2e61637d692b via
#     --dfly2-qsa <path>, packed on load to 204.89 MiB NVFP4, 0 B persistent drafter KV, zero --exp);
#     opt-in --mode dflash2 on 16gb still requires explicit --dflash2 <dir> (or QWEN4_DFLASH2).
#   - Legacy pack 4c3f4dbf3b (45,373,384,493 B) or a self-converted pack: kept as-is (zero 46 GB
#     re-download) and served with --dflash2 <RadixArk--Qwen4-35B-A3B-Dflash2>, auto-discovered
#     next to the pack / in the HF cache when --dflash2 is not given (including on spark).
#
# PLE I/O (--ple-io auto, default): discrete sm_120 tiers use --ple-io ram when MemTotal >= 60 GiB
# (a 64 GB+ host; stages the ~20.3 GiB PLE table in THP host RAM, 3-9 s startup, no sudo needed;
# PRO 6000 internal run +1.85..+4.92% decode, 15,104/15,104 exact; RTX 5090 internal run 11,264/11,264
# exact), else --ple-io direct. spark (GB10 unified memory) always keeps --ple-io mapped.
# Lever credit: CallitaCrushes/blackwell-builder-lab (MIT License).
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)

TIER=""
MODEL="${QWEN4_MODEL:-}"
DRAFTER="${QWEN4_DFLASH2:-}"
DFLY2_QSA="${QWEN4_DFLY2:-}"
PACK_KIND="${QWEN4_PACK_KIND:-auto}"
# Exact sizes of the known packs (see ENGINE_PIN.json weights.*). Both bundled-DF2 packs launch
# identically: default Pack B-Q6K (weights.default_pack, sha256 abb82cb5...ed48) and the
# documented alternative jesdga/Qwen4-35B-A3B-Basalt 85d2c8607e (weights.prebuilt_pack).
DEFAULT_PACK_SIZE=46176596756
BUNDLED_PACK_REV="85d2c8607e"
BUNDLED_PACK_SIZE=46176601478
LEGACY_PACK_REV="4c3f4dbf3b"
LEGACY_PACK_SIZE=45373384493
DF2_DIRNAME="RadixArk--Qwen4-35B-A3B-Dflash2"
DFLY2_HF_REPO="aktor-lab/DFly2-QSA-Qwen4-35B-A3B"
DFLY2_HF_REV="2e61637d692b"
DFLY2_DIRNAME="DFly2-QSA-Qwen4-35B-A3B"
DFLY2_FILENAME="drafter_best.safetensors"
if [[ -z "${BASALT_BIN:-}" ]]; then
    if [[ -x "./basalt/bin/basalt" ]]; then
        BASALT_BIN="./basalt/bin/basalt"
    elif [[ -x "$REPO_ROOT/basalt/bin/basalt" ]]; then
        BASALT_BIN="$REPO_ROOT/basalt/bin/basalt"
    elif [[ -x "./bin/basalt" ]]; then
        BASALT_BIN="./bin/basalt"
    else
        BASALT_BIN="bin/basalt"
    fi
fi
PROFILE="${QWEN4_EXPERT_PROFILE:-}"
CONTEXT=""
EXPERT_CACHE_CLI=""
PRESET=""
MAX_RUNNING=""
MODE=""
PLE_IO="${QWEN4_PLE_IO:-auto}"
# 60 GiB MemTotal threshold = a 64 GB host after firmware/kernel reservations.
PLE_RAM_MIN_KIB=$((60 * 1024 * 1024))
KV_FMT=""
HOST="127.0.0.1"
PORT="8080"
GPU_INDEX="0"
DRY_RUN=0
BENCH=0
LORA_SPECS=()
LORA_CLI_GIVEN=0
LOOPED_CLI=0
LOOP_ADAPTER_SPEC=""
LOOP_ADAPTER_CLI_GIVEN=0
LOOP_PASSES=""
LOOP_PASSES_CLI_GIVEN=0
LOOP_CD_OMEGA=""
LOOP_CD_OMEGA_CLI_GIVEN=0
LOOP_CD_REF=""
LOOP_CD_REF_CLI_GIVEN=0
LOOPCD_MODE=""
LOOPCD_MODE_CLI_GIVEN=0
EXTRA_ARGS=()

usage() {
    cat <<'EOF'
Usage: tools/start.sh --tier <tier> --model <path/to/Qwen4-35B-A3B-NVFP4.basalt> [options] [-- <extra basalt args>]

Tiers (32gb-5090 on RTX 5090: RC3 eee32b19b; 32gb-pro4500 and non-5090 cards: 7b1c97c15;
96gb: 7b4773dbe (= 39f8290b + Prefill P1); 16gb: dfly2-qsa 6be170295 (default DFly2-QSA 64K); spark: 98c56e3f8. All 5 tiers enable hybrid suffix drafter --suffix-draft 3 by default, --suffix-draft 0 opt-out. scripts/install.sh builds the pinned engine):
  16gb          RTX 5060 Ti / 5070 Ti / 5080 16 GB (sm_120) — INT8 KV, mmap experts, --checkpoint-pool-mib 0; default DFly2-QSA (--dfly2-qsa <path>, 0 B persistent drafter KV, zero --exp, KL=0.0) at 64K context (--context 65536 --expert-cache 6300, <= 14,924 MiB <= 15,279 MiB usable cap) or --preset speed for 8K peak throughput (--context 8704 --expert-cache 6875, <= 15,232 MiB <= 15,279 MiB). Opt-in fallbacks: --mode mtp (built-in MTP, 8K-128K), --mode dflash2 (8K, pass --dflash2 <dir>), or --mode plain (--spec 0, ec=7000)
  32gb-5090     RTX 5090 32 GB (sm_120) — full-residency DFlash2, direct PLE + INT8 KV (default ctx 32768 with df2_max_t=8,df2_solo_policy=0; --bench or --context 8704 uses peak 8K tuning df2_max_t=40,df2_solo_policy=0,q80p_2048=1; 96d5198d vs d3ddafb4, 8K, power limit 450 W (default 600 W): DF2 stream +2.0..+3.0% c=1, +6.3..+8.7% per stream c=8, per workload; plain unchanged)
  32gb-pro4500  RTX PRO 4500 32 GB Workstation (sm_120) — full-residency DFlash2, direct PLE + INT8 KV, desktop VRAM reserve (7b1c97c15; df2_max_t=8,df2_solo_policy=0,q80p_2048=1; use q80p_2048=0 + --vram-reserve-mib 5600 for 32K c=4)
  96gb          RTX PRO 6000 96 GB (sm_120) — full-residency DFlash2 7b4773dbe (= 39f8290b + Prefill P1: a3b_down_stream_min=65,df2_max_t=8,q80p_2048=0,hc_fused_batched=1,dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32,dense_tc_mtile_smem_x=1,native_q80_unmasked_mma=1,prefill_p1=1; stock 600 W 8K prefill +10.8%..+16.4% / E2E +5.1%..+10.8%, KL=0.0) or --mode plain (hc_fused_batched=1,dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32,dense_tc_mtile_smem_x=1,native_q80_unmasked_mma=1,prefill_p1=1) or --mode mtp, direct PLE + INT8 KV, default ctx 131072 (--bench uses 8704)
  spark         DGX Spark GB10 121 GiB (sm_121) — 98c56e3f8 (fe4aa1ed8 + exact FP32 fused GDN conv+chunk prefill; default df2_solo_policy=0 on GB10 + hybrid suffix drafter --suffix-draft 3 ON by default, --suffix-draft 0 opt-out), mapped unified-memory PLE + INT8 KV + Elastic KV + bundled dflash2-nvfp4 (--spec 8 --drafter dflash2-nvfp4 --exp q80p_2048=1; default ctx 131072, --bench uses 8704; --max-running 1 adds a3b_down_stream_min=1000000; opt in to manual HTTP VRAM resize via -- --vram-elastic). Strictly opt-in --kv nvfp4 (single-slot c=1; use default --kv int8 for c=8/c=64 multi-slot batch windows) adds upstream jesdga95/basalt NVFP4 TC verify_attn + 1-exchange FWHT-256 (code +3.01%, conv +20.50%, structured +27.48% at 2,200 MHz cap). Opt-in fast-lossy flags (never default, refused under --deterministic-parity): Tier-B1 prefill -- --exp prefill_p2=1 (4K +33.73%, 8K +30.23%, 32K +14.93%, upper95_kl 0.000020) or -- --exp prefill_l2_strip=1 (4K +3.00%, 8K +1.95%, max_kl 0.005784); Tier-B2 GDN state for c>=8 batched serving -- --exp gdn_state_dtype=fp16_scaled (B2, KL 0.0160 / up95 0.0212; not for c=1); for high-concurrency c>=64 only -- --exp gdn_state_dtype=fp8_scaled (B2_EXT, KL 0.0262 / up95 0.0368, prose_long PPL 1.0580; not for c<64)

Options:
  --tier <name>          Hardware tier (required)
  --model <file>         Path to Qwen4-35B-A3B-NVFP4.basalt (or env QWEN4_MODEL)
  --dflash2 <dir>        Path to RadixArk/Qwen4-35B-A3B-Dflash2 (or env QWEN4_DFLASH2). Not needed on
                         sm_120 (32gb/96gb) or spark tiers with a bundled-DF2 pack (Pack B-Q6K or
                         85d2c8607e); auto-discovered next to the pack or in the HF cache for the
                         legacy 4c3f4dbf3b pack
  --dfly2-qsa <path>     Path to BF16 DFly2-QSA drafter checkpoint (.safetensors or directory;
                         alias --dfly2, or env QWEN4_DFLY2). Default on 16gb (--mode dfly2);
                         auto-discovered next to the pack or in the HF cache for
                         aktor-lab/DFly2-QSA-Qwen4-35B-A3B (rev 2e61637d692b)
  --pack-kind <kind>     auto | bundled | legacy | custom (or env QWEN4_PACK_KIND; default auto =
                         exact file-size match against Pack B-Q6K / 85d2c8607e / 4c3f4dbf3b)
  --basalt-bin <bin>     Path to basalt binary (default: $BASALT_BIN, ./basalt/bin/basalt, or bin/basalt)
  --profile <file>       Expert profile (default: configs/profiles/qwen4exp-40x256-16gb.prof on 16gb,
                         configs/profiles/qwen4exp-40x256.prof on the other tiers)
  --mode <mode>          Override speculative mode: dfly2 (alias dfly2-qsa) | dflash2 | mtp | plain
  --preset <name>        Optional 16gb DFly2-QSA preset: default | 64k (ctx 65536, ec=6300) |
                         speed | 8k-speed (ctx 8704, ec=6875, <= 15,232 MiB)
  --expert-cache <N>     Override --expert-cache slot count (or 'auto')
  --context <tokens>     Override --max-context (e.g. 8704, 33280, 65536, 131072, 524288)
  --max-running <n>      Override --max-running
  --ple-io <mode>        auto | ram | direct | mapped (or env QWEN4_PLE_IO; default auto). auto on
                         discrete sm_120 tiers: ram if host MemTotal >= 60 GiB (64 GB+ RAM; ~20.3 GiB
                         PLE table in THP RAM, +1.85..+4.92% decode on PRO 6000, no sudo), else
                         direct; spark (GB10 unified memory) always mapped
  --kv <fmt>             Override --kv (fp16 | int8 | nvfp4; nvfp4 is opt-in single-slot c=1 on spark --max-running 1)
  --gpu <index>          GPU index (default: 0; sets CUDA_DEVICE_ORDER=PCI_BUS_ID)
  --host <addr>          Bind host when using HTTP serve wrapper (default: 127.0.0.1)
  --port <port>          Bind port when using HTTP serve wrapper (default: 8080)
  --bench                Cold benchmark mode: appends --prompt-cache 0 --answer-room 0
                         (and --checkpoint-pool-mib 0 on 16gb) and defaults --context to the
                         receipt depth (8704 on 32gb-5090/96gb/spark and 16gb non-dfly2 modes,
                         33024 on 32gb-pro4500; 16gb dfly2 keeps its 65536 default unless
                         --preset speed or --context is explicitly passed)
  --lora <spec>          Optional load-time PEFT LoRA adapter (default: off; opt-in experimental;
                         repeatable to stack; promotes patched Q6_K projections to Q8_0 at load
                         with 0% decode overhead; requires a Basalt binary with load-time --lora support):
                           omp               Opt-in experimental OMP (oh-my-pi) coding-agent adapter
                                             (wolfiesch/Qwen4-35B-A3B-omp-v3-lora, by wolfiesch;
                                              verified +16.67 pp accuracy lift and 2.02x speedup inside OMP)
                           hermes            Opt-in experimental Hermes Agent adaptation /
                                             latency-reduction adapter
                                             (harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview,
                                              by harness-hub)
                           <owner>/<repo>    Any Hugging Face PEFT LoRA repo (auto-cached / downloaded)
                           <dir>             Local PEFT directory (adapter_config.json +
                                             adapter_model.safetensors)
                           <target>:<scale>  Optional scale suffix (default 1.0, e.g. omp:0.8, hermes:1.0)
                           off | none        Disable LoRA (overrides env QWEN4_LORA or earlier --lora)
                         Env: QWEN4_LORA, QWEN4_LORA_CACHE_DIR.
  --looped               Enable opt-in experimental Looped Qwen4 preset 'alesha-v3'
                         (sliderforthewin/Looped-Qwen4-35B-A3B, MIT) at T=2 (--loop-passes 2)
                         and --loop-cd-omega 0.0 (OFF). Default: off (0 extra download).
                         Verified T=2 (omega=0.0): AIME 2026 83.3% -> 90.0% at -18.1% completion
                         tokens (0.79x per-token rate, 77.3% DFlash2 acceptance).
  --no-looped            Disable looped adapter (overrides QWEN4_LOOPED / QWEN4_LOOP_ADAPTER
                         or earlier --looped / --loop-adapter)
  --loop-adapter <spec>  Optional looped Qwen4 checkpoint (default: off; opt-in experimental;
                         requires a Basalt binary with looped-adapter support):
                           alesha-v3         Jason Titus MIT Looped-Qwen4-35B-A3B checkpoint
                                             (sliderforthewin/Looped-Qwen4-35B-A3B, pinned revision)
                           <owner>/<repo>[:file.safetensors]
                                             Any Hugging Face looped checkpoint repo + .json sidecar
                           <path>            Local .safetensors file (with sibling .json) or dir
                           off | none        Disable looped adapter
  --loop-passes <N>      Recurrent core passes: 1 | 2 | 3 (default: 2 when --looped is enabled)
  --loop-cd-omega <F>    LoopCD-Hidden extrapolation weight entering coda (default: 0.0 = OFF).
                         WARNING: untrained non-zero omega regresses adversarial flaw-checking
                         (Proofs25: 44% -> 24% at omega=0.15); keep 0.0 (OFF) unless evaluating a
                         trained LoopCD-Hidden checkpoint.
  --loop-cd-ref <mode>   LoopCD-Hidden reference pass state: prev | first (needs --looped or
                         --loop-adapter)
  --loopcd-mode <mode>   Inference-time Patch 0001 DFlash2-safe reasoning loop wrap guard:
                         off | wrap (default: off; works standalone on unlooped base Qwen4-35B-A3B
                         or paired alongside --looped; requires Patch 0001 Basalt server support).
                         Env: QWEN4_LOOPED, QWEN4_LOOP_ADAPTER, QWEN4_LOOP_PASSES,
                              QWEN4_LOOP_CD_OMEGA, QWEN4_LOOP_CD_REF, QWEN4_LOOPCD_MODE,
                              QWEN4_LOOP_CACHE_DIR.
  --dry-run              Print the exact resolved command and exit 0
  -h, --help             Show this help message

Examples:
  Default 16 GB (DFly2-QSA 64K ctx, ec=6300, --checkpoint-pool-mib 0):
    tools/start.sh --tier 16gb --model ./weights/Qwen4-35B-A3B-NVFP4.basalt
  16 GB 8K speed preset (DFly2-QSA 8K ctx, ec=6875):
    tools/start.sh --tier 16gb --preset speed --model ./weights/Qwen4-35B-A3B-NVFP4.basalt
  Default 32 GB (clean base, no LoRA, no loop adapter, no LoopCD guard):
    tools/start.sh --tier 32gb-5090 --model ./weights/Qwen4-35B-A3B-NVFP4.basalt
  Opt-in OMP adapter (default scale 1.0, or custom :scale):
    tools/start.sh --tier 32gb-5090 --model ./weights/Qwen4-35B-A3B-NVFP4.basalt --lora omp
  Opt-in Hermes Agent adapter:
    tools/start.sh --tier 32gb-5090 --model ./weights/Qwen4-35B-A3B-NVFP4.basalt --lora hermes
  Opt-in Looped Qwen4 (T=2, omega=0.0) + Patch 0001 LoopCD wrap guard:
    tools/start.sh --tier 32gb-5090 --model ./weights/Qwen4-35B-A3B-NVFP4.basalt --looped --loopcd-mode wrap
  Standalone Patch 0001 LoopCD wrap guard (no looped adapter):
    tools/start.sh --tier 32gb-5090 --model ./weights/Qwen4-35B-A3B-NVFP4.basalt --loopcd-mode wrap
EOF
}

while (( $# > 0 )); do
    case "$1" in
        --tier)         TIER="${2:?missing value for --tier}"; shift 2 ;;
        --model)        MODEL="${2:?missing value for --model}"; shift 2 ;;
        --dflash2)      DRAFTER="${2:?missing value for --dflash2}"; shift 2 ;;
        --dfly2-qsa|--dfly2)
                        DFLY2_QSA="${2:?missing value for $1}"; shift 2 ;;
        --dfly2-qsa=*|--dfly2=*)
                        DFLY2_QSA="${1#*=}"; shift ;;
        --pack-kind)    PACK_KIND="${2:?missing value for --pack-kind}"; shift 2 ;;
        --basalt-bin)   BASALT_BIN="${2:?missing value for --basalt-bin}"; shift 2 ;;
        --profile)      PROFILE="${2:?missing value for --profile}"; shift 2 ;;
        --mode)         MODE="${2:?missing value for --mode}"; shift 2 ;;
        --mode=*)       MODE="${1#--mode=}"; shift ;;
        --preset)       PRESET="${2:?missing value for --preset}"; shift 2 ;;
        --preset=*)     PRESET="${1#--preset=}"; shift ;;
        --expert-cache) EXPERT_CACHE_CLI="${2:?missing value for --expert-cache}"; shift 2 ;;
        --expert-cache=*) EXPERT_CACHE_CLI="${1#--expert-cache=}"; shift ;;
        --context)      CONTEXT="${2:?missing value for --context}"; shift 2 ;;
        --max-running)  MAX_RUNNING="${2:?missing value for --max-running}"; shift 2 ;;
        --ple-io)       PLE_IO="${2:?missing value for --ple-io}"; shift 2 ;;
        --kv)           KV_FMT="${2:?missing value for --kv}"; shift 2 ;;
        --gpu)          GPU_INDEX="${2:?missing value for --gpu}"; shift 2 ;;
        --host)         HOST="${2:?missing value for --host}"; shift 2 ;;
        --port)         PORT="${2:?missing value for --port}"; shift 2 ;;
        --bench)        BENCH=1; shift ;;
        --lora)
            if (( $# < 2 )) || [[ -z "$2" || "$2" == --* ]]; then
                echo "Error: --lora requires a value (hermes, omp, <owner/repo>[:scale], or <dir>[:scale])." >&2
                exit 2
            fi
            LORA_CLI_GIVEN=1
            LORA_SPECS+=("$2")
            shift 2
            ;;
        --lora=*)
            LORA_VAL="${1#--lora=}"
            if [[ -z "$LORA_VAL" ]]; then
                echo "Error: --lora requires a non-empty value." >&2
                exit 2
            fi
            LORA_CLI_GIVEN=1
            LORA_SPECS+=("$LORA_VAL")
            shift
            ;;
        --looped)
            LOOPED_CLI=1
            LOOP_ADAPTER_CLI_GIVEN=1
            if [[ -z "$LOOP_ADAPTER_SPEC" || "$LOOP_ADAPTER_SPEC" == "off" || "$LOOP_ADAPTER_SPEC" == "none" ]]; then
                LOOP_ADAPTER_SPEC="alesha-v3"
            fi
            shift
            ;;
        --no-looped)
            LOOPED_CLI=0
            LOOP_ADAPTER_CLI_GIVEN=1
            LOOP_ADAPTER_SPEC="off"
            shift
            ;;
        --loop-adapter)
            if (( $# < 2 )) || [[ -z "$2" || "$2" == --* ]]; then
                echo "Error: --loop-adapter requires a value (alesha-v3, <owner/repo>[:file.safetensors], <path>, or off)." >&2
                exit 2
            fi
            LOOP_ADAPTER_CLI_GIVEN=1
            LOOP_ADAPTER_SPEC="$2"
            shift 2
            ;;
        --loop-adapter=*)
            LOOP_VAL="${1#--loop-adapter=}"
            if [[ -z "$LOOP_VAL" ]]; then
                echo "Error: --loop-adapter requires a non-empty value." >&2
                exit 2
            fi
            LOOP_ADAPTER_CLI_GIVEN=1
            LOOP_ADAPTER_SPEC="$LOOP_VAL"
            shift
            ;;
        --loop-passes)
            if (( $# < 2 )) || [[ -z "$2" || "$2" == --* ]]; then
                echo "Error: --loop-passes requires a value (1, 2, or 3)." >&2
                exit 2
            fi
            LOOP_PASSES_CLI_GIVEN=1
            LOOP_PASSES="$2"
            shift 2
            ;;
        --loop-passes=*)
            LOOP_VAL="${1#--loop-passes=}"
            if [[ -z "$LOOP_VAL" ]]; then
                echo "Error: --loop-passes requires a non-empty value (1, 2, or 3)." >&2
                exit 2
            fi
            LOOP_PASSES_CLI_GIVEN=1
            LOOP_PASSES="$LOOP_VAL"
            shift
            ;;
        --loop-cd-omega)
            if (( $# < 2 )) || [[ -z "$2" || "$2" == --* ]]; then
                echo "Error: --loop-cd-omega requires a numeric value (default: 0.0)." >&2
                exit 2
            fi
            LOOP_CD_OMEGA_CLI_GIVEN=1
            LOOP_CD_OMEGA="$2"
            shift 2
            ;;
        --loop-cd-omega=*)
            LOOP_VAL="${1#--loop-cd-omega=}"
            if [[ -z "$LOOP_VAL" ]]; then
                echo "Error: --loop-cd-omega requires a non-empty numeric value." >&2
                exit 2
            fi
            LOOP_CD_OMEGA_CLI_GIVEN=1
            LOOP_CD_OMEGA="$LOOP_VAL"
            shift
            ;;
        --loop-cd-ref)
            if (( $# < 2 )) || [[ -z "$2" || "$2" == --* ]]; then
                echo "Error: --loop-cd-ref requires a value (prev or first)." >&2
                exit 2
            fi
            LOOP_CD_REF_CLI_GIVEN=1
            LOOP_CD_REF="$2"
            shift 2
            ;;
        --loop-cd-ref=*)
            LOOP_VAL="${1#--loop-cd-ref=}"
            if [[ -z "$LOOP_VAL" ]]; then
                echo "Error: --loop-cd-ref requires a non-empty value (prev or first)." >&2
                exit 2
            fi
            LOOP_CD_REF_CLI_GIVEN=1
            LOOP_CD_REF="$LOOP_VAL"
            shift
            ;;
        --loopcd-mode)
            if (( $# < 2 )) || [[ -z "$2" || "$2" == --* ]]; then
                echo "Error: --loopcd-mode requires a value (off or wrap)." >&2
                exit 2
            fi
            LOOPCD_MODE_CLI_GIVEN=1
            LOOPCD_MODE="$2"
            shift 2
            ;;
        --loopcd-mode=*)
            LOOP_VAL="${1#--loopcd-mode=}"
            if [[ -z "$LOOP_VAL" ]]; then
                echo "Error: --loopcd-mode requires a non-empty value (off or wrap)." >&2
                exit 2
            fi
            LOOPCD_MODE_CLI_GIVEN=1
            LOOPCD_MODE="$LOOP_VAL"
            shift
            ;;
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

file_size_bytes() {
    stat -L -c %s -- "$1" 2>/dev/null || stat -L -f %z -- "$1" 2>/dev/null || echo ""
}

# bundled | legacy | custom (exact size match; instant, no 46 GB hash).
classify_pack() {
    local f="$1" size
    if [[ ! -f "$f" ]]; then
        echo "missing"
        return 0
    fi
    size="$(file_size_bytes "$f")"
    if [[ "$size" == "$DEFAULT_PACK_SIZE" || "$size" == "$BUNDLED_PACK_SIZE" ]]; then
        echo "bundled"
    elif [[ "$size" == "$LEGACY_PACK_SIZE" ]]; then
        echo "legacy"
    else
        echo "custom"
    fi
}

# basalt serve changes into its install root before starting the server, so a relative
# --dflash2 directory would no longer resolve ("cannot open .../config.json"). Hand it an
# absolute path: realpath when available, else cd + pwd (or $PWD prefix if it does not exist yet).
# Dry-run placeholders (<path/to/...>) and already-absolute paths are passed through unchanged.
abs_path() {
    local p="$1"
    case "$p" in
        /*|"<"*) printf '%s\n' "$p"; return ;;
    esac
    if command -v realpath >/dev/null 2>&1 && realpath -m -- "$p" >/dev/null 2>&1; then
        realpath -m -- "$p"
    elif [[ -d "$p" ]]; then
        (cd -- "$p" && pwd)
    else
        printf '%s/%s\n' "$PWD" "${p#./}"
    fi
}

# Locate an existing external RadixArk DFlash2 drafter directory without downloading anything.
find_external_dflash2() {
    local pack_dir cand snap
    pack_dir="$(cd -- "$(dirname -- "$MODEL")" 2>/dev/null && pwd || echo "")"
    local -a cands=()
    if [[ -n "$pack_dir" ]]; then
        cands+=("$pack_dir/$DF2_DIRNAME" "$pack_dir/../$DF2_DIRNAME" "$pack_dir/Qwen4-35B-A3B-Dflash2")
    fi
    cands+=("$REPO_ROOT/weights/$DF2_DIRNAME" "$REPO_ROOT/models/$DF2_DIRNAME" "$HOME/models/$DF2_DIRNAME")
    for cand in "${cands[@]}"; do
        if [[ -d "$cand" ]]; then
            (cd -- "$cand" && pwd)
            return 0
        fi
    done
    local hub
    for hub in "${HF_HOME:+$HF_HOME/hub}" "$HOME/.cache/huggingface/hub"; do
        [[ -n "$hub" && -d "$hub/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots" ]] || continue
        for snap in "$hub"/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/*/; do
            if [[ -d "$snap" ]]; then
                (cd -- "$snap" && pwd)
                return 0
            fi
        done
    done
    echo ""
}

# Locate an existing BF16 DFly2-QSA drafter checkpoint (.safetensors) without downloading anything.
find_dfly2_drafter() {
    local pack_dir="" cand dir fname hub snap
    if [[ "$MODEL" != "<"*">" ]]; then
        pack_dir="$(cd -- "$(dirname -- "$MODEL")" 2>/dev/null && pwd || echo "")"
    fi
    local -a dirs=()
    if [[ -n "$pack_dir" ]]; then
        dirs+=(
            "$pack_dir/$DFLY2_DIRNAME"
            "$pack_dir/aktor-lab--$DFLY2_DIRNAME"
            "$pack_dir/dfly2-qsa-bf16"
            "$pack_dir/../$DFLY2_DIRNAME"
            "$pack_dir/../aktor-lab--$DFLY2_DIRNAME"
            "$pack_dir/../dfly2-qsa-bf16"
        )
    fi
    dirs+=(
        "$REPO_ROOT/weights/$DFLY2_DIRNAME"
        "$REPO_ROOT/weights/aktor-lab--$DFLY2_DIRNAME"
        "$REPO_ROOT/weights/dfly2-qsa-bf16"
        "$REPO_ROOT/models/$DFLY2_DIRNAME"
        "$REPO_ROOT/models/aktor-lab--$DFLY2_DIRNAME"
        "$REPO_ROOT/models/dfly2-qsa-bf16"
        "$HOME/models/$DFLY2_DIRNAME"
    )
    for dir in "${dirs[@]}"; do
        [[ -d "$dir" ]] || continue
        for fname in "$DFLY2_FILENAME" "model.safetensors"; do
            if [[ -f "$dir/$fname" ]]; then
                printf '%s/%s\n' "$(cd -- "$dir" && pwd)" "$fname"
                return 0
            fi
        done
    done
    for hub in "${HF_HOME:+$HF_HOME/hub}" "$HOME/.cache/huggingface/hub"; do
        [[ -n "$hub" && -d "$hub/models--aktor-lab--$DFLY2_DIRNAME/snapshots" ]] || continue
        for snap in "$hub"/models--aktor-lab--"$DFLY2_DIRNAME"/snapshots/"$DFLY2_HF_REV"*/ "$hub"/models--aktor-lab--"$DFLY2_DIRNAME"/snapshots/*/; do
            [[ -d "$snap" ]] || continue
            for fname in "$DFLY2_FILENAME" "model.safetensors"; do
                if [[ -f "$snap/$fname" ]]; then
                    printf '%s/%s\n' "$(cd -- "$snap" && pwd)" "$fname"
                    return 0
                fi
            done
        done
    done
    echo ""
}

case "$PACK_KIND" in
    auto)
        if [[ "$MODEL" == "<"*">" ]]; then
            # Dry-run without --model: assume the fresh-install default (bundled-DF2 pack).
            PACK_KIND="bundled"
        else
            PACK_KIND="$(classify_pack "$MODEL")"
            if [[ "$PACK_KIND" == "missing" ]]; then
                if (( DRY_RUN )); then
                    PACK_KIND="custom"
                else
                    echo "Error: model file not found: $MODEL" >&2
                    exit 2
                fi
            fi
        fi
        ;;
    bundled|legacy|custom) ;;
    *)
        echo "Error: unknown --pack-kind '$PACK_KIND'. Expected: auto, bundled, legacy, or custom." >&2
        exit 2
        ;;
esac

host_mem_total_kib() {
    if [[ -n "${QWEN4_HOST_MEM_KIB:-}" ]]; then
        echo "$QWEN4_HOST_MEM_KIB"   # test override (e.g. dry-run of the low-RAM path)
        return 0
    fi
    awk '/^MemTotal:/ {print $2; exit}' /proc/meminfo 2>/dev/null || echo 0
}

case "$PLE_IO" in
    auto|ram|direct|mapped) ;;
    *)
        echo "Error: unknown --ple-io '$PLE_IO'. Expected: auto, ram, direct, or mapped." >&2
        exit 2
        ;;
esac

if [[ "$PLE_IO" == "auto" ]]; then
    case "$TIER" in
        spark)
            # DGX Spark GB10: unified memory, keep mapped PLE.
            PLE_IO="mapped"
            ;;
        16gb|32gb-5090|32gb-pro4500|96gb)
            MEM_KIB="$(host_mem_total_kib)"
            if [[ "$MEM_KIB" =~ ^[0-9]+$ ]] && (( MEM_KIB >= PLE_RAM_MIN_KIB )); then
                PLE_IO="ram"
                echo "[start] >= 64 GB host RAM detected: using --ple-io ram (+2-5% decode, ~20.3 GiB host RAM); pass --ple-io direct for low-RAM mode" >&2
            else
                PLE_IO="direct"
            fi
            ;;
    esac
fi

# AUTO_DF2_TIER=1: the tier's pinned engine is 7b1c97c15 (32gb-pro4500, non-5090 cards on
# 32gb-5090), 7b4773dbe (96gb), or eee32b19b (RTX 5090 on 32gb-5090); all auto-select
# dflash2-nvfp4 on a bundled-DF2 pack, so --mode dflash2 may omit --dflash2.
# 16gb is pinned to 33fbafcc4 (b1221a49f + upstream 60af88c0 batched-to-short loan fix), which has no auto-default: there a bundled pack with no drafter flag
# would start the pack's BF16 block drafter instead, so --mode dflash2 needs --dflash2 <dir>.
# spark (98c56e3f8, fe4aa1ed8 + exact FP32 fused GDN conv+chunk prefill) uses the bundled drafter with explicit --drafter dflash2-nvfp4.
AUTO_DF2_TIER=1
case "$TIER" in
    16gb) AUTO_DF2_TIER=0 ;;
esac

# Expert profile: 16gb uses its own profile (ac2ea854, 81,940 B; measured with the fixed engine
# ea100a1e), the other tiers keep qwen4exp-40x256.prof (2a49b086, 40,980 B).
if [[ -z "$PROFILE" ]]; then
    if [[ "$TIER" == "16gb" ]]; then
        PROFILE="$REPO_ROOT/configs/profiles/qwen4exp-40x256-16gb.prof"
    else
        PROFILE="$REPO_ROOT/configs/profiles/qwen4exp-40x256.prof"
    fi
fi

if [[ "$MODE" == "dfly2-qsa" ]]; then
    MODE="dfly2"
fi

case "$PRESET" in
    ""|default|64k|speed|8k-speed) ;;
    *)
        echo "Error: unknown --preset '$PRESET'. Expected: default, 64k, speed, or 8k-speed." >&2
        exit 2
        ;;
esac

if [[ -n "$EXPERT_CACHE_CLI" && "$EXPERT_CACHE_CLI" != "auto" && ! "$EXPERT_CACHE_CLI" =~ ^[0-9]+$ ]]; then
    echo "Error: invalid --expert-cache '$EXPERT_CACHE_CLI' (expected non-negative integer or 'auto')." >&2
    exit 2
fi

ARGS=()

case "$TIER" in
    16gb)
        : "${MODE:=dfly2}"
        if [[ "$PRESET" == "speed" || "$PRESET" == "8k-speed" ]]; then
            : "${CONTEXT:=8704}"
        elif [[ "$MODE" == "dfly2" ]]; then
            : "${CONTEXT:=65536}"
        else
            : "${CONTEXT:=8704}"
        fi
        : "${MAX_RUNNING:=1}"
        : "${PLE_IO:=direct}"
        : "${KV_FMT:=int8}"
        if [[ "$MODE" == "dflash2" ]] && (( CONTEXT > 8704 )); then
            echo "Warning: 16 GB DFlash2 is verified at 8K only; use the default --mode dfly2 (64K) or --mode mtp (32K-128K)." >&2
        fi
        if [[ "$MODE" == "dfly2" ]] && (( CONTEXT > 65536 )); then
            echo "Warning: 16 GB DFly2-QSA 64K default fits <= 15,279 MiB at ec=6300; 128K (15,636 MiB) requires tight headroom." >&2
        fi
        if [[ -n "$EXPERT_CACHE_CLI" ]]; then
            EXPERT_CACHE="$EXPERT_CACHE_CLI"
        elif [[ "$MODE" == "dfly2" ]]; then
            # 16 GB DFly2-QSA (<= 15,279 MiB usable cap, --kv int8, --max-running 1, --checkpoint-pool-mib 0):
            #   64K default: ec=6300 (14,892-14,924 MiB <= 15,279 MiB)
            #   8K speed preset (--preset speed / --preset 8k-speed or --context <= 8704): ec=6875 (15,232 MiB <= 15,279 MiB)
            if (( CONTEXT <= 8704 )); then
                EXPERT_CACHE=6875
            else
                EXPERT_CACHE=6300
            fi
        elif [[ "$MODE" == "dflash2" ]]; then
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
        else
            EXPERT_CACHE=6400
        fi
        if [[ "$MODE" == "dfly2" ]] || (( BENCH )); then
            CHECKPOINT_POOL_MIB=0
        else
            CHECKPOINT_POOL_MIB=1024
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
            --checkpoint-pool-mib "$CHECKPOINT_POOL_MIB"
            --max-context "$CONTEXT"
            --max-running "$MAX_RUNNING"
        )
        ;;
    32gb-5090)
        : "${MODE:=dflash2}"
        if (( BENCH )); then
            : "${CONTEXT:=8704}"
        else
            : "${CONTEXT:=32768}"
        fi
        : "${MAX_RUNNING:=8}"
        : "${PLE_IO:=direct}"
        : "${KV_FMT:=int8}"
        ARGS+=(
            --gpu "$GPU_INDEX"
            --kv "$KV_FMT"
            --ple-io "$PLE_IO"
            --resident-experts
            --max-context "$CONTEXT"
            --max-running "$MAX_RUNNING"
        )
        if [[ -n "$EXPERT_CACHE_CLI" ]]; then
            ARGS+=(--expert-cache "$EXPERT_CACHE_CLI")
        fi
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
            --expert-cache "${EXPERT_CACHE_CLI:-10240}"
            --vram-reserve-mib 6200
            --ram-reserve-mib 4096
            --max-context "$CONTEXT"
            --max-running "$MAX_RUNNING"
        )
        ;;
    96gb)
        : "${MODE:=dflash2}"
        if (( BENCH )); then
            : "${CONTEXT:=8704}"
        else
            : "${CONTEXT:=131072}"
        fi
        : "${MAX_RUNNING:=8}"
        : "${PLE_IO:=direct}"
        : "${KV_FMT:=int8}"
        ARGS+=(
            --gpu "$GPU_INDEX"
            --kv "$KV_FMT"
            --ple-io "$PLE_IO"
            --resident-experts
            --expert-cache "${EXPERT_CACHE_CLI:-10240}"
            --adapt-swaps 0
            --peer-adapt-swaps 0
            --max-context "$CONTEXT"
            --max-running "$MAX_RUNNING"
        )
        ;;
    spark)
        : "${MODE:=dflash2}"
        if (( BENCH )); then
            : "${CONTEXT:=8704}"
        else
            : "${CONTEXT:=131072}"
        fi
        : "${MAX_RUNNING:=8}"
        : "${PLE_IO:=mapped}"
        : "${KV_FMT:=int8}"
        ARGS+=(
            --gpu "$GPU_INDEX"
            --kv "$KV_FMT"
            --ple-io "$PLE_IO"
            --expert-cache "${EXPERT_CACHE_CLI:-10240}"
            --adapt-swaps 0
            --peer-adapt-swaps 0
            --max-context "$CONTEXT"
            --max-running "$MAX_RUNNING"
        )
        ;;
    *)
        echo "Error: unknown --tier '$TIER'. Expected one of: 16gb, 32gb-5090, 32gb-pro4500, 96gb, spark." >&2
        exit 2
        ;;
esac

if (( BENCH )); then
    ARGS+=(--prompt-cache 0 --answer-room 0)
fi

if [[ -f "$PROFILE" ]]; then
    ARGS+=(--expert-profile "$PROFILE")
fi

case "$MODE" in
    dfly2)
        if [[ -n "$DFLY2_QSA" ]]; then
            if [[ -d "$DFLY2_QSA" ]]; then
                if [[ -f "$DFLY2_QSA/$DFLY2_FILENAME" ]]; then
                    DFLY2_QSA="$DFLY2_QSA/$DFLY2_FILENAME"
                elif [[ -f "$DFLY2_QSA/model.safetensors" ]]; then
                    DFLY2_QSA="$DFLY2_QSA/model.safetensors"
                elif (( ! DRY_RUN )); then
                    echo "Error: DFly2-QSA directory '$DFLY2_QSA' does not contain $DFLY2_FILENAME or model.safetensors." >&2
                    exit 2
                fi
            elif (( ! DRY_RUN )) && [[ ! -f "$DFLY2_QSA" ]]; then
                echo "Error: DFly2-QSA drafter file not found: $DFLY2_QSA" >&2
                exit 2
            fi
        else
            DFLY2_QSA="$(find_dfly2_drafter)"
            if [[ -z "$DFLY2_QSA" ]]; then
                if (( DRY_RUN )); then
                    DFLY2_QSA="<path/to/$DFLY2_FILENAME>"
                else
                    _dfly2_dl_dir="$(dirname -- "${MODEL:-./weights/x}")/$DFLY2_DIRNAME"
                    echo "Error: --mode dfly2 needs the BF16 DFly2-QSA drafter checkpoint ($DFLY2_HF_REPO @ $DFLY2_HF_REV):" >&2
                    echo "  hf download $DFLY2_HF_REPO --revision $DFLY2_HF_REV --local-dir $_dfly2_dl_dir" >&2
                    echo "  or pass --dfly2-qsa <path/to/$DFLY2_FILENAME> (or set QWEN4_DFLY2)." >&2
                    echo "  Or choose --mode mtp / --mode plain if running without DFly2-QSA." >&2
                    exit 2
                fi
            fi
        fi
        # Zero --exp flags: Basalt dfly2-qsa (6be170295) enables NVFP4 trunk+head packing,
        # split-K GQA, Q8_0 2-bit head screening, and adaptive RegimePolicy by default with KL=0.0.
        ARGS+=(--dfly2-qsa "$(abs_path "$DFLY2_QSA")")
        ;;
    plain)
        ARGS+=(--spec 0)
        if [[ "$TIER" == "96gb" ]]; then
            # PRO 6000 7b4773dbe (= 39f8290b + Prefill P1) verified plain flags (+prefill_p1=1, KL=0.0).
            ARGS+=(--exp "hc_fused_batched=1,dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32,dense_tc_mtile_smem_x=1,native_q80_unmasked_mma=1,prefill_p1=1")
        fi
        ;;
    mtp)
        ARGS+=(--spec 8)
        if [[ "$TIER" != "spark" ]]; then
            # Explicit --drafter mtp: with a bundled-DF2 pack on one card, 7b1c97c15 / 7b4773dbe / eee32b19b
            # would otherwise auto-select dflash2-nvfp4 and 33fbafcc4 (16gb) the pack's BF16 block drafter.
            ARGS+=(--drafter mtp)
        fi
        if [[ "$TIER" == "96gb" ]]; then
            # 6fea4593 MTP bracket: 481.31 c=1 / 1,174.87 c=8 decode (23,032 MiB).
            ARGS+=(--exp "a3b_down_stream_min=65,df2_max_t=8,q80p_2048=0")
        fi
        ;;
    dflash2)
        if [[ -n "$DRAFTER" ]]; then
            # Explicit drafter directory always wins (bit-exact with the bundled section).
            ARGS+=(--spec 8 --dflash2 "$(abs_path "$DRAFTER")")
        elif [[ "$TIER" == "16gb" ]]; then
            # 33fbafcc4 has no dflash2 auto-default, and the 16 GB DFlash2 recipe was measured with the
            # external RadixArk drafter. Require it explicitly rather than guess.
            FOUND_DF2="$(find_external_dflash2)"
            echo "Error: --tier 16gb --mode dflash2 needs the external DFlash2 drafter passed explicitly:" >&2
            echo "  --dflash2 <path/to/$DF2_DIRNAME>   (or set QWEN4_DFLASH2)" >&2
            echo "  The 16 GB engine 33fbafcc4 has no dflash2 auto-default; without the flag a bundled pack" >&2
            echo "  would run its BF16 block drafter, not the measured NVFP4 DFlash2 path." >&2
            if [[ -n "$FOUND_DF2" ]]; then
                echo "  Found one locally: --dflash2 $FOUND_DF2" >&2
            else
                echo "  Download it (~754 MiB, NOT the 46 GB pack):" >&2
                echo "  hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir $(dirname -- "${MODEL:-./models/x}")/$DF2_DIRNAME" >&2
            fi
            echo "  Or use the default --mode dfly2 (64K, 0 B draft KV) or --mode mtp (8K-128K)." >&2
            exit 2
        elif (( AUTO_DF2_TIER )) && [[ "$PACK_KIND" == "bundled" ]]; then
            if [[ "$TIER" == "spark" ]]; then
                echo "[start] Bundled-DF2 pack (Pack B-Q6K or $BUNDLED_PACK_REV) detected: omitting --dflash2; using the pack's dflash2-nvfp4 drafter on 98c56e3f8." >&2
                ARGS+=(--spec 8 --drafter dflash2-nvfp4)
            else
                echo "[start] Bundled-DF2 pack (Pack B-Q6K or $BUNDLED_PACK_REV) detected: omitting --dflash2; the pinned engine (7b1c97c15, 7b4773dbe on PRO 6000, or eee32b19b on RTX 5090) auto-selects dflash2-nvfp4 (multi-GPU: add -- --drafter dflash2-nvfp4)." >&2
                ARGS+=(--spec 8)
            fi
        else
            DRAFTER="$(find_external_dflash2)"
            if [[ -z "$DRAFTER" ]]; then
                if (( DRY_RUN )); then
                    DRAFTER="<path/to/$DF2_DIRNAME>"
                else
                    echo "Error: pack kind '$PACK_KIND' on tier '$TIER' needs the external DFlash2 drafter (~754 MiB, NOT the 46 GB pack):" >&2
                    echo "  hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir $(dirname -- "$MODEL")/$DF2_DIRNAME" >&2
                    echo "  or pass --dflash2 <dir> (or QWEN4_DFLASH2)." >&2
                    exit 2
                fi
            fi
            case "$PACK_KIND" in
                legacy)
                    echo "[start] Reusing existing bit-exact $LEGACY_PACK_REV pack + external DFlash2 ($DRAFTER): zero 46 GB re-download." >&2
                    ;;
                bundled)
                    echo "[start] Bundled-DF2 pack on tier '$TIER' (GB10 recipe uses the external drafter): passing external DFlash2 $DRAFTER." >&2
                    ;;
                *)
                    echo "[start] Custom/self-converted pack: passing external DFlash2 $DRAFTER." >&2
                    ;;
            esac
            ARGS+=(--spec 8 --dflash2 "$(abs_path "$DRAFTER")")
        fi
        case "$TIER" in
            32gb-5090)
                # Wave-8 flags from 6bd4e414 + self-converted pack e8aa71d2: +9-12% c=1 decode over 40b56029
                # + zero_slot race fix. Internal run qualified these 8K flags on 96d5198d vs d3ddafb4 (pack
                # 85d2c8607e, profile 2a49b086, power limit 450 W (default 600 W)): DF2 stream +2.0..+3.0%
                # c=1 and +6.3..+8.7% per stream c=8 per workload, plain unchanged, greedy output identical.
                # Best 8K flags: df2_max_t=40,df2_solo_policy=0,q80p_2048=1. 64K/512K receipts
                # were measured with df2_max_t=8, so longer contexts keep it.
                if (( CONTEXT <= 8704 )); then
                    ARGS+=(--exp "df2_max_t=40,df2_solo_policy=0,q80p_2048=1")
                else
                    ARGS+=(--exp "df2_max_t=8,df2_solo_policy=0")
                fi
                ;;
            96gb)
                # PRO 6000 7b4773dbe (= 39f8290b + Prefill P1) verified DF2 flags on Pack B-Q6K (stock 600 W):
                #   8K prefill +10.84%..+16.43%, E2E +5.12%..+10.80%, KL=0.0; preserves RC5 a012d6df c=8..64 decode wins.
                ARGS+=(--exp "a3b_down_stream_min=65,df2_max_t=8,q80p_2048=0,hc_fused_batched=1,dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32,dense_tc_mtile_smem_x=1,native_q80_unmasked_mma=1,prefill_p1=1")
                ;;
            16gb)
                # 16 GB 8K partial residency (pinned engine ea100a1e = 6278d542 + a9a12277 + ea100a1e, pack 85d2c8607e,
                # profile ac2ea854, external RadixArk drafter, stock clocks 180 W). This command over HTTP
                # (speed_receipt.py --profile iterate), prose / code / structured tok/s:
                #   median_agg_decode_tok_s: c=1 per-stream decode 41.6 / 38.8 / 41.0; c=4 aggregate 30.7 / 27.2 / 27.9;
                #   c=8 aggregate 25.9 / 28.6 / 30.2 (aggregate = all streams' decoded tokens over the window from the
                #   first first-token to the last end, which includes the later streams' serialized 8K prefills,
                #   so it is below c=1 and not a steady-state decode throughput)
                #   (server-side c=1 generation 155.2 / 124.2 / 147.6). No conv figure: the conv cells are
                #   harness-invalid (prompt drift 1.16% > 1% tolerance). No --deterministic-parity here:
                #   a request after a busy round equals the same request on a fresh server (48/48);
                #   streams inside a batch still drift vs --spec 0 (exact with the flag).
                # The receipt ran with the suffix drafter and peer adapt swaps off; ea100a1e enables the
                # suffix drafter by default, and --peer-adapt-swaps 0 is a no-op without a peer GPU.
                ARGS+=(--suffix-draft 0 --peer-adapt-swaps 0)
                ARGS+=(--exp "df2_max_t=8,a3b_down_stream_min=65")
                ;;
            32gb-pro4500)
                # Wave-8 champion (4e74c440): 358.30 8K c=1 (354.73 pooled), 523.00 8K c=4 agg, 356.69 32K c=1.
                # For 32K c=4 (491.33 tok/s agg), override with:
                #   -- --exp df2_max_t=8,df2_solo_policy=0,q80p_2048=0 --vram-reserve-mib 5600
                ARGS+=(--exp "df2_max_t=8,df2_solo_policy=0,q80p_2048=1")
                ;;
            spark)
                # GB10 98c56e3f8 (fe4aa1ed8 + exact FP32 fused GDN conv+chunk prefill; enables dense_tc M-tile adaptive smem_x=3 on sm_121, default df2_solo_policy=0, and --suffix-draft 3):
                #   Balanced default (c=1..8): --exp q80p_2048=1  (100% exact FP32; never passes fp16_scaled or fp8_scaled by default)
                #   Solo c=1 peak: --exp q80p_2048=1,a3b_down_stream_min=1000000
                if (( MAX_RUNNING == 1 )); then
                    ARGS+=(--exp "q80p_2048=1,a3b_down_stream_min=1000000")
                else
                    ARGS+=(--exp "q80p_2048=1")
                fi
                ;;
        esac
        ;;
    *)
        echo "Error: unknown --mode '$MODE'. Expected: dfly2, dflash2, mtp, or plain." >&2
        exit 2
        ;;
esac

resolve_basalt_check_bin() {
    if [[ -x "$BASALT_BIN" ]]; then
        printf '%s\n' "$BASALT_BIN"
    elif command -v "$BASALT_BIN" >/dev/null 2>&1; then
        command -v "$BASALT_BIN"
    fi
}

BASALT_CHECK_BIN=""
BASALT_KNOWN_FLAGS=""
BASALT_KNOWN_FLAGS_LOADED=0

load_basalt_known_flags() {
    if (( DRY_RUN )); then
        return 0
    fi
    if [[ -z "$BASALT_CHECK_BIN" ]]; then
        BASALT_CHECK_BIN="$(resolve_basalt_check_bin || true)"
    fi
    if [[ -n "$BASALT_CHECK_BIN" ]] && (( ! BASALT_KNOWN_FLAGS_LOADED )); then
        BASALT_KNOWN_FLAGS="$("$BASALT_CHECK_BIN" --list-flags 2>/dev/null || true)"
        BASALT_KNOWN_FLAGS_LOADED=1
    fi
}

basalt_lists_flag() {
    local flag="$1"
    printf '%s\n' "$BASALT_KNOWN_FLAGS" | grep -qx -- "$flag"
}

if [[ "$MODE" == "dfly2" ]] && (( ! DRY_RUN )); then
    load_basalt_known_flags
    if [[ -n "$BASALT_CHECK_BIN" ]] && printf '%s\n' "$BASALT_KNOWN_FLAGS" | grep -q '^--' && ! basalt_lists_flag '--dfly2-qsa'; then
        echo "Error: $BASALT_BIN does not support --dfly2-qsa (missing --dfly2-qsa in --list-flags)." >&2
        echo "Build the pinned dfly2-qsa Basalt binary (./scripts/install.sh --tier 16gb), or pass --mode mtp / --mode plain." >&2
        exit 2
    fi
fi

if (( LORA_CLI_GIVEN == 0 )) && [[ -n "${QWEN4_LORA:-}" ]]; then
    LORA_SPECS=("$QWEN4_LORA")
fi

if (( ${#LORA_SPECS[@]} > 0 )); then
    LORA_RESOLVE_CMD=(
        python3 "$SCRIPT_DIR/lora_resolve.py"
        --mode start
        --repo-root "$REPO_ROOT"
        --model "$MODEL"
        --basalt-bin "$BASALT_BIN"
        --download
        --shell
    )
    if (( DRY_RUN )); then
        LORA_RESOLVE_CMD+=(--dry-run)
    fi
    LORA_RESOLVE_CMD+=(-- "${LORA_SPECS[@]}")
    LORA_RC=0
    LORA_OUT="$("${LORA_RESOLVE_CMD[@]}")" || LORA_RC=$?
    if (( LORA_RC != 0 )); then
        exit "$LORA_RC"
    fi
    RESOLVED_LORA_ARGS=()
    eval "$LORA_OUT"
    if (( ${#RESOLVED_LORA_ARGS[@]} > 0 )); then
        ARGS+=("${RESOLVED_LORA_ARGS[@]}")
        load_basalt_known_flags
        if (( ! DRY_RUN )) && [[ -n "$BASALT_CHECK_BIN" ]]; then
            if printf '%s\n' "$BASALT_KNOWN_FLAGS" | grep -q '^--' && ! basalt_lists_flag '--lora'; then
                echo "Error: $BASALT_BIN does not support load-time --lora (missing --lora in --list-flags)." >&2
                echo "Build a Basalt binary from a load-time --lora engine branch (verify with: $BASALT_BIN --list-flags | grep -qx -- --lora)." >&2
                exit 2
            fi
        fi
    fi
fi

if (( LOOP_ADAPTER_CLI_GIVEN == 0 )); then
    if [[ -n "${QWEN4_LOOP_ADAPTER:-}" ]]; then
        LOOP_ADAPTER_SPEC="$QWEN4_LOOP_ADAPTER"
    elif [[ -n "${QWEN4_LOOPED:-}" ]]; then
        case "${QWEN4_LOOPED,,}" in
            1|true|yes|on)  LOOPED_CLI=1; LOOP_ADAPTER_SPEC="alesha-v3" ;;
            0|false|no|off) LOOPED_CLI=0; LOOP_ADAPTER_SPEC="off" ;;
            *)
                echo "Error: invalid QWEN4_LOOPED='${QWEN4_LOOPED}' (expected 1|true|0|false)." >&2
                exit 2
                ;;
        esac
    fi
fi
if (( LOOP_PASSES_CLI_GIVEN == 0 )) && [[ -n "${QWEN4_LOOP_PASSES:-}" ]]; then
    LOOP_PASSES="$QWEN4_LOOP_PASSES"
fi
if (( LOOP_CD_OMEGA_CLI_GIVEN == 0 )) && [[ -n "${QWEN4_LOOP_CD_OMEGA:-}" ]]; then
    LOOP_CD_OMEGA="$QWEN4_LOOP_CD_OMEGA"
fi
if (( LOOP_CD_REF_CLI_GIVEN == 0 )) && [[ -n "${QWEN4_LOOP_CD_REF:-}" ]]; then
    LOOP_CD_REF="$QWEN4_LOOP_CD_REF"
fi
if (( LOOPCD_MODE_CLI_GIVEN == 0 )) && [[ -n "${QWEN4_LOOPCD_MODE:-}" ]]; then
    LOOPCD_MODE="$QWEN4_LOOPCD_MODE"
fi

if (( LOOPED_CLI )) || [[ -n "$LOOP_ADAPTER_SPEC" || -n "$LOOP_PASSES" || -n "$LOOP_CD_OMEGA" || -n "$LOOP_CD_REF" || -n "$LOOPCD_MODE" ]]; then
    LOOP_RESOLVE_CMD=(
        python3 "$SCRIPT_DIR/loop_resolve.py"
        --mode start
        --repo-root "$REPO_ROOT"
        --model "$MODEL"
        --basalt-bin "$BASALT_BIN"
        --download
        --shell
    )
    if (( DRY_RUN )); then
        LOOP_RESOLVE_CMD+=(--dry-run)
    fi
    if (( LOOPED_CLI )); then
        LOOP_RESOLVE_CMD+=(--looped)
    fi
    if [[ -n "$LOOP_ADAPTER_SPEC" ]]; then
        LOOP_RESOLVE_CMD+=(--loop-adapter "$LOOP_ADAPTER_SPEC")
    fi
    if [[ -n "$LOOP_PASSES" ]]; then
        LOOP_RESOLVE_CMD+=(--loop-passes "$LOOP_PASSES")
    fi
    if [[ -n "$LOOP_CD_OMEGA" ]]; then
        LOOP_RESOLVE_CMD+=(--loop-cd-omega "$LOOP_CD_OMEGA")
    fi
    if [[ -n "$LOOP_CD_REF" ]]; then
        LOOP_RESOLVE_CMD+=(--loop-cd-ref "$LOOP_CD_REF")
    fi
    if [[ -n "$LOOPCD_MODE" ]]; then
        LOOP_RESOLVE_CMD+=(--loopcd-mode "$LOOPCD_MODE")
    fi

    LOOP_RC=0
    LOOP_OUT="$("${LOOP_RESOLVE_CMD[@]}")" || LOOP_RC=$?
    if (( LOOP_RC != 0 )); then
        exit "$LOOP_RC"
    fi

    RESOLVED_LOOP_ARGS=()
    RESOLVED_LOOPCD_ARGS=()
    RESOLVED_LOOP_START_FLAGS=()
    RESOLVED_LOOP_CD_OMEGA_EXPLICIT=0
    RESOLVED_LOOP_JSON_OMEGA_ZERO=0
    eval "$LOOP_OUT"

    if (( ${#RESOLVED_LOOP_ARGS[@]} > 0 )); then
        load_basalt_known_flags
        if (( ! DRY_RUN )) && [[ -n "$BASALT_CHECK_BIN" ]] && printf '%s\n' "$BASALT_KNOWN_FLAGS" | grep -q '^--'; then
            if ! basalt_lists_flag '--loop-adapter' || ! basalt_lists_flag '--loop-passes'; then
                echo "Error: $BASALT_BIN does not support --loop-adapter / --loop-passes (missing in --list-flags)." >&2
                echo "Build a Basalt binary with looped-adapter support (verify with: $BASALT_BIN --list-flags | grep -qx -- --loop-adapter)." >&2
                exit 2
            fi
            if [[ -n "$LOOP_CD_REF" ]] && ! basalt_lists_flag '--loop-cd-ref'; then
                echo "Error: $BASALT_BIN does not support --loop-cd-ref (missing in --list-flags)." >&2
                echo "Build a Basalt binary with Track B LoopCD-Hidden support (verify with: $BASALT_BIN --list-flags | grep -qx -- --loop-cd-ref)." >&2
                exit 2
            fi
            if ! basalt_lists_flag '--loop-cd-omega'; then
                if (( RESOLVED_LOOP_CD_OMEGA_EXPLICIT == 1 || RESOLVED_LOOP_JSON_OMEGA_ZERO != 1 )); then
                    echo "Error: $BASALT_BIN does not support --loop-cd-omega (missing in --list-flags)." >&2
                    echo "Build a Basalt binary with Track B LoopCD-Hidden support (verify with: $BASALT_BIN --list-flags | grep -qx -- --loop-cd-omega)." >&2
                    exit 2
                fi
                echo "[start] Note: $BASALT_BIN does not list --loop-cd-omega; omitting implicit --loop-cd-omega 0.0 (checkpoint JSON already sets loop_cd_omega=0.0)." >&2
                FILTERED_LOOP_ARGS=()
                idx=0
                while (( idx < ${#RESOLVED_LOOP_ARGS[@]} )); do
                    if [[ "${RESOLVED_LOOP_ARGS[$idx]}" == "--loop-cd-omega" ]]; then
                        idx=$(( idx + 2 ))
                    else
                        FILTERED_LOOP_ARGS+=("${RESOLVED_LOOP_ARGS[$idx]}")
                        idx=$(( idx + 1 ))
                    fi
                done
                RESOLVED_LOOP_ARGS=("${FILTERED_LOOP_ARGS[@]}")
            fi
        fi
        ARGS+=("${RESOLVED_LOOP_ARGS[@]}")
    fi

    if (( ${#RESOLVED_LOOPCD_ARGS[@]} > 0 )); then
        load_basalt_known_flags
        if (( ! DRY_RUN )) && [[ -n "$BASALT_CHECK_BIN" ]] && ! basalt_lists_flag '--loopcd-mode'; then
            BASALT_SERVE_HELP="$("$BASALT_CHECK_BIN" serve --help 2>&1 || true)"
            if ! printf '%s\n' "$BASALT_SERVE_HELP" | grep -q -- '--loopcd-mode'; then
                if printf '%s\n' "$BASALT_SERVE_HELP" | grep -qE -- 'usage:|--model|--host|--port' || printf '%s\n' "$BASALT_KNOWN_FLAGS" | grep -q '^--'; then
                    echo "Error: $BASALT_BIN does not support --loopcd-mode (missing in '$BASALT_BIN serve --help')." >&2
                    echo "Build a Basalt binary with Patch 0001 LoopCD wrap support (verify with: $BASALT_BIN serve --help | grep -q -- --loopcd-mode)." >&2
                    exit 2
                fi
            fi
        fi
        ARGS+=("${RESOLVED_LOOPCD_ARGS[@]}")
    fi
fi

_merge_exp_csv() {
    local keys=()
    local items=()
    local csv item key found idx
    for csv in "$@"; do
        local IFS=','
        local parts=()
        read -r -a parts <<< "$csv"
        for item in "${parts[@]}"; do
            [[ -z "$item" ]] && continue
            key="${item%%=*}"
            found=-1
            for (( idx = 0; idx < ${#keys[@]}; idx++ )); do
                if [[ "${keys[$idx]}" == "$key" ]]; then
                    found=$idx
                    break
                fi
            done
            if (( found >= 0 )); then
                items[$found]="$item"
            else
                keys+=("$key")
                items+=("$item")
            fi
        done
    done
    local IFS=','
    printf '%s' "${items[*]}"
}

ARGS_EXP_VALS=()
for (( i = 0; i < ${#ARGS[@]}; i++ )); do
    if [[ "${ARGS[$i]}" == "--exp" ]] && (( i + 1 < ${#ARGS[@]} )); then
        ARGS_EXP_VALS+=("${ARGS[$((i + 1))]}")
        (( i += 1 ))
    elif [[ "${ARGS[$i]}" == --exp=* ]]; then
        ARGS_EXP_VALS+=("${ARGS[$i]#--exp=}")
    fi
done

EXTRA_EXP_VALS=()
FILTERED_EXTRA_ARGS=()
for (( i = 0; i < ${#EXTRA_ARGS[@]}; i++ )); do
    if [[ "${EXTRA_ARGS[$i]}" == "--exp" ]] && (( i + 1 < ${#EXTRA_ARGS[@]} )); then
        EXTRA_EXP_VALS+=("${EXTRA_ARGS[$((i + 1))]}")
        (( i += 1 ))
    elif [[ "${EXTRA_ARGS[$i]}" == --exp=* ]]; then
        EXTRA_EXP_VALS+=("${EXTRA_ARGS[$i]#--exp=}")
    else
        FILTERED_EXTRA_ARGS+=("${EXTRA_ARGS[$i]}")
    fi
done

if (( ${#ARGS_EXP_VALS[@]} > 0 && ${#EXTRA_EXP_VALS[@]} > 0 )); then
    MERGED_EXP="$(_merge_exp_csv "${ARGS_EXP_VALS[@]}" "${EXTRA_EXP_VALS[@]}")"
    MERGED_ARGS=()
    MERGED_EXP_EMITTED=0
    for (( i = 0; i < ${#ARGS[@]}; i++ )); do
        if [[ "${ARGS[$i]}" == "--exp" ]] && (( i + 1 < ${#ARGS[@]} )); then
            if (( ! MERGED_EXP_EMITTED )); then
                MERGED_ARGS+=(--exp "$MERGED_EXP")
                MERGED_EXP_EMITTED=1
            fi
            (( i += 1 ))
        elif [[ "${ARGS[$i]}" == --exp=* ]]; then
            if (( ! MERGED_EXP_EMITTED )); then
                MERGED_ARGS+=(--exp "$MERGED_EXP")
                MERGED_EXP_EMITTED=1
            fi
        else
            MERGED_ARGS+=("${ARGS[$i]}")
        fi
    done
    ARGS=("${MERGED_ARGS[@]}")
    EXTRA_ARGS=("${FILTERED_EXTRA_ARGS[@]}")
fi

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
