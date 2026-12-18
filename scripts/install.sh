#!/usr/bin/env bash
# Qwen4-35B-A3B NVFP4 Pinned Builder & Local-Weight Discovery for Basalt
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) & Niklas Lenz (Nipale-ai / @niklaslenz_ai)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

PIN_FILE="$ROOT_DIR/ENGINE_PIN.json"
TARGET_DIR="$ROOT_DIR/basalt"
WEIGHTS_DIR="$ROOT_DIR/weights"
ARCH="auto"
TIER="auto"
CUDA_ROOT="${CUDAToolkit_ROOT:-}"
JOBS="$(nproc 2>/dev/null || echo 16)"
DOWNLOAD_WEIGHTS=0
FROM_SAFETENSORS=0
SKIP_WEIGHTS=0
UNSAFE_DEV_REF=""
DRY_RUN=0
VERIFY_PACK=0
UPGRADE_PACK=0
LORA_SPECS=()
RESOLVED_LORA_START_FLAGS=()
LOOPED=0
LOOP_ADAPTER_SPEC=""
LOOP_PASSES=""
LOOP_CD_OMEGA=""
LOOP_CD_REF=""
LOOPCD_MODE=""
RESOLVED_LOOP_ARGS=()
RESOLVED_LOOPCD_ARGS=()
RESOLVED_LOOP_START_FLAGS=()

usage() {
  cat <<'EOF'
Usage: ./scripts/install.sh [options]

Clones and builds aktor-lab/basalt pinned strictly to the matching Blackwell tier
and 40-char commit SHA recorded in ENGINE_PIN.json, then discovers existing local
weights, DFlash2 drafters, or .basalt packs before downloading anything new.
With --download-weights, the default fast-path is the prebuilt Pack B-Q6K
(aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4, SHA-256 verified; no convert.py step;
Enntity/Qwen4-35B-A3B-NVFP4 experts & Qwen/Qwen4-35B-A3B BF16 dense spine Apache-2.0;
see NOTICE for bundled RadixArk DFlash2 terms).

Packs (ENGINE_PIN.json weights.default_pack / weights.prebuilt_pack / weights.legacy_pack):
  Fresh sm_120 install -> bundled-DF2 Pack B-Q6K ONLY (aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4 @
                          9425d7907248e95455ed4d54334e140411709d3d). On qwen4-nvfp4 (7b1c97c15),
                          qwen4-nvfp4-pro6000 (7b4773dbe), and qwen4-nvfp4-rtx5090 (eee32b19b,
                          RC3 96d5198d + multi-image fix) DFlash2 is auto-selected from the pack,
                          so RadixArk/Qwen4-35B-A3B-Dflash2 is NOT downloaded. On 16 GB (dfly2-qsa
                          6be170295), the default launcher mode is DFly2-QSA at 64K context
                          (--download-weights fetches the BF16 aktor-lab/DFly2-QSA-Qwen4-35B-A3B @
                          2e61637d692b drafter, SHA-256 verified); opt-in --mode dflash2 still
                          requires --dflash2 <dir>.
  Fresh GB10 install   -> bundled-DF2 Pack B-Q6K (same as sm_120): the GB10 pin is 98c56e3f8
                          (5-commit sm_121 RC train atop 642ef8f63: default df2_solo_policy=0,
                          hybrid suffix drafter ON, Prefill::Run cancel-sync fix, opt-in --kv nvfp4 /
                          --lora / Tier-B1 prefill / fp16_scaled / fp8_scaled, preserving RC5 48f559942)
                          and tools/start.sh --tier spark passes explicit --drafter dflash2-nvfp4
                          for the pack's bundled drafter (no external drafter). An existing legacy
                          4c3f4dbf3b pack still works with --dflash2.
  Existing pack        -> Identified by exact size (instant; --verify-pack adds a cached SHA-256).
                          An existing Pack B-Q6K (46,176,596,756 B) is reused silently. Older packs
                          (85d2c8607e, legacy 4c3f4dbf3b, or custom) continue working with these
                          updated engines if kept, though upgrading to the newer, more accurate
                          Pack B-Q6K (pooled KLD 0.0686 vs 0.0879) is advised: interactive runs
                          prompt whether to download Pack B-Q6K or keep the existing pack; non-
                          interactive runs keep the existing pack untouched unless --upgrade-pack
                          is passed.

Tier-to-branch mapping (ENGINE_PIN.json):
  sm_121 (DGX Spark GB10)               -> qwen4-nvfp4-gb10 (98c56e3f8)
  sm_120 >= 80 GB (RTX PRO 6000)        -> qwen4-nvfp4-pro6000 (7b4773dbe)
  sm_120 32 GB RTX 5090, tier 32gb-5090 -> qwen4-nvfp4-rtx5090 (eee32b19b)
  sm_120 24-48 GB other (PRO 4000/4500/5000, or tier 32gb-pro4500) -> qwen4-nvfp4 (7b1c97c15)
  sm_120 16 GB (5060 Ti/5070 Ti/5080)   -> dfly2-qsa (6be170295)
  The RTX 5090 pin is chosen by the GPU name (nvidia-smi; "RTX 5090", not "Laptop"). If
  --tier 32gb-5090 is passed on another card, the 7b1c97c15 pin is used. Dry runs read the
  name from env QWEN4_GPU_NAME only; without it --tier 32gb-5090 assumes an RTX 5090.

Options:
  --pin PATH           Path to ENGINE_PIN.json (default: ./ENGINE_PIN.json)
  --dir PATH           Destination checkout for Basalt (default: ./basalt)
  --weights-dir PATH   Directory for .basalt pack & downloads (default: ./weights)
  --arch ARCH          auto | 120 (RTX 50/PRO) | 121 (DGX Spark) (default: auto)
  --tier TIER          auto | 16gb | 32gb-5090 | 32gb-pro4500 | 96gb | spark (default: auto)
  --cuda-root PATH     CUDA toolkit root if nvcc is not on PATH
  --jobs N             Parallel build jobs (default: nproc)
  --download-weights   Download missing HuggingFace weights into --weights-dir (only if not found locally);
                       fetches the default prebuilt Pack B-Q6K .basalt pack (SHA-256 verified)
  --from-safetensors   With --download-weights: download Enntity/Qwen4-35B-A3B-NVFP4 safetensors + convert.py
                       instead of the prebuilt pack (fallback path)
  --skip-weights       Skip local-weight discovery and conversion/download checks
  --verify-pack        Also SHA-256-verify an existing pack (cached in <weights-dir>/.pack-sha256-cache)
  --upgrade-pack       If an older local .basalt pack is found, back it up (if at the default path)
                       and download the newer, more accurate Pack B-Q6K (SHA-256 verified)
  --lora SPEC          Optional load-time PEFT LoRA adapter (default: off; opt-in experimental; repeatable):
                         omp (wolfiesch/Qwen4-35B-A3B-omp-v3-lora),
                         hermes (harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview),
                         <owner/repo>[:scale], or <dir>[:scale].
                         With --download-weights, pre-stages missing HF adapters into
                         <weights-dir>/loras/ and appends --lora to the launch command.
  --looped             Enable opt-in experimental Looped Qwen4 preset 'alesha-v3'
                       (sliderforthewin/Looped-Qwen4-35B-A3B, MIT, T=2, omega=0.0; default: off).
                       With --download-weights, pre-stages checkpoint + .json sidecar into
                       <weights-dir>/loops/ and appends --looped to the launch command.
  --no-looped          Disable looped adapter (overrides earlier --looped / --loop-adapter)
  --loop-adapter SPEC  Looped Qwen4 checkpoint (alesha-v3, <owner/repo>[:file.safetensors],
                       local .safetensors/dir, or off)
  --loop-passes N      Recurrent core passes: 1 | 2 | 3 (default: 2 when --looped is set)
  --loop-cd-omega F    LoopCD-Hidden extrapolation weight (default: 0.0 = OFF; keep 0.0 unless
                       testing a trained checkpoint, as untrained non-zero omega regresses Proofs25)
  --loop-cd-ref MODE   LoopCD-Hidden reference state: prev | first
  --loopcd-mode MODE   Patch 0001 DFlash2-safe reasoning loop wrap guard: off | wrap (default: off)
  --unsafe-dev REF     Bypass pin lock and checkout an unpinned branch/ref (NOT FOR RELEASE)
  --dry-run            Print exact commands without cloning, building, or calling nvidia-smi (with --arch 120|121)
  -h, --help           Show this help text
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pin)
      PIN_FILE="$2"
      shift 2
      ;;
    --dir)
      TARGET_DIR="$2"
      shift 2
      ;;
    --weights-dir)
      WEIGHTS_DIR="$2"
      shift 2
      ;;
    --arch)
      ARCH="$2"
      shift 2
      ;;
    --tier)
      TIER="$2"
      shift 2
      ;;
    --cuda-root)
      CUDA_ROOT="$2"
      shift 2
      ;;
    --jobs)
      JOBS="$2"
      shift 2
      ;;
    --download-weights)
      DOWNLOAD_WEIGHTS=1
      shift
      ;;
    --from-safetensors)
      FROM_SAFETENSORS=1
      shift
      ;;
    --skip-weights)
      SKIP_WEIGHTS=1
      shift
      ;;
    --unsafe-dev)
      UNSAFE_DEV_REF="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --verify-pack)
      VERIFY_PACK=1
      shift
      ;;
    --upgrade-pack)
      UPGRADE_PACK=1
      shift
      ;;
    --lora)
      if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
        echo "Error: --lora requires a value (hermes, omp, <owner/repo>[:scale], or <dir>[:scale])." >&2
        exit 2
      fi
      LORA_SPECS+=("$2")
      shift 2
      ;;
    --lora=*)
      LORA_VAL="${1#--lora=}"
      if [[ -z "$LORA_VAL" ]]; then
        echo "Error: --lora requires a non-empty value." >&2
        exit 2
      fi
      LORA_SPECS+=("$LORA_VAL")
      shift
      ;;
    --looped)
      LOOPED=1
      if [[ -z "$LOOP_ADAPTER_SPEC" || "$LOOP_ADAPTER_SPEC" == "off" || "$LOOP_ADAPTER_SPEC" == "none" ]]; then
        LOOP_ADAPTER_SPEC="alesha-v3"
      fi
      shift
      ;;
    --no-looped)
      LOOPED=0
      LOOP_ADAPTER_SPEC="off"
      shift
      ;;
    --loop-adapter)
      if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
        echo "Error: --loop-adapter requires a value (alesha-v3, <owner/repo>[:file.safetensors], <path>, or off)." >&2
        exit 2
      fi
      LOOP_ADAPTER_SPEC="$2"
      shift 2
      ;;
    --loop-adapter=*)
      LOOP_VAL="${1#--loop-adapter=}"
      if [[ -z "$LOOP_VAL" ]]; then
        echo "Error: --loop-adapter requires a non-empty value." >&2
        exit 2
      fi
      LOOP_ADAPTER_SPEC="$LOOP_VAL"
      shift
      ;;
    --loop-passes)
      if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
        echo "Error: --loop-passes requires a value (1, 2, or 3)." >&2
        exit 2
      fi
      LOOP_PASSES="$2"
      shift 2
      ;;
    --loop-passes=*)
      LOOP_VAL="${1#--loop-passes=}"
      if [[ -z "$LOOP_VAL" ]]; then
        echo "Error: --loop-passes requires a non-empty value (1, 2, or 3)." >&2
        exit 2
      fi
      LOOP_PASSES="$LOOP_VAL"
      shift
      ;;
    --loop-cd-omega)
      if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
        echo "Error: --loop-cd-omega requires a numeric value (default: 0.0)." >&2
        exit 2
      fi
      LOOP_CD_OMEGA="$2"
      shift 2
      ;;
    --loop-cd-omega=*)
      LOOP_VAL="${1#--loop-cd-omega=}"
      if [[ -z "$LOOP_VAL" ]]; then
        echo "Error: --loop-cd-omega requires a non-empty numeric value." >&2
        exit 2
      fi
      LOOP_CD_OMEGA="$LOOP_VAL"
      shift
      ;;
    --loop-cd-ref)
      if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
        echo "Error: --loop-cd-ref requires a value (prev or first)." >&2
        exit 2
      fi
      LOOP_CD_REF="$2"
      shift 2
      ;;
    --loop-cd-ref=*)
      LOOP_VAL="${1#--loop-cd-ref=}"
      if [[ -z "$LOOP_VAL" ]]; then
        echo "Error: --loop-cd-ref requires a non-empty value (prev or first)." >&2
        exit 2
      fi
      LOOP_CD_REF="$LOOP_VAL"
      shift
      ;;
    --loopcd-mode)
      if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
        echo "Error: --loopcd-mode requires a value (off or wrap)." >&2
        exit 2
      fi
      LOOPCD_MODE="$2"
      shift 2
      ;;
    --loopcd-mode=*)
      LOOP_VAL="${1#--loopcd-mode=}"
      if [[ -z "$LOOP_VAL" ]]; then
        echo "Error: --loopcd-mode requires a non-empty value (off or wrap)." >&2
        exit 2
      fi
      LOOPCD_MODE="$LOOP_VAL"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ ! -f "$PIN_FILE" ]]; then
  echo "Error: ENGINE_PIN.json not found at $PIN_FILE" >&2
  exit 1
fi

detect_cuda_arch() {
  local detected=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    local cap
    cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .')"
    if [[ "$cap" == "120" || "$cap" == "121" ]]; then
      detected="$cap"
    fi
  fi
  if [[ -z "$detected" ]]; then
    local uname_arch
    uname_arch="$(uname -m)"
    if [[ "$uname_arch" == "aarch64" || "$uname_arch" == "arm64" ]]; then
      detected="121"
    else
      detected="120"
    fi
  fi
  echo "$detected"
}

detect_gpu_vram_mib() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    local mib
    mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -dc '0-9')"
    if [[ -n "$mib" ]]; then
      echo "$mib"
      return 0
    fi
  fi
  echo ""
}

# GPU name for the RTX 5090 engine split. QWEN4_GPU_NAME overrides (also used by dry runs,
# which never call nvidia-smi); empty if unknown.
detect_gpu_name() {
  if [[ -n "${QWEN4_GPU_NAME:-}" ]]; then
    echo "$QWEN4_GPU_NAME"
    return 0
  fi
  if [[ "$DRY_RUN" -eq 0 ]] && command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1
    return 0
  fi
  echo ""
}

# Desktop RTX 5090 (170 SMs) only; the RTX 5090 Laptop GPU is a narrower chip.
is_rtx5090_name() {
  local n="$1"
  [[ "$n" == *"RTX 5090"* && "$n" != *"Laptop"* ]]
}

case "$ARCH" in
  auto)
    RESOLVED_ARCH="$(detect_cuda_arch)"
    ;;
  120|sm_120)
    RESOLVED_ARCH="120"
    ;;
  121|sm_121)
    RESOLVED_ARCH="121"
    ;;
  *)
    echo "Error: invalid --arch '$ARCH' (expected auto, 120, or 121)" >&2
    exit 1
    ;;
esac

resolve_tier_and_branch() {
  local tier_in="$1"
  local arch_in="$2"
  local dry_in="$3"

  case "$tier_in" in
    spark)
      RESOLVED_TIER="spark"
      PIN_KEY="qwen4-nvfp4-gb10"
      RESOLVED_ARCH="121"
      ;;
    96gb)
      RESOLVED_TIER="96gb"
      PIN_KEY="qwen4-nvfp4-pro6000"
      RESOLVED_ARCH="120"
      ;;
    32gb-5090)
      RESOLVED_TIER="32gb-5090"
      RESOLVED_ARCH="120"
      local gpu_name
      gpu_name="$(detect_gpu_name)"
      if [[ -z "$gpu_name" ]] || is_rtx5090_name "$gpu_name"; then
        PIN_KEY="qwen4-nvfp4-rtx5090"
      else
        # eee32b19b (on RC3 63b439c9) is gated on the RTX 5090 only; other 32 GB-class cards stay on 7b1c97c15.
        PIN_KEY="qwen4-nvfp4"
        echo "[install] --tier 32gb-5090 on '$gpu_name' (not an RTX 5090): using the 7b1c97c15 pin (qwen4-nvfp4)." >&2
      fi
      ;;
    32gb-pro4500)
      RESOLVED_TIER="32gb-pro4500"
      PIN_KEY="qwen4-nvfp4"
      RESOLVED_ARCH="120"
      ;;
    16gb)
      RESOLVED_TIER="16gb"
      PIN_KEY="dfly2-qsa"
      RESOLVED_ARCH="120"
      ;;
    auto)
      if [[ "$arch_in" == "121" ]]; then
        RESOLVED_TIER="spark"
        PIN_KEY="qwen4-nvfp4-gb10"
      else
        local vram_mib=""
        if [[ "$dry_in" -eq 0 ]]; then
          vram_mib="$(detect_gpu_vram_mib)"
        fi
        if [[ -n "$vram_mib" ]]; then
          if (( vram_mib >= 80000 )); then
            RESOLVED_TIER="96gb"
            PIN_KEY="qwen4-nvfp4-pro6000"
          elif (( vram_mib >= 24000 )); then
            RESOLVED_TIER="32gb-5090"
            if is_rtx5090_name "$(detect_gpu_name)"; then
              PIN_KEY="qwen4-nvfp4-rtx5090"
            else
              PIN_KEY="qwen4-nvfp4"
            fi
          else
            RESOLVED_TIER="16gb"
            PIN_KEY="dfly2-qsa"
          fi
        else
          RESOLVED_TIER="32gb-5090"
          if is_rtx5090_name "$(detect_gpu_name)"; then
            PIN_KEY="qwen4-nvfp4-rtx5090"
          else
            PIN_KEY="qwen4-nvfp4"
          fi
        fi
      fi
      ;;
    *)
      echo "Error: invalid --tier '$tier_in' (expected auto, 16gb, 32gb-5090, 32gb-pro4500, 96gb, or spark)" >&2
      exit 1
      ;;
  esac
}

resolve_tier_and_branch "$TIER" "$RESOLVED_ARCH" "$DRY_RUN"

eval "$(python3 - "$PIN_FILE" "$PIN_KEY" "$UNSAFE_DEV_REF" <<'PY'
import json
import re
import shlex
import sys

pin_path, pin_key, unsafe_ref = sys.argv[1], sys.argv[2], sys.argv[3]
with open(pin_path, "r", encoding="utf-8") as fh:
    pin = json.load(fh)

eng = pin["engine"]
weights = pin["weights"]
pins = eng.get("pins", {})
if pin_key not in pins:
    sys.stderr.write(f"Error: pin key {pin_key!r} not found in {pin_path} (available: {sorted(pins)})\n")
    sys.exit(2)

selected = pins[pin_key]
branch = str(selected["branch"]).strip()
sha = str(selected["commit_sha"]).strip()
spec_mode = str(selected.get("speculative_mode", "dflash2")).strip()
repo_url = str(eng["repo_url"]).strip()
models = str(eng.get("cmake_models", "qwen4exp")).strip()
status = str(pin.get("release_status", "")).strip()

if not unsafe_ref:
    if status != "stamped":
        sys.stderr.write(
            f"Error: {pin_path} is unstamped (release_status={status!r}). Pass --unsafe-dev <ref> only for local testing.\n"
        )
        sys.exit(2)
    if "{{" in branch or not branch or branch.lower() in {"main", "master", "head", "dev", "latest"}:
        sys.stderr.write(
            f"Error: Refusing unpinned or floating branch {branch!r}.\n"
        )
        sys.exit(2)
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        sys.stderr.write(
            f"Error: pin {pin_key!r} commit_sha must be a 40-char lowercase hex SHA, got {sha!r}.\n"
        )
        sys.exit(2)

print(f"PIN_REPO_URL={shlex.quote(repo_url)}")
print(f"PIN_BRANCH={shlex.quote(unsafe_ref if unsafe_ref else branch)}")
print(f"PIN_COMMIT={shlex.quote('' if unsafe_ref else sha)}")
print(f"PIN_MODELS={shlex.quote(models)}")
print(f"PIN_SPEC_MODE={shlex.quote(spec_mode)}")
print(f"HF_REPO={shlex.quote(str(weights['hf_repo']))}")
print(f"BASE_HF_REPO={shlex.quote(str(weights.get('base_hf_repo', 'Qwen/Qwen4-35B-A3B')))}")
print(f"PACK_NAME={shlex.quote(str(weights['pack_filename']))}")
print(f"DFLASH2_HF_REPO={shlex.quote(str(weights['dflash2_hf_repo']))}")
dfly2 = weights.get("dfly2_qsa_drafter") or {}
print(f"DFLY2_HF_REPO={shlex.quote(str(dfly2.get('hf_repo', 'aktor-lab/DFly2-QSA-Qwen4-35B-A3B')))}")
print(f"DFLY2_REVISION={shlex.quote(str(dfly2.get('revision', '2e61637d692b')))}")
print(f"DFLY2_FILENAME={shlex.quote(str(dfly2.get('filename', 'drafter_best.safetensors')))}")
print(f"DFLY2_DIRNAME={shlex.quote(str(dfly2.get('dirname', 'DFly2-QSA-Qwen4-35B-A3B')))}")
print(f"DFLY2_SHA256={shlex.quote(str(dfly2.get('sha256', '')))}")
prebuilt = weights.get("prebuilt_pack") or {}
print(f"PREBUILT_HF_REPO={shlex.quote(str(prebuilt.get('hf_repo', '')))}")
print(f"PREBUILT_REVISION={shlex.quote(str(prebuilt.get('revision', '')))}")
print(f"PREBUILT_FILENAME={shlex.quote(str(prebuilt.get('filename', weights['pack_filename'])))}")
print(f"PREBUILT_SHA256={shlex.quote(str(prebuilt.get('sha256', '')))}")
print(f"PREBUILT_SIZE={shlex.quote(str(prebuilt.get('size_bytes', '')))}")
default = weights.get("default_pack") or {}
default_dl = default.get("download") or {}
print(f"DEFAULT_HF_REPO={shlex.quote(str(default_dl.get('hf_repo') or default.get('hf_repo', '')))}")
print(f"DEFAULT_REVISION={shlex.quote(str(default_dl.get('revision') or default.get('revision', '')))}")
print(f"DEFAULT_FILENAME={shlex.quote(str(default.get('filename', weights['pack_filename'])))}")
print(f"DEFAULT_SHA256={shlex.quote(str(default.get('sha256', '')))}")
print(f"DEFAULT_SIZE={shlex.quote(str(default.get('size_bytes', '')))}")
legacy = weights.get("legacy_pack") or {}
print(f"LEGACY_HF_REPO={shlex.quote(str(legacy.get('hf_repo', '')))}")
print(f"LEGACY_REVISION={shlex.quote(str(legacy.get('revision', '')))}")
print(f"LEGACY_FILENAME={shlex.quote(str(legacy.get('filename', weights['pack_filename'])))}")
print(f"LEGACY_SHA256={shlex.quote(str(legacy.get('sha256', '')))}")
print(f"LEGACY_SIZE={shlex.quote(str(legacy.get('size_bytes', '')))}")
print(f"PIN_AUTO_DF2={'1' if selected.get('auto_dflash2_default') else '0'}")
print(f"PIN_BUNDLED_OK={'1' if selected.get('bundled_dflash2_pack_ok') else '0'}")
PY
)"

if [[ -z "$CUDA_ROOT" ]] && ! command -v nvcc >/dev/null 2>&1; then
  for cand in /usr/local/cuda-13.3 /usr/local/cuda-13.1 /usr/local/cuda-13.0 /usr/local/cuda "$HOME/.local/cuda-13.4"; do
    if [[ -x "$cand/bin/nvcc" ]]; then
      CUDA_ROOT="$cand"
      break
    fi
  done
fi

CMAKE_EXTRA=()
if command -v ninja >/dev/null 2>&1; then
  CMAKE_EXTRA+=(-G Ninja)
fi
if [[ -n "$CUDA_ROOT" ]]; then
  CMAKE_EXTRA+=(-DCUDAToolkit_ROOT="$CUDA_ROOT")
  if [[ -x "$CUDA_ROOT/bin/nvcc" ]]; then
    CMAKE_EXTRA+=(-DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc")
  fi
fi

# CUDA 13.x nvcc rejects GCC 16+; select gcc-15/g++-15 automatically when installed.
if command -v g++ >/dev/null 2>&1; then
  GCC_MAJOR="$(g++ -dumpversion | cut -d. -f1)"
  if [[ "$GCC_MAJOR" -ge 16 ]] && command -v gcc-15 >/dev/null 2>&1 && command -v g++-15 >/dev/null 2>&1; then
    CMAKE_EXTRA+=(
      -DCMAKE_C_COMPILER="$(command -v gcc-15)"
      -DCMAKE_CXX_COMPILER="$(command -v g++-15)"
      -DCMAKE_CUDA_HOST_COMPILER="$(command -v g++-15)"
    )
  fi
fi

# Python environment for the engine. basalt/tools/tokenizer.py (spawned by `basalt serve`) needs the
# packages in basalt/requirements.txt, and the engine prefers <install root>/.venv/bin/python when it
# exists, so a venv there is all the server needs. huggingface_hub goes in the same venv so a fresh
# machine without `hf` can still download. Safe to re-run: an existing venv is reused and the pip step
# is skipped when requirements.txt and the package list below have not changed.
VENV_DIR="$TARGET_DIR/.venv"
VENV_EXTRA_PKGS=(huggingface_hub)

ensure_venv() {
  local req="$TARGET_DIR/requirements.txt" py="$VENV_DIR/bin/python" stamp="$VENV_DIR/.install-stamp" want
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] python3 -m venv $VENV_DIR  # reused if it already exists"
    echo "[dry-run] $VENV_DIR/bin/python -m pip install -r $req ${VENV_EXTRA_PKGS[*]}"
    return 0
  fi
  if [[ ! -x "$py" ]]; then
    if ! command -v python3 >/dev/null 2>&1; then
      echo "Error: python3 is missing: sudo apt install python3 python3-venv" >&2
      exit 1
    fi
    echo "[install] Creating Python venv $VENV_DIR ..."
    if ! python3 -m venv "$VENV_DIR" >/dev/null 2>&1 || [[ ! -x "$py" ]]; then
      rm -rf "$VENV_DIR"
      echo "Error: python3-venv is missing: sudo apt install python3-venv  (then re-run this script)" >&2
      exit 1
    fi
  else
    echo "[install] Reusing Python venv $VENV_DIR"
  fi
  if [[ ! -f "$req" ]]; then
    echo "[install] Warning: $req not found at this engine pin; installing only ${VENV_EXTRA_PKGS[*]}." >&2
    want="norequirements ${VENV_EXTRA_PKGS[*]}"
  else
    want="$(cat "$req") ${VENV_EXTRA_PKGS[*]}"
  fi
  want="$(printf '%s' "$want" | cksum)"
  if [[ -f "$stamp" && "$(cat "$stamp")" == "$want" ]] && "$py" -c 'import huggingface_hub' >/dev/null 2>&1; then
    echo "[install] Python packages already installed in $VENV_DIR"
    return 0
  fi
  echo "[install] Installing Python packages into $VENV_DIR ..."
  local -a pip_args=(install --disable-pip-version-check)
  [[ -f "$req" ]] && pip_args+=(-r "$req")
  if ! "$py" -m pip "${pip_args[@]}" "${VENV_EXTRA_PKGS[@]}"; then
    echo "Error: pip install failed in $VENV_DIR (see output above). Fix the network/proxy and re-run." >&2
    exit 1
  fi
  printf '%s\n' "$want" > "$stamp"
}

# Interpreter for engine tools that need requirements.txt (convert.py): the venv's python when it exists.
basalt_python() {
  if [[ -x "$VENV_DIR/bin/python" ]]; then echo "$VENV_DIR/bin/python"; else echo python3; fi
}

require_hf_cli() {
  HF_CLI="$(command -v hf || command -v huggingface-cli || true)"
  if [[ -z "$HF_CLI" ]]; then
    local c
    for c in "$VENV_DIR/bin/hf" "$VENV_DIR/bin/huggingface-cli"; do
      if [[ -x "$c" ]]; then HF_CLI="$c"; break; fi
    done
  fi
  if [[ -z "$HF_CLI" ]]; then
    echo "Error: no 'hf' on PATH or in $VENV_DIR. Run: $VENV_DIR/bin/pip install huggingface_hub." >&2
    exit 1
  fi
}

# Stop before a download if the target filesystem has less free space than need_bytes + 5 GiB.
# hf only warns about low disk and then fills it. Args: dir need_bytes [bytes_already_on_disk] [label]
check_free_space() {
  local dir="$1" need="$2" have="${3:-0}" label="${4:-pack}" probe free_kib free margin=$((5 * 1024 * 1024 * 1024))
  if [[ ! "$need" =~ ^[0-9]+$ || "$need" -eq 0 ]]; then
    echo "[install] Warning: $label size unknown; skipping the free-disk check." >&2
    return 0
  fi
  probe="$dir"
  while [[ ! -d "$probe" && "$probe" != "/" ]]; do probe="$(dirname -- "$probe")"; done
  free_kib="$(df -Pk "$probe" 2>/dev/null | awk 'NR==2 {print $4}')"
  if [[ ! "$free_kib" =~ ^[0-9]+$ ]]; then
    echo "[install] Warning: cannot read free disk space for $dir; skipping the check." >&2
    return 0
  fi
  free=$((free_kib * 1024))
  need=$((need - have))
  (( need < 0 )) && need=0
  if (( free < need + margin )); then
    echo "Error: not enough free disk space for the $label download in $dir: $((free / 1048576)) MiB free, need about $(((need + margin) / 1048576)) MiB ($((need / 1048576)) MiB + 5 GiB margin)." >&2
    echo "       Free up space or pass --weights-dir <dir on a bigger disk>." >&2
    if [[ "$DRY_RUN" -eq 1 ]]; then echo "[dry-run] (a real run would stop here)" >&2; return 0; fi
    exit 1
  fi
  echo "[install] Free disk OK in $dir: $((free / 1048576)) MiB free, need about $((need / 1048576)) MiB + 5 GiB margin."
}

verify_sha256() {
  local file="$1" expected="$2" actual
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$file" | awk '{print $1}')"
  else
    actual="$(shasum -a 256 "$file" | awk '{print $1}')"
  fi
  [[ "$actual" == "$expected" ]]
}

# Run a mutating command, or print it under --dry-run.
run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] $*"
  else
    "$@"
  fi
}

file_size_bytes() {
  stat -L -c %s -- "$1" 2>/dev/null || stat -L -f %z -- "$1" 2>/dev/null || echo ""
}

# Prints: bundled | legacy | custom. Exact size match only (instant, no 46 GB read).
classify_pack() {
  local size
  size="$(file_size_bytes "$1")"
  if [[ -n "$DEFAULT_SIZE" && "$size" == "$DEFAULT_SIZE" ]] || [[ -n "$PREBUILT_SIZE" && "$size" == "$PREBUILT_SIZE" ]]; then
    echo "bundled"
  elif [[ -n "$LEGACY_SIZE" && "$size" == "$LEGACY_SIZE" ]]; then
    echo "legacy"
  else
    echo "custom"
  fi
}

# SHA-256 with a cache keyed by realpath + size + mtime, so a re-run is instant.
cached_sha256() {
  local file="$1" cache="$WEIGHTS_DIR/.pack-sha256-cache" real size mtime key hit actual
  real="$(cd -- "$(dirname -- "$file")" && pwd)/$(basename -- "$file")"
  size="$(file_size_bytes "$file")"
  mtime="$(stat -L -c %Y -- "$file" 2>/dev/null || stat -L -f %m -- "$file" 2>/dev/null || echo 0)"
  key="$real|$size|$mtime"
  if [[ -f "$cache" ]]; then
    hit="$(awk -F'\t' -v k="$key" '$1 == k { print $2 }' "$cache" | tail -n 1)"
    if [[ -n "$hit" ]]; then
      echo "$hit"
      return 0
    fi
  fi
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$file" | awk '{print $1}')"
  else
    actual="$(shasum -a 256 "$file" | awk '{print $1}')"
  fi
  mkdir -p "$WEIGHTS_DIR" && printf '%s\t%s\n' "$key" "$actual" >>"$cache" || true
  echo "$actual"
}

verify_sha256() {
  [[ "$(cached_sha256 "$1")" == "$2" ]]
}

# Fresh-install pack for this pin: bundled-DF2 Pack B-Q6K (weights.default_pack) where
# bundled_dflash2_pack_ok (all sm_120 pins and GB10 98c56e3f8), falling back to alternative
# 85d2c8607e (weights.prebuilt_pack) or legacy 4c3f4dbf3b.
select_fresh_pack() {
  if [[ "$PIN_BUNDLED_OK" == "1" && -n "$DEFAULT_HF_REPO" && -n "$DEFAULT_SHA256" ]]; then
    FRESH_KIND="bundled"
    FRESH_HF_REPO="$DEFAULT_HF_REPO"
    FRESH_REVISION="$DEFAULT_REVISION"
    FRESH_FILENAME="$DEFAULT_FILENAME"
    FRESH_SHA256="$DEFAULT_SHA256"
    FRESH_SIZE="$DEFAULT_SIZE"
  elif [[ "$PIN_BUNDLED_OK" == "1" || -z "$LEGACY_HF_REPO" ]]; then
    FRESH_KIND="bundled"
    FRESH_HF_REPO="$PREBUILT_HF_REPO"
    FRESH_REVISION="$PREBUILT_REVISION"
    FRESH_FILENAME="$PREBUILT_FILENAME"
    FRESH_SHA256="$PREBUILT_SHA256"
    FRESH_SIZE="$PREBUILT_SIZE"
  else
    FRESH_KIND="legacy"
    FRESH_HF_REPO="$LEGACY_HF_REPO"
    FRESH_REVISION="$LEGACY_REVISION"
    FRESH_FILENAME="$LEGACY_FILENAME"
    FRESH_SHA256="$LEGACY_SHA256"
    FRESH_SIZE="$LEGACY_SIZE"
  fi
}

# Prebuilt pack download (no convert.py step). Returns non-zero if unavailable.
download_prebuilt_pack() {
  [[ -n "$FRESH_HF_REPO" && -n "$FRESH_SHA256" ]] || return 1
  [[ "$DRY_RUN" -eq 1 ]] || require_hf_cli
  local dest="$WEIGHTS_DIR/$FRESH_FILENAME"
  check_free_space "$WEIGHTS_DIR" "$FRESH_SIZE" "$(file_size_bytes "$dest" 2>/dev/null || echo 0)" "prebuilt pack"
  echo "[install] Downloading prebuilt pack $FRESH_HF_REPO@$FRESH_REVISION ($FRESH_FILENAME, $FRESH_KIND; see NOTICE for component licences)"
  run_cmd "${HF_CLI:-hf}" download "$FRESH_HF_REPO" "$FRESH_FILENAME" \
    ${FRESH_REVISION:+--revision "$FRESH_REVISION"} --local-dir "$WEIGHTS_DIR" || return 1
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] sha256($dest) == $FRESH_SHA256"
  else
    echo "[install] Verifying SHA-256 of $dest ..."
    if ! verify_sha256 "$dest" "$FRESH_SHA256"; then
      echo "Error: SHA-256 mismatch for $dest (expected $FRESH_SHA256). Delete it and retry, or use --from-safetensors." >&2
      exit 1
    fi
    echo "[install] SHA-256 OK: $FRESH_SHA256"
  fi
  RESOLVED_PACK="$dest"
  RESOLVED_PACK_KIND="$FRESH_KIND"
}

download_and_convert_safetensors() {
  [[ "$DRY_RUN" -eq 1 ]] || require_hf_cli
  check_free_space "$WEIGHTS_DIR" "$(( ${PREBUILT_SIZE:-0} * 2 ))" 0 "safetensors checkpoint + converted pack (approx.)"
  run_cmd "${HF_CLI:-hf}" download "$HF_REPO" --local-dir "$WEIGHTS_DIR/RadixArk--Qwen4-35B-A3B-NVFP4"
  run_cmd "$(basalt_python)" "$TARGET_DIR/tools/convert/convert.py" \
    --checkpoint "$WEIGHTS_DIR/RadixArk--Qwen4-35B-A3B-NVFP4" \
    --out "$RESOLVED_PACK" \
    --workers "$JOBS" --force
  RESOLVED_PACK_KIND="custom"
}

download_missing_pack() {
  if [[ "$FROM_SAFETENSORS" -eq 0 ]]; then
    if download_prebuilt_pack; then
      return 0
    fi
    echo "[install] Prebuilt pack unavailable; falling back to $HF_REPO + convert.py."
  fi
  download_and_convert_safetensors
}

# Upgrade an older local .basalt pack to the default Pack B-Q6K without clobbering it.
upgrade_to_default_pack() {
  local dest="$WEIGHTS_DIR/$FRESH_FILENAME"
  local backup=""
  if [[ -e "$dest" ]]; then
    check_free_space "$WEIGHTS_DIR" "$FRESH_SIZE" 0 "Pack B-Q6K upgrade"
    backup="${dest}.prev"
    echo "[install] Moving existing pack at $dest to $backup before downloading Pack B-Q6K ..."
    run_cmd mv -f "$dest" "$backup"
  fi
  if ! download_prebuilt_pack; then
    if [[ -n "$backup" ]]; then
      echo "Error: Pack B-Q6K download failed. Your previous pack is preserved at $backup." >&2
    fi
    exit 1
  fi
  if [[ -n "$backup" ]]; then
    echo "[install] Pack B-Q6K installed at $dest (previous pack preserved at $backup)."
  fi
}

discover_local_assets() {
  python3 - "$WEIGHTS_DIR" "$PACK_NAME" <<'PY'
import os
import pathlib
import shlex
import sys

weights_dir = pathlib.Path(sys.argv[1]).expanduser()
pack_name = sys.argv[2]

override = os.environ.get("QWEN4_DISCOVERY_ROOTS", "")
roots_raw = [weights_dir] + [pathlib.Path(p).expanduser() for p in override.split(":") if p] if override else [
    weights_dir,
    pathlib.Path(os.environ["HF_HOME"]).expanduser() / "hub" if os.environ.get("HF_HOME") else None,
    pathlib.Path.home() / ".cache" / "huggingface" / "hub",
    pathlib.Path.home() / "models",
    pathlib.Path("/data"),
    pathlib.Path("/mnt"),
    pathlib.Path.cwd(),
]

seen = set()
roots = []
for r in roots_raw:
    if r is None:
        continue
    try:
        rp = r.resolve()
    except OSError:
        continue
    if rp.exists() and rp.is_dir() and str(rp) not in seen:
        seen.add(str(rp))
        roots.append(rp)

def has_safetensors(d: pathlib.Path) -> bool:
    try:
        return any(d.glob("*.safetensors"))
    except OSError:
        return False

def find_pack() -> str:
    for root in roots:
        direct = root / pack_name
        if direct.is_file():
            return str(direct)
        for cur, dirs, files in os.walk(root):
            depth = len(pathlib.Path(cur).relative_to(root).parts)
            if pack_name in files:
                return str(pathlib.Path(cur) / pack_name)
            if depth >= 3:
                dirs[:] = []
    return ""

def find_hf_dir(patterns: list[str], require_safetensors: bool = False) -> str:
    for root in roots:
        for pat in patterns:
            for candidate in sorted(root.glob(pat)):
                if not candidate.is_dir():
                    continue
                if (candidate / "snapshots").is_dir():
                    snaps = sorted((candidate / "snapshots").iterdir(), reverse=True)
                    for s in snaps:
                        if s.is_dir() and (not require_safetensors or has_safetensors(s)):
                            if (s / "config.json").is_file() or has_safetensors(s):
                                return str(s)
                if (not require_safetensors or has_safetensors(candidate)) and (
                    (candidate / "config.json").is_file() or has_safetensors(candidate)
                ):
                    return str(candidate)
    return ""

found_pack = find_pack()
found_nvfp4 = find_hf_dir(
    [
        "models--Enntity--Qwen4-35B-A3B-NVFP4",
        "Enntity--Qwen4-35B-A3B-NVFP4",
        "Enntity/Qwen4-35B-A3B-NVFP4",
        "*/Enntity--Qwen4-35B-A3B-NVFP4",
        "models--RadixArk--Qwen4-35B-A3B-NVFP4",
        "RadixArk--Qwen4-35B-A3B-NVFP4",
        "RadixArk/Qwen4-35B-A3B-NVFP4",
        "Qwen4-35B-A3B-NVFP4",
        "*/RadixArk--Qwen4-35B-A3B-NVFP4",
        "*/Qwen4-35B-A3B-NVFP4",
    ],
    require_safetensors=True,
)
found_base = find_hf_dir(
    [
        "models--Qwen--Qwen4-35B-A3B",
        "Qwen--Qwen4-35B-A3B",
        "Qwen/Qwen4-35B-A3B",
        "Qwen4-35B-A3B",
        "*/Qwen--Qwen4-35B-A3B",
        "*/Qwen4-35B-A3B",
    ],
    require_safetensors=True,
)
found_dflash2 = find_hf_dir(
    [
        "models--RadixArk--Qwen4-35B-A3B-Dflash2",
        "RadixArk--Qwen4-35B-A3B-Dflash2",
        "RadixArk/Qwen4-35B-A3B-Dflash2",
        "Qwen4-35B-A3B-Dflash2",
        "*/RadixArk--Qwen4-35B-A3B-Dflash2",
        "*/Qwen4-35B-A3B-Dflash2",
    ],
    require_safetensors=False,
)

def find_dfly2_file() -> str:
    patterns = [
        "models--aktor-lab--DFly2-QSA-Qwen4-35B-A3B",
        "aktor-lab--DFly2-QSA-Qwen4-35B-A3B",
        "DFly2-QSA-Qwen4-35B-A3B",
        "dfly2-qsa-bf16",
        "*/aktor-lab--DFly2-QSA-Qwen4-35B-A3B",
        "*/DFly2-QSA-Qwen4-35B-A3B",
        "*/dfly2-qsa-bf16",
    ]
    for root in roots:
        for pat in patterns:
            for candidate in sorted(root.glob(pat)):
                if not candidate.is_dir():
                    continue
                if (candidate / "snapshots").is_dir():
                    snaps = sorted((candidate / "snapshots").iterdir(), reverse=True)
                    for s in snaps:
                        if not s.is_dir():
                            continue
                        for fname in ("drafter_best.safetensors", "model.safetensors"):
                            f = s / fname
                            if f.is_file():
                                return str(f)
                for fname in ("drafter_best.safetensors", "model.safetensors"):
                    f = candidate / fname
                    if f.is_file():
                        return str(f)
    return ""

found_dfly2 = find_dfly2_file()

print(f"DISCOVERED_PACK={shlex.quote(found_pack)}")
print(f"DISCOVERED_NVFP4={shlex.quote(found_nvfp4)}")
print(f"DISCOVERED_BASE={shlex.quote(found_base)}")
print(f"DISCOVERED_DFLASH2={shlex.quote(found_dflash2)}")
print(f"DISCOVERED_DFLY2={shlex.quote(found_dfly2)}")
PY
}

cat <<EOF
[install] Repo:        $PIN_REPO_URL
[install] Tier / Pin:  $RESOLVED_TIER -> $PIN_BRANCH ${PIN_COMMIT:+($PIN_COMMIT)}
[install] Target dir:  $TARGET_DIR
[install] CUDA CC:     sm_$RESOLVED_ARCH (-DCMAKE_CUDA_ARCHITECTURES=$RESOLVED_ARCH -DBASALT_CUDA_CC=$RESOLVED_ARCH)
[install] Models:      $PIN_MODELS
[install] Weights dir: $WEIGHTS_DIR
EOF

if [[ -n "$UNSAFE_DEV_REF" ]]; then
  echo "[install] WARNING: --unsafe-dev active ($UNSAFE_DEV_REF); immutable SHA verification skipped."
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] git clone --branch $PIN_BRANCH --depth 1 $PIN_REPO_URL $TARGET_DIR"
  if [[ -n "$PIN_COMMIT" ]]; then
    echo "[dry-run] git -C $TARGET_DIR rev-parse HEAD  # must equal $PIN_COMMIT"
  fi
  echo "[dry-run] cmake -S $TARGET_DIR -B $TARGET_DIR/build ${CMAKE_EXTRA[*]} -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=$RESOLVED_ARCH -DBASALT_CUDA_CC=$RESOLVED_ARCH -DBASALT_MODELS=$PIN_MODELS"
  echo "[dry-run] cmake --build $TARGET_DIR/build --target basalt basalt-probe basalt-plan -j $JOBS"
  if [[ "$SKIP_WEIGHTS" -eq 0 ]]; then
    echo "[dry-run] Local-weight discovery roots (checked BEFORE any download; read-only):"
    if [[ -n "${QWEN4_DISCOVERY_ROOTS:-}" ]]; then
      echo "[dry-run]   $WEIGHTS_DIR, $QWEN4_DISCOVERY_ROOTS (QWEN4_DISCOVERY_ROOTS)"
    else
      echo "[dry-run]   $WEIGHTS_DIR, \${HF_HOME}/hub, ~/.cache/huggingface/hub, ~/models, /data, /mnt, ."
    fi
    echo "[dry-run]   Looks for: $PACK_NAME | $HF_REPO | $BASE_HF_REPO | $DFLASH2_HF_REPO | $DFLY2_HF_REPO"
  fi
else
  if [[ -d "$TARGET_DIR/.git" ]]; then
    echo "[install] Fetching pinned branch $PIN_BRANCH in $TARGET_DIR..."
    git -C "$TARGET_DIR" fetch --depth 1 origin "$PIN_BRANCH"
    if [[ -n "$PIN_COMMIT" ]]; then
      git -C "$TARGET_DIR" checkout -f "$PIN_COMMIT"
    else
      git -C "$TARGET_DIR" checkout -f FETCH_HEAD
    fi
  else
    if [[ -e "$TARGET_DIR" ]]; then
      echo "Error: $TARGET_DIR exists and is not a git repo." >&2
      exit 1
    fi
    git clone --branch "$PIN_BRANCH" --depth 1 "$PIN_REPO_URL" "$TARGET_DIR"
  fi

  if [[ -n "$PIN_COMMIT" ]]; then
    ACTUAL_COMMIT="$(git -C "$TARGET_DIR" rev-parse HEAD)"
    if [[ "$ACTUAL_COMMIT" != "$PIN_COMMIT" ]]; then
      echo "Error: pinned commit mismatch! Expected $PIN_COMMIT, got $ACTUAL_COMMIT" >&2
      exit 1
    fi
    echo "[install] Verified commit SHA: $ACTUAL_COMMIT"
  fi

  cmake -S "$TARGET_DIR" -B "$TARGET_DIR/build" \
    "${CMAKE_EXTRA[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="$RESOLVED_ARCH" \
    -DBASALT_CUDA_CC="$RESOLVED_ARCH" \
    -DBASALT_MODELS="$PIN_MODELS"

  cmake --build "$TARGET_DIR/build" --target basalt basalt-probe basalt-plan -j "$JOBS"
  mkdir -p "$WEIGHTS_DIR"
fi

ensure_venv

select_fresh_pack
RESOLVED_PACK="$WEIGHTS_DIR/$FRESH_FILENAME"
RESOLVED_PACK_KIND=""
RESOLVED_DFLASH2=""
RESOLVED_DFLY2=""
PACK_PRESENT=0

if [[ "$SKIP_WEIGHTS" -eq 0 ]]; then
  eval "$(discover_local_assets)"

  if [[ -n "$DISCOVERED_PACK" ]]; then
    DISCOVERED_SIZE="$(file_size_bytes "$DISCOVERED_PACK")"
    if [[ -n "$DEFAULT_SIZE" && "$DISCOVERED_SIZE" == "$DEFAULT_SIZE" ]]; then
      RESOLVED_PACK="$DISCOVERED_PACK"
      RESOLVED_PACK_KIND="$(classify_pack "$RESOLVED_PACK")"
      PACK_PRESENT=1
      echo "[install] Reusing existing local Pack B-Q6K .basalt pack: $RESOLVED_PACK"
    else
      echo "[install] Notice: Existing local pack found ($DISCOVERED_PACK), which is older than the new default Pack B-Q6K."
      echo "[install] These updated recipes default to a newer, more accurate NVFP4 pack: Pack B-Q6K"
      echo "[install] ($DEFAULT_HF_REPO, pooled KLD 0.0686 vs 0.0879 baseline)."
      echo "[install] Your existing pack continues working with these updated engine commits if you prefer to keep it,"
      echo "[install] though upgrading to Pack B-Q6K is advised for higher accuracy."
      DO_UPGRADE=0
      if [[ "$UPGRADE_PACK" -eq 1 ]]; then
        DO_UPGRADE=1
      elif [[ -t 0 ]] && [[ "$DRY_RUN" -eq 0 ]]; then
        REPLY=""
        read -r -p "Download the newer, more accurate Pack B-Q6K (46.2 GB) now, or keep your existing pack? [y/N]: " REPLY || true
        if [[ "$REPLY" =~ ^[Yy]$ ]]; then
          DO_UPGRADE=1
        fi
      fi
      if [[ "$DO_UPGRADE" -eq 1 ]]; then
        upgrade_to_default_pack
        PACK_PRESENT=1
      else
        RESOLVED_PACK="$DISCOVERED_PACK"
        RESOLVED_PACK_KIND="$(classify_pack "$RESOLVED_PACK")"
        PACK_PRESENT=1
        echo "[install] Reusing existing local .basalt pack: $RESOLVED_PACK"
        echo "[install] To upgrade to the newer, more accurate Pack B-Q6K later, run:"
        echo "  ./scripts/install.sh --upgrade-pack"
        echo "  # or download manually:"
        echo "  hf download $DEFAULT_HF_REPO $DEFAULT_FILENAME --revision $DEFAULT_REVISION --local-dir $WEIGHTS_DIR"
        echo "  echo \"$DEFAULT_SHA256  $WEIGHTS_DIR/$DEFAULT_FILENAME\" | sha256sum -c -"
      fi
    fi
  elif [[ -n "$DISCOVERED_NVFP4" ]]; then
    echo "[install] Reusing existing local NVFP4 checkpoint (skipping download): $DISCOVERED_NVFP4"
    RESOLVED_PACK="$WEIGHTS_DIR/$PACK_NAME"
    run_cmd "$(basalt_python)" "$TARGET_DIR/tools/convert/convert.py" \
      --checkpoint "$DISCOVERED_NVFP4" \
      --out "$RESOLVED_PACK" \
      --workers "$JOBS" --force
    RESOLVED_PACK_KIND="custom"
    PACK_PRESENT=1
  elif [[ "$DOWNLOAD_WEIGHTS" -eq 1 ]]; then
    if [[ -n "$DISCOVERED_BASE" ]]; then
      echo "[install] Found local base checkpoint $DISCOVERED_BASE (BF16; not directly convertible to the NVFP4 pack)."
    fi
    download_missing_pack
    PACK_PRESENT=1
  else
    if [[ -n "$DISCOVERED_BASE" ]]; then
      echo "[install] Found local base checkpoint $DISCOVERED_BASE (BF16; not directly convertible to the NVFP4 pack)."
    fi
    echo "[install] No local $PACK_NAME or $HF_REPO checkpoint found."
    echo "[install] Re-run with --download-weights, or download the prebuilt pack manually (recommended, no conversion):"
    echo "  hf download $FRESH_HF_REPO $FRESH_FILENAME --revision $FRESH_REVISION --local-dir $WEIGHTS_DIR"
    echo "  echo \"$FRESH_SHA256  $WEIGHTS_DIR/$FRESH_FILENAME\" | sha256sum -c -"
    echo "[install] Fallback (download safetensors & convert):"
    echo "  hf download $HF_REPO --local-dir $WEIGHTS_DIR/RadixArk--Qwen4-35B-A3B-NVFP4"
    echo "  $(basalt_python) $TARGET_DIR/tools/convert/convert.py --checkpoint $WEIGHTS_DIR/RadixArk--Qwen4-35B-A3B-NVFP4 --out $WEIGHTS_DIR/$PACK_NAME --workers $JOBS --force"
    RESOLVED_PACK_KIND="$FRESH_KIND"
  fi

  if [[ "$VERIFY_PACK" -eq 1 && -f "$RESOLVED_PACK" && ( "$RESOLVED_PACK_KIND" == "bundled" || "$RESOLVED_PACK_KIND" == "legacy" ) ]]; then
    if [[ "$RESOLVED_PACK_KIND" == "bundled" ]]; then
      # Two bundled-DF2 packs exist: pick the expected sha by exact size.
      if [[ -n "$DEFAULT_SIZE" && "$(file_size_bytes "$RESOLVED_PACK")" == "$DEFAULT_SIZE" ]]; then
        EXPECTED_SHA="$DEFAULT_SHA256"
      else
        EXPECTED_SHA="$PREBUILT_SHA256"
      fi
    else
      EXPECTED_SHA="$LEGACY_SHA256"
    fi
    echo "[install] --verify-pack: SHA-256 of $RESOLVED_PACK (cached after first run) ..."
    if ! verify_sha256 "$RESOLVED_PACK" "$EXPECTED_SHA"; then
      echo "Error: $RESOLVED_PACK has the $RESOLVED_PACK_KIND pack size but not its SHA-256 ($EXPECTED_SHA). The file is corrupt or truncated; delete it and re-run." >&2
      exit 1
    fi
    echo "[install] SHA-256 OK ($RESOLVED_PACK_KIND): $EXPECTED_SHA"
  fi

  # Does this pack + pin need an external drafter?
  #   bundled + auto_dflash2_default pin (7b1c97c15, 7b4773dbe, eee32b19b, 98c56e3f8) -> no: dflash2-nvfp4 is used from the pack.
  #   dflash2 pins otherwise (legacy / custom pack) -> yes: wire --dflash2 <dir>.
  #   16 GB (dfly2-qsa 6be170295, speculative_mode dfly2) -> BF16 DFly2-QSA drafter (--dfly2-qsa <path>, 0 B persistent draft KV).
  NEED_EXT_DF2=0
  NEED_DFLY2=0
  if [[ "$PIN_SPEC_MODE" == "dfly2" ]]; then
    NEED_DFLY2=1
  elif [[ "$RESOLVED_PACK_KIND" == "bundled" && "$PIN_AUTO_DF2" == "1" ]]; then
    if [[ "$PACK_PRESENT" -eq 1 ]]; then
      echo "[install] Bundled-DF2 pack detected: no external DFlash2 needed; $PIN_COMMIT uses the pack's dflash2-nvfp4 drafter (omit --dflash2)."
    fi
  elif [[ "$PIN_SPEC_MODE" == "dflash2" ]]; then
    NEED_EXT_DF2=1
  fi
  case "$RESOLVED_PACK_KIND" in
    legacy)
      if [[ "$NEED_DFLY2" -eq 1 ]]; then
        echo "[install] Existing legacy $LEGACY_REVISION pack: reusing it with DFly2-QSA drafter, zero 46 GB re-download."
      elif [[ -n "${DISCOVERED_PACK:-}" ]]; then
        echo "[install] Existing legacy $LEGACY_REVISION pack: reusing it + external RadixArk DFlash2 (bit-exact with $PREBUILT_REVISION), zero 46 GB re-download."
      else
        echo "[install] Pin $PIN_BRANCH uses the legacy $LEGACY_REVISION pack + external RadixArk DFlash2."
      fi
      ;;
    bundled)
      if [[ "$PIN_AUTO_DF2" != "1" ]]; then
        if [[ "$NEED_DFLY2" -eq 1 ]]; then
          echo "[install] 16 GB pin $PIN_BRANCH ($PIN_COMMIT) defaults to DFly2-QSA (64K context, 0 B persistent drafter KV)."
        elif [[ "$NEED_EXT_DF2" -eq 1 ]]; then
          echo "[install] Bundled-DF2 pack on $PIN_BRANCH: $PIN_COMMIT's recipe uses the external drafter, so wiring --dflash2 <dir>."
        else
          echo "[install] Bundled-DF2 pack on $PIN_BRANCH: $PIN_COMMIT has no dflash2 auto-default. The default MTP recipe needs no drafter; for 8K DFlash2 (tools/start.sh --mode dflash2) pass --dflash2 <RadixArk--Qwen4-35B-A3B-Dflash2 dir>."
        fi
      fi
      ;;
    custom)
      if [[ "$PACK_PRESENT" -eq 1 ]]; then
        echo "[install] Pack is neither $PREBUILT_REVISION nor $LEGACY_REVISION by size (self-converted?): treating it as having no DFlash2 section."
      fi
      ;;
  esac

  if [[ "$NEED_DFLY2" -eq 1 ]]; then
    if [[ -n "$DISCOVERED_DFLY2" ]]; then
      RESOLVED_DFLY2="$DISCOVERED_DFLY2"
      echo "[install] Reusing existing local BF16 DFly2-QSA drafter: $RESOLVED_DFLY2"
    elif [[ "$DOWNLOAD_WEIGHTS" -eq 1 ]]; then
      [[ "$DRY_RUN" -eq 1 ]] || require_hf_cli
      local_dfly2_dir="$WEIGHTS_DIR/$DFLY2_DIRNAME"
      RESOLVED_DFLY2="$local_dfly2_dir/$DFLY2_FILENAME"
      echo "[install] Downloading BF16 DFly2-QSA drafter ($DFLY2_HF_REPO @ $DFLY2_REVISION)..."
      run_cmd "${HF_CLI:-hf}" download "$DFLY2_HF_REPO" "$DFLY2_FILENAME" \
        ${DFLY2_REVISION:+--revision "$DFLY2_REVISION"} --local-dir "$local_dfly2_dir"
      if [[ -n "$DFLY2_SHA256" ]]; then
        if [[ "$DRY_RUN" -eq 1 ]]; then
          echo "[dry-run] sha256($RESOLVED_DFLY2) == $DFLY2_SHA256"
        else
          echo "[install] Verifying SHA-256 of $RESOLVED_DFLY2 ..."
          if ! verify_sha256 "$RESOLVED_DFLY2" "$DFLY2_SHA256"; then
            echo "Error: SHA-256 mismatch for $RESOLVED_DFLY2 (expected $DFLY2_SHA256). Delete it and retry." >&2
            exit 1
          fi
          echo "[install] SHA-256 OK: $DFLY2_SHA256"
        fi
      fi
    else
      echo "[install] No local BF16 DFly2-QSA drafter found ($DFLY2_HF_REPO @ $DFLY2_REVISION)."
      echo "[install] Re-run with --download-weights, or download manually:"
      echo "  hf download $DFLY2_HF_REPO --revision $DFLY2_REVISION --local-dir $WEIGHTS_DIR/$DFLY2_DIRNAME"
    fi
  elif [[ "$NEED_EXT_DF2" -eq 1 ]]; then
    if [[ -n "$DISCOVERED_DFLASH2" ]]; then
      RESOLVED_DFLASH2="$DISCOVERED_DFLASH2"
      echo "[install] Reusing existing local DFlash2 drafter: $RESOLVED_DFLASH2"
    elif [[ "$DOWNLOAD_WEIGHTS" -eq 1 ]]; then
      [[ "$DRY_RUN" -eq 1 ]] || require_hf_cli
      RESOLVED_DFLASH2="$WEIGHTS_DIR/RadixArk--Qwen4-35B-A3B-Dflash2"
      echo "[install] Downloading only the ~754 MiB external DFlash2 drafter ($DFLASH2_HF_REPO), not the 46 GB pack."
      run_cmd "${HF_CLI:-hf}" download "$DFLASH2_HF_REPO" --local-dir "$RESOLVED_DFLASH2"
    else
      echo "[install] No local DFlash2 drafter found ($DFLASH2_HF_REPO)."
      echo "[install] Download with: hf download $DFLASH2_HF_REPO --local-dir $WEIGHTS_DIR/RadixArk--Qwen4-35B-A3B-Dflash2"
    fi
  elif [[ "$RESOLVED_PACK_KIND" != "bundled" && "$RESOLVED_TIER" == "16gb" ]]; then
    echo "[install] 16 GB default is DFly2-QSA (64K). For 8K --mode dflash2 on this pack, add --dflash2 <RadixArk--Qwen4-35B-A3B-Dflash2>."
  fi
fi

if [[ "${#LORA_SPECS[@]}" -gt 0 ]]; then
  LORA_RESOLVE_CMD=(
    python3 "$ROOT_DIR/tools/lora_resolve.py"
    --mode install
    --repo-root "$ROOT_DIR"
    --weights-dir "$WEIGHTS_DIR"
    --target-dir "$TARGET_DIR"
    --shell
  )
  if [[ "$DOWNLOAD_WEIGHTS" -eq 1 && "$SKIP_WEIGHTS" -eq 0 ]]; then
    LORA_RESOLVE_CMD+=(--download)
  fi
  if [[ "$DRY_RUN" -eq 1 || "$SKIP_WEIGHTS" -eq 1 ]]; then
    LORA_RESOLVE_CMD+=(--dry-run)
  fi
  LORA_RESOLVE_CMD+=(-- "${LORA_SPECS[@]}")
  LORA_RC=0
  LORA_OUT="$("${LORA_RESOLVE_CMD[@]}")" || LORA_RC=$?
  if [[ "$LORA_RC" -ne 0 ]]; then
    exit "$LORA_RC"
  fi
  eval "$LORA_OUT"
fi

if [[ "$LOOPED" -eq 1 || -n "$LOOP_ADAPTER_SPEC" || -n "$LOOP_PASSES" || -n "$LOOP_CD_OMEGA" || -n "$LOOP_CD_REF" || -n "$LOOPCD_MODE" ]]; then
  LOOP_RESOLVE_CMD=(
    python3 "$ROOT_DIR/tools/loop_resolve.py"
    --mode install
    --repo-root "$ROOT_DIR"
    --weights-dir "$WEIGHTS_DIR"
    --target-dir "$TARGET_DIR"
    --shell
  )
  if [[ "$DOWNLOAD_WEIGHTS" -eq 1 && "$SKIP_WEIGHTS" -eq 0 ]]; then
    LOOP_RESOLVE_CMD+=(--download)
  fi
  if [[ "$DRY_RUN" -eq 1 || "$SKIP_WEIGHTS" -eq 1 ]]; then
    LOOP_RESOLVE_CMD+=(--dry-run)
  fi
  if [[ "$LOOPED" -eq 1 ]]; then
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
  if [[ "$LOOP_RC" -ne 0 ]]; then
    exit "$LOOP_RC"
  fi
  eval "$LOOP_OUT"
fi

START_CMD="./tools/start.sh --tier $RESOLVED_TIER --basalt-bin $TARGET_DIR/bin/basalt --model $RESOLVED_PACK"
if [[ -n "$RESOLVED_DFLY2" ]]; then
  START_CMD+=" --dfly2-qsa $RESOLVED_DFLY2"
elif [[ -n "$RESOLVED_DFLASH2" ]]; then
  START_CMD+=" --dflash2 $RESOLVED_DFLASH2"
fi
if [[ "${#RESOLVED_LORA_START_FLAGS[@]}" -gt 0 ]]; then
  for _lora_tok in "${RESOLVED_LORA_START_FLAGS[@]}"; do
    printf -v _lora_q '%q' "$_lora_tok"
    START_CMD+=" $_lora_q"
  done
  echo "[install] Note: --lora requires a Basalt binary built with load-time --lora support (check with '$TARGET_DIR/bin/basalt --list-flags | grep -qx -- --lora'; pass --unsafe-dev <ref> when testing an unpinned engine branch)."
fi
if [[ "${#RESOLVED_LOOP_START_FLAGS[@]}" -gt 0 ]]; then
  for _loop_tok in "${RESOLVED_LOOP_START_FLAGS[@]}"; do
    printf -v _loop_q '%q' "$_loop_tok"
    START_CMD+=" $_loop_q"
  done
  if [[ "${#RESOLVED_LOOP_ARGS[@]}" -gt 0 ]]; then
    echo "[install] Note: --looped / --loop-adapter requires a Basalt binary with looped-adapter support (check with '$TARGET_DIR/bin/basalt --list-flags | grep -qx -- --loop-adapter'; pass --unsafe-dev <ref> when testing an unpinned engine branch)."
  fi
  if [[ "${#RESOLVED_LOOPCD_ARGS[@]}" -gt 0 ]]; then
    echo "[install] Note: --loopcd-mode wrap requires a Basalt binary with Patch 0001 server support (check with '$TARGET_DIR/bin/basalt serve --help | grep -q -- --loopcd-mode'; pass --unsafe-dev <ref> when testing an unpinned engine branch)."
  fi
fi
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] Pack: $RESOLVED_PACK (kind: ${RESOLVED_PACK_KIND:-unknown}); external DFlash2: ${RESOLVED_DFLASH2:-none}; DFly2-QSA: ${RESOLVED_DFLY2:-none}"
  echo "[dry-run] Launch: $START_CMD"
  exit 0
fi
echo "[install] Ready. Launch with: $START_CMD"
