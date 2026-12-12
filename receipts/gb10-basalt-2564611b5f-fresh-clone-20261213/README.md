# DGX Spark (GB10) Fresh-Clone User-Path Verification — Basalt `2564611b5f`

**Authors:** Lasse (`Maxrio9` / `@lasse_ai`) & Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`) — equal co-authors.
**Date:** 2026-12-13
**Verdict:** **PASS**

## Summary

End-to-end fresh-clone verification of the public `aktor-lab/Qwen4-Basalt-NVFP4` recipe on an NVIDIA DGX Spark (GB10, 121 GiB unified memory, `sm_121`) with `HF_TOKEN` unset. The installer cloned and compiled `aktor-lab/basalt` pinned to `qwen4-nvfp4-gb10` (`2564611b5fa9e4c3aecd01e406f494932b97f44e`), reused local Pack B-Q6K (`abb82cb584`) with its bundled `dflash2-nvfp4` drafter, passed `tools/check_engine.py`, and completed all 9 single-stream (`c=1`) `prose`, `code`, and `conv` prompts (short, ~4K, ~8K+ cold) with HTTP 200 and zero errors.

## Public Repository & Artifact Provenance

| Artifact | Value |
| --- | --- |
| Public recipe repo | `https://github.com/aktor-lab/Qwen4-Basalt-NVFP4.git` |
| Recipe `HEAD` commit | `68bc3807a6a7cedb2826097968dc7a4582fffd33` |
| `ENGINE_PIN.json` pin (`qwen4-nvfp4-gb10`) | `2564611b5fa9e4c3aecd01e406f494932b97f44e` |
| Built `basalt` binary SHA-256 | `4384d573376d401a6720fa4877ffd6db6c5d49888b779d6b3e7a55fcf244220e` |
| Model pack | Pack B-Q6K (`Qwen4-35B-A3B-NVFP4.basalt`, `46,176,596,756` B, bundled `dflash2-nvfp4`) |
| Pack SHA-256 | `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48` |
| Toolchain | GCC 13.3.0, CUDA 13.0.88 (`-DCMAKE_CUDA_ARCHITECTURES=121 -DBASALT_CUDA_CC=121`) |

## Commands & Verification

### 1. Fresh Clone & Install (`HF_TOKEN` unset)

```bash
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
git clone https://github.com/aktor-lab/Qwen4-Basalt-NVFP4.git
cd Qwen4-Basalt-NVFP4
./scripts/install.sh --tier spark --weights-dir <weights-dir>
```

- **Exit code:** `0`
- **Wall time:** `338s` (5m 38s, full CMake/CUDA build + Python venv setup)
- **Weight reuse:** Detected existing Pack B-Q6K (`46,176,596,756` B) and bundled `dflash2-nvfp4` drafter; no external drafter download required.

### 2. Serve & Engine Pin Check

```bash
./tools/start.sh --tier spark --basalt-bin ./basalt/bin/basalt --model <weights-dir>/Qwen4-35B-A3B-NVFP4.basalt --port 18123
```

- **Effective server flags:** `--gpu 0 --kv int8 --ple-io mapped --expert-cache 10240 --adapt-swaps 0 --peer-adapt-swaps 0 --max-context 131072 --max-running 8 --expert-profile configs/profiles/qwen4exp-40x256.prof --spec 8 --drafter dflash2-nvfp4 --exp q80p_2048=1`
- **`/v1/models` HTTP 200:** ready in `<1s` (lazy-load on first request; weights loaded in `5.3s`, `19.4 GiB` total: `cuda0=18.9 GiB`, `ram=0.5 GiB`; `nvidia-smi` compute footprint `22,399 MiB`).
- **Smoke request:** `POST /v1/chat/completions` (`max_tokens=16`, `temperature=0`) returned HTTP 200 in `17.425s` (including lazy weight load).
- **`check_engine.py`:**

```bash
python3 tools/check_engine.py --port 18123 qwen4-nvfp4-gb10
# rc=0
# Active engine 0.6.2, commit 2564611b5f matches qwen4-nvfp4-gb10 (2564611b5fa9e4c3aecd01e406f494932b97f44e).
```

## Live Clock, Power & Thermal Telemetry

Sampled via `nvidia-smi` at 500 ms intervals during active inference (`utilization.gpu >= 10%`, 58 active samples):

- **`stock`: `false`** (live SM clock capped well below 3,003 MHz rated max)
- **SM clock:** `2,177` MHz min / `2,184` MHz median / `2,190` MHz max (vs `3,003` MHz rated max)
- **Board power:** `35.8` W median / `44.84` W max
- **GPU temperature:** `65` °C max

## Single-Stream (`c=1`) Throughput Results

All prompts run at `temperature=0.0`, `max_tokens=256`, `stream=true`, with unique cold prefixes (`cached_tokens=0`). All 9 requests returned HTTP 200 with zero errors.

| Tier | Workload | Prompt Tok | Gen Tok | TTFT (s) | Client Prefill (tok/s) | Server Prefill (tok/s) | Client Decode (tok/s) | Server Decode (tok/s) | Draft Acc | Avg Draft Len (`dl`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | `prose` | 41 | 256 | 0.166 | 247.3 | — | 142.6 | 137.1 | 61% | 2.8 |
| Short | `code` | 47 | 256 | 0.191 | 246.3 | — | 122.5 | 117.3 | 48% | 2.4 |
| Short | `conv` | 45 | 256 | 0.177 | 254.4 | — | 129.7 | 124.3 | 40% | 2.5 |
| ~4K cold | `prose` | 3,265 | 256 | 1.088 | 3,000.9 | 3,077 | 140.3 | 135.1 | 54% | 2.9 |
| ~4K cold | `code` | 8,907 | 256 | 2.116 | 4,209.6 | 4,259 | 147.0 | 141.9 | 54% | 3.0 |
| ~4K cold | `conv` | 3,544 | 256 | 0.975 | 3,636.8 | 3,722 | 135.9 | 130.6 | 42% | 2.8 |
| ~8K cold | `prose` | 6,639 | 256 | 1.612 | 4,118.8 | 4,180 | 124.9 | 120.0 | 42% | 2.5 |
| ~8K cold | `code` | 18,147 | 256 | 4.116 | 4,408.6 | 4,434 | 127.0 | 124.1 | 43% | 2.6 |
| ~8K cold | `conv` | 7,153 | 256 | 1.685 | 4,244.3 | 4,296 | 135.9 | 130.9 | 48% | 2.8 |

*(Note: synthetic code filler tokenized at ~2.2× denser tokens/char than prose/conv, so the `4k` and `8k` code tiers exercised 8,907 and 18,147 cold prompt tokens respectively.)*

## UX Notes

- `./scripts/install.sh --help` still has a stale parenthetical description under `Fresh GB10 install` (`95ece74e7 + opt-in c>=64 gdn_state_dtype=fp8_scaled`), although the pinned commit SHA (`2564611b5`) and actual build are current (updated in this commit to match the active `2564611b5` stack).
- No other install, launch, or serving friction observed; bundled DFlash2 auto-detection and `check_engine.py` worked out of the box.
