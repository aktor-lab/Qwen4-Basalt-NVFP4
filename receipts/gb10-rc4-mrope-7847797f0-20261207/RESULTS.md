# DGX Spark GB10 (`sm_121a`) RC4 + M-RoPE / `slot_read` Stack (`7847797f0`) — Qualification & Multi-Image Verification

**Equal Collaborators:** **Lasse (`Maxrio9` / `@lasse_ai`)** & **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**

Date: 2026-12-07

## Verdict: **PASS (KEEP)**

Full qualification of the GB10 (`sm_121a`) RC4 stack (`hc_fused_batched_kernel` + `--dense-from` / standalone `--dense-q8-0` on `8554b537`) plus 5 host-only M-RoPE / `slot_read` concurrent multi-image crash fixes (`7847797f00ee7c53fca39d88c256f29ab7da3299`, zero `.cu`/`.cuh` kernel edits over RC4 `099555817`) on NVIDIA DGX Spark GB10 (48 SMs, 121 GiB unified LPDDR5X) with Pack B-Q6K (`abb82cb5…`) and bundled `dflash2-nvfp4` (`--spec 8 --drafter dflash2-nvfp4`).

> [!IMPORTANT]
> **Clocks disclosure:** All measurements in this receipt ran with a **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 0,2200`, active-median SM clock `2,184.0 MHz`, max SM clock `3,003 MHz`), identical pre- and post-run across every control and candidate leg. Do not cite these figures as stock clocks.

## Setup & Provenance

| Field | Value |
|---|---|
| Control engine (A, Tier-3 speed) | `8554b537fb1510ceefce948373e3e0274e33bddb` (`sm_121a`, binary SHA-256 `69f73338caab05cebdbba199b0ed92920e6e3c9b125a7dacaf697f8f6dabc3a5`, `183,700,624` B) |
| RC4 engine (B, Tier-3 speed & soak) | `099555817dba77eeaae174aff81145cc1eee5a24` (`sm_121a`, binary SHA-256 `2f55898c4f77c5eb18f33a7f5a5568ebc50d414bc12b4491d8ea9a33d2bf7b1b`, `183,766,720` B) |
| Pinned RC4 + M-RoPE engine | `7847797f00ee7c53fca39d88c256f29ab7da3299` (5 host-only C++ / unit-test commits on `099555817`, zero `.cu`/`.cuh` edits; `basalt` SHA-256 `1e3996a5864063b2ba9f1f49641d94ced13391496311df96259a5ad4a3e5018a`, `183,766,904` B; `basalt-vision` SHA-256 `3add0d8174f0709facbcf322e71a0f7f7f9cbf7216680c3effc73df920c15891`, `1,235,328` B) |
| Pack | `Qwen4-35B-A3B-NVFP4.basalt` (Pack B-Q6K, bundled vision/mmproj + `dflash2-nvfp4`), SHA-256 `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48`, `46,176,596,756` B |
| Expert profile | `configs/profiles/qwen4exp-40x256.prof`, SHA-256 `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a`, `40,980` B |
| Toolchain | CUDA `13.0.88`, GCC `13.3.0`, CMake `3.28.3`, `sm_121a` |
| Clocks, power & thermal | **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 0,2200`, unaltered pre/post); active-median SM clock `2,184.0 MHz`, active-median power `37.2–42.5 W`, max temp `70–81 °C`, `0` memory-guard kills |
| Launch note | `7847797f0` inherits `8554b537` (no auto-DF2), so `tools/start.sh --tier spark` passes explicit `--spec 8 --drafter dflash2-nvfp4` on bundled packs |

## Gate Summary

- **Tier-0 `ptxas` + Unit Tests (`sm_121a`):** **PASS** — `hc_fused_batched_kernel` uses `128` regs, `384 B` static SMEM, `49,152 B` (48.0 KiB) dynamic SMEM, **0 B stack / 0 B spill stores / 0 B spill loads** (`8,236/8,236` kernels checked, `0` new violations vs `8554b537` and identical `7847797f0` vs `099555817`). `test_checkpoint_qwen4moe.py` **PASS**; `ctest -R qwen4exp_slot_read_test` **1/1 PASSED (`0.00 sec`)**.
- **Exact Greedy Parity (`099555817` vs `8554b537`, and `7847797f0` vs `099555817`):** **PASS**
  - `--spec 0` (640 tok: 4 solo `c=1` × 64 + 8-wide `c=8` × 48): **12/12 rows exact match** (`0` diverged).
  - `--spec 8 --drafter dflash2-nvfp4` (640 tok): **12/12 rows exact match** (`0` diverged).
  - Self-consistency (`B.spec8 == B.spec0` and `A.spec8 == A.spec0`): **12/12 rows exact match** (`0` diverged).
  - Wide-window `c=64` (`--spec 8 --drafter dflash2-nvfp4`, 64 × 8 = 512 tok): **64/64 rows exact match** (`0` diverged).
- **32K / 128K Retrieval + 900 s `c=8` 32K Soak (`099555817`):** **PASS**
  - **Retrieval:** **12/12 needles** found, `0` loops, `4/4` prompts within tolerance (32K prefill `4,290–4,331 tok/s`, decode `111.2–152.4 tok/s`; 128K prefill `4,089–4,091 tok/s`, decode `115.3–132.2 tok/s`).
  - **900 s `c=8` 32K Soak:** **110/110 requests OK**, **330/330 needles (`100%`)**, `0` errors, `0` loops, median TTFT `7.835 s`, aggregate decode thirds `[14.44, 18.15, 19.06]` tok/s, drift **`+5.01%`** (`<= 10%` gate), `min_memavail_mib 47,945.2 MiB`, `server_alive_after: true`.
- **Gate 4 (8-Slot `ctx=131072` Image+Text Repro on `7847797f0`):** **PASS** — `7847797f0` passed **26/26 HTTP 200** with **0** `never rang` and **0** illegal memory access in both `--vision dynamic` and `--vision cpu`, while control `099555817` crashed verbatim (`17/26 HTTP 200`, `11` `never rang`, `11` illegal memory access).

## Tier-3 Cold ABBA (`A1 -> B1 -> B2 -> A2`, RC4 `099555817` vs `8554b537`, `2,200 MHz` Clock Limit)

`--kv int8 --ple-io mapped --prompt-cache 0`; 8K prompts at `c=1/4/8`, 2K prompts at `c=64`. `7847797f0` adds only the 5 host-only M-RoPE / `slot_read` commits (zero kernel edits, speed-neutral).

### Bundled DFlash2 (`--spec 8 --drafter dflash2-nvfp4`) — 0 Regressions Across All 16 Cells

| Workload | `c` | Stream A (tok/s) | Stream B (tok/s) | Stream Δ | Sep | E2E A (tok/s) | E2E B (tok/s) | E2E Δ | Sep |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|:---:|
| prose | 1 | 128.12 | 128.95 | +0.65% | no | 63.56 | 62.72 | -1.33% | no |
| code | 1 | 108.25 | 110.30 | **+1.89%** | yes | 59.08 | 59.62 | **+0.92%** | yes |
| conv | 1 | 98.24 | 100.37 | **+2.17%** | yes | 55.74 | 56.36 | **+1.10%** | yes |
| structured | 1 | 111.04 | 113.00 | **+1.77%** | yes | 59.78 | 60.37 | **+0.99%** | yes |
| prose | 4 | 51.85 | 56.07 | **+8.13%** | yes | 78.83 | 79.64 | **+1.02%** | yes |
| code | 4 | 48.38 | 48.38 | +0.00% | no | 77.02 | 78.56 | **+2.00%** | yes |
| conv | 4 | 48.27 | 49.90 | **+3.37%** | yes | 76.78 | 77.89 | **+1.44%** | yes |
| structured | 4 | 49.94 | 51.57 | +3.25% | no | 79.00 | 80.13 | **+1.42%** | yes |
| prose | 8 | 34.19 | 34.85 | **+1.93%** | yes | 87.84 | 88.37 | **+0.60%** | yes |
| code | 8 | 34.03 | 34.96 | **+2.72%** | yes | 87.99 | 88.77 | **+0.88%** | yes |
| conv | 8 | 32.73 | 33.40 | **+2.05%** | yes | 86.40 | 86.92 | **+0.60%** | yes |
| structured | 8 | 32.23 | 32.72 | **+1.52%** | yes | 86.49 | 86.69 | +0.23% | no |
| prose | 64 | 6.65 | 7.19 | **+8.13%** | yes | 136.56 | 140.58 | **+2.94%** | yes |
| code | 64 | 6.82 | 7.36 | **+8.00%** | yes | 137.05 | 141.03 | **+2.90%** | yes |
| conv | 64 | 6.69 | 7.22 | **+7.85%** | yes | 133.50 | 137.24 | **+2.80%** | yes |
| structured | 64 | 6.44 | 6.93 | **+7.53%** | yes | 134.19 | 137.87 | **+2.74%** | yes |

### Plain (`--spec 0`, 8K `c=1/4/8`)

| Workload | `c` | Stream A (tok/s) | Stream B (tok/s) | Stream Δ | Sep | E2E A (tok/s) | E2E B (tok/s) | E2E Δ | Sep |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|:---:|
| prose | 1 | 70.48 | 70.95 | **+0.67%** | yes | 45.07 | 45.23 | **+0.35%** | yes |
| code | 1 | 70.71 | 71.11 | **+0.57%** | yes | 45.85 | 46.09 | **+0.52%** | yes |
| conv | 1 | 70.54 | 70.99 | **+0.63%** | yes | 45.59 | 45.84 | **+0.54%** | yes |
| structured | 1 | 70.45 | 71.01 | **+0.80%** | yes | 45.83 | 46.02 | **+0.43%** | yes |
| prose | 4 | 38.79 | 39.73 | **+2.44%** | yes | 70.79 | 71.60 | **+1.15%** | yes |
| code | 4 | 42.64 | 40.14 | -5.85%\* | yes | 74.07 | 73.00 | -1.45%\* | yes |
| conv | 4 | 42.87 | 41.30 | -3.67%\* | yes | 73.85 | 72.53 | -1.79%\* | yes |
| structured | 4 | 40.98 | 41.88 | +2.18% | no | 73.65 | 73.39 | -0.35% | no |
| prose | 8 | 29.63 | 30.21 | **+1.96%** | yes | 84.17 | 84.77 | **+0.72%** | yes |
| code | 8 | 31.60 | 32.25 | **+2.06%** | yes | 86.29 | 86.83 | **+0.63%** | yes |
| conv | 8 | 31.61 | 32.38 | **+2.44%** | yes | 85.75 | 86.36 | **+0.71%** | yes |
| structured | 8 | 30.52 | 31.06 | **+1.79%** | yes | 85.18 | 85.75 | **+0.67%** | yes |

*\*Plain `c=4` bimodal phase-overlap caveat:* `median_agg_decode_tok_s` at `c=4` swings `81.6–169.5 tok/s` even within control Arm A (`A1 structured 84.92` vs `A2 structured 169.45`) due to continuous-batching prefill/decode phase overlap when 4 simultaneous 8K prompts arrive on a `--max-running 8` server. Both `c=1` and `c=8` on the exact same plain server legs are 4/4 separated positive, and all 16 DF2 cells (`c=1/4/8/64`) have zero regressions.

## Gate 4: 8-Slot `ctx=131072` Image+Text Repro (`7847797f0` vs `099555817`)

Launch: `--max-context 131072 --max-running 8 --spec 8 --drafter dflash2-nvfp4 --kv int8 --ple-io mapped --expert-cache 10240 --adapt-swaps 0 --peer-adapt-swaps 0 --prompt-cache 0 --expert-profile configs/profiles/qwen4exp-40x256.prof` across 26 requests in 4 phases.

| Arm | Commit | `--vision` | HTTP 200 | `never rang` | Illegal Memory Access | Prompt Loan Error | Server Alive | Result |
|---|---|---|---:|---:|---:|---:|---|---|
| Candidate (`dynamic`) | `7847797f0` | `dynamic` | **26/26** | **0** | **0** | **0** | Yes | **PASS** |
| Candidate (`cpu`) | `7847797f0` | `cpu` | **26/26** | **0** | **0** | **0** | Yes | **PASS** |
| Control (`099555817`) | `099555817` | `dynamic` | 17/26 | **11** | **11** | 0 | Engine crashed | **FAIL (reproduced)** |
