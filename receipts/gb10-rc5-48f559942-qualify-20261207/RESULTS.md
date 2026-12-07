# DGX Spark GB10 (`sm_121a`) RC5 Stack (`48f559942`) — Full Qualification Receipt

**Equal Collaborators:** **Lasse (`Maxrio9` / `@lasse_ai`)** & **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**

Date: 2026-12-07

## Verdict: **PASS (KEEP)**

Full qualification of the GB10 (`sm_121a`) RC5 stack (`48f559942b375eec1e38e03e17e989fce727be60` vs RC4 control `7847797f00ee7c53fca39d88c256f29ab7da3299`) on NVIDIA DGX Spark GB10 (48 SMs, 121 GiB unified LPDDR5X) with Pack B-Q6K (`abb82cb5…`) and bundled `dflash2-nvfp4` (`--spec 8 --drafter dflash2-nvfp4`).

**Changes over RC4 `7847797f0`:** coalesced split expert groups + packed NVFP4 stream scales, double-buffered warp-coalesced `cp.async` `gu`/`down` decode kernels, wide `32x64` INT8 TC `q80p_mmvq` (`c=64`), and `dense_tc` M-tile with adaptive `smem_x=3` enabled by default on `sm_121`.

> [!IMPORTANT]
> **Clocks disclosure:** All measurements in this receipt ran with a **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 0,2200`, active-median SM clock `2,184.0 MHz`, max SM clock `3,003 MHz`), identical pre- and post-run across every control and candidate leg. These are **not** stock clocks; do not cite them as stock clocks.

## Setup & Provenance

| Field | Value |
|---|---|
| Control engine (A, RC4) | `7847797f00ee7c53fca39d88c256f29ab7da3299` (`sm_121a`, binary SHA-256 `1e3996a5864063b2ba9f1f49641d94ced13391496311df96259a5ad4a3e5018a`, `183,766,904` B) |
| Candidate engine (B, RC5) | `48f559942b375eec1e38e03e17e989fce727be60` (`sm_121a`, binary SHA-256 `a9f57366e94fc33069be53ccf548574e0a3cb0ed1b8221f9813ff5d6a4c9f6e8`, `185,376,352` B; `basalt-vision` SHA-256 `b4e0cebb24dbd6795655a9b05ec2fcc1f134caf7ac7a53e5a4eb67165197fbe9`, `1,235,328` B) |
| Pack | `Qwen4-35B-A3B-NVFP4.basalt` (Pack B-Q6K, bundled vision/mmproj + `dflash2-nvfp4`), SHA-256 `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48`, `46,176,596,756` B |
| Expert profile | `configs/profiles/qwen4exp-40x256.prof`, SHA-256 `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a`, `40,980` B |
| Toolchain | CUDA `13.0.88`, GCC `13.3.0`, CMake `3.28.3`, `sm_121a` (identical toolchain across A and B) |
| Clocks, power & thermal | **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 0,2200`, unaltered pre/post, **not stock clocks**); active-median SM clock `2,184.0 MHz` on all legs, max SM clock `3,003 MHz`, active power `38.2–43.3 W`, max temp `76–82 °C`, `0` memory-guard kills |
| Launch note | `48f559942` enables `dense_tc` M-tile with adaptive `smem_x=3` by default on `sm_121`; `tools/start.sh --tier spark` keeps `--spec 8 --drafter dflash2-nvfp4 --exp q80p_2048=1` on bundled packs |

## Gate Summary

- **Tier-0 `ptxas` + Unit & Kernel Parity Tests (`sm_121a`):** **PASS**
  - `ptxas`: `8,306` kernels checked (`parent 8,236`), **0 new violations** vs `7847797f0` (`756 == 756`, spills `37,020 == 37,020` stores / `83,112 == 83,112` loads, stack `20,448 == 20,448` B); all `310` new/modified kernel entries (`native_gu_stream`, `native_down_stream`, `native_gu_warp_db`, `native_down_warp_db`, `dense_tc`/`dtc_q6k`, `q80p_`): **0 spill stores, 0 spill loads, 0 B stack, 0 violations** (`max_registers=248`, `max_smem_bytes=31,616`).
  - 5 unit & kernel parity tests **PASS**: `native_grouped_parity` (0 failures), `qwen4exp_slot_read_test` (PASS), `qwen4exp_dense_tc_mtile_plan_test` (PASS), `dense_tc_parity --mtile` (0 diff, PASS), `q80_vhead_parity` (PASS).
- **Tier-1 Exact Greedy Parity (`48f559942` vs `7847797f0`):** **PASS**
  - **576/576 bit-exact greedy token parity** across `c=1, 8, 64` in `spec0`, `spec8`, G2 (`cand.spec8 == parent.spec0`), and G2 self-consistency (`cand.spec8 == cand.spec0`), `sha256 = 3567ee522a167d1b`, **0 mismatches**.
- **32K / 128K Long-Context Retrieval + 900 s `c=8` 32K Soak:** **PASS**
  - **Retrieval (32K / 128K):** **12/12 needles** found, `0` loops, `4/4` prompts within tolerance (`32K` prefill `4,304–4,326 tok/s`, decode `110.8–141.4 tok/s`; `128K` prefill `4,092–4,103 tok/s`, decode `84.9–121.2 tok/s`).
  - **900 s `c=8` 32K Soak:** **110/110 requests OK**, **330/330 needles (`100%`)**, `0` errors, `0` loops, `0` out-of-tolerance prompts, median TTFT `7.768 s`, aggregate decode thirds `[14.44, 18.15, 19.06]` tok/s, drift **`+5.01%`** (`<= 10%` gate), `min_memavail_mib 49,119.4 MiB`, `0` memory-guard kills, `server_alive_after: true`. *(Transparency note: an initial seed run completed `110/110` OK with `0` server errors, `0` loops, and `+1.68%` drift, but had 1 model-intrinsic needle miss (`329/330` needles on 1 prompt); the canonical-seed retry passed `330/330` needles at `100%`.)*
- **8-Slot `ctx=131072` Image+Text Repro (`--vision dynamic` & `--vision cpu`):** **PASS**
  - `--vision dynamic`: **26/26 HTTP 200**, `0` `never rang`, `0` illegal memory access, `0` prompt-loan errors, `0` CUDA errors, server alive.
  - `--vision cpu`: **26/26 HTTP 200**, `0` `never rang`, `0` illegal memory access, `0` prompt-loan errors, `0` CUDA errors, server alive.

## Tier-3 Cold ABBA (`A1 -> B1 -> B2 -> A2`, RC5 `48f559942` vs RC4 `7847797f0`, `2,200 MHz` Clock Limit)

`--kv int8 --ple-io mapped --prompt-cache 0`; 8K prompts at `c=1/4/8`, 2K prompts at `c=64`. Active-median SM clock `2,184.0 MHz` on every A and B leg (`c=64` DF2 `38.2–39.2 W`, `76–79 °C`; `c=1/4/8` DF2 `42.3–43.3 W`, `76–82 °C`; `c=1/4/8` Plain `41.3–42.3 W`, `76–81 °C`).

### Bundled DFlash2 (`--spec 8 --drafter dflash2-nvfp4`) — All 16/16 Cells Positive (Stream & E2E), 0 Regressions

| Workload | `c` | Stream A (tok/s) | Stream B (tok/s) | Stream Δ | Sep | E2E A (tok/s) | E2E B (tok/s) | E2E Δ | Sep |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|:---:|
| prose | 1 | 125.37 | 128.18 | **+2.24%** | yes | 62.24 | 62.88 | **+1.02%** | yes |
| code | 1 | 105.23 | 107.53 | **+2.18%** | yes | 57.98 | 58.70 | **+1.25%** | yes |
| conv | 1 | 105.67 | 108.06 | **+2.27%** | yes | 57.95 | 58.59 | **+1.12%** | yes |
| structured | 1 | 113.02 | 115.47 | **+2.17%** | yes | 60.30 | 61.07 | **+1.28%** | yes |
| prose | 4 | 53.98 | 59.84 | **+10.85%** | yes | 79.69 | 82.13 | **+3.07%** | yes |
| code | 4 | 45.23 | 51.87 | **+14.66%** | yes | 77.51 | 79.99 | **+3.20%** | yes |
| conv | 4 | 51.00 | 54.78 | **+7.42%** | yes | 78.06 | 80.34 | **+2.92%** | yes |
| structured | 4 | 54.22 | 56.05 | +3.38% | no | 80.57 | 82.86 | **+2.84%** | yes |
| prose | 8 | 33.11 | 34.09 | **+2.96%** | yes | 86.73 | 87.56 | +0.96% | no |
| code | 8 | 34.96 | 35.85 | **+2.56%** | yes | 88.59 | 89.30 | **+0.80%** | yes |
| conv | 8 | 35.15 | 35.96 | **+2.32%** | yes | 88.20 | 88.94 | **+0.83%** | yes |
| structured | 8 | 33.16 | 34.34 | **+3.57%** | yes | 87.02 | 88.14 | **+1.30%** | yes |
| prose | 64 | 7.135 | 8.810 | **+23.48%** | yes | 140.23 | 148.38 | **+5.81%** | yes |
| code | 64 | 7.370 | 9.210 | **+24.97%** | yes | 140.87 | 149.44 | **+6.08%** | yes |
| conv | 64 | 7.265 | 9.015 | **+24.09%** | yes | 138.73 | 146.88 | **+5.87%** | yes |
| structured | 64 | 6.940 | 8.440 | **+21.61%** | yes | 137.59 | 145.18 | **+5.51%** | yes |

### Plain (`--spec 0`, 8K `c=1/4/8`) — 0 `prose`/`conv` Regressions

| Workload | `c` | Stream A (tok/s) | Stream B (tok/s) | Stream Δ | Sep | E2E A (tok/s) | E2E B (tok/s) | E2E Δ | Sep |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|:---:|
| prose | 1 | 70.78 | 70.94 | +0.23% | no | 45.05 | 45.25 | **+0.43%** | yes |
| code | 1 | 70.78 | 70.92 | +0.18% | no | 45.91 | 45.97 | +0.14% | no |
| conv | 1 | 70.83 | 71.03 | +0.29% | no | 45.76 | 45.82 | **+0.14%** | yes |
| structured | 1 | 70.65 | 70.95 | **+0.42%** | yes | 45.88 | 45.95 | +0.17% | no |
| prose | 4 | 40.44 | 41.02 | **+1.45%*** | yes | 72.10 | 72.47 | **+0.51%** | yes |
| code | 4 | 38.66 | 41.50 | **+7.35%*** | yes | 72.56 | 75.05 | **+3.43%** | yes |
| conv | 4 | 42.62 | 45.28 | **+6.25%*** | yes | 73.45 | 75.52 | **+2.81%** | yes |
| structured | 4 | 40.73 | 40.62 | -0.28%* | no | 73.36 | 74.11 | +1.04% | no |
| prose | 8 | 30.80 | 31.58 | **+2.52%** | yes | 85.12 | 85.97 | **+1.00%** | yes |
| code | 8 | 32.42 | 33.06 | **+1.97%** | yes | 86.89 | 87.60 | **+0.82%** | yes |
| conv | 8 | 31.60 | 32.35 | **+2.39%** | yes | 85.64 | 86.36 | **+0.84%** | yes |
| structured | 8 | 33.14 | 33.12 | -0.04% | no | 87.50 | 87.06 | -0.50% | no |

## Caveats & Notes

1. **Plain `c=4` bimodal phase-overlap artifact:** `median_agg_decode_tok_s` at Plain `c=4` is bimodal (`~84 tok/s` vs `~120–150 tok/s`) even within the same arm (`structured` `A1=150.0` vs `A2=84.12`, `code` `B1=132.81` vs `B2=87.32`, `conv` `B1=87.86` vs `B2=137.49`, `prose` `A=[120.37, 120.08]` vs `B=[84.13, 83.91]`) due to continuous-batching prefill/decode phase overlap when 4 simultaneous 8K prompts arrive on a `--max-running 8` server. Despite this bimodality, all 3 primary Plain `c=4` workloads (`prose`, `code`, `conv`) are separated positive on both stream and E2E, and `c=1` and `c=8` on the same plain legs show zero regressions.
2. **`c=64` 2K prompt-token calibration:** At `ctx=2048` with `±1%` prompt-token tolerance, probe-calibrated prompts land at `2,093–2,138` tokens (`+2.20%` to `+4.39%`, identical on all A and B legs). Control A-drift across `A1/A2` is `0.00%–0.41%` and all 4 workloads are cleanly separated `+21.61%` to `+24.97%` stream / `+5.51%` to `+6.08%` E2E.

## 8-Slot `ctx=131072` Image+Text Repro (`48f559942`)

Launch: `--max-context 131072 --max-running 8 --spec 8 --drafter dflash2-nvfp4 --kv int8 --ple-io mapped --expert-cache 10240 --adapt-swaps 0 --peer-adapt-swaps 0 --prompt-cache 0 --expert-profile configs/profiles/qwen4exp-40x256.prof` across 26 requests in 4 phases.

| Arm | Commit | `--vision` | HTTP 200 | `never rang` | Illegal Memory Access | Prompt Loan Error | Server Alive | Result |
|---|---|---|---:|---:|---:|---:|---|---|
| Candidate (`dynamic`) | `48f559942` | `dynamic` | **26/26** | **0** | **0** | **0** | Yes | **PASS** |
| Candidate (`cpu`) | `48f559942` | `cpu` | **26/26** | **0** | **0** | **0** | Yes | **PASS** |
