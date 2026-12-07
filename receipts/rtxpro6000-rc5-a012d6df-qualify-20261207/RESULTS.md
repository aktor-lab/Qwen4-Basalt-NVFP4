# RTX PRO 6000 Blackwell 96 GB (`sm_120`) RC5 Stack (`a012d6df`) — Tier-3 Qualification vs RC4 `5cb0ac3f`

**Equal Collaborators:** **Lasse (`Maxrio9` / `@lasse_ai`)** & **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**

Date: 2026-12-07

## Verdict: **PASS (KEEP)**

Full Tier-3 `--profile qualify` validation on NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB, `sm_120a`, **stock `600 W` clocks**, `3,090 MHz` max SM, no clock or power limit overrides) comparing candidate **B** (`qwen4-nvfp4-pro6000` @ `a012d6dfaec1a16a9a575a8881839817410976f0`: RC4 `5cb0ac3f` + `dense_tc_mtile_smem_x=1` + `native_q80_unmasked_mma=1`) against control **A** (previous pin RC4 `5cb0ac3ffa3de52cf4789dd73120efe8b4443792`) on Pack B-Q6K (`abb82cb5…ed48`).

## Setup & Provenance

| Field | Value |
|---|---|
| Control engine (A) | `5cb0ac3ffa3de52cf4789dd73120efe8b4443792` (`basalt` SHA-256 `86a1227eb92b60c7a261b67b3b42366e035ff4b3fd242e062d3aa3dc0598e5c2`, `190,614,656` B); DF2 `--exp a3b_down_stream_min=65,df2_max_t=8,q80p_2048=0,hc_fused_batched=1,dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32`; Plain `--spec 0 --exp hc_fused_batched=1,dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32` |
| Candidate engine (B) | `a012d6dfaec1a16a9a575a8881839817410976f0` (`basalt` SHA-256 `26efcb40863abd62c69ec08b02724c76243e24be3e4d9870cb5b967bfb80b50d`, `190,953,600` B) |
| Candidate flags (B) | DF2: `--exp a3b_down_stream_min=65,df2_max_t=8,q80p_2048=0,hc_fused_batched=1,dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32,dense_tc_mtile_smem_x=1,native_q80_unmasked_mma=1`; Plain: `--spec 0 --exp hc_fused_batched=1,dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32,dense_tc_mtile_smem_x=1,native_q80_unmasked_mma=1` |
| Pack | `Qwen4-35B-A3B-NVFP4.basalt` (Pack B-Q6K, bundled `dflash2-nvfp4`), SHA-256 `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48`, `46,176,596,756` B |
| Expert profile | `configs/profiles/qwen4exp-40x256.prof`, SHA-256 `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a`, `40,980` B |
| Clocks & power | **Stock `600 W` / `3,090 MHz` max SM** (`power_limit_w: 600.0`, `power_default_w: 600.0`, `0 MHz` OC offset, no clock locks, verified pre and post run) |

## Gate Summary

- **Gate 1 (`ptxas -v` 0 spills + Unit Test):** **PASS** — `dense_tc.cu`: **0 B stack, 0 B spill stores/loads** across 66 kernels (`22–128` regs); `native_mmvq.cu` `native_q80_mma_wide_unmasked_kernel<2..8>`: **0 B stack, 0 B spills** across 7 kernels (`80–122` regs, `<=44,032` B SMEM). `qwen4exp_slot_read_test`: **1/1 PASS (`0.00 s`)**.
- **Gate 2 (Exact Greedy Parity vs RC4 `5cb0ac3f`, 36 rows / 704 tokens/arm-mode across `prose`, `code`, `conv`, `structured`, `c=1` + `c=32`):** **PASS**
  - `--spec 0` (`B == A`): **36/36 rows, 704/704 tokens exact match** (`0` diverged).
  - `--spec 8` (`B == A`, bundled DFlash2): **36/36 rows, 704/704 tokens exact match** (`0` diverged).
  - Self-consistency (`G2`: `B.spec8 == B.spec0` and `A.spec8 == A.spec0`): **36/36 rows, 704/704 tokens exact match** (`0` diverged).
- **Gate 3 (DF2 Cold ABBA + Plain + `n=4` Plain `c=8` Follow-up + Retrieval + Soak):** **PASS**
  - **DF2 `c=1` (symmetric pre-populated calibration cache across all 4 legs `A1/B1/B2/A2`):** `prose` **`618.81±0.40`** vs `617.37±6.39` tok/s (`+0.23%`, `overlap`; E2E `279.01±0.15` vs `276.74±9.13`, `+0.82%`, `overlap`); `code` `465.16` (`-0.10%`), `conv` `455.32` (`-4.42%`, `overlap`), `structured` `554.06` (`+0.39%`, `above`).
  - **DF2 `c=8..64`:** `+5.06%..+7.05%` (`c=8`), `+3.13%..+5.92%` (`c=16`), `+4.88%..+8.01%` (`c=32`, 4/4 `above`), `+6.13%..+7.23%` (`c=64`, 4/4 `above` on both stream and E2E `+0.85%..+1.48%`; `a1_a2_drift_pct = 0.56%`).
  - **Plain (`--spec 0`):** `+0.15%..+0.82%` (`c=1`), `+0.70%..+1.08%` (`c=16`), `+1.15%..+4.46%` (`c=32`), **`+6.14%..+10.18%`** (`c=64`: `prose +6.14%`, `code +10.18%`, `conv +7.18%`, `structured +6.38%`; E2E `+1.00%..+2.05%`). A dedicated `n=4` cold single-binary ABBA at plain `c=8` cleared the initial single-sample `code`/`conv` dip (`sep=overlap` across all 4 workloads on both stream and E2E).
  - **Retrieval (`16K` / `64K` / `127K`):** `A` **18/18** needles, `B` **18/18** needles, **6/6 exact reply parity (`A == B`)**.
  - **Concurrent Soak (`c=8`, `32K`, `360 s`):** **218/218 ok, 0 errors**, **654/654 needles**, `0` looping replies, `0` out-of-tolerance prompts, drift **`-2.86%`**, server alive after soak.
- **Gate 4 (8-Slot `ctx=131072` Image+Text Repro):** Inherited from direct ancestor `27d7d9038` / RC4 `5cb0ac3f` ([receipt](../sm120-rc2-mrope-slotread-27d7d9038-20261207/RESULTS.md): `26/26` HTTP 200, `0` errors in `--vision dynamic` and `--vision cpu`).

## Stage 1: Bundled DFlash2 Cold ABBA (`A1 B1 B2 A2`, 8K, `max_tokens=256`, `--max-running 64 --resident-experts`)

Symmetric `cpt_source=cache` across all 4 legs. `prose`, `code`, `conv`, and `structured` reported separately (no composite headline).

| Workload | `c` | Stream A mean±sd (tok/s) | Stream B mean±sd (tok/s) | Stream Δ | Sep | E2E A mean±sd (tok/s) | E2E B mean±sd (tok/s) | E2E Δ | Sep |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| prose | 1 | 617.37±6.39 | **618.81±0.40** | +0.23% | overlap | 276.74±9.13 | 279.01±0.15 | +0.82% | overlap |
| code | 1 | 465.62±0.26 | 465.16±0.16 | -0.10% | below | 268.83±1.46 | 268.15±0.08 | -0.25% | overlap |
| conv | 1 | 476.39±3.54 | 455.32±33.32 | -4.42% | overlap | 271.01±0.67 | 264.01±11.46 | -2.58% | overlap |
| structured | 1 | 551.92±2.09 | **554.06±0.15** | +0.39% | **above** | 294.36±1.78 | 294.97±0.02 | +0.21% | overlap |
| prose | 8 | 146.47±1.58 | **156.80±0.05** | **+7.05%** | **above** | 410.27±1.90 | **419.26±2.93** | **+2.19%** | **above** |
| code | 8 | 159.14±0.44 | **167.19±0.50** | **+5.06%** | **above** | 427.82±3.51 | **435.33±0.69** | **+1.76%** | **above** |
| conv | 8 | 161.22±7.33 | 170.50±9.11 | +5.76% | overlap | 418.90±2.46 | **428.18±8.99** | **+2.22%** | **above** |
| structured | 8 | 168.05±0.31 | **177.67±0.44** | **+5.72%** | **above** | 427.70±12.06 | **442.30±0.49** | **+3.41%** | **above** |
| prose | 16 | 102.14±1.02 | 105.34±4.24 | +3.13% | overlap | 462.02±3.93 | 464.36±2.27 | +0.51% | overlap |
| code | 16 | 105.75±2.91 | **111.63±0.07** | **+5.56%** | **above** | 461.06±6.31 | **472.37±2.73** | **+2.45%** | **above** |
| conv | 16 | 107.78±0.52 | **114.16±0.18** | **+5.92%** | **above** | 467.26±5.80 | 470.68±3.93 | +0.73% | overlap |
| structured | 16 | 112.09±0.35 | **118.50±0.06** | **+5.72%** | **above** | 473.88±1.51 | **480.38±0.70** | **+1.37%** | **above** |
| prose | 32 | 71.67±0.65 | **75.17±0.02** | **+4.88%** | **above** | 508.37±2.14 | 509.28±1.17 | +0.18% | overlap |
| code | 32 | 70.97±0.42 | **74.56±0.06** | **+5.06%** | **above** | 505.43±0.93 | **511.71±0.64** | **+1.24%** | **above** |
| conv | 32 | 70.20±2.18 | **74.58±2.19** | **+6.24%** | **above** | 502.33±1.00 | 506.11±2.31 | +0.75% | overlap |
| structured | 32 | 68.80±2.33 | **74.31±0.40** | **+8.01%** | **above** | 499.09±3.94 | **505.57±1.04** | **+1.30%** | **above** |
| prose | 64 | 43.09±0.17 | **45.73±0.07** | **+6.13%** | **above** | 528.38±1.51 | **532.99±0.41** | **+0.87%** | **above** |
| code | 64 | 43.76±0.02 | **46.45±0.12** | **+6.15%** | **above** | 529.49±0.37 | **534.01±0.58** | **+0.85%** | **above** |
| conv | 64 | 43.62±0.00 | **46.41±0.01** | **+6.40%** | **above** | 526.79±0.28 | **532.87±1.46** | **+1.15%** | **above** |
| structured | 64 | 42.33±0.75 | **45.39±0.32** | **+7.23%** | **above** | 523.50±2.52 | **531.24±0.37** | **+1.48%** | **above** |

## Stage 2: Plain (`--spec 0`) Pass (8K, `max_tokens=256`, `--max-running 64 --resident-experts`)

| Workload | `c` | Stream A (tok/s) | Stream B (tok/s) | Stream Δ | E2E A (tok/s) | E2E B (tok/s) | E2E Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| prose | 1 | 354.13 | 355.69 | +0.44% | 210.87 | 210.72 | -0.07% |
| code | 1 | 354.99 | 356.00 | +0.28% | 228.40 | 229.76 | +0.60% |
| conv | 1 | 355.31 | 355.83 | +0.15% | 228.89 | 228.76 | -0.06% |
| structured | 1 | 352.11 | 355.01 | +0.82% | 226.39 | 229.01 | +1.16% |
| prose | 8 | 152.05 | 152.14 | +0.06% | 430.60 | 429.97 | -0.15% |
| code | 8 | 163.17 | 156.72 | -3.95%* | 439.57 | 433.44 | -1.39%* |
| conv | 8 | 161.23 | 147.93 | -8.25%* | 434.31 | 423.99 | -2.38%* |
| structured | 8 | 158.43 | 158.24 | -0.12% | 421.07 | 434.62 | +3.22% |
| prose | 16 | 104.99 | 105.72 | +0.70% | 477.59 | 479.48 | +0.40% |
| code | 16 | 111.39 | 112.46 | +0.96% | 484.62 | 478.21 | -1.32% |
| conv | 16 | 109.83 | 111.02 | +1.08% | 481.55 | 483.24 | +0.35% |
| structured | 16 | 106.83 | 107.76 | +0.87% | 478.45 | 478.92 | +0.10% |
| prose | 32 | 72.00 | 72.83 | +1.15% | 516.39 | 511.35 | -0.98% |
| code | 32 | 75.80 | **78.94** | **+4.14%** | 516.94 | **526.34** | **+1.82%** |
| conv | 32 | 75.07 | **78.42** | **+4.46%** | 520.28 | 525.11 | +0.93% |
| structured | 32 | 73.74 | **76.63** | **+3.92%** | 514.43 | **519.73** | **+1.03%** |
| prose | 64 | 42.19 | **44.78** | **+6.14%** | 532.60 | **540.64** | **+1.51%** |
| code | 64 | 42.13 | **46.42** | **+10.18%** | 532.83 | **543.76** | **+2.05%** |
| conv | 64 | 43.16 | **46.26** | **+7.18%** | 535.27 | **541.39** | **+1.14%** |
| structured | 64 | 42.76 | **45.49** | **+6.38%** | 532.83 | **538.15** | **+1.00%** |

*\*Single-sample plain `c=8` dip cleared by the dedicated `n=4` cold ABBA follow-up below.*

## Stage 2b: Plain (`--spec 0`) `c=8` Cold Single-Binary ABBA Follow-Up (`n=4` legs/arm)

Cold single-binary ABBA (`A1 B1 B2 A2 A3 B3 B4 A4`, stock `600 W` / `3,090 MHz` max SM pre/post) on `a012d6df` (`26efcb40`, `190,953,600` B, `--max-running 64 --resident-experts`) comparing 3-flag RC4 flags (**A**) vs 5-flag RC5 flags (**B**):

| Workload | Stream A mean±sd (med) | Stream B mean±sd (med) | Stream Δ | Sep | E2E A mean±sd (med) | E2E B mean±sd (med) | E2E Δ | Sep |
|---|---:|---:|---:|---|---:|---:|---:|---|
| prose | 151.06±2.57 (152.16) | 150.86±4.94 (153.24) | -0.13% | overlap | 421.62±4.52 (422.80) | 424.01±4.49 (425.83) | +0.57% | overlap |
| code | 164.79±0.50 (164.70) | 164.34±0.56 (164.47) | -0.27% | overlap | 445.08±2.35 (444.32) | 441.73±6.55 (443.77) | -0.75% | overlap |
| conv | 162.16±0.88 (162.26) | 159.11±7.12 (162.63) | -1.88% | overlap | 441.90±2.69 (441.62) | 438.51±6.36 (441.19) | -0.77% | overlap |
| structured | 159.30±0.31 (159.36) | 159.00±0.31 (158.97) | -0.19% | overlap | 437.34±4.93 (438.89) | 439.35±1.50 (439.14) | +0.46% | overlap |

All 4 workloads (`prose`, `code`, `conv`, `structured`) are **`sep=overlap`** on both stream and E2E (`conv` median `162.63` vs `162.26`, 3/4 B legs at `162.53–162.74` with one cold-leg outlier at `148.43`). Neither `dense_tc_mtile_smem_x` (gated to `ncols>=32`) nor `native_q80_unmasked_mma` (gated to `ncols>=9`) executes during plain `c=8` decode.
