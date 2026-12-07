# RTX PRO 6000 Blackwell 96 GB (`sm_120`) RC4 Stack (`5cb0ac3f`) — Tier-3 Qualification vs `d3ddafb4`

**Equal Collaborators:** **Lasse (`Maxrio9` / `@lasse_ai`)** & **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**

Date: 2026-12-07

## Verdict: **PASS (KEEP)**

Full Tier-3 `--profile qualify` validation on NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB, `sm_120a`, **stock `600 W` clocks**, `3,090 MHz` max, no clock or power limit overrides) comparing candidate **B** (`qwen4-nvfp4-pro6000` @ `5cb0ac3ffa3de52cf4789dd73120efe8b4443792`: `hc_fused_batched=1` + `dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32` + 5 host-only M-RoPE / `slot_read` fixes) against control **A** (previous public pin `d3ddafb4cd75557d9fc17e2e5bcd7a6ae67aae3c`) on Pack B-Q6K (`abb82cb5…`).

## Setup & Provenance

| Field | Value |
|---|---|
| Control engine (A) | `d3ddafb4cd75557d9fc17e2e5bcd7a6ae67aae3c` (`basalt` SHA-256 `da5c42be9a46b324c674f699b7b135e9479c4337343e4c001f6a5e2788ec4f98`, `188,903,288` B); DF2 `--exp a3b_down_stream_min=65,df2_max_t=8,q80p_2048=0`, Plain `--spec 0` |
| Candidate engine (B) | `5cb0ac3ffa3de52cf4789dd73120efe8b4443792` (`basalt` SHA-256 `86a1227eb92b60c7a261b67b3b42366e035ff4b3fd242e062d3aa3dc0598e5c2`, `190,614,656` B; `basalt-vision` SHA-256 `366ea3db9e34e253667e298efe0b56fe289c10994b409032c0f55ad9faf7f542`, `1,384,976` B) |
| Candidate flags (B) | DF2: `--exp a3b_down_stream_min=65,df2_max_t=8,q80p_2048=0,hc_fused_batched=1,dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32`; Plain: `--spec 0 --exp hc_fused_batched=1,dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32` |
| Pack | `Qwen4-35B-A3B-NVFP4.basalt` (Pack B-Q6K, bundled `dflash2-nvfp4`), SHA-256 `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48`, `46,176,596,756` B |
| Expert profile | `configs/profiles/qwen4exp-40x256.prof`, SHA-256 `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a`, `40,980` B |
| Clocks & power | **Stock `600 W` / `3,090 MHz` max** (`0 MHz` OC offset, no clock locks). Speed legs: active-median SM clock `2,617–2,647 MHz`, active-median power `530.8–539.7 W`, peak power `591.7–607.4 W`, max temp `74–75 °C`, peak VRAM `31,940–35,150 MiB` (`--max-running 64 --resident-experts`) |

## Gate Summary

- **Gate 1 (`ptxas -v` + Unit Test):** **PASS** — **0 B stack / 0 B spill stores / 0 B spill loads** across all kernels in `hc_fused.cu` (19 kernels, 10–254 regs) and `dense_tc.cu` (64 kernels, 22–128 regs). `ctest -R "^qwen4exp_slot_read_test$"` **1/1 PASSED (`0.00 sec`)**.
- **Gate 2 (Exact Greedy Parity vs `d3ddafb4`, 36 rows / 704 tokens/arm-mode across `prose`, `code`, `conv`, `structured`, `c=1` + `c=32`):** **PASS**
  - `--spec 0` (`B == A`): **36/36 rows, 704/704 tokens exact match** (`0` diverged).
  - `--spec 8` (`B == A`, bundled DFlash2): **36/36 rows, 704/704 tokens exact match** (`0` diverged).
  - Self-consistency (`B.spec8 == B.spec0` and `A.spec8 == A.spec0`): **36/36 rows, 704/704 tokens exact match** (`0` diverged).
- **Gate 3 (DF2 Cold ABBA + Plain + 16K/64K/127K Retrieval + 32K `c=8` 360 s Soak):** **PASS**
  - **DF2 `c=1`:** zero regressions outside spread (`prose -0.89%`, `code -0.03%`, `conv -0.24%`, all `overlap`; `structured +0.21%` `above`; `prose c=1 E2E` `A=261.94±21.81` vs `B=246.83±0.35`, `z=-0.98`, `overlap`, matching `A2=246.52`).
  - **DF2 `c=8..64`:** **4/4 workloads separated `above`** at every concurrency level: `+11.19%..+18.00%` (`c=8`), `+17.85%..+21.97%` (`c=16`), `+14.80%..+17.68%` (`c=32`), `+15.78%..+17.45%` (`c=64`) per-stream decode, with `+2.42%..+5.41%` E2E gains at `c=16..64`.
  - **Plain (`--spec 0`):** neutral at `c=1/8` (`-0.11%..+0.45%`), `+1.37%..+2.50%` at `c=16`, `+12.67%..+13.09%` at `c=32`, `+12.70%..+17.49%` at `c=64`.
  - **Retrieval (16K / 64K / 127K):** `A` **18/18** needles, `B` **18/18** needles, `0` loops, **6/6 exact reply parity (`A == B`)**.
  - **Concurrent Soak (`c=8`, 32K, 360 s):** **221 ok / 0 errors**, **663/663 needles**, `0` loops, median TTFT `1.531 s`, aggregate decode thirds `[86.25, 92.05, 91.19]` tok/s, drift **`-0.93%`**, `server_alive_after: true`.
- **Gate 4 (8-Slot `ctx=131072` Image+Text Repro):** Covered by direct ancestor `27d7d9038` ([receipt](../sm120-rc2-mrope-slotread-27d7d9038-20261207/RESULTS.md): `26/26` HTTP 200, `0` errors in `--vision dynamic` and `--vision cpu`; the 5 commits between `27d7d9038` and `5cb0ac3f` touch only `hc_fused.cu`, `dense_tc.cu`, `dense_tc_mtile_plan.hpp`, `CMakeLists.txt`, and kernel unit tests).

## Stage 1: Bundled DFlash2 Cold ABBA (`A1 B1 B2 A2`, 8K, `max_tokens=256`, `--max-running 64 --resident-experts`)

`prose`, `code`, `conv`, and `structured` reported separately (no composite headline).

| Workload | `c` | Stream A mean±sd (tok/s) | Stream B mean±sd (tok/s) | Stream Δ | Sep | E2E A mean±sd (tok/s) | E2E B mean±sd (tok/s) | E2E Δ | Sep |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| prose | 1 | 481.81±2.06 | 477.52±4.71 | -0.89% | overlap | 261.94±21.81 | 246.83±0.35 | -5.77% | overlap |
| code | 1 | 480.43±0.77 | 480.30±0.10 | -0.03% | overlap | 274.90±2.21 | 273.85±0.21 | -0.38% | overlap |
| conv | 1 | 463.75±0.28 | 462.62±3.04 | -0.24% | overlap | 268.24±1.16 | 267.80±1.17 | -0.16% | overlap |
| structured | 1 | 533.57±0.13 | 534.68±0.75 | +0.21% | above | 290.83±1.60 | 285.71±6.89 | -1.76% | overlap |
| prose | 8 | 135.95±4.86 | 160.42±7.25 | **+18.00%** | **above** | 401.38±3.41 | 418.00±2.94 | **+4.14%** | **above** |
| code | 8 | 142.51±1.16 | 158.45±2.43 | **+11.19%** | **above** | 414.08±1.50 | 420.14±8.08 | +1.46% | overlap |
| conv | 8 | 145.50±2.03 | 163.87±0.49 | **+12.63%** | **above** | 414.42±1.41 | 422.19±8.47 | +1.87% | overlap |
| structured | 8 | 152.36±8.65 | 177.80±0.39 | **+16.70%** | **above** | 417.04±7.57 | 439.60±0.42 | **+5.41%** | **above** |
| prose | 16 | 88.73±3.21 | 108.22±1.11 | **+21.97%** | **above** | 443.67±7.88 | 462.93±0.68 | **+4.34%** | **above** |
| code | 16 | 90.37±0.33 | 106.50±0.56 | **+17.85%** | **above** | 445.06±9.67 | 464.50±5.54 | **+4.37%** | **above** |
| conv | 16 | 90.33±3.13 | 108.70±1.48 | **+20.34%** | **above** | 447.89±6.72 | 463.27±1.17 | **+3.43%** | **above** |
| structured | 16 | 94.77±1.12 | 112.28±0.21 | **+18.48%** | **above** | 450.90±2.20 | 474.10±2.33 | **+5.15%** | **above** |
| prose | 32 | 62.30±0.32 | 72.11±0.91 | **+15.75%** | **above** | 491.88±4.76 | 507.56±1.80 | **+3.19%** | **above** |
| code | 32 | 60.22±0.15 | 70.63±0.14 | **+17.29%** | **above** | 487.06±4.05 | 505.12±0.11 | **+3.71%** | **above** |
| conv | 32 | 60.56±0.25 | 69.52±2.62 | **+14.80%** | **above** | 487.21±0.68 | 499.01±4.57 | **+2.42%** | **above** |
| structured | 32 | 58.50±1.36 | 68.84±1.29 | **+17.68%** | **above** | 484.56±2.18 | 499.38±2.60 | **+3.06%** | **above** |
| prose | 64 | 37.19±0.06 | 43.48±0.21 | **+16.91%** | **above** | 515.62±2.64 | 532.29±0.49 | **+3.23%** | **above** |
| code | 64 | 37.40±0.00 | 43.85±0.08 | **+17.25%** | **above** | 513.99±1.05 | 532.93±0.05 | **+3.68%** | **above** |
| conv | 64 | 37.53±0.04 | 44.08±0.06 | **+17.45%** | **above** | 513.88±0.94 | 531.25±2.18 | **+3.38%** | **above** |
| structured | 64 | 37.20±0.04 | 43.07±0.61 | **+15.78%** | **above** | 513.07±0.23 | 528.30±1.40 | **+2.97%** | **above** |

## Stage 2: Plain (`--spec 0`) Pass (8K, `max_tokens=256`, `--max-running 64 --resident-experts`)

| Workload | `c` | Stream A (tok/s) | Stream B (tok/s) | Stream Δ | E2E A (tok/s) | E2E B (tok/s) | E2E Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| prose | 1 | 355.25 | 356.02 | +0.22% | 210.83 | 209.70 | -0.54% |
| code | 1 | 355.02 | 355.59 | +0.16% | 229.33 | 229.42 | +0.04% |
| conv | 1 | 355.00 | 356.26 | +0.35% | 229.02 | 228.99 | -0.01% |
| structured | 1 | 354.89 | 355.31 | +0.12% | 229.50 | 229.27 | -0.10% |
| prose | 8 | 152.69 | 153.38 | +0.45% | 432.38 | 431.96 | -0.10% |
| code | 8 | 162.50 | 162.32 | -0.11% | 436.58 | 438.37 | +0.41% |
| conv | 8 | 167.17 | 167.34 | +0.10% | 443.36 | 444.22 | +0.19% |
| structured | 8 | 167.17 | 167.05 | -0.07% | 443.97 | 445.50 | +0.34% |
| prose | 16 | 103.08 | 105.66 | **+2.50%** | 477.02 | 481.28 | +0.89% |
| code | 16 | 108.33 | 110.66 | **+2.15%** | 476.97 | 485.97 | +1.89% |
| conv | 16 | 109.40 | 110.97 | **+1.44%** | 482.06 | 483.63 | +0.33% |
| structured | 16 | 105.37 | 106.81 | **+1.37%** | 477.21 | 478.71 | +0.31% |
| prose | 32 | 64.57 | 72.75 | **+12.67%** | 501.54 | 514.12 | **+2.51%** |
| code | 32 | 67.14 | 75.87 | **+13.00%** | 510.52 | 524.70 | **+2.78%** |
| conv | 32 | 66.98 | 75.75 | **+13.09%** | 509.00 | 523.01 | **+2.75%** |
| structured | 32 | 65.29 | 73.70 | **+12.88%** | 500.18 | 511.80 | **+2.32%** |
| prose | 64 | 36.36 | 42.20 | **+16.06%** | 519.90 | 534.53 | **+2.81%** |
| code | 64 | 37.25 | 41.98 | **+12.70%** | 522.75 | 532.84 | **+1.93%** |
| conv | 64 | 37.48 | 44.03 | **+17.48%** | 521.16 | 537.05 | **+3.05%** |
| structured | 64 | 36.83 | 43.27 | **+17.49%** | 518.47 | 537.24 | **+3.62%** |
