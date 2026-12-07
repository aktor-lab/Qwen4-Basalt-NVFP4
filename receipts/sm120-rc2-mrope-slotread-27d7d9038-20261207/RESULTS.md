# Unified RC2 + 5 Host-Only M-RoPE / `slot_read` Fixes (`27d7d9038` on `d3ddafb4`) — `sm_120` Verification

**Equal Collaborators:** **Lasse (`Maxrio9` / `@lasse_ai`)** & **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**

Date: 2026-12-07

## Verdict: **PASS (KEEP)**

Verification of `qwen4-nvfp4` candidate `27d7d90383c350ab598746ae51d5883fa499289a` (5 host-only C++ / unit-test commits on Unified RC2 `d3ddafb4cd75557d9fc17e2e5bcd7a6ae67aae3c`, zero `.cu`/`.cuh` kernel edits) on NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB, `sm_120a`, stock `600 W` clocks, `3,090 MHz` max, no clock or power limit overrides).

## Setup & Provenance

| Field | Value |
|---|---|
| Control engine (A) | `d3ddafb4cd75557d9fc17e2e5bcd7a6ae67aae3c` (`basalt` SHA-256 `da5c42be9a46b324c674f699b7b135e9479c4337343e4c001f6a5e2788ec4f98`, `188,903,288` B) |
| Candidate engine (B) | `27d7d90383c350ab598746ae51d5883fa499289a` (`basalt` SHA-256 `8e93d0a6bebbb8dfb2e7312db5e181a549904800a0e94094505c686be5863c21`, `188,903,344` B; `basalt-vision` SHA-256 `b82dfd049ac2c6eb0354a52a9782ced58500bb88c6723e246aa5e5eff9d2f062`, `1,384,976` B) |
| Pack | `Qwen4-35B-A3B-NVFP4.basalt` (Pack B-Q6K, bundled vision/mmproj + `dflash2-nvfp4`), SHA-256 `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48`, `46,176,596,756` B |
| Expert profile | `configs/profiles/qwen4exp-40x256.prof`, SHA-256 `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a`, `40,980` B |
| Toolchain | CUDA `13.1.115`, GCC `15.2.0`, CMake `4.2.3`, `-DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON` (`sm_120a`) |
| Clocks & power | Stock `600 W` / `3,090 MHz` max (`0 MHz` OC offset, no clock locks). ABBA active-median SM clock `2,625–2,670 MHz`, active-median power `522.3–532.8 W`, peak power `577.6–589.7 W`, max temp `68–75 °C`, peak VRAM `34,822–34,856 MiB` (`--max-running 64`) |

## Gate Summary

- **Gate 1 (Build + Unit Test):** **PASS** — `ctest -R qwen4exp_slot_read_test` **1/1 PASSED (`0.00 sec`)**.
- **Gate 2 (Exact Greedy Parity, `prose` / `code` / `conv` / `structured`, `--max-running 64`, 640 tokens/arm-mode):** **PASS**
  - `--spec 0` (`B` vs `A`): **20/20 rows, 640/640 tokens exact match** (`3,348/3,348` chars, `0` diverged).
  - `--spec 8` (`B` vs `A`, bundled DFlash2): **20/20 rows, 640/640 tokens exact match** (`3,348/3,348` chars, `0` diverged).
  - Self-consistency (`B.spec8 == B.spec0` and `A.spec8 == A.spec0`): **20/20 rows, 640/640 tokens exact match** (`0` diverged).
- **Gate 3 (Speed-Neutral Cold ABBA, `n=4` fresh legs/arm, `A1 B1 B2 A2 A3 B3 B4 A4`, 8K prompts, 160 tok, greedy, bundled DFlash2):** **PASS (speed-neutral)** — all 9/9 per-stream decode cells overlap (`-1.88%` to `+0.35%`, `|z| <= 2.36`) and all 9/9 E2E cells overlap (`-1.64%` to `+0.18%`, `|z| <= 1.20`).
- **Gate 4 (8-Slot `ctx=131072` Image+Text Repro, 26 requests across 4 phases):** **PASS** — `27d7d9038` passed **26/26 HTTP 200** with **0** errors in both `--vision dynamic` and `--vision cpu`, while control `d3ddafb4` reproduced the illegal memory access crash verbatim (`18/26 HTTP 200`, `9` `never rang`, engine exit 1).

## Gate 3: Speed-Neutral Cold ABBA (`n=4` legs/arm, 8K, 160 tok, `--max-running 64`)

| Workload | `c` | Stream A (tok/s) | Stream B (tok/s) | Stream Δ | `z` | Sep | E2E A (tok/s) | E2E B (tok/s) | E2E Δ | `z` | Sep |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| prose | 1 | 601.28±4.59 | 603.36±1.28 | +0.35% | 0.87 | overlap | 228.23±5.62 | 224.48±2.75 | -1.64% | -1.20 | overlap |
| prose | 8 | 149.12±0.93 | 147.36±2.45 | -1.18% | -1.34 | overlap | 298.47±2.47 | 297.22±2.94 | -0.42% | -0.65 | overlap |
| prose | 64 | 37.06±0.69 | 36.95±0.62 | -0.30% | -0.24 | overlap | 350.95±1.74 | 350.61±2.00 | -0.10% | -0.26 | overlap |
| code | 1 | 473.97±1.38 | 465.06±21.35 | -1.88% | -0.83 | overlap | 217.55±0.91 | 215.28±5.14 | -1.04% | -0.87 | overlap |
| code | 8 | 146.10±0.87 | 144.34±3.62 | -1.20% | -0.95 | overlap | 298.58±4.02 | 299.13±3.25 | +0.18% | 0.21 | overlap |
| code | 64 | 38.14±0.10 | 38.02±0.37 | -0.31% | -0.63 | overlap | 353.19±1.84 | 352.53±1.27 | -0.19% | -0.59 | overlap |
| conv | 1 | 474.27±1.08 | 473.48±0.82 | -0.17% | -1.17 | overlap | 216.52±1.21 | 215.76±0.59 | -0.35% | -1.13 | overlap |
| conv | 8 | 145.34±2.91 | 144.69±3.08 | -0.45% | -0.31 | overlap | 300.79±2.21 | 300.39±1.60 | -0.13% | -0.29 | overlap |
| conv | 64 | 38.18±0.03 | 38.13±0.03 | -0.13% | -2.36 | overlap | 350.25±2.41 | 350.36±0.92 | +0.03% | 0.09 | overlap |

## Gate 4: 8-Slot `ctx=131072` Image+Text Repro

Launch: `--max-context 131072 --max-running 8 --spec 8 --kv int8 --ple-io direct --resident-experts --kv-resident 0 --prompt-cache 0 --expert-profile configs/profiles/qwen4exp-40x256.prof` across 26 requests in 4 phases (solo image, 8-slot image wave, 8-slot mixed image+text wave, solo + 8-slot short tail).

| Arm | Commit | `--vision` | HTTP 200 | `never rang` | Illegal Memory Access | Prompt Loan Error | Server Alive | Result |
|---|---|---|---:|---:|---:|---:|---|---|
| Candidate (`dynamic`) | `27d7d9038` | `dynamic` | **26/26** | **0** | **0** | **0** | Yes | **PASS** |
| Candidate (`cpu`) | `27d7d9038` | `cpu` | **26/26** | **0** | **0** | **0** | Yes | **PASS** |
| Control (`d3ddafb4`) | `d3ddafb4` | `dynamic` | 18/26 | **9** | **9** | 0 | Engine exited (code 1) | **FAIL (reproduced)** |
