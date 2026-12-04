# RTX PRO 6000 Blackwell 96 GB (`sm_120`) — Tier-3 Cold ABBA Champion `4849207c8c` (`wave6-full`), 2026-12-04

**Equal Collaborators:** **Lasse (`Maxrio9` / `@lasse_ai`)** & **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**

## Summary

**Outcome: PROMOTED (`qwen4-nvfp4-pro6000` @ `4849207c8c87c6ea02cdc9becf9b659561848569`)**

In a cold matched A/B/B/A bracket on **NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (`sm_120`, stock clocks)** using calibrated 8,192-token prompts (`code`, `prose`, `structured`, 3 reps per cell, 400 completion tokens, `temp=0.0`), the `wave6-full` build (`4849207c8c87c6ea02cdc9becf9b659561848569`) beats pinned control `86e1b56dcb` across every concurrency metric while preserving **100% bit-exact greedy token-ID parity**:

| Metric (Calibrated 8,192-tok Cold ABBA) | Control `86e1b56dcb` (A1/A2 mean) | Champion `4849207c8c` (B1/B2 mean) | Delta |
|---|---:|---:|---:|
| **`c=1` stream decode** | 326.20 tok/s | **335.91 tok/s** | **+2.98%** |
| **`c=8` E2E aggregate** (incl. prefill) | 391.24 tok/s | **405.40 tok/s** | **+3.62%** |
| **`c=8` pure decode aggregate** (`8 × stream`) | 669.09 tok/s | **712.33 tok/s** | **+6.46%** |
| **`c=1` prefill** | 19,424 tok/s | **19,497 tok/s** | +0.38% |
| **Peak VRAM** | 22,214 MiB (`21.7 GiB`) | **22,244 MiB (`21.7 GiB`)** | — |
| **Greedy Parity (`temp=0.0`)** | Reference | **`384/384 GREEDY IDENTICAL` (`spec=0` & `spec=8` DFlash2)** | **100% bit-exact** |

> [!NOTE]
> **Measurement calibration note:** These numbers come from the calibrated 8,192-token cold ABBA harness (`8,208` code / `8,198` prose / `8,219` structured input tokens, `--prompt-cache 0`, `--answer-room 0`, 3 reps per cell). They are not directly comparable to the earlier uncalibrated Wave-3 screening measurement (`387.86 tok/s`).

## Per-Workload Breakdown (ABBA Means)

| Workload | Prompt Tokens | `c=1` Control | `c=1` `4849207c8c` | `c=8` E2E Control | `c=8` E2E `4849207c8c` | `c=8` Decode Control | `c=8` Decode `4849207c8c` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `code` | 8,208 | 318.77 | **324.02** (+1.65%) | 383.56 | **400.51** (+4.42%) | 638.44 | **691.28** (+8.28%) |
| `prose` | 8,198 | 325.72 | **331.31** (+1.72%) | 396.02 | **409.38** (+3.37%) | 684.32 | **729.16** (+6.55%) |
| `structured` | 8,219 | 334.11 | **352.41** (+5.48%) | 394.14 | **406.30** (+3.09%) | 684.52 | **716.56** (+4.68%) |
| **Mean** | **8,208** | **326.20** | **335.91 (+2.98%)** | **391.24** | **405.40 (+3.62%)** | **669.09** | **712.33 (+6.46%)** |

## Per-Leg Cold ABBA Bracket

| Leg | Commit | `c=1` Mean (tok/s) | `c=8` E2E Agg Mean (tok/s) | `c=8` Pure Decode Agg Mean (tok/s) | Peak VRAM |
|---|---|---:|---:|---:|---:|
| **A1** | `86e1b56dcb` | 329.70 | 392.43 | 663.79 | 22,098 MiB |
| **B1** | `4849207c8c` | 320.77 | 407.78 | 717.81 | 22,096 MiB |
| **B2** | `4849207c8c` | 351.06 | 403.01 | 706.85 | 22,244 MiB |
| **A2** | `86e1b56dcb` | 322.70 | 390.06 | 674.40 | 22,214 MiB |

Both candidate legs (`B1` and `B2`) beat both flanking control legs (`A1` and `A2`) on `c=8` E2E aggregate (`407.78` / `403.01` vs `392.43` / `390.06`) and `c=8` pure decode aggregate (`717.81` / `706.85` vs `663.79` / `674.40`).

## Bit-Exact Greedy Parity

Verified prior to the timed ABBA bracket (`parity_summary.json`):

| Parity Check | Requests × Tokens | Result |
|---|---:|---|
| `4849207c8c` vs `86e1b56d` (`--spec 0`, plain) | 3 × 128 (`384` tokens) | **`384/384 GREEDY IDENTICAL`** (bit-exact) |
| `4849207c8c` vs `86e1b56d` (`--spec 8`, DFlash2) | 3 × 128 (`384` tokens) | **`384/384 GREEDY IDENTICAL`** (bit-exact) |

## Hardware & Protocol

- **GPU:** NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (`sm_120`, stock factory clocks, `0 MHz` OC offsets, `600 W` default power limit)
- **Public Engine:** [`Maxrio9/basalt`](https://github.com/Maxrio9/basalt) branch [`qwen4-nvfp4-pro6000`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4-pro6000) @ [`4849207c8c87c6ea02cdc9becf9b659561848569`](https://github.com/Maxrio9/basalt/commit/4849207c8c87c6ea02cdc9becf9b659561848569)
- **Model & Drafter:** `RadixArk/Qwen4-35B-A3B-NVFP4` (`.basalt` pack) + `RadixArk/Qwen4-35B-A3B-Dflash2` (`--spec 8`)
- **Server Placement:** Full residency (`10,240/10,240` experts on GPU), `--kv fp16`, `--ple-io ram`, `--max-context 131072`, `--max-running 8`, `--adapt-swaps 0`, `--peer-adapt-swaps 0`, `--prompt-cache 0`, `--answer-room 0`
- **Artifacts in this directory:**
  - `abba_summary.json` — aggregated A/B/B/A bracket summary & deltas
  - `parity_summary.json` — `spec=0` and `spec=8` DFlash2 greedy parity results
  - `A1_ctrl_86e1b56d.receipt.json`, `A2_ctrl_86e1b56d.receipt.json` — sanitized control leg receipts
  - `B1_wave6_4849207c8c.receipt.json`, `B2_wave6_4849207c8c.receipt.json` — sanitized candidate leg receipts
