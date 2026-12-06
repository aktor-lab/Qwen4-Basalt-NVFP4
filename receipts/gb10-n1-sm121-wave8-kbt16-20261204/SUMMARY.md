# DGX Spark #1 (GB10, sm_121a) — `wave8/ka3b-fp4-dense-kbt16-fix` (`dc18297dd4`, Queue 012)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Verdict: **PASS / COMPLETE** (+4.90% c=1, +1.92% c=4, +1.27% c=8 ABBA Pareto Win)

- **Candidate:** `private lab engine` `wave8/ka3b-fp4-dense-kbt16-fix` @ `dc18297dd43ca91b4c003ceb2140b13c1ab0cb8a` (`sm_121a`, CAS SHA-256 `70b288d940373d5a9a2df55a09a6b0132bbd2d0eb78cfff32d5ca6e96fb2dbd9`)
- **Base:** `86e1b56dcbc184d3ed40f9cf67dc6c6f75a3c7af` (`sm_121a`, SHA-256 `a0698c2bf592966020bb5033b7ee4fd4db4a8ba56f01b237a99be3c4ab70e8ca`)
- **Config:** `Qwen4-35B-A3B-NVFP4.basalt` + `RadixArk--Qwen4-35B-A3B-Dflash2` (`--spec 8 --ple-io ram --answer-room 0 --prompt-cache 0`)

## Gate Results

1. **Tier-0 ptxas (`tier0_ptxas.json`):** **PASS** — `max_smem_bytes = 48128` (`<= 101376` Blackwell 99 KiB ceiling), `0` differential register spills vs base `86e1b56d` (246 vs 246 pre-existing), 22 `fp4_dense` kernels with `0` spills.
2. **Unit Test (`fp4_dense_tma_test.log`):** **PASS** — bitwise match across `M in {8, 16, 48, 64, 300}` for `product` (`add=false/true`), `product_bf16`, `product_add_bf16`, `swiglu+amax`, and `product3` vs `kBT=256`.
3. **Tier-1/2 Parity (`parity_report.json`, 3×512 = 1536 tokens vs `86e1b56d` spec=0):**
   - `dc18297dd4` DFlash2: **1536/1536 PASS** (0 diffs)
   - `dc18297dd4` DFlash2 + `q80p_2048=1`: **1536/1536 PASS** (0 diffs)

## Calibrated 8K ABBA Benchmark (`code, prose, structured`)

| Arm | c=1 stream (agg) | c=1 stp/s (`dl`) | c=1 prefill | c=4 stream (agg) | c=8 stream (agg) |
|---|---:|---:|---:|---:|---:|
| A1 Base `86e1b56d` | 91.65 (60.88) | 39.15 (2.33) | 3706.5 | 37.33 (81.03) | 22.39 (89.80) |
| B1 Cand `dc18297d` | 94.10 (61.97) | 41.37 (2.27) | 3714.2 | 36.85 (81.29) | 23.19 (90.91) |
| B2 Cand `dc18297d` | 94.72 (62.43) | 41.63 (2.27) | 3741.5 | 38.39 (83.26) | 22.93 (90.62) |
| A2 Base `86e1b56d` | 88.36 (59.39) | 40.13 (2.20) | 3711.3 | 36.49 (80.80) | 23.15 (90.54) |
| **Base ABBA Mean** | **90.00 (60.14)** | **39.64 (2.27)** | **3708.9** | **36.91 (80.92)** | **22.77 (90.17)** |
| **Cand ABBA Mean** | **94.41 (62.20)** | **41.50 (2.27)** | **3727.8** | **37.62 (82.28)** | **23.06 (90.77)** |
| **Delta** | **+4.90% (+3.43%)** | **+4.68% (0.00)** | **+0.51%** | **+1.92% (+1.68%)** | **+1.27% (+0.66%)** |

At identical ABBA mean draft length (`dl=2.27`), `dc18297dd4` delivers a clean **+4.68% step-rate / +4.90% c=1 stream** win and positive gains at c=4 and c=8. Orthogonal to PR #1263 (`40b560297b`, 97.51 c=1 / 48.53 c=4 / 29.48 c=8) — cherry-picking onto `40b560297b` projects **102+ tok/s c=1** on GB10 without c=4/c=8 regression.
