# `DGX Spark #1` (`sm_121` GB10) Tier-3 Qualification: `#1263` GB10 Champion `40b560297b`

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal Collaborators:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)
**Date:** 2026-12-04
**Hardware:** `DGX Spark #1` (NVIDIA GB10 DGX Spark, `sm_121`, 121 GiB unified memory, 2,200 MHz GPU clock limit (`nvidia-smi -lgc`)), every arm under `memguard.sh` with a 2.5 GiB soft floor, 4 s hold and 1.0 GiB hard floor. No guard kills.
**Model:** `Qwen4-35B-A3B-NVFP4.basalt`. Candidate drafter: `RadixArk/Qwen4-35B-A3B-Dflash2`.
**Candidate (B/C/D/S):** `40b560297b5a9730c86497d266a8801aacdb2d17`, binary SHA-256 `c49e264cf72664353b7ff67cfc2bfe872952ae316a96708971ae1e41554fe6ee`, flags `--spec 8 --dflash2 <DF2> --ple-io mapped --exp q80p_2048=1[,df2_max_t=N]`
**Baseline (A):** upstream `#1263` `af7153c7a74427d1bcf4e1987166cdaafa551a76`, binary SHA-256 `c15f63c5a4f89f2073c8f46f3f7ad3aafb53f44f0cc0445aac4f02fa40b1e128`, flags `--spec 8 --ple-io ram` (MTP)
**Common server flags:** `--expert-cache 10240 --expert-profile qwen4exp-40x256.prof --vram-elastic --adapt-swaps 0 --peer-adapt-swaps 0 --prompt-cache 0 --answer-room 0`
**Harness:** `speed_receipt.py` calibrated prompts, workloads code/prose/structured, 3 reps, `max_tokens=400`, temperature 0.

## Verdict: **TIER-3 PASS: `40b560297b` qualified as the GB10 `sm_121` champion**

- In the cold ABBA sequence (A1 B1 B2 A2 C1 B3 C2, then D1), the candidate beats `af7153c7` at c=1, c=4 and c=8. The B arms are tight (≤0.4% c=1 stream spread).
- The candidate matches 1536/1536 greedy token IDs against `af7153c7 --spec 0` in both the default and `df2_max_t=40` configs.
- 32K (c=1 and c=4) and 128K (c=1) run clean, with ≥56.9 GiB MemAvailable at the low point.
- **`df2_max_t`:** the engine default is already 40 (`src/models/qwen4exp/serve/verify.cpp:170`), so the C arms repeat B and act as an A/A noise check. The explicit `df2_max_t=8` arm D1 is within noise of the default at every concurrency. **Keep the default.**

## 1. 8K cold ABBA (`--max-running 8 --max-context 8848`)

Each cell is the mean of per-arm medians; the per-arm median is taken across the 3 workloads. "Stream" is per-request decode tok/s and "Agg" is end-to-end aggregate tok/s.

| Arm group | c=1 stream / agg | c=4 stream / agg | c=8 stream / agg | c=1 TTFT / prefill |
|---|---:|---:|---:|---:|
| A `af7153c7` (A1, A2) | 80.39 / 55.75 | 39.06 / 84.52 | 28.30 / 101.29 | 2.21 s / 3714 tok/s |
| B `40b560297b` default (B1, B2, B3) | **93.45 / 61.81** | **46.75 / 91.63** | **29.06 / 102.62** | 2.20 s / 3729 tok/s |
| C `40b560297b` `df2_max_t=40` (C1, C2) | 95.93 / 62.93 | 46.13 / 90.84 | 29.07 / 102.54 | 2.20 s / 3737 tok/s |
| D `40b560297b` `df2_max_t=8` (D1, single pass) | 98.95 / 64.09 | 47.47 / 92.28 | 29.01 / 102.44 | 2.21 s / 3722 tok/s |
| **B vs A** | **+16.25% / +10.87%** | **+19.69% / +8.41%** | **+2.69% / +1.31%** | ≈0 |

Per-arm values:

| Arm | c=1 stream / agg | c=4 stream / agg | c=8 stream / agg |
|---|---:|---:|---:|
| A1 | 79.15 / 55.14 | 38.52 / 84.23 | 28.34 / 101.39 |
| B1 | 93.26 / 61.61 | 46.73 / 91.90 | 28.92 / 102.50 |
| B2 | 93.63 / 61.90 | 46.67 / 91.38 | 29.19 / 102.91 |
| A2 | 81.62 / 56.36 | 39.61 / 84.81 | 28.26 / 101.19 |
| C1 | 100.38 / 64.90 | 44.54 / 90.03 | 29.11 / 102.59 |
| B3 | 93.47 / 61.92 | 46.84 / 91.62 | 29.08 / 102.45 |
| C2 | 91.48 / 60.95 | 47.72 / 91.65 | 29.04 / 102.49 |
| D1 | 98.95 / 64.09 | 47.47 / 92.28 | 29.01 / 102.44 |

**A-drift (A2 vs A1):** c=1 +3.12% stream / +2.21% agg; c=4 +2.83% / +0.69%; c=8 −0.28% / −0.20%. The c=1/c=4 drift is above 2%, but it is about 5x smaller than the B-vs-A gap and goes in the direction that would shrink that gap. The B arms bracket A2 with a spread of 0.4% or less (c=1 stream 93.26 to 93.63).

### Step rates (verify windows/s; c=1 uses the server's tok/s ÷ dl, c≥4 uses the engine's batched windows)

| Group | c=1 step rate (dl, accept%) | c=4 engine step rate (window ms, rows, kept/slot) | c=8 engine step rate (window ms, rows, kept/slot) |
|---|---:|---:|---:|
| A (MTP) | 43.6 (1.82) | 40.2 (24.9 ms, 3.98, 1.00) | 28.6 (34.9 ms, 7.96, 1.00) |
| B (DFlash2, t=40) | 38.3 (2.43, ~36%) | 23.8 (≈41–43 ms, ≈14 rows, ≈2.3) | 29.2 (≈34.2 ms, 8.0, 1.00) |
| C (t=40 explicit) | 38.1 (2.53) | 24.4 | 29.2 |
| D1 (t=8) | 38.5 (2.49, 38.3%) | 34.2 (29.2 ms, 7.96, 1.68) | 29.3 (34.1 ms, 8.0, 1.00) |

- At c=1, the candidate's DFlash2 windows are 12% slower than A's MTP windows, but each keeps 2.4–2.5 tokens versus 1.8. The net gain is +16% stream.
- At c=8, both commits run single-token batched windows (8 rows, 1.0 kept per slot). The +1.3% c=8 aggregate gain therefore comes from per-window cost (34.2 ms vs 34.9 ms), not from speculation.
- At c=4, `df2_max_t=8` caps windows at 8 rows: 29 ms per window and 1.68 kept, versus 14 rows, 41 ms and 2.3 kept at t=40. The resulting aggregate is the same within noise (+0.7%, single pass).

### `df2_max_t` deltas vs the B default (t=40)

| Comparison | c=1 stream | c=1 step rate | c=4 agg | c=8 agg |
|---|---:|---:|---:|---:|
| C (explicit t=40, same config as B) | +2.65% (C1 100.38 / C2 91.48, set by dl 2.60 vs 2.46) | −0.5% | −0.86% | −0.08% |
| D1 (t=8, single pass) | +5.9% (dl 2.49) | +0.5% | +0.71% | −0.18% |

The c=1 receipt moves with accepted tokens per window and not with step rate. C1 and C2 run an identical config yet differ by 9.7%. Judge c=1 by step rate: the t=8 and t=40 step rates agree within 0.5%.

## 2. Tier-1 parity (`parity_df2maxt40/parity_report.json`)

Greedy integer token IDs, 3 prompts (conv/struct/prose) × 512 tokens:

| Comparison | Matched |
|---|---:|
| `40b560297b --deterministic-parity` default vs `af7153c7 --spec 0` | **1536/1536 PASS** |
| `40b560297b` `df2_max_t=40` vs `af7153c7 --spec 0` | **1536/1536 PASS** |
| `df2_max_t=40` vs candidate default | **1536/1536 PASS** |

## 3. Context scaling (candidate, default config)

| Cell | Prompt tok | Stream tok/s | Agg tok/s | TTFT | Prefill (receipt / server) | Step rate (dl, acc) | Min MemAvailable | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K c=1 (B mean) | 8198–8219 | 93.45 | 61.81 | 2.20 s | 3729 / ~3777 tok/s | 38.3 (2.43) | 67.5 GiB | n/a (8K harness records 0.21 GiB launcher RSS) |
| 32K c=1 (`--max-context 34816 --max-running 4`) | 32790–32833 | 95.14 | 32.54 | 8.08 s | 4062 / 4075 tok/s | 38.2 (2.43, 36.9%) | 61.8 GiB | 52.95 GiB |
| 32K c=4 | same | 47.04 | 39.06 | 32.30 s | 1017 (per request) / 4076 tok/s | engine 24.7 w/s, 216.9 tok/s | 61.8 GiB | 52.95 GiB |
| 128K c=1 (`--max-context 135168 --max-running 1`) | 131060–131104 | 90.75 | 9.96 | 35.74 s | 3669 / 3671 tok/s | 36.8 (2.57, 37.3%) | **56.9 GiB** | **57.78 GiB** |

- Decode stays almost flat with context: the step rate falls 3.9% from 8K to 128K (38.3 to 36.8 windows/s).
- Prefill peaks at 32K (~4.07K tok/s) and is 3.67K tok/s at 128K.
- All 9 timed 128K requests were valid, and the per-request decode range was 82.4–108.7 tok/s, tracking dl 2.2–3.0.
- 128K leaves 56.9 GiB headroom on the 121 GiB box.

## Files

- `analysis_8k.json`, `analysis_32k.json`, `analysis_128k.json`: `analyze.py` output (per-cell medians, server step rates, engine batched-window stats)
- `<arm>/receipt.json`, `launch.json`, `rc`, `*.guard.log`, `*.min_kib`, `peak_rss_kib`, `*.preflight`, `stock-preflight.txt`: per-arm receipts and guard evidence
- `parity_df2maxt40/parity_report.json`: Tier-1 token-ID parity
- `abba.sh`, `scale.sh`, `d.sh`, `arm.sh`, `arm2.sh`, `run_arm*.py`, `run_parity.py`, `speed_receipt.py`, `analyze.py`, `show.sh`: exact harness
- `abba.log`, `scale.log`, `d.log`: run timelines (ABBA 13:07–14:10, parity 14:10–14:11, S32K 14:11–14:20, S128K 14:21–14:30, D1 14:30–14:39 CET)
- `raw-logs.tar.gz` (not published): server/bench logs, telemetry, parity stderr and token IDs. Cumulative `engine.log` files are kept on `gb10-n1:<work>/qwen4-work/runs/rebase-1263-tier3/`.

## Caveats

- D1 (`df2_max_t=8`) is a single pass, appended after the ABBA block. It is not bracketed.
- The A arms use the MTP drafter with `--ple-io ram` (upstream config). B vs A is a full-recipe comparison, not a same-drafter one.
- There is no quality evaluation beyond token-ID parity.

Equal collaborators: Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).
