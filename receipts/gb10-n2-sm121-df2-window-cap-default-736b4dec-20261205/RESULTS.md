# GB10 (`DGX Spark #2`, `sm_121a`): Default DFlash2 Batch-Window Cap (`kVerifyDmMaxRows = 16`) for `4 <= slots < df2_busy_slots` on Unified RC2 `6278d542` (internal run)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

## Summary

- **Verdict: KEEP / PASS (Tier-1 & Tier-2 Exact Gate PASS; Breakthrough `>= +5%` clean `c=4` win).**
- **Breakthrough at `c=4` (zero extra flags required):** Flipping the earlier run's runtime flag (`df2_c4_cap=16`) into the default `sm_121` scheduler path on top of Unified RC2 `6278d542` delivers:
  - **DecodeBench-matched short prompts (`code`/`prose`, ~80-tok prompt, 400 tok, T=0):** `c=4` E2E aggregate **161.21 -> 170.02 tok/s (+5.46%, cleanly separated above max A; A1 161.87 / A2 160.55, 0.82% spread)** and per-stream **45.27 -> 47.95 tok/s (+5.93%)**. `c=1` (+0.18%), `c=2` (+0.94%), and `c=8` (+0.05%) remain neutral.
  - **Calibrated 8K iterate (`code`/`structured`, 8192-tok prompt, 200 tok, T=0):** `c=4` E2E aggregate **63.10 -> 64.76 tok/s (+2.62%, cleanly separated; 0.13% A-spread)** and per-stream **45.30 -> 48.47 tok/s (+6.99%)**. `c=1` (+0.23%), `c=2` (-0.45%), and `c=8` (+0.40%) remain neutral.
- **Exact Greedy Parity: PASS (`5,632 / 5,632` matched tokens, 100% bit-exact).**
  - Candidate default (NO `df2_c4_cap` flag) vs parent `6278d542 + --exp df2_c4_cap=16`: **2,560 / 2,560 tokens bit-exact** across `c=1,2,4,8`.
  - Candidate `--spec 0` vs parent `6278d542 --spec 0`: **2,560 / 2,560 tokens bit-exact** across `c=1,2,4,8`.
  - Explicit opt-out override (`736b4dec + --exp df2_c4_cap=0`) vs parent `6278d542` default at `c=4`: **512 / 512 tokens bit-exact**.
  - Candidate `c=1` solo DFlash2 vs `--spec 0`: **768 / 768 tokens bit-exact**.
- **Host-only scheduler change (0 `.cu`/`.cuh`/PTX edits):** Branch `neon/sm121-df2-window-cap-default-on-6278d542` in private `private lab engine`, commit `736b4dec48bc79e4ab8f7af3b73dd498aadd1dc1` on parent Unified RC2 `6278d54247f615a6103b7b917b87d6d173cfa13d`.
  - In `QfnSession::round_rows()` (via `src/models/qwen4exp/serve/qfn_round_rows.hpp`), on `BASALT_CUDA_CC == 121`, when `4 <= slots < df2_busy_slots_` and `df2_c4_cap_` is unset (`-1`), cap the DF2 batch window at `std::min(batch_rows(), std::max(slots, dm))` where `dm = ver.dm_rows() > 0 ? ver.dm_rows() : kVerifyDmMaxRows` (mirroring the non-DF2 path).
  - `--exp df2_c4_cap` remains an explicit override (`> 0` applies that cap, `0` disables the `sm_121` default cap, unset/`-1` uses the default). Non-`sm_121` (`sm_120`) default behavior is completely unchanged.
  - Covered by CPU unit tests `qwen4_df2_round_rows_test`, `qwen4_slot_reset_test`, and `model_layering` (**3/3 PASS**).

## Build, Toolchain & Tier-0 `ptxas` Verification

Both parent `6278d542` and candidate `736b4dec` were built with the **identical toolchain** on `DGX Spark #2` (`sm_121a`, `-DBASALT_MODELS=qwen4exp`, `-DCMAKE_CUDA_ARCHITECTURES=121a-real`, `-Xptxas=-v`) via `tools/basalt_build.sh` + `the internal build stager`:

| Arm | Commit | CAS SHA-256 | Toolchain | `ptxas` Kernels | Max SMEM | Spill St / Ld / Stack | Violations |
|---|---|---|---|---:|---:|---|---:|
| Parent (A) | `6278d54247f6` (Unified RC2) | `f9ed871f93ab4a319907612132646487811bea4bf60b4ba9667e36bd7beb8368` | CUDA `13.0.88` / GNU `13.3.0` / `sm_121` | `8,201` | `48,128 B` | `37,036 / 83,128 / 20,472 B` | `762` (pre-existing) |
| Candidate (B) | `736b4dec48bc` (`neon/sm121-df2-window-cap-default-on-6278d542`) | `1e374e56b41fe22447b1186e895cd9f11b8b1c803ddd35579385e32cacb91bf8` | CUDA `13.0.88` / GNU `13.3.0` / `sm_121` | `8,201` | `48,128 B` | `37,036 / 83,128 / 20,472 B` | `762` (**0 new**, 100% identical) |

- `cas_toolchain.check_ab_toolchains`: `status: "match"`, `diffs: []`, `ok: true` (enforced by both `gpu_run.py run` and `fast_gate.py`).
- `compile_stage.py check-ptxas` (without `--allow-zero-kernels`): all `8,201` kernels compiled; `762` violations are 100% pre-existing in parent `6278d542` (`violations_identical: true`, `new_violations: []`, zero CUDA/PTX edits).

## Environment & Launch Contract

- **Host / GPU:** `DGX Spark #2` (`NVIDIA GB10`, 121 GiB unified memory, `sm_121a`, driver `595.99.02`).
- **Model / Drafter:** `Qwen4-35B-A3B-NVFP4.basalt` + `RadixArk--Qwen4-35B-A3B-Dflash2` (`--spec 8`).
- **Server Flags (identical across A1, B1, A2 — zero `df2_c4_cap` override):**
  `serve.server --max-running 32 --max-context 8848 --expert-cache 10240 --expert-profile data/profiles/qwen4exp-40x256.prof --vram-elastic --adapt-swaps 0 --peer-adapt-swaps 0 --prompt-cache 0 --answer-room 0 --kv int8 --ple-io mapped --suffix-draft 0 --spec 8 --dflash2 RadixArk--Qwen4-35B-A3B-Dflash2 --exp a3b_down_stream_min=65,q80p_2048=1`
- **Memory Guard & Swap:** `memguard.sh 2.5 GiB soft / 4s hold / 1.0 GiB hard` on all 3 ABA servers and all 6 parity engines; **0 kills**, **0 swap-out pages (`pswpout` delta = 0)**, peak RSS A1 `51.38 GiB` / B1 `51.24 GiB` / A2 `51.41 GiB`, min `MemAvailable` `65.17–65.34 GiB`.
- **Prefill:** Skipped (decode + concurrency focus).

## Step 1: Exact Greedy Parity (`out/parity/parity_summary.json`, `out/fast_gate_tier1.json`)

Driven via `gpu_run.py run --job-id parity-t1` (262.9 s) using real overlapping `BGEN ... more=1` rounds at `c=2,4,8` (128 tok/slot) plus `c=1` solo (`conv`/`struct`/`prose`, 256 tok each) at `temperature=0, seed=42`:

| Comparison | Scope | Tokens | Result |
|---|---|---:|---|
| `cand_spec0` vs `parent_spec0` | `c=1` (768) + `c=2,4,8` (1,792) | `2,560` | **100% bit-exact** (0 diffs) |
| **`cand_default` (no flag) vs `parent 6278d542 + df2_c4_cap=16`** | `c=1` (768) + `c=2,4,8` (1,792) | `2,560` | **100% bit-exact** (0 diffs) |
| `cand + df2_c4_cap=0` vs `parent 6278d542` default | `c=4` (512) | `512` | **100% bit-exact** (0 diffs) |
| `cand_df2_default` vs `cand_spec0` | `c=1` (768) | `768` | **100% bit-exact** (0 diffs) |

- `fast_gate.py --tier 1 --quality-mode exact --parity-first`: **PASS** (`spec_0: 2,560`, `spec_8: 3,072`, `toolchain_check: match`).

## Step 2: Cold Matched `A -> B -> A` Benchmark (`out/aba_summary.json`, `out/fast_gate_tier2.json`)

Driven via `gpu_run.py run --job-id aba-t2 --profile iterate` (1,026.0 s). Each arm launched a fresh cold server running DecodeBench-matched short prompts (`code,prose`, `c=1,2,4,8`, 400 tok, 2 reps) and calibrated 8K prompts (`--profile iterate`, `code,structured`, `c=1,2,4,8`, 200 tok, 2 reps):

### DecodeBench-Matched Short Prompts (~80 tok prompt, 400 tok, `code`/`prose`, 2 reps)

| `c` | A1 (`6278d542`) | B1 (`736b4dec`) | A2 (`6278d542`) | A Mean | Δ E2E Agg | A Spread | Separated | Per-Stream A -> B (Δ) |
|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| 1 | 112.91 | 112.76 | 112.20 | 112.55 | +0.18% | 0.63% | no | 121.31 -> 121.37 (+0.05%) |
| 2 | 134.08 | 136.40 | 136.17 | 135.12 | +0.94% | 1.55% | yes (noise) | 74.57 -> 75.00 (+0.58%) |
| **4** | 161.87 | **170.02** | 160.55 | 161.21 | **+5.46%** | 0.82% | **yes** | 45.27 -> **47.95 (+5.93%)** |
| 8 | 227.45 | 227.30 | 226.93 | 227.19 | +0.05% | 0.23% | no | 32.13 -> 32.17 (+0.12%) |

### Calibrated 8K Iterate (8,192 tok prompt, 200 tok, `code`/`structured`, 2 reps)

| `c` | A1 (`6278d542`) | B1 (`736b4dec`) | A2 (`6278d542`) | A Mean | Δ E2E Agg | A Spread | Separated | Per-Stream A -> B (Δ) |
|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| 1 | 49.66 | 49.75 | 49.61 | 49.63 | +0.23% | 0.11% | yes (tiny) | 100.06 -> 100.13 (+0.07%) |
| 2 | 56.75 | 56.24 | 56.23 | 56.49 | -0.45% | 0.92% | no | 61.27 -> 54.07\* |
| **4** | 63.06 | **64.76** | 63.15 | 63.10 | **+2.62%** | 0.13% | **yes** | 45.30 -> **48.47 (+6.99%)** |
| 8 | 70.86 | 71.01 | 70.60 | 70.73 | +0.40% | 0.37% | yes (tiny) | 30.99 -> 31.26 (+0.86%) |

\* At `c=2`, `round_rows(2)` takes the exact same uncapped path in A and B (verified bit-exact in parity); per-stream decode in the 8K `c=2` cell is sensitive to staggered 8K prefill TTFT (A1 64.74 vs A2 57.79, matching the earlier run's observation), while E2E aggregate stays within the A1/A2 bracket (`56.75 / 56.24 / 56.23`).

- `fast_gate.py --tier 2 --quality-mode exact --parity-first`: **PASS** (`8k_c1 +0.23%`, `8k_c8 +0.40%`, `spec_0 2,560`, `spec_8 3,072`, `unlocks_abba_sweep: true`, `toolchain_check: match`).

## Files

- `out/tier0_diff.json`, `out/cas_paths.env`: Tier-0 `ptxas` diff & matched CAS toolchain proof.
- `out/parity/{parity_summary,spec0_parity,spec8_parity}.json`, `out/fast_gate_tier1.json`: exact greedy parity & Tier-1 gate.
- `out/aba/{A1_parent,B1_cand,A2_parent}/`: raw `speed_receipt.py` JSONs (`short` + `8k`), `launch.json`, `telemetry.csv`, `memguard.log`, `before/after.{meminfo,vmstat}`, `peak_rss_kib`, `min_memavail_kib`.
- `out/aba_summary.json`, `out/perf_for_gate.json`, `out/fast_gate_tier2.json`: aggregated ABA summary & Tier-2 gate.
- `harness/`: exact reproduction scripts (`parity-62f686.py`, `run_arm-3705ec.py`, `aggregate-076d1d.py`, `parity_t1-0a2f61.sh`, `aba_t2-28a245.sh`).
