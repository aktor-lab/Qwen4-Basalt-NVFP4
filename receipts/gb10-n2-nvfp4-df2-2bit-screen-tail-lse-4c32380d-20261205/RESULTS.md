# GB10 (`DGX Spark #2`, `sm_121a`): NVFP4 DFlash2 2-Bit Draft Head Screen Approximate Tile `tail_lse` Fix (`4c32380d`, `--exp df2_nvfp4_head_screen=1` vs `=0`, internal run)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal collaborators:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Verdict: KEEP (PASS across Tier-0 `ptxas`, CTest, Tier-1/2 `fast_gate` `5,632/5,632` exact greedy token-ID parity, and cold 8K `c=1,8` ABBA. Computing approximate per-tile `part_lse` inside `q4df2_screen_score_cols_kernel` and exact-runner-up-swapped `tail_lse` in `q4df2_screen_top16_kernel` completely eliminated the `+10.4%` over-drafting from `02399f7b` (`1,401 → 1,267.5` drafts offered, matching `screen=0`'s `1,270`; accept rate `33.83% → 37.20%` vs `screen=0` `37.12%`), unlocking a clean `+3.02%` `c=1` decode win (`98.54 → 101.52 tok/s`, engine `97.95 → 100.97 tok/s`, `-0.757 ms/win`) alongside `-124.30 MiB` drafter VRAM / `-138.8 MiB` Peak RSS / `+213.0 MiB` Min `MemAvailable` and flat `c=8` E2E `-0.16%`).**

## Summary

- **Branch / commit:** `private lab engine` `opt/qwen4-df2-2bit-screen-tail-lse` (`4c32380d518044bd832900140fe5dbd625501ecc`) on top of `02399f7bb59b52c69e1feed5a869e640efb47bd9` (prior internal run receipt `private recipe repo @ 3bd0294`, archive `basalt-gb10-gb10-n2-run-nvfp4-df2-2bit-screen-02399f7b`).
- **Card / lane:** `DGX Spark #2` (NVIDIA GB10 DGX Spark, 121 GiB unified LPDDR5x, `sm_121a`).
- **Weights & drafter:** `Qwen4-35B-A3B-NVFP4.basalt` + `RadixArk--Qwen4-35B-A3B-Dflash2` (production NVFP4 DFlash2 path in `dflash2_nvfp4.cpp` / `dflash2_q4.cu`).
- **Guard:** Every GPU process wrapped in `memguard.sh` (`2.5 GiB` soft / `4s` hold / `1.0 GiB` hard, **0 kills** across all 20 parity + ABBA sessions). All builds completed on `DGX Spark #2` before timed brackets; zero builds on `CPU host` or `DGX Spark #1`.

## 1. Root-Cause Fix & Tier-0 `sm_121a` `ptxas`/`cuobjdump` + CTest Gate

In `02399f7b`, `dflash2_nvfp4.cpp` passed `tail_lse = nullptr` to `q4df2_select`, causing `select_kernel` to omit the 248,304-row vocabulary tail partition function from `conf_out = exp(top) / z16`. Inflated confidence caused Basalt's adaptive `DraftPolicy` to offer `+10.4%` extra drafts/window (`4.30` vs `3.87`), absorbing the 2-bit draft-head bandwidth savings.

Commit `4c32380d` (`4` files, `+186 / -32` lines: `dflash2_q4.hpp`, `dflash2_q4.cu`, `dflash2_nvfp4.cpp`, `df2_head_screen_cpu_test.cpp`):
- Accumulates per-tile softcapped softmax partial `(m_tile, sum_tile)` into `part_lse` inside `q4df2_screen_score_cols_kernel<MAX_COLS>` epilogue (0 B SMEM growth, 0 new registers/spills).
- Records `f.lp[p]` (pre-rescore approximate score) for the `<=128` rescored candidates in `q4df2_screen_top16_kernel<PLANES>`, then reduces calibrated `tail_lse = (m_ref, max(0, sum_tiles - sum_R_approx) + sum_{R\W}_exact)` — preserving exact Q8_0/q80p logits for all runner-up candidates in `R \ W` while capturing the ~248,192 unscreened tail rows via the `UNSHRINK=true` 2-bit tile partials.
- Wires `tail_lse` into `q4df2_select` in both solo (`Qwen4Dflash2Hook::stage`) and batched (`Qwen4Dflash2Batch::draft`) paths without modifying `cand_out` or breaking CUDA-graph capture.
- Stashes `m` in `ScreenTopShared::m_approx` and defers `cand_out` address computation until after the `Q80Row64` rescore loop to maintain `<=64` regs and **0 stack / 0 spills** under `__launch_bounds__(512)`.
- **Built binary & CAS (`sm_121a`):** SHA-256 `79e9d8a38d55733755faab277fa80283cb3ea7d810232365709b779ff5dcf6c3`.
- **Global `ptxas` delta vs `02399f7b` and RC1 `4e74c440`:** **0 B** max static SMEM delta (`48,128 B <= 101,376 B`), **0 B** new stack (`20,472 B`), **0 B** new spill stores (`37,036 B`), **0 B** new spill loads (`83,128 B`).

| `sm_121a` Screen Kernel (`dflash2_q4.cu`) | Regs | `ptxas` Static SMEM | `cuobjdump` SHARED (+1,024 B driver) | Stack / Local / Spills |
|---|---:|---:|---:|---|
| `q4df2_head_screen_pack_kernel<false>` | 56 | 0 B | 0 B | 0 / 0 / 0 |
| `q4df2_head_screen_pack_kernel<true>` | 56 | 0 B | 0 B | 0 / 0 / 0 |
| `q4df2_screen_score_cols_kernel<8>` (`c=1`) | 114 | 20,480 B (20.0 KiB) | 21,504 B | 0 / 0 / 0 |
| `q4df2_screen_score_cols_kernel<16>` (`c=2..64`) | 116 | 40,960 B (40.0 KiB) | 41,984 B | 0 / 0 / 0 |
| `q4df2_screen_top16_kernel<false>` | 61 | 6,808 B (6.65 KiB) | 7,832 B | 0 / 0 / 0 |
| `q4df2_screen_top16_kernel<true>` | 64 | 6,808 B (6.65 KiB) | 7,832 B | 0 / 0 / 0 |

- **CTest (`ctest -R df2_head_screen_cpu_test --output-on-failure`):** **1/1 PASS (0.00 sec)** (extended with `test_tile_tail_lse_algebra()` covering `cap=0` and `cap=30` hybrid softmax reference parity); direct run `df2_head_screen_cpu_test: OK`.

## 2. Exact Greedy Token-ID Parity & Active-Path Proof (`fast_gate.py --tier 1 --quality-mode exact --parity-first`)

All sessions ran under `memguard.sh` with `--kv int8 --ple-io mapped --prompt-cache 0 --deterministic-parity --expert-cache 10240 --expert-profile qwen4exp-40x256.prof --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40,df2_nvfp4_head_screen={0,1}`:

- **Runtime active-path proof:**
  - `df2_nvfp4_head_screen=0`: `drafter: DFlash 2 NVFP4 head + scratch ready (total 719.18 MiB)`
  - `df2_nvfp4_head_screen=1`: `drafter: DFlash 2 2-bit head screen + scratch ready (total 594.88 MiB)` (**`-124.30 MiB`**)
- **Exact greedy token-ID parity (5,632 / 5,632 tokens BIT-EXACT):**

| Concurrency | Tokens | `screen=1` `spec_0` vs RC1 | `screen=0` `spec_8` vs RC1 | `screen=1` `spec_8` vs RC1 | `screen=1` vs `screen=0` | `screen=1` `spec_8` vs `spec_0` | Notes |
|---|---:|---|---|---|---|---|---|
| `c=1` (5 prompts incl. zero-slot repeat) | 1,280 | **BIT-EXACT** (repeat PASS) | **BIT-EXACT** | **BIT-EXACT** (repeat PASS) | **BIT-EXACT** | **BIT-EXACT** | Identical `923/2,541` (`36.32%`) |
| `c=4` (wide 16-col 40 KiB screen kernel) | 512 | **BIT-EXACT** | **BIT-EXACT** | **BIT-EXACT** | **BIT-EXACT** | **BIT-EXACT** | `screen=1` `323/534` (`60.49%`) vs `screen=0` `324/534` (`60.67%`) |
| `c=8` (cold 8-slot batch, 8K slot 0) | 1,024 | **BIT-EXACT** | **BIT-EXACT** | **BIT-EXACT** | **BIT-EXACT** | **BIT-EXACT** | `df2_busy_slots=8` plain windows |
| **Combined `fast_gate` Tier 1** | **2,816 / mode** | **PASS (`spec_0`)** | — | **PASS (`spec_8`)** | **BIT-EXACT** | **BIT-EXACT** | `fast_gate_tier1.json`: **PASS** |

## 3. Cold ABBA Decode + Concurrency (`speed_receipt.py --profile iterate`, Skip Prefill)

Cold bracketed ABBA (`A1_screen0 → B1_screen1 → B2_screen1 → A2_screen0`) plus same-session `C1_02399f7b_screen1` (`02399f7b` CAS `e1278a74` without `tail_lse`), fresh `serve.server` process per arm under `memguard.sh`, calibrated 8K prompts (`8,199` code / `8,210` structured, `--nonce-seed sm121`, `--cal-cache`), `c=1,8`, 2 reps, 200 output tokens, DFlash2 (`--spec 8 --dflash2`), `--kv int8 --ple-io mapped --prompt-cache 0 --answer-room 0 --vram-elastic --expert-cache 10240`. Long prefill sweeps skipped per owner policy.

### Headline ABBA Comparison (`screen0 = mean(A1, A2)`, `screen1_tail_lse = mean(B1, B2)`, plus same-session `02399f7b screen=1`)

| Metric (8K calibrated, NVFP4 DFlash2) | `4c32380d screen=0` (`A1 / A2`) | `02399f7b screen=1` (`C1`, no `tail_lse`) | `4c32380d screen=1` (`B1 / B2`, tile `tail_lse`) | Delta vs `screen=0` | Delta vs `02399f7b screen=1` |
|---|---:|---:|---:|---:|---:|
| `c=1` Decode / Per-Stream (tok/s) | **98.54** (98.54 / 98.53) | **99.74** | **101.52** (101.41 / 101.62) | **+3.02%** (+3.02% vs higher ctrl) | **+1.78%** |
| `c=1` Engine Decode Mean (tok/s) | **97.95** (97.92 / 97.97) | **99.12** | **100.97** (100.97 / 100.97) | **+3.09%** | **+1.87%** |
| `c=1` Aggregate E2E (tok/s) | **48.96** (49.09 / 48.84) | **49.10** | **49.52** (49.53 / 49.51) | **+1.14%** (+0.88% vs higher ctrl) | **+0.85%** |
| `c=8` Aggregate E2E (tok/s) | **70.53** (70.47 / 70.59) | **70.36** | **70.42** (70.47 / 70.36) | **-0.16%** | **+0.09%** |
| `c=8` Per-Stream Decode (tok/s) | **30.49** (30.61 / 30.38) | **30.14** | **30.36** (30.43 / 30.28) | **-0.45%** | **+0.70%** |
| `c=1` Drafts Accepted / Offered (`4×200` tok) | **471.5 / 1,270** (`37.12%`) | **474 / 1,401** (`33.83%`) | **471.5 / 1,267.5** (`37.20%`) | **-0.20% offered** (`+0.08 pp` acc) | **-9.53% offered** (`+3.37 pp` acc) |
| `c=1` Drafts Offered / Window | **3.866** (3.854 / 3.878) | **4.298** | **3.858** (3.857 / 3.860) | **-0.20%** | **-10.22%** |
| `c=1` Emitted Tokens / Window | **2.435** (2.439 / 2.432) | **2.454** | **2.435** (2.432 / 2.439) | **0.00%** | **-0.76%** |
| `c=1` Engine Window Time (ms/win) | **24.993** (25.037 / 24.948) | **24.923** | **24.236** (24.201 / 24.271) | **-0.757 ms (-3.03%)** | **-0.687 ms (-2.76%)** |
| Drafter Head + Scratch VRAM (MiB) | **719.18** | **594.47** | **594.88** | **-124.30 MiB (-17.28%)** | **+0.41 MiB** |
| Server Group Peak RSS (GiB) | **46.476** (46.457 / 46.495) | **46.348** | **46.341** (46.337 / 46.344) | **-0.136 GiB (-138.8 MiB)** | **-0.008 GiB** |
| System Min `MemAvailable` (GiB) | **69.679** (69.656 / 69.701) | **69.897** | **69.887** (69.886 / 69.887) | **+0.208 GiB (+213.0 MiB)** | **-0.011 GiB** |

### Raw Per-Arm Cell Table

| Arm | Mode | Drafter MiB | Peak RSS (GiB) | Min Avail (GiB) | `code` c=1 Dec / E2E | `struct` c=1 Dec / E2E | `code` c=8 E2E / Str | `struct` c=8 E2E / Str | `c=1` Acc / Off | `c=1` ms/win | Valid |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A1_screen0` | NVFP4 head (`4c32380d`) | 719.18 | 46.457 | 69.656 | 97.85 / 48.77 | 99.23 / 49.41 | 71.28 / 31.83 | 69.66 / 29.39 | 472 / 1,264 (`37.34%`) | 25.037 | 4/4 |
| `B1_screen1` | 2-bit screen + `tail_lse` | 594.88 | 46.337 | 69.886 | 101.49 / 49.07 | 101.32 / 50.00 | 71.49 / 31.85 | 69.44 / 29.01 | 471 / 1,269 (`37.12%`) | 24.201 | 4/4 |
| `B2_screen1` | 2-bit screen + `tail_lse` | 594.88 | 46.344 | 69.887 | 101.47 / 49.00 | 101.78 / 50.02 | 71.15 / 31.50 | 69.58 / 29.06 | 472 / 1,266 (`37.28%`) | 24.271 | 4/4 |
| `A2_screen0` | NVFP4 head (`4c32380d`) | 719.18 | 46.495 | 69.701 | 98.43 / 48.39 | 98.64 / 49.28 | 71.67 / 31.84 | 69.51 / 28.91 | 471 / 1,276 (`36.91%`) | 24.948 | 4/4 |
| `C1_02399f7b_screen1` | 2-bit screen (`02399f7b`, no `tail_lse`) | 594.47 | 46.348 | 69.897 | 99.24 / 48.60 | 100.24 / 49.61 | 71.31 / 31.48 | 69.40 / 28.81 | 474 / 1,401 (`33.83%`) | 24.923 | 4/4 |

- `the internal quality gate --tier 2 --quality-mode exact --parity-first`: **PASS** (`gate_pass.json`: `8k_c1_tok_s` `+3.022%`, `8k_c8_tok_s` `-0.163%`, `spec_0` & `spec_8` `2,816/2,816` exact).
- **0 memguard kills**, 20/20 cells valid across all 5 cold arms (`prompt_tokens` `8,199` / `8,210`).

## Artifacts

- `tier0_4c32380d_sm121.json`, `dflash2_q4_cuobjdump.txt`, `ctest.log`: `sm_121a` `ptxas`/`cuobjdump` audit and `df2_head_screen_cpu_test` CTest receipt.
- `parity/{parity_summary.json,spec0_parity.json,spec8_parity.json}`: Exact greedy parity receipts (`5,632/5,632` tokens).
- `fast_gate_tier1.json`, `gate_pass.json`: `the internal quality gate --quality-mode exact --parity-first` Tier-1 & Tier-2 PASS receipts.
- `abba_summary.json`, `perf_for_gate.json`, `cal_cache.json`, `abba/<arm>/*`: Full 5-arm cold ABBA + `02399f7b` comparison receipts and memory/vmstat telemetry.
- `harness/`: Exact build, parity, arm runner, and ABBA orchestration scripts.
