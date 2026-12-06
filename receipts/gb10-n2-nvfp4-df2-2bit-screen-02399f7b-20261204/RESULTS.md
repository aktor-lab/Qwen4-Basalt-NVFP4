# GB10 (`DGX Spark #2`, `sm_121a`): NVFP4 DFlash2 2-Bit Draft Head Screen (`02399f7b`, `--exp df2_nvfp4_head_screen=1` vs `=0`, internal run)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal collaborators:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Verdict: CONDITIONAL (PASS for correctness, Tier-0/1/2 exact parity, and `-124.71 MiB` drafter / `-209.4 MiB` Peak RSS VRAM savings; throughput is neutral `+0.82%` `c=1` decode / `+0.15%` `c=8` E2E because `tail_lse = nullptr` inflates `conf_out`, causing `+10.4%` over-drafting that absorbs the ~0.45 ms/step draft-head bandwidth savings. Keep default-off as an opt-in VRAM saver until approximate `tail_lse` is wired into `q4df2_select`).**

## Summary

- **Branch / commit:** `private lab engine` `opt/qwen4-rc1-nvfp4-df2-2bit-screen` (`02399f7bb59b52c69e1feed5a869e640efb47bd9`) vs RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`.
- **Card / lane:** `DGX Spark #2` (NVIDIA GB10 DGX Spark, 121 GiB unified LPDDR5x, `sm_121a`).
- **Weights & drafter:** `Qwen4-35B-A3B-NVFP4.basalt` + `RadixArk--Qwen4-35B-A3B-Dflash2` (production NVFP4 DFlash2 path in `dflash2_nvfp4.cpp` / `dflash2_q4.cu`).
- **Guard:** Every GPU process wrapped in `memguard.sh` (`2.5 GiB` soft / `4s` hold / `1.0 GiB` hard, **0 kills**). All builds completed on `DGX Spark #2` before timed runs; zero concurrent builds during timing brackets.

## 1. Independent Diff Audit Gate: Diff, `sm_121a` `ptxas`/`cuobjdump`, and CTest

Direct inspection of `4e74c440..02399f7b` (`6` files, `+647 / -75` lines: `dflash2_nvfp4.hpp/cpp`, `dflash2_q4.hpp/cu`, `CMakeLists.txt`, `df2_head_screen_cpu_test.cpp`):
- Cleanly gated behind `--exp df2_nvfp4_head_screen=1` (default `0`).
- Replaces the `272.81 MiB` NVFP4 draft head (`head_fp4_`) + full-vocab `logits_` / `top_scr_` / `hd_` / `head_gs_` / `head_act_` / `tail_lse_` scratch with a `151.56 MiB` 2-bit `head_screen_` copy (`0.3125 B/w`) + `<=7.58 MiB` chunked scratch (`screen_scr_`) in both solo (`Qwen4Dflash2Hook::stage`) and batched (`Qwen4Dflash2Batch::draft`) paths.
- Supports both raw `Q8_0` and `q80p::Layout<64>` (`--exp q80p_2048=1`).
- CUDA-graph safe, zero host syncs on non-null streams (`if (!stream) cudaDeviceSynchronize()` only for null-stream fallback); `q4df2_norm_draft_pack` (`hd_opt = nullptr`) and `q4df2_select` (`tail_lse = nullptr`) are both null-safe.
- **Built binary & CAS (`sm_121a`):** SHA-256 `e1278a7463f50c4faa14def199f077f3378c842ffe8e3a011731931d08599a13` (vs baseline RC1 `4e74c440` `481a9b54e5c0b06df821571249537d6879f5d4437a2417e2234757c5c209082d`).
- **Global `ptxas` delta vs `4e74c440`:** **0 B** max static SMEM delta (`48,128 B` vs `101,376 B` ceiling), **0 B** new stack (`20,472 B`), **0 B** new spill stores (`37,036 B`), **0 B** new spill loads (`83,128 B`).

| New `sm_121a` Kernel (`dflash2_q4.cu`) | Regs | `ptxas` Static SMEM | `cuobjdump` SHARED (+1,024 B driver) | Stack / Local / Spills |
|---|---:|---:|---:|---|
| `q4df2_head_screen_pack_kernel<false>` | 56 | 0 B | 0 B | 0 / 0 / 0 |
| `q4df2_head_screen_pack_kernel<true>` | 56 | 0 B | 0 B | 0 / 0 / 0 |
| `q4df2_screen_score_cols_kernel<8>` (`c=1`) | 114 | 20,480 B (20.0 KiB) | 21,504 B | 0 / 0 / 0 |
| `q4df2_screen_score_cols_kernel<16>` (`c=2..64`) | 116 | 40,960 B (40.0 KiB) | 41,984 B | 0 / 0 / 0 |
| `q4df2_screen_top16_kernel<false>` | 58 | 6,232 B (6.1 KiB) | 7,256 B | 0 / 0 / 0 |
| `q4df2_screen_top16_kernel<true>` | 64 | 6,232 B (6.1 KiB) | 7,256 B | 0 / 0 / 0 |

- **CTest (`ctest -R df2_head_screen_cpu_test --output-on-failure`):** **1/1 PASS (0.00 sec)**; direct binary execution `df2_head_screen_cpu_test: OK`.

## 2. Exact Greedy Token-ID Parity & Active-Path Proof (`fast_gate.py --tier 1 --quality-mode exact --parity-first`)

All sessions ran under `memguard.sh` with `--kv int8 --ple-io mapped --prompt-cache 0 --deterministic-parity --expert-cache 10240 --expert-profile qwen4exp-40x256.prof --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40,df2_nvfp4_head_screen={0,1}`:

- **Runtime active-path proof:**
  - `df2_nvfp4_head_screen=0`: `drafter: DFlash 2 NVFP4 head + scratch ready (total 719.18 MiB)`
  - `df2_nvfp4_head_screen=1`: `drafter: DFlash 2 2-bit head screen + scratch ready (total 594.47 MiB)` (**`-124.71 MiB`**)
- **Exact greedy token-ID parity (5,632 / 5,632 tokens BIT-EXACT):**

| Concurrency | Tokens | `screen=1` `spec_0` vs RC1 `4e74c440` | `screen=0` `spec_8` vs RC1 `4e74c440` | `screen=1` `spec_8` vs RC1 `4e74c440` | `screen=1` `spec_8` vs `spec_0` | Notes |
|---|---:|---|---|---|---|---|
| `c=1` (5 prompts incl. zero-slot repeat) | 1,280 | **BIT-EXACT** (repeat PASS) | **BIT-EXACT** | **BIT-EXACT** (repeat PASS) | **BIT-EXACT** | Identical acceptance `923/2,541` (`36.32%`) |
| `c=4` (wide 16-col 40 KiB screen kernel) | 512 | **BIT-EXACT** | **BIT-EXACT** | **BIT-EXACT** | **BIT-EXACT** | `screen=1` `321/541` (`59.33%`) vs `screen=0` `324/534` (`60.67%`) |
| `c=8` (cold 8-slot batch, 8K slot 0) | 1,024 | **BIT-EXACT** | **BIT-EXACT** | **BIT-EXACT** | **BIT-EXACT** | `df2_busy_slots=8` plain windows |
| **Combined `fast_gate` Tier 1** | **2,816 / mode** | **PASS (`spec_0`)** | — | **PASS (`spec_8`)** | **BIT-EXACT** | `fast_gate_tier1.json`: **PASS** |

## 3. Cold ABBA Decode + Concurrency (`speed_receipt.py --profile iterate`, Skip Prefill)

Cold bracketed ABBA (`A1_screen0 → B1_screen1 → B2_screen1 → A2_screen0`), fresh `serve.server` process per arm under `memguard.sh`, identical `02399f7b` CAS binary toggling only `--exp df2_nvfp4_head_screen={0,1}`, calibrated 8K prompts (`8,199` code / `8,210` structured, `--nonce-seed sm121`, `--cal-cache`), `c=1,8`, 2 reps, 200 output tokens, DFlash2 (`--spec 8 --dflash2`), `--kv int8 --ple-io mapped --prompt-cache 0 --answer-room 0 --vram-elastic --expert-cache 10240`. Long prefill sweeps skipped per directive.

### Headline ABBA Comparison (`screen0 = mean(A1, A2)`, `screen1 = mean(B1, B2)`)

| Metric (8K calibrated, NVFP4 DFlash2) | `df2_nvfp4_head_screen=0` (`A1 / A2`) | `df2_nvfp4_head_screen=1` (`B1 / B2`) | Delta (vs mean) | Delta (vs higher ctrl) |
|---|---:|---:|---:|---:|
| `c=1` Decode / Per-Stream (tok/s) | **99.62** (99.93 / 99.30) | **100.43** (100.80 / 100.06) | **+0.82%** | **+0.50%** |
| `c=1` Engine Decode Mean (tok/s) | **98.51** (98.80 / 98.21) | **99.12** (99.54 / 98.70) | **+0.62%** | **+0.32%** |
| `c=1` Aggregate E2E (tok/s) | **49.52** (49.76 / 49.29) | **49.37** (49.33 / 49.42) | **-0.30%** | **-0.78%** |
| `c=8` Aggregate E2E (tok/s) | **71.05** (70.72 / 71.39) | **71.16** (70.96 / 71.36) | **+0.15%** | **-0.32%** |
| `c=8` Per-Stream Decode (tok/s) | **30.51** (30.35 / 30.67) | **30.84** (30.90 / 30.79) | **+1.10%** | **+0.58%** |
| `c=1` Emitted Tokens / Window | **2.435** (2.439 / 2.432) | **2.450** (2.454 / 2.447) | **+0.62%** | — |
| `c=1` Accepted Drafts / Window | **1.435** (1.439 / 1.432) | **1.450** (1.454 / 1.447) | **+1.05%** | — |
| `c=1` Drafts Accepted / Offered (`4×200` tok) | **471.5 / 1,264** (`37.30%`) | **473.5 / 1,395** (`33.95%`) | **+10.36% offered** | — |
| `c=1` Engine Window Time (ms/win) | **24.723** (24.686 / 24.760) | **24.720** (24.653 / 24.786) | **-0.01%** | — |
| Drafter Head + Scratch VRAM (MiB) | **719.18** (719.18 / 719.18) | **594.47** (594.47 / 594.47) | **-124.71 MiB (-17.34%)** | — |
| Server Group Peak RSS (GiB) | **46.483** (46.497 / 46.469) | **46.279** (46.263 / 46.294) | **-0.205 GiB (-209.4 MiB)** | — |
| System Min `MemAvailable` (GiB) | **69.438** (69.402 / 69.474) | **69.637** (69.638 / 69.636) | **+0.199 GiB (+203.8 MiB)** | — |

### Raw Per-Arm Cell Table

| Arm | Mode | Drafter MiB | Peak RSS (GiB) | Min Avail (GiB) | `code` c=1 Dec / E2E | `struct` c=1 Dec / E2E | `code` c=8 E2E / Str | `struct` c=8 E2E / Str | `c=1` Acc / Off | `c=1` Tok/Win | Valid |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A1_screen0` | NVFP4 head | 719.18 | 46.497 | 69.402 | 99.81 / 49.81 | 100.05 / 49.71 | 71.52 / 31.52 | 69.92 / 29.18 | 472 / 1,264 (`37.34%`) | 2.439 | 4/4 |
| `B1_screen1` | 2-bit screen | 594.47 | 46.263 | 69.638 | 100.08 / 48.69 | 101.52 / 49.96 | 71.92 / 32.31 | 69.99 / 29.49 | 474 / 1,389 (`34.13%`) | 2.454 | 4/4 |
| `B2_screen1` | 2-bit screen | 594.47 | 46.294 | 69.636 | 99.70 / 48.89 | 100.41 / 49.95 | 72.17 / 32.00 | 70.55 / 29.57 | 473 / 1,401 (`33.76%`) | 2.447 | 4/4 |
| `A2_screen0` | NVFP4 head | 719.18 | 46.469 | 69.474 | 99.18 / 48.83 | 99.42 / 49.74 | 72.41 / 32.05 | 70.36 / 29.28 | 471 / 1,264 (`37.26%`) | 2.432 | 4/4 |

- `the internal quality gate --tier 2 --quality-mode exact --parity-first`: **PASS** (`gate_pass.json`: `8k_c1_tok_s` `+0.816%`, `8k_c8_tok_s` `+0.148%`, `spec_0` & `spec_8` `2,816/2,816` exact).
- **0 memguard kills**, 16/16 cells valid (`prompt_tokens` within `0.085%–0.22%` of 8,192).

## 4. Mechanistic Root Cause Analysis (Why `c=1` Window Time Stayed Flat at `24.72 ms`)

Cutting `c=1` draft-head DRAM traffic from `~288 MB` to `~160.5 MB` saves `~0.45 ms/step` on GB10 unified LPDDR5x, yet measured `c=1` window time was flat (`24.723 ms → 24.720 ms`) while drafts offered rose by **+10.4%** (`1,264 → 1,395`, i.e. `3.85 → 4.27` drafts offered/window; acceptance rate dropped `37.30% → 33.95%` for nearly unchanged accepted tokens `471.5 → 473.5`):

1. In `dflash2_nvfp4.cpp` (`Qwen4Dflash2Hook::stage` and `Qwen4Dflash2Batch::draft`), `q4df2_select` is called with `tail_lse = nullptr` when `head_screen_ != nullptr`.
2. In `select_kernel` (`dflash2_q4.cu`), `tail_lse == nullptr` omits the 248,304-row tail partition function from `conf_out = exp(top) / z16`, inflating reported draft confidence.
3. Basalt's online confidence-adaptive `DraftPolicy` (`solo_cum_.observe`) then proposes `+0.42` extra draft tokens per window; on bandwidth-bound GB10 MoE, each extra verify row activates additional experts (`~1–2 ms/row`), absorbing the `~0.45 ms/step` draft-head bandwidth savings.
4. **Actionable follow-up:** Accumulate approximate 2-bit tile log-sum-exp (`part_lse`) inside `q4df2_screen_score_cols_kernel` (mirroring `head_proxy.cuh`'s `PROB=true` path) and pass calibrated `tail_lse` to `q4df2_select` so `DraftPolicy` preserves `screen=0` draft widths and keeps the full `~0.45 ms/step` speedup alongside the `-124.71 MiB` drafter / `-209.4 MiB` RSS savings.

## Artifacts

- `tier0_02399f7b_sm121.json`, `dflash2_q4_cuobjdump.txt`, `ctest.log`: `sm_121a` `ptxas`/`cuobjdump` audit and `df2_head_screen_cpu_test` CTest receipt.
- `parity/{parity_summary.json,spec0_parity.json,spec8_parity.json}`: Exact greedy parity receipts (`5,632/5,632` tokens).
- `fast_gate_tier1.json`, `gate_pass.json`: `the internal quality gate --quality-mode exact --parity-first` Tier-1 & Tier-2 PASS receipts.
- `abba_summary.json`, `abba_arm_telemetry.json`, `perf_for_gate.json`, `cal_cache.json`, `abba/<arm>/*`: Full 4-arm cold ABBA receipts, trimmed per-arm `engine.arm.log`, memory/vmstat/memguard logs.
- `harness/`: Exact build, parity, arm runner, and ABBA orchestration scripts.
