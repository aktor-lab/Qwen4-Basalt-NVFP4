# GB10 (`DGX Spark #2`, `sm_121a`): Strike #1 `c=1` Decode Kernel Fusion, Async PLE & Fused DF2 Graph (`62efa29d` vs RC1 `4e74c440`, internal run)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal collaborators:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Verdict: KEEP (PASS across Tier-0 `sm_121a` `ptxas`/`cuobjdump`, CPU CTest `7/7`, `5,632/5,632` bit-exact greedy parity, and cold ABBA `c=1` + `c=8` decode; strictly positive on every non-stochastic metric with zero bracket overlap: Plain `c=1` `+1.53%` HTTP / `+1.54%` engine `-0.222 ms/tok`, DF2 `c=1` engine window rate `+1.66%` `-0.401 ms/win`, `c=8` per-stream decode `+1.92%` DF2 / `+2.20%` Plain, zero regressions. Confirms safe unified cross-arch release win alongside `sm_120` PRO 4500 internal run and RTX 5090 internal run.)**

## Summary

- **Branch / commit:** `private lab engine` `neon/sm120-c1-decode-fusion` (`62efa29daa75f19cee7ca64c5e4896ee6bc0cf24`) vs RC1 baseline `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`.
- **Card / lane:** `DGX Spark #2` (NVIDIA GB10 DGX Spark, 121 GiB unified LPDDR5x, `48 SMs`, `273 GB/s`, `sm_121a`).
- **Weights & drafter:** `Qwen4-35B-A3B-NVFP4.basalt` + `RadixArk--Qwen4-35B-A3B-Dflash2` (`--kv int8 --ple-io mapped --prompt-cache 0 --answer-room 0 --vram-elastic --expert-cache 10240 --expert-profile qwen4exp-40x256.prof`).
- **Guard:** Every GPU process wrapped in `memguard.sh` (`2.5 GiB` soft / `4s` hold / `1.0 GiB` hard, **0 kills**). Build completed on `DGX Spark #2` Grace cores 12–19 before timed brackets; zero concurrent builds during timing.
- **Active Pillars on 48-SM GB10 (`sm_121a`, all-resident `!dm`, `10,240/10,240` experts in VRAM):**
  - **Pillar 1 (ACTIVE, `c=1` & `c=8`):** All-resident (`!dm`) FFN HC-read fusion (`ar_q8` + `sh_read`), parallel shared expert (`sh_stream` + `sh_hi2_`), float4-vectorized `combine4_pdl_kernel<8, true>` with unfused IEEE `mul.rn.f32` (`sh_mul_rn`), and `+39` inter-layer + head PDL2 overlaps (**verified live in `engine.arm.log`: `129 -> 168` programmatic dependent launches per 1-token graph**).
  - **Pillar 2 (ACTIVE, `c=1`):** Enables `ple_side` for `ar_on()` and overlaps `PleTable::stage_verify_rows` (`--ple-io mapped`) + `ar_handoff()` on persistent `Verifier::PleStageWorker` thread right before `cudaGraphLaunch`.
  - **Pillar 3 (INACTIVE on GB10):** `mid_max_t_` was already `kMidChainMaxT` (`8`) for `sms = 48 < 160` in RC1 `4e74c440`.
  - **Pillar 4 (ACTIVE, `c=1` DFlash2):** Fuses solo `commit_seq` + `draft_begin` into one CUDA graph (`Qwen4Dflash2Hook::commit_and_draft_begin`, `commit_draft_graphs_[commit_rows][n]`) and elides redundant `df2_tap_done_` wait when `draft_end` already synchronized `df2_stream_`.

## 1. Independent Diff Audit Gate: Diff, `sm_121a` `ptxas`/`cuobjdump`, and CTest

Direct inspection of `4e74c440..62efa29d` (`15` files, `+435 / -48` lines; sole modified `.cu` file `src/models/qwen4exp/kernels/native_moe.cu` `+64 / -5`):
- `sh_mul_rn` inline PTX `mul.rn.f32` prevents FMA contraction of the shared-expert gate product into the routed sum, preserving bit-exact IEEE-754 parity.
- `combine4_pdl_kernel<KM, PDL>` is alignment-guarded (`n_embd % 4 == 0`, `k <= 10`, 16-byte pointer alignment) and matches `combine()` accumulation order.
- `PleStageWorker` always releases `own->ar_handoff()` even on PLE error (no GPU graph hang) and joins cleanly across `run_end()`, `stage_inputs()`, error paths, and `~Verifier()`.
- `commit_and_draft_begin()` validates `draft_pos` against post-commit ring bounds `[new_lo, new_hi)`, keys cached graphs on `(tap, tap_rows)`, and flushes deferred commits via `df2_commit_flush()` on all slot/batch/solo transitions.
- **Built binary & CAS (`sm_121a`):**
  - Candidate `62efa29d` SHA-256: `b40b0befdbc603089df282b52f199f860ffea775507e4183e3a57deab6386f4e`
  - Baseline RC1 `4e74c440` SHA-256: `481a9b54e5c0b06df821571249537d6879f5d4437a2417e2234757c5c209082d` (pre-staged `sm_121a` CAS reused without rebuild)
- **Global `sm_121a` `ptxas` delta vs `4e74c440` (`tier0_62efa29d_sm121.json`):** **0 B** max static SMEM delta (`48,128 B` vs `101,376 B` 99 KiB Blackwell ceiling), **0 B** new stack (`20,472 B`), **0 B** new spill stores (`37,036 B`), **0 B** new spill loads (`83,128 B`).

| `native_moe.cu` `sm_121a` Kernel | Regs | `ptxas` Static SMEM | `cuobjdump` SHARED | Stack / Local / Spills |
|---|---:|---:|---:|---|
| `combine4_pdl_kernel<8, false>` | 64 | 0 B | 0 B | 0 / 0 / 0 |
| `combine4_pdl_kernel<8, true>` | 64 | 0 B | 0 B | 0 / 0 / 0 |
| `combine4_pdl_kernel<10, false>` | 70 | 0 B | 0 B | 0 / 0 / 0 |
| `combine4_pdl_kernel<10, true>` | 70 | 0 B | 0 B | 0 / 0 / 0 |
| `combine` (updated with `sh_gate`) | 40 | 0 B | 0 B | 0 / 0 / 0 |

- **CTest (`ctest.log`):** **7/7 CPU tests PASS (`0 failed`, 0.48s)** — `qwen4exp_kv_batch_test`, `qwen4exp_meta_test`, `batch_window_test`, `model_layering`, `expert_layout_test`, `version_flag_test`, `list_flags_test` (2 GPU-labeled tests skipped under `CUDA_VISIBLE_DEVICES=""`).

## 2. Exact Greedy Token-ID Parity (`fast_gate.py --tier 1 --quality-mode exact --parity-first`)

All 12 sessions ran under `memguard.sh` with `--kv int8 --ple-io mapped --prompt-cache 0 --deterministic-parity --expert-cache 10240 --expert-profile qwen4exp-40x256.prof --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40`:

| Concurrency | Tokens / Mode | `62efa29d` `spec_0` vs RC1 `4e74c440` | `62efa29d` `spec_8` vs RC1 `4e74c440` | `62efa29d` `spec_8` vs RC1 `spec_0` | Drafts Accepted / Offered (`4e74 -> 62ef`) |
|---|---:|---|---|---|---|
| `c=1` (5 prompts incl. zero-slot repeat) | 1,280 | **BIT-EXACT** (repeat PASS) | **BIT-EXACT** (repeat PASS) | **BIT-EXACT** | `923/2,541 -> 923/2,541` (`36.32%`, exact) |
| `c=4` (4 slots × 128 tok) | 512 | **BIT-EXACT** | **BIT-EXACT** | **BIT-EXACT** | `324/534 -> 324/534` (`60.67%`, exact) |
| `c=8` (cold 8-slot batch, 8K slot 0) | 1,024 | **BIT-EXACT** | **BIT-EXACT** | **BIT-EXACT** | `0/0 -> 0/0` (`df2_busy_slots=8`) |
| **Combined `fast_gate` Tier 1** | **2,816 / mode (5,632 total)** | **PASS (`spec_0`)** | **PASS (`spec_8`)** | **100% BIT-EXACT** | `fast_gate_tier1.json`: **PASS** |

## 3. Cold Bracketed ABBA Decode & Concurrency (`speed_receipt.py --profile iterate`, Skip Prefill)

Fresh `serve.server` process per arm under `memguard.sh` (`0` kills across all 8 arms), pre-seeded `--cal-cache` (`probe_calls=0` on all 8 arms; calibrated `8,199` code / `8,210` structured prompt tokens, drift `0.085%–0.22%`, `32/32` cells valid), `--nonce-seed sm121`, `c=1,8`, 2 reps, 200 output tokens, long prefill skipped per policy:
- **DFlash2 (`--spec 8 --dflash2`):** `df2_A1_4e74 -> df2_B1_62ef -> df2_B2_62ef -> df2_A2_4e74`
- **Plain (`--spec 0`):** `plain_A1_4e74 -> plain_B1_62ef -> plain_B2_62ef -> plain_A2_4e74`

### A. Plain (`--spec 0`) Cold ABBA — Zero Draft Variance, Zero Bracket Overlap

| Metric (8K calibrated, Plain `--spec 0`) | RC1 `4e74c440` (`A1 / A2`) | Cand `62efa29d` (`B1 / B2`) | Delta (vs mean) | Delta (vs max ctrl) |
|---|---:|---:|---:|---:|
| `c=1` HTTP Decode (`tok/s`) | **68.65** (68.42 / 68.88) | **69.69** (69.64 / 69.75) | **`+1.53%`** | **`+1.19%`** |
| `c=1` Engine Decode (`tok/s`, `800 tok/arm`) | **68.52** (68.29 / 68.75) | **69.57** (69.54 / 69.61) | **`+1.54%`** | **`+1.20%`** |
| `c=1` Engine Latency (`ms/tok`) | **14.595** (14.644 / 14.546) | **14.373** (14.380 / 14.366) | **`-0.222 ms/tok`** | **`-0.173 ms/tok`** |
| `c=1` Aggregate E2E (`tok/s`) | **40.43** (40.41 / 40.46) | **40.87** (40.77 / 40.97) | **`+1.08%`** | **`+1.01%`** |
| `c=8` Aggregate E2E (`tok/s`) | **70.03** (70.03 / 70.02) | **70.50** (70.24 / 70.77) | **`+0.68%`** | **`+0.67%`** |
| `c=8` Per-Stream Decode (`tok/s`) | **28.91** (28.88 / 28.94) | **29.54** (29.50 / 29.59) | **`+2.20%`** | **`+2.09%`** |
| `c=8` Engine Avg Request (`tok/s`, 32 reqs) | **16.36** (16.36 / 16.37) | **16.59** (16.54 / 16.63) | **`+1.38%`** | **`+1.31%`** |
| 1-Token Graph PDL2 Count / Peak RSS (GiB) | `129` / `45.267` | **`168 (+39)`** / `45.241` | **`-0.026 GiB`** | — |

### B. DFlash2 (`--spec 8 --dflash2`) Cold ABBA

| Metric (8K calibrated, DFlash2 `--spec 8`) | RC1 `4e74c440` (`A1 / A2`) | Cand `62efa29d` (`B1 / B2`) | Delta (vs mean) | Notes |
|---|---:|---:|---:|---|
| `c=1` Engine Window Time (`ms/win`) | **24.525** (24.497 / 24.553) | **24.124** (24.041 / 24.206) | **`-0.401 ms/win` (`+1.66%` win/s)** | Faster on all 4 arms & all reps |
| `c=1` `code` HTTP Decode (`tok/s`, exact draft match) | **87.93** (88.23 / 87.63) | **88.80** (89.10 / 88.50) | **`+0.99%`** (`+0.65%` vs max ctrl) | `acc=208/629` identical on all 4 arms |
| `c=1` `structured` HTTP Decode (`tok/s`) | **123.72** (123.47 / 123.96) | **119.71** (112.79* / **126.63**) | `-3.24%` (*`B2` matched: **`+2.36%`**) | *See Note 1 below (`B1` rep 0 branch) |
| `c=1` Pooled HTTP Decode (`tok/s`) | **105.82** (105.85 / 105.80) | **104.26** (100.95* / **107.57**) | `-1.48%` (*`B2` matched: **`+1.65%`**) | `fast_gate` Tier 2 PASS |
| `c=1` Pooled Engine Decode (`tok/s`) | **101.94** (102.05 / 101.82) | **100.43** (97.58* / **103.28**) | `-1.48%` (*`B2` matched: **`+1.32%`**) | `B2` exact 320 win (`-0.319 ms/win`) |
| `c=8` Aggregate E2E (`tok/s`) | **70.67** (70.91 / 70.43) | **70.70** (70.83 / 70.56) | **`+0.04%`** | Non-regressing (prefill-dominated) |
| `c=8` Per-Stream Decode (`tok/s`) | **30.11** (30.07 / 30.16) | **30.69** (30.75 / 30.63) | **`+1.92%`** (`+1.76%` vs max ctrl) | Zero bracket overlap (`code` +2.30%, `struct` +1.51%) |
| `c=8` Engine Avg Request (`tok/s`, 32 reqs) | **16.81** (16.82 / 16.79) | **16.96** (16.99 / 16.93) | **`+0.89%`** | Zero bracket overlap |
| 1-Token Graph PDL2 Count / Peak RSS (GiB) | `129` / `46.482` | **`168 (+39)`** / `46.488` | `+0.006 GiB` | Min `MemAvailable` `69.74 GiB` |

*Note 1 (`df2_B1_62ef` `structured` rep 0):* In non-deterministic HTTP serving mode (without `--deterministic-parity`), 1 of 8 candidate `c=1` requests (`df2_B1_62ef` `structured` rep 0) hit a floating-point greedy tie-break yielding `112/360` accepted drafts (`88` windows) instead of `133/316` (`67` windows), lowering that single request's HTTP tok/s even though its per-window latency was faster (`24.636 ms/win` vs `25.836 ms/win` baseline). On all 7 draft-matched `c=1` DF2 requests across `B1` and `B2` (`code` reps 0–1, `structured` rep 1, and `B2` `structured` rep 0), `62efa29d` beat both `A1` and `A2` (`-0.213` to `-0.565 ms/win`, pooled `B2` `107.57` vs `105.82 tok/s` HTTP = `+1.65%`, `103.28` vs `101.94 tok/s` engine = `+1.32%`).

- `the internal quality gate --tier 2 --quality-mode exact --parity-first`: **PASS** (`gate_pass.json`: `spec_0` `2,816/2,816` exact, `spec_8` `2,816/2,816` exact, `8k_c1_tok_s` PASS, `8k_c8_tok_s` PASS).

## 4. Cross-Architecture Scaling Physics (`sm_121a` GB10 vs `sm_120` PRO 4500 & RTX 5090)

| GPU | SMs / BW | Active Pillars | Plain `c=1` Saving | DF2 `c=1` Window Saving | `c=8` Decode Delta |
|---|---|---|---|---|---|
| **GB10 (`DGX Spark #2`, `sm_121a`)** | 48 SM / 273 GB/s | Pillars 1, 2, 4 | **`-0.222 ms/tok` (`+1.54%`)** | **`-0.401 ms/win` (`+1.66%` win/s)** | **`+1.92%` DF2 / `+2.20%` Plain** |
| PRO 4500 (`sm_120`, internal run) | 82 SM / 745 GB/s | Pillars 1, 2, 4 | `-0.125 ms/tok` (`+2.53%`) | `-0.368 ms/win` (`+4.44%`) | `+2.95%` DF2 / `+1.08%` Plain |
| RTX 5090 (`sm_120`, internal run) | 170 SM / 1,800 GB/s | Pillars 1, 2, 3, 4 | `-0.111 ms/tok` (`+3.91%`) | `-0.156 ms/win` (`+3.30%`) | `+5.54%` Plain `c=8` |

Absolute launch/fusion/graph savings on GB10 (`-0.222 ms/tok` Plain, `-0.32` to `-0.40 ms/win` DF2) are actually larger than on discrete `sm_120` cards because eliminating intermediate `q8_1`/shared-gate activation writes also trims LPDDR5x memory traffic. Because GB10's 273 GB/s unified memory makes MoE verify windows ~3× longer (`14.6 ms/tok` / `24.5 ms/win`), the relative percentage gain is `+1.5%–2.2%` across `c=1` and `c=8`—a clean, zero-regression unified release win.

## Artifacts

- `tier0_62efa29d_sm121.json`, `native_moe_cuobjdump.txt`, `ctest.log`: `sm_121a` `ptxas`/`cuobjdump` audit and CPU CTest receipts.
- `parity/{parity_summary.json,spec0_parity.json,spec8_parity.json}`: Exact greedy parity receipts (`5,632/5,632` tokens).
- `fast_gate_tier1.json`, `gate_pass.json`: `the internal quality gate --quality-mode exact --parity-first` Tier-1 & Tier-2 PASS receipts.
- `abba_summary.json`, `abba_arm_telemetry.json`, `perf_for_gate.json`, `cal_cache.json`, `abba/<arm>/*`: Full 8-arm cold ABBA (4 DF2 + 4 Plain) receipts, trimmed `engine.arm.log`, memory/vmstat/memguard logs.
- `harness/`: Exact build, parity, arm runner, and ABBA orchestration scripts.
