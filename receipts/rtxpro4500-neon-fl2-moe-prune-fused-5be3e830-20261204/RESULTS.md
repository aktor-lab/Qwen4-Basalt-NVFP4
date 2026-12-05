# RTX PRO 4500 Blackwell 32 GB (`sm_120`): Hardened FL-2 — Fused Adaptive MoE Route Pruning (`5be3e830` vs RC1 `4e74c440`) — internal run

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Summary

- **Verdict:** **FAIL / REJECT** (does **not** qualify for flagship Tier-3 on RTX PRO 6000 / RTX 5090; **not** a `>= +5%` breakthrough).
  - **Exact Off-Arm Parity (`--exp moe_prune_ratio=0`):** **PASS** — `6,656 / 6,656` tokens **100% bit-exact** greedy token-ID parity vs RC1 `4e74c440` across Plain (`--spec 0`) and DFlash2 (`--spec 8`), identical draft acceptance (`904 / 2,772`), and `0.000000 nats` max KL / `1.0000` top-1 across all `2,048` full-vocab rows.
  - **Direct Full-Vocab Paired KL/PPL Gate (`basalt_score.py --top 0 --vocab 248320` + `score.py --boot 2000`):** **ALL 4 LOSSY ARMS PASS KL BRACKETS** (`B1`: `upper95_kl = 0.000217 nats`, `B2_10`: `0.020357 nats` strict B2, `B2_15`: `0.046951 nats` B2_EXT, `B2_25`: `0.036537 nats` B2_EXT; all `upper95_ppl_ratio <= 1.0100`).
  - **Matched `A -> B -> A` Pure Decode & Concurrency Screen (`8K int8`, `c=1, 8, 16, 32`, prefill skipped):** **FAILS SPEED BAR ACROSS EVERY KL-SAFE ARM.**
    - `plain-c1` (clean P0 bracket `A1 = 200.26`, `A2 = 199.32`, `mean = 199.79 tok/s`): **every KL-safe arm regresses `-1.38%` to `-1.56%` vs `mean(A1, A2)`** (`-1.61%` to `-1.79%` vs `best(A1, A2)`): `B1 = 197.04`, `B2_10 = 196.98`, `B2_25 = 196.68 tok/s` (`+0.069..+0.079 ms/win` slower).
    - `df2-c1` (clean 4-prompt 8K P0 bracket `A1 = 300.29`, `A2 = 300.75`, `mean = 300.52 tok/s`): **`B1 = 284.31 (-5.39%)`, `B2_10 = 285.75 (-4.91%)`, `B2_25 = 300.97 (+0.15% / +0.07% vs best A)`**; per-verified-token latency is slower on all 3 arms (`1.706–1.752 ms/tok` vs `1.679 ms/tok`) as lossy routing slightly reduces DFlash2 alignment (`mean_T` `5.49 -> 5.05..5.35`).
    - `c=8, 16, 32` (Plain & DFlash2, all fitting inside 32 GB VRAM, peak `27,330 MiB`): flat to regressive (`-2.34%` to `+0.94%` vs `best(A1, A2)` across `plain-c8`, `df2-c16`, `plain-c16`, `plain-c32`, `df2-c32`).
    - **Diagnostic ceiling (`DIAG_k4_m40`: `ratio=0.90, min_k=4, max_mass=0.40`):** forcibly pruning up to 4 of 8 experts on `plain-c1` reaches only **`207.89 tok/s` (`+4.05%` vs `mean A` / `+3.81%` vs `best A`, `-0.194 ms/win`)**, proving both that the kernel mechanics work and that KL-safe `max_mass <= 0.05` prunes too few experts on Qwen4-35B-A3B top-8 softmax weights to overcome fixed pruning/combine overhead (`+0.07..+0.08 ms/win`).
  - **Production Server Startup Bug (`src/models/qwen4exp/flags.cpp:362`):** `basalt serve` / `serve.server` validates flags via `basalt --model ... <flags> --gpu-plan` (without `--serve`), which triggers `if (!o.serve || ...)` in `flags.cpp:362` and rejects HTTP server startup with **HTTP 503 (`no model passed its checks`)** for every `moe_prune_ratio > 0` (`serve_gpu_plan_bug.txt`). Fix requires `(!o.serve && !o.gpu_plan)`.
  - **Reusable Infrastructure Win:** The streaming FP64 full-vocab paired KL/PPL gate (`tools/quality_suite/direct_kl.py`, `basalt_score.py`, `score.py`) executed cleanly end-to-end on real Qwen4 `248,320`-vocab captures (`A_off == 0.000000 nats`) and should be retained for higher-EV `--fast` / `--turbo` levers (`FL-1v2` BF16/FP8 GDN state, `--relaxed-drafting`).
- **Candidate:** `private lab engine` branch `exp/qwen4-fl2-moe-prune-fused`, commit `5be3e83035b76ba72229d5ec628580130f317997` (parent `30faace5`, base RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`), binary SHA-256 `1bda446be2ed0efd0e8a8930cfaf742e3a45ce89ef4acc5dd1022b881f9b7135`.
- **Baseline:** RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`, binary SHA-256 `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a`.

---

## Gate Results

### 1. Tier-0 Static Resources & Independent CUDA Diff Audit (`tier0.json`)
- **Changed CUDA units (`4e74c440..5be3e830`):** `hc_fused.cu.o` (19 kernels, `0/0/0`), `hc_fused_a3b.cu.o` (16 kernels, `0/0/0`, `218` max regs, `512 B` static SMEM), `native_moe.cu.o` (11 kernels, `0/0/0`), `dec_moe.cu.o`, `mid_chain*.cu.o`, `native_router.cu.o`, `verify_kernels.cu.o`.
- **Differential `ptxas` (`sm_120a`, GCC 15.2.0 / CUDA 13.1.115):** **PASS** — `47` modified/added kernels checked, `strict_violations: []`, `new_or_increased_stack_spill_records: []`, `modified_kernels_max_regs: 254`, `modified_kernels_max_static_smem_bytes: 24,580 B` (`<= 101,376 B`).
- **Code audit:** `prune_moe_row()` is fused into `hc_top10()` (`hc_fused.cu`, `KT == 8` via `hc_fused_a3b.cu`); `moe_prune_ratio=0` takes the untouched `<false>` path everywhere. One startup bug found during HTTP testing: `flags.cpp:362` checks `!o.serve` without exempting `--gpu-plan`, breaking `serve.server` startup for any `moe_prune_ratio > 0`.

### 2. Arm A: Exact Off-Path Greedy Parity (`--exp moe_prune_ratio=0`, `parity_summary.json`, `armA_fast_gate.json`)
Evaluated on RTX PRO 4500 32 GB (`--kv int8 --ple-io direct --prompt-cache 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --expert-cache 10240 --resident-experts --deterministic-parity --exp df2_max_t=8,a3b_down_stream_min=65,moe_prune_ratio=0`):

| Mode | Concurrency | Prompts (`128` tok each) | Exact Token IDs vs `4e74c440` | Drafts (`4e74c440` -> `5be3e830`) | Status |
|---|---:|---|---:|---:|---|
| Plain (`--spec 0`) | `c=1` | `2 × (conv, struct, prose, code, 8k)` | `1,280 / 1,280` | `0/0 -> 0/0` | **PASS** |
| Plain (`--spec 0`) | `c=8` | `2 rounds × 8 concurrent BGEN slots` | `2,048 / 2,048` | `0/0 -> 0/0` | **PASS** |
| DFlash2 (`--spec 8`) | `c=1` | `2 × (conv, struct, prose, code, 8k)` | `1,280 / 1,280` | `904/2,772 -> 904/2,772` | **PASS** |
| DFlash2 (`--spec 8`) | `c=8` | `2 rounds × 8 concurrent BGEN slots` | `2,048 / 2,048` | `0/0 -> 0/0` | **PASS** |
| **Total** | | `fast_gate.py --tier 1 --quality-mode exact --parity-first` | **`6,656 / 6,656`** | **Identical** | **100% BIT-EXACT** |

### 3. Arm B: Direct Full-Vocab Paired KL & PPL Gate (`kl_gate_summary.json`, `kl/score_*.json`)
Collected with `tools/quality_suite/basalt_score.py --top 0 --vocab 248320 --max-context 9216 --ppl-t 16` and scored via `tools/quality_suite/score.py --boot 2000 --role assistant --base-sha256 72cc3331...` + `the internal quality gate --tier 1 --quality-mode lossy --allow-b2-ext`.
Deterministic Qwen4 panel (`panel_sha256`: `6c1c5284dbecd1053afa698c180428cfe67180e23cbad2e9bf0a47384b0aece6`, `16` conversations across 5 slices: `conv` [3], `code` [3], `prose` [3], `structured` [3], `long_8k` [4 × 8,192 tok]; `2,048` scored assistant rows; `vocab = 248,320`).

| Arm | `--exp` Pruning Config | Mean KL (nats) | Upper95 KL (nats) | p95 / p99 / Max KL | PPL Ratio | Upper95 PPL Ratio | Top-1 Agree | Worst Slice (Mean KL) | Bracket |
|---|---|---:|---:|---|---:|---:|---:|---|---|
| `A_off_kl_check` | `ratio=0` | `0.000000` | **`0.000000`** | `0.000 / 0.000 / 0.000` | `1.000000` | **`1.000000`** | `100.00%` | `conv` (`0.0000`) | **exact** |
| `B1_005_k6_m002` | `ratio=0.05, min_k=6, max_mass=0.02` | `0.000118` | **`0.000217`** | `0.0003 / 0.0019 / 0.093` | `1.000484` | **`1.001292`** | `99.85%` | `long_8k` (`0.00025`) | **B1 PASS** (`<= 0.010`) |
| `B2_010_k6_m005` | `ratio=0.10, min_k=6, max_mass=0.05` | `0.013596` | **`0.020357`** | `0.0556 / 0.2032 / 1.331` | `1.002834` | **`1.009901`** | `96.97%` | `long_8k` (`0.01998`) | **B2 PASS** (`<= 0.030`) |
| `B2_015_k5_m005` | `ratio=0.15, min_k=5, max_mass=0.05` | `0.025867` | **`0.046951`** | `0.0768 / 0.3094 / 11.90` | `0.994808` | **`1.010021`** | `96.53%` | `long_8k` (`0.06543`) | **B2_EXT PASS** (`<= 0.050`) |
| `B2_025_k5_m005` | `ratio=0.25, min_k=5, max_mass=0.05` | `0.023645` | **`0.036537`** | `0.0746 / 0.3683 / 5.100` | `0.995774` | **`1.006713`** | `96.24%` | `long_8k` (`0.05415`) | **B2_EXT PASS** (`<= 0.050`) |

### 4. Arm C: Matched `A1 -> B... -> A2` Pure Decode & Concurrency Screen (`8K int8`, Prefill Skipped)

#### 4.1 Clean P0-Clock `c=1` Verification & Pruning-Ceiling Diagnostic (`c1_diag_summary.json`, 4 distinct 8K prompts × 192 tok)

| Mode | Arm | Mean Decode (`tok/s`) | Mean `ms/window` | Mean Verify Width `T` | `ms / verified tok` | Delta vs `best(A1, A2)` | Delta vs `mean(A1, A2)` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Plain `c=1`** | `A1` (`4e74c440`) | `200.26` | `4.9676` | `1.00` | `4.968` | — | — |
| **Plain `c=1`** | `A2` (`4e74c440`) | `199.32` | `4.9910` | `1.00` | `4.991` | — | — |
| **Plain `c=1`** | `B1` (`0.05/6/0.02`) | **`197.04`** | `5.0486` | `1.00` | `5.049` | **`-1.61%`** | **`-1.38%`** |
| **Plain `c=1`** | `B2_10` (`0.10/6/0.05`) | **`196.98`** | `5.0501` | `1.00` | `5.050` | **`-1.64%`** | **`-1.41%`** |
| **Plain `c=1`** | `B2_25` (`0.25/5/0.05`) | **`196.68`** | `5.0579` | `1.00` | `5.058` | **`-1.79%`** | **`-1.56%`** |
| **Plain `c=1`** | `DIAG_k4_m40` (`0.90/4/0.40`, extreme diag) | **`207.89`** | `4.7853` | `1.00` | `4.785` | **`+3.81%`** | **`+4.05%`** |
| **DFlash2 `c=1`** | `A1` (`4e74c440`) | `300.29` | `9.2255` | `5.49` | `1.680` | — | — |
| **DFlash2 `c=1`** | `A2` (`4e74c440`) | `300.75` | `9.2104` | `5.49` | `1.678` | — | — |
| **DFlash2 `c=1`** | `B1` (`0.05/6/0.02`) | **`284.31`** | `9.1279` | `5.35` | `1.706` | **`-5.47%`** | **`-5.39%`** |
| **DFlash2 `c=1`** | `B2_10` (`0.10/6/0.05`) | **`285.75`** | `8.8457` | `5.05` | `1.752` | **`-4.99%`** | **`-4.91%`** |
| **DFlash2 `c=1`** | `B2_25` (`0.25/5/0.05`) | **`300.97`** | `9.0862` | `5.29` | `1.718` | **`+0.07%`** | **`+0.15%`** |

#### 4.2 Full `A1 -> B1 -> B2_10 -> B2_15 -> B2_25 -> A2` Concurrency Sweep (`decode_aba_summary.json`, `8K int8`, `192` tok, `REPS=2`, `--max-context 8704`)
All 8 cells (`c=1, 8, 16, 32` × Plain & DFlash2) fit cleanly inside 32 GB VRAM with 100% resident experts (`10,240/10,240` slots).

| Cell | A1 (`tok/s`) | A2 (`tok/s`) | `B1` (`tok/s`, vs bestA) | `B2_10` (`tok/s`, vs bestA) | `B2_15` (`tok/s`, vs bestA) | `B2_25` (`tok/s`, vs bestA) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `df2-c1` (3× `32k.ids` slices) | `272.00` (`8.83 ms/w`) | `270.98` (`8.86 ms/w`) | `246.94` (`-9.21%`, `9.43 ms/w`) | `297.85`* (`+9.51%`, `9.12 ms/w`) | `290.87`* (`+6.94%`, `9.30 ms/w`) | `295.39`* (`+8.60%`, `9.15 ms/w`) | `20,942` |
| `plain-c1` (`A2` P1 dip†) | `199.76` | `141.57`† | `196.72` (`-1.52%`) | `196.31` (`-1.72%`) | `196.53` (`-1.61%`) | `196.07` (`-1.85%`) | `20,054` |
| `df2-c8` | `611.84` | `582.63` | `620.90` (`+1.48%`) | `625.13` (`+2.17%`) | `629.40` (`+2.87%`) | `622.44` (`+1.73%`) | `22,352` |
| `plain-c8` | `599.87` | `610.95` | `596.64` (`-2.34%`) | `608.10` (`-0.47%`) | `612.09` (`+0.19%`) | `610.66` (`-0.05%`) | `21,356` |
| `df2-c16` | `739.28` | `730.46` | `726.92` (`-1.67%`) | `732.25` (`-0.95%`) | `728.55` (`-1.45%`) | `738.73` (`-0.07%`) | `24,006` |
| `plain-c16` | `711.14` | `719.02` | `719.61` (`+0.08%`) | `721.95` (`+0.41%`) | `716.73` (`-0.32%`) | `718.81` (`-0.03%`) | `22,784` |
| `plain-c32` | `805.38` | `802.78` | `796.48` (`-1.10%`) | `807.58` (`+0.27%`) | `806.77` (`+0.17%`) | `807.70` (`+0.29%`) | `25,650` |
| `df2-c32` | `814.68` | `814.58` | `804.98` (`-1.19%`) | `822.37` (`+0.94%`) | `820.94` (`+0.77%`) | `818.26` (`+0.44%`) | `27,330` |

*\*Note on `df2-c1` 3-slice run:* `ms/window` was **slower** on all 4 pruned arms (`9.12–9.43 ms/w` vs `8.83–8.86 ms/w`); headline tok/s swings (`-9.21%` on `B1`, `+9.51%` on `B2_10`) came solely from divergent generated text changing DFlash2 draft acceptance (`106..131` accepted drafts across 3 slices). The clean 4-prompt P0 verification (`c1_diag_summary.json`, Table 4.1) confirmed `-5.39%` (`B1`), `-4.91%` (`B2_10`), and `+0.15%` (`B2_25`).  
*†Note on `plain-c1-A2`:* Memory clock transiently dropped from `14,001 MHz (P0)` to `13,365 MHz (P1)` during `plain-c1-A2`; Table 4.1 re-ran `plain-c1` cleanly at P0 (`A1 = 200.26`, `A2 = 199.32`), confirming `-1.38%` to `-1.56%` regression on all KL-safe arms.

---

## Mechanistic Root Cause

1. **Fixed pruning overhead beats KL-safe expert savings:** On Qwen4-35B-A3B (`top-8` normalized softmax, mean weight `0.125`), capping removed mass at `max_mass <= 0.02..0.05` prunes too few routed slots per token to offset the fixed per-layer cost of (i) serial lane-0 `prune_moe_row()` + 2 `__syncwarp()`s + SMEM writeback in `hc_top10`, (ii) `resident_plan_kernel<true>` active checks and `s_cnt` sums, and (iii) switching `n == 1` (`record_moe.cpp:208`) from single-token `moe_combine_parts` to `native_moe_combine_multi<true>` with extra global `ids[expert]` reads.
2. **Ceiling capped below `+5%` even under extreme pruning:** Forcing `min_k=4, max_mass=0.40` (`DIAG_k4_m40`) proved the pruning path does skip expert GEMVs (`-0.194 ms/win`, `+4.05%` on `plain-c1`), but even cutting up to 50% of routed experts stays under `+5%` because dense GDN/QSA + HC + shared expert + LM-head dominate `c=1` while unique-expert batch union dominates `c=8..32`.
3. **Server startup defect:** `src/models/qwen4exp/flags.cpp:362` rejects `--gpu-plan` when `moe_prune_ratio > 0`, causing `basalt serve` / `serve.server` to fail startup checks with HTTP 503.

## Reproduction

- **Hardware:** NVIDIA RTX PRO 4500 Blackwell 32 GB (`sm_120a`, `82 SMs`, `745 GB/s`), stock 200 W limit.
- **Model:** `Qwen4-35B-A3B-NVFP4.basalt` (SHA-256 `3e69f13e7853647f0cd6b7a2cda55ea4b106762eb58b506a038472568197af11`), expert profile `qwen4exp-40x256.prof`, external NVFP4 DFlash2 drafter.
- **Engine flags:** `--kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --pool-workers 4 --prefill-cpu-share 0 --ram-reserve-mib 4096 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --exp df2_max_t=8,a3b_down_stream_min=65[,moe_prune_ratio=...,moe_prune_min_k=...,moe_prune_max_mass=...]`.
