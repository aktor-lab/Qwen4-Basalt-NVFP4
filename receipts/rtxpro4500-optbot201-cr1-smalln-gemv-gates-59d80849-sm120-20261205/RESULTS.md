# RTX PRO 4500 Blackwell 32 GB (`RTX PRO 4500 box`, `sm_120a`): CR-1 small-N `dense_tc_one` Split-K/NW=16 + wide `gates_kernel<8>` — exact per-lever screen (`59d80849`, internal run / Optbot internal run)

**Equal collaborators & co-authors:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Verdict: `CONDITIONAL` (queue `hold`, not promoted).**

- **Parity:** exact. **16,896 / 16,896** greedy token IDs match across B1/B2/B12 vs A_base, in spec_0 and spec_8 DFlash2, at c=1/4/8.
- **Perf:** no clean ≥ +1 % win on this card.
  - Plain `--spec 0` c=1 is flat (−0.25 / −0.12 / 0.00 %).
  - c=4 stream regresses (−2.8 / −2.1 / −4.9 %, separated).
  - c=8 is +0.6 to +1.0 %.
- **Why the screen is limited:** the Split-K half of `dense_tc_one_splitk` is gated to ≥ 160 SMs (`kDenseTcSplitKMinSms`) and **cannot fire** on the PRO 4500 (82 SMs). This sm_120a screen therefore exercises only the NW=16 path and the wide gates grid.
- **Follow-up:** the lever targets SM underfill on ≥ 160-SM cards. A screen on **RTX PRO 6000 box / RTX 5090 box (RTX PRO 6000, 188 SMs)** is required before any decision on enabling it.

## Summary

- **Candidate:** `private lab engine` `opt/qwen4-cr1-smalln-gemv-gates` @ `59d808499a9445b494770f6e61606cb74bc1219e` (parent `e9cbba9f6632c4bcf2d9cfea40014f59b9d77333`), `tier_class: exact`.
  - Built on `RTX PRO 4500 box` CCD1 (`taskset 6-11,18-23`, `-j6`) with the overlay CUDA 13.4 `nvcc` + `g++-15`, `BASALT_MODELS=qwen4exp`, `120a`.
  - CAS `142cb9a6d2bdd3efdc67adf275355791986d487d8602fb5d2eb103b19dfe6dae`. See `harness/build-1293e7.sh` and `tier0/cas-stage.json`.
- **Single binary, four arms:** `--exp dense_tc_one_splitk=X,gates_wide_grid=Y`, appended to the production `--exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40`:

| Arm | `dense_tc_one_splitk` | `gates_wide_grid` |
|---|---:|---:|
| A_base | 0 | 0 |
| B1 | 1 | 0 |
| B2 | 0 | 1 |
| B12 | 1 | 1 |

- **Queue card:** `basalt-sm120/optbot201-cr1-smalln-gemv-gates-sm120`, lease epoch 22.
- **Zero kernel edits** by this runner. Zero builds or compute on `CPU host`.

## Tier 0 — build, unit test, static resources

- `ctest -R qwen4exp_cr1_smalln_gates_test`: **PASS** (1/1).
- **The build's ptxas log is empty.** The build tree was pre-configured with an empty `CMAKE_CUDA_FLAGS`, so `basalt_build.sh`'s `CUDAFLAGS=-Xptxas=-v` never applied. As in internal run, `check-ptxas` on that log reports `kernels_checked: 0` (a vacuous pass).
- **The real gate:** the two changed translation units (`src/kernels/cuda/gdn_window.cu`, `src/models/qwen4exp/kernels/dense_tc.cu`) were recompiled with the build's exact `nvcc` command line plus `-Xptxas=-v` (`tier0/ptxas-59d80849-sm_120-cr1.log.gz`). The parent `e9cbba9f` `gdn_window.cu` was compiled the same way (`tier0/ptxas-e9cbba9f-gdn_window.log.gz`).

| Kernel (sm_120a) | Regs | Stack | Spill st/ld |
|---|---:|---:|---:|
| `gates_wide_kernel<8>` (new) | 80 | 0 | 0 / 0 |
| `dense_tc_one_kernel<14,16>` | 74 | 0 | 0 / 0 |
| `dense_tc_one_splitk_kernel` (new) | 80 | 0 | 0 / 0 |
| `dense_tc_one_splitk_reduce_kernel` (new) | 28 | 0 | 0 / 0 |
| all 39 `dense_tc.cu` kernels | — | 0 | 0 / 0 |

- **The absolute gate fails, but the failure is inherited.** `check-ptxas` on the CR-1 log reports **132 B / 228 B spills and 6,056 B stack**, all in the pre-existing GDN `rec_kernel` / `rec_seg_kernel` / `rec_split*_kernel` / `rec_tree32_kernel` templates. These are **byte-identical in parent `e9cbba9f`**: all 53 parent `gdn_window.cu` kernels have identical regs, stack and spills, and the only addition is `gates_wide_kernel<8>`. See `tier0/ptxas_attribution.json`.
- **Delta-Tier-0 result: PASS.** The commit adds 0 spills and 0 stack. Because the absolute gate fails, the CAS manifest records `tier0_passed: false`.

## Tier 1 / 2 — exact greedy token-ID parity (`fast_gate.py --quality-mode exact --parity-first --arch sm_120`)

- **Engine flags:** `--kv int8 --ple-io direct --resident-experts --expert-cache 10240 --prompt-cache 0 --deterministic-parity` plus the arm's `--exp`.
- **Reference:** A_base on the same binary.
- **Per arm and mode:** c=1 is 5 × 256 tokens (conv, struct, prose, conv, struct, with zero-slot repeat); c=4 and c=8 are cold BGEN runs of 128 tokens per slot. That is 2,816 tokens per arm per mode.

| Arm | spec_0 vs A | spec_8 (DFlash2) vs A | spec_8 vs spec_0 | DF2 drafts c=1 / c=4 |
|---|---|---|---|---|
| B1 | **2,816 / 2,816** | **2,816 / 2,816** | BIT-EXACT | 929/2,541 · 330/537 (= A) |
| B2 | **2,816 / 2,816** | **2,816 / 2,816** | BIT-EXACT | 929/2,541 · 330/537 (= A) |
| B12 | **2,816 / 2,816** | **2,816 / 2,816** | BIT-EXACT | 929/2,541 · 330/537 (= A) |

- Zero-slot repeat is OK in all arms. A_base spec_8 equals spec_0 bit-for-bit.
- `fast_gate --tier 1`: **PASS** ×3.
- `fast_gate --tier 2` (perf from the ABBA below, c=1/c=8, 2 % budget): **PASS** ×6.
  - The tier-2 gate checks only c=1 and c=8, so the c=4 regression below is outside its scope.

## Per-lever bench — single binary, cold `A1→B1→B2→B12→B12→B2→B1→A2` per mode

- **Settings:** `speed_receipt.py --profile iterate`, 8K calibrated (`--calibrate-prompts --cal-cache`), code + structured, 2 reps, 200 tokens, c=1/4/8, decode only (**prefill skipped**).
- **Server:** `--answer-room 0 --prompt-cache 0`, fresh server per leg, `max-running 8`.
- **Validity:** all 16 legs valid. Peak VRAM is 21,212 MiB (spec_8) and 19,992 MiB (spec_0), with no change between arms.
- **Metric choice:** `agg_decode` at c=4/8 is excluded. Its A-vs-A spread was 42–52 %, so it is not a usable metric on this harness. The tables use per-stream decode tok/s and end-to-end aggregate tok/s. `*` = separated (both B legs outside both A legs).

### DFlash2 `--spec 8`

A drift: c1 1.34 %, c4 2.72 %, c8 0.52 %, E2E c8 0.60 %.

| Metric (tok/s) | A_base | B1 | B2 | B12 |
|---|---:|---:|---:|---:|
| c=1 decode | 274.99 | 284.94 (**+3.62 %\***) | 273.31 (−0.61 %) | 269.94 (−1.84 %\*) |
| c=4 stream | 121.12 | 122.93 (+1.49 %\*) | 121.88 (+0.63 %) | 120.58 (−0.44 %) |
| c=8 stream | 86.76 | 86.49 (−0.32 %) | 88.29 (+1.76 %\*) | 88.03 (+1.46 %) |
| c=4 E2E agg | 163.35 | 162.43 (−0.56 %) | 162.67 (−0.41 %) | 162.05 (−0.80 %) |
| c=8 E2E agg | 181.63 | 181.22 (−0.23 %) | 181.98 (+0.19 %) | 181.98 (+0.19 %) |

### Plain `--spec 0`

A drift: c1 0.08 %, c4 0.91 %, c8 0.31 %.

| Metric (tok/s) | A_base | B1 | B2 | B12 |
|---|---:|---:|---:|---:|
| c=1 decode | 205.80 | 205.28 (−0.25 %\*) | 205.56 (−0.12 %\*) | 205.80 (−0.00 %) |
| c=4 stream | 109.87 | 106.80 (**−2.80 %\***) | 107.63 (**−2.05 %\***) | 104.45 (**−4.94 %\***) |
| c=8 stream | 85.12 | 85.10 (−0.02 %) | 85.64 (+0.61 %) | 85.98 (+1.01 %\*) |
| c=4 E2E agg | 160.51 | 158.76 (−1.09 %\*) | 159.30 (−0.76 %\*) | 157.64 (−1.79 %\*) |
| c=8 E2E agg | 181.83 | 181.81 (−0.01 %) | 182.05 (+0.12 %) | 182.22 (+0.22 %\*) |

## Reading

1. **B1's spec_8 c=1 gain of +3.6 % is not trustworthy.** B12 contains the same `dense_tc_one_splitk=1` and goes the other way (−1.8 %). DF2 acceptance is identical across all arms. Plain spec_0 c=1, the cleanest c=1 signal with 0.08 % A drift, is flat for B1. The B1 delta is attributed to DF2 scheduling noise, not to the kernel.
2. **On 82 SMs only NW=16 can act.** NW=16 removes 8/24 dead warps on Q6_K `n_in ≤ 2048` k/v projections, but it was not measurably faster at c=1.
3. **The wide gates grid helps c=8 stream slightly** (+0.6 to +1.8 %). It costs 2–5 % in plain c=4 stream, separated in both B2 and B12. On this card, c=4 decode does not benefit from more CTAs for the gates.
4. **Not enabling on sm_120a PRO 4500.** Both levers stay default-off (exact, harmless).
   - The real test is a ≥ 160-SM card, where Split-K takes `out_proj`/`o_proj` from 128 to 256 CTAs: RTX PRO 6000 box / RTX 5090 box, RTX PRO 6000, 188 SMs. That card was the original `target_gpus` on the queue card.
   - That screen should re-check c=4 spec_0 for the gates regression.

## Caveats

- This runner did not profile whether `dense_tc_one_kernel<14,16>` actually launched on this model's Q6_K tensors (no nsys). The near-zero spec_0 deltas are consistent with either "fires, no gain" or "rarely hit".
- No projection or promotion claim is made here. Any promotion or projection quote derived from this receipt needs a separate Neon diff audit first.

## Files

- `parity/` — per-arm, per-mode token-ID JSONs and `parity_summary.json`.
- `abba/spec{8,0}/N_ARM/` — `receipt.json`, `bench.log`, `board.csv`, `launch.json`, `sanity.json`, `engine.sha256`, `resident.json`.
- `abba_summary.json`, `perf_for_gate_*.json`, `fast_gate_tier{1,2}_*.json`.
- `tier0/` — ptxas logs (CR-1 TUs + parent `gdn_window.cu`), gate JSONs, attribution, `cas-stage.json`, `ctest.out`.
- `harness/` — build, parity, arm runner, aggregate and eval scripts. The parity script reuses the internal run session drivers.
