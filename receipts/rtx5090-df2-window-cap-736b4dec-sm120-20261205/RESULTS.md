# RTX 5090 32 GB (`sm_120`, 170 SMs, 96 MB L2): Internal run — DF2 Batch-Window Cap = `kVerifyDmMaxRows` (`736b4dec`) Cross-Arch from GB10, vs Unified RC2 `6278d542`

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Summary

- **Verdict: Tier-2 PASS / KEEP as a runtime flag (`--exp df2_c4_cap=16`) on RTX 5090.** Exact greedy parity is clean and DF2 c=4 and c=8 gain with clean A brackets.
- **Important: the sm_120 build of `736b4dec` does not change default behaviour.** The new default cap in `qfn_round_rows.hpp` is guarded by `BASALT_CUDA_CC == 121` and `slots < df2_busy_slots`, and `df2_busy_slots` defaults to 0 on sm_120. The sm_120 candidate binary with default flags was verified token- and draft-identical to the parent (cand0 below). To answer the card's question ("does the 170-SM 5090 gain?"), arm B ran the candidate binary with the explicit override `df2_c4_cap=16` (= `kVerifyDmMaxRows`), the same lever internal run tested on the 82-SM PRO 4500. Shipping this on sm_120 needs either the flag in the 5090 recipe or a follow-up code change that extends the default beyond `sm_121`.
- **Parity (`fast_gate.py --quality-mode exact --parity-first`, Tier 1 and Tier 2): PASS.** 19,968 / 19,968 greedy token IDs in `--spec 0` and 19,968 / 19,968 in DFlash2 `--spec 8` (cand0 and cap16 each vs parent, solo c=1 ×10 and batch c=4/8/8/16/32 with slot reuse). 0 mismatches.
- **ABBA (`--profile iterate`, cold A1→B1→B2→A2, 8K int8):**

| Panel | c | Δ per-stream decode | A-spread | B > max A | Δ E2E (`median_agg_tok_s`) |
|---|---:|---:|---:|---:|---:|
| DF2 `--spec 8` | 1 | -0.79% | 0.53% | 0/2 (1/2 < min A) | -0.56% |
| DF2 `--spec 8` | 4 | **+10.32%** | 1.07% | 2/2 | **+2.89%** (A-spread 0.61%, 2/2) |
| DF2 `--spec 8` | 8 | **+2.62%** | 0.47% | 2/2 | **+1.49%** (A-spread 0.43%, 2/2) |
| Plain `--spec 0` | 8 | -0.37% | 0.23% | 0/2 (2/2 < min A) | -0.13% |

  - c=1 is not touched by the cap (it applies only when 4 ≤ slots). The -0.79% comes from one B leg (B2 643.8 vs A 652.9–656.4) and is within the run-to-run band. Plain does not use `round_rows`' DF2 branch, so the -0.37% / -0.13% is a no-op control, below the 1% noise floor.
  - **Compared with other cards:** GB10 (48 SMs, internal run) gave +5.46% E2E at short-prompt c=4 and +2.62% E2E / +6.99% stream at 8K c=4. PRO 4500 (82 SMs, internal run) was REJECTED at c=4 (-1.58%). The 170-SM RTX 5090 **does gain**: +10.32% stream / +2.89% E2E at 8K c=4, and +2.62% / +1.49% at c=8.
  - Breakthrough bar (≥ +5% clean): met for per-stream decode at c=4 (+10.32%, A-spread 1.07%). Not met for E2E (+2.89%).
- **Not covered by this run (needed before a default flip):** with the explicit flag, the cap also applies at c ≥ 16 (`max(slots,16) == slots`). In parity, DF2 drafting dropped to 0 accepted drafts at c=16/32 (draft schedule changes, tokens still exact). c=16/32/64 speed was not benchmarked here. Run a c=16..64 DF2 bracket, or limit the cap to `4 ≤ slots < 8` as the sm_121 default does, before enabling the cap on sm_120.

## Setup

- **Candidate:** `private lab engine` `736b4dec48bc79e4ab8f7af3b73dd498aadd1dc1` (`neon/sm121-df2-window-cap-default-on-6278d542`). sm_120a CAS `5f16aa02d7f8a9334c37998a970e7ad9fee2fe9b3af6fe3e504efb6d44e6b2c2`. **Parent:** Unified RC2 `6278d54247f615a6103b7b917b87d6d173cfa13d`, toolchain-matched rebuild, CAS `fbc8f92d0cf46e0af668d907bd7b0c99eba7a0d5e081ae82ac818ecc109032a7`.
- **Build:** RTX PRO 4500 box CCD1 (`--cpuset-cpus=6-11,18-23`) inside `nvidia/cuda:13.0.2-devel-ubuntu24.04` (CUDA 13.0.88, GCC 13.3, glibc 2.39) via `tools/basalt_build.sh --force` (`build/docker_build-3f9a40.sh`). Zero builds on CPU host or RTX 5090 box, zero source/kernel edits. The existing host-toolchain RC2 CAS `32a97ea7` (Arch, GCC 15 / CUDA 13.4.92) needs `GLIBC_2.43` and does not load on RTX 5090 box (Debian 13, glibc 2.41), so both arms were rebuilt with the internal run container toolchain. `gpu_run.py` toolchain check: `match`.
- **Tier 0:** whole-binary `check-ptxas` fails for both arms on the same 762 pre-existing violations (sampler, ggml `mul_mat_q`, vision, dequant). Parent vs candidate: 8,201 / 8,201 kernels identical in registers, smem, stack and spills after normalizing anonymous-namespace hashes. 0 new violations. The diff is host-only (`qfn_round_rows.hpp`, `qfn_session.cpp`, `qfn_serve.cpp`, `qfn_engine.hpp`). CPU test `qwen4_df2_round_rows_test` passes (`build/tier0_summary.json`, `build/dctest-cand.log`).
- **Host:** RTX 5090 box, RTX 5090 32 GB, driver 610.43.02. Power limit read **450 W** (default 600 W), not modified (`host_env.txt`). Active-leg medians 446–451 W, SM 2,692–2,737 MHz, max 66 °C, the same on A and B legs.
- **Serving:** `serve.server` over the raw binary: `--max-context 8704 --max-running 32 --kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --expert-cache 10240 --resident-experts --expert-profile qwen4exp-40x256.prof --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --pool-workers 4 --prefill-cpu-share 0`. Base exp (both sides): `a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0,q80p_2048=1`. B adds `df2_c4_cap=16`. DF2 = `--spec 8 --dflash2 RadixArk--Qwen4-35B-A3B-Dflash2`. Per-leg commands are in `abba/<panel>/<leg>/command.txt` and `bench-command.txt`.
- **Bench:** `harness/speed_receipt.py --profile iterate`, 8K (`--calibrate-prompts`, cached calibration, ≤1% drift), 200 greedy tokens, code + structured × 2 reps, fresh server per leg. Decode and concurrency only.
- **Residency:** 10,240 / 10,240 expert slots on every leg, 0 CPU experts, 0 BWAIT. Peak VRAM for DF2 c≤8: A 23,690 MiB, B 23,573 MiB (-117 MiB). Plain is identical.

## Per-leg data (median per-stream decode tok/s, mean of code + structured)

| Panel | c | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|---:|
| DF2 | 1 | 656.40 | 655.27 | 643.76 | 652.91 |
| DF2 | 4 | 243.74 | 266.63 | 268.30 | 241.14 |
| DF2 | 8 | 159.50 | 163.37 | 163.20 | 158.75 |
| Plain | 8 | 146.38 | 145.88 | 145.47 | 146.05 |

E2E `median_agg_tok_s`: DF2 c=4 298.85 / 306.52 / 306.61 / 297.04; DF2 c=8 321.14 / 325.44 / 325.00 / 319.75. Full data is in `abba/analysis.json`. `median_agg_decode_tok_s` at c≥4 is not used: its A-spread is about 31% on both arms (an artifact of aggregate-decode windowing with staggered stream ends).

## Parity detail (`parity/spec{0,8}-summary.json`)

| Arm vs parent `fbc8f92d` | spec0 solo / batch | DF2 solo / batch |
|---|---|---|
| cand0 (`5f16aa02`, default flags) | 1,280/1,280 · 8,704/8,704 | 1,280/1,280 · 8,704/8,704 |
| cap16 (`5f16aa02` + `df2_c4_cap=16`) | 1,280/1,280 · 8,704/8,704 | 1,280/1,280 · 8,704/8,704 |

DF2 draft counters (accepted / offered as reported by `BDONE`): cand0 is identical to the parent at every width, which confirms the sm_120 no-op. cap16 changes the schedule at c=4 (595/190 vs 637/188), c=8 (1,275/1,186 vs 2,465/764), and c=16/32 (0 accepted, i.e. no drafting under the cap), with identical output tokens.

## Gates

- `parity/gate_pass.json`: fast_gate Tier 1 exact `--parity-first`, PASS.
- `parity/gate_tier2.json`: fast_gate Tier 2 exact `--parity-first` with perf from this ABBA (`abba/perf_for_gate.json`: c=1 stream 654.66 → 649.52 (-0.79%), c=8 E2E 320.45 → 325.22 (+1.49%), max regression 1.0%), PASS.
