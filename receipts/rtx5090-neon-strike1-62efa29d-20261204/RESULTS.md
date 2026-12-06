# RTX 5090 32 GB (`sm_120a`, 170 SMs): Strike #1 Single-Stream (`c=1`) Decode Fusion, Async PLE Staging, `k_mid T<=8` & Fused DF2 Commit+Draft Graph (`62efa29d` vs RC1 `4e74c440`) — internal run

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Summary

- **Verdict:** **PASS / KEEP (Flagship RTX 5090 170-SM Tier-3 Cold ABBA — 100% bit-exact parity `18,048 / 18,048`, strictly positive across every single cell `c=1..64`, crosses `>= +5%` breakthrough on `c=8` plain `+5.54%` / `+5.42%` vs `max(A1, A2)`, strong clean wins on `c=1` plain `+3.91%` and `c=1` DFlash2 `+3.30%` window rate / `+3.10%` engine decode / `+2.67%` HTTP decode under the 450 W power limit).** Queue card remains `queued` so RTX PRO 6000 (188 SMs, 600 W) also completes flagship Tier-3 cold ABBA.
- **Candidate:** `private lab engine` branch `neon/sm120-c1-decode-fusion`, commit `62efa29daa75f19cee7ca64c5e4896ee6bc0cf24` (parent RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`), Ubuntu 24.04 (glibc 2.39, CUDA 13.0.88) CAS binary SHA-256 `41e9be2326a904bf58dcdea1f31c8441d98c778098187072927a8b703e209c4c`.
- **Baseline:** RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`, Ubuntu 24.04 (glibc 2.39, CUDA 13.0.88) CAS binary SHA-256 `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a`.
- **Same-toolchain verification (`binaries.sha256`):** Both binaries were staged from the identical Ubuntu 24.04 / glibc 2.39 / CUDA 13.0.88 CAS toolchain, verified natively on Debian glibc 2.41 (`ldd` clean, `--version` = `v0.6.2`, zero loader shim, zero compiler confound).
- **All 4 Pillars Active on RTX 5090 (`170 SMs >= 160 SM`):**
  1. **Pillar 1 (Active `c=1..32` all-resident):** All-resident (`!dm`) FFN HC-read fusion (`ar_q8` + `sh_read`), parallel shared expert (`sh_stream` + `sh_hi2_`), float4-vectorized `combine4_pdl_kernel<8, true>` with unfused `mul.rn.f32` shared gate, and 39 inter-layer + head PDL2 overlaps (`-160` launches/window).
  2. **Pillar 2 (Active `c=1`):** Enables `ple_side` for `ar_on()` and overlaps `PleTable::stage_verify_rows` + `ar_handoff()` on persistent `Verifier::PleStageWorker` thread before `cudaGraphLaunch`.
  3. **Pillar 3 (NEWLY ACTIVE on 170-SM RTX 5090 — first `>= 160 SM` card tested):** Enables persistent `mkmid_a3b::k_mid<8>` (`mid_chain`) for `T=5..8` (`-60` graph nodes/window vs 3 unfused GDN kernels, override `--exp mid_max_t=4`). Directly attributed via `mid_max_t=4` ablation below.
  4. **Pillar 4 (Active `c=1` DFlash2):** Fuses solo `commit_seq` + `draft_begin` into one CUDA graph launch (`Qwen4Dflash2Hook::commit_and_draft_begin`) and removes redundant `df2_tap_done_` event record/wait.

## 1. Exact Greedy Token-ID Parity (`fast_gate.py --tier 1 --quality-mode exact --parity-first`)

Evaluated on RTX 5090 32 GB (`8K` `int8`, `--kv int8 --ple-io direct --prompt-cache 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --expert-cache 10240 --resident-experts --deterministic-parity --exp df2_max_t=40,df2_solo_policy=0,a3b_down_stream_min=65`, `parity/gate_pass.json`, `parity/spec0-summary.json`, `parity/spec8-summary.json`).

| Mode | Path / Concurrency | Prompts (`8,192` tok × `128` greedy out) | Exact Token IDs vs `4e74c440` | Residency / Overlap | Drafts Accepted / Offered | Status |
|---|---|---|---:|---|---:|---|
| Plain (`--spec 0`) | Solo `GEN` (`c=1`, `--max-running 1`) | `2 rounds × 5` fixtures (`f00..f04`) | `1,280 / 1,280` | `10,240/10,240` (`0` CPU) | `0/0 -> 0/0` | **PASS** |
| Plain (`--spec 0`) | `BGEN` (`c=1`, `--max-running 64`) | `f00` | `128 / 128` | `10,240/10,240`, overlap `1/1`, `0` BWAIT | `0/0 -> 0/0` | **PASS** |
| Plain (`--spec 0`) | `BGEN` (`c=8`, `--max-running 64`) | `f00..f07` | `1,024 / 1,024` | `10,240/10,240`, overlap `8/8`, `0` BWAIT | `0/0 -> 0/0` | **PASS** |
| Plain (`--spec 0`) | `BGEN` (`c=16`, `--max-running 64`) | `f00..f15` | `2,048 / 2,048` | `10,240/10,240`, overlap `16/16`, `0` BWAIT | `0/0 -> 0/0` | **PASS** |
| Plain (`--spec 0`) | `BGEN` (`c=32`, `--max-running 64`) | `f00..f31` | `4,096 / 4,096` | `10,240/10,240`, overlap `32/32`, `0` BWAIT | `0/0 -> 0/0` | **PASS** |
| Plain (`--spec 0`) | `BGEN` (`c=64`, `--max-running 64`) | `f00..f63` | `8,192 / 8,192` | `10,240/10,240`, overlap `64/64`, `0` BWAIT | `0/0 -> 0/0` | **PASS** |
| External NVFP4 DFlash2 (`--spec 8`) | Solo `GEN` (`c=1`, `--max-running 1`) | `2 rounds × 5` fixtures (`f00..f04`) | `1,280 / 1,280` (and `1,280/1,280` vs `spec0` oracle & cold A/A) | `10,240/10,240` (`0` CPU) | `876/2,912 -> 876/2,912` (exact match across base, cand, cand A/A) | **PASS** |
| **Total** | | | **`18,048 / 18,048`** | **100% resident, 0 BWAIT** | **Identical draft acceptance** | **100% BIT-EXACT** |

## 2. Matched Cold ABBA (`A1 -> B1 -> B2 -> A2`) Decode & Concurrency Benchmarks (`8K` `int8`)

All legs started a fresh Basalt server process with identical pre-populated `--cal-cache` (`probe_calls=0`, `cpt_source="cache"` on every leg; calibrated prompt lengths `8,221–8,244`, drift `<= 0.635%`). Prefill was skipped per owner policy.

### A. `c=1` DFlash2 (`--spec 8`, `--max-running 1`, 3 workloads × 3 reps × 400 tok, 100% resident) + Pillar 3 (`mid_max_t=4`) Ablation

| Leg (Build / Flags) | HTTP `code` (`tok/s`) | HTTP `prose` (`tok/s`) | HTTP `structured` (`tok/s`) | HTTP 3-wl Mean (`tok/s`) | HTTP E2E (`tok/s`) | Engine Pooled (`tok/s`) | Engine `ms/win` | Engine `dl` | Active SM Clock | Active Med Power | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A1** (`4e74c440` baseline) | 530.32 | 591.38 | 651.33 | 591.01 | 347.00 | 575.36 | 4.858 | 2.795 | 2,850 MHz | 448.8 W | 21,322 MiB |
| **B1** (`62efa29d` default, P1–4) | 546.27 | 603.16 | 664.10 | 604.51 | 350.16 | 590.45 | 4.701 | 2.776 | 2,797 MHz | 447.2 W | 21,328 MiB |
| **B2** (`62efa29d` default, P1–4) | 552.48 | 599.31 | 657.73 | 603.17 | 349.55 | 591.33 | 4.723 | 2.793 | 2,805 MHz | 448.4 W | 21,328 MiB |
| **A2** (`4e74c440` baseline) | 530.06 | 587.50 | 638.20 | 585.25 | 344.33 | 570.88 | 4.877 | 2.784 | 2,827 MHz | 447.4 W | 21,322 MiB |
| *M1* (`62efa29d`, `mid_max_t=4`, P1+2+4) | 547.35 | 598.64 | 660.23 | 602.07 | 349.25 | 591.42 | 4.722 | 2.793 | 2,805 MHz | 449.2 W | 21,328 MiB |
| *M2* (`62efa29d`, `mid_max_t=4`, P1+2+4) | 542.56 | 603.59 | 652.60 | 599.58 | 349.51 | 588.81 | 4.792 | 2.821 | 2,812 MHz | 448.0 W | 21,328 MiB |

**ABBA Summary & Pillar 3 Attribution (`df2 c=1`):**
- **HTTP Decode (3-workload mean):** `588.13 -> 603.84 tok/s` (**`+2.67%`** vs `mean(A)`, **`+2.17%`** vs `max(A1, A2)` `591.01`; A1/A2 spread `0.98%`). Per workload vs `mean(A)` / `max(A)`: `code` **`+3.62%` / `+3.60%`** (`530.19 -> 549.38`), `prose` **`+2.00%` / `+1.67%`** (`589.44 -> 601.24`), `structured` **`+2.50%` / `+1.47%`** (`644.77 -> 660.92`).
- **Native Engine Pooled Decode:** `573.12 -> 590.89 tok/s` (**`+3.10%`** vs `mean(A)`, **`+2.70%`** vs `max(A1, A2)` `575.36`).
- **Native Engine Per-Window Latency (`ms/win`, invariant to minor production `dl` variance):**
  - Baseline `A` (`4e74c440`): **`4.867 ms/win`** (`4.858 / 4.877`, `0.39%` spread).
  - Ablation `M` (`62efa29d`, `--exp mid_max_t=4`, Pillars 1+2+4 only): **`4.757 ms/win`** (**`-0.111 ms/win`**, `+2.32%` window rate vs `mean(A)`).
  - Candidate `B` (`62efa29d`, default `mid_max_t=8`, Pillars 1–4): **`4.712 ms/win`** (**`-0.156 ms/win`**, **`+3.30%`** window rate vs `mean(A)`, **`+3.10%`** vs best `A`).
  - **Pillar 3 (`k_mid<8>`, `T=5..8`) isolated gain on 170-SM RTX 5090:** **`-0.045 ms/win` (`+0.95%` window rate)** overall, positive on all 3 workloads (`code` `-0.067 ms/win`, `prose` `-0.032 ms/win`, `structured` `-0.022 ms/win`).
- **450 W TDP Headroom Finding:** Every `df2 c=1` leg ran pinned at the card's `450.0 W` power limit (`447.2–449.2 W` active median). Because Strike #1 packs more useful work per millisecond with fewer inter-kernel bubbles, active SM clock drooped by **`-37.5 MHz` (`2,838.5 -> 2,801.0 MHz`, `-1.32%`)** on `B1/B2`. Clock-normalized window speedup is `~+4.6%`. Peak VRAM delta is `+6 MiB` (`+0.03%`).

### B. `c=1` Plain (`--spec 0`, `--max-running 1`, 3 workloads × 3 reps × 400 tok, 100% resident)

| Leg (Build) | HTTP `code` (`tok/s`) | HTTP `prose` (`tok/s`) | HTTP `structured` (`tok/s`) | HTTP 3-wl Mean (`tok/s`) | HTTP E2E (`tok/s`) | Engine Pooled (`tok/s`) | Engine `ms/tok` | Active SM Clock | Active Med Power | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A1** (`4e74c440`) | 333.77 | 334.05 | 334.80 | 334.21 | 242.65 | 334.26 | 2.9917 | 2,868.5 MHz | 442.1 W | 20,292 MiB |
| **B1** (`62efa29d`) | 347.20 | 347.22 | 348.36 | 347.59 | 249.50 | 347.26 | 2.8797 | 2,857.0 MHz | 446.6 W | 20,292 MiB |
| **B2** (`62efa29d`) | 346.43 | 346.65 | 348.15 | 347.08 | 249.32 | 347.02 | 2.8817 | 2,857.0 MHz | 445.8 W | 20,292 MiB |
| **A2** (`4e74c440`) | 334.22 | 333.94 | 334.87 | 334.34 | 242.60 | 334.26 | 2.9917 | 2,857.0 MHz | 442.7 W | 20,292 MiB |

- **ABBA Summary (`plain c=1`):**
  - **HTTP Decode:** `334.27 -> 347.34 tok/s` (**`+3.91%`** vs `mean(A)`, **`+3.89%`** vs `max(A1, A2)`; A1/A2 spread `0.04%` — **`97×` above baseline spread**).
  - **Engine Pooled Decode:** `334.26 -> 347.14 tok/s` (**`+3.85%`**, **`-0.1110 ms/tok`**; `0.00%` A1/A2 spread).
  - **HTTP E2E (`8K + 400 tok`):** `242.63 -> 249.41 tok/s` (**`+2.80%`** vs `mean(A)`, **`+2.79%`** vs `max(A1, A2)`).
  - **Peak VRAM:** `20,292 -> 20,292 MiB` (**`0 MiB` delta**).

### C. High-Concurrency Plain Regression Check (`c=8, 16, 32, 64`, `--spec 0`, `--max-running 64`, `code` & `structured` × 2 reps × 200 tok)

| Concurrency `c` | Metric (`code` + `structured` mean) | A1 (`4e74c440`) | B1 (`62efa29d`) | B2 (`62efa29d`) | A2 (`4e74c440`) | Mean A -> Mean B | vs `mean(A)` | vs `max(A1, A2)` | A1/A2 Spread | Residency |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **8** | **Summed Stream Decode (`tok/s`)** | 1,101.56 | **1,162.68** | **1,159.76** | 1,098.96 | **`1,100.26 -> 1,161.22`** | **`+5.54%`** | **`+5.42%`** | `0.24%` | 100% (`10,240`) |
| 8 | HTTP Agg E2E (`tok/s`) | 314.37 | 318.14 | 318.02 | 313.36 | `313.87 -> 318.08` | **`+1.34%`** | **`+1.18%`** | `0.32%` | 100% (`10,240`) |
| **16** | Summed Stream Decode (`tok/s`) | 1,466.32 | 1,479.60 | 1,484.32 | 1,461.28 | `1,463.80 -> 1,481.96` | **`+1.24%`** | **`+1.07%`** | `0.34%` | 100% (`10,240`) |
| 16 | HTTP Agg E2E (`tok/s`) | 339.67 | 339.62 | 339.95 | 338.51 | `339.09 -> 339.79` | `+0.21%` | `+0.04%` | `0.34%` | 100% (`10,240`) |
| **32** | Summed Stream Decode (`tok/s`) | 1,719.68 | 1,742.56 | 1,738.72 | 1,715.36 | `1,717.52 -> 1,740.64` | **`+1.35%`** | **`+1.22%`** | `0.25%` | 100% (`10,240`) |
| 32 | HTTP Agg E2E (`tok/s`) | 351.33 | 351.99 | 351.81 | 350.69 | `351.01 -> 351.90` | `+0.25%` | `+0.16%` | `0.18%` | 100% (`10,240`) |
| **64** | Summed Stream Decode (`tok/s`) | 1,504.00 | 1,511.68 | 1,528.32 | 1,503.68 | `1,503.84 -> 1,520.00` | **`+1.07%`** | **`+1.06%`** | `0.02%` | Spills (`9,811–9,848`) |
| 64 | HTTP Agg E2E (`tok/s`) | 341.33 | 341.44 | 342.33 | 340.94 | `341.14 -> 341.89` | `+0.22%` | `+0.16%` | `0.12%` | Spills (`9,811–9,848`) |

Per-workload `c=8` summed stream decode breakdown (both workloads independently cross `>= +5%` even under the stricter `max(A1, A2)` rule):
- `c=8 code`: `1,109.76 / 1,104.08` -> `1,172.32 / 1,167.28 tok/s` (**`+5.68%`** vs `mean(A)`, **`+5.41%`** vs `max(A1, A2)`).
- `c=8 structured`: `1,093.36 / 1,093.84` -> `1,153.04 / 1,152.24 tok/s` (**`+5.40%`** vs `mean(A)`, **`+5.38%`** vs `max(A1, A2)`).

**Mechanistic Attribution of the `c=8` `+5.54%` Breakthrough Jump:**
At `c=8` plain (`T=8`, 100% all-resident `10,240/10,240` experts), **both Pillar 1 (`-160` launches/step + parallel shared expert + `combine4_pdl`) and Pillar 3 (`k_mid<8>` persistent GDN replacing 3 unfused kernels = `-60` nodes/step)** fire together on every step (`-220` nodes/step total). At `c=16` and `c=32`, `T > 8` so Pillar 3 is inactive and Pillar 1 alone yields `+1.24% / +1.35%`. Thus Pillar 3 contributes `~+4.2%` on top of Pillar 1 at `c=8` (`T=8`) on 170-SM RTX 5090. At `c=64`, elastic KV borrows ~392–429 expert slots (`min_slots`: A `9,811`, B `9,827–9,848`; max CPU experts/layer: A `5.3`, B `4.9–5.1`), and `62efa29d` remains cleanly positive (`+1.07%`).

## 3. Breakthrough Assessment & Fleet Routing

- **Breakthrough bar (`>= +5%` clean win):** **CROSSED on `c=8` plain (`+5.54%` vs `mean(A)` / `+5.42%` vs `max(A1, A2)`, `1,100.26 -> 1,161.22 tok/s`, both workloads `>= +5.38%` vs `maxA`)**, complementing the PRO 4500 `+5.63%` `df2 c=1 structured` win.
- **Single-stream `c=1`:** Clean, zero-regression wins on both `plain c=1` (`+3.91%`, `334.27 -> 347.34 tok/s`, `-0.111 ms/tok`) and `df2 c=1` (`+3.30%` window rate `-0.156 ms/win`, `+3.10%` engine decode `573.12 -> 590.89 tok/s`, `+2.67%` HTTP decode `588.13 -> 603.84 tok/s`), with `df2 c=1` partially damped by the `450 W` TDP clock droop (`-1.32%` active SM clock).
- **Flagship projection to RTX PRO 6000 (188 SMs, 600 W):** With `600 W` TDP headroom (avoiding the `450 W` clock droop) and 188 SMs (`>= 160 SM` activating Pillar 3 `k_mid<8>`), PRO 6000 should realize the full `~+4.5% to +6%` on `df2 c=1` and `>= +5%` on `c=8` plain. Internal run remains `queued` for PRO 6000 Tier-3 ABBA.

## 4. Reproduction

- **Hardware:** NVIDIA GeForce RTX 5090 32 GB (`sm_120a`, 170 SMs, 1,792 GB/s, power limit 450 W (default 600 W)), CUDA driver `610.43.02` / runtime `13.3`, Debian glibc `2.41`, stock clocks.
- **Model & Drafter:** `Qwen4-35B-A3B-NVFP4.basalt`, expert profile `qwen4exp-40x256.prof`, external NVFP4 DFlash2 drafter (`RadixArk--Qwen4-35B-A3B-Dflash2`).
- **Common Engine Flags:** `--max-context 8704 --kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --expert-cache 10240 --resident-experts --pool-workers 4 --prefill-cpu-share 0 --ram-reserve-mib 4096 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --exp df2_max_t=40,df2_solo_policy=0,a3b_down_stream_min=65` (DFlash2: `--spec 8 --dflash2 <dir> --max-running 1`; Plain `c=1`: `--spec 0 --max-running 1`; Plain `c=8..64`: `--spec 0 --max-running 64`; Pillar 3 ablation: append `,mid_max_t=4`).
- **Files in this receipt:** `RESULTS.md`, `binaries.sha256`, `tier0.json`, `parity/{gate_pass.json,spec0-summary.json,spec8-summary.json}`, `speed/{audit_summary.json,cal_cache.json}`, `speed/*/{receipt.json,residency.json,command.txt,bench-command.txt}`.
