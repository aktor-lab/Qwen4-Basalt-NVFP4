# RTX 5090 32 GB (`sm_120a`, 170 SMs): A112 Reclamation — Decoupled Resident `sh_read` + `nat_xq` Fusion (`1e0c6ed9` vs RC1 `4e74c440`) — internal run

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Summary

- **Verdict:** **PASS / KEEP (Clean, strictly positive exact-parity win across every measured cell `c=1..32` in both Plain and DFlash2 on RTX 5090 32 GB — 100% bit-exact greedy parity `8,704 / 8,704`, zero regressions, `-2` to `-28 MiB` lower peak VRAM; does NOT cross the `>= +5%` pooled breakthrough bar vs `max(A1, A2)` and is NOT a new RTX 5090 card champion vs Strike #1 `62efa29d` / Strike #2 `9fcf99f2`).** Kept queued (`status=queued`) for flagship RTX PRO 6000 (`RTX PRO 6000 box`) Tier-3 verification.
  - **8K Plain (`--spec 0`, `c=1, 8`, cold `A1->B1->B2->A2`):**
    - **`c=1` Decode:** `333.65 -> 345.87 tok/s` (**`+3.66%`** vs `mean(A)` / **`+3.62%`** vs `max(A1, A2)`, `0.08%` A-spread — `45×` above noise; engine `3.0099 -> 2.9022 ms/tok`, **`-0.1077 ms/tok`**; HTTP E2E `+2.25%` / `+2.22%`).
    - **`c=8` Summed Stream Decode:** `1,152.10 -> 1,204.46 tok/s` (**`+4.54%`** vs `mean(A)` / **`+3.64%`** vs `max(A1, A2)`, HTTP E2E `+1.58%` / `+1.29%`; `code` reaches `+5.10%` vs `mean(A)` / `+4.96%` vs `max(A1, A2)`, `1,121.56 -> 1,178.80 tok/s`).
  - **8K DFlash2 (`--spec 8`, `c=1, 4, 8`, cold `A1->B1->B2->A2`):**
    - **`c=1` Decode:** `623.43 -> 645.50 tok/s` (**`+3.54%`** vs `mean(A)` / **`+2.42%`** vs `max(A1, A2)`, HTTP E2E `+1.55%` / `+0.89%`; engine pooled `610.17 -> 630.51 tok/s`, **`+3.33%`**, window latency `5.171 -> 5.047 ms/win`, **`-0.1244 ms/win`**, `structured` `675.37 -> 700.17 tok/s`, **`+3.67%` / `+2.94%`**).
    - **`c=4` Summed Stream Decode:** `939.55 -> 954.88 tok/s` (**`+1.63%`** vs `mean(A)` / **`+0.99%`** vs `max(A1, A2)`, HTTP E2E `+1.14%` / `+0.82%`, engine `ms/win` `21.348 -> 21.020 ms/win`, `-1.54%`).
    - **`c=8` Summed Stream Decode:** `1,245.60 -> 1,279.54 tok/s` (**`+2.72%`** vs `mean(A)` / **`+2.12%`** vs `max(A1, A2)`, `1.19%` spread, HTTP E2E `+0.88%` / `+0.68%`; `code` `+2.32% / +2.03%`, `structured` `+3.09% / +2.20%`).
  - **8K `c=16 / 32` 32 GB Fit + Speed Check (`A1->B->A2`, `--max-running 32`, `code`):** All 4 cells fit cleanly inside 32 GB VRAM with `10,240/10,240` resident experts (`0.0` CPU experts) and are strictly faster on `1e0c6ed9`:
    - Plain `c=16`: `1,420.16 -> 1,456.16 tok/s` (**`+2.53%` / `+2.47%`**, E2E `+0.85%`, VRAM `25,894 -> 25,888 MiB`).
    - Plain `c=32`: `1,718.56 -> 1,756.16 tok/s` (**`+2.19%` / `+2.18%`**, E2E `+0.79%`, VRAM `25,894 -> 25,888 MiB`).
    - DFlash2 `c=16`: `1,376.56 -> 1,433.12 tok/s` (**`+4.11%` / `+1.91%`**, E2E `+0.82%`, VRAM `27,684 -> 27,680 MiB`).
    - DFlash2 `c=32`: `1,684.48 -> 1,708.16 tok/s` (**`+1.41%` / `+1.10%`**, E2E `+0.71%`, VRAM `27,684 -> 27,680 MiB`).
- **Candidate:** `private lab engine` branch `opt/qwen4-rc1-resident-shread-natxq`, commit `1e0c6ed9100f2d01fe9c7ff95981c249fabb184e` (parent RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`), CAS binary SHA-256 `7871189817ceb1fd79fa075eeb4d11c7a268d680c522f995907a42964dc052db` (Tier-0 PASS, `sm_120a`, GCC 15.2.0 / CUDA 13.1.115).
- **Baseline:** RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`, CAS binary SHA-256 `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a` (Ubuntu 24.04 / GCC 13.3 / CUDA 13.0.88).
- **Loader & Toolchain Disclosure (`binaries.sha256`):** Both pre-built CAS binaries matched their pinned SHA-256 digests verbatim (zero local builds). Because candidate `78711898...` requires `GLIBC_2.43` while the RTX 5090 host runs Debian glibc `2.41`, **both** baseline and candidate were invoked through the identical isolated `glibc-2.43` loader wrapper (`ld-linux-x86-64.so.2 --library-path <compat> <bin>`, both reporting `v0.6.2`). Note that the supplied CAS pair retains a GCC 13.3 / CUDA 13.0.88 (baseline) vs GCC 15.2.0 / CUDA 13.1.115 (candidate) toolchain difference, matching the pair screened in PRO 4500 internal run; however, the measured `-0.108 ms/tok` (`plain c=1`) and `-0.124 ms/win` (`df2 c=1`) directly match the physics of eliminating 160 kernel launches/window and align closely with Strike #1's same-toolchain Pillar 1 gain (`-0.111 ms/tok` on `plain c=1`, internal run).

## 1. Direct Independent CUDA Diff & Tier-0 Static Audit (`4e74c440..1e0c6ed9`)

- **Diff (`4 files, +31/-19`):** `native_moe.hpp` (`+4/-2`), `record_layer.cpp` (`+10/-2`), `record_moe.cpp` (`+2/-2`), `native_moe.cu` (`+15/-13`).
- **Mechanism:** Decouples `hc_fused_read` `sh_read` + `nat_xq` production from `dm == true` in 100%-resident (`!dm && v_.ar_on()`) mode across all decode widths `n <= kVerifyMaxT` (`1..64`), eliminating 160 redundant launches/window (`40×` routed `Q8_1` quant, `40×` shared `Q8_1` quant, `40×` shared gate GEMV, `40×` `sigmoid_scale_rows`), overlapping shared gate/up on `sh_stream` + `sh_hi2_`, and applying `sh_gate[tk]` in `combine()` via inline PTX `mul.rn.f32` (`sh_mul`) to prevent FMA contraction and preserve bit-exact IEEE-754 rounding.
- **Tier-0 (`tier0.json`, `sm_120a`):** All 6 kernels in `native_moe.cu` report **`0 B` stack, `0` spill stores, `0` spill loads**, `40` regs (`combine`) / `40–96` regs (`dm_combine*`), **`64 B` max static SMEM** (`<= 101,376 B` Blackwell ceiling), `new_or_increased_stack_spill_records: []`.

## 2. Exact Greedy Token-ID Parity (`fast_gate.py --tier 1 --quality-mode exact --parity-first`)

Evaluated on RTX 5090 32 GB (`--kv int8 --ple-io direct --prompt-cache 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --expert-cache 10240 --resident-experts --deterministic-parity --exp df2_max_t=40,df2_solo_policy=0,a3b_down_stream_min=65`, `parity/gate_pass.json`, `parity/spec0-summary.json`, `parity/spec8-summary.json`).

| Mode | Path / Concurrency | Prompts (`8,192` tok × `128` greedy out) | Exact Token IDs vs `4e74c440` | Drafts Accepted / Offered (`Base -> Cand`) | Residency / Overlap | Status |
|---|---|---|---:|---|---|---|
| Plain (`--spec 0`) | Solo `GEN` (`c=1`, `--max-running 1`) | `2 × 5` fixtures (`f00..f04`) | `1,280 / 1,280` | `0/0 -> 0/0` | `10,240/10,240` (`0` CPU) | **PASS** |
| Plain (`--spec 0`) | `BGEN` (`c=8`, `--max-running 16`) | `f00..f07` | `1,024 / 1,024` | `0/0 -> 0/0` | `10,240/10,240`, overlap `8/8`, `0` BWAIT | **PASS** |
| Plain (`--spec 0`) | `BGEN` (`c=16`, `--max-running 16`) | `f00..f15` (`T=16 > MAXT=8`) | `2,048 / 2,048` | `0/0 -> 0/0` | `10,240/10,240`, overlap `16/16`, `0` BWAIT | **PASS** |
| DFlash2 (`--spec 8`) | Solo `GEN` (`c=1`, `--max-running 1`) | `2 × 5` fixtures (`f00..f04`) | `1,280 / 1,280` (+ vs `spec_0` oracle & cold A/A) | `876/2,912 -> 876/2,912` (exact match) | `10,240/10,240` (`0` CPU) | **PASS** |
| DFlash2 (`--spec 8`) | `BGEN` (`c=8`, `--max-running 16`) | `f00..f07` (DF2 active) | `1,024 / 1,024` | `639/1,163 -> 639/1,163` (`391` rounds, exact) | `10,240/10,240`, overlap `8/8`, `0` BWAIT | **PASS** |
| DFlash2 (`--spec 8`) | `BGEN` (`c=16`, `--max-running 16`) | `f00..f15` (`T=16 > MAXT=8`) | `2,048 / 2,048` | `1,055/1,702 -> 1,055/1,702` (`1,012` rounds, exact) | `10,240/10,240`, overlap `16/16`, `0` BWAIT | **PASS** |
| **Total** | | | **`8,704 / 8,704`** | **100% identical drafts at `c=1, 8, 16`** | **100% resident, `0` BWAIT, `0` mismatches** | **100% BIT-EXACT** |

## 3. Matched Cold ABBA (`A1 -> B1 -> B2 -> A2`) Decode & Concurrency Benchmarks (`8K` `int8`)

Every leg launched a fresh Basalt server process with identical pre-populated `--cal-cache` (`probe_calls=0`, `cpt_source="cache"`, `valid=true`, calibrated prompt lengths `8,232–8,244`, drift `<= 0.635%`). Prefill was skipped per owner policy. Every single leg remained 100% VRAM resident (`10,240/10,240` expert slots, `0.0` CPU experts/layer, zero-doorbell graph).

### A. 8K `int8` DFlash2 (`--spec 8`, `--max-running 8`, `--max-context 8704`, `--profile iterate`, `code` & `structured` × 2 reps × 200 tok)

| Concurrency `c` | Metric (`code` + `structured` mean) | A1 (`4e74c440`) | B1 (`1e0c6ed9`) | B2 (`1e0c6ed9`) | A2 (`4e74c440`) | Mean A -> Mean B | vs `mean(A)` | vs `max(A1, A2)` | A1/A2 Spread | Residency |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | **HTTP Decode (`tok/s`)** | 630.22 | **633.30** | **657.69** | 616.63 | **`623.43 -> 645.50`** | **`+3.54%`** | **`+2.42%`** | `2.18%` | `10,240` (`0` CPU) |
| 1 | HTTP `code` / `structured` (`tok/s`) | 589.85 / 670.59 | 572.73 / 693.87 | 608.92 / 706.47 | 553.13 / 680.14 | `571.49->590.83` / `675.37->700.17` | `+3.38%` / `+3.67%` | `+0.17%` / `+2.94%` | `6.43%` / `1.41%` | `10,240` |
| 1 | HTTP E2E (`tok/s`) | 250.48 | 251.50 | 256.34 | 249.62 | `250.05 -> 253.92` | **`+1.55%`** | **`+0.89%`** | `0.34%` | `10,240` |
| 1 | Engine Pooled Decode (`tok/s`) / `ms/win` | 619.48 / 5.070 | 618.75 / 5.127 | 642.27 / 4.967 | 600.85 / 5.273 | **`610.17 -> 630.51`** / **`5.171 -> 5.047`** | **`+3.33%`** / **`-2.41%`** | **`+1.78%`** / **`-0.45%`** | `3.05%` | `10,240` |
| **4** | **Summed Stream Decode (`tok/s`)** | 945.54 | **948.78** | **960.98** | 933.56 | **`939.55 -> 954.88`** | **`+1.63%`** | **`+0.99%`** | `1.28%` | `10,240` (`0` CPU) |
| 4 | HTTP Agg E2E (`tok/s`) | 300.91 | 302.50 | 304.24 | 298.99 | `299.95 -> 303.37` | **`+1.14%`** | **`+0.82%`** | `0.64%` | `10,240` |
| 4 | Engine `ms/win` (16 req mean) | 21.280 | **20.999** | **21.041** | 21.417 | **`21.348 -> 21.020`** | **`-1.54%`** | **`-1.22%`** | `0.64%` | `10,240` |
| **8** | **Summed Stream Decode (`tok/s`)** | 1,238.20 | **1,278.40** | **1,280.68** | 1,253.00 | **`1,245.60 -> 1,279.54`** | **`+2.72%`** | **`+2.12%`** | `1.19%` | `10,240` (`0` CPU) |
| 8 | HTTP `code` / `structured` (`tok/s`) | 1,164.48 / 1,311.92 | 1,191.44 / 1,365.36 | 1,198.16 / 1,363.20 | 1,171.04 / 1,334.96 | `1,167.76->1,194.80` / `1,323.44->1,364.28` | `+2.32%` / `+3.09%` | `+2.03%` / `+2.20%` | `0.56%` / `1.74%` | `10,240` |
| 8 | HTTP Agg E2E (`tok/s`) | 318.88 | **322.29** | **322.42** | 320.18 | `319.53 -> 322.36` | **`+0.88%`** | **`+0.68%`** | `0.41%` | `10,240` |

- **DF2-8K Telemetry (`board.csv`):** Peak VRAM `22,918 / 22,890 / 22,894 / 22,918 MiB` (`-24..-28 MiB` leaner on candidate); active median SM clock `2,737 / 2,730 / 2,715 / 2,737 MHz` (`-14.5 MHz` under the `450 W` TDP limit, active median power `446.1–449.2 W`, max temp `65–66°C`).
- **DF2 `c=1` Per-Rep Audit:** On `structured`, all 4 candidate reps are strictly faster (`5.155 / 5.186 / 5.080 / 5.225 ms/win`, mean `5.161 ms/win` vs baseline `5.187 / 5.373 / 5.270 / 5.465 ms/win`, mean `5.324 ms/win`, **`-0.1626 ms/win`**). On `code`, single-rep production `acc` variance (`49–50%` on `B1`/`A2` vs `58–62%` on `A1`/`B2`) widens the `code` A1/A2 spread (`6.43%`), while matched-acceptance pairs confirm the same win (`B1` vs `A2`: `560.6 vs 540.6 tok/s`, `+3.70%`; `B2` vs `A1`: `595.8 vs 576.2 tok/s`, `+3.40%`).

### B. 8K `int8` Plain (`--spec 0`, `--max-running 8`, `--max-context 8704`, `--profile iterate`, `code` & `structured` × 2 reps × 200 tok)

| Concurrency `c` | Metric (`code` + `structured` mean) | A1 (`4e74c440`) | B1 (`1e0c6ed9`) | B2 (`1e0c6ed9`) | A2 (`4e74c440`) | Mean A -> Mean B | vs `mean(A)` | vs `max(A1, A2)` | A1/A2 Spread | Residency |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | **HTTP Decode (`tok/s`)** | 333.51 | **345.77** | **345.97** | 333.79 | **`333.65 -> 345.87`** | **`+3.66%`** | **`+3.62%`** | `0.08%` | `10,240` (`0` CPU) |
| 1 | HTTP `code` / `structured` (`tok/s`) | 332.98 / 334.05 | 345.29 / 346.26 | 345.77 / 346.16 | 333.52 / 334.07 | `333.25->345.53` / `334.06->346.21` | `+3.68%` / `+3.64%` | `+3.60%` / `+3.63%` | `0.16%` / `0.01%` | `10,240` |
| 1 | HTTP E2E (`tok/s`) | 186.64 | **190.90** | **190.94** | 186.78 | `186.71 -> 190.92` | **`+2.25%`** | **`+2.22%`** | `0.07%` | `10,240` |
| 1 | Engine Pooled Decode (`tok/s`) / `ms/tok` | 332.05 / 3.012 | **344.45 / 2.903** | **344.73 / 2.901** | 332.48 / 3.008 | **`332.27 -> 344.59`** / **`3.010 -> 2.902`** | **`+3.71%`** / **`-3.58%`** | **`+3.64%`** / **`-3.52%`** | `0.13%` | `10,240` |
| **8** | **Summed Stream Decode (`tok/s`)** | 1,142.08 | **1,203.00** | **1,205.92** | 1,162.12 | **`1,152.10 -> 1,204.46`** | **`+4.54%`** | **`+3.64%`** | `1.74%` | `10,240` (`0` CPU) |
| 8 | HTTP `code` / `structured` (`tok/s`) | 1,120.00 / 1,164.16 | 1,176.32 / 1,229.68 | 1,181.28 / 1,230.56 | 1,123.12 / 1,201.12 | `1,121.56->1,178.80` / `1,182.64->1,230.12` | **`+5.10%`** / `+4.01%` | `+4.96%` / `+2.41%` | `0.28%` / `3.13%` | `10,240` |
| 8 | HTTP Agg E2E (`tok/s`) | 317.91 | **323.70** | **324.06** | 319.77 | `318.84 -> 323.88` | **`+1.58%`** | **`+1.29%`** | `0.58%` | `10,240` |

- **Plain-8K Telemetry (`board.csv`):** Peak VRAM `21,594 / 21,594 / 21,598 / 21,598 MiB` (`0 MiB` delta); active median SM clock `2,737 / 2,737 / 2,730 / 2,737 MHz`; active median power `445.8–450.3 W`; max temp `66°C`.

### C. Quick 8K `c=16 / 32` 32 GB Fit & Speed Check (`A1 -> B -> A2`, `--max-running 32`, `--max-context 8704`, `code` × 1 rep × 200 tok)

| Mode | `c` | Metric (`code`) | A1 (`4e74c440`) | B (`1e0c6ed9`) | A2 (`4e74c440`) | Mean A -> B | vs `mean(A)` | vs `max(A1, A2)` | Peak VRAM (A1 / B / A2 MiB) | Residency |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| **DFlash2** | 16 | Summed Stream Decode (`tok/s`) | 1,406.24 | **1,433.12** | 1,346.88 | `1,376.56 -> 1,433.12` | **`+4.11%`** | **`+1.91%`** | 27,682 / **27,680** / 27,686 | `10,240` (`0` CPU) |
| **DFlash2** | 16 | HTTP Agg E2E (`tok/s`) | 327.09 | **328.35** | 324.28 | `325.68 -> 328.35` | `+0.82%` | `+0.39%` | 27,682 / 27,680 / 27,686 | `10,240` |
| **DFlash2** | 32 | Summed Stream Decode (`tok/s`) | 1,679.36 | **1,708.16** | 1,689.60 | `1,684.48 -> 1,708.16` | **`+1.41%`** | **`+1.10%`** | 27,682 / **27,680** / 27,686 | `10,240` (`0` CPU) |
| **DFlash2** | 32 | HTTP Agg E2E (`tok/s`) | 341.15 | **343.59** | 341.19 | `341.17 -> 343.59` | `+0.71%` | `+0.70%` | 27,682 / 27,680 / 27,686 | `10,240` |
| **Plain** | 16 | Summed Stream Decode (`tok/s`) | 1,419.20 | **1,456.16** | 1,421.12 | `1,420.16 -> 1,456.16` | **`+2.53%`** | **`+2.47%`** | 25,894 / **25,888** / 25,894 | `10,240` (`0` CPU) |
| **Plain** | 16 | HTTP Agg E2E (`tok/s`) | 335.78 | **338.92** | 336.36 | `336.07 -> 338.92` | `+0.85%` | `+0.76%` | 25,894 / 25,888 / 25,894 | `10,240` |
| **Plain** | 32 | Summed Stream Decode (`tok/s`) | 1,718.40 | **1,756.16** | 1,718.72 | `1,718.56 -> 1,756.16` | **`+2.19%`** | **`+2.18%`** | 25,894 / **25,888** / 25,894 | `10,240` (`0` CPU) |
| **Plain** | 32 | HTTP Agg E2E (`tok/s`) | 351.98 | **354.70** | 351.83 | `351.90 -> 354.70` | `+0.79%` | `+0.77%` | 25,894 / 25,888 / 25,894 | `10,240` |

*Note on `highc-plain-B` log capture:* The shared engine log rotated at 10 MiB right at `highc-plain-B` startup (`01:16`); direct verification of the rotated `engine.log` (`723` lines in the `01:16` window) confirmed `10,240/10,240` expert slots, `0.0` CPU experts, and `zero-doorbell graph`.

## 4. Breakthrough & Card Champion Assessment

- **`>= +5%` Breakthrough?** **No** on the pooled `max(A1, A2)` bar (`plain c=8` `+4.54%` vs `mean(A)` / `+3.64%` vs `max(A1, A2)`; `plain c=1` `+3.66%` / `+3.62%`; `df2 c=1` `+3.54%` / `+2.42%`; `df2 c=8` `+2.72%` / `+2.12%`). Only the single `plain c=8 code` cell touches `+5.10%` vs `mean(A)` (`+4.96%` vs `max(A1, A2)`).
- **New RTX 5090 Card Champion?** **No.** Standalone `1e0c6ed9` cleanly isolates the reclaimed A112 `sh_read + nat_xq` pillar (`-160` launches/window, `-0.108 ms/tok` plain `c=1`, `-0.124 ms/win` DF2 `c=1`, strictly positive across `c=1..32`), confirming it accounts for nearly all of `plain c=1` speedup (`-0.108` vs Strike #1's `-0.111 ms/tok`). However, the current RTX 5090 champions remain **Strike #1 (`62efa29d`, internal run)** for `c=1..8` (`plain c=1` `+3.91%`, `plain c=8` `+5.54%` via Pillar 1 + `k_mid<8>` + async PLE + fused DF2 commit+draft) and **Strike #2 (`9fcf99f2`, internal run)** for `c=16..64` (`c=32` DF2 `+8.10%`, `c=64` DF2 E2E `+18.39%` / pure decode `+110.3%`).
- **Queue Routing:** Internal run remains `status=queued` for flagship RTX PRO 6000 (`RTX PRO 6000 box`, 188 SMs, 600 W) Tier-3 verification.

## 5. Reproduction

- **Hardware:** NVIDIA GeForce RTX 5090 32 GB (`sm_120a`, 170 SMs, 1,792 GB/s, power limit 450 W (default 600 W)), stock clocks.
- **Model & Drafter:** `Qwen4-35B-A3B-NVFP4.basalt`, expert profile `qwen4exp-40x256.prof`, external NVFP4 DFlash2 drafter (`RadixArk--Qwen4-35B-A3B-Dflash2`).
- **Common Engine Flags:** `--kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --pool-workers 4 --prefill-cpu-share 0 --ram-reserve-mib 4096 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --max-context 8704 --exp df2_max_t=40,df2_solo_policy=0,a3b_down_stream_min=65` (DFlash2: `--spec 8 --dflash2 <dir>`; Plain: `--spec 0`; `df2-8k`/`plain-8k`: `--max-running 8`; `highc-fit`: `--max-running 32`).
- **Files in this receipt:** `RESULTS.md`, `binaries.sha256`, `tier0.json`, `parity/{gate_pass.json,spec0-summary.json,spec8-summary.json}`, `speed/{audit_summary.json,cal_cache.json}`, `speed/*/{receipt.json,residency.json,leg_done.json,command.txt,bench-command.txt}`.
