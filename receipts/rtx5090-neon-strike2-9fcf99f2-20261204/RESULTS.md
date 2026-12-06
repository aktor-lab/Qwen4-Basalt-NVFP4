# RTX 5090 32 GB (`sm_120a`, 170 SMs): Strike #2 High-Concurrency (`c=8..64`) Fusion Stack, Sync/Graph Collapse, DFlash2 `c>=8` Crossover & 32 GB Elastic-KV Expert-Residency Floor (`9fcf99f2` vs RC1 `4e74c440`) — internal run

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Summary

- **Verdict:** **PASS / KEEP (MAJOR BREAKTHROUGH across both pure fully-resident high-C kernel fusion AND 32 GB VRAM residency-cliff elimination — 100% bit-exact greedy parity `37,344 / 37,344` across `c=1,4,8,16,32,64` plain + DFlash2 + post-batch & live mid-flight `c=16->c=1` / `c=64->c=1` decongestion ring resets).**
  - **8K `c=64` DFlash2 (32 GB residency cliff):** Eliminates expert eviction (`8,420 -> 10,240/10,240` slots, `18.6 -> 0.0` CPU experts/layer, `9 -> 0` doorbell flips via `kv_expert_floor=-1` auto RAM KV preempt/resume). **HTTP Agg E2E jumps `290.8 -> 344.2 tok/s` (`+18.39%` vs `mean(A)` / `+18.22%` vs `max(A1, A2)`, `0.29%` A-spread — `63×` above noise)**; prefill-subtracted pure batch decode wall drops `13.16 -> 6.26 s` (**`972.9 -> 2,046.2 tok/s`, `+110.3%` / `2.10×`**); active per-stream decode jumps `14.23 -> 42.78 tok/s` (`+200.65%`, `3.01×`).
  - **8K `c=64` Plain (32 GB residency cliff):** Eliminates expert eviction (`9,814–9,820 -> 10,240/10,240` slots, `5.0 -> 0.0` CPU experts/layer, `8 -> 0` doorbell flips). **HTTP Agg E2E jumps `340.7 -> 353.9 tok/s` (`+3.86%` / `+3.83%` vs `maxA`, `0.06%` spread)**; prefill-subtracted pure batch decode improves **`1,848.3 -> 2,295.1 tok/s` (`+24.2%`)**; active per-stream decode jumps `23.56 -> 33.17 tok/s` (`+40.79%`).
  - **Pure fully-resident kernel fusion breakthroughs (`10,240/10,240` experts, `0` CPU experts, `0` preempts on BOTH A & B):**
    - **8K `c=32` DFlash2 (`df2_busy_slots=8` + wide fusion stack):** `1,700.6 -> 1,838.3 tok/s` (**`+8.10%`** vs `meanA` / **`+8.01%`** vs `maxA`, `0.16%` spread; E2E `+1.83%`).
    - **2K `c=64` Plain (isolated `M=64` wide fusion stack):** `1,916.2 -> 2,056.8 tok/s` (**`+7.34%`** vs `meanA` / **`+7.23%`** vs `maxA`, `0.20%` spread; E2E **`+4.12%`**; steady-state engine `between windows` collapses `0.42 -> 0.04 ms` `-90%`; 64-row graph shrinks `10.0 -> 4.0 MiB` `-60%`; active SM clock rises `+85–105 MHz` under the 450 W TDP limit).
    - **8K `c=32` Plain (isolated `M=32` wide fusion stack):** `1,719.8 -> 1,818.2 tok/s` (**`+5.72%`** vs `meanA` / **`+5.70%`** vs `maxA`, `0.05%` spread; E2E `+1.08%`).
    - **8K `c=16` DFlash2 / Plain:** **`+4.48%`** (`1,432.9 -> 1,497.1`, E2E `+1.92%`) and **`+2.41%`** (`1,477.7 -> 1,513.3`, E2E `+0.50%`).
    - **8K `c=4` DFlash2:** **`+1.98%`** (`934.1 -> 952.6`, E2E `+0.63%`, DFlash2 remains active below `df2_busy_slots=8`).
  - **Low-C neutral check:** `8K c=1` plain `-0.36%` (`333.1 -> 331.9`); `8K c=1` DFlash2 engine window latency **`5.126 -> 5.114 ms/win` (`-0.24%`, neutral/slightly faster)** while single-rep 200-tok `dl` variance on `B2 structured r0` (`dl=2.5` vs `3.4–3.5`) gave `-3.45%` headline tok/s; `8K c=8` plain `-0.54%`; `8K c=8` DFlash2 sits at the `df2_busy_slots=8` boundary (`+0.33%` E2E, `-2.11%` per-stream×8); `8K c=4` plain `-1.30%` stream / `-0.58%` E2E.
- **Candidate:** `private lab engine` branch `neon/sm120-high-c-fusion-stack`, commit `9fcf99f297383bf884e5a7d90bccd8a699cfeae8` (parent RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`), Ubuntu 24.04 (glibc 2.39, CUDA 13.0.88) CAS binary SHA-256 `077d82a37156ccd911f968c0b8fa6e5352ee30a4244604f923d66273a278b5f3`.
- **Baseline:** RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`, Ubuntu 24.04 (glibc 2.39, CUDA 13.0.88) CAS binary SHA-256 `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a`.
- **Same-toolchain verification (`binaries.sha256`):** Both binaries were staged from the identical Ubuntu 24.04 / glibc 2.39 / CUDA 13.0.88 CAS build, verified natively on Debian glibc 2.41 (`ldd` clean, `--version` = `v0.6.2`, zero loader shim, zero compiler confound).

## 1. Exact Greedy Token-ID Parity (`fast_gate.py --tier 1 --quality-mode exact --parity-first`)

Evaluated on RTX 5090 32 GB (`--kv int8 --ple-io direct --prompt-cache 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --expert-cache 10240 --resident-experts --deterministic-parity --exp df2_max_t=40,df2_solo_policy=0,a3b_down_stream_min=65`, `parity/gate_pass.json`, `parity/spec0-summary.json`, `parity/spec8-summary.json`).

Under `--deterministic-parity`, Basalt disables elastic KV (`static decode residency`) and allocates `max_context` KV upfront per slot, so 64-slot 8K DFlash2 exceeds 32 GB on baseline `4e74c440` (`out of VRAM for per-slot KV rings`). DFlash2 batch parity is therefore split cleanly into 8K `c=1,4,8,16,32` + `c=16->c=1` decongestion (`--max-running 32`) and 2K `c=64` + `c=64->c=1` decongestion (`--max-running 64`), with all multi-slot rounds ordered without preceding solo `c=1` rounds to avoid RC1 `4e74c440`'s pre-existing internal run solo-to-batch slot-0 deferred-commit bug.

| Mode | Path / Concurrency | Prompts (`128` greedy out; drain s1..15 = `32`) | Exact Token IDs vs `4e74c440` | Drafts Accepted / Offered (`Base -> Cand`) | Residency / Overlap | Status |
|---|---|---|---:|---|---|---|
| Plain (`--spec 0`) | 8K Solo `GEN` (`c=1`, `--max-running 1`) | `2 × 5` fixtures (`f00..f04`) | `1,280 / 1,280` | `0/0 -> 0/0` | `10,240/10,240` (`0` CPU) | **PASS** |
| Plain (`--spec 0`) | 8K `BGEN` (`c=1,4,8,16,32,64`, `--max-running 64`) | `1+4+8+16+32+64 = 125` rows | `16,000 / 16,000` | `0/0 -> 0/0` | `10,240/10,240`, 100% overlap, `0` BWAIT | **PASS** |
| DFlash2 (`--spec 8`) | 8K Solo `GEN` (`c=1`, `--max-running 1`) | `2 × 5` fixtures (`f00..f04`) | `1,280 / 1,280` (+ `1,280/1,280` vs `spec0` oracle & cold A/A) | `876/2,912 -> 876/2,912` (exact match) | `10,240/10,240` (`0` CPU) | **PASS** |
| DFlash2 (`--spec 8`) | 8K `BGEN` (`c=4`, `--max-running 32`) | `f00..f03` | `512 / 512` (s0 == `spec0` oracle) | `327/632 -> 327/636` (DF2 active) | `10,240/10,240`, overlap `4/4` | **PASS** |
| DFlash2 (`--spec 8`) | 8K `BGEN` (`c=8,16,32`, `--max-running 32`) | `8+16+32 = 56` rows | `7,168 / 7,168` (s0 == `spec0` oracle) | `2,649/4,279 -> 0/0` (`df2_busy_slots=8` plain crossover) | `10,240/10,240`, 100% overlap | **PASS** |
| DFlash2 (`--spec 8`) | 8K `BGEN` live mid-flight `c=16 -> c=1` drain | `s0: 128 tok`, `s1..s15: 32 tok` | `608 / 608` (s0 == `spec0` oracle) | `304/620 -> 67/136` (DF2 resumed mid-flight) | `10,240/10,240`, overlap `16/16` | **PASS** |
| DFlash2 (`--spec 8`) | 8K `BGEN` `c=16 -> c=1` post-batch ring reset | `w16_pre` (`16`) + `decong_16_to_1` (`1`) | `2,176 / 2,176` (s0 == `spec0` oracle) | `w16: 1,055/1,704 -> 0/0`; `c=1: 86/130 -> 76/119` (ring reset clean) | `10,240/10,240`, 100% overlap | **PASS** |
| DFlash2 (`--spec 8`) | 2K `BGEN` `c=64 -> c=1` ring reset (`--max-running 64`) | `w64_2k` (`64`) + `decong_64_to_1_2k` (`1`) | `8,320 / 8,320` | `w64: 0/0 -> 0/0`; `c=1: 80/147 -> 78/127` (ring reset clean) | `10,240/10,240`, 100% overlap | **PASS** |
| **Total** | | | **`37,344 / 37,344`** | **Crossover & ring-reset verified** | **100% resident, 0 mismatches** | **100% BIT-EXACT** |

## 2. Matched Cold ABBA (`A1 -> B1 -> B2 -> A2`) Decode & Concurrency Benchmarks

Every leg launched a fresh Basalt server (`serve.server`, `--max-running 64`, elastic KV active, `--answer-room 0`, identical flags across A and B). All 8K legs reused the pre-populated `--cal-cache` (`probe_calls=0`, `cpt_source="cache"`, `valid=true`, calibrated prompt lengths `8,234–8,246`, drift `<= 0.659%`). Prefill was skipped per owner policy.

### A. 8K `int8` DFlash2 (`--spec 8`, `--max-running 64`, `--max-context 8704`, `code` & `structured` × 2 reps × 200 tok)

| Concurrency `c` | Metric (`code` + `structured` mean) | A1 (`4e74c440`) | B1 (`9fcf99f2`) | B2 (`9fcf99f2`) | A2 (`4e74c440`) | Mean A -> Mean B | vs `mean(A)` | vs `max(A1, A2)` | A1/A2 Spread | Residency (`A -> B`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | Per-Stream / Agg Decode (`tok/s`) | 616.9 | 601.6 | 573.2 | 599.9 | `608.4 -> 587.4` | `-3.45%`† | `-4.78%`† | `2.79%` | `10,240 -> 10,240` |
| 1 | Engine `ms/win` (4 req mean, `dl`-invariant) | 5.017 | 5.231 | 4.996 | 5.235 | **`5.126 -> 5.114`** | **`-0.24%`** | **`-0.24%`** | `4.25%` | `10,240 -> 10,240` |
| **4** | **Summed Stream Decode (`tok/s`)** | 933.5 | **955.2** | **949.9** | 934.7 | **`934.1 -> 952.6`** | **`+1.98%`** | **`+1.91%`** | `0.13%` | `10,240 -> 10,240` |
| 4 | HTTP Agg E2E (`tok/s`) | 291.2 | 293.4 | 293.3 | 291.9 | `291.5 -> 293.4` | **`+0.63%`** | **`+0.52%`** | `0.22%` | `10,240 -> 10,240` |
| 8 | Summed Stream Decode (`tok/s`) | 1,162.9 | 1,135.7 | 1,136.0 | 1,157.9 | `1,160.4 -> 1,135.9` | `-2.11%` | `-2.33%` | `0.43%` | `10,240 -> 10,240` |
| 8 | HTTP Agg E2E (`tok/s`) | 313.4 | 314.1 | 314.1 | 312.8 | `313.1 -> 314.1` | **`+0.33%`** | **`+0.23%`** | `0.20%` | `10,240 -> 10,240` |
| **16** | **Summed Stream Decode (`tok/s`)** | 1,431.5 | **1,497.4** | **1,496.8** | 1,434.2 | **`1,432.9 -> 1,497.1`** | **`+4.48%`** | **`+4.38%`** | `0.19%` | `10,240 -> 10,240` |
| 16 | HTTP Agg E2E (`tok/s`) | 330.5 | 336.9 | 336.8 | 330.5 | `330.5 -> 336.8` | **`+1.92%`** | **`+1.91%`** | `0.02%` | `10,240 -> 10,240` |
| **32** | **Summed Stream Decode (`tok/s`)** | 1,699.2 | **1,835.7** | **1,841.0** | 1,701.9 | **`1,700.6 -> 1,838.3`** | **`+8.10%`** | **`+8.01%`** | `0.16%` | `10,240 -> 10,240` |
| 32 | HTTP Agg E2E (`tok/s`) | 345.3 | 351.6 | 351.6 | 345.3 | `345.3 -> 351.6` | **`+1.83%`** | **`+1.82%`** | `0.01%` | `10,240 -> 10,240` |
| **64** | **HTTP Agg E2E (`tok/s`, incl. 64×8K prefill + preempt/resume)** | 290.4 | **344.3** | **344.2** | 291.2 | **`290.8 -> 344.2`** | **`+18.39%`** | **`+18.22%`** | `0.29%` | **`8,420 (18.6 CPU)` -> `10,240 (0.0 CPU)`** |
| **64** | **Pure Batch Decode (`tok/s`, prefill-subtracted wall)** | 962.2 | **2,047.9** | **2,044.5** | 983.5 | **`972.9 -> 2,046.2`** | **`+110.3%`** | **`+108.1%`** | `2.19%` | **`8,420 -> 10,240` (`0` CPU)** |
| **64** | Active Per-Stream Decode (`tok/s`, while admitted)‡ | 14.17 | **42.82** | **42.75** | 14.30 | **`14.23 -> 42.78`** | **`+200.65%`** | **`+199.28%`** | `0.91%` | `12 -> 78` RAM KV preempt/resume |

- **Leg Telemetry (`df2-8k`):**
  - `A1/A2`: `min_slots 8,420 / 8,420`, `max_cpu_experts 18.72 / 18.55`, `doorbell_mentions 9 / 9`, peak VRAM `31,056 / 31,056 MiB`, active SM clock `2,707 / 2,700 MHz`, active median power `447.3 / 447.6 W`.
  - `B1/B2`: `min_slots 10,240 / 10,240`, `max_cpu_experts 0.0 / 0.0`, `doorbell_mentions 1 / 1` (startup only, `0` runtime flips), peak VRAM `31,046 / 31,052 MiB`, active SM clock `2,692 / 2,692 MHz`, active median power `448.7 / 448.6 W`.
- † **`df2-8k c=1` Audit Note:** Native engine per-window latency (`ms/win`) is neutral/slightly faster (`5.126 -> 5.114 ms/win`, `-0.24%`). The `-3.45%` headline tok/s difference came entirely from a single 200-token production rep (`B2 structured r0`) drawing `dl=2.5` vs `3.4–3.5` on other legs (its own window time was `4.755 ms/win`, faster than every baseline window).
- ‡ **`c=64` Preempt/Resume Accounting Note:** At 8K `c=64`, `kv_expert_floor=-1` auto holds the expert cache strictly at `10,240/10,240` (`0.0` CPU experts) by preempting overflow KV slots to host RAM and resuming them as wave 1 completes (`78` preempt/resume cycles per leg, keeping `~35–42` active slots running at `18.6–21.3 ms/window` = `1,760–1,960 tok/s` pure GPU window rate, vs `55.7–59.7 ms/window` with `18.6` CPU experts/layer on `4e74c440`). Therefore `stream * 64` (`910.7 -> 2,738.1 tok/s`) reflects active per-stream speed rather than 64 simultaneous slots; the **true wall-clock throughput gains** (including all RAM preempt/resume overhead) are **`+18.39%` HTTP Agg E2E** (`44.02 -> 37.18 s` batch wall) and **`+110.3%` (`2.10×`) pure prefill-subtracted batch decode** (`13.16 -> 6.26 s`, `972.9 -> 2,046.2 tok/s`).

### B. 8K `int8` Plain (`--spec 0`, `--max-running 64`, `--max-context 8704`, `code` & `structured` × 2 reps × 200 tok)

| Concurrency `c` | Metric (`code` + `structured` mean) | A1 (`4e74c440`) | B1 (`9fcf99f2`) | B2 (`9fcf99f2`) | A2 (`4e74c440`) | Mean A -> Mean B | vs `mean(A)` | vs `max(A1, A2)` | A1/A2 Spread | Residency (`A -> B`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | Per-Stream / Agg Decode (`tok/s`) | 333.2 | 332.1 | 331.6 | 333.0 | `333.1 -> 331.9` | `-0.36%` | `-0.40%` | `0.07%` | `10,240 -> 10,240` |
| 4 | Summed Stream Decode (`tok/s`) | 755.2 | 748.4 | 741.1 | 753.9 | `754.5 -> 744.8` | `-1.30%` | `-1.38%` | `0.16%` | `10,240 -> 10,240` |
| 4 | HTTP Agg E2E (`tok/s`) | 277.6 | 276.0 | 275.2 | 276.8 | `277.2 -> 275.6` | `-0.58%` | `-0.73%` | `0.30%` | `10,240 -> 10,240` |
| 8 | Summed Stream Decode (`tok/s`) | 1,153.7 | 1,145.5 | 1,147.7 | 1,152.0 | `1,152.8 -> 1,146.6` | `-0.54%` | `-0.62%` | `0.15%` | `10,240 -> 10,240` |
| 8 | HTTP Agg E2E (`tok/s`) | 318.5 | 317.4 | 317.5 | 318.2 | `318.4 -> 317.4` | `-0.30%` | `-0.34%` | `0.08%` | `10,240 -> 10,240` |
| **16** | **Summed Stream Decode (`tok/s`)** | 1,477.2 | **1,515.2** | **1,511.4** | 1,478.2 | **`1,477.7 -> 1,513.3`** | **`+2.41%`** | **`+2.37%`** | `0.07%` | `10,240 -> 10,240` |
| 16 | HTTP Agg E2E (`tok/s`) | 339.1 | 341.0 | 340.8 | 339.2 | `339.1 -> 340.9` | **`+0.50%`** | **`+0.49%`** | `0.04%` | `10,240 -> 10,240` |
| **32** | **Summed Stream Decode (`tok/s`)** | 1,719.4 | **1,821.0** | **1,815.4** | 1,720.2 | **`1,719.8 -> 1,818.2`** | **`+5.72%`** | **`+5.70%`** | `0.05%` | `10,240 -> 10,240` |
| 32 | HTTP Agg E2E (`tok/s`) | 350.5 | 354.4 | 354.3 | 350.6 | `350.6 -> 354.3` | **`+1.08%`** | **`+1.07%`** | `0.02%` | `10,240 -> 10,240` |
| **64** | **HTTP Agg E2E (`tok/s`, incl. 64×8K prefill + preempt/resume)** | 340.8 | **354.0** | **353.8** | 340.6 | **`340.7 -> 353.9`** | **`+3.86%`** | **`+3.83%`** | `0.06%` | **`9,814–9,820 (5.0 CPU)` -> `10,240 (0.0 CPU)`** |
| **64** | **Pure Batch Decode (`tok/s`, prefill-subtracted wall)** | 1,838.4 | **2,288.6** | **2,301.6** | 1,858.1 | **`1,848.3 -> 2,295.1`** | **`+24.17%`** | **`+23.52%`** | `1.07%` | **`9,814–9,820 -> 10,240` (`0` CPU)** |
| **64** | Active Per-Stream Decode (`tok/s`, while admitted)‡ | 23.60 | **33.20** | **33.15** | 23.53 | **`23.56 -> 33.17`** | **`+40.79%`** | **`+40.56%`** | `0.32%` | `0 -> 16` RAM KV preempt/resume |

- **Leg Telemetry (`plain-8k`):**
  - `A1/A2`: `min_slots 9,820 / 9,814`, `max_cpu_experts 4.96 / 5.01`, `doorbell_mentions 8 / 8`, peak VRAM `31,050 / 31,086 MiB`, active SM clock `2,692 / 2,685 MHz`, active median power `450.0 / 449.8 W`.
  - `B1/B2`: `min_slots 10,240 / 10,240`, `max_cpu_experts 0.0 / 0.0`, `doorbell_mentions 1 / 1` (`0` runtime flips), peak VRAM `31,000 / 30,946 MiB` (`-50..-140 MiB` lower), active SM clock `2,700 / 2,692 MHz`, active median power `450.4 / 450.3 W`.

### C. 2K `int8` Plain `c=64` (Isolated Fully-Resident `M=64` High-C Kernel Fusion Stack, `--max-context 4096`, `code` & `structured` × 2 reps × 400 tok)

All 4 legs stayed **100% resident (`10,240/10,240` experts, `0.0` CPU experts, `0` preempts, `0` BWAIT)** with identical prompt lengths (`code: 2,135 tok`, `structured: 2,092 tok` on every leg; slight `+2.15% / +4.25%` chunk quantization overshoot vs 2,048 target is constant across A1/B1/B2/A2).

| Leg (Build) | Summed Stream `code` (`tok/s`) | Summed Stream `structured` (`tok/s`) | Summed Stream Mean (`tok/s`) | HTTP Agg E2E (`tok/s`) | Engine Steady Window (`ms`) | Engine `between windows` (`ms`) | 64-Row Graph Size | Active SM Clock | Active Med Power | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A1** (`4e74c440`) | 1,939.8 | 1,896.3 | 1,918.1 | 1,109.8 | 32.60 / 33.10 | 0.42 | 10.0 MiB | 2,662 MHz | 449.8 W | 27,534 MiB |
| **B1** (`9fcf99f2`) | **2,086.4** | **2,030.1** | **2,058.2** | **1,155.1** | **30.60 / 31.18** | **0.04** | **4.0 MiB** | **2,737 MHz** | 449.2 W | 27,504 MiB |
| **B2** (`9fcf99f2`) | **2,081.3** | **2,029.4** | **2,055.4** | **1,154.0** | **30.65 / 31.22** | **0.04–0.05** | **4.0 MiB** | **2,730 MHz** | 449.3 W | 27,500 MiB |
| **A2** (`4e74c440`) | 1,935.4 | 1,893.1 | 1,914.2 | 1,108.1 | 32.66 / 33.18 | 0.41–0.42 | 10.0 MiB | 2,632 MHz | 449.8 W | 27,524 MiB |

- **ABBA Summary (`plain-2k-c64`, 100% resident `M=64`):**
  - **Summed Stream Decode:** `1,916.2 -> 2,056.8 tok/s` (**`+7.34%`** vs `mean(A)`, **`+7.23%`** vs `max(A1, A2)`, `0.20%` A1/A2 spread — **`36×` above noise**). Both workloads independently cross `+7%` (`code`: `+7.49%`, `structured`: `+7.11%`).
  - **HTTP Agg E2E:** `1,108.9 -> 1,154.6 tok/s` (**`+4.12%`** vs `mean(A)`, **`+4.04%`** vs `max(A1, A2)`, `0.15%` spread).
  - **Engine Steady-State Telemetry:** Pure 64-row steady window time drops `32.63 -> 30.63 ms` / `33.14 -> 31.20 ms` (`-2.0 ms/window`), `between windows` host/sync overhead collapses **`0.42 -> 0.04 ms` (`-90%`)**, and 64-row CUDA graph memory drops **`10.0 -> 4.0 MiB` (`-60%`)**.
  - **450 W TDP Power-Efficiency Finding:** Every leg ran pinned at the card's `450.0 W` power limit (`449.2–449.8 W` active median). Because the fused wide kernels (`hc_fused_wide`, Q8_0 LM head wide, dense/shared wide, GDN `rec_single_seg_wide`) reduce redundant weight re-reads and launch churn, candidate `9fcf99f2` ran **`+85 to +105 MHz` higher SM clock (`2,647 -> 2,734 MHz`)** at the same `450 W` TDP while still being `450 W`-capped (giving 600 W RTX PRO 6000 substantially more power headroom to realize even larger pure `M=64` speedups).

## 3. Breakthrough Assessment & Mechanistic Attribution

- **Breakthrough bar (`>= +5%` clean win): DECISIVELY CROSSED across FOUR independent cells (all `>= 36×` above baseline A1/A2 spread):**
  1. **8K `c=64` DFlash2 (32 GB residency floor + fusion + crossover):** **`+18.39%` HTTP Agg E2E** (`+18.22%` vs `maxA`), **`+110.3%` (`2.10×`) pure batch decode**, **`+200.65%` active per-stream decode**, `0.0` CPU experts (`8,420 -> 10,240`).
  2. **8K `c=64` Plain (32 GB residency floor + fusion):** **`+24.17%` pure batch decode**, **`+40.79%` active per-stream decode**, **`+3.86%` HTTP Agg E2E**, `0.0` CPU experts (`9,814 -> 10,240`).
  3. **8K `c=32` DFlash2 (`df2_busy_slots=8` + wide fusion stack, 100% resident on both):** **`+8.10%` summed stream decode** (`+8.01%` vs `maxA`), `+1.83%` E2E.
  4. **2K `c=64` Plain (isolated `M=64` wide fusion stack, 100% resident on both):** **`+7.34%` summed stream decode** (`+7.23%` vs `maxA`), `+4.12%` E2E, `-90%` between-window sync (`0.42 -> 0.04 ms`), `-60%` graph size (`10.0 -> 4.0 MiB`).
  5. **8K `c=32` Plain (isolated `M=32` wide fusion stack, 100% resident on both):** **`+5.72%` summed stream decode** (`+5.70%` vs `maxA`), `+1.08%` E2E.
- **Lever-by-lever separation on RTX 5090 32 GB:**
  - `c=16` plain (`+2.41%`) isolates dense/shared wide `M=16` + Q8_0 LM head wide + sync collapse (`hc_fused_wide` is gated to `M>=32`).
  - `c=32` plain (`+5.72%`) and `2K c=64` plain (`+7.34%`) add PDL-overlapped `hc_fused_wide` (`M>=32`) + Blackwell GDN `rec_single_seg_wide`, slashing 64-row graph memory `-60%` and between-window host sync `-90%` under the 450 W power cap.
  - `c=16` DF2 (`+4.48%` vs `+2.41%` plain) and `c=32` DF2 (`+8.10%` vs `+5.72%` plain) isolate an additional `+2.1%–+2.4%` from `df2_busy_slots=8` plain crossover eliminating wasted 63-row target verify windows while preserving `+1.98%` active DFlash2 at `c=4`.
  - `8K c=64` plain (`+24.2%` pure decode) and `8K c=64` DF2 (`+110.3%` pure decode, `+18.39%` E2E) isolate the massive 32 GB `kv_expert_floor=-1` auto win, eliminating CPU expert misses (`5.0 / 18.6 -> 0.0`) and doorbell graph flips (`8–9 -> 0`) via RAM KV preempt/resume.

## 4. Reproduction

- **Hardware:** NVIDIA GeForce RTX 5090 32 GB (`sm_120a`, 170 SMs, 1,792 GB/s, power limit 450 W (default 600 W)), CUDA driver `610.43.02` / runtime `13.3`, Debian glibc `2.41`, stock clocks.
- **Model & Drafter:** `Qwen4-35B-A3B-NVFP4.basalt`, expert profile `qwen4exp-40x256.prof`, external NVFP4 DFlash2 drafter (`RadixArk--Qwen4-35B-A3B-Dflash2`).
- **Common Engine Flags:** `--kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --expert-cache 10240 --resident-experts --pool-workers 4 --prefill-cpu-share 0 --ram-reserve-mib 4096 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --max-running 64 --exp df2_max_t=40,df2_solo_policy=0,a3b_down_stream_min=65` (8K legs: `--max-context 8704`; 2K `c=64` legs: `--max-context 4096`; DFlash2 legs: `--spec 8 --dflash2 <dir>`; Plain legs: `--spec 0`). Both `df2_busy_slots=8` and `kv_expert_floor=-1` (auto) are defaults in `9fcf99f2`.
- **Files in this receipt:** `RESULTS.md`, `binaries.sha256`, `tier0.json`, `parity/{gate_pass.json,spec0-summary.json,spec8-summary.json}`, `speed/{audit_summary.json,cal_cache.json}`, `speed/*/{receipt.json,residency.json,command.txt,bench-command.txt}`.
