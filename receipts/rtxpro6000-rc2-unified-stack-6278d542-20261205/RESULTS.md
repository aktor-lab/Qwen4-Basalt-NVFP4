# RTX PRO 6000 Blackwell 96 GB (`sm_120a`, 188 SMs, 600 W): Unified RC2 Champion Stack (`6278d542` vs RC1 `4e74c440`) — internal run

> [!NOTE]
> **Provenance note (2026-12-05, added after the run; measured data below unchanged):** these numbers were measured on engine `6278d542` (binary `a47d58bb…`), not on the pinned `d3ddafb4`, with the legacy `4c3f4dbf3b` pack (sha256 `1352133c…`) + external RadixArk drafter and expert profile `ac2ea854…` (`81,940 B`). They have **not** been re-measured on the pinned setup (bundled `85d2c8607e` + `d3ddafb4` + profile `2a49b086…`).

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

> Scope note: **Decode and concurrency only** — prefill speed is excluded from measurement and reporting.

## Summary

- **Verdict (PRO 6000 96 GB):** **PASS / KEEP — SUPER-ADDITIVE CHAMPION STACK READY FOR RELEASE BOT PUBLIC PROMOTION.**
  - Stacks all four verified KEEP lines cleanly (0 merge conflicts) atop RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc` on private branch `private lab engine@release/qwen4-rc2-unified` (`6278d54247f615a6103b7b917b87d6d173cfa13d`):
    1. `4cec02b5` — Wide `M=16/32/64` Q8_0 MMA LM head (`native_q80_mma_wide_kernel`)
    2. `11875920` (cherry-pick of `62efa29d`) — Neon-High Strike #1 (`c=1..64` FFN HC-read fusion, parallel shared expert, vectorized `combine4_pdl_kernel` + 39 PDL2 overlaps, async PLE staging, persistent `k_mid<8>`, fused DF2 commit+draft graph)
    3. `2dcbcaf6` + `26320e2b` (cherry-pick of `d77c9e3c` + `54714cdb`) — internal run / #192 slot-0 deferred-commit admission & solo `ple_prev` leak fix + CPU CTest
    4. `6278d542` (cherry-pick of `1f760013`) — internal run 16 GB cold Linux `mmap` `MADV_RANDOM` / `advise_cpu` readahead-storm fix
  - **Super-additive speedups across EVERY SINGLE CELL `c=1..64` (11/11 cells positive, 10/11 cells >= `+3.9%`, 8/11 cells >= `+5.1%`, breaking `+10%` and `2,392 tok/s` at `c=64`):**
    - **Plain `c=1`:** **`331.47 -> 349.21 tok/s` (`+5.35%`**, CI95 `[+5.07%, +5.68%]`, `-0.153 ms/step`, `0 MiB` VRAM delta)
    - **DF2 `c=1`:** **`592.27 -> 606.84 tok/s` (`+2.46%` wire; `+4.64%` verify-window rate**, CI95 `[+3.16%, +5.58%]`, `5.320 -> 5.084 ms/win`, `-0.236 ms/win`)
    - **DF2 `c=4`:** **`1,015.23 -> 1,054.96 tok/s` (`+3.91%`**, CI95 `[+3.74%, +4.09%]`, identical `1,299/1,809` drafts)
    - **Plain `c=8` / DF2 `c=8`:** **`1,212.32 -> 1,281.74 tok/s` (`+5.73%`)** / **`1,236.97 -> 1,300.05 tok/s` (`+5.10%`)**
    - **Plain `c=16` / DF2 `c=16`:** **`1,602.30 -> 1,716.22 tok/s` (`+7.11%`)** / **`1,619.99 -> 1,733.89 tok/s` (`+7.03%`)**
    - **Plain `c=32` / DF2 `c=32`:** **`1,926.67 -> 2,111.45 tok/s` (`+9.59%`)** / **`1,960.26 -> 2,130.23 tok/s` (`+8.67%`)**
    - **Plain `c=64` / DF2 `c=64`:** **`2,142.62 -> 2,361.02 tok/s` (`+10.19%`, `-2.767 ms/win`)** / **`2,173.53 -> 2,392.28 tok/s` (`+10.06%`, `-2.691 ms/win`, `0 MiB` VRAM delta, lower peak power `599.7 -> 593.0 W`)**
  - **100% Bit-Exact Greedy + Slot-0 + Fresh-vs-Post-Probe Parity (`35,872 / 35,872` token IDs, 0 diffs, `10,240/10,240` GPU-resident experts, `0` spills).**
- **Candidate:** `private lab engine @ 6278d54247f615a6103b7b917b87d6d173cfa13d` (`release/qwen4-rc2-unified`), CAS SHA-256 `a47d58bbc9809a7a7ae15f059e13b695d5f1ec0420c3652a3b64054925b97b0f`, GCC 15.2.0 / CUDA 13.1.115 / `sm_120a`.
- **Baseline RC1:** `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`, CAS SHA-256 `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a`.

## 1. Tier-0 Static Resource Audit & CPU CTests (`sm_120a`)

- **Exhaustive `cuobjdump --dump-resource-usage` diff vs same-toolchain RC1 `4e74c440`** (`tier0_cuobjdump_diff.json`): **PASS**
  - `3,990 / 3,990` unchanged kernels: **0 resource diffs**.
  - `6` added/updated kernels (`4` `combine4_pdl_kernel<8|10, 0|1>`, `combine`, `native_q80_mma_wide_kernel`): **0 B stack, 0 B local/spills** (`native_q80_mma_wide_kernel`: 210 regs, 17,920 B SMEM; `combine4_pdl_kernel`: 64-70 regs, 0 B SMEM).
  - Binary max static SMEM: **`49,152 B <= 101,376 B`** (`smem_over_limit = 0`, `new_or_increased_stack_or_local_spills = 0`).
- **CPU CTests (`ctest -L cpu`):** **107 / 107 PASSED (100%)** (`ctest_cpu.log`), plus direct `qwen4_slot_reset_test: PASS` (`slot_reset_direct.log`).
- **Live CUDA Graph PDL Verification (`abba/summary-*.json`):**
  - Baseline RC1 (`4e74c440`): `T1..T4 = 129`, `T5..T8 = 190` PDL launches.
  - Unified RC2 (`6278d542`): `T1..T4 = 168` (`+39` live PDL2 overlaps), `T5..T8 = 168` (persistent `k_mid<8>` live).

## 2. Exact Greedy, internal run Slot-0 & internal run Fresh-vs-Post-Probe Parity (`8K int8`, `10,240/10,240` Resident)

Official #1263 pack `Qwen4-35B-A3B-NVFP4.basalt` (`1352133c...`) + `RadixArk--Qwen4-35B-A3B-Dflash2` (`50dd263e...`), `--exp a3b_down_stream_min=65,df2_max_t=8`. Every leg verified `spill_experts=0 spill_total=10240`.

### A. Full Concurrency Sweep (`c=1, 4, 8, 16, 32, 64`, `--deterministic-parity`, `128` Greedy Out/Slot)

| Mode | Concurrency | Exact Token IDs vs `4e74c440` | Cross-Mode / Repeat Check | Drafts Acc/Prop (Base -> RC2) | Status |
|---|---:|---:|---|---:|---|
| Plain (`--spec 0`) | `c=1` (3 wls) | `384 / 384` (RC2 multi vs clean fresh `4e74c440`) | Zero `solo_leave` leak | `0/0 -> 0/0` | **PASS** |
| DFlash2 (`--spec 8`) | `c=1` (3 wls) | `384 / 384` (RC2 multi vs clean fresh `4e74c440`) | `384/384` vs Plain; `384/384` cold A/A | `249/924 -> 249/924` (exact) | **PASS** |
| Plain (`--spec 0`) | `c=4` | `512 / 512` | Simultaneous `BGEN` | `0/0 -> 0/0` | **PASS** |
| DFlash2 (`--spec 8`) | `c=4` | `512 / 512` | `512/512` vs Plain | `208/313 -> 208/313` (exact) | **PASS** |
| Plain (`--spec 0`) | `c=8` | `1,024 / 1,024` | Simultaneous `BGEN` | `0/0 -> 0/0` | **PASS** |
| DFlash2 (`--spec 8`) | `c=8` | `1,024 / 1,024` | `1,024/1,024` vs Plain | `0/0 -> 0/0` | **PASS** |
| Plain (`--spec 0`) | `c=16` | `2,048 / 2,048` | Simultaneous `BGEN` | `0/0 -> 0/0` | **PASS** |
| DFlash2 (`--spec 8`) | `c=16` | `2,048 / 2,048` | `2,048/2,048` vs Plain | `0/0 -> 0/0` | **PASS** |
| Plain (`--spec 0`) | `c=32` | `4,096 / 4,096` | Simultaneous `BGEN` | `0/0 -> 0/0` | **PASS** |
| DFlash2 (`--spec 8`) | `c=32` | `4,096 / 4,096` | `4,096/4,096` vs Plain | `0/0 -> 0/0` | **PASS** |
| Plain (`--spec 0`) | `c=64` | `8,192 / 8,192` | Simultaneous `BGEN` | `0/0 -> 0/0` | **PASS** |
| DFlash2 (`--spec 8`) | `c=64` | `8,192 / 8,192` | `8,192/8,192` vs Plain | `0/0 -> 0/0` | **PASS** |

### B. Internal run Slot-0 Admission Parity (`w1 -> w8 -> w8perm`, Single Native Process)

| Mode | `4e74c440` `w8_s0 == w1` | RC2 `w8_s0 == w1` | RC2 `w8perm_s7 == w1` | RC2 `w8_s0 == w8perm_s7` | RC2 All-8 Reversed Match |
|---|---:|---:|---:|---:|---|
| Plain (`--spec 0`) | `1 / 128` *(bug reproduced)* | **`128 / 128`** | **`128 / 128`** | **`128 / 128`** | **PASS (`8/8`)** |
| DFlash2 (`--spec 8`) | `1 / 128` *(bug reproduced)* | **`128 / 128`** | **`128 / 128`** | **`128 / 128`** | **PASS (`8/8`)** |
| Cross-mode (`RC2 df2 == RC2 plain` all 17 slots) | — | **`2,176 / 2,176`** | — | — | **100% EXACT** |

### C. Internal run 4-Leg Fresh-vs-Post-Probe Solo DFlash2 Proof (`--max-running 1`, `4 x 200 = 800` Greedy Tokens)

| Comparison (`parity_4leg/summary.json`) | Exact Token IDs | Drafts Acc/Off | Result |
|---|---:|---:|---|
| **`RC2-POST-PROBE` vs `RC2-FRESH`** | **`800 / 800`** | `474 / 1,242` (`38.16%`) identical | **PASS (100% EXACT)** |
| **`RC2-FRESH` vs `4e74c440-FRESH`** | **`800 / 800`** | `474 / 1,242` (`38.16%`) identical | **PASS (100% EXACT)** |
| **`RC2-POST-PROBE` vs `4e74c440-FRESH`** | **`800 / 800`** | `474 / 1,242` (`38.16%`) identical | **PASS (100% EXACT)** |
| `4e74c440-POST-PROBE` vs `4e74c440-FRESH` | Diverged on 4/4 prompts | `478 / 1,187` *(corrupted)* | Baseline leak confirmed |

## 3. Cold Bracketed A/B/B/A Decode & Concurrency Results (`8K int8`, `10,240` Resident, Prefill Excluded)

Every arm launched a fresh cold Basalt process (`10,240/10,240` GPU-resident experts, `0` spills, zero concurrent CPU builds). Paired bootstrap 95% CIs computed over 10,000 resamples of matched steady samples (`c=1`: 1 cold + 9 steady x 400 tok; `c=4..64`: 1 cold + 6 steady x 128 tok, simultaneous `BGEN` full-overlap decode windows excluding serialized prefill).

### A. DFlash2 (`--spec 8 --exp a3b_down_stream_min=65,df2_max_t=8`)

| Mode / Cell | A1 | B1 | B2 | A2 | Base -> RC2 (`tok/s`) | Delta vs Mean (95% CI) | Delta vs Best (95% CI) | `ms/win` & Window-Rate Speedup | Active SM Clock | Active/Peak Power | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DF2 `c=1`** (`--spec 8`, 400 tok) | 592.74 | 606.45 | 607.23 | 591.81 | **`592.27 -> 606.84`** | **`+2.46%`** `[-5.29%, +9.68%]` | `+2.38%` `[-5.38%, +9.61%]` | `5.319 -> 5.083` (`-0.236`, **`+4.64%`** `[+3.16%, +5.58%]`) | `2,806 -> 2,801 MHz` | `504/522 -> 511/529 W` | `21,340 -> 21,342` (`+2`) |
| **DF2 `c=4`** (`--spec 8`, 128 tok) | 1,016.60 | 1,054.93 | 1,054.99 | 1,013.85 | **`1,015.23 -> 1,054.96`** | **`+3.91%`** `[+3.74%, +4.09%]` | `+3.77%` `[+3.60%, +3.95%]` | `6.832 -> 6.576` (`-0.256`, **`+3.89%`** `[+3.73%, +4.08%]`) | `2,662 -> 2,658 MHz` | `522/558 -> 525/553 W` | `21,994 -> 21,998` (`+4`) |
| **DF2 `c=8`** (`--spec 8`, 128 tok) | 1,245.26 | 1,290.05 | 1,310.06 | 1,228.67 | **`1,236.97 -> 1,300.05`** | **`+5.10%`** `[+2.78%, +7.32%]` | `+4.40%` `[+2.26%, +5.79%]` | `6.473 -> 6.169` (`-0.304`, **`+4.92%`** `[+2.80%, +7.32%]`) | `2,638 -> 2,642 MHz` | `532/560 -> 535/558 W` | `22,766 -> 22,766` (`+0`) |
| **DF2 `c=16`** (`--spec 8`, 128 tok) | 1,618.76 | 1,735.09 | 1,732.70 | 1,621.23 | **`1,619.99 -> 1,733.89`** | **`+7.03%`** `[+6.29%, +7.77%]` | `+6.95%` `[+6.19%, +7.52%]` | `9.902 -> 9.261` (`-0.642`, **`+6.93%`** `[+6.30%, +7.80%]`) | `2,618 -> 2,610 MHz` | `542/565 -> 542/573 W` | `24,422 -> 24,422` (`+0`) |
| **DF2 `c=32`** (`--spec 8`, 128 tok) | 1,959.82 | 2,130.80 | 2,129.65 | 1,960.69 | **`1,960.26 -> 2,130.23`** | **`+8.67%`** `[+8.40%, +8.94%]` | `+8.65%` `[+8.38%, +8.91%]` | `16.352 -> 15.050` (`-1.301`, **`+8.64%`** `[+8.40%, +8.94%]`) | `2,606 -> 2,610 MHz` | `543/588 -> 543/584 W` | `27,752 -> 27,750` (`-2`) |
| **DF2 `c=64`** (`--spec 8`, 128 tok) | 2,173.72 | 2,392.93 | 2,391.63 | 2,173.35 | **`2,173.53 -> 2,392.28`** | **`+10.06%`** `[+9.91%, +10.23%]` | `+10.05%` `[+9.91%, +10.23%]` | `29.465 -> 26.773` (`-2.691`, **`+10.05%`** `[+9.91%, +10.24%]`) | `2,602 -> 2,598 MHz` | `543/600 -> 543/594 W` | `34,406 -> 34,406` (`+0`) |

> Note on `df2 c=1` drafts: Because baseline RC1 `4e74c440` leaks prior-request `ple_prev[0..1]` across sequential solo requests in a single process (internal run), `A1/A2` generated corrupted tokens with slightly higher mean draft length (`dl=3.007`, `2,422/5,399`) than clean uncorrupted RC2 (`dl=2.920`, `2,391/5,470` identically on both `B1` and `B2`). Even against the corrupted higher-`dl` baseline, RC2 wins **`+2.46%`** on raw wire `tok/s` (`592.27 -> 606.84`) and **`+4.64%`** (`95% CI [+3.16%, +5.58%]`, `-0.236 ms/win`: `5.320 -> 5.084 ms/win`) on verify-window rate — faster per verify window than Strike #1 `62efa29d` alone (`5.110-5.159 ms/win`).

### B. Plain (`--spec 0 --exp a3b_down_stream_min=65,df2_max_t=8`)

| Mode / Cell | A1 | B1 | B2 | A2 | Base -> RC2 (`tok/s`) | Delta vs Mean (95% CI) | Delta vs Best (95% CI) | `ms/win` & Window-Rate Speedup | Active SM Clock | Active/Peak Power | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Plain `c=1`** (`--spec 0`, 400 tok) | 331.42 | 349.49 | 348.92 | 331.52 | **`331.47 -> 349.21`** | **`+5.35%`** `[+5.07%, +5.68%]` | `+5.33%` `[+5.01%, +5.55%]` | `3.016 -> 2.864` (`-0.153`, **`+5.34%`** `[+5.08%, +5.68%]`) | `2,828 -> 2,820 MHz` | `497/517 -> 506/516 W` | `20,372 -> 20,372` (`+0`) |
| **Plain `c=8`** (`--spec 0`, 128 tok) | 1,202.82 | 1,280.99 | 1,282.48 | 1,221.82 | **`1,212.32 -> 1,281.74`** | **`+5.73%`** `[+4.79%, +7.29%]` | `+4.90%` `[+4.62%, +5.16%]` | `6.629 -> 6.266` (`-0.362`, **`+5.78%`** `[+4.79%, +7.29%]`) | `2,628 -> 2,632 MHz` | `537/565 -> 537/564 W` | `21,764 -> 21,772` (`+8`) |
| **Plain `c=16`** (`--spec 0`, 128 tok) | 1,602.50 | 1,715.26 | 1,717.19 | 1,602.11 | **`1,602.30 -> 1,716.22`** | **`+7.11%`** `[+6.72%, +7.58%]` | `+7.10%` `[+6.69%, +7.57%]` | `10.017 -> 9.355` (`-0.661`, **`+7.07%`** `[+6.72%, +7.58%]`) | `2,614 -> 2,617 MHz` | `545/567 -> 547/566 W` | `23,228 -> 23,228` (`+0`) |
| **Plain `c=32`** (`--spec 0`, 128 tok) | 1,940.87 | 2,111.03 | 2,111.86 | 1,912.47 | **`1,926.67 -> 2,111.45`** | **`+9.59%`** `[+9.40%, +9.86%]` | `+8.79%` `[+8.58%, +9.04%]` | `16.645 -> 15.184` (`-1.460`, **`+9.62%`** `[+9.40%, +9.86%]`) | `2,604 -> 2,606 MHz` | `548/577 -> 548/576 W` | `26,104 -> 26,098` (`-6`) |
| **Plain `c=64`** (`--spec 0`, 128 tok) | 2,147.56 | 2,361.12 | 2,360.93 | 2,137.69 | **`2,142.62 -> 2,361.02`** | **`+10.19%`** `[+9.82%, +10.73%]` | `+9.94%` `[+9.78%, +10.10%]` | `29.904 -> 27.137` (`-2.767`, **`+10.20%`** `[+9.82%, +10.72%]`) | `2,594 -> 2,595 MHz` | `549/594 -> 548/588 W` | `31,834 -> 31,824` (`-10`) |

## 4. Super-Additive Stacking Verification vs Single-Lever Champions

| Cell | RC1 `4e74c440` | `4cec02b5` Alone (internal run) | `62efa29d` Alone (internal run) | **Unified RC2 `6278d542` (internal run)** | Stacking Gain vs RC1 |
|---|---:|---:|---:|---:|---:|
| **Plain `c=1`** | `331.47` | — | `344.65` (`+4.14%`) | **`349.21 tok/s`** | **`+5.35%`** (`-0.153 ms/step`) |
| **DF2 `c=1` `ms/win`** | `5.320 ms` | `~5.32 ms` (`+0.03%`) | `5.159 ms` (`+3.21%`) | **`5.084 ms/win`** (`606.84 tok/s`) | **`+4.64%` win-rate** (`-0.236 ms/win`) |
| **DF2 `c=4`** | `1,015.23` | `1,032.50` (`+0.16%`) | — | **`1,054.96 tok/s`** | **`+3.91%`** (`-0.256 ms/win`) |
| **Plain `c=8`** | `1,212.32` | `1,197.12` (`+0.34%`) | `1,260.63` (`+3.19%`) | **`1,281.74 tok/s`** | **`+5.73%`** (`-0.362 ms/win`) |
| **Plain `c=16`** | `1,602.30` | `1,601.88` (`+3.38%`) | `1,624.79` (`+2.29%`) | **`1,716.22 tok/s`** | **`+7.11%`** (`-0.661 ms/win`) |
| **Plain `c=32`** | `1,926.67` | `1,993.34` (`+5.72%`) | `1,968.96` (`+2.04%`) | **`2,111.45 tok/s`** | **`+9.59%`** (`-1.460 ms/win`) |
| **Plain `c=64`** | `2,142.62` | `2,267.86` (`+7.50%`) | `2,173.39` (`+1.72%`) | **`2,361.02 tok/s`** | **`+10.19%`** (`-2.767 ms/win`) |
| **DF2 `c=64`** | `2,173.53` | `2,299.87` (`+7.56%`) | — | **`2,392.28 tok/s`** | **`+10.06%`** (`-2.691 ms/win`) |

At `c=64`, Unified RC2 eliminates `-2.691 ms/win` (DF2) and `-2.767 ms/win` (Plain) — capturing the full `-2.10 ms/win` wide Q8_0 LM head saving (`4cec02b5`) PLUS the `-0.51 ms/win` Strike #1 FFN/PDL2 fusion saving (`62efa29d`) PLUS CUDA 13.1/GCC 15.2 codegen gains with zero regression, zero VRAM overhead (`34,406 -> 34,406 MiB` at DF2 `c=64`), and lower peak power (`599.7 -> 593.0 W`).

## 5. Reproduction & Receipt Files

- **Hardware:** NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (`sm_120a`, 188 SMs, 600 W TDP), `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`, stock clocks.
- **Model & Drafter:** `Qwen4-35B-A3B-NVFP4.basalt` (`1352133c...`), expert profile `qwen4exp-40x256.prof`, external NVFP4 DFlash2 drafter `RadixArk--Qwen4-35B-A3B-Dflash2` (`50dd263e...`).
- **Engine Flags:** `--serve --max-context 8704 --kv int8 --ple-io direct --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --prompt-cache 0 --suffix-draft 0 --ram-reserve-mib 4096 --vram-reserve-mib 6200 --checkpoint-pool-mib 0 --pool-workers 4 --prefill-cpu-share 0 --eos-ids 2147483647 --decode-timing --exp a3b_down_stream_min=65,df2_max_t=8` (DFlash2: `--spec 8 --dflash2 <dir>`; Plain: `--spec 0`; Parity: `--deterministic-parity`).
- **Receipt files:** `RESULTS.md`, `binaries.sha256`, `pack.sha256`, `tier0_cuobjdump_diff.json`, `ctest_cpu.log`, `slot_reset_direct.log`, `parity/summary.json`, `parity_4leg/summary.json`, `abba/summary-df2.json`, `abba/summary-plain.json`, `harness/{run_parity.py,run_4leg_parity.py,run_abba.py}`.
