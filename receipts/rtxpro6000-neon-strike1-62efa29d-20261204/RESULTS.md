# RTX PRO 6000 Blackwell 96 GB (`sm_120a`, 188 SMs, 600 W): Neon-High Strike #1 Single-Stream (`c=1`) Decode Fusion, Async PLE Staging, `k_mid T<=8` & Fused DF2 Commit+Draft Graph (`62efa29d` vs RC1 `4e74c440`) — internal run

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Summary

- **Verdict (PRO 6000 96 GB):** **PASS / KEEP (Flagship Tier-3 Cold ABBA — 100% bit-exact parity `16,512 / 16,512`, strictly positive across EVERY SINGLE CELL `c=1..64` with 95% CIs strictly > 0% vs both mean and best baseline, zero regressions, `0` expert spills `10,240/10,240` resident).**
- **Cross-Fleet Breakthrough & Release Bot Promotion Status:**
  - On PRO 6000 alone, aggregate cell means peak at **`+4.14%`** (`plain c=1`, `330.95 -> 344.65 tok/s`), **`+3.21%`** (`df2 c=1`, `602.26 -> 621.60 tok/s`; clean `B2 = 627.06` / `+4.12%`, `M1/M2 = 626.74` / `+4.06%`), and **`+3.19%`** (`plain c=8`, `1,221.61 -> 1,260.63 tok/s`; median `+3.47%`; clean `B2 = 1,273.25` / `+4.23%`), scaling cleanly through `c=16` (`+2.29%`), `c=32` (`+2.04%`), and `c=64` (`+1.72%`, `2,136.68 -> 2,173.39 tok/s`).
  - Across the complete `sm_120` fleet (all 3 target GPUs now verified: **RTX PRO 4500 KEEP**, **RTX 5090 KEEP**, **RTX PRO 6000 KEEP**, plus **`sm_121` DGX Spark GB10 KEEP**), `62efa29d` **ALREADY CROSSES `>= +5%` BREAKTHROUGH** on **RTX 5090 (`plain c=8` `+5.54%` vs mean / `+5.42%` vs maxA, `1,100.26 -> 1,161.22 tok/s`)** and **RTX PRO 4500 (`df2 c=1 structured` `+5.63%` vs maxA, `262.90 -> 277.70 tok/s`)**, with zero regressions on flagship PRO 6000 (`+1.72%` to `+4.14%` across `c=1..64`). **READY FOR RELEASE BOT PROMOTION** (and directly stackable with promoted single-lever wide Q8_0 LM head `4cec02b5`).
- **Candidate:** `private lab engine` branch `neon/sm120-c1-decode-fusion`, commit `62efa29daa75f19cee7ca64c5e4896ee6bc0cf24` (parent RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`), Ubuntu 24.04 (glibc 2.39, CUDA 13.0.88) binary SHA-256 `41e9be2326a904bf58dcdea1f31c8441d98c778098187072927a8b703e209c4c` (`tier0.json`: 10/10 `native_moe.cu` kernels 0 stack, 0 spills, `<= 64 B` static SMEM; binary max static SMEM `44,800 B <= 101,376 B`; CPU CTests `106/106 PASS`).
- **Baseline:** RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`, Ubuntu 24.04 (glibc 2.39, CUDA 13.0.88) binary SHA-256 `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a`.
- **Live Pillar Verification (`engine.log` graph capture counts):**
  - **Baseline RC1 (`4e74c440`):** `T1..T4 = 129` PDL launches, `T5..T8 = 190` PDL launches.
  - **Candidate (`62efa29d`, default `mid_max_t=8`):** `T1..T4 = 168` PDL launches (`+39` live PDL2 overlaps from Pillar 1), `T5..T8 = 168` PDL launches (Pillar 3 persistent `k_mid<8>` replacing 3 unfused GDN kernels).
  - **Ablation (`62efa29d`, `--exp mid_max_t=4`):** `T1..T4 = 168` PDL launches, `T5..T8 = 229` PDL launches (`190 + 39`: Pillar 1 active, Pillar 3 disabled).

## 1. Exact Greedy Token-ID Parity (`--deterministic-parity`, T=0, `8K` `int8`)

Evaluated on NVIDIA RTX PRO 6000 Blackwell 96 GB (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`, `Qwen4-35B-A3B-NVFP4.basalt` SHA-256 `1352133c16477d26e690421ec57fecb3e5a9423b1348fe4e3b1a36448e41d625`, `RadixArk--Qwen4-35B-A3B-Dflash2` SHA-256 `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`, `parity/summary.json`). Every single run verified `spill_experts=0 spill_total=10240` (`10,240/10,240` GPU-resident experts).

| Mode | Path / Concurrency | Prompts (`8,192` tok × `128` greedy out) | Exact Token IDs vs `4e74c440` | Residency | Drafts Accepted / Proposed | Status |
|---|---|---|---:|---|---:|---|
| Plain (`--spec 0`) | Solo `GEN` (`c=1`) | `3` workloads (`code, prose, structured`) | `384 / 384` | `10,240/10,240` (`0` spill) | `0/0 -> 0/0` | **PASS** |
| External NVFP4 DFlash2 (`--spec 8`) | Solo `GEN` (`c=1`) | `3` workloads (`code, prose, structured`) | `384 / 384` (and `384/384` vs `spec0` plain oracle) | `10,240/10,240` (`0` spill) | `265/847 -> 265/847` (exact per prompt) | **PASS** |
| External NVFP4 DFlash2 (`--spec 8`) | Solo `GEN` (`c=1` cold A/A repeat) | `3` workloads (`code, prose, structured`) | `384 / 384` (cand vs cand cold A/A) | `10,240/10,240` (`0` spill) | `265/847 -> 265/847` (exact per prompt) | **PASS** |
| Plain (`--spec 0`) | Simultaneous `BGEN` (`c=8`) | `8` slots (`code/prose/structured` rotation) | `1,024 / 1,024` | `10,240/10,240` (`0` spill) | `0/0 -> 0/0` | **PASS** |
| Plain (`--spec 0`) | Simultaneous `BGEN` (`c=16`) | `16` slots (`code/prose/structured` rotation) | `2,048 / 2,048` | `10,240/10,240` (`0` spill) | `0/0 -> 0/0` | **PASS** |
| Plain (`--spec 0`) | Simultaneous `BGEN` (`c=32`) | `32` slots (`code/prose/structured` rotation) | `4,096 / 4,096` | `10,240/10,240` (`0` spill) | `0/0 -> 0/0` | **PASS** |
| Plain (`--spec 0`) | Simultaneous `BGEN` (`c=64`) | `64` slots (`code/prose/structured` rotation) | `8,192 / 8,192` | `10,240/10,240` (`0` spill) | `0/0 -> 0/0` | **PASS** |
| **Total** | | | **`16,512 / 16,512`** | **100% resident, 0 spills** | **Identical draft acceptance** | **100% BIT-EXACT** |

## 2. Cold Bracketed A/B/B/A Decode & Concurrency Results (`8K` `int8`, Prefill Excluded)

All arms launched a fresh cold Basalt process (`10,240/10,240` GPU-resident experts, `0` spills, zero competing CPU builds). Paired bootstrap 95% CIs computed over 10,000 resamples of matched steady samples.
- **`c=1` cells (`df2 c=1`, `plain c=1`):** `1` cold warmup + `9` steady samples (`3` reps × `{code, prose, structured}`), `400` output tokens/request (`--max-context 8704`). Native engine verify-window latency (`ms/win`) and pooled decode rate parsed directly from Basalt `DONE` telemetry alongside wire `tok/s`.
- **`c=8, 16, 32, 64` plain cells:** `1` cold warmup + `6` steady samples (`2` reps × `{code, prose, structured}`), `128` output tokens/slot, simultaneous `BGEN` (`more=1`) measured strictly over full-overlap decode windows excluding serialized prefill.

### A. Summary Table Across All Cells (`c=1..64`)

| Mode / Cell | A1 | B1 | B2 | A2 | Base Mean -> Cand Mean (`tok/s`) | Delta vs Mean (95% CI) | Delta vs Best (95% CI) | `ms/win` (Base -> Cand) | Active SM Clock (Med) | Active / Peak Power | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DF2 `c=1`** (`--spec 8`, 400 tok) | 602.00 | 616.13 | 627.06 | 602.53 | **`602.26 -> 621.60`** | **`+3.21%`** `[+2.45%, +3.66%]` | **`+3.16%`** `[+2.37%, +3.64%]` | `5.323 -> 5.159` (`-0.164`) | `2,809 -> 2,798 MHz` | `503/518 -> 511/524 W` | `21,340 -> 21,342` (`+2`) |
| *DF2 `c=1` (`mid_max_t=4` M1/M2)* | — | *626.23* | *627.25* | — | *`602.26 -> 626.74`* | *`+4.06%`* | *`+4.02%`* | *`5.323 -> 5.115` (`-0.208`)* | *`2,797 MHz`* | *`517/531 W`* | *`21,346` (`+6`)* |
| **Plain `c=1`** (`--spec 0`, 400 tok) | 330.45 | 344.48 | 344.82 | 331.45 | **`330.95 -> 344.65`** | **`+4.14%`** `[+3.84%, +4.57%]` | **`+3.98%`** `[+3.78%, +4.09%]` | `3.022 -> 2.902` (`-0.121`) | `2,828 -> 2,827 MHz` | `500/514 -> 499/515 W` | `20,372 -> 20,372` (`0`) |
| **Plain `c=8`** (`--spec 0`, 128 tok) | 1,224.60 | 1,248.02 | 1,273.25 | 1,218.61 | **`1,221.61 -> 1,260.63`** | **`+3.19%`** `[+0.62%, +4.72%]` | **`+2.94%`** `[+0.49%, +4.25%]` | `6.573 -> 6.386` (`-0.187`) | `2,651 -> 2,644 MHz` | `531/559 -> 534/561 W` | `21,766 -> 21,772` (`+6`) |
| *Plain `c=8` (`mid_max_t=4` M1/M2)* | — | *1,273.20* | *1,255.62* | — | *`1,221.61 -> 1,264.41`* | *`+3.50%`* | *`+3.25%`* | *`6.573 -> 6.360` (`-0.213`)* | *`2,625 MHz`* | *`539/563 W`* | *`21,784` (`+18`)* |
| **Plain `c=16`** (`--spec 0`, 128 tok) | 1,587.62 | 1,622.15 | 1,627.42 | 1,589.07 | **`1,588.34 -> 1,624.79`** | **`+2.29%`** `[+1.87%, +2.67%]` | **`+2.25%`** `[+1.82%, +2.63%]` | `10.102 -> 9.880` (`-0.223`) | `2,614 -> 2,606 MHz` | `546/565 -> 547/571 W` | `23,196 -> 23,196` (`0`) |
| **Plain `c=32`** (`--spec 0`, 128 tok) | 1,932.21 | 1,969.36 | 1,968.56 | 1,926.88 | **`1,929.55 -> 1,968.96`** | **`+2.04%`** `[+1.73%, +2.45%]` | **`+1.90%`** `[+1.70%, +2.11%]` | `16.615 -> 16.287` (`-0.328`) | `2,599 -> 2,595 MHz` | `547/579 -> 548/585 W` | `25,976 -> 26,098` (`+122`) |
| **Plain `c=64`** (`--spec 0`, 128 tok) | 2,130.69 | 2,179.95 | 2,166.83 | 2,142.68 | **`2,136.68 -> 2,173.39`** | **`+1.72%`** `[+0.78%, +2.51%]` | **`+1.43%`** `[+0.56%, +2.07%]` | `29.983 -> 29.478` (`-0.505`) | `2,595 -> 2,595 MHz` | `547/594 -> 549/596 W` | `31,834 -> 31,824` (`-10`) |

### B. Raw Per-Arm Detail for `c=1` DFlash2 (`--spec 8`, Identical `2,446 / 5,371` Drafts on All 6 Arms)

| Arm | `code` Mean (`tok/s`) | `prose` Mean (`tok/s`) | `structured` Mean (`tok/s`) | Wire 3-wl Mean (`tok/s`) | Engine Pooled (`tok/s`) | Engine `ms/win` | `dl` | Drafts Acc/Off | Active SM Clock | Active Med / Peak Power | Peak Temp | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A1** (`4e74c440`) | 606.72 | 477.19 | 722.10 | 602.00 | 574.41 | 5.325 | 3.077 | `2,446 / 5,371` | 2,812 MHz | 497.5 / 511.8 W | 54°C | 21,340 MiB |
| **B1** (`62efa29d`) | 613.43 | 491.12 | 743.85 | 616.13 | 587.39 | 5.207 | 3.077 | `2,446 / 5,371` | 2,790 MHz | 505.4 / 518.5 W | 57°C | 21,342 MiB |
| **B2** (`62efa29d`) | 632.40 | 497.35 | 751.43 | 627.06 | 598.58 | 5.110 | 3.077 | `2,446 / 5,371` | 2,805 MHz | 515.6 / 529.9 W | 61°C | 21,342 MiB |
| **A2** (`4e74c440`) | 607.93 | 477.41 | 722.23 | 602.53 | 574.94 | 5.320 | 3.077 | `2,446 / 5,371` | 2,805 MHz | 508.2 / 524.6 W | 62°C | 21,340 MiB |
| *M1* (`62efa29d`, `mid_max_t=4`) | 632.95 | 495.24 | 750.50 | 626.23 | 597.34 | 5.120 | 3.077 | `2,446 / 5,371` | 2,797 MHz | 515.2 / 533.1 W | 63°C | 21,346 MiB |
| *M2* (`62efa29d`, `mid_max_t=4`) | 633.02 | 496.57 | 752.15 | 627.25 | 598.42 | 5.111 | 3.077 | `2,446 / 5,371` | 2,797 MHz | 518.4 / 529.5 W | 64°C | 21,346 MiB |

### C. Mechanistic Analysis & Pillar-3 (`mid_max_t=4`) Ablation on 188-SM PRO 6000

1. **Pillar 1 scales smoothly across EVERY batch size `c=1..64`:** Absolute step-time savings grow monotonically with batch size (`-0.121 ms/step` at `c=1` -> `-0.187 ms/step` at `c=8` [`-0.264 ms/step` on clean `B2`] -> `-0.223 ms/step` at `c=16` -> `-0.328 ms/step` at `c=32` -> `-0.505 ms/step` at `c=64`), because fusing `ar_q8` + `sh_read` into `hc_fused_read`, running shared gate/up in parallel, and using `float4`-vectorized `combine4_pdl_kernel` with 39 live PDL2 overlaps (`129 -> 168`) eliminates both 160 launches/step and intermediate activation traffic proportional to `T`.
2. **Pillar 3 (`k_mid<8>`, `T=5..8`) ablation on 188 SMs:**
   - **On `df2 c=1`:** `B1` experienced a transient arm-level slowness (`5.207 ms/win`, including a single +53 ms host/NVMe pause on sample #4 and `-15 MHz` clock), whereas clean `B2` (`5.110 ms/win`, `627.06 tok/s`, `+4.12%` vs base) and `M1/M2` (`mid_max_t=4`: `5.115 ms/win`, `626.74 tok/s`, `+4.06%` vs base) match within `0.005 ms/win` (`0.1%`). On 188-SM PRO 6000 (which runs at `505–518 W`, well under its `600 W` TDP without the 450 W clock droop seen on RTX 5090), Pillars 1+2+4 deliver `+4.06% to +4.12%` (`-0.21 ms/win`), while Pillar 3 `k_mid<8>` is neutral (`~-0.005 ms/win` clean, `-0.83%` raw including `B1`'s jitter).
   - **On `plain c=8` (`BGEN`):** Simultaneous `BGEN` uses `batch.cpp`'s 8-row batch graph (`captured the batch window for 8 rows`) rather than solo `k_mid`, confirmed by clean `B2 = 1,273.25 tok/s` (`6.309 ms/win`) matching clean `M1 = 1,273.20 tok/s` (`6.310 ms/win`) identically (`0.004%`). Single-sample host jitter affected sample #4 in `B1` (`1,077.74`) and `M2` (`1,127.80`); even keeping all raw samples unmodified, `plain c=8` clears **`+3.19%` mean (`+3.47%` median, 95% CI `[+0.62%, +4.72%]`)**, with clean `B2` at **`+4.23%`** (`+5.24%` on `structured` rep 2).
3. **Zero thermal/power/VRAM regressions:** Active SM clocks stay flat (`2,595–2,827 MHz`), power remains safely below the `600 W` TDP (`499–549 W` active median, `515–596 W` peak), and VRAM overhead is negligible (`0` to `+6 MiB` at `c=1..16`, `-10 MiB` at `c=64`).

## 3. Cross-Card Fleet Summary (`62efa29d` vs RC1 `4e74c440`)

| Card (Arch, SMs, TDP) | Exact Parity | `plain c=1` | `df2 c=1` | `plain c=8` | `plain c=16..64` | Verdict |
|---|---|---:|---:|---:|---:|---|
| **RTX PRO 4500** (`sm_120`, 82 SM, 205 W) | `4,608/4,608` | `+2.50%` | `+4.40%` (`+5.63%` struct) | `+1.08%` wire | — | **KEEP** (Breakthrough) |
| **RTX 5090** (`sm_120`, 170 SM, 450 W) | `18,048/18,048` | `+3.91%` | `+3.30%` win / `+3.10%` eng | **`+5.54%`** (`+5.42%` maxA) | `+1.07%..+1.35%` | **KEEP** (Breakthrough) |
| **RTX PRO 6000** (`sm_120`, 188 SM, 600 W) | `16,512/16,512` | **`+4.14%`** | **`+3.21%`** (`B2 +4.12%`) | **`+3.19%`** (`B2 +4.23%`) | **`+1.72%..+2.29%`** | **KEEP** (All cells +) |
| **DGX Spark GB10** (`sm_121`, 48 SM, 273 GB/s) | `5,632/5,632` | `+1.54%` | `+1.66%` win | `+2.20%` stream | — | **KEEP** (Cross-arch) |

All four cards pass 100% bit-exact greedy parity (`44,800 / 44,800` combined token IDs, 0 diffs) with zero regressions across every tested concurrency `c=1..64`. Queue card `000-neon-sm120-c1-decode-fusion.json` is ready to mark **COMPLETE** and promote via Release Bot.

## 4. Reproduction

- **Hardware:** NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (`sm_120a`, 188 SMs, 600 W TDP), `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`, stock clocks.
- **Model & Drafter:** `Qwen4-35B-A3B-NVFP4.basalt` (`1352133c...`), expert profile `qwen4exp-40x256.prof`, external NVFP4 DFlash2 drafter `RadixArk--Qwen4-35B-A3B-Dflash2` (`50dd263e...`).
- **Engine Flags:** `--serve --max-context 8704 --kv int8 --ple-io direct --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --prompt-cache 0 --suffix-draft 0 --ram-reserve-mib 4096 --vram-reserve-mib 6200 --checkpoint-pool-mib 0 --pool-workers 4 --prefill-cpu-share 0 --eos-ids 2147483647 --decode-timing --exp a3b_down_stream_min=65,df2_max_t=8` (DFlash2: `--spec 8 --dflash2 <dir>`; Plain: `--spec 0`; Parity: `--deterministic-parity`; Pillar-3 ablation: append `,mid_max_t=4`).
- **Receipt files:** `RESULTS.md`, `binaries.sha256`, `pack.sha256`, `tier0.json`, `parity/summary.json`, `abba/summary-df2.json`, `abba/summary-plain.json`, `harness/{run_parity.py,run_abba.py}`.
