# RTX PRO 6000 Blackwell 96 GB (`sm_120`): Internal run — Zero-Compile Cold ABBA of `--ple-io ram` (+ `df2_c4_cap=8,df2_busy_slots=8`) on RC1 `4e74c440`

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

Upstream credit: [`CallitaCrushes/blackwell-builder-lab`](https://github.com/CallitaCrushes/blackwell-builder-lab) (MIT License, commit `132aba88`) — `--ple-io ram` launch lever from `recipe/launch_blackwell_5090_qwen4_nvfp4.sh`, used **without** its `sudo -n prlimit --memlock=unlimited` line.

RTX PRO 6000 box confirmation of queue card `001-neon-callita-ple-io-ram-zero-compile-sm120` (internal run lever); RTX 5090 box RTX 5090 half is internal run (`receipts/rtx5090-callita-ple-io-ram-20261205/`).

## Summary

- **Verdict: KEEP `B_ram` (`--ple-io ram`) on RTX PRO 6000. `C_ram_cap8_busy8` CONDITIONAL** (large win at DF2 c=16/32, loss at c=4/8).
- **Parity:** `B_ram` vs `A_direct` **15,104 / 15,104** exact greedy token IDs with identical DFlash2 draft counts (Plain + DF2, c=1/4/8/16, 2 BGEN rounds with slot reuse at c>=4, `--deterministic-parity`). `C_ram_cap8_busy8` also matches tokens **15,104 / 15,104**; its draft counts differ at DF2 c>=4 by design (cap and busy-slot gate change the draft budget, not the output).
- **`B_ram` vs `A_direct` (steady decode tok/s, Δ vs mean(A), 95% bootstrap CI):** positive in **all 12 cells**, every CI > 0, every cell 2/2 B legs above max(A):
  - DF2: c=1 **+3.33%** [2.23, 4.59] (24 steady samples/leg; A-spread 1.25%, vs max(A) +2.69% [1.84, 3.58]), c=4 **+4.92%**, c=8 **+3.05%**, c=16 **+3.51%**, c=32 **+2.60%**, c=64 **+1.85%**.
  - Plain: c=1 **+1.71%**, c=4 **+3.28%**, c=8 **+3.08%**, c=16 **+3.89%**, c=32 **+3.01%**, c=64 **+1.92%**.
  - This resolves RTX 5090 box's inconclusive DF2 c=1 (A-spread 3.11% there): on PRO 6000 it is a clear gain. Gains are 3-5x larger than on the RTX 5090 (#211: +0.5..1.1%).
- **`C_ram_cap8_busy8` (DF2, symmetric A1→B1→C1→C2→B2→A2):** vs `A_direct` c=4 +2.26%, c=8 -0.38%, c=16 **+10.28%**, c=32 **+10.45%**, c=64 +1.94%; vs `B_ram` c=4 **-2.54%**, c=8 **-3.33%** (both C legs below both B legs), c=16 **+6.54%** [4.38, 8.53], c=32 **+7.65%** [7.07, 8.44], c=64 +0.09%.
- **Host RAM / privilege:** `ulimit -l` = 8192 KiB (soft and hard), THP `madvise`, 0 explicit hugepages, MemAvailable 117 GiB before the run. PleReader staged the **20.27 GiB** PLE table in anonymous RAM with `MADV_HUGEPAGE` in **9.0 s**; `mlock` failed (soft warning, pages resident but unlocked). B/C process AnonHugePages at READY **22.5-25.5 GiB** vs 2.2-5.2 GiB for A. Engine load to READY +3.7 s (A 5.6-6.1 s, B/C 9.2-9.8 s; first cold B boot 14.6 s). **No sudo, no prlimit.**
- **Binary:** untouched RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`, CAS `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a` (SHA-256 re-verified before every script). Same binary in every arm; zero builds, zero kernel edits.
- **Host:** RTX PRO 6000 box, RTX PRO 6000 Blackwell Workstation Edition 96 GB, driver 580.178.04, stock 600 W limit (= default), stock clocks, `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0` (T400 excluded). See `host_env.txt`.
- **Pack:** official #1263 `Qwen4-35B-A3B-NVFP4.basalt` + RadixArk Qwen4-35B-A3B DFlash2 drafter (`pack.sha256`).
- **Scope:** decode and concurrency only; prefill not measured or reported.
- **Fairness:** a CPU kernel build was running on the host at preflight. The harness's SIGSTOP/SIGCONT pause hook and build watcher were armed for every timed arm; the build had already finished by the time the timed arms ran (0 processes paused, 0 builds detected, no process left stopped).

## Arms and flags

Common raw `basalt --serve` flags: `--max-context 8704 --max-running c --kv int8 --prompt-cache 0 --expert-cache 10240 --expert-profile qwen4exp-40x256.prof --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --ram-reserve-mib 4096 --vram-reserve-mib 6200 --checkpoint-pool-mib 0 --pool-workers 4 --prefill-cpu-share 0 --eos-ids 2147483647 --decode-timing`. DF2 adds `--spec 8 --dflash2 <drafter>`; Plain uses `--spec 0`. `--answer-room 0` from the card is an HTTP front-end flag the raw binary does not have; the wire protocol fixes output length per request. Full commands in `abba/**/command.json` and `parity/**/command.json`.

| Arm | `--ple-io` | `--exp` |
|---|---|---|
| `A_direct` | `direct` | `a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0,q80p_2048=1` |
| `B_ram` | `ram` | same as A |
| `C_ram_cap8_busy8` | `ram` | A + `df2_c4_cap=8,df2_busy_slots=8` |

## 1. Exact greedy parity (fail-fast, 8K prompts × 128 greedy tokens)

c=1 runs code/prose/structured as three GENs in one process; c>=4 runs two BGEN rounds, round 2 reusing every slot with a permuted workload. Gate: `B_ram` tokens and draft counts identical to `A_direct`. `C` tokens gated, `C` draft counts informational.

| Cell | B_ram vs A_direct | Drafts A → B | B drafts exact | C vs A tokens | Drafts C | Load s A/B/C |
|---|---:|---|---|---:|---|---|
| plain c1 | 384 / 384 | 0/0 → 0/0 | True | 384 / 384 | 0/0 | 5.76/14.6/9.26 |
| plain c4 | 1,024 / 1,024 | 0/0 → 0/0 | True | 1,024 / 1,024 | 0/0 | 5.58/9.67/9.28 |
| plain c8 | 2,048 / 2,048 | 0/0 → 0/0 | True | 2,048 / 2,048 | 0/0 | 5.61/9.72/9.33 |
| plain c16 | 4,096 / 4,096 | 0/0 → 0/0 | True | 4,096 / 4,096 | 0/0 | 5.59/9.28/9.19 |
| df2 c1 | 384 / 384 | 250/924 → 250/924 | True | 384 / 384 | 250/924 | 5.85/9.57/9.64 |
| df2 c4 | 1,024 / 1,024 | 613/990 → 613/990 | True | 1,024 / 1,024 | 432/591 | 5.96/9.61/9.79 |
| df2 c8 | 2,048 / 2,048 | 1247/2021 → 1247/2021 | True | 2,048 / 2,048 | 0/0 | 5.94/9.41/9.55 |
| df2 c16 | 4,096 / 4,096 | 2086/3309 → 2086/3309 | True | 4,096 / 4,096 | 0/0 | 6.09/9.67/9.68 |
| **Total** | **15,104 / 15,104** | | | **15,104 / 15,104** | | |

10,240/10,240 experts resident (0 spill) in every run.

## 2. Cold bracketed ABBA — `B_ram` vs `A_direct` (8K int8, 128 tok/request)

Each leg is a fresh process (cold boot, first sample discarded). Steady samples per leg: 24 at DF2 c=1, 12 at c<=8, 6 at c>=16 (code/prose/structured rotation). DF2 c=4..64 cells come from the symmetric 6-leg bracket in §3; DF2 c=1 and all Plain cells are A1→B1→B2→A2. `tok/s` = steady summed-stream decode (mean of steady samples); Δ and 95% CI from a 10,000-resample paired bootstrap; `Δ ms/step` = change in ms per decode window. Telemetry from 250 ms `nvidia-smi` sampling.

| Mode | c | A1 | B1 | B2 | A2 | mean A → mean B | Δ vs mean(A) [95% CI] | Δ vs max(A) [95% CI] | A-spread | B > max(A) | Δ ms/step | DL A/B | Drafts acc/off A1 vs B1 | Peak VRAM A/B (MiB) | Power med A/B (W) | SM clk A/B (MHz) |
|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---|---|---|---|---|
| df2 | 1 | 617.55 | 643.87 | 640.43 | 625.32 | 621.43 → 642.15 | **+3.33%** [2.23, 4.59] | +2.69% [1.84, 3.58] | 1.25% | 2/2 | -0.143 | 3.0156/3.0545 | 2006/3423 vs 2017/3462 | 21482 / 21482 | 515.4 / 523.8 | 2718 / 2737 |
| df2 | 4 | 1,033.65 | 1,089.38 | 1,088.40 | 1,041.92 | 1,037.79 → 1,088.89 | **+4.92%** [3.57, 6.66] | +4.51% [3.40, 5.36] | 0.797% | 2/2 | -0.481 | 2.3763/2.3763 | 3686/5905 vs 3686/5905 | 22278 / 22278 | 522.8 / 530.7 | 2655 / 2647 |
| df2 | 8 | 1,312.16 | 1,357.56 | 1,347.97 | 1,313.26 | 1,312.71 → 1,352.76 | **+3.05%** [2.19, 3.90] | +3.01% [2.16, 3.84] | 0.084% | 2/2 | -0.472 | 2.3127/2.3127 | 7389/11934 vs 7388/11933 | 23304 / 23304 | 534.3 / 538.2 | 2632 / 2625 |
| df2 | 16 | 1,557.43 | 1,610.44 | 1,610.90 | 1,554.70 | 1,556.07 → 1,610.67 | **+3.51%** [2.43, 4.53] | +3.42% [2.34, 4.41] | 0.175% | 2/2 | -0.703 | 1.9403/1.9403 | 6276/9850 vs 6276/9850 | 24842 / 24842 | 537.5 / 538.2 | 2617 / 2610 |
| df2 | 32 | 1,860.00 | 1,908.32 | 1,906.01 | 1,857.60 | 1,858.80 → 1,907.16 | **+2.60%** [2.07, 3.15] | +2.54% [1.95, 3.12] | 0.129% | 2/2 | -0.521 | 1.1828/1.1828 | 5588/7864 vs 5588/7864 | 27982 / 27982 | 541.9 / 542.2 | 2610 / 2610 |
| df2 | 64 | 2,202.43 | 2,242.58 | 2,243.02 | 2,201.73 | 2,202.08 → 2,242.80 | **+1.85%** [1.28, 2.39] | +1.83% [1.28, 2.37] | 0.032% | 2/2 | -0.535 | 1.0/1.0 | 0/0 vs 0/0 | 34406 / 34406 | 542.0 / 542.8 | 2602 / 2602 |
| plain | 1 | 330.57 | 337.07 | 337.49 | 332.66 | 331.62 → 337.28 | **+1.71%** [1.04, 2.50] | +1.39% [0.93, 1.83] | 0.63% | 2/2 | -0.051 | 1.0/1.0 | — | 20372 / 20368 | 519.4 / 519.4 | 2692 / 2700 |
| plain | 4 | 778.86 | 809.00 | 799.98 | 779.02 | 778.94 → 804.49 | **+3.28%** [1.76, 4.68] | +3.27% [1.72, 4.65] | 0.021% | 2/2 | -0.169 | 1.0/1.0 | — | 20962 / 20966 | 524.8 / 530.0 | 2640 / 2632 |
| plain | 8 | 1,231.79 | 1,272.43 | 1,265.89 | 1,230.67 | 1,231.23 → 1,269.16 | **+3.08%** [1.77, 4.18] | +3.03% [1.73, 4.12] | 0.091% | 2/2 | -0.202 | 1.0/1.0 | — | 21796 / 21768 | 539.1 / 540.9 | 2617 / 2617 |
| plain | 16 | 1,599.56 | 1,660.17 | 1,664.74 | 1,600.80 | 1,600.18 → 1,662.45 | **+3.89%** [2.32, 5.17] | +3.85% [2.27, 5.16] | 0.077% | 2/2 | -0.389 | 1.0/1.0 | — | 23168 / 23164 | 546.2 / 546.3 | 2610 / 2610 |
| plain | 32 | 1,933.54 | 1,994.25 | 1,994.49 | 1,938.57 | 1,936.05 → 1,994.37 | **+3.01%** [2.12, 3.75] | +2.88% [1.76, 3.70] | 0.26% | 2/2 | -0.493 | 1.0/1.0 | — | 25976 / 25976 | 546.9 / 546.6 | 2602 / 2602 |
| plain | 64 | 2,148.37 | 2,187.92 | 2,188.62 | 2,145.66 | 2,147.01 → 2,188.27 | **+1.92%** [1.26, 2.56] | +1.86% [1.21, 2.47] | 0.126% | 2/2 | -0.571 | 1.0/1.0 | — | 31582 / 31834 | 547.9 / 547.7 | 2602 / 2595 |

## 3. `C_ram_cap8_busy8` — DF2 symmetric A1→B1→C1→C2→B2→A2

| c | A1 | B1 | C1 | C2 | B2 | A2 | C vs mean(A) [95% CI] | C vs mean(B) [95% CI] | C legs > max(A) / > max(B) | C legs < min(B) | DL A/B/C | Drafts acc/off C1 |
|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|---|---|
| 4 | 1,033.65 | 1,089.38 | 1,061.54 | 1,060.90 | 1,088.40 | 1,041.92 | **+2.26%** [-2.68, 7.29] | **-2.54%** [-6.55, 1.80] | 2/2 / 0/2 | 2/2 | 2.3763/2.3763/1.7203 | 2593/3646 |
| 8 | 1,312.16 | 1,357.56 | 1,307.85 | 1,307.63 | 1,347.97 | 1,313.26 | **-0.38%** [-5.47, 5.02] | **-3.33%** [-7.82, 1.57] | 0/2 / 0/2 | 2/2 | 2.3127/2.3127/1.0 | 0/0 |
| 16 | 1,557.43 | 1,610.44 | 1,715.49 | 1,716.63 | 1,610.90 | 1,554.70 | **+10.28%** [7.07, 12.83] | **+6.54%** [4.38, 8.53] | 2/2 / 2/2 | 0/2 | 1.9403/1.9403/1.0 | 0/0 |
| 32 | 1,860.00 | 1,908.32 | 2,047.06 | 2,059.13 | 1,906.01 | 1,857.60 | **+10.45%** [9.41, 11.47] | **+7.65%** [7.07, 8.44] | 2/2 / 2/2 | 0/2 | 1.1828/1.1828/1.0 | 0/0 |
| 64 | 2,202.43 | 2,242.58 | 2,244.71 | 2,245.03 | 2,243.02 | 2,201.73 | **+1.94%** [1.36, 2.49] | **+0.09%** [0.06, 0.13] | 2/2 / 2/2 | 0/2 | 1.0/1.0/1.0 | 0/0 |

Notes:
- With `df2_busy_slots=8`, DFlash2 drafting switches off once 8 or more slots are busy (C drafts 0/0 at c>=8, DL 1.0), while A/B (no cap) still draft at c=8/16/32 (DL 2.31/1.94/1.18). On the PRO 6000 that gate is a large win at c=16/32 (verify cost exceeds acceptance there) but a loss at c=8, where drafting still pays (+3.3% for B over C). At c=4, `df2_c4_cap=8` lowers DL 2.38 → 1.72 and costs 2.5% vs B.
- C's 95% CIs at c=4/8 are wide because C's per-workload profile differs from A/B (C is higher on code, lower on structured) and the bootstrap resamples steady samples; the legs themselves are tight (C1/C2 within 0.06%), and both C legs sit below both B legs at c=4 and c=8.
- Window-rate deltas for C vs A/B are not meaningful (different DL), so only tok/s is reported for C.
- Implication for PRO 6000 recipes: `--ple-io ram` everywhere; for DF2 at high concurrency, a busy-slot gate around 16 (draft at c<=8, plain-style decode at c>=16) would combine B's c=4/8 numbers with C's c=16/32 numbers. That threshold was not tested here (follow-up).

## 4. Cross-card comparison (`B_ram` vs `A_direct`, stream decode)

| Cell | RTX 5090 32 GB (#211, RTX 5090 box) | **RTX PRO 6000 96 GB (#250, RTX PRO 6000 box)** |
|---|---|---|
| Plain c=1 | +0.50% | **+1.71%** |
| DF2 c=1 | -1.93% (inconclusive, A-spread 3.11%) | **+3.33%** (A-spread 1.25%, 2/2) |
| DF2 c=4 | +1.07% | **+4.92%** |
| DF2 c=8 | +1.01% | **+3.05%** |
| DF2 c=16 | +0.85% | **+3.51%** |
| DF2 c=32 | +0.48% | **+2.60%** |
| DF2 c=64 | -0.16% (expert cliff on 32 GB) | **+1.85%** |

## Files

- `host_env.txt` — `ulimit -l`, THP, meminfo, GPU power/clock, binary SHA-256.
- `ple_reader_log.txt` — PleReader / FileExpertSource startup lines for `B_ram` and `A_direct`.
- `parity/summary.json`, `parity/**/meta.json` — per-cell token and draft comparison, load times, process RSS/AnonHugePages at READY.
- `abba/{ab,abc}/summary-*.json`, `abba/**/summary.json`, `abba/**/<leg>/result.json` — per-leg samples and telemetry; `abba/job.log`, `parity/job.log` — driver logs.
- `harness/` — `run_parity.py`, `run_abba.py`, `run_all_abba.sh` (derived from the internal run harness).
- `binaries.sha256`, `pack.sha256`.
