# RTX PRO 6000 Blackwell 96 GB (`sm_120`): Internal run — Zero-Compile `--ple-io ram` + `df2_busy_slots=16` on Unified RC2 `6278d542`

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

Upstream credit for the `--ple-io ram` launch lever: [`CallitaCrushes/blackwell-builder-lab`](https://github.com/CallitaCrushes/blackwell-builder-lab) (MIT License, commit `132aba88`), used without its `sudo -n prlimit` line.

Queue card `basalt-sm120/002-rc2-pro6000-ple-io-ram-and-df2-busy16`. Follow-up to internal run (`receipts/rtxpro6000-callita-ple-io-ram-4e74c440-20261205/`, RC1 `4e74c440`).

## Summary

- **Verdict: KEEP `B_rc2_ram` (`--ple-io ram`) on RC2.** Positive in **12/12 cells**, every 95% CI > 0, every cell 2/2 B legs above max(A).
  - DF2 c=1/4/8/16/32/64: **+3.34 / +3.98 / +3.60 / +4.28 / +3.33 / +1.87%**.
  - Plain c=1/4/8/16/32/64: **+2.09 / +4.40 / +3.59 / +4.49 / +3.12 / +2.14%**.
- **`C_rc2_ram_busy16` (`df2_busy_slots=16` on top of B, RC2's `df2_max_t=8`) is ~a no-op:** vs B −0.01..+0.04% at c=1..8 (CIs straddle 0) and **+0.34% / +0.20% / +0.07%** at c=16/32/64 (CIs > 0, small). It does **not** reproduce internal run's +6.5..+7.7% at c=16..32, because RC2's `df2_max_t=8` already stops DFlash2 drafting once 8 or more slots run: A, B and C all show 0/0 drafts and DL 1.0 at DF2 c>=8. The #250 gain was already captured by RC2's flag choice, so the busy gate has nothing left to remove. **No c=8 regression** (−0.01% [−0.02, 0.01]).
- **New finding: `D_rc2_ram_t40_busy16` (`df2_max_t=40,df2_busy_slots=16`, ram) wins DF2 c=8 by +8.24%** [3.89, 12.73] over C (1,370.92 → 1,483.93 tok/s, DL 1.0 → 2.47, both D legs above both C legs). It equals C at c=1 (+0.28%), c=16 (−0.01%) and c=32 (+0.25%). RC2's `df2_max_t=8` turns drafting off at c=8, where drafting still pays on the PRO 6000. Against the in-run A_rc2_direct c=8 mean (1,324.59, cross-bracket so indicative only), D is **+12.0%**. Not measured in ABBA: c=4 (parity shows D drafts more at c=4: 608/1015 vs 433/612) and c=64 (D should equal C there because the busy gate turns drafting off). **Recommendation:** a follow-up ABBA of D vs B at c=4 and c=64 before making `df2_max_t=40,df2_busy_slots=16` the PRO 6000 RC2 recipe default.
- **≥ +5% breakthrough on RC2 c=64 (2,392 tok/s)?** **No.** The in-run A_rc2_direct DF2 c=64 reproduces the RC2 number (2,393.20), and the best c=64 arm is C at **2,439.55 (+1.94%)**, with B at 2,437.85 (+1.87%). The ≥ +5% threshold is crossed only at **DF2 c=8**, by D (+8.2% vs C, about +12% vs A).
- **Parity (fail-fast, `--deterministic-parity`, 8K × 128 greedy):** B vs A **31,488 / 31,488** tokens with identical draft counts in every cell. C vs A **31,488 / 31,488** tokens, also with identical draft counts. D vs A **15,744 / 15,744** tokens (DF2 only); D's draft counts differ at c=4/8 by design. Plain and DF2 cells cover c=1/4/8/16/32.
- **Host RAM / privilege:** `ulimit -l` = 8192 KiB, THP `madvise`, no explicit hugepages. PleReader staged the **20.27 GiB** PLE table in anonymous RAM (`MADV_HUGEPAGE`) in 3.9 s; mlock soft-failed and the pages stayed resident. AnonHugePages at READY was 22.5 GiB (B/C/D) vs 2.2 GiB (A). Load to READY: A 5.5–5.9 s, B/C/D 9.0–9.5 s. **No sudo, no prlimit, stock power and clocks.**
- **Binary:** untouched Unified RC2 `6278d54247f615a6103b7b917b87d6d173cfa13d`, CAS `a47d58bbc9809a7a7ae15f059e13b695d5f1ec0420c3652a3b64054925b97b0f` (SHA-256 re-verified at the start of every script). The same binary ran in every arm: zero builds, zero kernel edits. Pack: official #1263 `Qwen4-35B-A3B-NVFP4.basalt` + RadixArk DFlash2 drafter (`pack.sha256`).
- **Host caveat, telemetry:** at 06:16 UTC, just before this run, an unattended upgrade moved the NVIDIA userland to **580.196.07** while the loaded kernel module stayed at **580.178.04** (reboot pending, and not allowed here). CUDA works (cuInit/alloc OK, all runs clean), but **NVML/`nvidia-smi` fails** ("Driver/library version mismatch"). Consequences:
  - Peak VRAM comes from a `cuMemGetInfo` poller (`harness/vram_poll.py`, 250 ms). Its own context uses 559 MiB, so tables show raw peak and engine-net peak in parentheses.
  - **Power, SM clock and temperature could not be recorded.** The power limit and clocks were not touched (stock 600 W per internal run's `host_env.txt` on the same box).
  - internal run ran on 580.178 userland, so compare absolute numbers across the two receipts with care. All comparisons inside this receipt are within-run brackets.
- **Fairness:** the SIGSTOP/SIGCONT build-pause hook and build watcher were armed on every timed leg. No CPU builds ran during the brackets, and no process was left stopped. **Scope:** decode and concurrency only; prefill not measured.

## Arms and flags

Common raw `basalt --serve` flags: `--max-context 8704 --max-running c --kv int8 --prompt-cache 0 --expert-cache 10240 --expert-profile qwen4exp-40x256.prof --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --ram-reserve-mib 4096 --vram-reserve-mib 6200 --checkpoint-pool-mib 0 --pool-workers 4 --prefill-cpu-share 0 --eos-ids 2147483647 --decode-timing`. DF2 adds `--spec 8 --dflash2 <drafter>`; Plain uses `--spec 0`. `--answer-room 0` is an HTTP front-end flag the raw binary does not have; the wire protocol fixes output length per request. Full commands are in `**/command.json`.

| Arm | `--ple-io` | `--exp` |
|---|---|---|
| `A_rc2_direct` | `direct` | `a3b_down_stream_min=65,df2_max_t=8` |
| `B_rc2_ram` | `ram` | same as A |
| `C_rc2_ram_busy16` | `ram` | A + `df2_busy_slots=16` |
| `D_rc2_ram_t40_busy16` | `ram` | `a3b_down_stream_min=65,df2_max_t=40,df2_busy_slots=16` |

## 1. Exact greedy parity

The raw per-cell log is in `parity/job.log`. c=1 runs code/prose/structured as three GENs in one process. c>=4 runs two BGEN rounds with slot reuse.

```
[PARITY plain c= 1] A drafts=0/0 | B 384/384 match=True drafts=0/0 exact=True | C 384/384 match=True drafts=0/0 exact=True | load 5.58/9.19/9.2s
[PARITY plain c= 4] A drafts=0/0 | B 1024/1024 match=True drafts=0/0 exact=True | C 1024/1024 match=True drafts=0/0 exact=True | load 5.58/8.99/9.12s
[PARITY plain c= 8] A drafts=0/0 | B 2048/2048 match=True drafts=0/0 exact=True | C 2048/2048 match=True drafts=0/0 exact=True | load 5.51/9.03/9.2s
[PARITY plain c=16] A drafts=0/0 | B 4096/4096 match=True drafts=0/0 exact=True | C 4096/4096 match=True drafts=0/0 exact=True | load 5.51/9.26/9.09s
[PARITY plain c=32] A drafts=0/0 | B 8192/8192 match=True drafts=0/0 exact=True | C 8192/8192 match=True drafts=0/0 exact=True | load 5.61/9.1/9.05s
[PARITY df2   c= 1] A drafts=271/833 | B 384/384 match=True drafts=271/833 exact=True | C 384/384 match=True drafts=271/833 exact=True | D 384/384 match=True drafts=271/833 exact=True | load 5.78/9.46/9.41/9.48s
[PARITY df2   c= 4] A drafts=433/612 | B 1024/1024 match=True drafts=433/612 exact=True | C 1024/1024 match=True drafts=433/612 exact=True | D 1024/1024 match=True drafts=608/1015 exact=False | load 5.77/9.54/9.48/9.55s
[PARITY df2   c= 8] A drafts=0/0 | B 2048/2048 match=True drafts=0/0 exact=True | C 2048/2048 match=True drafts=0/0 exact=True | D 2048/2048 match=True drafts=1239/1995 exact=False | load 5.86/9.29/9.32/9.27s
[PARITY df2   c=16] A drafts=0/0 | B 4096/4096 match=True drafts=0/0 exact=True | C 4096/4096 match=True drafts=0/0 exact=True | D 4096/4096 match=True drafts=0/0 exact=True | load 5.8/9.45/9.46/9.53s
[PARITY df2   c=32] A drafts=0/0 | B 8192/8192 match=True drafts=0/0 exact=True | C 8192/8192 match=True drafts=0/0 exact=True | D 8192/8192 match=True drafts=0/0 exact=True | load 5.8/9.38/9.35/9.39s
EXACT PARITY ALL PASS: B_rc2_ram_vs_A 31488/31488, C_rc2_ram_busy16_vs_A 31488/31488, D_rc2_ram_t40_busy16_vs_A 15744/15744
```

## 2. Cold bracketed ABBA (8K int8, 128 tok/request)

Each leg is a fresh process (cold boot; the first sample is discarded). Steady samples per leg: 18 at DF2 c=1, 12 at c<=8 (and Plain c=1), 6 at c>=16, rotating code/prose/structured. Bracket order: A1→B1→C1→C2→B2→A2 (symmetric). `tok/s` is the steady summed-stream decode rate (mean of steady samples). Δ and 95% CIs come from a 10,000-resample paired bootstrap. `Δ ms/step` is B's change in ms per decode window vs A. Power and clock are not available (see the host caveat above).

### A vs B vs C

| Mode | c | A1 | B1 | C1 | C2 | B2 | A2 | mean A → mean B | B vs mean(A) [95% CI] | B vs max(A) [95% CI] | A-spread | B>max(A) | Δ ms/step B | mean C | C vs mean(A) [95% CI] | C vs mean(B) [95% CI] | DL A/B/C | Drafts acc/off A1/B1/C1 | Peak VRAM A1/B1/C1 MiB (engine net) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---|---|---|---|---|
| df2 | 1 | 581.15 | 600.68 | 601.31 | 601.27 | 601.38 | 582.01 | 581.58 → 601.03 | **+3.34%** [2.84, 3.88] | +3.27% [2.77, 3.81] | 0.148% | 2/2 | -0.174 | 601.29 | +3.39% [2.89, 3.93] | +0.04% [-0.0, 0.08] | 2.6395/2.6395/2.6395 | 1510/3577 / 1510/3577 / 1510/3577 | 21896.6 (21337.4) / 21896.6 (21337.4) / 21896.6 (21337.4) |
| df2 | 4 | 1,069.45 | 1,111.43 | 1,111.27 | 1,110.93 | 1,110.99 | 1,067.98 | 1,068.72 → 1,111.21 | **+3.98%** [2.91, 4.93] | +3.90% [2.85, 4.85] | 0.138% | 2/2 | -0.255 | 1,111.10 | +3.97% [2.91, 4.91] | -0.01% [-0.07, 0.05] | 1.7184/1.7184/1.7184 | 2592/3630 / 2592/3630 / 2592/3630 | 22566.6 (22007.4) / 22566.6 (22007.4) / 22566.6 (22007.4) |
| df2 | 8 | 1,324.83 | 1,372.29 | 1,372.26 | 1,372.03 | 1,372.28 | 1,324.35 | 1,324.59 → 1,372.28 | **+3.60%** [2.59, 4.52] | +3.58% [2.55, 4.5] | 0.036% | 2/2 | -0.217 | 1,372.14 | +3.59% [2.58, 4.51] | -0.01% [-0.02, 0.01] | 1.0/1.0/1.0 | 0/0 / 0/0 / 0/0 | 23320.6 (22761.4) / 23320.6 (22761.4) / 23320.6 (22761.4) |
| df2 | 16 | 1,736.19 | 1,810.68 | 1,816.90 | 1,817.08 | 1,810.90 | 1,736.60 | 1,736.39 → 1,810.79 | **+4.28%** [2.92, 5.49] | +4.27% [2.91, 5.46] | 0.024% | 2/2 | -0.391 | 1,816.99 | +4.64% [3.25, 5.88] | +0.34% [0.32, 0.36] | 1.0/1.0/1.0 | 0/0 / 0/0 / 0/0 | 24978.6 (24419.4) / 24978.6 (24419.4) / 24956.6 (24397.4) |
| df2 | 32 | 2,135.92 | 2,206.06 | 2,209.72 | 2,209.66 | 2,204.65 | 2,132.63 | 2,134.28 → 2,205.36 | **+3.33%** [2.36, 4.1] | +3.25% [2.32, 3.99] | 0.154% | 2/2 | -0.494 | 2,209.69 | +3.53% [2.56, 4.31] | +0.20% [0.18, 0.21] | 1.0/1.0/1.0 | 0/0 / 0/0 / 0/0 | 28304.6 (27745.4) / 28304.6 (27745.4) / 28302.6 (27743.4) |
| df2 | 64 | 2,393.35 | 2,437.72 | 2,439.46 | 2,439.63 | 2,437.99 | 2,393.05 | 2,393.20 → 2,437.85 | **+1.87%** [1.07, 2.59] | +1.86% [1.05, 2.58] | 0.013% | 2/2 | -0.500 | 2,439.55 | +1.94% [1.15, 2.63] | +0.07% [0.04, 0.09] | 1.0/1.0/1.0 | 0/0 / 0/0 / 0/0 | 34960.6 (34401.4) / 34960.6 (34401.4) / 34960.6 (34401.4) |
| plain | 1 | 349.48 | 356.75 | 356.91 | 356.86 | 357.32 | 349.96 | 349.72 → 357.03 | **+2.09%** [1.51, 2.64] | +2.02% [1.47, 2.53] | 0.137% | 2/2 | -0.058 | 356.88 | +2.05% [1.46, 2.6] | -0.04% [-0.07, -0.02] | 1.0/1.0/1.0 | 0/0 / 0/0 / 0/0 | 20926.6 (20367.4) / 20926.6 (20367.4) / 20926.6 (20367.4) |
| plain | 4 | 790.95 | 825.38 | 825.56 | 825.43 | 825.52 | 790.32 | 790.63 → 825.45 | **+4.40%** [3.04, 5.66] | +4.36% [3.01, 5.6] | 0.08% | 2/2 | -0.224 | 825.49 | +4.41% [3.03, 5.68] | +0.01% [-0.03, 0.04] | 1.0/1.0/1.0 | 0/0 / 0/0 / 0/0 | 21516.6 (20957.4) / 21532.6 (20973.4) / 21532.6 (20973.4) |
| plain | 8 | 1,296.39 | 1,342.85 | 1,342.49 | 1,342.64 | 1,341.94 | 1,295.35 | 1,295.87 → 1,342.39 | **+3.59%** [2.56, 4.5] | +3.55% [2.52, 4.47] | 0.08% | 2/2 | -0.221 | 1,342.57 | +3.60% [2.57, 4.52] | +0.01% [-0.01, 0.03] | 1.0/1.0/1.0 | 0/0 / 0/0 / 0/0 | 22354.6 (21795.4) / 22326.6 (21767.4) / 22354.6 (21795.4) |
| plain | 16 | 1,705.64 | 1,782.25 | 1,782.06 | 1,781.95 | 1,782.67 | 1,706.22 | 1,705.93 → 1,782.46 | **+4.49%** [3.03, 5.63] | +4.47% [3.02, 5.63] | 0.034% | 2/2 | -0.414 | 1,782.01 | +4.46% [3.02, 5.63] | -0.03% [-0.07, 0.01] | 1.0/1.0/1.0 | 0/0 / 0/0 / 0/0 | 23720.6 (23161.4) / 23720.6 (23161.4) / 23724.6 (23165.4) |
| plain | 32 | 2,114.31 | 2,179.41 | 2,179.16 | 2,179.11 | 2,178.59 | 2,111.91 | 2,113.11 → 2,179.00 | **+3.12%** [1.87, 4.1] | +3.06% [1.84, 4.02] | 0.114% | 2/2 | -0.470 | 2,179.14 | +3.12% [1.9, 4.08] | +0.01% [-0.04, 0.05] | 1.0/1.0/1.0 | 0/0 / 0/0 / 0/0 | 26572.6 (26013.4) / 26524.6 (25965.4) / 26652.6 (26093.4) |
| plain | 64 | 2,362.64 | 2,411.97 | 2,412.65 | 2,412.15 | 2,412.54 | 2,360.96 | 2,361.80 → 2,412.26 | **+2.14%** [1.43, 2.79] | +2.10% [1.38, 2.78] | 0.071% | 2/2 | -0.577 | 2,412.40 | +2.14% [1.42, 2.8] | +0.01% [-0.02, 0.04] | 1.0/1.0/1.0 | 0/0 / 0/0 / 0/0 | 32378.6 (31819.4) / 32298.6 (31739.4) / 32378.6 (31819.4) |

### D vs C (follow-up arm: `df2_max_t=40` + `df2_busy_slots=16`)

| c | C1 | D1 | D2 | C2 | mean C → mean D | D vs mean(C) [95% CI] | D vs max(C) [95% CI] | C-spread | D>max(C) | DL C/D | Drafts acc/off C1/D1 | Peak VRAM C1/D1 MiB (engine net) |
|---:|---:|---:|---:|---:|---|---|---|---:|---:|---|---|---|
| 1 | 594.50 | 596.21 | 596.48 | 594.91 | 594.70 → 596.35 | **+0.28%** [0.23, 0.33] | +0.24% [0.19, 0.3] | 0.069% | 2/2 | 2.5861/2.5861 | 994/2368 / 994/2368 | 21896.6 (21337.4) / 22038.6 (21479.4) |
| 8 | 1,371.56 | 1,483.20 | 1,484.67 | 1,370.28 | 1,370.92 → 1,483.93 | **+8.24%** [3.89, 12.73] | +8.19% [3.84, 12.68] | 0.093% | 2/2 | 1.0/2.4665 | 0/0 / 7522/11898 | 23320.6 (22761.4) / 23838.6 (23279.4) |
| 16 | 1,813.30 | 1,813.55 | 1,812.81 | 1,813.29 | 1,813.30 → 1,813.18 | **-0.01%** [-0.04, 0.03] | -0.01% [-0.06, 0.02] | 0.001% | 1/2 | 1.0/1.0 | 0/0 / 0/0 | 24978.6 (24419.4) / 25084.6 (24525.4) |
| 32 | 2,205.27 | 2,210.41 | 2,210.12 | 2,204.19 | 2,204.73 → 2,210.26 | **+0.25%** [0.24, 0.26] | +0.23% [0.21, 0.24] | 0.049% | 2/2 | 1.0/1.0 | 0/0 / 0/0 | 28216.6 (27657.4) / 28252.6 (27693.4) |

## 3. Before → after on RC2 6278d542 (steady decode tok/s, in-run A_rc2_direct → best arm)

| Mode | c | A_rc2_direct | B_rc2_ram | C_rc2_ram_busy16 | D (cd bracket, vs C) | best Δ vs A |
|---|---:|---:|---:|---:|---:|---|
| DF2 | 1 | 581.58 | 601.03 | 601.29 | 596.35 vs 594.70 | +3.39% (C) |
| DF2 | 4 | 1,068.72 | 1,111.21 | 1,111.10 | — | +3.98% (B) |
| DF2 | 8 | 1,324.59 | 1,372.28 | 1,372.14 | **1,483.93** vs 1,370.92 | **≈ +12.0% (D, cross-bracket)**; +3.60% (B) |
| DF2 | 16 | 1,736.39 | 1,810.79 | 1,816.99 | 1,813.18 vs 1,813.30 | +4.64% (C) |
| DF2 | 32 | 2,134.28 | 2,205.36 | 2,209.69 | 2,210.26 vs 2,204.73 | +3.53% (C) |
| DF2 | 64 | 2,393.20 | 2,437.85 | 2,439.55 | — | +1.94% (C) |
| Plain | 1 | 349.72 | 357.03 | 356.88 | — | +2.09% (B) |
| Plain | 4 | 790.63 | 825.45 | 825.49 | — | +4.41% |
| Plain | 8 | 1,295.87 | 1,342.39 | 1,342.57 | — | +3.60% |
| Plain | 16 | 1,705.93 | 1,782.46 | 1,782.01 | — | +4.49% (B) |
| Plain | 32 | 2,113.11 | 2,179.00 | 2,179.14 | — | +3.12% |
| Plain | 64 | 2,361.80 | 2,412.26 | 2,412.40 | — | +2.14% |

## Interpretation

- `--ple-io ram` gains carry over from RC1 (#250) to RC2 at a similar size: +1.9..+4.5% across all cells. This is the zero-compile lever to ship for PRO 6000 hosts with >= ~24 GiB free host RAM (the recipes repo already defaults `--ple-io auto` → ram on >= 64 GB hosts).
- On RC2, `df2_busy_slots=16` is redundant with `df2_max_t=8`, which already stops drafting at c>=8. The remaining open lever is the c=8 drafting regime. Raising `df2_max_t` to 40 lets DF2 draft at c=8 (DL 2.47, +8.2%), while busy16 still turns drafting off at c>=16, where it loses on this card (#250: +6.5/+7.7% for off vs on at c=16/32).

## Files

- `host_env.txt`: `ulimit -l`, THP, meminfo, NVIDIA kernel-module vs userland versions, binary SHA-256.
- `ple_reader_log.txt`: PleReader / FileExpertSource startup lines (B, then A).
- `parity/summary.json`, `parity/**/{meta,command}.json`, `parity/job.log`.
- `abba/{abc,cd}/summary-*.json`, `abba/**/summary.json`, `abba/**/<leg>/{result,command}.json`, `abba/job.log`.
- `harness/`: `run_parity.py`, `run_abba.py`, `vram_poll.py`, `run_all.sh` (derived from the internal run harness).
- `binaries.sha256`, `pack.sha256`.
