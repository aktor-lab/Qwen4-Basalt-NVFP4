# RTX PRO 6000 Blackwell 96 GB (`sm_120`): Neon A112 Reclamation — Decoupled Resident `sh_read` + `nat_xq` Fusion (`1e0c6ed9` vs RC1 `4e74c440`) — internal run (Tier-3 flagship)

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Summary

- **Verdict: PASS / KEEP.** 100% exact greedy token-ID parity (`14,464 / 14,464`, 10,240/10,240 resident experts, identical draft counts) and a strictly positive cold A1→B1→B2→A2 result in **all 12 cells** (Plain + DFlash2, `c=1..64`) with every 95% CI above zero. Gains range **+1.80% .. +4.50%** vs `mean(A)`. **No cell crosses the `>= +5%` breakthrough bar**, and it is not a new PRO 6000 champion: absolute throughput is below the Unified RC2 champion (`6278d542`, internal run, separate session) in every cell with an RC2 reference except DF2 c=4 (1,073.54 vs 1,054.96 tok/s, cross-session, not a bracketed comparison).
- **Candidate:** `private lab engine` `opt/qwen4-rc1-resident-shread-natxq` @ `1e0c6ed9100f2d01fe9c7ff95981c249fabb184e`, CAS `7871189817ceb1fd79fa075eeb4d11c7a268d680c522f995907a42964dc052db` (Tier-0 PASS, `sm_120a`, GCC 15.2.0 / CUDA 13.1.115).
- **Baseline:** RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`, CAS `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a`.
- **Host:** RTX PRO 6000 box, NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB), driver 580.178.04, stock clocks, 600 W limit, `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`. Host glibc is 2.43, so both CAS binaries ran natively (no loader wrapper); both SHA-256 digests matched (`binaries.sha256`). Zero kernel edits, zero local builds.
- **Pack:** official #1263 `Qwen4-35B-A3B-NVFP4.basalt` + RadixArk Qwen4-35B-A3B DFlash2 drafter (`pack.sha256`).
- **Common flags:** `--kv int8 --ple-io direct --prompt-cache 0 --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --max-context 8704 --exp a3b_down_stream_min=65,df2_max_t=8`; DFlash2 adds `--spec 8 --dflash2 <drafter>`, Plain uses `--spec 0`. Full commands in `harness/`.
- **Scope:** decode and concurrency only; prefill was not measured or reported.
- **Fairness:** a competing CPU build (`cmake --build ... --target basalt`, ninja -j16) started on the host during the DF2 c=64 bracket. The harness SIGSTOPped it for every arm and resumed it afterwards; DF2 c=64 B1 was discarded and re-run because the build was detected mid-arm.

## 1. Exact greedy token-ID parity (fail-fast, `--deterministic-parity`, 8K prompts × 128 greedy tokens)

| Cell | Exact token IDs vs `4e74c440` | Drafts base → cand / cross-checks | Status |
|---|---:|---|---|
| plain c=1 | 384 / 384 | — | PASS |
| df2 c=1 | 384 / 384 | 258/875 → 258/875 (exact=True); == Plain c=1 384/384; cold A/A 384/384 | PASS |
| plain c=8 | 1,024 / 1,024 | — | PASS |
| plain c=16 | 2,048 / 2,048 | — | PASS |
| df2 c=16 | 2,048 / 2,048 | 0/0 → 0/0; == Plain c=16 2048/2048 | PASS |
| plain c=64 | 8,192 / 8,192 | — | PASS |
| **Total** | **14,464 / 14,464** | 10,240/10,240 resident (0 spill) in every run | **PASS** |

Batched DFlash2 `BGEN` at `c=16` logs `drafts accepted 0 of 0` on both binaries, the same as the internal run harness on this host, so that cell is checked for exact tokens against both the baseline DF2 run and the Plain run rather than draft acceptance. Draft acceptance is exercised and identical at c=1 (parity) and c=1/c=4 (ABBA).

## 2. Cold A1→B1→B2→A2 decode & concurrency (8K int8, 128 tok/request, 1 cold + 6 steady samples per arm over code/prose/structured)

`tok/s` = steady summed-stream decode (mean of steady samples). Δ and 95% CI from a 10,000-resample paired bootstrap over steady samples. Peak VRAM, median active GPU power, peak power and median SM clock per arm come from 250 ms `nvidia-smi` sampling.

### Plain (`--spec 0`)

| c | A1 | B1 | B2 | A2 | mean A → mean B | Δ vs mean(A) [95% CI] | Δ vs max(A) [95% CI] | A-spread | Δ ms/win | Peak VRAM A/B (MiB) | Power med A/B (W) | Peak power (W) | SM clk A/B (MHz) | Drafts acc/off per arm | RC2 #204 ref |
|---:|---:|---:|---:|---:|---|---|---|---:|---:|---|---|---:|---|---|---:|
| 1 | 331.32 | 343.31 | 343.47 | 331.35 | **331.34 → 343.39** | **+3.64%** [3.4, 3.85] | +3.63% [3.39, 3.83] | 0.01% | -0.105 | 20372 / 20372 | 490.0 / 495.0 | 529.9 | 2726 / 2748 | — | 349.21 |
| 4 | 754.05 | 768.64 | 766.56 | 754.01 | **754.03 → 767.60** | **+1.80%** [1.46, 2.24] | +1.80% [1.37, 2.08] | 0.01% | -0.092 | 20962 / 20962 | 507.3 / 513.2 | 559.5 | 2654 / 2658 | — | — |
| 8 | 1216.13 | 1269.07 | 1269.81 | 1215.34 | **1215.74 → 1269.44** | **+4.42%** [4.28, 4.55] | +4.38% [4.19, 4.5] | 0.07% | -0.278 | 21796 / 21772 | 534.9 / 538.0 | 564.0 | 2640 / 2632 | — | 1281.74 |
| 16 | 1578.33 | 1610.88 | 1619.46 | 1577.89 | **1578.11 → 1615.17** | **+2.35%** [1.69, 2.93] | +2.33% [1.65, 2.88] | 0.03% | -0.232 | 23180 / 23228 | 545.4 / 546.5 | 566.6 | 2612 / 2610 | — | 1716.22 |
| 32 | 1935.08 | 1983.47 | 1983.40 | 1933.44 | **1934.26 → 1983.43** | **+2.54%** [2.49, 2.61] | +2.50% [2.44, 2.56] | 0.09% | -0.410 | 25980 / 26100 | 548.1 / 548.3 | 586.3 | 2598 / 2602 | — | 2111.45 |
| 64 | 2150.78 | 2199.13 | 2199.00 | 2144.07 | **2147.43 → 2199.07** | **+2.40%** [2.27, 2.61] | +2.24% [2.18, 2.32] | 0.31% | -0.698 | 31834 / 31824 | 548.0 / 547.8 | 595.2 | 2598 / 2595 | — | 2361.02 |

### DFlash2 (`--spec 8`)

| c | A1 | B1 | B2 | A2 | mean A → mean B | Δ vs mean(A) [95% CI] | Δ vs max(A) [95% CI] | A-spread | Δ ms/win | Peak VRAM A/B (MiB) | Power med A/B (W) | Peak power (W) | SM clk A/B (MHz) | Drafts acc/off per arm | RC2 #204 ref |
|---:|---:|---:|---:|---:|---|---|---|---:|---:|---|---|---:|---|---|---:|
| 1 | 556.76 | 589.58 | 582.75 | 569.16 | **562.96 → 586.16** | **+4.12%** [2.86, 6.52] | +2.99% [2.4, 3.39] | 2.20% | -0.235 | 21340 / 21336 | 528.6 / 524.1 | 549.9 | 2696 / 2681 | 514/1163 | 606.84 |
| 4 | 1041.28 | 1076.48 | 1070.60 | 1039.06 | **1040.17 → 1073.54** | **+3.21%** [2.71, 3.6] | +3.10% [2.6, 3.46] | 0.21% | -0.209 | 22004 / 22006 | 526.9 / 526.8 | 557.0 | 2647 / 2647 | 1318/1783 | 1054.96 |
| 8 | 1265.38 | 1322.15 | 1322.44 | 1265.28 | **1265.33 → 1322.30** | **+4.50%** [4.27, 4.72] | +4.50% [4.25, 4.72] | 0.01% | -0.272 | 22766 / 22768 | 535.5 / 536.2 | 560.7 | 2628 / 2632 | 0/0 | 1300.05 |
| 16 | 1628.72 | 1659.57 | 1663.01 | 1628.08 | **1628.40 → 1661.29** | **+2.02%** [1.57, 2.39] | +2.00% [1.55, 2.33] | 0.04% | -0.192 | 24422 / 24422 | 542.0 / 542.4 | 572.8 | 2614 / 2614 | 0/0 | 1733.89 |
| 32 | 1964.59 | 2004.12 | 2008.67 | 1964.13 | **1964.36 → 2006.39** | **+2.14%** [1.79, 2.36] | +2.13% [1.77, 2.34] | 0.02% | -0.340 | 27752 / 27750 | 543.0 / 543.4 | 595.1 | 2602 / 2604 | 0/0 | 2130.23 |
| 64 | 2166.63 | 2207.71 | 2214.30 | 2165.48 | **2166.06 → 2211.01** | **+2.08%** [1.85, 2.27] | +2.05% [1.84, 2.22] | 0.05% | -0.599 | 34406 / 34408 | 543.2 / 542.9 | 596.5 | 2598 / 2602 | 0/0 | 2392.28 |

DF2 c=1: the A1/A2 spread is 2.20% (556.76 vs 569.16), so the vs-mean CI is wide; vs `max(A)` the gain is +2.99% [2.40, 3.39], with -0.235 ms/win and identical drafts (514/1,163 per arm). DF2 c≥8 logs 0 drafts under `--max-running c` with `df2_max_t=8`, so those cells measure the batched verify path, identically on both binaries.

## 3. Cross-card consistency

| Card | Item | Range of gains vs mean(A) | ≥ +5%? |
|---|---|---|---|
| RTX PRO 4500 32 GB | #173 | −1.19% .. +3.04% | no |
| RTX 5090 32 GB | #193 | +1.41% .. +4.54% | no |
| **RTX PRO 6000 96 GB** | **#222** | **+1.80% .. +4.50% (all 12 cells, all CIs > 0)** | **no** |

## 4. Files

- `parity/summary.json`: per-cell parity, draft counts, timings.
- `abba/summary-plain.json`, `abba/summary-df2.json`: per-arm means/medians, bootstrap CIs, VRAM, power, clocks.
- `harness/run_parity.py`, `harness/run_abba.py`: exact harnesses (derived from internal run).
- `binaries.sha256`, `pack.sha256`, `tier0.json`.

