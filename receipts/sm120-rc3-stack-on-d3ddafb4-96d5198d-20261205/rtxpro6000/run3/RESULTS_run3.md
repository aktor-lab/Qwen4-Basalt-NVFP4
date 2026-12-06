# Internal run run3 — RTX PRO 6000 extra Tier-3 qualify (extra run requested in review, outside the one-retry rule)

Equal collaborators: **Lasse (Maxrio9)** and **Niklas Lenz (Nipale-ai / @niklaslenz_ai)**.

**Run3 alone: owner gate FAIL on both panels. Pooled over all three runs (6 A legs vs 6 B legs): no cell separated below, so no REJECT.
Tier 2 `fast_gate`: PASS.**

A = public `d3ddafb4` (CAS `d0be1bfa`), B = `96d5198d` (CAS `ba7e8979`). A repeat of the **first** run: leg order A1→B1→B2→A2, panels
DF2 (`--mode dflash2`) and plain (`--mode plain`) as two jobs, same prompts, nonce seeds, calibration cache, flags, `start.sh --tier 96gb`,
pack `85d2c8607e`, profile `2a49b086`, 8K, c=1/4/8, 400 tok, 3 reps. `clock_state` from preflight (before and after):
`stock: true`, no lock units, power limit 600.0 W = default 600.0 W, max SM 3090 MHz. Clock and power settings were not touched.
Board during active decode: median SM 2,662-2,775 MHz, 528-543 W, <= 80 C. memguard: no trips on either job.

## Differences from run 1

- Output went to a new work dir so run-1/retry files stay untouched. `harness/cfg359.py` changes only that root; binaries, profile,
  fixtures and the GPU lock keep the run-1 paths. `abba359.py` and `job2_qualify.sh` are unchanged.
- The calibration cache was pre-filled from run 1 (run 1 filled it during its first leg, A1). conv is not cached and calibrates on every leg.
- The card was idle before launch; run 1 started right after the parity job.
- conv cells are 1.17-1.18% over the 8,192-token target on every leg (same as before); kept and flagged.

## Owner gate, run3 (REJECT = prose/conv separated below, delta < -1% and |delta| > A-leg spread)

| panel | cell | delta | A spread |
|---|---|---:|---:|
| DF2 | prose c1 stream | -1.66% | 0.33% |
| DF2 | prose c1 E2E | -2.37% | 0.50% |
| plain | conv c8 E2E | -1.26% | 0.34% |

None of the three run-1 REJECT cells recurred (DF2 prose c4 E2E -0.14%, DF2 conv c8 E2E +0.02%, plain prose c4 E2E +0.88%).

## The same cells in every run (B vs A)

| cell | run 1 | retry | run 3 | pooled 6v6 |
|---|---:|---:|---:|---:|
| DF2 prose c1 E2E | -1.22% | -2.35% | -2.37% | -1.98% (not separated) |
| DF2 prose c1 stream | -0.13% | +1.48% | -1.66% | -0.11% (not separated) |
| DF2 code c4 stream | -0.44% | -3.58% | -2.99% | -2.34% (not separated) |
| plain conv c8 E2E | +0.64% | +1.54% | -1.26% | +0.30% (not separated) |

## Reading

- plain conv c8 E2E changes sign between runs; nothing there points at B.
- **Watch item, not resolved: DF2 prose c1 E2E is negative in all three runs.** Per-leg values (tok/s), A: 341.6, 330.5, 332.7, 332.0,
  333.8, 332.1; B: 331.7, 332.2, **316.5**, 332.5, 331.2, **318.9**. The medians differ by -0.3%; the pooled mean is pulled down by two low
  B legs, and no A leg was that low. On the stream metric a low value of about 498.5 appeared once on each side (retry A2, run3 B2).
  These data do not show whether the two low B legs are chance or a property of the binary.
- DF2 code c4 stream (flag only, code is not a reject workload) is similar: the two lowest legs are B (242.4 retry, 248.9 run3).
- "No separated-below cell" with 6 legs per side is a much stricter condition than with 2, since it needs every B leg under every A leg.
  Read the pooled deltas along with it.

## Tier 2 `fast_gate` (DF2 panel, mean of prose/code/conv; parity rows reused from run 1, not re-run)

c1 stream 512.78 -> 509.02 (**-0.73%**, limit -1.0%); c8 E2E 573.36 -> 572.07 (**-0.23%**). Exact parity spec0 896/896, spec8 3,584/3,584
(reused rows). Toolchain match. **PASS** (`parity/gate_tier2.json`).

## Run3 per workload (tok/s, means of two legs per side)

### PRO 6000 DF2: 2 A legs vs 2 B legs (run3)
| workload | c | stream A | stream B | stream Δ | sep | E2E A | E2E B | E2E Δ | sep | E2E A spread | gate |
|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|---|
| prose | 1 | 514.31 | 505.76 | -1.66% | below | 332.94 | 325.03 | -2.37% | below | 0.50% | REJECT |
| prose | 4 | 265.98 | 267.13 | +0.43% | no | 518.82 | 518.11 | -0.14% | no | 1.51% | - |
| prose | 8 | 165.25 | 164.86 | -0.24% | below | 574.61 | 572.49 | -0.37% | no | 2.09% | flag |
| code | 1 | 527.54 | 526.12 | -0.27% | no | 347.34 | 344.01 | -0.96% | below | 0.96% | flag |
| code | 4 | 262.27 | 254.44 | -2.99% | below | 518.09 | 509.43 | -1.67% | no | 1.37% | flag |
| code | 8 | 166.43 | 166.35 | -0.05% | no | 578.34 | 576.50 | -0.32% | no | 0.78% | - |
| conv | 1 | 496.49 | 495.19 | -0.26% | no | 330.62 | 329.55 | -0.32% | no | 0.93% | - |
| conv | 4 | 264.64 | 264.85 | +0.08% | no | 511.38 | 510.12 | -0.25% | no | 1.56% | - |
| conv | 8 | 163.09 | 162.21 | -0.54% | below | 567.13 | 567.22 | +0.02% | no | 1.59% | flag |
| structured | 1 | 565.38 | 565.03 | -0.06% | no | 360.02 | 359.57 | -0.12% | no | 0.59% | - |
| structured | 4 | 262.38 | 260.44 | -0.74% | no | 511.12 | 509.19 | -0.38% | below | 0.12% | flag |
| structured | 8 | 161.83 | 162.56 | +0.45% | above | 570.08 | 569.25 | -0.14% | no | 0.85% | - |

### PRO 6000 plain: 2 A legs vs 2 B legs (run3)
| workload | c | stream A | stream B | stream Δ | sep | E2E A | E2E B | E2E Δ | sep | E2E A spread | gate |
|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|---|
| prose | 1 | 349.55 | 349.50 | -0.02% | no | 259.62 | 259.44 | -0.07% | below | 0.04% | flag |
| prose | 4 | 204.16 | 210.41 | +3.06% | above | 454.75 | 458.76 | +0.88% | no | 3.12% | - |
| prose | 8 | 157.24 | 160.28 | +1.93% | above | 567.84 | 561.81 | -1.06% | below | 1.38% | flag |
| code | 1 | 349.35 | 349.03 | -0.09% | below | 259.75 | 259.76 | +0.00% | no | 0.04% | flag |
| code | 4 | 213.67 | 214.64 | +0.45% | above | 466.99 | 468.32 | +0.29% | above | 0.09% | - |
| code | 8 | 162.56 | 162.45 | -0.06% | no | 572.84 | 574.59 | +0.31% | no | 1.08% | - |
| conv | 1 | 349.31 | 348.86 | -0.13% | below | 259.12 | 258.61 | -0.19% | no | 0.10% | flag |
| conv | 4 | 207.17 | 210.87 | +1.79% | no | 460.73 | 462.02 | +0.28% | no | 0.78% | - |
| conv | 8 | 159.10 | 159.52 | +0.26% | no | 568.94 | 561.79 | -1.26% | below | 0.34% | REJECT |
| structured | 1 | 349.13 | 349.15 | +0.01% | no | 259.48 | 259.38 | -0.04% | no | 0.16% | - |
| structured | 4 | 208.75 | 209.02 | +0.13% | no | 462.64 | 462.87 | +0.05% | no | 0.47% | - |
| structured | 8 | 158.15 | 157.69 | -0.29% | no | 566.07 | 566.78 | +0.13% | no | 0.64% | - |

## Pooled view, all three runs

### PRO 6000 DF2: 6 A legs vs 6 B legs (run1, retry, run3)
| workload | c | stream A | stream B | stream Δ | sep | E2E A | E2E B | E2E Δ | sep | E2E A spread | gate |
|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|---|
| prose | 1 | 511.19 | 510.61 | -0.11% | no | 333.78 | 327.18 | -1.98% | no | 3.34% | - |
| prose | 4 | 265.97 | 266.78 | +0.30% | no | 517.03 | 514.80 | -0.43% | no | 2.79% | - |
| prose | 8 | 165.01 | 164.69 | -0.20% | no | 572.66 | 572.44 | -0.04% | no | 2.24% | - |
| code | 1 | 526.50 | 526.67 | +0.03% | no | 345.73 | 345.30 | -0.13% | no | 2.08% | - |
| code | 4 | 263.56 | 257.39 | -2.34% | no | 517.20 | 513.69 | -0.68% | no | 1.37% | - |
| code | 8 | 166.40 | 166.45 | +0.03% | no | 575.79 | 574.35 | -0.25% | no | 2.42% | - |
| conv | 1 | 495.45 | 495.59 | +0.03% | no | 330.11 | 329.62 | -0.15% | no | 1.29% | - |
| conv | 4 | 262.37 | 264.05 | +0.64% | no | 511.51 | 509.19 | -0.45% | no | 1.56% | - |
| conv | 8 | 162.56 | 162.36 | -0.12% | no | 566.68 | 564.27 | -0.43% | no | 1.71% | - |
| structured | 1 | 564.95 | 565.23 | +0.05% | no | 354.83 | 359.71 | +1.38% | no | 4.89% | - |
| structured | 4 | 261.04 | 260.42 | -0.24% | no | 509.97 | 508.61 | -0.27% | no | 0.58% | - |
| structured | 8 | 162.00 | 162.46 | +0.28% | no | 570.29 | 569.09 | -0.21% | no | 0.85% | - |

### PRO 6000 plain: 6 A legs vs 6 B legs (run1, retry, run3)
| workload | c | stream A | stream B | stream Δ | sep | E2E A | E2E B | E2E Δ | sep | E2E A spread | gate |
|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|---|
| prose | 1 | 349.53 | 349.41 | -0.03% | no | 258.65 | 259.49 | +0.33% | no | 2.68% | - |
| prose | 4 | 208.39 | 210.62 | +1.07% | no | 460.01 | 460.67 | +0.14% | no | 3.89% | - |
| prose | 8 | 158.74 | 159.39 | +0.41% | no | 566.30 | 565.71 | -0.11% | no | 2.29% | - |
| code | 1 | 349.49 | 349.21 | -0.08% | no | 259.93 | 259.63 | -0.11% | no | 0.37% | - |
| code | 4 | 212.26 | 214.23 | +0.93% | no | 465.34 | 466.60 | +0.27% | no | 2.30% | - |
| code | 8 | 162.47 | 161.84 | -0.38% | no | 575.25 | 572.96 | -0.40% | no | 1.38% | - |
| conv | 1 | 349.19 | 348.86 | -0.10% | no | 258.96 | 258.80 | -0.06% | no | 0.24% | - |
| conv | 4 | 209.17 | 210.97 | +0.86% | no | 461.47 | 462.36 | +0.19% | no | 0.97% | - |
| conv | 8 | 159.59 | 159.33 | -0.16% | no | 564.47 | 566.15 | +0.30% | no | 1.78% | - |
| structured | 1 | 349.22 | 349.06 | -0.05% | no | 259.27 | 259.12 | -0.06% | no | 0.27% | - |
| structured | 4 | 207.31 | 207.68 | +0.18% | no | 460.94 | 462.31 | +0.30% | no | 1.22% | - |
| structured | 8 | 157.68 | 158.00 | +0.21% | no | 566.85 | 563.01 | -0.68% | no | 0.85% | - |

