**RTX 5090 (RTX 5090 box, 32gb-5090 tier) — DF2 (README default mode = pack's bundled DFlash2 via the auto rule), first run A1→B1→B2→A2** — owner gate **PASS**

| workload | c | stream A | stream B | Δ stream | sep | E2E A | E2E B | Δ E2E | sep | E2E A spread |
|---|---:|---:|---:|---:|:-:|---:|---:|---:|:-:|---:|
| prose | 1 | 567.82 | 584.92 | +3.01% | above | 341.56 | 346.64 | +1.49% | above | 0.56% |
| prose | 4 | 222.76 | 234.5 | +5.27% | no | 442.39 | 443.6 | +0.27% | no | 1.25% |
| prose | 8 | 149.79 | 160.01 | +6.82% | above | 491.44 | 514.05 | +4.60% | above | 0.64% |
| code | 1 | 570.66 | 585.74 | +2.64% | above | 341.77 | 347.28 | +1.61% | above | 0.35% |
| code | 4 | 216.87 | 228.06 | +5.16% | no | 440.35 | 442.58 | +0.51% | no | 0.87% |
| code | 8 | 142.29 | 154.63 | +8.68% | above | 487.76 | 508.91 | +4.34% | above | 0.52% |
| conv | 1 | 584.19 | 595.9 | +2.01% | above | 346.29 | 351.25 | +1.43% | above | 0.41% |
| conv | 4 | 236.26 | 236.97 | +0.30% | no | 445.45 | 450.28 | +1.09% | above | 0.25% |
| conv | 8 | 142.9 | 154.49 | +8.11% | above | 488.61 | 507.17 | +3.80% | above | 0.49% |
| structured | 1 | 523.61 | 538.31 | +2.81% | above | 325.1 | 329.35 | +1.31% | above | 1.17% |
| structured | 4 | 233.43 | 237.46 | +1.73% | no | 447.16 | 448.54 | +0.31% | no | 0.62% |
| structured | 8 | 142.7 | 151.62 | +6.25% | above | 491.76 | 505.31 | +2.75% | above | 0.08% |

Separated below: none

**RTX 5090 (RTX 5090 box, 32gb-5090 tier) — Plain (--mode plain), first run A1→B1→B2→A2** — owner gate **PASS**

| workload | c | stream A | stream B | Δ stream | sep | E2E A | E2E B | Δ E2E | sep | E2E A spread |
|---|---:|---:|---:|---:|:-:|---:|---:|---:|:-:|---:|
| prose | 1 | 350.97 | 351.02 | +0.02% | no | 250.8 | 250.62 | -0.07% | no | 0.23% |
| prose | 4 | 207.51 | 207.27 | -0.11% | no | 427.95 | 426.46 | -0.35% | below | 0.19% |
| prose | 8 | 152.59 | 152.67 | +0.05% | no | 512.12 | 512.22 | +0.02% | no | 0.04% |
| code | 1 | 350.57 | 350.61 | +0.01% | no | 249.82 | 249.61 | -0.09% | no | 0.21% |
| code | 4 | 210.56 | 210.69 | +0.06% | no | 430.65 | 430.68 | +0.01% | no | 0.41% |
| code | 8 | 154.53 | 154.47 | -0.04% | no | 515.21 | 515.0 | -0.04% | no | 0.08% |
| conv | 1 | 350.56 | 350.7 | +0.04% | no | 249.02 | 249.01 | -0.00% | no | 0.1% |
| conv | 4 | 206.06 | 206.32 | +0.13% | no | 424.72 | 424.42 | -0.07% | no | 0.14% |
| conv | 8 | 152.05 | 152.17 | +0.08% | above | 510.06 | 510.52 | +0.09% | no | 0.21% |
| structured | 1 | 350.61 | 350.57 | -0.01% | no | 249.31 | 249.3 | -0.01% | no | 0.06% |
| structured | 4 | 203.67 | 202.44 | -0.61% | no | 424.67 | 423.66 | -0.24% | no | 0.61% |
| structured | 8 | 151.37 | 151.08 | -0.19% | no | 510.17 | 509.9 | -0.05% | no | 0.19% |

Separated below: prose|c4|e2e -0.35% (A spread 0.19%) → flag

**RTX PRO 6000 (RTX PRO 6000 box, 96gb tier) — DF2 (README default mode = pack's bundled DFlash2 via the auto rule), first run A1→B1→B2→A2** — owner gate **FAIL**

| workload | c | stream A | stream B | Δ stream | sep | E2E A | E2E B | Δ E2E | sep | E2E A spread |
|---|---:|---:|---:|---:|:-:|---:|---:|---:|:-:|---:|
| prose | 1 | 513.35 | 512.67 | -0.13% | no | 336.06 | 331.97 | -1.22% | no | 3.32% |
| prose | 4 | 266.63 | 266.45 | -0.07% | no | 520.04 | 511.75 | -1.59% | below | 1.04% |
| prose | 8 | 164.34 | 164.19 | -0.09% | no | 571.18 | 568.5 | -0.47% | no | 1.2% |
| code | 1 | 526.92 | 526.54 | -0.07% | no | 346.09 | 345.33 | -0.22% | below | 0.25% |
| code | 4 | 262.82 | 261.68 | -0.44% | no | 516.62 | 515.47 | -0.22% | no | 0.23% |
| code | 8 | 166.74 | 166.6 | -0.08% | no | 573.42 | 573.0 | -0.07% | no | 2.37% |
| conv | 1 | 496.93 | 494.11 | -0.57% | no | 330.44 | 328.92 | -0.46% | no | 0.75% |
| conv | 4 | 258.12 | 264.55 | +2.49% | above | 512.19 | 507.56 | -0.90% | below | 0.4% |
| conv | 8 | 162.04 | 162.06 | +0.01% | no | 568.38 | 562.58 | -1.02% | below | 0.36% |
| structured | 1 | 564.44 | 565.22 | +0.14% | no | 350.8 | 359.7 | +2.54% | above | 4.02% |
| structured | 4 | 260.56 | 263.34 | +1.07% | above | 509.71 | 509.47 | -0.05% | no | 0.49% |
| structured | 8 | 162.03 | 162.5 | +0.28% | above | 571.02 | 569.39 | -0.28% | below | 0.02% |

Separated below: prose|c4|e2e -1.59% (A spread 1.04%) → REJECT; code|c1|e2e -0.22% (A spread 0.25%) → flag; conv|c4|e2e -0.90% (A spread 0.4%) → flag; conv|c8|e2e -1.02% (A spread 0.36%) → REJECT; structured|c8|e2e -0.28% (A spread 0.02%) → flag

**RTX PRO 6000 (RTX PRO 6000 box, 96gb tier) — Plain (--mode plain), first run A1→B1→B2→A2** — owner gate **FAIL**

| workload | c | stream A | stream B | Δ stream | sep | E2E A | E2E B | Δ E2E | sep | E2E A spread |
|---|---:|---:|---:|---:|:-:|---:|---:|---:|:-:|---:|
| prose | 1 | 349.24 | 349.44 | +0.06% | no | 256.38 | 259.58 | +1.25% | no | 2.62% |
| prose | 4 | 211.09 | 210.51 | -0.28% | below | 465.39 | 459.73 | -1.22% | below | 0.08% |
| prose | 8 | 158.87 | 160.16 | +0.82% | no | 564.32 | 567.7 | +0.60% | no | 1.96% |
| code | 1 | 349.88 | 349.27 | -0.17% | below | 260.3 | 259.66 | -0.24% | below | 0.23% |
| code | 4 | 209.3 | 214.29 | +2.38% | no | 463.57 | 466.37 | +0.60% | no | 2.3% |
| code | 8 | 162.3 | 161.19 | -0.68% | below | 576.98 | 571.85 | -0.89% | below | 0.25% |
| conv | 1 | 349.3 | 348.69 | -0.18% | no | 259.08 | 258.78 | -0.11% | below | 0.11% |
| conv | 4 | 209.78 | 210.81 | +0.49% | no | 461.66 | 462.08 | +0.09% | no | 0.75% |
| conv | 8 | 160.12 | 158.98 | -0.71% | below | 564.4 | 568.01 | +0.64% | above | 0.4% |
| structured | 1 | 349.39 | 349.01 | -0.11% | no | 259.25 | 259.16 | -0.03% | no | 0.2% |
| structured | 4 | 206.39 | 207.13 | +0.36% | no | 460.53 | 461.99 | +0.32% | no | 1.06% |
| structured | 8 | 157.44 | 158.29 | +0.54% | no | 567.32 | 556.36 | -1.93% | below | 0.32% |

Separated below: prose|c4|stream -0.28% (A spread 0.27%) → flag; prose|c4|e2e -1.22% (A spread 0.08%) → REJECT; code|c1|stream -0.17% (A spread 0.1%) → flag; code|c1|e2e -0.24% (A spread 0.23%) → flag; code|c8|stream -0.68% (A spread 0.16%) → flag; code|c8|e2e -0.89% (A spread 0.25%) → flag; conv|c1|e2e -0.11% (A spread 0.11%) → flag; conv|c8|stream -0.71% (A spread 0.18%) → flag; structured|c8|e2e -1.93% (A spread 0.32%) → flag

**RTX PRO 6000 (RTX PRO 6000 box, 96gb tier) — DF2 retry, reversed order B1→A1→A2→B2** — owner gate **PASS**

| workload | c | stream A | stream B | Δ stream | sep | E2E A | E2E B | Δ E2E | sep | E2E A spread |
|---|---:|---:|---:|---:|:-:|---:|---:|---:|:-:|---:|
| prose | 1 | 505.91 | 513.4 | +1.48% | no | 332.35 | 324.53 | -2.35% | no | 0.22% |
| prose | 4 | 265.3 | 266.75 | +0.55% | above | 512.24 | 514.56 | +0.45% | no | 1.53% |
| prose | 8 | 165.44 | 165.01 | -0.26% | below | 572.2 | 576.35 | +0.72% | above | 0.42% |
| code | 1 | 525.05 | 527.36 | +0.44% | above | 343.77 | 346.56 | +0.81% | above | 1.14% |
| code | 4 | 265.57 | 256.06 | -3.58% | no | 516.9 | 516.18 | -0.14% | no | 0.04% |
| code | 8 | 166.03 | 166.41 | +0.23% | no | 575.6 | 573.55 | -0.36% | below | 0.35% |
| conv | 1 | 492.93 | 497.47 | +0.92% | no | 329.26 | 330.38 | +0.34% | no | 0.83% |
| conv | 4 | 264.34 | 262.75 | -0.60% | no | 510.96 | 509.88 | -0.21% | no | 0.74% |
| conv | 8 | 162.56 | 162.82 | +0.16% | no | 564.52 | 563.01 | -0.27% | no | 0.91% |
| structured | 1 | 565.03 | 565.43 | +0.07% | no | 353.68 | 359.87 | +1.75% | no | 3.53% |
| structured | 4 | 260.19 | 257.49 | -1.04% | below | 509.06 | 507.15 | -0.38% | no | 0.09% |
| structured | 8 | 162.15 | 162.34 | +0.12% | no | 569.76 | 568.62 | -0.20% | no | 0.16% |

Separated below: prose|c8|stream -0.26% (A spread 0.01%) → flag; code|c8|e2e -0.36% (A spread 0.35%) → flag; structured|c4|stream -1.04% (A spread 0.04%) → flag

**RTX PRO 6000 (RTX PRO 6000 box, 96gb tier) — Plain retry, reversed order B1→A1→A2→B2** — owner gate **PASS**

| workload | c | stream A | stream B | Δ stream | sep | E2E A | E2E B | Δ E2E | sep | E2E A spread |
|---|---:|---:|---:|---:|:-:|---:|---:|---:|:-:|---:|
| prose | 1 | 349.79 | 349.3 | -0.14% | below | 259.95 | 259.45 | -0.19% | below | 0.02% |
| prose | 4 | 209.91 | 210.94 | +0.49% | above | 459.9 | 463.52 | +0.79% | above | 0.98% |
| prose | 8 | 160.12 | 157.74 | -1.49% | no | 566.75 | 567.62 | +0.15% | no | 0.94% |
| code | 1 | 349.24 | 349.33 | +0.03% | no | 259.73 | 259.48 | -0.10% | below | 0.07% |
| code | 4 | 213.8 | 213.76 | -0.02% | no | 465.46 | 465.11 | -0.07% | no | 1.14% |
| code | 8 | 162.55 | 161.88 | -0.41% | no | 575.94 | 572.46 | -0.60% | below | 0.04% |
| conv | 1 | 348.96 | 349.02 | +0.02% | no | 258.7 | 259.0 | +0.12% | above | 0.06% |
| conv | 4 | 210.57 | 211.22 | +0.31% | above | 462.03 | 462.98 | +0.20% | no | 0.4% |
| conv | 8 | 159.55 | 159.49 | -0.04% | no | 560.05 | 568.66 | +1.54% | above | 0.07% |
| structured | 1 | 349.12 | 349.0 | -0.03% | below | 259.1 | 258.82 | -0.11% | below | 0.06% |
| structured | 4 | 206.79 | 206.88 | +0.04% | no | 459.65 | 462.08 | +0.53% | above | 0.17% |
| structured | 8 | 157.45 | 158.04 | +0.37% | no | 567.16 | 565.9 | -0.22% | no | 0.67% |

Separated below: prose|c1|stream -0.14% (A spread 0.04%) → flag; prose|c1|e2e -0.19% (A spread 0.02%) → flag; code|c1|e2e -0.10% (A spread 0.07%) → flag; code|c8|e2e -0.60% (A spread 0.04%) → flag; structured|c1|stream -0.03% (A spread 0.01%) → flag; structured|c1|e2e -0.11% (A spread 0.06%) → flag

**RTX PRO 6000 (RTX PRO 6000 box, 96gb tier) — DF2 (README default mode = pack's bundled DFlash2 via the auto rule), third run A1→B1→B2→A2 (first-run order)** — owner gate **FAIL**

| workload | c | stream A | stream B | Δ stream | sep | E2E A | E2E B | Δ E2E | sep | E2E A spread |
|---|---:|---:|---:|---:|:-:|---:|---:|---:|:-:|---:|
| prose | 1 | 514.31 | 505.76 | -1.66% | below | 332.94 | 325.03 | -2.37% | below | 0.50% |
| prose | 4 | 265.98 | 267.13 | +0.43% | no | 518.82 | 518.11 | -0.14% | no | 1.51% |
| prose | 8 | 165.25 | 164.86 | -0.24% | below | 574.61 | 572.49 | -0.37% | no | 2.09% |
| code | 1 | 527.54 | 526.12 | -0.27% | no | 347.34 | 344.01 | -0.96% | below | 0.96% |
| code | 4 | 262.27 | 254.44 | -2.99% | below | 518.09 | 509.43 | -1.67% | no | 1.37% |
| code | 8 | 166.43 | 166.35 | -0.05% | no | 578.34 | 576.50 | -0.32% | no | 0.78% |
| conv | 1 | 496.49 | 495.19 | -0.26% | no | 330.62 | 329.55 | -0.32% | no | 0.93% |
| conv | 4 | 264.64 | 264.85 | +0.08% | no | 511.38 | 510.12 | -0.25% | no | 1.56% |
| conv | 8 | 163.09 | 162.21 | -0.54% | below | 567.13 | 567.22 | +0.02% | no | 1.59% |
| structured | 1 | 565.38 | 565.03 | -0.06% | no | 360.02 | 359.57 | -0.12% | no | 0.59% |
| structured | 4 | 262.38 | 260.44 | -0.74% | no | 511.12 | 509.19 | -0.38% | below | 0.12% |
| structured | 8 | 161.83 | 162.56 | +0.45% | above | 570.08 | 569.25 | -0.14% | no | 0.85% |

Separated below: prose|c1|stream -1.66% (A spread 0.33%) → REJECT; prose|c1|e2e -2.37% (A spread 0.50%) → REJECT; prose|c8|stream -0.24% (A spread 0.26%) → flag; code|c1|e2e -0.96% (A spread 0.96%) → flag; code|c4|stream -2.99% (A spread 1.22%) → flag; conv|c8|stream -0.54% (A spread 0.49%) → flag; structured|c4|e2e -0.38% (A spread 0.12%) → flag

**RTX PRO 6000 (RTX PRO 6000 box, 96gb tier) — Plain (--mode plain), third run A1→B1→B2→A2 (first-run order)** — owner gate **FAIL**

| workload | c | stream A | stream B | Δ stream | sep | E2E A | E2E B | Δ E2E | sep | E2E A spread |
|---|---:|---:|---:|---:|:-:|---:|---:|---:|:-:|---:|
| prose | 1 | 349.55 | 349.50 | -0.02% | no | 259.62 | 259.44 | -0.07% | below | 0.04% |
| prose | 4 | 204.16 | 210.41 | +3.06% | above | 454.75 | 458.76 | +0.88% | no | 3.12% |
| prose | 8 | 157.24 | 160.28 | +1.93% | above | 567.84 | 561.81 | -1.06% | below | 1.38% |
| code | 1 | 349.35 | 349.03 | -0.09% | below | 259.75 | 259.76 | +0.00% | no | 0.04% |
| code | 4 | 213.67 | 214.64 | +0.45% | above | 466.99 | 468.32 | +0.29% | above | 0.09% |
| code | 8 | 162.56 | 162.45 | -0.06% | no | 572.84 | 574.59 | +0.31% | no | 1.08% |
| conv | 1 | 349.31 | 348.86 | -0.13% | below | 259.12 | 258.61 | -0.19% | no | 0.10% |
| conv | 4 | 207.17 | 210.87 | +1.79% | no | 460.73 | 462.02 | +0.28% | no | 0.78% |
| conv | 8 | 159.10 | 159.52 | +0.26% | no | 568.94 | 561.79 | -1.26% | below | 0.34% |
| structured | 1 | 349.13 | 349.15 | +0.01% | no | 259.48 | 259.38 | -0.04% | no | 0.16% |
| structured | 4 | 208.75 | 209.02 | +0.13% | no | 462.64 | 462.87 | +0.05% | no | 0.47% |
| structured | 8 | 158.15 | 157.69 | -0.29% | no | 566.07 | 566.78 | +0.13% | no | 0.64% |

Separated below: prose|c1|e2e -0.07% (A spread 0.04%) → flag; prose|c8|e2e -1.06% (A spread 1.38%) → flag; code|c1|stream -0.09% (A spread 0.03%) → flag; conv|c1|stream -0.13% (A spread 0.01%) → flag; conv|c8|e2e -1.26% (A spread 0.34%) → REJECT

**RTX PRO 6000 (RTX PRO 6000 box, 96gb tier) — DF2 pooled over all three runs (6 A legs vs 6 B legs)** — no REJECT cell

| workload | c | stream A | stream B | Δ stream | sep | E2E A | E2E B | Δ E2E | sep | E2E A spread |
|---|---:|---:|---:|---:|:-:|---:|---:|---:|:-:|---:|
| prose | 1 | 511.19 | 510.61 | -0.11% | no | 333.78 | 327.18 | -1.98% | no | 3.34% |
| prose | 4 | 265.97 | 266.78 | +0.30% | no | 517.03 | 514.80 | -0.43% | no | 2.79% |
| prose | 8 | 165.01 | 164.69 | -0.20% | no | 572.66 | 572.44 | -0.04% | no | 2.24% |
| code | 1 | 526.50 | 526.67 | +0.03% | no | 345.73 | 345.30 | -0.13% | no | 2.08% |
| code | 4 | 263.56 | 257.39 | -2.34% | no | 517.20 | 513.69 | -0.68% | no | 1.37% |
| code | 8 | 166.40 | 166.45 | +0.03% | no | 575.79 | 574.35 | -0.25% | no | 2.42% |
| conv | 1 | 495.45 | 495.59 | +0.03% | no | 330.11 | 329.62 | -0.15% | no | 1.29% |
| conv | 4 | 262.37 | 264.05 | +0.64% | no | 511.51 | 509.19 | -0.45% | no | 1.56% |
| conv | 8 | 162.56 | 162.36 | -0.12% | no | 566.68 | 564.27 | -0.43% | no | 1.71% |
| structured | 1 | 564.95 | 565.23 | +0.05% | no | 354.83 | 359.71 | +1.38% | no | 4.89% |
| structured | 4 | 261.04 | 260.42 | -0.24% | no | 509.97 | 508.61 | -0.27% | no | 0.58% |
| structured | 8 | 162.00 | 162.46 | +0.28% | no | 570.29 | 569.09 | -0.21% | no | 0.85% |

Separated below: none

**RTX PRO 6000 (RTX PRO 6000 box, 96gb tier) — Plain pooled over all three runs (6 A legs vs 6 B legs)** — no REJECT cell

| workload | c | stream A | stream B | Δ stream | sep | E2E A | E2E B | Δ E2E | sep | E2E A spread |
|---|---:|---:|---:|---:|:-:|---:|---:|---:|:-:|---:|
| prose | 1 | 349.53 | 349.41 | -0.03% | no | 258.65 | 259.49 | +0.33% | no | 2.68% |
| prose | 4 | 208.39 | 210.62 | +1.07% | no | 460.01 | 460.67 | +0.14% | no | 3.89% |
| prose | 8 | 158.74 | 159.39 | +0.41% | no | 566.30 | 565.71 | -0.11% | no | 2.29% |
| code | 1 | 349.49 | 349.21 | -0.08% | no | 259.93 | 259.63 | -0.11% | no | 0.37% |
| code | 4 | 212.26 | 214.23 | +0.93% | no | 465.34 | 466.60 | +0.27% | no | 2.30% |
| code | 8 | 162.47 | 161.84 | -0.38% | no | 575.25 | 572.96 | -0.40% | no | 1.38% |
| conv | 1 | 349.19 | 348.86 | -0.10% | no | 258.96 | 258.80 | -0.06% | no | 0.24% |
| conv | 4 | 209.17 | 210.97 | +0.86% | no | 461.47 | 462.36 | +0.19% | no | 0.97% |
| conv | 8 | 159.59 | 159.33 | -0.16% | no | 564.47 | 566.15 | +0.30% | no | 1.78% |
| structured | 1 | 349.22 | 349.06 | -0.05% | no | 259.27 | 259.12 | -0.06% | no | 0.27% |
| structured | 4 | 207.31 | 207.68 | +0.18% | no | 460.94 | 462.31 | +0.30% | no | 1.22% |
| structured | 8 | 157.68 | 158.00 | +0.21% | no | 566.85 | 563.01 | -0.68% | no | 0.85% |

Separated below: none

Pooled method: per leg and cell the mean of that cell's reps (rows that are valid, or with prompt token drift under 1.5%); per side the mean of the 6 leg values; Δ = 100 × (B/A − 1); sep = every B leg above / below every A leg; E2E A spread = (max − min) / mean of the A legs.
