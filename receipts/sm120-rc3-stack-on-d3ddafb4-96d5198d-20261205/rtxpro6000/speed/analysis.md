## df2 owner_gate=FAIL separated_below=[{'cell': 'prose|c4|e2e', 'delta_pct': -1.59, 'A_spread_pct': 1.04, 'verdict': 'REJECT'}, {'cell': 'code|c1|e2e', 'delta_pct': -0.22, 'A_spread_pct': 0.25, 'verdict': 'flag'}, {'cell': 'conv|c4|e2e', 'delta_pct': -0.9, 'A_spread_pct': 0.4, 'verdict': 'flag'}, {'cell': 'conv|c8|e2e', 'delta_pct': -1.02, 'A_spread_pct': 0.36, 'verdict': 'REJECT'}, {'cell': 'structured|c8|e2e', 'delta_pct': -0.28, 'A_spread_pct': 0.02, 'verdict': 'flag'}]
| workload | c | stream A | stream B | Δ | sep | E2E A | E2E B | Δ | sep |
| prose | 1 | 513.35 | 512.67 | -0.13% | no | 336.06 | 331.97 | -1.22% | no |
| prose | 4 | 266.63 | 266.45 | -0.07% | no | 520.04 | 511.75 | -1.59% | below |
| prose | 8 | 164.34 | 164.19 | -0.09% | no | 571.18 | 568.5 | -0.47% | no |
| code | 1 | 526.92 | 526.54 | -0.07% | no | 346.09 | 345.33 | -0.22% | below |
| code | 4 | 262.82 | 261.68 | -0.44% | no | 516.62 | 515.47 | -0.22% | no |
| code | 8 | 166.74 | 166.6 | -0.08% | no | 573.42 | 573.0 | -0.07% | no |
| conv | 1 | 496.93 | 494.11 | -0.57% | no | 330.44 | 328.92 | -0.46% | no |
| conv | 4 | 258.12 | 264.55 | +2.49% | above | 512.19 | 507.56 | -0.90% | below |
| conv | 8 | 162.04 | 162.06 | +0.01% | no | 568.38 | 562.58 | -1.02% | below |
| structured | 1 | 564.44 | 565.22 | +0.14% | no | 350.8 | 359.7 | +2.54% | above |
| structured | 4 | 260.56 | 263.34 | +1.07% | above | 509.71 | 509.47 | -0.05% | no |
| structured | 8 | 162.03 | 162.5 | +0.28% | above | 571.02 | 569.39 | -0.28% | below |
## plain owner_gate=FAIL separated_below=[{'cell': 'prose|c4|stream', 'delta_pct': -0.28, 'A_spread_pct': 0.27, 'verdict': 'flag'}, {'cell': 'prose|c4|e2e', 'delta_pct': -1.22, 'A_spread_pct': 0.08, 'verdict': 'REJECT'}, {'cell': 'code|c1|stream', 'delta_pct': -0.17, 'A_spread_pct': 0.1, 'verdict': 'flag'}, {'cell': 'code|c1|e2e', 'delta_pct': -0.24, 'A_spread_pct': 0.23, 'verdict': 'flag'}, {'cell': 'code|c8|stream', 'delta_pct': -0.68, 'A_spread_pct': 0.16, 'verdict': 'flag'}, {'cell': 'code|c8|e2e', 'delta_pct': -0.89, 'A_spread_pct': 0.25, 'verdict': 'flag'}, {'cell': 'conv|c1|e2e', 'delta_pct': -0.11, 'A_spread_pct': 0.11, 'verdict': 'flag'}, {'cell': 'conv|c8|stream', 'delta_pct': -0.71, 'A_spread_pct': 0.18, 'verdict': 'flag'}, {'cell': 'structured|c8|e2e', 'delta_pct': -1.93, 'A_spread_pct': 0.32, 'verdict': 'flag'}]
| workload | c | stream A | stream B | Δ | sep | E2E A | E2E B | Δ | sep |
| prose | 1 | 349.24 | 349.44 | +0.06% | no | 256.38 | 259.58 | +1.25% | no |
| prose | 4 | 211.09 | 210.51 | -0.28% | below | 465.39 | 459.73 | -1.22% | below |
| prose | 8 | 158.87 | 160.16 | +0.82% | no | 564.32 | 567.7 | +0.60% | no |
| code | 1 | 349.88 | 349.27 | -0.17% | below | 260.3 | 259.66 | -0.24% | below |
| code | 4 | 209.3 | 214.29 | +2.38% | no | 463.57 | 466.37 | +0.60% | no |
| code | 8 | 162.3 | 161.19 | -0.68% | below | 576.98 | 571.85 | -0.89% | below |
| conv | 1 | 349.3 | 348.69 | -0.18% | no | 259.08 | 258.78 | -0.11% | below |
| conv | 4 | 209.78 | 210.81 | +0.49% | no | 461.66 | 462.08 | +0.09% | no |
| conv | 8 | 160.12 | 158.98 | -0.71% | below | 564.4 | 568.01 | +0.64% | above |
| structured | 1 | 349.39 | 349.01 | -0.11% | no | 259.25 | 259.16 | -0.03% | no |
| structured | 4 | 206.39 | 207.13 | +0.36% | no | 460.53 | 461.99 | +0.32% | no |
| structured | 8 | 157.44 | 158.29 | +0.54% | no | 567.32 | 556.36 | -1.93% | below |
## df2r owner_gate=PASS separated_below=[{'cell': 'prose|c8|stream', 'delta_pct': -0.26, 'A_spread_pct': 0.01, 'verdict': 'flag'}, {'cell': 'code|c8|e2e', 'delta_pct': -0.36, 'A_spread_pct': 0.35, 'verdict': 'flag'}, {'cell': 'structured|c4|stream', 'delta_pct': -1.04, 'A_spread_pct': 0.04, 'verdict': 'flag'}]
| workload | c | stream A | stream B | Δ | sep | E2E A | E2E B | Δ | sep |
| prose | 1 | 505.91 | 513.4 | +1.48% | no | 332.35 | 324.53 | -2.35% | no |
| prose | 4 | 265.3 | 266.75 | +0.55% | above | 512.24 | 514.56 | +0.45% | no |
| prose | 8 | 165.44 | 165.01 | -0.26% | below | 572.2 | 576.35 | +0.72% | above |
| code | 1 | 525.05 | 527.36 | +0.44% | above | 343.77 | 346.56 | +0.81% | above |
| code | 4 | 265.57 | 256.06 | -3.58% | no | 516.9 | 516.18 | -0.14% | no |
| code | 8 | 166.03 | 166.41 | +0.23% | no | 575.6 | 573.55 | -0.36% | below |
| conv | 1 | 492.93 | 497.47 | +0.92% | no | 329.26 | 330.38 | +0.34% | no |
| conv | 4 | 264.34 | 262.75 | -0.60% | no | 510.96 | 509.88 | -0.21% | no |
| conv | 8 | 162.56 | 162.82 | +0.16% | no | 564.52 | 563.01 | -0.27% | no |
| structured | 1 | 565.03 | 565.43 | +0.07% | no | 353.68 | 359.87 | +1.75% | no |
| structured | 4 | 260.19 | 257.49 | -1.04% | below | 509.06 | 507.15 | -0.38% | no |
| structured | 8 | 162.15 | 162.34 | +0.12% | no | 569.76 | 568.62 | -0.20% | no |
## plainr owner_gate=PASS separated_below=[{'cell': 'prose|c1|stream', 'delta_pct': -0.14, 'A_spread_pct': 0.04, 'verdict': 'flag'}, {'cell': 'prose|c1|e2e', 'delta_pct': -0.19, 'A_spread_pct': 0.02, 'verdict': 'flag'}, {'cell': 'code|c1|e2e', 'delta_pct': -0.1, 'A_spread_pct': 0.07, 'verdict': 'flag'}, {'cell': 'code|c8|e2e', 'delta_pct': -0.6, 'A_spread_pct': 0.04, 'verdict': 'flag'}, {'cell': 'structured|c1|stream', 'delta_pct': -0.03, 'A_spread_pct': 0.01, 'verdict': 'flag'}, {'cell': 'structured|c1|e2e', 'delta_pct': -0.11, 'A_spread_pct': 0.06, 'verdict': 'flag'}]
| workload | c | stream A | stream B | Δ | sep | E2E A | E2E B | Δ | sep |
| prose | 1 | 349.79 | 349.3 | -0.14% | below | 259.95 | 259.45 | -0.19% | below |
| prose | 4 | 209.91 | 210.94 | +0.49% | above | 459.9 | 463.52 | +0.79% | above |
| prose | 8 | 160.12 | 157.74 | -1.49% | no | 566.75 | 567.62 | +0.15% | no |
| code | 1 | 349.24 | 349.33 | +0.03% | no | 259.73 | 259.48 | -0.10% | below |
| code | 4 | 213.8 | 213.76 | -0.02% | no | 465.46 | 465.11 | -0.07% | no |
| code | 8 | 162.55 | 161.88 | -0.41% | no | 575.94 | 572.46 | -0.60% | below |
| conv | 1 | 348.96 | 349.02 | +0.02% | no | 258.7 | 259.0 | +0.12% | above |
| conv | 4 | 210.57 | 211.22 | +0.31% | above | 462.03 | 462.98 | +0.20% | no |
| conv | 8 | 159.55 | 159.49 | -0.04% | no | 560.05 | 568.66 | +1.54% | above |
| structured | 1 | 349.12 | 349.0 | -0.03% | below | 259.1 | 258.82 | -0.11% | below |
| structured | 4 | 206.79 | 206.88 | +0.04% | no | 459.65 | 462.08 | +0.53% | above |
| structured | 8 | 157.45 | 158.04 | +0.37% | no | 567.16 | 565.9 | -0.22% | no |
