## df2 owner_gate=FAIL separated_below=[{'cell': 'prose|c1|stream', 'delta_pct': -1.66, 'A_spread_pct': 0.33, 'verdict': 'REJECT'}, {'cell': 'prose|c1|e2e', 'delta_pct': -2.37, 'A_spread_pct': 0.5, 'verdict': 'REJECT'}, {'cell': 'prose|c8|stream', 'delta_pct': -0.24, 'A_spread_pct': 0.26, 'verdict': 'flag'}, {'cell': 'code|c1|e2e', 'delta_pct': -0.96, 'A_spread_pct': 0.96, 'verdict': 'flag'}, {'cell': 'code|c4|stream', 'delta_pct': -2.99, 'A_spread_pct': 1.22, 'verdict': 'flag'}, {'cell': 'conv|c8|stream', 'delta_pct': -0.54, 'A_spread_pct': 0.49, 'verdict': 'flag'}, {'cell': 'structured|c4|e2e', 'delta_pct': -0.38, 'A_spread_pct': 0.12, 'verdict': 'flag'}]
| workload | c | stream A | stream B | Δ | sep | E2E A | E2E B | Δ | sep |
| prose | 1 | 514.31 | 505.76 | -1.66% | below | 332.94 | 325.03 | -2.37% | below |
| prose | 4 | 265.98 | 267.13 | +0.43% | no | 518.82 | 518.11 | -0.14% | no |
| prose | 8 | 165.25 | 164.86 | -0.24% | below | 574.61 | 572.49 | -0.37% | no |
| code | 1 | 527.54 | 526.12 | -0.27% | no | 347.34 | 344.01 | -0.96% | below |
| code | 4 | 262.27 | 254.44 | -2.99% | below | 518.09 | 509.43 | -1.67% | no |
| code | 8 | 166.43 | 166.35 | -0.05% | no | 578.34 | 576.5 | -0.32% | no |
| conv | 1 | 496.49 | 495.19 | -0.26% | no | 330.62 | 329.55 | -0.32% | no |
| conv | 4 | 264.64 | 264.85 | +0.08% | no | 511.38 | 510.12 | -0.25% | no |
| conv | 8 | 163.09 | 162.21 | -0.54% | below | 567.13 | 567.22 | +0.02% | no |
| structured | 1 | 565.38 | 565.03 | -0.06% | no | 360.02 | 359.57 | -0.12% | no |
| structured | 4 | 262.38 | 260.44 | -0.74% | no | 511.12 | 509.19 | -0.38% | below |
| structured | 8 | 161.83 | 162.56 | +0.45% | above | 570.08 | 569.25 | -0.14% | no |
## plain owner_gate=FAIL separated_below=[{'cell': 'prose|c1|e2e', 'delta_pct': -0.07, 'A_spread_pct': 0.04, 'verdict': 'flag'}, {'cell': 'prose|c8|e2e', 'delta_pct': -1.06, 'A_spread_pct': 1.38, 'verdict': 'flag'}, {'cell': 'code|c1|stream', 'delta_pct': -0.09, 'A_spread_pct': 0.03, 'verdict': 'flag'}, {'cell': 'conv|c1|stream', 'delta_pct': -0.13, 'A_spread_pct': 0.01, 'verdict': 'flag'}, {'cell': 'conv|c8|e2e', 'delta_pct': -1.26, 'A_spread_pct': 0.34, 'verdict': 'REJECT'}]
| workload | c | stream A | stream B | Δ | sep | E2E A | E2E B | Δ | sep |
| prose | 1 | 349.55 | 349.5 | -0.02% | no | 259.62 | 259.44 | -0.07% | below |
| prose | 4 | 204.16 | 210.41 | +3.06% | above | 454.75 | 458.76 | +0.88% | no |
| prose | 8 | 157.24 | 160.28 | +1.93% | above | 567.84 | 561.81 | -1.06% | below |
| code | 1 | 349.35 | 349.03 | -0.09% | below | 259.75 | 259.76 | +0.00% | no |
| code | 4 | 213.67 | 214.64 | +0.45% | above | 466.99 | 468.32 | +0.29% | above |
| code | 8 | 162.56 | 162.45 | -0.06% | no | 572.84 | 574.59 | +0.31% | no |
| conv | 1 | 349.31 | 348.86 | -0.13% | below | 259.12 | 258.61 | -0.19% | no |
| conv | 4 | 207.17 | 210.87 | +1.79% | no | 460.73 | 462.02 | +0.28% | no |
| conv | 8 | 159.1 | 159.52 | +0.26% | no | 568.94 | 561.79 | -1.26% | below |
| structured | 1 | 349.13 | 349.15 | +0.01% | no | 259.48 | 259.38 | -0.04% | no |
| structured | 4 | 208.75 | 209.02 | +0.13% | no | 462.64 | 462.87 | +0.05% | no |
| structured | 8 | 158.15 | 157.69 | -0.29% | no | 566.07 | 566.78 | +0.13% | no |
