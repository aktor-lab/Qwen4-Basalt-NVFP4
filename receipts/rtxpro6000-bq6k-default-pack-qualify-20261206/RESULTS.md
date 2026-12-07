# Pack B-Q6K Default-Pack Qualification on RTX PRO 6000 Blackwell 96 GB (`sm_120`)

**Equal Collaborators:** **Lasse (`Maxrio9` / `@lasse_ai`)** & **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**

Date: 2026-12-06

## Setup

| Field | Value |
|---|---|
| Candidate pack (B) | `Qwen4-35B-A3B-NVFP4.basalt` (Pack B-Q6K), SHA-256 `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48`, `46,176,596,756` B |
| Baseline pack (A) | `jesdga/Qwen4-35B-A3B-Basalt` @ `85d2c8607e`, SHA-256 `40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9`, `46,176,601,478` B |
| Source checkpoint (B) | `Enntity/Qwen4-35B-A3B-NVFP4` @ `1b897f6298f069b4c738eed6fb00499cdb82ea90` (Apache-2.0) + official `Qwen/Qwen4-35B-A3B` BF16 dense spine at `Q6_K` + bundled `RadixArk/Qwen4-35B-A3B-Dflash2` |
| Comparison engine | Basalt RC3 `96d5198dce32ed8c315bca29c5dfb467d818a5bc` (binary SHA-256 `ba7e897946282e99ce8fa844d730fda6a06b48ab8a2dfdcd7c545ed4a36d83c9`). Note: the `qwen4-nvfp4-pro6000` tier pin remains at `d3ddafb4`. |
| Expert profile | `configs/profiles/qwen4exp-40x256.prof` (`40,980` B, SHA-256 `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a`) |
| GPU & clocks | RTX PRO 6000 Blackwell Workstation 96 GB, driver `580.196.07`, stock clocks (`600 W` / `3,090 MHz` max, no clock or power limit overrides) |
| Launcher | `tools/start.sh --tier 96gb` (identical launch flags for both A and B; bundled auto-DF2 default active) |
| Speed profile | `speed_receipt.py --profile qualify` (cold ABBA `A1 -> B1 -> B2 -> A2`, 8K prompts, 400 tokens, 3 reps, `--answer-room 0`) |

## Qualification Summary

| Check | Result |
|---|---|
| Exact greedy parity (G0 determinism; G2 `spec 8`, `df2rel`, `df2nvfp4`, auto-default vs `spec 0`, `<= 1,024` tok/session) | **PASS** — `896/896`, `div=0` on every mode |
| Coding suite (12 tasks, Pack B-Q6K) | **PASS** — `12/12` |
| Pooled KL divergence vs BF16 (`34,884` rows, 96 conversations, RC2 `9bb44325`, `fp16` KV, `spec 0`, `max_context 1024`) | Pack B-Q6K **0.0686** (top-1 **93.51%**) vs `85d2c8607e` **0.0879** (top-1 **92.66%**) — pooled KL only (no per-workload KL breakdown) |
| Long-context retrieval (`16K` / `64K` / `130K`, auto-DF2) | **PASS** — `18/18` needles |
| Long-context soak (`c=8`, `32K`, `600 s`) | **PASS** — `363` ok / `0` err, `1,089/1,089` needles, `0` loops, drift `+0.51%` |
| Plain decode (`--spec 0`) per-workload ABBA | **PASS** — all 12 cells within `±1.6%` (pack-neutral) |
| Reproducibility (from-source E2E conversion) | All 21 LFS files of `Enntity/Qwen4-35B-A3B-NVFP4` verified against upstream SHA-256; conversion reproduces `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48` (`46,176,596,756` B) byte-exact |

## Per-Workload Speed ABBA (Pack B-Q6K vs `85d2c8607e`)

Metrics: `stream` = per-request decode tok/s, `E2E` = aggregate end-to-end tok/s (mean of the two cold ABBA legs per arm).

### Bundled DFlash2 (`dflash2-nvfp4`, auto-default)

| Workload | `c` | Stream A (`85d2c8607e`) | Stream B (B-Q6K) | Stream Δ | E2E A | E2E B | E2E Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| prose | 1 | 542.88 | 610.53 | **+12.46%** | 350.19 | 353.35 | +0.90% |
| prose | 4 | 265.07 | 270.63 | **+2.10%** | 512.45 | 507.44 | -0.98% |
| prose | 8 | 164.24 | 162.47 | -1.08% | 575.46 | 562.82 | **-2.20%** |
| code | 1 | 520.20 | 551.09 | **+5.94%** | 342.25 | 354.41 | **+3.55%** |
| code | 4 | 266.18 | 264.16 | -0.76% | 518.47 | 515.44 | -0.59% |
| code | 8 | 166.50 | 165.38 | -0.68% | 578.73 | 573.53 | -0.90% |
| conv | 1 | 499.88 | 490.37 | -1.90% | 318.14 | 327.84 | **+3.05%** |
| conv | 4 | 270.13 | 264.71 | -2.01% | 517.05 | 512.92 | -0.80% |
| conv | 8 | 163.62 | 163.44 | -0.11% | 570.57 | 570.07 | -0.09% |
| structured | 1 | 532.89 | 495.29 | **-7.06%** | 345.91 | 330.75 | **-4.38%** |
| structured | 4 | 260.22 | 257.57 | -1.01% | 510.26 | 507.02 | -0.64% |
| structured | 8 | 162.22 | 160.75 | -0.91% | 570.28 | 565.45 | -0.85% |

### Plain (`--spec 0`)

| Workload | `c` | Stream A (`85d2c8607e`) | Stream B (B-Q6K) | Stream Δ | E2E A | E2E B | E2E Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| prose | 1 | 349.66 | 349.39 | -0.08% | 259.55 | 259.43 | -0.05% |
| prose | 4 | 209.07 | 207.89 | -0.56% | 459.07 | 451.68 | -1.61% |
| prose | 8 | 159.13 | 158.30 | -0.53% | 568.88 | 565.76 | -0.55% |
| code | 1 | 349.33 | 349.03 | -0.09% | 259.74 | 259.70 | -0.02% |
| code | 4 | 214.49 | 215.16 | +0.31% | 462.34 | 468.58 | +1.35% |
| code | 8 | 161.59 | 162.54 | +0.58% | 574.08 | 576.05 | +0.34% |
| conv | 1 | 348.98 | 349.10 | +0.04% | 258.90 | 258.81 | -0.04% |
| conv | 4 | 210.25 | 210.25 | +0.00% | 460.74 | 461.90 | +0.25% |
| conv | 8 | 159.97 | 160.31 | +0.21% | 569.61 | 569.24 | -0.06% |
| structured | 1 | 349.25 | 348.96 | -0.08% | 259.11 | 259.41 | +0.12% |
| structured | 4 | 208.95 | 210.25 | +0.62% | 461.71 | 461.62 | -0.02% |
| structured | 8 | 156.43 | 158.50 | +1.32% | 562.78 | 566.44 | +0.65% |

## Caveats & Notes

- **Slower DF2 cells disclosed:** under bundled DFlash2, Pack B-Q6K is slower than `85d2c8607e` on `structured c=1` (`-7.06%` stream / `-4.38%` E2E), `structured c=4` (`-1.01%` stream / `-0.64%` E2E), `code c=8` (`-0.68%` stream / `-0.90%` E2E), `prose c=8` (`-1.08%` stream / `-2.20%` E2E), and `conv c=1` / `c=4` (`-1.90%` / `-2.01%` stream). At `c=1`, DF2 deltas track drafter acceptance (`prose 0.596 -> 0.653`, `code 0.595 -> 0.609`, `structured 0.625 -> 0.583`).
- **Plain decode is pack-neutral:** all 12 plain cells are within `±1.6%`; B-Q6K's dense `Q6_K` spine does not slow plain decode.
- **Engine pin note:** this pack-vs-pack comparison ran on RC3 `96d5198d`, while the `qwen4-nvfp4-pro6000` release pin remains on `d3ddafb4`.
- **KL scope:** KL divergence (`0.0686` vs `0.0879`) is a pooled measurement over `34,884` rows only; no per-workload KL breakdown was computed.
