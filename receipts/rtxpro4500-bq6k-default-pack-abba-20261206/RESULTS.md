# Pack B-Q6K Default-Pack ABBA Verification on RTX PRO 4500 Blackwell 32 GB (`sm_120`)

**Equal Collaborators:** **Lasse (`Maxrio9` / `@lasse_ai`)** & **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**

Date: 2026-12-06

## Setup

| Field | Value |
|---|---|
| Candidate pack (B) | `Qwen4-35B-A3B-NVFP4.basalt` (Pack B-Q6K), SHA-256 `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48`, `46,176,596,756` B |
| Baseline pack (A) | `jesdga/Qwen4-35B-A3B-Basalt` @ `85d2c8607e`, SHA-256 `40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9`, `46,176,601,478` B |
| Comparison engine | Basalt RC3 `96d5198d` (binary SHA-256 `1f38a7b0c7e7bba4836c97383ffbedcaaecfef36fcc87c89894d7d2bd02cf6ca`, `188,366,640` B). Note: `qwen4-nvfp4` remains pinned at `d3ddafb4`. |
| Expert profile | `configs/profiles/qwen4exp-40x256.prof` (`40,980` B, SHA-256 `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a`) |
| GPU & clocks | RTX PRO 4500 Blackwell 32 GB, driver `620.73.04`, stock clocks (`200 W` default power limit, `3,090 MHz` max SM, no clock locks) |
| Launcher & overrides | `tools/start.sh --tier 32gb-pro4500` (bundled auto-DF2 default; `10,240/10,240` expert slots resident). Speed runs used `--max-running 8 --context 8704 --answer-room 0` (the tier default is `max-running 4 / ctx 33,024`). |
| Speed profile | One-session cold ABBA (`A1 -> B1 -> B2 -> A2`), 8K prompts, 400 tokens, 3 reps, prose / code / conv / structured |

## Verification Summary

| Check | Result |
|---|---|
| Exact greedy parity (`<= 1,024` tok/session, `896` tok; G0 determinism + G2 `spec 8` / `df2nvfp4` / auto-default vs `spec 0` at `c=1/4/8`) | **PASS** — bit-exact (`896/896`, `div=0`) |
| Pooled KL vs BF16 (Pack B-Q6K on this card, `34,884` rows, `fp16` KV, `spec 0`, `max_context 1024`) | Mean KLD **0.0691**, top-1 agreement **93.45%** (pack A was not rescored on this card; card-independent baseline KLD `0.0879` / `92.66%` is in the PRO 6000 receipt) |
| Long-context retrieval (`16,384` + `31,744` tok, 2 docs × 3 needles, `33,024` ctx) | **PASS** — `12/12` needles found |
| Long-context soak (`c=4`, `31,000`-token prompts, `300 s`, `33,024` ctx, `q80p_2048=0`, `--vram-reserve-mib 5600`) | **PASS** — `91` ok / `0` err, `273/273` needles, `0` loops, drift `-0.35%` (note: an earlier run with `32,000`-token prompts hit `10` client-side HTTP 400 window overflows because `32,695 + 400 > 33,024`) |
| One-session ABBA speed (Pack B-Q6K vs `85d2c8607e`, 48 cells total) | **45/48 cells >= baseline** (all 24 DF2 cells within `-0.24%` to `+15.17%`; one slower cell below `-1%` on plain panel: `plain prose c=4`) |

## Per-Workload ABBA Deltas (Pack B-Q6K vs `85d2c8607e`)

Metrics: `stream` = per-request decode tok/s, `E2E` = aggregate end-to-end tok/s (mean of the two cold legs per arm).

| Panel | Workload | `c=1` stream | `c=4` stream | `c=8` stream | `c=1` E2E | `c=4` E2E | `c=8` E2E |
|---|---|---:|---:|---:|---:|---:|---:|
| DF2 | prose | +9.00% | +7.53% | +0.35% | +15.17% | +3.52% | -0.24% |
| DF2 | code | +7.82% | +5.02% | +1.71% | +4.44% | +1.44% | +0.61% |
| DF2 | conv | +2.86% | +2.99% | +4.19% | +1.73% | +0.65% | +1.58% |
| DF2 | structured | +10.76% | +2.79% | +2.61% | +6.49% | +0.47% | +1.06% |
| plain | prose | +1.92% | **-1.37%** | +1.95% | +1.36% | **-0.89%** | +0.85% |
| plain | code | +2.27% | +2.97% | +1.54% | +1.63% | +1.48% | +0.67% |
| plain | conv | +1.59% | +3.56% | +0.87% | +1.13% | +1.75% | +0.29% |
| plain | structured | +1.24% | +0.83% | +2.65% | +0.93% | +0.40% | +1.21% |

### Mean Per-Request Stream tok/s (DF2 Panel)

| Workload | `c=1` A (`85d2c8607e`) | `c=1` B (B-Q6K) | `c=4` A | `c=4` B | `c=8` A | `c=8` B |
|---|---:|---:|---:|---:|---:|---:|
| prose | 341.61 | 372.34 | 137.58 | 147.94 | 89.84 | 90.16 |
| code | 302.32 | 325.96 | 136.44 | 143.29 | 90.11 | 91.65 |
| conv | 282.24 | 290.31 | 138.84 | 142.99 | 87.78 | 91.45 |
| structured | 303.36 | 336.00 | 137.72 | 141.56 | 86.37 | 88.62 |

## Caveats & Notes

- **Slower cell disclosed:** `plain prose c=4` is `-1.37%` stream / `-0.89%` E2E (`A` spread `0.20%` / `0.28%`, `B` spread `1.22%` / `0.75%`). This is on the `--spec 0` plain panel only; on the default DF2 path, `prose c=4` is `+7.53%` stream / `+3.52%` E2E, and `DF2 prose c=8 E2E` (`-0.24%`) is inside the `1.1%` baseline leg spread.
- **Launch override:** speed ABBA runs used `--max-running 8 --context 8704` (while the `32gb-pro4500` tier default is `--max-running 4 --context 33024`).
- **Engine pin note:** this comparison ran on RC3 `96d5198d` (binary `1f38a7b0`); the `qwen4-nvfp4` release pin remains on `d3ddafb4`.
