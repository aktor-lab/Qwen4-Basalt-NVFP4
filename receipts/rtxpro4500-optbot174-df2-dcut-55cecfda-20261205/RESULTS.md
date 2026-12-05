# Internal run (Queue Card #174) — D-cut Uniform Adaptive Verify Width for DFlash2 (`55cecfda`) on RTX PRO 4500 Blackwell (32 GB, `sm_120a`)

**Equal Collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) & Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)

**Verdict:** **PASS / KEEP — `>=+5%` BREAKTHROUGH** (Tier-1/2 exact-lane screen PASSED; kept queued for flagship RTX PRO 6000 / RTX 5090 Tier-3 qualification).

## Summary

- **Candidate:** `private lab engine` branch `opt/qwen4-rc1-dcut-adaptive-verify` @ `55cecfda43f8a0f0d974c9a42e3cac5db20a7827` (parent: RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`).
- **CAS Binary (`sm_120a`):** `2d8560c6657c8e750cb2899cfc27fa08767a7bdba001b26588bd912cc8fceefc` (187,829,416 B; Ubuntu 24.04 / GCC 13.3.0 / CUDA 13.0.2, matching RC1 `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a`).
- **Hardware:** NVIDIA RTX PRO 4500 Blackwell (32 GB, `sm_120a`), 100% resident Qwen4-35B-A3B NVFP4 (`--expert-cache 10240 --resident-experts`), DFlash2 (`--spec 8 --dflash2`), `--kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --suffix-draft 0 --max-running 32 --max-context 8704`, `--exp a3b_down_stream_min=65,df2_max_t=40,df2_dcut=1` vs `df2_dcut=0` and RC1 `4e74c440`. Prefill skipped per owner policy.

## 1. Independent Diff Audit Gate & Tier-0 Static Verification

- **Diff scope (`4e74c440..55cecfda`):** 5 host-only C++ files (+212 / -4 lines: `src/program/serve/batch_plan.hpp`, `src/program/serve/batch_round.cpp`, `src/program/serve/session_engine.cpp`, `src/program/serve/state.hpp`, `tests/program/batch_plan_test.cpp`). **0 `.cu` / `.cuh` files touched.**
- **Distribution-lossless design:** `select_uniform_verify_width()` selects uniform $K^* = \arg\max_K U(\text{bs}, K) / T_{\text{step}}(\text{bs}, \text{bs}\cdot K)$ strictly from calibrated pre-verify draft survival probabilities (`bpolicy->chance_rate`), never from sampled draft tokens or target logits. Default off (`df2_dcut=0` takes the exact original `4e74c440` path).
- **Tier-0 CUDA resource differential (`cuobjdump --dump-resource-usage` vs RC1 `72cc3331`):** 104 `sm_120a` cubins, **4,001 / 4,001 kernels identical** — 0 added/removed kernels, 0 SMEM deltas (max static SMEM `49,152 B <= 101,376 B`), 0 new/increased spills, 0 register deltas (`tier0.json`).
- **CPU unit tests:** `program_header_tests` (including all 12 new `dcut` tests in `tests/program/batch_plan_test.cpp`) **PASSED** (`all passed`, `[program_header] 4 passed`).

## 2. Exact Greedy Parity Gate (`fast_gate.py --tier 1 --quality-mode exact --parity-first`)

All comparisons are exact integer token-ID parity against RC1 `4e74c440` `--spec 0` across `c=1` (5 prompts × 128 tok = 640 tok), `c=4` (4 prompts × 128 tok = 512 tok), and `c=8` (8 prompts × 128 tok = 1,024 tok) — **2,176 tokens per mode** (`fast_gate.py` `spec_0`: **2,176 / 2,176**, `spec_8` [`df2_dcut=0` + `df2_dcut=1`]: **4,352 / 4,352**, status: **PASS**).

| Concurrency | `55cecfda spec_0` vs `4e74c440 spec_0` | `55cecfda df2_dcut=0` vs `4e74c440 spec_0` | `55cecfda df2_dcut=1` vs `4e74c440 spec_0` | `df2_dcut=1` vs `df2_dcut=0` | Drafts (`dcut=0` → `dcut=1`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `c=1` | 640 / 640 (100%) | 640 / 640 (100%) | 640 / 640 (100%) | 640 / 640 (100%) | `452/1386` (32.6%) → `452/1386` (32.6%) |
| `c=4` (R0 fresh slots) | 512 / 512 (100%) | 512 / 512 (100%) | 512 / 512 (100%) | 512 / 512 (100%) | `644/970` (66.4%) → `476/634` (75.1%) |
| `c=8` (R0 fresh slots) | 1,024 / 1,024 (100%) | 1,024 / 1,024 (100%) | 1,024 / 1,024 (100%) | 1,024 / 1,024 (100%) | `1297/1937` (67.0%) → `648/774` (83.7%) |

> **Diagnostic note on Round-1 slot reuse in base `4e74c440`:** When a second consecutive `BGEN` round reuses slot 0 in the same process without reset, base `4e74c440` itself flips token 0 of `r1_0_conv` from `4350` (the Round-0 and `c=1` token) to `2` depending on Round-0 slot completion order (affecting `ref-4e74-spec0` and `cand-55ce-dcut0-c8`), whereas `df2_dcut=1` matched Round 0 (`4350`) in both `c=4` and `c=8`. All Round-0 fresh slots and all Round-1 slots `1..7` were 100.00% bit-exact across all arms (`parity_summary.json`).

## 3. Pure Simultaneous Decode A1 → B → A2 (+ RC1 Cross-Check)

8K int8 (`prompt_len=8192`, `max_context=8704`, `max_running=32`, `N_TOK=200`, `reps=2`, distinct zero-overlap slices, simultaneous `BGEN more=1` decode with zero prefill stagger; `--exp a3b_down_stream_min=65,df2_max_t=40`).

| Concurrency | `A1` (`55ce dcut=0`) | `B` (`55ce dcut=1`) | `A2` (`55ce dcut=0`) | `RC1` (`4e74c440`) | `B` vs mean `A` | `B` vs best `A` | `B` vs `RC1` | `ms/win` (`A1` → `B`) | Drafts (`A1` → `B`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **c=1** | 305.69 | 300.24 | 301.47 | 301.38 | -1.10% | -1.78% | -0.38% | 9.27 → 9.45 ms | `256/646` → `256/646` (inactive) |
| **c=4** | 394.90 | **457.10** | 391.78 | 391.34 | **+16.21%** | **+15.75%** | **+16.80%** | 21.53 → **14.21 ms** (-34.0%) | `934/2251` (41.5%) → `645/1005` (64.2%) |
| **c=8** | 508.92 | **574.59** | 499.30 | 496.87 | **+13.98%** | **+12.90%** | **+15.64%** | 32.93 → **15.98 ms** (-51.5%) | `1914/4027` (47.5%) → `445/534` (83.3%) |
| **c=16** | 662.90 | **687.97** | 654.22 | 653.50 | **+4.46%** | **+3.78%** | **+5.27%** | 41.45 → **23.25 ms** (-43.9%) | `3181/5322` → `0/0` (uniform K=1) |
| **c=32** | 766.30 | **822.54** | 759.34 | 760.29 | **+7.83%** | **+7.34%** | **+8.19%** | 46.01 → **38.90 ms** (-15.5%) | `2792/4065` → `0/0` (draft suppressed) |

**Board telemetry (pure decode):**
- `A1_dcut0`: peak VRAM 27,456 MiB, median SM 2377 MHz, peak power 203.8 W, max temp 71.8 °C
- `B_dcut1`: peak VRAM **27,400 MiB** (-56 MiB), median SM 2340 MHz, peak power 202.2 W, max temp 74.5 °C
- `A2_dcut0`: peak VRAM 27,456 MiB, median SM 2347 MHz, peak power 203.7 W, max temp 74.9 °C
- `RC1_4e74`: peak VRAM 27,456 MiB, median SM 2366 MHz, peak power 202.6 W, max temp 75.4 °C

## 4. Server-Level HTTP `speed_receipt.py` A1 → B → A2 (+ RC1 Cross-Check)

`speed_receipt.py --profile iterate --contexts 8192 --concurrency 1,4,8,16,32 --workloads code,structured --reps 2 --max-tokens 200 --temperature 0`, served via OpenAI HTTP server (`--max-running 32 --max-context 8704 --kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --suffix-draft 0 --spec 8 --dflash2 --exp a3b_down_stream_min=65,df2_max_t=40,...`).

> Note: For `c>=4` under HTTP streaming, `speed_receipt.py`'s `median_agg_decode_tok_s` uses `max(t_end) - min(t_first_tok)` and is bimodal depending on whether stream 0 begins streaming during serial prefill of streams 1..c-1. `median_agg_tok_s` (aggregate E2E throughput across all concurrent streams) is immune to first-token stagger and wins across **10 / 10 cells** even with 8K serial prefill included in the denominator.

| Workload / Conc | `A1` E2E (`dcut=0`) | `B` E2E (`dcut=1`) | `A2` E2E (`dcut=0`) | `RC1` E2E (`4e74c440`) | `B` vs mean `A` (E2E) | `B` vs `RC1` (E2E) | `c=1` Decode (`A1`/`B`/`A2`/`RC1`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `code c=1` | 118.49 | **120.69** | 117.96 | 118.03 | **+2.09%** | **+2.25%** | 277.52 / **280.59** / 270.46 / 276.30 |
| `code c=4` | 154.61 | **165.94** | 154.34 | 154.00 | **+7.42%** | **+7.75%** | — |
| `code c=8` | 167.87 | **177.91** | 167.83 | 167.19 | **+5.99%** | **+6.41%** | — |
| `code c=16` | 181.62 | **188.90** | 181.54 | 181.48 | **+4.03%** | **+4.09%** | — |
| `code c=32` | 190.46 | **196.39** | 190.63 | 190.30 | **+3.07%** | **+3.20%** | — |
| `structured c=1` | 134.52 | **137.19** | 136.49 | 137.91 | **+1.24%** | -0.52% | 304.15 / **316.16** / 311.65 / 319.04 |
| `structured c=4` | 153.77 | **162.86** | 154.47 | 152.68 | **+5.67%** | **+6.67%** | — |
| `structured c=8` | 167.74 | **173.29** | 168.62 | 163.37 | **+3.04%** | **+6.07%** | — |
| `structured c=16` | 182.21 | **185.09** | 181.74 | 181.61 | **+1.71%** | **+1.92%** | — |
| `structured c=32` | 189.38 | **194.21** | 189.13 | 189.41 | **+2.62%** | **+2.53%** | — |

**Wire telemetry across all 246 HTTP requests per arm (48,841 generated tokens each, exact token-count match):**
- `A1_dcut0`: `17,200 / 33,182` drafts accepted (51.8%), peak VRAM 27,538 MiB
- `B_dcut1`: `3,625 / 5,383` drafts accepted (**67.3%**, -83.8% draft offers), peak VRAM **27,424 MiB** (-114 MiB)
- `A2_dcut0`: `17,192 / 33,102` drafts accepted (51.9%), peak VRAM 27,538 MiB
- `RC1_4e74`: `17,232 / 33,144` drafts accepted (52.0%), peak VRAM 27,542 MiB

## Mechanistic Why

Baseline `batch_confident_shares()` forces at least `kSpecMin=2` drafts (3 verify rows/slot) regardless of batch roofline cost, creating 20–40-row verify batches (and ragged splits at `c=16/32`) deep past the Blackwell 8-row verify-cost knee, and still runs a DFlash2 draft pass at `c=32` under `df2_max_t=40` where at most 8 of 32 slots can even take a single draft row. D-cut (`--exp df2_dcut=1`) maximizes $U(\text{bs}, K) / T_{\text{step}}(\text{bs}, \text{bs}\cdot K)$ over uniform rectangular widths $K^*$, trimming low-yield suffix rows at `c=4` (-34% `ms/win`, +16.21% tok/s) and `c=8` (-51.5% `ms/win`, +13.98% tok/s), avoiding ragged verify at `c=16` (-43.9% `ms/win`, +4.46% / +5.27% vs RC1), and suppressing the wasted draft pass at `c=32` (-15.5% `ms/win`, +7.83% / +8.19% vs RC1) — with 0 `.cu` changes and exact greedy parity.
