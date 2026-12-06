# NVIDIA GB10 DGX Spark (`sm_121a`, 121 GiB): Q8_0 `fc`/`conv` Planes for NVFP4 DFlash2 Drafter (`--exp df2_nvfp4_q8_fc=1` vs `=0`, `003700a9`) — internal run

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal Collaborators & Co-Authors:** Lasse (`Maxrio9` / `@lasse_ai`) & Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)
**Date:** 2026-12-05
**Hardware:** NVIDIA GB10 DGX Spark (`121 GiB` unified LPDDR5x, `sm_121a`, 48 SMs, CUDA `13.0.88`)
**Model & Drafter:** `Qwen4-35B-A3B-NVFP4.basalt` + `RadixArk--Qwen4-35B-A3B-Dflash2`
**Candidate:** `private lab engine` branch `opt/qwen4-rc1-df2-nvfp4-q8fc-swiglu` @ `003700a9808bc6c4ab68de58b9018a15d87d3fd3` (parent `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`)
**Binary SHA-256 (`sm_121a`):** `d4622716ea7c8e3082cd0168d1b77e1a5088c4ec6bec757e6f4b1918596c0fef` (identical binary for all A and B arms)

---

## Summary & Verdict: `CONDITIONAL` (Keep Default-Off `--exp df2_nvfp4_q8_fc=0` on GB10 `sm_121a`)

- **Correctness & Tier-0: 100% PASS.**
  - **Independent Diff Audit Gate (`4e74c440..003700a9`):** Host-only C++ change (`5` files, `+163 / -22`, **`0` `.cu`/`.cuh` files modified**). Default `df2_nvfp4_q8_fc=0` preserves `wgemm::Format::Bf16` across all 7 `fc`/`conv_a`/`conv_f` sites; `df2_nvfp4_q8_fc=1` quantizes only drafter `fc` (`[2048, 10240]`) and 10× `conv_a`/`conv_f` (`[512, 2048]`) planes via `wgemm::q8_planes` at load with CUDA-graph-safe upfront workspace sizing and zero target model edits.
  - **Tier-0 `sm_121a` Static Gate (`tier0_diff.json`):** `cuobjdump --dump-resource-usage` vs `4e74c440` confirms **`4,001 / 4,001` identical `sm_121a` CUDA kernels** (`0` added/removed/changed, `0` new/increased spills/stack, `0 B` SMEM delta, max static SMEM **`49,152 B <= 101,376 B`** 99 KiB ceiling).
  - **Unit Test (`ctest.log`):** `qwen4exp_df2_nvfp4_q8_test` **1/1 PASS** (`0.00 s`).
  - **Exact Greedy Target Parity (`parity/gate_pass.json`):** `fast_gate.py --quality-mode exact --parity-first` **PASS** — **`6,912 / 6,912` tokens (`54 / 54` streams)** bit-exact (`spec_0` **`3,456 / 3,456`** + `spec_8` **`3,456 / 3,456`**, `0` diffs across `c=1,4,8` alone/together, `df2_nvfp4_q8_fc=1` vs `=0`). Plus `greedy_identity.py` (`300` tok × 3 prompts): **`900 / 900`** (`spec 8 q8_fc=1` vs `q8_fc=0`, `GREEDY IDENTICAL`) and **`900 / 900`** (`spec 8 q8_fc=1` vs `spec 0 q8_fc=0` target oracle, `GREEDY IDENTICAL`).
- **Drafter VRAM Delta (Exact Theoretical Match):**
  - DFlash2 drafter weights: **`430.48 MiB` (`BF16`) → `402.36 MiB` (`Q8`)** (**`-28.12 MiB`**, `-6.53%`, matching `-28.125 MiB` theoretical).
  - Total DFlash2 drafter + head + scratch footprint: **`719.18 MiB` → `691.06 MiB`** (**`-28.12 MiB`**, `-3.91%`).
  - Unified memory (`121 GiB` GB10): `cudaMemGetInfo` free `93,549 → 93,525 MiB` (noise, `-28 MiB` is `0.03%` of available RAM), `0` `memguard.sh` (`2.5/4s/1.0`) kills across all runs.
- **Cold 8K Calibrated `c=1,4,8` ABBA (`A1 -> B1 -> B2 -> A2`, identical `003700a9` binary, `24/24` cells valid, prefill skipped):**
  - **Step rate (`steps/s`) cleanly improves at every concurrency** (`c=1` **`+0.84%`** separated up, `code_c1` **`+2.05%`** / `-0.505 ms/win` separated up; `c=4` **`+1.20%`** separated up; `c=8` **`+1.14%`** / `-0.495 ms/win` separated up) — confirming the expected `28.125 MiB` LPDDR5x bandwidth reduction.
  - **However, whenever drafting is active (`c=1` and `c=4`), Q8_0 quantization of `fc`/`conv` slightly reduces acceptance & mean draft length (`dl`), outweighing the step-rate win:**
    - **`c=1` pooled:** per-stream decode `124.27 → 123.36 tok/s` (**`-0.73%`**, non-separated; `code_c1` **`109.53 → 107.63 tok/s`, `-1.74%` separated down** from deterministic `acc 40.5% → 38.5%` / `dl 2.75 → 2.65`, `-3.64%`, `0.00%` A/B spread), E2E agg `54.40 → 53.98 tok/s` (**`-0.78%`**, non-separated).
    - **`c=4` pooled:** per-stream decode `52.08 → 51.58 tok/s` (**`-0.97%`**, non-separated), **E2E agg `67.77 → 67.44 tok/s` (`-0.50%`, separated down**; `code_c4` `-1.03%` separated down), `dl 2.928 → 2.888` (**`-1.39%`**, separated down), `acc 63.97% → 63.56%` (`-0.41 pp`).
    - **`c=8` pooled (`df2_busy_slots=8` throttles drafting so `dl = 1.000` on both A & B):** with zero `dl` loss, `fc` commit bandwidth savings deliver a cleanly separated per-stream decode win of **`+1.72%`** (`29.58 → 30.09 tok/s`, separated up; `structured_c8 +2.74%` separated up), while E2E agg stays flat **`70.47 → 70.43 tok/s` (`-0.05%`)** due to 8K prefill (`~16 s`) dominating batch wall time.
- **Recommendation:** Keep `--exp df2_nvfp4_q8_fc=0` (default BF16) on GB10 `sm_121a`. Retain `--exp df2_nvfp4_q8_fc=1` strictly as an opt-in `CONDITIONAL` knob for extreme VRAM-tight cards (`16 GB` partial-residency) or saturated `c>=8` (`dl=1.0`) regimes where `fc` commit bandwidth dominates without active-draft `dl` degradation.

---

## 1. Exact Parity Results (`parity/`)

| Check | Mode | Comparison | Status | Raw Matched Counts |
|---|---|---|---|---|
| `fast_gate.py --quality-mode exact --parity-first` (`batch_identity.py`, `slots=4,8`, `128` tok/stream) | `spec_0` | `q8_fc=1` vs `q8_fc=0` (`003700a9`) | **`PASS`** | **`3,456 / 3,456` tokens** (`27 / 27` streams, `0` diffs) |
| `fast_gate.py --quality-mode exact --parity-first` (`batch_identity.py`, `slots=4,8`, `128` tok/stream) | `spec_8` (DFlash2) | `q8_fc=1` vs `q8_fc=0` (`003700a9`) | **`PASS`** | **`3,456 / 3,456` tokens** (`27 / 27` streams, `0` diffs) |
| **Combined `fast_gate.py` exact parity** | `spec_0` + `spec_8` | `q8_fc=1` vs `q8_fc=0` (`003700a9`) | **`PASS`** | **`6,912 / 6,912` tokens (`54 / 54` streams, 100.0%)** |
| `greedy_identity.py` (`300` tok × 3 prompts) | `spec_8` (DFlash2) | `q8_fc=1` vs `q8_fc=0` (`003700a9`) | **`GREEDY IDENTICAL`** | **`900 / 900` tokens** (`3 / 3` prompts, `0` diffs) |
| `greedy_identity.py` (`300` tok × 3 prompts) | `spec_8` vs `spec_0` oracle | `q8_fc=1 (spec 8)` vs `q8_fc=0 (spec 0)` | **`GREEDY IDENTICAL`** | **`900 / 900` tokens** (`3 / 3` prompts, `0` diffs) |

---

## 2. Cold 8K Calibrated ABBA Decode + Concurrency (`abba/abba_summary.json`)

- **Protocol:** Cold bracketed `A1 (q8_fc=0) → B1 (q8_fc=1) → B2 (q8_fc=1) → A2 (q8_fc=0)`, fresh `serve.server` per arm on identical `003700a9` binary, zero competing CPU builds (unified LPDDR5x bandwidth rule), under `memguard.sh` (`2.5 GiB` soft / `4 s` hold / `1.0 GiB` hard; **`0` kills**).
- **Sweep:** `bench/speed_receipt.py --profile iterate`, calibrated 8K prompts (`code`: `8,233` tok; `structured`: `8,244` tok), `c = 1, 4, 8`, `reps = 2`, `max_tokens = 200`, `temperature = 0.0`, deterministic `--nonce-seed df2-8k-v1`, strictly decode+concurrency (prefill skipped). All **`24 / 24` cells** finished `valid = true`.
- **GB10 Metric Rule:** Judged on per-stream decode (`median_stream_tok_s`) and E2E aggregate (`median_agg_tok_s`), never bimodal `median_agg_decode_tok_s`.

### Pooled Across Workloads (`code` + `structured`)

| c | Metric | `A1` (`q8_fc=0`) | `B1` (`q8_fc=1`) | `B2` (`q8_fc=1`) | `A2` (`q8_fc=0`) | `mean(A) → mean(B)` | `Δ%` | `A-spread` | Sep |
|---:|---|---:|---:|---:|---:|---|---:|---:|---|
| **1** | **Per-Stream Decode (`tok/s`)** | 127.04 | 126.29 | 120.43 | 121.50 | `124.27 → 123.36` | **`-0.73%`** | 4.46% | overlap |
| **1** | **E2E Agg (`tok/s`)** | 54.57 | 54.81 | 53.15 | 54.24 | `54.40 → 53.98` | **`-0.78%`** | 0.62% | overlap |
| 1 | Engine Accept `%` / Mean `dl` | 46.75% / 3.325 | 45.75% / 3.275 | 43.50% / 3.125 | 44.25% / 3.175 | `45.50%→44.63%` / `3.250→3.200` | `-1.92%` / `-1.54%` | 5.50% / 4.62% | overlap |
| 1 | Step Rate (`Hz`) / `ms/win` | 38.23 / 26.19 | **38.65 / 25.92** | **38.47 / 26.07** | 38.26 / 26.17 | `38.24→38.56` / `26.18→25.99` | **`+0.84%` / `-0.72%`** | 0.08% / 0.09% | **UP / DOWN** |
| **4** | **Per-Stream Decode (`tok/s`)** | 52.59 | 48.53 | 54.62 | 51.57 | `52.08 → 51.58` | **`-0.97%`** | 1.97% | overlap |
| **4** | **E2E Agg (`tok/s`)** | 67.95 | 67.50 | 67.37 | 67.60 | `67.77 → 67.44` | **`-0.50%`** | 0.51% | **DOWN** |
| 4 | Engine Accept `%` / Mean `dl` | 63.88% / 2.931 | 62.94% / 2.863 | 64.19% / 2.913 | 64.06% / 2.925 | `63.97%→63.56%` / `2.928→2.888` | `-0.64%` / **`-1.39%`** | 0.29% / 0.21% | overlap / **DOWN** |
| 4 | Step Rate (`Hz`) / `ms/win` | 12.03 / 94.53 | **12.24 / 93.87** | **12.10 / 96.87** | 12.03 / 95.15 | `12.03→12.17` / `94.84→95.37` | **`+1.20%`** / `+0.56%` | 0.02% / 0.66% | **UP** / overlap |
| **8** | **Per-Stream Decode (`tok/s`)** | 29.68 | **30.18** | **30.01** | 29.49 | `29.58 → 30.09` | **`+1.72%`** | 0.63% | **UP** |
| **8** | **E2E Agg (`tok/s`)** | 70.34 | 70.63 | 70.23 | 70.60 | `70.47 → 70.43` | **`-0.05%`** | 0.36% | overlap |
| 8 | Engine Accept `%` / Mean `dl` | 45.88% / 1.000 | 52.94% / 1.000 | 39.94% / 1.000 | 47.22% / 1.000 | `46.55%→46.44%` / `1.000→1.000` | `-0.24%` / `0.00%` | 2.89% / 0.00% | overlap |
| 8 | Step Rate (`Hz`) / `ms/win` | 16.63 / 68.55 | **16.82 / 67.89** | **16.73 / 68.27** | 16.54 / 68.60 | `16.58→16.77` / `68.57→68.08` | **`+1.14%` / `-0.72%`** | 0.55% / 0.08% | **UP / DOWN** |
| — | **Drafter Weights (`MiB`)** | 430.48 (`BF16`) | **402.36 (`Q8`)** | **402.36 (`Q8`)** | 430.48 (`BF16`) | **`430.48 → 402.36`** | **`-6.53%` (`-28.12 MiB`)** | 0.00% | **DOWN** |
| — | **Drafter Total w/ Head+Scratch (`MiB`)** | 719.18 | **691.06** | **691.06** | 719.18 | **`719.18 → 691.06`** | **`-3.91%` (`-28.12 MiB`)** | 0.00% | **DOWN** |
| — | Peak Process RSS (`MiB`) | 33,990 | 31,580 | 35,973 | 31,349 | `32,669 → 33,777` | `+3.39%` | 8.08% | overlap |
| — | Min Host `MemAvailable` (`MiB`) | 67,599 | 67,481 | 67,557 | 67,656 | `67,627 → 67,519` | `-0.16%` | 0.08% | down |

### Per-Workload Raw Breakdown (`code` vs `structured`)

| Cell | Per-Stream `A1 / B1 / B2 / A2` (Δ%, Sep) | E2E Agg `A1 / B1 / B2 / A2` (Δ%, Sep) | Accept `%` (`A → B`) | Mean `dl` (`A → B`, Δ%) | Step Rate `Hz` (`A → B`, Δ%, Sep) |
|---|---|---|---|---|---|
| `code_c1` | `109.59 / 107.38 / 107.87 / 109.47` (**`-1.74%`**, **DOWN**) | `49.91 / 50.61 / 50.59 / 51.29` (`0.00%`, overlap) | `40.5% → 38.5%` (**`-2.0 pp`**, **DOWN**) | `2.75 → 2.65` (**`-3.64%`**, **DOWN**) | `39.51 → 40.32` (**`+2.05%`**, **UP**) |
| `structured_c1` | `144.49 / 145.19 / 132.99 / 133.53` (`+0.06%`, overlap) | `59.23 / 59.01 / 55.71 / 57.18` (`-1.45%`, overlap) | `50.5% → 50.8%` (`+0.3 pp`) | `3.75 → 3.75` (`0.00%`) | `36.97 → 36.80` (`-0.46%`, overlap) |
| `code_c4` | `50.60 / 44.18 / 50.11 / 45.00` (`-1.37%`, overlap) | `66.58 / 65.86 / 65.75 / 66.40` (**`-1.03%`**, **DOWN**) | `58.0% → 57.2%` (**`-0.8 pp`**, **DOWN**) | `2.619 → 2.588` (`-1.19%`) | `12.72 → 12.74` (`+0.13%`, overlap) |
| `structured_c4` | `54.58 / 52.88 / 59.13 / 58.13` (`-0.62%`, overlap) | `69.31 / 69.14 / 68.99 / 68.80` (`+0.01%`, overlap) | `69.9% → 69.9%` (`0.0 pp`) | `3.238 → 3.188` (`-1.54%`) | `11.33 → 11.60` (**`+2.40%`**, **UP**) |
| `code_c8` | `30.75 / 30.71 / 30.79 / 30.29` (`+0.75%`, overlap) | `71.06 / 71.14 / 70.91 / 71.10` (`-0.08%`, overlap) | `42.1% → 45.4%` (`+3.3 pp`, UP) | `1.000 → 1.000` (`0.00%`) | `16.97 → 16.96` (`-0.04%`, overlap) |
| `structured_c8` | `28.60 / 29.64 / 29.22 / 28.69` (**`+2.74%`**, **UP**) | `69.62 / 70.12 / 69.55 / 70.09` (`-0.03%`, overlap) | `51.0% → 47.4%` (`-3.6 pp`) | `1.000 → 1.000` (`0.00%`) | `16.20 → 16.58` (**`+2.37%`**, **UP**) |

---

## 3. Mechanistic Roof-Line Analysis

- **Why step rate rises yet `c=1`/`c=4` decode still regresses on GB10:**
  - Moving `fc` (`[2048, 10240]`: `40.00 → 21.25 MiB`) and 10× `conv_a`/`conv_f` (`[512, 2048]`: `20.00 → 10.625 MiB`) from BF16 to Q8_0 saves `28.125 MiB` (`29.49 MB`) of weight reads per commit+draft cycle. On GB10's `~242–273 GB/s` unified LPDDR5x, this saves `~0.12–0.50 ms/win` (`~0.7%–2.0%` of a `26 ms` `c=1` window), which matches our cleanly separated step-rate gains (`c=1 +0.84%`, `code_c1 +2.05%` / `-0.505 ms/win`, `c=4 +1.20%`, `c=8 +1.14%`).
  - However, Q8_0 quantization of `fc`/`conv` slightly perturbs drafter hidden activations, causing a reproducible drop in mean draft length whenever drafting is active: on `code_c1` (`0.00%` A-spread, `0.00%` B-spread across both reps), `acc` drops `40.5% → 38.5%` (`-2.0 pp`) and `dl` drops `2.75 → 2.65` (`-3.64%`), outweighing the `+2.05%` step-rate gain for a net `-1.74%` per-stream regression (`109.53 → 107.63 tok/s`, separated down). Likewise at `c=4`, pooled `dl` drops `-1.39%` (`2.928 → 2.888`, separated down), outweighing `+1.20%` step rate for `-0.50%` E2E agg (separated down) and `-0.97%` per-stream decode.
  - Only at `c=8`—where `df2_busy_slots=8` throttles drafting so `dl = 1.000` identically on both arms—can the `fc` commit bandwidth savings translate directly into decode throughput (`+1.72%` per-stream decode, `29.58 → 30.09 tok/s`, separated up; E2E agg flat at `-0.05%`).
- **Cross-architecture consistency:** Both RTX 5090 (`sm_120a`, `1,792 GB/s`, internal run) and GB10 (`sm_121a`, `242–273 GB/s`, internal run) independently reach the same verdict: **`CONDITIONAL` — keep `--exp df2_nvfp4_q8_fc=0` as default.**

---

## 4. Reproduction Flags

```sh
serve.server --host 127.0.0.1 --model Qwen4-35B-A3B-NVFP4.basalt --alias qwen4 \
  --max-running 8 --max-context 8848 --expert-cache 10240 --expert-profile qwen4exp-40x256.prof \
  --vram-elastic --adapt-swaps 0 --peer-adapt-swaps 0 --prompt-cache 0 --answer-room 0 \
  --kv int8 --ple-io mapped --suffix-draft 0 --spec 8 --dflash2 RadixArk--Qwen4-35B-A3B-Dflash2 \
  --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40,df2_nvfp4_q8_fc={0|1}
```
