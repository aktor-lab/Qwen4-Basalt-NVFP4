# `DGX Spark #1` (`sm_121` GB10) Gate Results: `#1263` Rebase Champions (`40b560297b`)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal Collaborators:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)  
**Date:** 2026-12-04  
**Hardware:** `DGX Spark #1` (`DGX Spark #1`, NVIDIA GB10 DGX Spark, `sm_121`, 121.69 GiB unified memory, 2,200 MHz GPU clock limit (`nvidia-smi -lgc`), `memguard.sh` 2.5 GiB soft / 4s hold / 1.0 GiB hard)  
**Model:** `Qwen4-35B-A3B-NVFP4.basalt` + external drafter `RadixArk/Qwen4-35B-A3B-Dflash2`  
**Candidate:** `private lab engine` branch `rebase/qwen4-1263-dflash2-champions`, commit `40b560297b5a9730c86497d266a8801aacdb2d17` (binary SHA-256: `c49e264cf72664353b7ff67cfc2bfe872952ae316a96708971ae1e41554fe6ee`)  
**Parent / Baseline:** Upstream `#1263` head `af7153c7a74427d1bcf4e1987166cdaafa551a76` (binary SHA-256: `c15f63c5a4f89f2073c8f46f3f7ad3aafb53f44f0cc0445aac4f02fa40b1e128`)  
**Prior GB10 Champion:** `b10815003999117488029d7f9f5785df9ef976a9` (`sm121/gb10-champion`)

---

## Verdict: **TIER-1/2 PASS — PROMOTE (`40b560297b` new GB10 `sm_121` champion)**

`40b560297b` passes Tier-0 `ptxas`, passes Tier-1 exact 1536/1536 (3 × 512) integer token-ID greedy parity against upstream `#1263` (`af7153c7 --spec 0`), and decisively beats **both** prior GB10 champion `b1081500` and upstream `#1263` `af7153c7` at **every** concurrency (`c=1, 4, 8`) and **every** workload (`code, prose, structured`) with **0% regression anywhere**.

---

## 1. Tier-0 `ptxas` Gate (`sm_121`)

- Compiled on `DGX Spark #1` Grace cores 12–19 (`CMAKE_CUDA_ARCHITECTURES=121`, `BASALT_MODELS=qwen4exp`, `-Xptxas=-v`, `ccache`).
- **`af7153c7`**: 3988 kernels, `max_smem = 48128 B` (47.0 KiB `<= 99 KiB`), 269 spilling kernels.
- **`40b560297b`**: 4035 kernels, `max_smem = 48128 B` (47.0 KiB `<= 99 KiB`), 262 spilling kernels (7 fewer than baseline).
- Across 88 new kernels vs `af7153c7`, 85/88 are zero-spill; the only 3 with tiny spills (4–8 B) are the expected inherited `q80p_screen_kernel` instantiations from champion device code.
- Evidence: `tier0_ptxas.json`.

---

## 2. Arm A — Tier-1 Exact Integer Token-ID Parity Gate (512 tokens × 3 fixtures)

Reference: `af7153c7 --spec 0 --ple-io ram --max-context 8192 --expert-cache 10240 --adapt-swaps 0 --peer-adapt-swaps 0` (temperature 0.0).

| Candidate Config | `conv` | `struct` | `prose` | Total | Status |
|---|---:|---:|---:|---:|---|
| `40b560297b --deterministic-parity --spec 8 --dflash2 ... --ple-io mapped` | 512/512 | 512/512 | 512/512 | **1536/1536** | **PASS** |
| `40b560297b --deterministic-parity --spec 8 --dflash2 ... --ple-io mapped --exp q80p_2048=1` | 512/512 | 512/512 | 512/512 | **1536/1536** | **PASS** |

- Evidence: `parity_report.json`.

---

## 3. Arm B — GB10 Champion Benchmark (`c=1, 4, 8`, Calibrated 8K `speed_receipt.py`)

Server config: `--max-running 8 --max-context 8848 --expert-cache 10240 --vram-elastic --adapt-swaps 0 --peer-adapt-swaps 0 --prompt-cache 0 --answer-room 0`, `--calibrate-prompts`, `max_tokens=400`, `temperature=0.0`, `workloads=code,prose,structured`.

### Mean across `code, prose, structured` (stream tok/s / agg tok/s)

| Arm | `c=1` Stream (Agg) | `c=4` Stream (Agg) | `c=8` Stream (Agg) | Delta vs `b1081500` (`c=1 / c=4 / c=8` stream; `c=4 / c=8` agg) |
|---|---:|---:|---:|---|
| `af7153c7` (upstream `#1263`, MTP `--spec 8 --ple-io ram`) | 77.76 (54.43) | 38.06 (82.89) | 28.08 (100.64) | -9.5% / -0.7% / +18.9% stream; +1.0% / +8.3% agg |
| `b1081500` (prior GB10 champion, DFlash2 `--ple-io mapped`) | 85.89 (58.37) | 38.33 (82.05) | 23.61 (92.90) | baseline |
| **`40b560297b`** (default `a3b_down_stream_min=65`, `--exp q80p_2048=1`) | **97.51 (63.39)** | **48.53 (90.95)** | **29.48 (102.86)** | **+13.5% / +26.6% / +24.8% stream; +10.8% / +10.7% agg** |

### Per-Workload Breakdown (`stream / agg` tok/s)

| Arm | `c=1` (`code / prose / struct`) | `c=4` (`code / prose / struct`) | `c=8` (`code / prose / struct`) |
|---|---|---|---|
| `af7153c7` | 77.00 / 77.17 / 79.10 | 35.90 / 39.33 / 38.96 (agg: 80.01 / 84.71 / 83.94) | 28.30 / 28.44 / 27.49 (agg: 101.08 / 101.27 / 99.57) |
| `b1081500` | 85.03 / 83.30 / 89.33 | 36.81 / 38.76 / 39.42 (agg: 80.43 / 82.80 / 82.93) | 24.05 / 23.66 / 23.13 (agg: 93.65 / 93.20 / 91.85) |
| **`40b560297b`** | **98.20 / 94.88 / 99.44** | **47.92 / 51.21 / 46.47** (agg: **90.35 / 91.77 / 90.74**) | **30.36 / 29.20 / 28.87** (agg: **104.18 / 102.53 / 101.86**) |

- Evidence: `arm_b_40b560297b/receipt.json`, `arm_b_champ_b1081500/receipt.json`, `arm_b_base_af7153c7/receipt.json`.

---

## 4. Arm C — TMA `a3b_down_stream_min` Threshold A/B (`40b560297b`)

| Setting | `c=1` Mean Stream (`code / prose / struct`) | `c=4` Mean Stream / Agg | `c=8` Mean Stream / Agg | Assessment |
|---|---|---|---|---|
| `a3b_down_stream_min=65` (default) | **97.51** (98.20 / 94.88 / 99.44) | **48.53 / 90.95** | **29.48 / 102.86** | **Best balanced default** |
| `a3b_down_stream_min=1` (always TMA) | 91.68 (88.91 / 84.83 / 101.29) | 46.66 / 90.90 | 29.35 / 102.60 | Regresses `c=1` (-6.0%) and `c=4` stream (-3.9%) |
| `a3b_down_stream_min=1000000` (TMA off) | **100.77** (96.66 / 103.90 / 101.76) | 44.85 / 89.77 | 29.54 / 103.09 | Lifts `c=1` (+3.3%, 100.77 tok/s), flat `c=8` (+0.2%), regresses `c=4` stream (-7.6%) |

- **Takeaway:** Keep default `a3b_down_stream_min=65` for multi-concurrency serving (protects the +8.2% `c=4` stream win over TMA-off while avoiding the -6.0% `c=1` regression of `=1`). For solo `c=1`-only serving on GB10, `--exp q80p_2048=1,a3b_down_stream_min=1000000` breaks **100+ tok/s** mean at 8K (`100.77 tok/s`).
- Evidence: `arm_c_tma_min1/receipt.json`, `arm_c_tma_min1m/receipt.json`.

---

## 5. Arm D — Pack Compatibility (`--drafter dflash2` / `--drafter dflash2-nvfp4`)

- **Skipped with note:** The only `.basalt` pack present on `DGX Spark #1` (`<models>/Qwen4-35B-A3B-NVFP4.basalt`) contains sections `['dense', 'dense.index', 'experts', 'experts.layout', 'gguf', 'hc8', 'meta', 'mtp/dense', 'mtp/dense.index', 'mtp/experts', 'tokenizer/*', 'vision/*']` and has **no attached `dflash2` section**.
