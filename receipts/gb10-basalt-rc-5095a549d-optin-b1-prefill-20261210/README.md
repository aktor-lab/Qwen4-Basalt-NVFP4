# DGX Spark GB10 (`sm_121a`) Basalt RC `5095a549d` — Default Exact `OFF=0` Parity + Opt-In Tier-B1 Fast-Lossy Prefill (`--exp prefill_p2=1` / `--exp prefill_l2_strip=1`)

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

## Verdict: **PASS — Promoted to `qwen4-nvfp4-gb10` (`5095a549dcfc5fe48dca1007cbb0fe7689bc7b4e`)**

- **Engine Commit:** `aktor-lab/basalt` `qwen4-nvfp4-gb10` @ **`5095a549dcfc5fe48dca1007cbb0fe7689bc7b4e`** atop previous pin **`278683867cb3dac94063083b5e7cd6fb46e233f2`** (verified git tree hash `397a3b7ede2bcd6a3c18b9702b1a2db2a45f3529`).
- **Included Changes (Both Strictly Opt-In, Default `OFF=0`):**
  1. `--exp prefill_p2=1` — W8A8 INT8 Tensor-Core (`i8_gemm` + fused `dequant_q6k_i8`) + BF16 `m.Rb`/`m.Dm`/GDN prefill path (Tier-B1 fast-lossy, `KL <= 0.01 nats`).
  2. `--exp prefill_l2_strip=1` — `Tc=128` L2-resident HC strip prefill pipeline (`gr_up_mix_l2` + `gr_inj`, Tier-B1 fast-lossy, `KL <= 0.01 nats`).
  3. Exact-parity guard in `flags.cpp`: both flags default to `OFF=0` (`KL = 0.0`) and are refused (`rc=2`) under `--deterministic-parity`.
- **Hardware & Clocks (Disclosed):** NVIDIA DGX Spark (`GB10`, `sm_121a`, 48 SMs, 24 MiB L2, 121 GiB unified LPDDR5X). GPU clock limit **`2,200 MHz`** active throughout (`nvidia-smi -lgc 300,2200`, `stock: false`, max SM `3,003 MHz` — **not stock clocks**). Default `--suffix-draft 3` ON.
- **Build & Tier-0 `ptxas -v` Gate (CUDA `13.0.88` / GNU `13.3.0`, `sm_121a`):** `0` spill stores, `0` spill loads, `0 B` stack frame across all added/modified kernels (`hc_read`, `gr_up_mix_l2`, `gr_inj`, `i8_gemm`, `dequant_q6k_i8`, `gdn_prompt_bf16`, `moe_combine_bf16`, `swiglu_pair_i8`); temporary build directory removed after run.

---

## 1. Verified Asset Checksums & Provenance

| Asset | Size (Bytes) | Verified SHA-256 |
|---|---:|---|
| Candidate public engine (`aktor-lab/basalt` `qwen4-nvfp4-gb10` @ `5095a549dcfc5fe48dca1007cbb0fe7689bc7b4e`) | git tree | `397a3b7ede2bcd6a3c18b9702b1a2db2a45f3529` |
| Baseline binary (`278683867`, `sm_121`, CUDA `13.0.88`) | `247,730,616` | `bd44c74a0d16e493e2b28340ec946ac6c017c2bdc0f9cc65b9b394447fcd5e7e` |
| Baseline `basalt-bench` (`278683867`, `sm_121`) | `735,776` | `7fb1868dab039b08a807954fbfb93c19185d1df5a493b0530669b9f32be0cb55` |
| Pinned Model Pack (`Enntity/Qwen4-35B-A3B-NVFP4`, Pack B-Q6K + bundled `dflash2-nvfp4`) | `46,176,596,756` | `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48` |
| Warm-pinning expert profile (`qwen4exp-40x256.prof`) | `40,980` | `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a` |

---

## 2. Gate 1 — Default `OFF=0` Parity (`KL = 0.0`, `--spec 8 --suffix-draft 3 --kv int8`, NO `--exp` Flags)

### Exact-Parity Refusal Guard
- `--deterministic-parity --exp prefill_p2=1` -> refused (`rc=2`, `incompatible with exact parity modes`)
- `--deterministic-parity --exp prefill_l2_strip=1` -> refused (`rc=2`, `incompatible with exact parity modes`)

### Bit-Exact Default Parity vs `278683867`
- **`8/8` cells (`256/256` tokens) 100% bit-exact (`KL = 0.0`, `0` mismatches)** across `prose`, `code`, `conv`, `structured` at 256 and 4,096 tokens:
  - `prose_4096`: exact=`true` | prefill `3,357.0 -> 3,414.8 tok/s` | decode `104.72 -> 116.55 tok/s` (`+11.30%`)
  - `code_4096`: exact=`true` | prefill `3,429.5 -> 3,442.5 tok/s` | decode `102.77 -> 103.48 tok/s` (`+0.69%`)
  - `conv_4096`: exact=`true` | prefill `3,360.9 -> 3,364.8 tok/s` | decode `107.09 -> 106.81 tok/s` (`-0.26%`)
  - `structured_4096`: exact=`true` | prefill `3,388.8 -> 3,419.7 tok/s` | decode `136.19 -> 137.82 tok/s` (`+1.20%`)

### Soak & 8K/16K Retrieval
- **`4/4` runs PASS** (`prose_8192` OFF, `code_8192` `prefill_p2=1`, `conv_16384` OFF, `structured_16384` `prefill_p2=1`): `rc=0`, `0` crashes, `0` OOMs.

---

## 3. Gate 2 — Strictly Opt-In Tier-B1 Fast-Lossy Prefill Flags (Default `OFF=0`)

### 3a. Consolidated RC Prefill Speedup (Cold 4K / 8K / 32K, `2,200 MHz` Cap)

| Prompt Length | Baseline `278683867` (`tok/s`) | `--exp prefill_p2=1` (`tok/s` / Δ) | `--exp prefill_l2_strip=1` (`tok/s` / Δ) |
|---:|---:|---:|---:|
| `4K` (`4096`) | `3,365.2` | **`4,500.4` (`+33.73%`)** | **`3,466.2` (`+3.00%`)** |
| `8K` (`8192`) | `3,763.2` | **`4,900.9` (`+30.23%`)** | **`3,836.7` (`+1.95%`)** |
| `32K` (`32768`) | `3,902.0` | **`4,484.5` (`+14.93%`)** | N/A |

### 3b. `--exp prefill_p2=1` — Full-Vocab B1 Quality & Isolated Cold ABBA

- **Full-vocab B1 KL/PPL (`V = 248,320`, 2,000-draw bootstrap, 2K+4K):** `primary (pcc)` `mean_kl = 0.000016 nats`, **`upper95_kl = 0.000020 nats`** (`<= 0.01` B1 ceiling), **`PPL = 1.00000` / `upper95_ppl = 1.00001`** (`<= 1.015`), **`100.00%` top-1 match** (`128/128` 4K greedy exact).

| Group | Streams | Rows | Mean KL (nats) | Upper95 KL (nats) | Max KL (nats) | Top-1 Agree | PPL Ratio | Upper95 PPL | B1 Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`primary (pcc)`** | **6** | **384** | **`0.000016`** | **`0.000020`** | **`0.0010`** | **`100.00%`** | **`1.00000`** | **`1.00001`** | **PASS** |
| `prose` | 2 | 128 | `0.000016` | `0.000021` | `0.0005` | `100.00%` | `1.00001` | `1.00003` | PASS |
| `code` | 2 | 128 | `0.000011` | `0.000015` | `0.0005` | `100.00%` | `1.00000` | `1.00000` | PASS |
| `conv` | 2 | 128 | `0.000021` | `0.000026` | `0.0010` | `100.00%` | `0.99999` | `1.00000` | PASS |
| `structured` (info) | 2 | 128 | `0.000027` | `0.000033` | `0.0019` | `100.00%` | `0.99997` | `0.99997` | PASS |

- **Isolated cold paired ABBA (`A1 -> B1 -> B2 -> A2`, `--spec 8 --drafter dflash2-nvfp4 --suffix-draft 0`, `2,200 MHz` cap, `20/20` cells cleanly separated positive):**

| Cell | `pcc` Primary TTFT Δ | `pcc` Primary Prefill Δ | `pcc` Primary E2E Δ | `pcc` Stream Δ |
|---|---:|---:|---:|---:|
| `c=1, 4K` | **`-29.40%`** | **`+41.62%`** (`3,806 -> 5,390 tok/s`) | **`+23.04%`** (`96.0 -> 118.1 tok/s`) | `-0.62%` |
| `c=1, 8K` | **`-26.17%`** | **`+35.44%`** (`4,182 -> 5,665 tok/s`) | **`+25.02%`** (`62.5 -> 78.1 tok/s`) | `-0.01%` |
| `c=8, 2K` | **`-26.61%`** | **`+36.27%`** (`3,325 -> 4,531 tok/s`) | **`+24.66%`** (`77.8 -> 97.0 tok/s`) | `-0.63%` |
| `c=32, 1K` | **`-15.13%`** | **`+17.82%`** (`1,840 -> 2,168 tok/s`) | **`+15.92%`** (`52.2 -> 60.5 tok/s`) | `+0.07%` |
| `c=64, 512` | **`-11.93%`** | **`+13.55%`** (`1,266 -> 1,438 tok/s`) | **`+11.93%`** (`70.6 -> 79.0 tok/s`) | `+0.14%` |

### 3c. `--exp prefill_l2_strip=1` — Full-Vocab B1 Quality & Isolated Cold ABBA

- **Full-vocab B1 KL/PPL (`V = 248,320`, 4K prompt + continuation):** **`max_kl = 0.005784 <= 0.01`**, **`max_ppl = 1.001027 <= 1.015`**, **`100.00%` top-1 match**, all logits finite.

| Workload | Scored Rows | Mean KL (nats) | Max Row KL (nats) | PPL Ratio | Top-1 Match |
|---|---:|---:|---:|---:|---:|
| `prose` | `1` | `0.005784` | `0.005784` | `0.997527` | `100.0%` |
| `code` | `1` | `0.003121` | `0.003121` | `1.001027` | `100.0%` |
| `conv` | `4` | `0.000135` | `0.000455` | `1.000059` | `100.0%` |
| `structured` | `64` | `0.000005` | `0.000057` | `0.999997` | `100.0%` |

- **Isolated cold paired ABBA (`4K`/`8K`/`16K`/`32K`, `c=1`, 64 decode tokens, `2,200 MHz` cap, default `--suffix-draft 3` ON; `A1/A2` drift `0.01%..0.93%`, `+4.83%` overall primary prefill speedup):**

| Context | `prose` Prefill Δ | `code` Prefill Δ | `conv` Prefill Δ | `pcc` Primary Prefill Δ | `structured` (info) Prefill Δ |
|---:|---:|---:|---:|---:|---:|
| `4K` | `+6.00%` (`3,703.3 -> 3,925.4`) | `+5.69%` (`3,716.6 -> 3,928.1`) | `+5.81%` (`3,722.2 -> 3,938.2`) | **`+5.83%`** | `+5.74%` (`3,735.6 -> 3,949.9`) |
| `8K` | `+5.03%` (`4,143.9 -> 4,352.4`) | `+4.88%` (`4,141.0 -> 4,343.2`) | `+5.18%` (`4,140.2 -> 4,354.8`) | **`+5.03%`** | `+5.10%` (`4,130.5 -> 4,341.0`) |
| `16K` | `+4.03%` (`4,314.2 -> 4,488.2`) | `+4.11%` (`4,313.1 -> 4,490.4`) | `+4.09%` (`4,314.5 -> 4,491.0`) | **`+4.08%`** | `+4.40%` (`4,299.4 -> 4,488.8`) |
| `32K` | `+4.35%` (`4,347.9 -> 4,537.0`) | `+4.30%` (`4,349.6 -> 4,536.9`) | `+4.43%` (`4,353.0 -> 4,545.6`) | **`+4.36%`** | `+4.33%` (`4,352.5 -> 4,541.1`) |

*(Decode kernels are 100% untouched; OFF-path `--exp prefill_l2_strip=0` overhead is `0%`, `+0.27%..+0.57%` at 4K/8K.)*
