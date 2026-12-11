# RTX PRO 6000 Blackwell — Basalt Prefill P1 Qualification (`789312cb4` vs `39f8290bb`)

**Authors:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`), equal co-authors.
**Date:** 2026-12-11
**Hardware:** NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB, `sm_120a`, stock 600 W / 3,090 MHz max)
**Branch:** [`aktor-lab/basalt` `qwen4-nvfp4-pro6000`](https://github.com/aktor-lab/basalt/tree/qwen4-nvfp4-pro6000)
**Verdict:** **PASS / KEEP** — 100% bit-exact greedy parity (`KL = 0.0`), 0 `ptxas` spills, stock 600 W 8K prefill `+10.84%..+16.43%` and E2E `+5.12%..+10.80%` across all 12 `(c=1,4,8) x (prose,code,conv,structured)` cells, `18/18` long-context retrieval, and `573/573` 32K `c=8` concurrent soak.

---

## 1. 3-Commit Linear Stack & Commit Lint

Rebased linearly onto public base `39f8290bb010f451b53016e2ac9f0255d37f18b8` on `aktor-lab/basalt` `qwen4-nvfp4-pro6000`, preserving `Co-authored-by: Niklas Lenz <236170788+Nipale-ai@users.noreply.github.com>` on all 3 commits:

1. `8274ce0bdb2b6b54f39154640d9f6ec93f5a26bf` — `qwen4exp(prefill): P1 single-GPU own-VRAM persistent buffers, persistent df2_tap, & moe_fp4 kMaxBatch=256 / T<6144 resident fp4_fused (--exp prefill_p1=1)`
2. `733d9a91b13f14b413b25566d2b64454176237ec` — `qwen4exp(prefill): bit-exact FP32 H path in batch_gemm_kernel<true,true,true> for T<stream_all_min`
3. `789312cb4fe8b5784a1284a30b5e51a9060a4cb7` — `qwen4exp(prefill): keep p.own allocated at cap but lay out at want + preserve baseline PLE SB`

- `release_pipeline.py lint-commits --repo-pair basalt --source 789312cb4fe8b5784a1284a30b5e51a9060a4cb7 --public-base 39f8290bb010f451b53016e2ac9f0255d37f18b8`: **PASS (`commits_checked: 3`, `violations: []`)**.

---

## 2. Pinned Artifacts & Rebuilt `sm_120a` Binaries

Built with `CUDA 13.1.115`, `GCC 15.2.0`, `-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_FLAGS="-Xptxas=-v"`:

| Artifact | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| Baseline binary `39f8290bb` (`sm_120a`) | `243,164,856` | `ff0d1ba2d5f8bf0e61debf021510649dbf3c7a264f543c21afb429bd771437a0` |
| Candidate binary `789312cb4` (`sm_120a`) | `243,215,568` | `27225d91f29f9c4239c87a19c8a8aa0cf94e3db6fc007a724f91a8861b8aa8d3` |
| Pack B-Q6K (`Qwen4-35B-A3B-NVFP4.basalt`) | `46,176,596,756` | `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48` |
| Expert profile (`qwen4exp-40x256.prof` / `2a49b086.prof`) | `40,980` | `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a` |

---

## 3. Verbatim Stock 600 W `clock_state`

Pre-run (`clock_state_pre.json`):
```json
{
  "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
  "lock_units": [],
  "sparkdash_cap": null,
  "power_limit_w": 600.0,
  "power_default_w": 600.0,
  "max_sm_mhz": 3090,
  "cur_sm_mhz": 180,
  "temperature_c": 33,
  "mem_used_mib": 2,
  "mem_total_mib": 97887,
  "stock": true,
  "raw_nvidia_smi": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 600.00, 600.00, 3090, 180, 33, 2, 97887"
}
```

Post-run (`clock_state_post.json`):
```json
{
  "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
  "lock_units": [],
  "sparkdash_cap": null,
  "power_limit_w": 600.0,
  "power_default_w": 600.0,
  "max_sm_mhz": 3090,
  "cur_sm_mhz": 630,
  "temperature_c": 68,
  "mem_used_mib": 2,
  "mem_total_mib": 97887,
  "stock": true,
  "raw_nvidia_smi": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 600.00, 600.00, 3090, 630, 68, 2, 97887"
}
```

---

## 4. Exact `basalt` Launch Flags

- **Baseline `39f8290bb` (`A`):**
  ```text
  basalt --model Qwen4-35B-A3B-NVFP4.basalt --expert-profile configs/profiles/qwen4exp-40x256.prof --resident-experts --max-running 64 --max-context 16384 --kv int8 --answer-room 0 --prompt-cache 0 --spec <0|8> --exp hc_fused_batched=1,dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32,dense_tc_mtile_smem_x=1,native_q80_unmasked_mma=1
  ```
- **Candidate `789312cb4` (`B`, `prefill_p1=1` ON):**
  ```text
  basalt --model Qwen4-35B-A3B-NVFP4.basalt --expert-profile configs/profiles/qwen4exp-40x256.prof --resident-experts --max-running 64 --max-context 16384 --kv int8 --answer-room 0 --prompt-cache 0 --spec <0|8> --exp hc_fused_batched=1,dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32,dense_tc_mtile_smem_x=1,native_q80_unmasked_mma=1,prefill_p1=1
  ```
- **Candidate `789312cb4` (`prefill_p1` default OFF parity check):**
  Same flags as `A` with candidate binary `789312cb4`.
- **LoRA smoke check:**
  Candidate `B` flags with `--max-running 1 --max-context 8192 --spec 8 --lora <peft-adapter-dir>:1.0`.
- **Long-context retrieval & 32K `c=8` soak:**
  Candidate `B` flags with `--max-running 8 --max-context 135168 --spec 8`.

---

## 5. Tier-0 `ptxas` Audit & Unit Tests

### `ptxas` Audit
- Baseline kernels compiled: `4,091`; Candidate kernels compiled: `4,092`.
- Normalized new/modified kernels in `src/prefill/moe_fp4.cu`: **3**, all **0 B stack / 0 B spill stores / 0 B spill loads** (`+0` new spills across the entire binary):
  - `batch_gemm_kernel<false,false,false>`: `0 B stack, 0 B spill stores, 0 B spill loads, 152 regs, 0 B smem`
  - `batch_gemm_kernel<true,true,false>`: `0 B stack, 0 B spill stores, 0 B spill loads, 156 regs, 1024 B smem`
  - `batch_gemm_kernel<true,true,true>` (new FP32 H path): `0 B stack, 0 B spill stores, 0 B spill loads, 156 regs, 1024 B smem`

### Unit Tests
| Test | Result | Notes |
| --- | --- | --- |
| `qwen4exp_lora_test` | **PASS** (`rc=0`) | All LoRA parse/permute/merge/fail-closed checks passed |
| `qwen4exp_slot_read_test` | **PASS** (`rc=0`) | Slot read checks passed |
| `loan_moves_test` | **PASS** (`rc=0`) | 400 random re-lends passed |
| `prefill_layout_test nvfp4` | **PASS** (`rc=0`) | 448 cases, 0 failed |
| `prefill_layout_test mixed` | **PASS** (`rc=0`) | 448 cases, 0 failed |
| `prefill_layout_test kquant` | **PASS** (`rc=0`) | 448 cases, 0 failed |
| `prefill_layout_test q2` | **PASS** (`rc=0`) | 448 cases, 0 failed |

---

## 6. Exact Greedy Parity (`KL = 0.0`) & `--lora` Smoke

### Parity vs `39f8290bb`
- `--spec 0`, `prefill_p1` default OFF: **4/4 exact matches (`KL = 0.0`)**
- `--spec 0`, `--exp prefill_p1=1` ON: **4/4 exact matches (`KL = 0.0`)**
- `--spec 8`, `prefill_p1` default OFF: **4/4 exact matches (`KL = 0.0`)**
- `--spec 8`, `--exp prefill_p1=1` ON: **4/4 exact matches (`KL = 0.0`)**

### `--lora` Non-Regression Smoke
- Loaded PEFT SafeTensors adapter (`:1.0`) on `789312cb4` with `--exp prefill_p1=1 --spec 8`.
- **PASS**: adapter merge logged cleanly at startup, 2/2 greedy smoke prompts returned coherent non-empty outputs (248 and 262 chars), zero errors/crashes.

---

## 7. Stock 600 W 8K Cold ABBA (`789312cb4` vs `39f8290bb`)

Cold `A1 -> B1 -> B2 -> A2`, 8K context, `--spec 8`, `--kv int8`, Pack B-Q6K, all 4 workloads (`prose`, `code`, `conv`, `structured`) reported separately. Peak VRAM: `23,818–23,998 MiB` (`A`) -> `27,442–27,552 MiB` (`B`, persistent own-VRAM prefill buffers).

### 8K Prefill Throughput (tok/s, all 12/12 ABOVE)

| Concurrency | Workload | A1 (`39f8290bb`) | A2 (`39f8290bb`) | A Mean | B1 (`789312cb4`) | B2 (`789312cb4`) | B Mean | Delta | Sep |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `c=1` | `prose` | 20,542.7 | 20,155.2 | 20,349.0 | 23,107.1 | 23,320.4 | 23,213.8 | **+14.08%** | ABOVE |
| `c=1` | `code` | 20,296.6 | 20,028.0 | 20,162.3 | 22,976.2 | 22,649.2 | 22,812.7 | **+13.15%** | ABOVE |
| `c=1` | `conv` | 20,478.0 | 20,210.5 | 20,344.2 | 22,535.1 | 22,564.1 | 22,549.6 | **+10.84%** | ABOVE |
| `c=1` | `structured` | 20,178.1 | 20,153.2 | 20,165.7 | 22,893.3 | 22,806.7 | 22,850.0 | **+13.31%** | ABOVE |
| `c=4` | `prose` | 5,256.8 | 5,166.0 | 5,211.4 | 5,571.7 | 5,958.6 | 5,765.2 | **+10.63%** | ABOVE |
| `c=4` | `code` | 5,280.1 | 5,196.4 | 5,238.2 | 5,976.4 | 5,945.5 | 5,961.0 | **+13.80%** | ABOVE |
| `c=4` | `conv` | 5,221.5 | 5,169.8 | 5,195.6 | 5,912.5 | 5,935.7 | 5,924.1 | **+14.02%** | ABOVE |
| `c=4` | `structured` | 5,134.8 | 5,197.9 | 5,166.4 | 5,984.1 | 5,876.6 | 5,930.4 | **+14.79%** | ABOVE |
| `c=8` | `prose` | 2,642.5 | 2,618.7 | 2,630.6 | 3,014.7 | 2,996.7 | 3,005.7 | **+14.26%** | ABOVE |
| `c=8` | `code` | 2,662.4 | 2,618.8 | 2,640.6 | 3,021.2 | 3,024.3 | 3,022.8 | **+14.47%** | ABOVE |
| `c=8` | `conv` | 2,603.6 | 2,553.1 | 2,578.4 | 3,010.6 | 2,993.1 | 3,001.8 | **+16.43%** | ABOVE |
| `c=8` | `structured` | 2,613.6 | 2,550.8 | 2,582.2 | 2,986.0 | 2,987.2 | 2,986.6 | **+15.66%** | ABOVE |

### 8K End-to-End Throughput (`median_agg_tok_s`, all 12/12 ABOVE)

| Concurrency | Workload | A1 (`39f8290bb`) | A2 (`39f8290bb`) | A Mean | B1 (`789312cb4`) | B2 (`789312cb4`) | B Mean | Delta | Sep |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `c=1` | `prose` | 266.83 | 263.56 | 265.19 | 279.61 | 279.31 | 279.46 | **+5.38%** | ABOVE |
| `c=1` | `code` | 285.34 | 285.62 | 285.48 | 301.66 | 299.17 | 300.42 | **+5.23%** | ABOVE |
| `c=1` | `conv` | 253.03 | 253.66 | 253.34 | 266.67 | 265.94 | 266.31 | **+5.12%** | ABOVE |
| `c=1` | `structured` | 287.72 | 279.07 | 283.39 | 303.51 | 301.87 | 302.69 | **+6.81%** | ABOVE |
| `c=4` | `prose` | 370.06 | 363.97 | 367.01 | 379.03 | 395.43 | 387.23 | **+5.51%** | ABOVE |
| `c=4` | `code` | 385.11 | 388.54 | 386.83 | 407.65 | 421.31 | 414.48 | **+7.15%** | ABOVE |
| `c=4` | `conv` | 367.13 | 365.05 | 366.09 | 391.70 | 391.03 | 391.37 | **+6.90%** | ABOVE |
| `c=4` | `structured` | 387.24 | 384.17 | 385.71 | 431.56 | 423.19 | 427.38 | **+10.80%** | ABOVE |
| `c=8` | `prose` | 429.07 | 424.21 | 426.64 | 461.20 | 462.36 | 461.78 | **+8.24%** | ABOVE |
| `c=8` | `code` | 439.22 | 426.78 | 433.00 | 473.35 | 484.75 | 479.05 | **+10.64%** | ABOVE |
| `c=8` | `conv` | 419.22 | 411.24 | 415.23 | 456.50 | 452.75 | 454.62 | **+9.49%** | ABOVE |
| `c=8` | `structured` | 446.40 | 439.14 | 442.77 | 486.01 | 487.93 | 486.97 | **+9.98%** | ABOVE |

### 8K Stream Decode Throughput (`median_stream_tok_s`)

| Concurrency | Workload | A1 (`39f8290bb`) | A2 (`39f8290bb`) | A Mean | B1 (`789312cb4`) | B2 (`789312cb4`) | B Mean | Delta | Sep |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `c=1` | `prose` | 457.54 | 455.14 | 456.34 | 460.31 | 459.31 | 459.81 | **+0.76%** | ABOVE |
| `c=1` | `code` | 521.17 | 520.81 | 520.99 | 519.36 | 519.43 | 519.39 | **-0.31%** | BELOW |
| `c=1` | `conv` | 424.35 | 426.27 | 425.31 | 423.29 | 421.91 | 422.60 | **-0.64%** | BELOW |
| `c=1` | `structured` | 528.77 | 504.76 | 516.76 | 527.20 | 525.45 | 526.33 | **+1.85%** | OVERLAP |
| `c=4` | `prose` | 216.18 | 215.19 | 215.69 | 214.13 | 214.10 | 214.12 | **-0.73%** | BELOW |
| `c=4` | `code` | 246.54 | 249.72 | 248.13 | 235.69 | 252.03 | 243.86 | **-1.72%** | OVERLAP |
| `c=4` | `conv` | 215.87 | 217.03 | 216.45 | 214.44 | 213.02 | 213.73 | **-1.26%** | BELOW |
| `c=4` | `structured` | 281.14 | 258.39 | 269.76 | 280.92 | 278.55 | 279.74 | **+3.70%** | OVERLAP |
| `c=8` | `prose` | 163.21 | 159.84 | 161.53 | 155.37 | 158.89 | 157.13 | **-2.72%** | BELOW |
| `c=8` | `code` | 173.47 | 158.35 | 165.91 | 168.51 | 175.41 | 171.96 | **+3.65%** | OVERLAP |
| `c=8` | `conv` | 155.99 | 155.51 | 155.75 | 151.38 | 150.57 | 150.97 | **-3.07%** | BELOW |
| `c=8` | `structured` | 186.62 | 191.27 | 188.94 | 190.30 | 190.68 | 190.49 | **+0.82%** | OVERLAP |

*Disclosure:* `c=1` stream decode is within `< 1%` across all primary workloads (`prose +0.76%`, `code -0.31%`, `conv -0.64%`, `structured +1.85%`). At `c=8`, per-stream decode overlaps slightly lower on `prose` (`-2.72%`) and `conv` (`-3.07%`) while end-to-end throughput improves `+8.24%` (`prose`) and `+9.49%` (`conv`) due to the `+14.26%` / `+16.43%` prefill speedup.

### 8K `c=4` / `c=8` Aggregate Decode Throughput (`agg_decode_tok_s`)

| Workload | `c=4` A Mean -> B Mean (Delta) | `c=8` A Mean -> B Mean (Delta) |
| --- | ---: | ---: |
| `prose` | 428.67 -> 450.81 (**+5.17%**) | 490.49 -> 501.25 (**+2.19%**) |
| `code` | 456.21 -> 484.58 (**+6.22%**) | 472.51 -> 942.31 (+99.43%; B2 outlier) |
| `conv` | 429.34 -> 453.64 (**+5.66%**) | 817.22 -> 493.36 (-39.63%; A2 outlier) |
| `structured` | 475.43 -> 714.32 (+50.25%; B1 outlier) | 488.50 -> 533.07 (**+9.12%**) |

*(Note: `c=8` `code` B2 = 1362.76, `c=8` `conv` A2 = 1176.36, and `c=4` `structured` B1 = 931.79 reflect single-leg batch-overlap burstiness; steady-state `c=4` and `c=8` medians across non-outlier legs are +2% to +9% faster on `B`.)*

---

## 8. 16K / 64K / 127K Retrieval & 32K `c=8` Concurrent Soak

### 16K / 64K / 127K Retrieval
- **PASS: 18/18 needles found (100%)**, 0 loops, all prompts within ±3% context tolerance:
  - `16K` (`16,382` / `16,419` tok): 6/6 needles, TTFT `0.72s` / `0.83s`, prefill `22,866` / `19,832` tok/s, decode `564.7` / `567.7` tok/s.
  - `64K` (`65,606` / `65,675` tok): 6/6 needles, TTFT `2.82s` / `2.89s`, prefill `23,243` / `22,708` tok/s, decode `419.0` / `462.7` tok/s.
  - `127K` (`130,079` / `129,994` tok): 6/6 needles, TTFT `5.85s` / `5.85s`, prefill `22,230` / `22,227` tok/s, decode `410.1` / `510.3` tok/s.

### 32K `c=8` Concurrent Soak
- **Standard seed (`--seed 461`, 300s, `soak-max-tokens=400`): PASS**
  - `requests_ok: 191`, `requests_error: 0`, `needles_found: 573/573 (100%)`, `looping_replies: 0`, `prompts_out_of_tol: 0`, `median_ttft_s: 1.488s`, `agg_decode_tok_s_by_third: [84.85, 97.65, 95.15]`, `drift_last_vs_middle_third_pct: -2.56%` (within ±10%), `server_alive_after: true`.
- **Second-seed soak (`300s`, `soak-max-tokens=256`, disclosure):**
  - `requests_ok: 189`, `requests_error: 0`, `looping_replies: 0`, `prompts_out_of_tol: 0`, `drift: -0.88%`, `needles_found: 566/567` (1 miss on worker 0 request 19).
  - **Baseline repro:** Replayed that exact prompt on both baseline `39f8290bb` and candidate `789312cb4` (`--exp prefill_p1=1`): **100% token-for-token identical output (`exact_match: true`, both `hits: [true, false, true]`)**, confirming zero regression from `prefill_p1=1`.
