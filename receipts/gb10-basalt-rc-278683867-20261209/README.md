# DGX Spark GB10 (`sm_121a`) Basalt RC `278683867` (`qwen4-nvfp4-gb10`) — Verification Receipt

**Equal collaborators:** **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

**Date:** 2026-12-09
**Public branch & commit:** `Maxrio9/basalt` `qwen4-nvfp4-gb10` @ `278683867cb3dac94063083b5e7cd6fb46e233f2` (4 commits atop `a771a29d018bdb3bd4368e6fc43c1803eabe05c6`)

---

## 1. Hardware & Clock Disclosure

- **GPU / Platform:** NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 24 MiB L2, 121 GiB unified LPDDR5X).
- **Non-stock GPU clock limit (disclosed):** `2,200 MHz` GPU clock cap (`nvidia-smi -lgc 300,2200`, `stock: false`, max SM `3,003 MHz`). All measurements below were collected under this clock cap.
- **Pack & Profile:**
  - `Qwen4-35B-A3B-NVFP4.basalt` (Pack B-Q6K, `46,176,596,756` B, SHA-256 `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48`)
  - `qwen4exp-40x256.prof` (`40,980` B, SHA-256 `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a`)
- **Staged `sm_121` binaries (`CUDA 13.0.88`, `0` new `ptxas` spills/stack):**
  - `basalt`: `247,730,616` B, SHA-256 `bd44c74a0d16e493e2b28340ec946ac6c017c2bdc0f9cc65b9b394447fcd5e7e`
  - `basalt-bench`: `735,776` B, SHA-256 `7fb1868dab039b08a807954fbfb93c19185d1df5a493b0530669b9f32be0cb55`

---

## 2. Included Commits (4 Commits Atop `a771a29d0`)

| # | Commit | Summary |
|---|---|---|
| 1 | `1ee24116a` | `kernels/dequant_bf16`: warp-cooperative Q6_K super-block dequant (`24` regs, `1,696 B` SMEM, `0` spills, `0 B` stack). |
| 2 | `7ab103623` | `gdn_prompt(sm_121)`: `<=27 KiB` `ChunkShared` (3 CTAs/SM) + `DV=32/64` wave-aligned tiling (`0` spills, `0 B` stack). |
| 3 | `bd54dc46e` | `spec, serve, bench`: hybrid suffix / copy-paste drafter alongside DFlash2 (`--suffix-draft 3` ON by default in both `basalt --serve` and `basalt-bench`, with explicit `--suffix-draft 0` opt-out for ablations). |
| 4 | `278683867` | `tests/spec`: unit tests verifying `choose_for` under both prior and flat GPU cost curves. |

---

## 3. Exact `KL = 0.0` Greedy Parity, Retrieval & Soak

- **Greedy parity (`736 / 736` exact, `KL = 0.0`, `0` mismatches vs `a771a29d0`):**
  - Plain (`--spec 0 --prompt-cache 0`): `325 / 325` exact match (`prose` 58/58, `code` 83/83, `conv` 89/89, `structured` 95/95 — 4/4 identical SHA-256).
  - Speculative DFlash2 + Hybrid Suffix (`--spec 8 --drafter dflash2-nvfp4 --exp q80p_2048=1`): `411 / 411` exact match (`prose` 58/58 `-0.17%`, `code` 119/119 `+0.10%`, `edit` 234/234 `276.4 -> 278.8 tok/s` `+0.87%`).
- **`ptxas` budget:** `0` new spills, `0 B` new stack across all modified `sm_121` kernels.
- **NIAH Retrieval (`3 / 3 PASS`):**
  - `4K` (3,318 tok, 20% depth): `EXACT` (`865.0 ms`)
  - `8K` (6,572 tok, 50% depth): `EXACT` (`1,553.2 ms`)
  - `13K` (10,391 tok, 80% depth): `EXACT` (`2,392.3 ms`)
- **Mixed-Workload Soak (`12 / 12 PASS`):** `0` errors, `0` memory-guard kills, steady `105.8–290.3 tok/s` across `prose`/`code`/`conv`/`structured`/`edit` up to 4K context.

---

## 4. Cold Paired ABBA Prefill vs `a771a29d0` (`--spec 0 --prompt-cache 0`, `2,200 MHz` Cap Disclosed)

| Length & Workload | Prompt Tok | A Mean (tok/s) | B Mean (tok/s) | Prefill Delta | TTFT Delta | Separation |
|---|---:|---:|---:|---:|---:|---|
| `4K` `prose` | `3,409` | `3,947.43` | `4,018.39` | **`+1.798%`** | `-1.766%` | **above** |
| `4K` `code` | `4,068` | `3,929.11` | `4,014.21` | **`+2.166%`** | `-2.120%` | **above** |
| `4K` `conv` | `3,167` | `3,843.68` | `3,943.22` | **`+2.590%`** | `-2.524%` | **above** |
| **`4K` Primary (`pcc`)** | — | **`3,906.74`** | **`3,991.94`** | **`+2.181%`** | **`-2.13%`** | **`3/3` above** |
| `4K` `structured` *(info)* | `4,733` | `4,047.03` | `4,114.04` | **`+1.656%`** | `-1.629%` | **above** |
| `8K` `prose` | `6,773` | `4,253.19` | `4,305.10` | **`+1.220%`** | `-1.206%` | **above** |
| `8K` `code` | `8,092` | `4,357.80` | `4,358.50` | `+0.016%` | `-0.016%` | overlap |
| `8K` `conv` | `6,286` | `4,219.78` | `4,282.16` | **`+1.478%`** | `-1.457%` | **above** |
| **`8K` Primary (`pcc`)** | — | **`4,276.93`** | **`4,315.26`** | **`+0.896%`** | **`-0.83%`** | **`2/3` above, `0` reg** |
| `8K` `structured` *(info)* | `9,422` | `4,294.83` | `4,349.95` | **`+1.283%`** | `-1.267%` | **above** |

---

## 5. `basalt-bench` Suffix-Draft Default Smoke Check (`-t struct --seed 1`)

Verified on `278683867` (`--print-command` confirmed `basalt-bench` leaves `--suffix-draft 3` ON by default and passes explicit `-- --suffix-draft 0` through to `basalt --serve`):

| Mode | Throughput | Tokens | Accepted Drafts | Draft Len | Parity |
|---|---:|---:|---:|---:|---|
| Default ON (`--suffix-draft 3`) | `246.2 tok/s` | `7,630` | `6,602 / 7,136` (`92.5%`) | `6.94` | Exact `7,630`-tok (`KL = 0.0`) |
| Explicit opt-out (`--suffix-draft 0`) | `245.7 tok/s` | `7,630` | `6,609 / 7,110` (`93.0%`) | `6.96` | Exact `7,630`-tok (`KL = 0.0`) |

---

## 6. Hybrid Suffix / Copy-Paste Breakdown Alongside DFlash2 NVFP4

Measured on the matched unified candidate (`a95b82821`) integrated into `278683867` (`--kv int8 --ple-io mapped --spec 8 --drafter dflash2-nvfp4 --exp q80p_2048=1 --greedy`, `2,200 MHz` cap disclosed):

| Prompt | Category | Exact Parity (`KL = 0.0`) | `base_off` (tok/s) | `cand_off` (tok/s) | OFF Delta | `cand_on` (tok/s) | ON vs OFF | Suffix Windows |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `cold_prose` | cold | `256/256` | `111.86` | `112.31` | `+0.40%` | `111.98` | `-0.29%` | `0 / 103` |
| `cold_code` | cold | `256/256` | `194.01` | `194.65` | `+0.33%` | `194.29` | `-0.18%` | `0 / 55` |
| `cold_conv` | cold | `256/256` | `127.89` | `128.55` | `+0.52%` | `128.24` | `-0.23%` | `0 / 93` |
| `code_edit` | edit | `384/384` | `283.29` | `285.25` | `+0.69%` | **`323.01`** | **`+13.24%`** | `44 / 51` |
| `copypaste_code` | copypaste | `384/384` | `298.46` | `298.00` | `-0.15%` | **`334.12`** | **`+12.12%`** | `46 / 50` |
| `copypaste_json` | copypaste | `256/256` | `303.32` | `305.38` | `+0.68%` | **`324.17`** | **`+6.15%`** | `31 / 35` |

- **Exact parity:** `1,792 / 1,792` tokens identical across `base_off`, `cand_off`, and `cand_on` (`KL = 0.0`).
- **Cold false-hit rate:** `0 / 251` windows on cold prompts; `0%` OFF-path overhead.
