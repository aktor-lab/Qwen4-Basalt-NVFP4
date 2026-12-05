# RTX PRO 4500 Blackwell 32 GB (`RTX PRO 4500 box`, `sm_120`): Qwen4 RC1 Unified (`4e74c440`) vs `1a4c7f07`

**Equal Co-Authors & Collaborators:**
- **Lasse** ([`Maxrio9`](https://github.com/Maxrio9) / `@lasse_ai`)
- **Niklas Lenz** ([`Nipale-ai`](https://github.com/Nipale-ai) / `@niklaslenz_ai`)

> [!IMPORTANT]
> **RTX PRO 4500 32 GB verdict: KEEP (RC1 qualifies on this card). Zero regressions vs `1a4c7f07` on parity, 8K decode (`c=1,4,8`), and 32K/131K prefill. Not a `>=+5%` breakthrough and not a new card champion.**
> - **Tier-1 full-residency exact greedy parity (`--deterministic-parity`, `--expert-cache 10240`, 0 CPU misses): PASS (zero RC1 regressions).**
>   - `c=1`: RC cold A/A and RC vs `1a4c7f07` match **1280/1280** in `--spec 0`, `--spec 8 --drafter mtp`, and `--spec 8 --dflash2 <NVFP4 dir>` (3840/3840 total), including `zero_slot` reuse `5/5` per mode and 2× calibrated 32,768-token `int8` QSA prompts. Drafts observed on every spec-8 arm (`734/3808` MTP, `906/2786` DFlash2).
>   - `c=4` real BGEN (slots 0–3, `more=1` on first three, 2 rounds): RC cold A/A matches **1024/1024** across `spec0`, `mtp`, and `dflash2_ext`, with all 4 slots overlapping and identical nonzero first-fit round-group histograms (`1 groups x128`, `x78`, `x75`). Round 0 matches `512/512` across `c4-spec0 == c4-mtp == c4-dflash2_ext` (and `1024/1024` across both rounds for `c4-dflash2_ext == c4-spec0`). Note: on this 82-SM card, `c=4` differs from `c=1` on `conv` (@tok 29), `prose` (@tok 54), and `code` (@tok 9), and Round-2 slot-0 `conv` flips to token `2` — both were verified **pre-existing and identical on baseline `1a4c7f07`** (and previously documented in internal run on `6bd4e414`/`6fea4593`).
> - **Tier-3 Cold ABBA 8K decode (`B1/C1/C2/B2`, `c=1,4,8`, DFlash2 `df2_max_t=8,a3b_down_stream_min=65`)**: median aggregate E2E is **+1.04% / +0.70% / −0.07%** (cold: `+1.06% / −0.11% / +0.03%`; warm-steady: `+0.86% / +0.49% / +0.21%`). Acceptance and kept tokens/window are identical (`39.89% / 2.656` at `c=1`; `68.70% / 1.703` at `c=4`), `ms/window` is −0.82% / −0.33% / −0.26%.
> - **Tier-3 Cold ABBA calibrated `int8` prefill (`c=1`, `--max-tokens 1`)**: engine prompt processing is **+2.25% at 32K** (`10060.8 → 10286.8 tok/s`, TTFT `3.258 → 3.204 s`, −1.66%) and **−0.74% at 131K** (`9671.5 → 9600.3 tok/s`, TTFT `13.544 → 13.632 s`, +0.65%). **131,072 tokens fits cleanly** in 32 GB (peak board VRAM `26,290–26,729 MiB`, min free VRAM `5,894 MiB`, including ~3.6 GiB live desktop).

**Queue Item:** Internal run (`RTX PRO 4500 box`, worker `rtxpro4500-pro4500-rc1-unified-4e74c440`, `lease_epoch=9`, card `queue/basalt-sm120/000-release-qwen4-rc1-unified-sm120.json`).

---

## 1. Pinned Artifacts & Common Configuration

| Artifact | Value / Path | SHA-256 (verified on `RTX PRO 4500 box`) |
|---|---|---|
| **Candidate RC1 (`C`)** | `private lab engine` `release/qwen4-rc1-unified` `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc` | `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a` |
| **Baseline (`B`)** | `1a4c7f073aabe5f684a9faf156c2b479f0999675` (internal run KEEP) | `0c1c45f422213eb240bf16b30626ac28389212b28d9f0ee223088031db42c2be` |
| **Model Pack** | `./qwen4-basalt/qwen4-basalt/Qwen4-35B-A3B-NVFP4.basalt` | `3e69f13e7853647f0cd6b7a2cda55ea4b106762eb58b506a038472568197af11` |
| **External NVFP4 DFlash2 Drafter** | `./qwen4-basalt/qwen4-basalt/dflash2/model.safetensors` | `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` |
| **Expert Profile** | `./qwen4-basalt/qwen4-basalt/qwen4exp-40x256.prof` (`40 × 256 = 10240` slots) | `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a` |

- **Zero builds on `RTX PRO 4500 box` or `CPU host`:** Both binaries were staged from `rtxpro6000:/scratch/cas/...` and SHA-256 verified on `RTX PRO 4500 box`. All GPU jobs ran wrapped in `desktop-gpu --timeout 3600`.
- **Hardware:** `RTX PRO 4500 box`, NVIDIA RTX PRO 4500 Blackwell 32 GB (`sm_120`, 32,623 MiB total, stock **200.00 W** power limit verified on every leg via `board.csv`; live desktop ~3.6 GiB baseline).
- **Common Pinned Flags:**
  ```text
  --kv int8 --prompt-cache 0 --answer-room 0 --adapt-swaps 0 --peer-adapt-swaps 0
  --suffix-draft 0 --ple-io direct --expert-cache 10240 --expert-profile qwen4exp-40x256.prof
  --resident-experts --pool-workers 4 --prefill-cpu-share 0
  --ram-reserve-mib 4096 --vram-reserve-mib 1024 --checkpoint-pool-mib 0
  --exp a3b_down_stream_min=65,df2_max_t=8
  ```
- **Expert Placement:** 100% VRAM resident (`10240/10240` slots, `16.9 GiB` VRAM, `0.0 GiB` RAM, `0.0 GiB` SSD, `0` CPU misses, `the device-planned MoE tail is off: every expert is resident`).

---

## 2. Tier-1 Full-Residency Exact Greedy Parity (`--deterministic-parity`)

### 2.1 Solo `c=1` + Repeated Position-0 `zero_slot` + Calibrated 32K `int8` QSA (`--max-context 34816`)

Sequence on one reused solo slot (10 × 128 = 1,280 tokens): `conv, struct, prose, code, 32k, conv, struct, prose, code, 32k`.

| Mode | RC Cold A/A | RC vs `1a4c7f07` | RC vs RC `c1-spec0` | `zero_slot` Reuse | Drafts (acc / off) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `--spec 0` | `1280 / 1280` | **`1280 / 1280`** | oracle | `5 / 5` | `0 / 0` | **PASS** |
| `--spec 8 --drafter mtp` | `1280 / 1280` | **`1280 / 1280`** | `1280 / 1280` | `5 / 5` | `734 / 3808` | **PASS** |
| `--spec 8 --dflash2 <NVFP4 dir>` | `1280 / 1280` | **`1280 / 1280`** | `1280 / 1280` | `5 / 5` | `906 / 2786` | **PASS** |
| `--spec 8 --drafter dflash2` | — | — | — | — | — | N/A: `has no dflash2 section` |
| `--spec 8 --drafter dflash2-nvfp4` | — | — | — | — | — | N/A: `has no dflash2 section` |

### 2.2 Real `c=4` BGEN Parity (`--max-context 16384 --max-running 4`, slots 0–3 with `more=1` on first three, 2 rounds)

| Mode | RC Cold A/A | Round-0 vs RC `c4-spec0` | Overlap | First-Fit Round Groups (rc-a = rc-b) | Free VRAM Loaded | Drafts (BDONE) | Verdict |
|---|---:|---:|---|---|---:|---:|---|
| `--spec 0` | `1024 / 1024` | oracle (`512 / 512`) | `[0,1,2,3]` | `1 groups x128` (nonzero, identical) | `7839 MiB` | `0 / 0` | **PASS** |
| `--spec 8 --drafter mtp` | `1024 / 1024` | **`512 / 512`** | `[0,1,2,3]` | `1 groups x78` (nonzero, identical) | `7194 MiB` | `575 / 573` | **PASS** |
| `--spec 8 --dflash2 <NVFP4 dir>` | `1024 / 1024` | **`512 / 512`** (`1024/1024` R0+R1) | `[0,1,2,3]` | `1 groups x75` (nonzero, identical) | `6705 MiB` | `608 / 576` | **PASS** |

- Baseline `1a4c7f07` refuses `--deterministic-parity` with `--max-running 4` (`ERR BGEN: no such free slot (--batch 0)`), which RC1 commit `4e74c440` fixes.
- **Pre-existing `RTX PRO 4500 box` batch-mode observation (verified identical on baseline `1a4c7f07` without `--deterministic-parity` and previously documented in internal run):** on this 82-SM card, `c=4` BGEN diverges from `c=1` solo on `conv` (@tok 29), `prose` (@tok 54), and `code` (@tok 9), and Round-2 slot-0 `conv` emits token `2` first in `spec0`/`dflash2_ext`. Baseline `1a4c7f07` `c=4` reproduces the exact same `prose`, `code`, and Round-2 slot-0 `token 2` sequences (`7/8` slots bit-identical, `r0_0_conv` identical through tok 65), confirming zero RC1 regression.

---

## 3. Tier-3 Cold ABBA — 8K Decode (`B1/C1/C2/B2`, `c=1, 4, 8`)

`speed_receipt.py --calibrate-prompts --contexts 8192 --concurrency 1,4,8 --workloads code,prose,structured --reps 3 --max-tokens 400 --temperature 0 --nonce-seed abba-v1`. Server: `--max-context 16384 --max-running 8 --spec 8 --dflash2 <NVFP4 dir> --exp a3b_down_stream_min=65,df2_max_t=8`. **Cold** = rep 0; **Warm-Steady** = mean of reps 1–2.

| Conc. | Metric (mean of 3 workloads) | B1 | C1 | C2 | B2 | Base | RC1 | Δ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Aggregate E2E tok/s (median) | 175.05 | 178.74 | 177.83 | 177.84 | 176.45 | 178.28 | **+1.04%** |
| 1 | Aggregate E2E, cold / warm-steady | 178.65 / 173.78 | 181.15 / 177.07 | 181.95 / 175.54 | 180.65 / 175.83 | 179.65 / 174.81 | 181.55 / 176.31 | **+1.06% / +0.86%** |
| 1 | Decode stream tok/s (median / warm) | 277.53 / 274.89 | 286.00 / 281.60 | 283.76 / 278.25 | 286.40 / 280.25 | 281.97 / 277.57 | 284.88 / 279.93 | **+1.03% / +0.85%** |
| 1 | Acceptance (%) / kept tok/win (`dl`) | 39.89 / 2.656 | 39.89 / 2.656 | 39.89 / 2.656 | 39.89 / 2.656 | 39.89 / 2.656 | 39.89 / 2.656 | **0.00% / 0.00%** |
| 1 | `ms/window` / `passes/s` | 9.591 / 104.26 | 9.393 / 106.47 | 9.433 / 106.01 | 9.391 / 106.48 | 9.491 / 105.37 | 9.413 / 106.24 | **−0.82% / +0.83%** |
| 4 | Aggregate E2E tok/s (median) | 248.43 | 249.23 | 245.61 | 242.97 | 245.70 | 247.42 | **+0.70%** |
| 4 | Aggregate E2E, cold / warm-steady | 247.94 / 249.83 | 246.66 / 250.75 | 243.25 / 246.28 | 242.53 / 244.79 | 245.23 / 247.31 | 244.96 / 248.51 | **−0.11% / +0.49%** |
| 4 | Acceptance (%) / kept tok/win (`dl`) | 68.92 / 1.700 | 68.11 / 1.697 | 69.28 / 1.708 | 68.47 / 1.700 | 68.70 / 1.700 | 68.70 / 1.703 | **0.00% / +0.18%** |
| 4 | `ms/window` / `passes/s` | 17.271 / 57.90 | 17.280 / 57.87 | 17.638 / 56.70 | 17.761 / 56.30 | 17.516 / 57.10 | 17.459 / 57.29 | **−0.33% / +0.32%** |
| 8 | Aggregate E2E tok/s (median) | 277.23 | 276.36 | 274.00 | 273.50 | 275.37 | 275.18 | **−0.07%** |
| 8 | Aggregate E2E, cold / warm-steady | 277.58 / 277.49 | 275.58 / 277.42 | 272.15 / 275.41 | 269.97 / 274.19 | 273.78 / 275.84 | 273.86 / 276.41 | **+0.03% / +0.21%** |
| 8 | `ms/window` / `passes/s` | 18.270 / 54.73 | 18.307 / 54.62 | 18.450 / 54.20 | 18.581 / 53.82 | 18.425 / 54.28 | 18.378 / 54.41 | **−0.26% / +0.25%** |

---

## 4. Tier-3 Cold ABBA — Calibrated 32K & 131K `int8` Prefill (`B1/C1/C2/B2`, `c=1`, `--max-tokens 1`)

Server: `--max-context 135168 --max-running 1 --spec 8 --dflash2 <NVFP4 dir> --exp a3b_down_stream_min=65,df2_max_t=8`. Calibrated actual prompt tokens were identical across all 4 legs (`[32824, 32814, 32835]` at 32K; `[131051, 131095, 131062]` at 131K).

| Context | Metric | B1 | C1 | C2 | B2 | Base | RC1 | Δ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 32768 | Engine pp tok/s (server log) | 10040.0 | 10335.5 | 10238.0 | 10081.5 | 10060.8 | 10286.8 | **+2.25%** |
| 32768 | Streaming TTFT (s, median) | 3.254 | 3.188 | 3.220 | 3.261 | 3.258 | 3.204 | **−1.66%** |
| 32768 | TTFT, cold / warm-steady (s) | 3.270 / 3.267 | 3.191 / 3.190 | 3.204 / 3.223 | 3.267 / 3.263 | 3.268 / 3.265 | 3.197 / 3.207 | **−2.17% / −1.78%** |
| 131072 | Engine pp tok/s (server log) | 9688.0 | 9546.0 | 9654.5 | 9655.0 | 9671.5 | 9600.3 | **−0.74%** |
| 131072 | Streaming TTFT (s, median) | 13.490 | 13.651 | 13.613 | 13.598 | 13.544 | 13.632 | **+0.65%** |
| 131072 | TTFT, cold / warm-steady (s) | 13.552 / 13.559 | 13.702 / 13.716 | 13.586 / 13.636 | 13.560 / 13.620 | 13.556 / 13.589 | 13.644 / 13.676 | **+0.65% / +0.64%** |

---

## 5. VRAM, Power Limit & Fallbacks

| Leg | Peak Board VRAM (MiB) | Min Free VRAM (MiB) | Power Limit (W) | Fallbacks |
|---|---:|---:|---:|---|
| `dec-B1` / `dec-B2` | 26,769 / 26,323 | 5,854 / 6,300 | 200.00 | none |
| `dec-C1` / `dec-C2` | 26,617 / 26,263 | 6,006 / 6,360 | 200.00 | none |
| `pf-B1` / `pf-B2` | 26,290 / 26,729 | 6,333 / 5,894 | 200.00 | none |
| `pf-C1` / `pf-C2` | 26,581 / 26,499 | 6,042 / 6,124 | 200.00 | none |
